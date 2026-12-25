"""Select and tune FP16 and BF16 model and codec kernels for each input layout."""

from functools import cache
from importlib.util import find_spec

import torch
import torch.nn.functional as F

from . import blas
from .triton import attention as triton_attention
from .triton import codec, duration, gemm
from .triton.norm import gated_product
from .triton.norm import qk as triton_qk
from .triton.qkvg import project as triton_qkvg
from .triton.swiglu import swiglu as triton_swiglu
from .tuning import projection_orders
from .tuning.autotune import ProjectionTrial, dispatch
from .tuning.profile import projection_options, split_order

# Both vector kernels use the same CuTe thread counts.
_VECTOR_OPTIONS = (("triton", ()), ("cutedsl", (64,)), ("cutedsl", (128,)))


@cache
def _cute():
    if find_spec("cutlass") is None or find_spec("tvm_ffi") is None:
        return None
    from .cutedsl import fusions as cute_fusions

    return cute_fusions


def _vectorizable(first, *others):
    return first.dtype in (torch.float16, torch.bfloat16) and all(
        t.dtype == first.dtype and t.is_contiguous() and t.data_ptr() % 16 == 0
        for t in (first, *others)
    )


@cache
def _split_options(m, n, k, fp16_accum, allow_atomics):
    if m > 512 or k < 1024 or n % 32 or (n > 1280 and m > 128):
        return ()
    # Each partition writes a full output tile. Bound the temporary storage
    # and restrict the search to projections with few independent tiles.
    if not fp16_accum:
        tiles = ((32, 64), (64, 64))
    elif m <= 64:
        tiles = ((32, 64), (64, 64), (64, 128))
    else:
        tiles = ((64, 64), (64, 128), (128, 128))
    parts = (2, 4, 8) if k >= 2048 else (2, 4)
    backends = ("triton_split", "triton_atomic") if allow_atomics else ("triton_split",)
    return tuple(
        (backend, (bm, bn, count))
        for count in parts
        if count * m * n * (2 if fp16_accum else 4) <= 16 << 20
        for bm, bn in tiles
        for backend in backends
    )


@cache
def _cute_gemm_options(device, n, k):
    # These tiles target SM12x warp-level MMA and a 97 KiB shared-memory budget.
    if torch.cuda.get_device_capability(device)[0] != 12 or _cute() is None:
        return ()
    # M, N, K, stages and the two dimensions of the warp grid.
    tiles = [
        (128, 128, 32, 3, 2, 2),
        (128, 128, 32, 3, 4, 2),
        (192, 192, 32, 3, 2, 4),
        (192, 192, 32, 3, 4, 2),
        (192, 128, 32, 3, 4, 2),
        (128, 128, 64, 3, 2, 4),
        (64, 128, 64, 4, 2, 4),
    ]
    if n == 1280:
        tiles.extend(
            (
                (32, 64, 64, 6, 2, 2),
                (64, 64, 64, 6 if k == 3680 else 4, 2, 2),
                (96, 64, 64, 4, 2, 2),
                (96, 96, 64, 4, 2, 2),
                (96, 128, 64, 3, 2, 2),
                (128, 64, 64, 4, 4, 2),
                (144, 128, 32, 3, 1, 8),
            )
        )
        tma = (
            (144, 128, 64, 2, 4, 2, 2, 1),
            (192, 192, 64, 2, 4, 2, 2, 0),
            (96, 64, 64, 4, 2, 2, 2, 0),
        )
    else:
        tma = (
            (128, 128, 64, 3, 2, 4, 1, 0),
            (128, 192, 64, 2, 2, 4, 2, 0),
            (256, 128, 64, 2, 4, 2, 2, 0),
        )
    return tuple(("cutedsl", t) for t in tiles) + tuple(("cutedsl_tma", t) for t in tma)


def half_linear(x, weight, *, fp16_accum=True, deterministic=False):
    n, k = weight.shape
    if not (
        x.is_cuda
        and x.dtype == weight.dtype in (torch.float16, torch.bfloat16)
        and x.device == weight.device
        and k % 32 == 0
        and x.size(-1) == k
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return F.linear(x, weight)

    fp16_accum = fp16_accum and x.dtype == torch.float16
    options = (("torch", ()), ("triton", (64, 64)), ("triton", (128, 128)))
    if fp16_accum and blas.available():
        # The first candidate also handles profile misses during graph capture.
        options = (("cublas", ()),) + options
    elif (
        not fp16_accum
        and x.dtype == torch.float16
        and torch.backends.cuda.matmul.allow_fp16_accumulation
    ):
        # Honor the runtime's precision without changing other users of the CUDA handle.
        options = options[1:]

    m = x.numel() // k
    allow_atomics = not deterministic and not torch.are_deterministic_algorithms_enabled()
    options += _split_options(m, n, k, fp16_accum, allow_atomics)

    # CuTe uses signed 32-bit element offsets, including the padded edge tile.
    if (
        fp16_accum
        and (n, k) in ((1280, 1280), (1280, 3680), (5120, 1280), (7360, 1280))
        and 0 < m
        and (m + 256) * max(n, k) < 2**31
        and _vectorizable(x, weight)
    ):
        options += _cute_gemm_options(x.device, n, k)

    def run(choice, weight=weight):
        backend = choice[0]
        param, n_first = split_order("gemm", choice)
        if backend == "torch":
            return F.linear(x, weight)
        if backend == "cublas":
            return blas.hgemm(x, weight, x.new_empty(*x.shape[:-1], n))
        if backend == "cutedsl":
            from .cutedsl.sm12x.gemm import linear

            return linear(x, weight, param, n_first=n_first)
        if backend == "cutedsl_tma":
            from .cutedsl.sm12x.gemm_tma import linear

            return linear(x, weight, param, n_first=n_first)
        if backend in ("triton_split", "triton_atomic"):
            return gemm.split_linear(
                x, weight, param, fp16_accum=fp16_accum, atomic=backend == "triton_atomic"
            )
        return gemm.linear(x, weight, param, fp16_accum=fp16_accum, n_first=n_first)

    return dispatch(
        x,
        ("gemm", m, n, k, fp16_accum),
        projection_options("gemm", options, projection_orders(x, n)),
        run,
        trial=ProjectionTrial(run, weight, m),
    )


def project(x, weight, glu=False):
    if glu:
        x = gated_product(*x.chunk(2, -1), silu=True)
    return F.linear(x, weight)


@cache
def _swiglu_options(device, fp16_accum):
    options = (("gemm", ()), ("triton", (128, 32, 3, 0)))
    major = torch.cuda.get_device_capability(device)[0]
    if major == 12 and find_spec("triton.tools.tensor_descriptor") is not None:
        options += tuple(
            ("triton_tma", tile)
            for tile in (
                (128, 32, 3, 0),
                (128, 32, 3, 1),
                (128, 32, 3, 2),
                (128, 32, 3, 4),
                (128, 32, 3, 8),
                (96, 32, 3, 1),
                (64, 64, 3, 0),
            )
        )
    if major == 12 and fp16_accum and _cute() is not None:
        options += (("cutedsl_tma", (192, 192, 64, 2, 4, 2, 2, 0)),)
    if major >= 8 and _cute() is not None:
        # Limit the accumulator footprint of wide tiles with FP32 accumulation.
        wide_m = 128 if fp16_accum else 64
        options += tuple(
            ("cutedsl", tile)
            for tile in (
                (128, 96, 3, 1),
                (128, 128, 3, 1),
                (128, 128, 3, 2),
                (128, 160, 3, 1),
                (wide_m, 192, 3, 1),
                (wide_m, 224, 3, 1),
                (64, 128, 3, 1),
                (128, 64, 3, 2),
                (128, 96, 4, 1),
            )
        )
    return options


def swiglu(x, weight, *, fp16_accum=True, deterministic=False):
    """Apply the joined DiT gate/up projection and round SiLU before multiplying."""
    fp16_accum = fp16_accum and x.dtype == torch.float16

    def separate():
        pair = half_linear(x, weight, fp16_accum=fp16_accum, deterministic=deterministic)
        return gated_product(*pair.chunk(2, -1), silu=True)

    if (
        not x.is_cuda
        or not torch.version.cuda
        or x.size(-1) != 1280
        or weight.shape != (7360, 1280)
        or not _vectorizable(x, weight)
    ):
        return separate()

    def run(choice):
        backend = choice[0]
        tile, n_first = split_order("swiglu", choice)
        if backend == "gemm":
            return separate()
        if backend == "cutedsl":
            from .cutedsl.gemm import swiglu as cute_swiglu

            return cute_swiglu(x, weight, tile, fp16_accum=fp16_accum, n_first=n_first)
        if backend == "cutedsl_tma":
            from .cutedsl.sm12x.gemm_tma import linear

            return linear(x, weight, tile, glu=True, n_first=n_first)
        return triton_swiglu(x, weight, tile, fp16_accum=fp16_accum, tma=backend == "triton_tma")

    options = _swiglu_options(x.device, fp16_accum)
    options = projection_options("swiglu", options, projection_orders(x, 7360))
    return dispatch(x, ("swiglu", x.numel() // 1280, fp16_accum), options, run)


def qk(x, attn, start, kv=None):
    # The fused candidate stages V into the preallocated graph cache.
    if (
        kv is None
        or start.dtype != torch.long
        or not _vectorizable(x, *kv, attn.q_norm.weight, attn.k_norm.weight)
    ):
        return triton_qk(x, attn, start, kv)
    cute = _cute()
    if cute is None:
        return triton_qk(x, attn, start, kv)

    def run(choice):
        backend, param = choice
        if backend == "cutedsl":
            return cute.qk(x, attn, start, kv, param[0])
        return triton_qk(x, attn, start, kv)

    return dispatch(x, ("qk", x.numel() // 5120), _VECTOR_OPTIONS, run)


@cache
def _qkvg_options(device, fp16_accum):
    options = (("gemm", ()), ("triton", (64, 64, 32, 3, 1, 1)), ("triton", (128, 128, 32, 3, 1, 1)))
    major = torch.cuda.get_device_capability(device)[0]
    if major == 12 and find_spec("triton.tools.tensor_descriptor") is not None:
        options += tuple(
            ("triton_tma", tile)
            for tile in (
                (64, 64, 32, 3, 1, 0),
                (64, 64, 32, 3, 1, 1),
                (64, 64, 32, 4, 2, 1),
                (64, 64, 64, 3, 1, 1),
                (64, 128, 32, 3, 1, 0),
                (128, 128, 32, 3, 1, 0),
                (128, 128, 32, 3, 1, 1),
                (128, 128, 32, 4, 2, 1),
            )
        )
    if major == 12 and fp16_accum and _cute() is not None:
        options += tuple(
            ("cutedsl", tile)
            for tile in (
                (64, 128, 64, 4, 2, 4),
                (128, 128, 32, 3, 4, 2),
                (128, 128, 32, 3, 2, 2),
                (192, 128, 32, 3, 4, 2),
            )
        )
    return options


def qkvg(x, weight, attn, start, kv, *, fp16_accum, deterministic=False):
    """Return Q, K and either a compact gate or the complete joined projection."""
    half = fp16_accum and x.dtype == torch.float16

    def run(choice, weight=weight):
        backend = choice[0]
        tile, n_first = split_order("qkvg", choice)
        if backend == "gemm":
            combined = half_linear(x, weight, fp16_accum=half, deterministic=deterministic)
            q, k = qk(combined, attn, start, kv)
            return q, k, combined
        if backend == "cutedsl":
            from .cutedsl.sm12x.gemm import qkvg as cute_qkvg

            q, gate = cute_qkvg(x, weight, attn, start, kv, tile, n_first=n_first)
            return q, kv[0], gate
        q, gate = triton_qkvg(
            x, weight, attn, start, kv, tile, fp16_accum=half, tma=backend == "triton_tma"
        )
        return q, kv[0], gate

    if (
        kv is None
        or x.size(-1) != 1280
        or weight.shape != (5120, 1280)
        or start.dtype != torch.long
        or not _vectorizable(x, weight, *kv, attn.q_norm.weight, attn.k_norm.weight)
    ):
        return run(("gemm", ()))
    m = x.numel() // 1280
    options = _qkvg_options(x.device, half)
    return dispatch(
        x,
        ("qkvg", m, half),
        projection_options("qkvg", options, projection_orders(x, 5120)),
        run,
        trial=ProjectionTrial(run, weight, m),
    )


def _cute_attention_available(device):
    return torch.cuda.get_device_capability(device)[0] >= 8 and _cute() is not None


def prepare_key_mask(mask, dtype):
    if not mask.is_cuda:
        return None
    prefix = dtype == torch.float16 and _cute_attention_available(mask.device)
    return triton_attention.pack_key_mask(mask, prefix=prefix)


def latent_attention(combined, attn, factors, mask):
    q, k, v = triton_attention.latent_qkv(combined, attn, factors)
    return attention(q, k, v, mask, combined, encoder=True)


def attention(
    q, k, v, mask, combined, *, packed_mask=None, encoder=False, fp16_accum=True, context=None
):
    b, t, heads, dim = q.shape
    length = k.size(1) if context is None else context.length
    fp16_accum = fp16_accum and not encoder and q.dtype == torch.float16
    options = (("triton", (32, 2, 2)), ("triton", (64, 4, 2)), ("triton", (64, 4, 3)))
    if (
        not encoder
        and (heads, dim) == (20, 64)
        and combined.shape in ((b, t, 5120), (b, t, 1280))
        and length > 0
        and length % 32 == 0
        and mask.dtype == torch.bool
        and mask.shape == (b, length)
        and mask.is_contiguous()
        and mask.data_ptr() % 16 == 0
        and _vectorizable(q, k, v, combined)
        and _cute_attention_available(q.device)
    ):
        options += (("cutedsl", (32,)),)
        if length % 64 == 0:
            options += (("cutedsl", (64,)),)

    y = q.new_empty(b, t, heads * dim)

    def run(choice):
        backend, param = choice
        if backend == "cutedsl":
            from .cutedsl import attention as cute_attention

            n = param[0]
            use_bits = packed_mask is not None and (n == 32 or q.dtype == torch.bfloat16)
            keys = packed_mask if use_bits else mask
            return cute_attention.attention(
                q, k, v, keys, combined, n=n, y=y, fp16_accum=fp16_accum, context=context
            )
        keys = mask if packed_mask is None else packed_mask
        return triton_attention.gated_attention(
            q,
            k,
            v,
            keys,
            combined[..., -heads * dim :],
            y,
            param,
            encoder=encoder,
            fp16_accum=fp16_accum,
            context=context,
        )

    return dispatch(q, ("attention", b, t, length, heads, encoder, fp16_accum), options, run)


def snake(x, alpha, bias=None, skip=None):
    h = x.transpose(1, 2)
    if (
        skip is not None
        or h.size(-1) != 768
        or not _vectorizable(h, alpha)
        or (bias is not None and not _vectorizable(h, bias))
    ):
        return codec.snake(x, alpha, bias, skip)
    cute = _cute()
    if cute is None:
        return codec.snake(x, alpha, bias)

    def run(choice):
        backend, param = choice
        if backend == "cutedsl":
            return cute.snake(h, alpha, bias, threads=param[0]).transpose(1, 2)
        return codec.snake(x, alpha, bias)

    return dispatch(x, ("snake", h.numel() // 768, 768, bias is not None), _VECTOR_OPTIONS, run)


def _conv_options(options):
    if torch.version.cuda and torch.backends.cudnn.enabled and torch.backends.cudnn.is_available():
        return options + (("cudnn", ()),)
    return options


def upsample(x, weight, bias, wide):
    b, _, t = x.shape
    wide = wide or x.dtype == torch.bfloat16
    c = weight.size(1)
    s = weight.size(-1) // 2
    options = (("triton", (64, 64)), ("triton", (128, 64)))
    if not wide and c == 192:
        options += (("triton", (256, 64)),)
    if not wide and c >= 384:
        options += (("triton", (128, 128)),)

    def run(choice):
        if choice[0] == "cudnn":
            return F.conv_transpose2d(
                x.unsqueeze(2), weight, bias, stride=(1, s), padding=(0, s // 2)
            ).squeeze(2)
        y = codec.empty_activation(x, b, t * s, c)
        codec.upsample(x, weight, bias, y, wide, choice[1])
        return y.transpose(1, 2)

    return dispatch(x, ("upsample", b, t, c, s, wide), _conv_options(options), run)


def decoder_conv(x, weight, bias, *, alpha=None, dilation=1, skip=None, wide=False):
    wide = wide or x.dtype == torch.bfloat16
    b, c, t = x.shape
    options = (
        ("triton", (64, 32, 32)),
        ("triton", (128, 32, 32)),
        ("triton", (256, 32, 32) if c == 96 else (128, 64, 32)),
    )
    if c == 192 and skip is not None:
        options += (("triton", (128, 32, 64)),)

    def run(choice):
        if choice[0] == "cudnn":
            # Keep bias rounding and the following Snake or shortcut in one pass.
            h = F.conv2d(
                x.unsqueeze(2),
                weight,
                padding=(0, 0 if skip is not None else 3 * dilation),
                dilation=(1, dilation),
            )
            return codec.snake(h.squeeze(2), alpha, bias, skip)
        y = codec.empty_activation(x, b, t, c).transpose(1, 2)
        codec.decoder_conv(x, weight, bias, alpha, dilation, skip, y, wide, choice[1])
        return y

    signature = ("conv", b, t, c, dilation, skip is not None, wide)
    return dispatch(x, signature, _conv_options(options), run)


def decoder_residual(x, weight, bias, alpha, dilation, proj_weight, proj_bias, skip, *, wide):
    """Apply the seven-tap convolution, Snake, pointwise projection and residual."""
    b, c, t = x.shape
    wide = wide or x.dtype == torch.bfloat16

    def separate():
        h = decoder_conv(x, weight, bias, alpha=alpha, dilation=dilation, wide=wide)
        return decoder_conv(h, proj_weight, proj_bias, skip=skip)

    if c != 96 or b > 65535 or torch.cuda.get_device_capability(x.device)[0] < 9 or _cute() is None:
        return separate()
    inputs = (
        x.transpose(1, 2),
        weight.permute(0, 2, 3, 1),
        bias,
        alpha,
        proj_weight.permute(0, 2, 3, 1),
        proj_bias,
        skip.transpose(1, 2),
    )
    if not _vectorizable(*inputs):
        return separate()

    def run(choice):
        if choice[0] == "conv":
            return separate()
        from .cutedsl.residual import residual

        y = codec.empty_activation(x, b, t, c)
        residual(*inputs, y, dilation, wide)
        return y.transpose(1, 2)

    signature = ("decoder_residual", b, t, c, dilation, wide)
    return dispatch(x, signature, (("conv", ()), ("cutedsl", ())), run)


def duration_modulations(speaker, voice, style, weights, bias):
    def run(choice):
        backend, param = choice
        if backend == "torch":
            return (
                F.linear(speaker, weights[0], bias),
                F.linear(voice, weights[1]),
                F.linear(style, weights[2]),
            )
        return duration.modulations(speaker, voice, style, weights, bias, param[0])

    options = (("torch", ()),)
    if speaker.size(0) == 1:
        options = (("triton", (1,)), ("triton", (2,)), ("triton", (4,)), *options)
    return dispatch(speaker, ("duration_modulation", bias.numel()), options, run)


def duration_readout(predictor, x, residual, gate, mask, units, sources):
    b, t, d = x.shape
    outputs = x.new_empty(3, b, t).unbind()
    options = tuple(("triton", (warps,)) for warps in (4, 2, 1, 8))

    def run(choice):
        (warps,) = choice[1]
        duration.readout(predictor, x, residual, gate, units, outputs, warps)

    dispatch(x, ("duration_readout", b * t, d), options, run)
    return duration.sum_duration(mask, units, sources, outputs)
