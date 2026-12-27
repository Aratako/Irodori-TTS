"""Select and tune FP16 and BF16 model and codec kernels for each input layout."""

from functools import cache
from importlib.util import find_spec

import torch
import torch.nn.functional as F

from . import blas, fa3, fa4
from .flash import FLASH_DTYPES, disabled, is_blackwell, is_hopper
from .triton.shared import attention as triton_attention
from .triton.shared import codec, duration, gemm
from .triton.shared.norm import gated_product
from .triton.shared.norm import modulated_rms as triton_modulated_rms
from .triton.shared.norm import norm_rope as triton_norm_rope
from .triton.shared.norm import qk as triton_qk
from .triton.shared.qkvg import project as triton_qkvg
from .triton.shared.swiglu import swiglu as triton_swiglu
from .tuning import (
    HOPPER_GLU_LIMITS,
    HOPPER_LONG_PAGED,
    SM10X_CLUSTER_TILE,
    SM10X_SINGLE_LIMITS,
    SM10X_SINGLE_TILES,
    SM10X_WIDE_MIN,
    projection_orders,
)
from .tuning.autotune import ProjectionTrial, dispatch
from .tuning.profile import projection_options, split_order
from .workspace import empty_activation

# Both vector kernels use the same CuTe thread counts.
_VECTOR_OPTIONS = (("triton", ()), ("cutedsl", (64,)), ("cutedsl", (128,)))


@cache
def _cute():
    if find_spec("cutlass") is None or find_spec("tvm_ffi") is None:
        return None
    from .cutedsl.shared import fusions as cute_fusions

    return cute_fusions


def _vectorizable(first, *others):
    return first.dtype in (torch.float16, torch.bfloat16) and all(
        t.dtype == first.dtype
        and t.device == first.device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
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
    if sm10x_cute(x.device):
        options = options[1:]
    elif fp16_accum and blas.available():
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
        or (x.numel() // 1280 + 192) * 3680 >= 2**31
        or not _vectorizable(x, weight)
    ):
        return separate()

    def run(choice):
        backend = choice[0]
        tile, n_first = split_order("swiglu", choice)
        if backend == "gemm":
            return separate()
        if backend == "cutedsl":
            from .cutedsl.shared.gemm import swiglu as cute_swiglu

            return cute_swiglu(x, weight, tile, fp16_accum=fp16_accum, n_first=n_first)
        if backend == "cutedsl_tma":
            from .cutedsl.sm12x.gemm_tma import linear

            return linear(x, weight, tile, glu=True, n_first=n_first)
        if backend == "triton_tma":
            from .triton.sm12x.projections_tma import swiglu as tma_swiglu

            return tma_swiglu(x, weight, tile, fp16_accum=fp16_accum)
        return triton_swiglu(x, weight, tile, fp16_accum=fp16_accum)

    options = _swiglu_options(x.device, fp16_accum)
    options = projection_options("swiglu", options, projection_orders(x, 7360))
    return dispatch(x, ("swiglu", x.numel() // 1280, fp16_accum), options, run)


@cache
def _hopper_orders(device, rows):
    # Short grids are wave-limited, not cache-limited.
    if rows <= HOPPER_GLU_LIMITS[-1]:
        return (0,)
    # Both projections read the same 1280-wide FP16/BF16 activation layout.
    # Prefer column reuse once X competes with weights and stores for L2,
    # but only rule out row-first when X alone fills the cache.
    x_bytes = rows * 1280 * 2
    l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
    if x_bytes >= l2_bytes:
        return (1,)
    return (1, 0) if 3 * x_bytes >= l2_bytes else (0, 1)


@cache
def _hopper_glu_tiles(device, rows, *, fused=True):
    orders = _hopper_orders(device, rows)
    shapes = _hopper_glu_shapes(rows, fused, orders[0])
    return tuple((*tile, order) for order in orders for tile in shapes)


def _hopper_glu_shapes(rows, fused, column_first):
    # Match the short grids to 132 SMs. Each CTA in the paired schedules
    # produces two adjacent tiles, alternating between consumer warpgroups.
    # The unfused 42 KiB epilogue needs one of the five operand stages.
    large = (192, 112, 5 if fused else 4)
    if rows <= HOPPER_GLU_LIMITS[-1]:
        tiles = (
            (64, 112, 8),
            (64, 176, 7),
            (128, 112, 7),
            (128, 176, 5),
            (128, 112, 5),
            (128, 144, 5),
            large,
        )
        return (
            next(tile for end, tile in zip(HOPPER_GLU_LIMITS, tiles, strict=True) if rows <= end),
        )
    # For multiple waves compare two resident CTAs against wider tiles.
    narrow = ((128, 112, 3), (128, 128, 3))
    return (*(narrow[::-1] if column_first else narrow), (128, 224, 4), (128, 144, 5), large)


def hopper_cute(device):
    return is_hopper(device) and _cute() is not None


def sm10x_cute(device):
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] == 10
        and _cute() is not None
    )


@cache
def _sm10x_options(rows, glu):
    limits = SM10X_SINGLE_LIMITS["swiglu" if glu else "qkvg"]
    native = ()
    for limit, tile in zip(limits, SM10X_SINGLE_TILES, strict=True):
        if rows <= limit:
            native = (("sm10x_cute", tile),)
            break
    if rows > limits[0]:
        native += (("sm10x_cute", SM10X_CLUSTER_TILE),)
    if rows >= SM10X_WIDE_MIN:
        native += (("sm10x_cute", (256, 6)),)
    return native


def packed_swiglu(x, weight):
    """Keep the FlashAttention graph's FP32 accumulation and joined weight layout."""

    def separate(w):
        return gated_product(*F.linear(x, w).chunk(2, -1), silu=True)

    if not (
        weight.shape == (7360, 1280)
        and x.size(-1) == 1280
        and 0 < x.numel() // 1280 * 3680 < 2**31
        and x.device == weight.device
        and (hopper_cute(x.device) or sm10x_cute(x.device))
        and _vectorizable(x, weight)
    ):
        return separate(weight)

    rows = x.numel() // 1280
    if sm10x_cute(x.device):
        from .cutedsl.sm10x.projection import project

        options = _sm10x_options(rows, True)
    else:
        from .cutedsl.sm90.projection import project

        tiles = _hopper_glu_tiles(x.device, rows)
        options = tuple(("sm90_cute", tile) for tile in tiles) + (("gemm", ()),)

    def run(choice, w=weight):
        backend, tile = choice
        return separate(w) if backend == "gemm" else project(x, w, tile)

    return dispatch(
        x, ("swiglu", rows, False), options, run, trial=ProjectionTrial(run, weight, rows)
    )


def modulated_rms(x, shift, scale, eps, update=None, gate=None):
    dim = x.size(-1)
    if (
        dim != 1280
        or not 0 < x.numel() < 2**31
        or not (hopper_cute(x.device) or sm10x_cute(x.device))
        or not _vectorizable(x, scale, *(t for t in (shift, update, gate) if t is not None))
    ):
        return triton_modulated_rms(x, shift, scale, eps, update, gate)

    from .cutedsl.sm90_plus import norm

    if sm10x_cute(x.device):
        # Preserve the packed Triton reduction tree across all guidance phases.
        return norm.modulated_rms(x, shift, scale, eps, update, gate, num_warps=4)

    def run(choice, residual=x):
        return norm.modulated_rms(residual, shift, scale, eps, update, gate, num_warps=choice[1][0])

    # A timing run can replay the update many times. Only the winning launch
    # may write the live residual, and cache hits must not allocate scratch.
    scratch = None

    def trial(choice):
        nonlocal scratch
        if scratch is None:
            scratch = x.clone()
        return run(choice, scratch)

    signature = ("modulated_rms", x.numel() // dim, dim, update is not None, gate is not None)
    options = (("cutedsl", (5,)), ("cutedsl", (4,)), ("cutedsl", (2,)))
    return dispatch(x, signature, options, run, trial=trial if update is not None else None)


def final_norm(layer, residual, update, gate):
    if (
        residual.size(-1) == 1280
        and 0 < residual.numel() < 2**31
        and gate.numel() == 1280
        and (hopper_cute(residual.device) or sm10x_cute(residual.device))
        and _vectorizable(residual, update, gate, layer.weight)
    ):
        from .cutedsl.sm90_plus import norm

        return norm.final_norm(layer, residual, update, gate)
    return layer(residual + gate * update)


@cache
def _hopper_qkvg_options(device, rows):
    # 128 columns cover two full heads and divide each of the four projections.
    orders = _hopper_orders(device, rows)
    native = tuple(
        ("sm90_cute", (128, 128, stages, order)) for order in orders for stages in (3, 6)
    )
    gemm = (("gemm", ()),)
    return native + gemm if orders[0] else gemm + native


def _packed_layout(x, attn, cos, sin, keys, values):
    rows = x.size(1)
    return (
        (attn.heads, attn.head_dim) == (20, 64)
        and x.shape == (1, rows, 1280)
        # Fused QKVG writes four separate 1280-wide matrices.
        and 0 < rows * 1280 < 2**31
        and (hopper_cute(x.device) or sm10x_cute(x.device))
        and _vectorizable(x, keys, values, attn.q_norm.weight, attn.k_norm.weight)
        and all(
            t.dtype == torch.float32 and t.is_contiguous() and not t.data_ptr() % 16
            for t in (cos, sin)
        )
    )


def projected_attention(x, weight, attn, cos, sin, layout, layer):
    # One cluster per sequence and head. Exclude the padding sequence and
    # keep each of the two possible query tiles within one SM wave.
    sequences = len(layout.counts) - 1
    if (
        layout.native
        and sm10x_cute(x.device)
        and layout.max_q <= 256
        and sequences * ((layout.max_q + 127) // 128) <= 7
        and layout.pages.size(-1) - layout.restore.size(1) <= 128
        and layout.keys.numel() < 2**31
        and weight is not None
        and weight.shape == (5120, 1280)
        and _vectorizable(x, weight)
        and _packed_layout(x, attn, cos, sin, layout.keys, layout.values)
    ):
        from .cutedsl.sm10x.joint import projected_attention as joint

        return joint(x, weight, attn, cos, sin, layout, layer)

    q, gate = packed_qkvg(x, weight, attn, cos, sin, layout.keys, layout.values)
    q = q.view(x.size(1), attn.heads, attn.head_dim)
    return paged_attention(q, layout, layer, gate).reshape_as(x)


def packed_qkvg(x, weight, attn, cos, sin, keys, values):
    """Write only the frame prefix of the paged K/V buffers; return Q and the live gate."""
    rows = x.size(1)
    cute = _packed_layout(x, attn, cos, sin, keys, values)
    if cute and hopper_cute(x.device):
        from .cutedsl.sm90.norm import norm_rope
    else:
        norm_rope = triton_norm_rope
    if cute:
        keys, values = keys[:rows], values[:rows]

    def run(choice, w=weight):
        if choice[0] != "gemm":
            return qkvg(x, w, choice[1], attn, cos, sin, keys, values)
        if w is None:
            q, k, v, gate = attn.wq(x), attn.wk(x), attn.wv(x), attn.gate(x)
        else:
            q, k, v, gate = F.linear(x, w).chunk(4, dim=-1)
        norm_rope(q, k, attn, cos, sin, v, keys, values)
        return q, gate

    if not cute or weight is None or weight.shape != (5120, 1280) or not _vectorizable(x, weight):
        return run(("gemm", ()))
    if sm10x_cute(x.device):
        from .cutedsl.sm10x.projection import qkvg

        options = _sm10x_options(rows, False)
    else:
        from .cutedsl.sm90.projection import qkvg

        options = _hopper_qkvg_options(x.device, rows)
    return dispatch(
        x, ("qkvg", rows, False), options, run, trial=ProjectionTrial(run, weight, rows)
    )


def native_paged(device, dtype, heads, dim):
    return (
        (heads, dim) == (20, 64)
        and dtype in FLASH_DTYPES
        and (sm10x_cute(device) or (hopper_cute(device) and not disabled()))
    )


_PAGED_OPTIONS = tuple(("cutedsl", (n,)) for n in (112, 96, 64, 80, 128))
_LONG_PAGED_OPTIONS = tuple(("cutedsl", (n,)) for n in (64, 96, 112, 80, 128))


def paged_attention(q, layout, layer, gate=None):
    """Use the backend selected when the graph prepared the page tables."""
    if not layout.native:
        flash = fa4 if is_blackwell(q.device) else fa3
        y = flash.paged(q, layout, layer)
        if gate is None:
            return y
        return gated_product(gate, y.reshape_as(gate)).view_as(y)

    if is_blackwell(q.device):
        from .cutedsl.sm10x import attention as sm10x

        return sm10x.paged(q, layout, layer, gate)

    from .cutedsl.sm90 import attention as sm90

    def run(choice):
        return sm90.paged(q, layout, layer, gate, n=choice[1][0])

    signature = _paged_signature(q, layout, gated=gate is not None, fp16_accum=False)
    options = _LONG_PAGED_OPTIONS if layout.max_q >= HOPPER_LONG_PAGED else _PAGED_OPTIONS
    return dispatch(q, signature, options, run)


def qk(x, attn, positions, kv=None):
    assert positions.numel() == x.size(0) * x.size(1)
    # The fused candidate stages V into the preallocated graph cache.
    if (
        kv is None
        or x.numel() >= 2**31
        or positions.dtype != torch.long
        or not _vectorizable(x, *kv, attn.q_norm.weight, attn.k_norm.weight)
    ):
        return triton_qk(x, attn, positions, kv)
    cute = _cute()
    if cute is None:
        return triton_qk(x, attn, positions, kv)

    def run(choice):
        backend, param = choice
        if backend == "cutedsl":
            return cute.qk(x, attn, positions, kv, param[0])
        return triton_qk(x, attn, positions, kv)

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


def qkvg(x, weight, attn, positions, kv, *, fp16_accum, deterministic=False):
    """Return Q, K and either a compact gate or the complete joined projection."""
    m = x.size(0) * x.size(1)
    assert positions.numel() == m
    if kv is not None:
        # Only the contiguous frame prefix is writable by the projection.
        kv = kv[0][:m], kv[1][:m]
    half = fp16_accum and x.dtype == torch.float16

    def run(choice, weight=weight):
        backend = choice[0]
        tile, n_first = split_order("qkvg", choice)
        if backend == "gemm":
            combined = half_linear(x, weight, fp16_accum=half, deterministic=deterministic)
            q, k = qk(combined, attn, positions, kv)
            return q, k, combined
        if backend == "cutedsl":
            from .cutedsl.sm12x.gemm import qkvg as cute_qkvg

            q, gate = cute_qkvg(x, weight, attn, positions, kv, tile, n_first=n_first)
            return q, kv[0], gate
        if backend == "triton_tma":
            from .triton.sm12x.projections_tma import qkvg as launch
        else:
            launch = triton_qkvg
        q, gate = launch(x, weight, attn, positions, kv, tile, fp16_accum=half)
        return q, kv[0], gate

    if (
        kv is None
        or x.size(-1) != 1280
        or weight.shape != (5120, 1280)
        or (m + 192) * 1280 >= 2**31
        or positions.dtype != torch.long
        or not _vectorizable(x, weight, *kv, attn.q_norm.weight, attn.k_norm.weight)
    ):
        return run(("gemm", ()))
    options = _qkvg_options(x.device, half)
    return dispatch(
        x,
        ("qkvg", m, half),
        projection_options("qkvg", options, projection_orders(x, 5120)),
        run,
        trial=ProjectionTrial(run, weight, m),
    )


_ATTENTION_OPTIONS = (("triton", (32, 2, 2)), ("triton", (64, 4, 2)), ("triton", (64, 4, 3)))


def _paged_signature(q, layout, *, gated, fp16_accum):
    # Live counts change on replay. Only graph capacities identify a launch.
    return (
        "paged_attention",
        layout.restore.size(0),
        layout.max_q,
        layout.pages.size(-1),
        len(q),
        gated,
        fp16_accum,
    )


def warp_paged_attention(q, layout, layer, combined, fp16_accum):
    """Tune warp-level attention over the same pages as the SM90 and FlashAttention paths."""
    half = fp16_accum and q.dtype == torch.float16
    options = _ATTENTION_OPTIONS
    if (
        combined.numel() < 2**31
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and _cute() is not None
    ):
        options += (("cutedsl", (32,)), ("cutedsl", (64,)))
    y = q.new_empty(1, len(q), 1280)
    gate = combined[..., -1280:]

    def run(choice):
        backend, param = choice
        if backend == "cutedsl":
            from .cutedsl.shared import attention as cute_attention

            return cute_attention.paged(q, layout, layer, gate, y, n=param[0], fp16_accum=half)
        return triton_attention.paged(q, layout, layer, gate, y, param, half)

    signature = _paged_signature(q, layout, gated=True, fp16_accum=half)
    return dispatch(q, signature, options, run)


def latent_attention(combined, attn, factors, mask):
    q, k, v = triton_attention.latent_qkv(combined, attn, factors)
    return encoder_attention(q, k, v, mask, combined)


def encoder_attention(q, k, v, mask, combined):
    b, t, heads, dim = q.shape
    y = q.new_empty(b, t, heads * dim)

    def run(choice):
        return triton_attention.gated_attention(
            q, k, v, mask, combined[..., -heads * dim :], y, choice[1]
        )

    return dispatch(q, ("attention", b, t, k.size(1), heads), _ATTENTION_OPTIONS, run)


def snake(x, alpha, bias=None, skip=None):
    if not x.numel():
        return torch.empty_like(x)
    h = x.transpose(1, 2)
    c = h.size(-1)
    hopper = is_hopper(x.device)
    if (
        skip is not None
        or not (c == 768 or (hopper and c in (96, 192, 384, 1536)))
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

    options = (("cutedsl", (128,)), ("cutedsl", (256,))) if hopper else _VECTOR_OPTIONS
    return dispatch(x, ("snake", h.numel() // c, c, bias is not None), options, run)


def _conv_options(options):
    if torch.version.cuda and torch.backends.cudnn.enabled and torch.backends.cudnn.is_available():
        return options + (("cudnn", ()),)
    return options


def _codec_tma_shape(x):
    # TMA uses signed 32-bit tile coordinates and a byte stride below 2**40.
    return x.size(2) < 2**31 - 256 and x.size(1) * x.size(2) < 2**39


def _hopper_codec(x):
    return hopper_cute(x.device) and _codec_tma_shape(x)


def _sm10x_decoder(x, dilation):
    return (
        dilation in (1, 3, 9)
        and x.size(0) <= 65535
        and _codec_tma_shape(x)
        and sm10x_cute(x.device)
    )


def _post_snake(y, alpha):
    return y if alpha is None else (y, snake(y, alpha))


def _decoder_dispatch(x, signature, options, run, backend, next_alpha, skip=None):
    if next_alpha is None:
        return dispatch(x, (*signature, False), options, run)

    fuse = _vectorizable(x.transpose(1, 2), next_alpha)

    def activated(choice):
        if fuse and choice[0] == backend:
            return run(choice, next_alpha)
        return _post_snake(run(choice), next_alpha)

    # Time the entire epilogue, including a separate Snake when needed.
    # Only the winning residual may overwrite the live shortcut.
    scratch = None

    def trial(choice):
        nonlocal scratch
        if skip is None or not fuse or choice[0] != backend:
            return activated(choice)
        if scratch is None:
            scratch = skip.clone()
        return run(choice, next_alpha, shortcut=scratch)

    return dispatch(x, (*signature, True), options, activated, trial=trial)


def upsample(x, weight, bias, wide, *, next_alpha=None):
    b, _, t = x.shape
    wide = wide or x.dtype == torch.bfloat16
    c = weight.size(1)
    s = weight.size(-1) // 2
    if not x.numel():
        return _post_snake(x.new_empty(b, c, t * s), next_alpha)
    if (
        _hopper_codec(x)
        and t * x.size(1) < 2**31
        and _vectorizable(x.transpose(1, 2), weight.permute(0, 2, 3, 1))
    ):
        # The short 768-channel stage needs more parallelism. In the middle
        # stages 192 rows can remove a partial wave of CTAs on a 132-SM GPU.
        if c == 96:
            options = (("cutedsl", (128, 64)),)
        elif c == 768:
            options = (("cutedsl", (128, 128)), ("cutedsl", (64, 128)))
        else:
            options = (("cutedsl", (128, 128)), ("cutedsl", (192, 128)))
    else:
        options = (("triton", (64, 64)), ("triton", (128, 64)))
        if not wide and c == 192:
            options += (("triton", (256, 64)),)
        if not wide and c >= 384:
            options += (("triton", (128, 128)),)
        if not sm10x_cute(x.device):
            options = _conv_options(options)

    def run(choice, post=None):
        if choice[0] == "cudnn":
            return F.conv_transpose2d(
                x.unsqueeze(2), weight, bias, stride=(1, s), padding=(0, s // 2)
            ).squeeze(2)
        y = empty_activation(x, b, t * s, c)
        if choice[0] == "cutedsl":
            from .cutedsl.sm90.upsample import upsample as launch

            if post is not None:
                activated = empty_activation(x, b, t * s, c)
                launch(x, weight, bias, y, wide, choice[1], post, activated)
                return y.transpose(1, 2), activated.transpose(1, 2)
        else:
            launch = codec.upsample
        launch(x, weight, bias, y, wide, choice[1])
        return y.transpose(1, 2)

    signature = ("upsample", b, t, c, s, wide)
    return _decoder_dispatch(x, signature, options, run, "cutedsl", next_alpha)


# Whole channel tiles avoid a masked WGMMA tail or padded intermediates.
_HOPPER_CONV_OPTIONS = {
    96: (("cutedsl", (128, 96, 32)),),
    192: (("cutedsl", (128, 192, 64)), ("cutedsl", (128, 96, 64))),
    384: (("cutedsl", (128, 128, 64)), ("cutedsl", (128, 192, 64))),
    # The first stage spans a fraction of a wave up to several waves.
    # 192x96 fits 3,000 frames in 128 CTAs; 192x192 fits 18,000 in 376.
    768: tuple(
        ("cutedsl", (m, n, 64))
        for m, n in ((128, 96), (64, 64), (192, 96), (128, 128), (256, 128), (192, 192))
    ),
}


_SM10X_CONV_TILES = {96: (256, 96, 96), 192: (256, 192, 64), 384: (256, 192, 64)}


def decoder_conv(x, weight, bias, *, alpha=None, dilation=1, skip=None, wide=False):
    wide = wide or x.dtype == torch.bfloat16
    b, c, t = x.shape
    if not x.numel():
        return torch.empty_like(x)
    native = (
        c in _SM10X_CONV_TILES
        and _sm10x_decoder(x, dilation)
        and ((skip is None) != (alpha is None))
        and _vectorizable(
            x.transpose(1, 2),
            weight.permute(0, 2, 3, 1),
            bias,
            alpha if skip is None else skip.transpose(1, 2),
        )
    )
    if (
        _hopper_codec(x)
        and c in _HOPPER_CONV_OPTIONS
        and _vectorizable(
            x.transpose(1, 2),
            weight.permute(0, 2, 3, 1),
            bias,
            alpha if skip is None else skip.transpose(1, 2),
        )
    ):
        options = _HOPPER_CONV_OPTIONS[c]
        if c == 768 and alpha is not None and dilation <= 3 and t <= 2048:
            options += (("cutedsl", (64, 96, 64)), ("cutedsl", (64, 128, 64)))
    else:
        options = (
            ("triton", (64, 32, 32)),
            ("triton", (128, 32, 32)),
            ("triton", (256, 32, 32) if c == 96 else (128, 64, 32)),
        )
        if c == 192 and skip is not None:
            options += (("triton", (128, 32, 64)),)
        if native:
            # tcgen05 uses FP32 accumulators. Retain the narrow Triton
            # default when the caller opts into FP16 accumulation.
            choice = (("cutedsl", _SM10X_CONV_TILES[c]),)
            options = choice + options if wide else options + choice
        # The direct cuDNN plan can cost hundreds of milliseconds per
        # launch at these two dilated stages, even during autotuning.
        if not native and not (dilation == 9 and c in (192, 768) and is_hopper(x.device)):
            options = _conv_options(options)

    def run(choice):
        if choice[0] == "cudnn":
            # Keep bias rounding and the following Snake or shortcut in one pass.
            h = F.conv2d(
                x.unsqueeze(2),
                weight,
                padding=(0, 0 if skip is not None else 3 * dilation),
                dilation=(1, dilation),
            )
            return snake(h.squeeze(2), alpha, bias, skip)
        y = empty_activation(x, b, t, c)
        if choice[0] == "cutedsl" and native:
            from .cutedsl.sm10x.codec import conv

            conv(x, weight, bias, alpha, dilation, y, choice[1], skip=skip)
        elif choice[0] == "cutedsl":
            from .cutedsl.sm90.codec import conv

            conv(x, weight, bias, alpha, dilation, skip, y, wide, choice[1])
        else:
            codec.decoder_conv(x, weight, bias, alpha, dilation, skip, y, wide, choice[1])
        return y.transpose(1, 2)

    signature = ("conv", b, t, c, dilation, skip is not None, wide)
    return dispatch(x, signature, options, run)


def decoder_residual(
    x, weight, bias, alpha, dilation, proj_weight, proj_bias, skip, *, wide, next_alpha=None
):
    """Apply the seven-tap convolution, Snake, pointwise projection and residual.

    With next_alpha, consume a private skip buffer and return both the new
    shortcut and the activated input to the next residual.
    """
    b, c, t = x.shape
    if not x.numel():
        return _post_snake(torch.empty_like(x), next_alpha)
    wide = wide or x.dtype == torch.bfloat16

    def separate():
        h = decoder_conv(x, weight, bias, alpha=alpha, dilation=dilation, wide=wide)
        return decoder_conv(h, proj_weight, proj_bias, skip=skip)

    if c not in (96, 192) or b > 65535 or torch.cuda.get_device_capability(x.device)[0] < 9:
        return _post_snake(separate(), next_alpha)
    backend = "sm90_cute"
    if _hopper_codec(x) and dilation in (1, 3, 9):
        tiles = (192, 128) if c == 96 else (192,)
        options = tuple((backend, (rows,)) for rows in tiles) + (("conv", ()),)
    elif _sm10x_decoder(x, dilation):
        backend = "sm10x_cute"
        options = ((backend, (256,)), ("conv", ()))
        if c == 96:
            options += (("cutedsl", ()),)
    elif c == 96 and _cute() is not None:
        options = (("conv", ()), ("cutedsl", ()))
    else:
        return _post_snake(separate(), next_alpha)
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
        return _post_snake(separate(), next_alpha)

    def run(choice, post=None, *, shortcut=skip):
        if choice[0] == "conv":
            return separate()
        y = empty_activation(x, b, t, c)
        if choice[0] == "sm10x_cute":
            from .cutedsl.sm10x.codec import conv

            conv(
                x,
                weight,
                bias,
                alpha,
                dilation,
                y,
                (choice[1][0], c, 96 if c == 96 else 64),
                proj_weight,
                proj_bias,
                shortcut,
                post,
            )
        elif choice[0] == "sm90_cute":
            from .cutedsl.sm90 import codec as sm90_codec

            sm90_codec.conv(
                x,
                weight,
                bias,
                alpha,
                dilation,
                shortcut,
                y,
                wide,
                (choice[1][0], c, 64 if c == 192 else 32),
                proj_weight,
                proj_bias,
                post,
            )
        else:
            from .cutedsl.sm90_plus.residual import residual

            residual(*inputs, y, dilation, wide)
        if post is not None:
            return shortcut, y.transpose(1, 2)
        return y.transpose(1, 2)

    signature = ("decoder_residual", b, t, c, dilation, wide)
    return _decoder_dispatch(x, signature, options, run, backend, next_alpha, skip)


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
        tiles = (("triton", (1,)), ("triton", (2,)), ("triton", (4,)))
        options = tiles if sm10x_cute(speaker.device) else tiles + options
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
