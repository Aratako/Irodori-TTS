"""MXFP8 activation packing and block-scaled projections for SM12x."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ....devices import has_scaled_mm
from ...tuning.autotune import ProjectionTrial, dispatch
from .mx_scale import quantize_mx
from .mxfp4 import MXFP4

_HAS_SCALED_MM = has_scaled_mm()


@triton.jit
def _store_mx(x, Y, S, row, col, valid, groups: tl.constexpr):
    quant, sf = quantize_mx(x)
    offset = (row * groups + col)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(Y + offset, quant, valid[:, None])
    # A cuBLASLt scale tile covers 128 rows by four 32-element blocks.
    tile = (row // 128) * ((groups + 3) // 4) + col // 4
    scale = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + col % 4
    tl.store(S + scale, sf, valid)
    if groups == 115:
        # TMA zero-fills the final 32 data columns of a 3680-wide input.
        # Their E8M0 factor must be finite even when the buffer is reused.
        tl.store(S + scale + 1, 127, valid & (col == groups - 1))


@triton.jit
def _pack(
    X,
    Y,
    S,
    rows,
    K: tl.constexpr,
    GLU: tl.constexpr,
    BLOCK: tl.constexpr,
    Gate,
    Smooth,
    Center,
    Paired: tl.constexpr,
):
    groups = K // 32
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // groups, i % groups
    valid = row < rows
    offsets = row[:, None] * (2 * K if GLU else K) + col[:, None] * 32 + tl.arange(0, 32)[None, :]
    if Paired:
        offsets += col[:, None] * 32
    x = tl.load(X + offsets, valid[:, None], 0.0).to(tl.float32)
    if Center is not None:
        x -= tl.load(Center + col[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    if GLU:
        gate = tl.load(X + offsets + (32 if Paired else K), valid[:, None], 0.0).to(tl.float32)
        x = x * tl.sigmoid(x) * gate
    if Gate is not None:
        gate = tl.load(Gate + offsets + row[:, None] * 3 * K, valid[:, None], 0.0).to(tl.float32)
        x = (x.to(tl.float16) * tl.sigmoid(gate).to(tl.float16)).to(tl.float32)

    if Smooth is not None:
        x = x / tl.load(Smooth + col[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    _store_mx(x, Y, S, row, col, valid, groups)


def _mx_buffers(x, k):
    m = x.numel() // x.shape[-1]
    data = torch.empty((triton.cdiv(m, 16) * 16, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        triton.cdiv(m, 128) * triton.cdiv(k, 128) * 512, dtype=torch.uint8, device=x.device
    )
    return data, scales


def pack(x, glu=False, gate=None, smooth=None, *, for_export=False, center=None, paired=False):
    """Row-major E4M3 and cuBLASLt swizzled E8M0 block scales."""
    k = x.shape[-1] // (2 if glu else 1)
    assert x.is_contiguous() and k % 32 == 0
    if gate is not None:
        assert not glu and gate.shape == x.shape and gate.stride(-2) == 4 * k
    m = x.numel() // x.shape[-1]
    data, scales = _mx_buffers(x, k)
    if for_export:
        # Unused scale slots in partial tiles are part of the serialized buffer.
        scales.fill_(127)
    # The smoothed SwiGLU reads two projections and a scale per element.
    # A smaller group tile keeps the three streams in registers.
    block, warps = (16, 1) if glu and smooth is not None and k == 3680 else (32, 4)
    _pack[(triton.cdiv(m * (k // 32), block),)](
        x, data, scales, m, k, glu, block, gate, smooth, center, paired, num_warps=warps
    )
    return data, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _transform_pack(
    X,
    Gate,
    Smooth,
    Perm,
    Rotation,
    Y,
    S,
    Rows,
    K: tl.constexpr,
    GLU: tl.constexpr,
    M: tl.constexpr,
    Width: tl.constexpr = 1,
    Paired: tl.constexpr = False,
):
    # Each program reuses one calibrated 32x32 basis across several tokens.
    group = tl.program_id(0)
    row = tl.program_id(1) * M + tl.arange(0, M)
    d = tl.arange(0, 32)
    col = group * 32 + d
    src = col
    if Perm is not None:
        src = tl.load(Perm + col)
        if Width > 1:
            src = tl.max_contiguous(tl.multiple_of(src, Width), Width)
    idx = row[:, None] * (2 * K if GLU else K) + src[None, :]
    if Paired:
        idx += group * 32
    x = tl.load(X + idx, row[:, None] < Rows, 0.0)
    if GLU:
        gate = tl.load(X + idx + (32 if Paired else K), row[:, None] < Rows, 0.0)
        v = x.to(tl.float32)
        x = (v * tl.sigmoid(v) * gate.to(tl.float32)).to(tl.float16)
    if Gate is not None:
        gate = tl.load(Gate + idx + row[:, None] * 3 * K, row[:, None] < Rows, 0.0)
        x *= tl.sigmoid(gate.to(tl.float32)).to(tl.float16)
    if Smooth is not None:
        x = (x.to(tl.float32) / tl.load(Smooth + col)[None, :].to(tl.float32)).to(tl.float16)
    if Rotation is not None:
        r = tl.load(Rotation + group * 1024 + d[:, None] * 32 + d[None, :])
        x = tl.dot(x, r).to(tl.float16)
    _store_mx(x.to(tl.float32), Y, S, row, group, row < Rows, K // 32)


def _transformed(weight):
    return isinstance(weight, MXFP4) and weight.transformed


def _smoothing(weight, k):
    if isinstance(weight, MXFP4):
        assert weight.smooth is None or weight.smooth.numel() == k
        return weight.smooth
    assert weight[0].size(1) == k
    return weight[2] if len(weight) == 3 else None


def activation(x, weight, glu=False, gate=None, b12x=False, *, paired=False):
    if isinstance(x, tuple):
        a, sa, shape = x
    elif _transformed(weight):
        shape = x.shape
        k = x.size(-1) // (2 if glu else 1)
        assert x.is_contiguous() and (weight.smooth is None or k == weight.smooth.numel())
        m = x.numel() // x.size(-1)
        a, sa = _mx_buffers(x, k)
        block, warps = (32, 1) if glu and weight.perm is None else (64, 2)
        _transform_pack[(k // 32, triton.cdiv(m, block))](
            x,
            gate,
            weight.smooth,
            weight.perm,
            weight.rotation,
            a,
            sa,
            m,
            k,
            glu,
            block,
            weight.perm_width,
            paired,
            num_warps=warps,
        )
        sa = sa.view(torch.float8_e8m0fnu)
    else:
        smooth = _smoothing(weight, x.size(-1) // (2 if glu else 1))
        if (
            glu
            and gate is None
            and (b12x or isinstance(weight, MXFP4))
            and smooth is not None
            and smooth.shape == (3680,)
            and x.size(-1) == 7360
            and x.dtype == smooth.dtype == torch.half
            and x.is_contiguous()
            and smooth.is_contiguous()
            and x.data_ptr() % 16 == smooth.data_ptr() % 16 == 0
        ):
            from ...cutedsl.sm12x.swiglu import pack as cute_pack

            def pack_glu(choice):
                threads = choice[1][0] if choice[1] else 0
                if threads:
                    return cute_pack(x, smooth, threads, paired)
                return pack(x, glu=True, smooth=smooth, paired=paired)

            a, sa = dispatch(
                x,
                ("mx_swiglu", x.numel() // 7360),
                (("triton", ()), ("cutedsl", (64,)), ("cutedsl", (128,))),
                pack_glu,
            )
        else:
            a, sa = pack(x, glu, gate, smooth, paired=paired)
        shape = x.shape
    return a, sa, shape


def project(x, weight, glu=False, gate=None, b12x=False):
    a, sa, shape = activation(x, weight, glu, gate, b12x)
    if isinstance(weight, MXFP4):
        from .mxfp4 import gemm

        y = gemm(a, sa, weight)
        return y[: shape[:-1].numel()].view(*shape[:-1], -1)
    w, sw = weight[:2]

    def run(choice, operands=(w, sw)):
        w, sw = operands
        if choice[0] == "cutedsl":
            from .projection import project as tiled

            return tiled(a, w, sa, sw, choice[1])
        block = F.ScalingType.BlockWise1x32
        layout = F.SwizzleType.SWIZZLE_32_4_4
        return F.scaled_mm(a, w.T, sa, block, sw, block, layout, layout, output_dtype=torch.float16)

    if b12x:
        dims = (a.size(0), *w.shape)
        from .projection import candidates

        choices = candidates(*dims)
        if _HAS_SCALED_MM:
            choices = (("torch", ()),) + choices
        y = dispatch(
            a,
            ("mxfp8", *dims),
            choices,
            run,
            trial=ProjectionTrial(run, (w, sw), dims[0]),
        )
    elif _HAS_SCALED_MM:
        y = run(("torch", ()))
    else:
        raise RuntimeError("MXFP8 needs torch.nn.functional.scaled_mm or CUDA 13 with CuTe DSL")
    return y[: shape[:-1].numel()].view(*shape[:-1], -1)


def gate_up(h, up, down, basis):
    """Compare the complete gate/up and activation pack with its fused epilogue."""
    a, sa, shape = activation(h, up, b12x=True)
    operands = up[:2]
    mx4 = isinstance(up, MXFP4)

    def run(choice, pair=operands):
        if choice[0] == "cutedsl":
            from ...cutedsl.sm12x.b12x import swiglu

            return swiglu(a, pair[0], sa, pair[1], basis)
        weight = MXFP4(*pair, None) if mx4 else pair
        x = project((a, sa, shape), weight, b12x=True)
        return activation(x, down, glu=True, b12x=True, paired=True)[:2]

    m = a.size(0)
    y, sy = dispatch(
        a,
        ("mx_mlp", m, mx4),
        (("gemm", ()), ("cutedsl", ())),
        run,
        trial=ProjectionTrial(run, operands, m),
    )
    return y, sy, shape
