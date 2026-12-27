"""MXFP8 activation and weight packing for Blackwell."""

import torch
import triton
import triton.language as tl

from ...mx_layout import mx_buffers
from .mx_scale import quantize_mx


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


def pack(x, glu=False, gate=None, smooth=None, *, for_export=False, center=None, paired=False):
    """Row-major E4M3 and cuBLASLt swizzled E8M0 block scales."""
    k = x.shape[-1] // (2 if glu else 1)
    assert x.is_contiguous() and k % 32 == 0
    if gate is not None:
        assert not glu and gate.shape == x.shape and gate.stride(-2) == 4 * k
    m = x.numel() // x.shape[-1]
    if x.numel() * (4 if gate is not None else 1) >= 2**31:
        raise ValueError("MXFP8 packing exceeds 32-bit indexing. Reduce the batch size.")
    data, scales = mx_buffers(x, k)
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
