"""Offline MXFP8 rounding for calibration."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mx(X, Smooth, Y, count, groups: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + idx, row[:, None] < count, 0.0).to(tl.float32)
    if Smooth is not None:
        x /= tl.load(Smooth + idx % (groups * 32)).to(tl.float32)
    peak = tl.max(tl.abs(x), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(peak / 448.0, 1.0e-20)))
    q = tl.clamp(x * tl.exp2(-exponent)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Y + idx, q.to(tl.float32) * tl.exp2(exponent)[:, None], row[:, None] < count)


def mx(x, smooth=None):
    """Round-trip E4M3 with a dynamic E8M0 scale per 32 adjacent channels."""
    x = x.contiguous()
    assert x.dtype == torch.half and x.size(-1) % 32 == 0
    assert smooth is None or smooth.shape == (x.size(-1),) and smooth.is_contiguous()
    y = torch.empty_like(x)
    count = x.numel() // 32
    _mx[(triton.cdiv(count, 32),)](x, smooth, y, count, x.size(-1) // 32, 32)
    return y
