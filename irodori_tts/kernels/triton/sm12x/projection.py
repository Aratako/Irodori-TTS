"""Fixed-order reduction of SM12x split-K projection tiles."""

import torch
import triton
import triton.language as tl

from ... import require_sm12x


@triton.jit
def _combine(X, Y, size, PARTS: tl.constexpr):
    pos = tl.program_id(0) * 512 + tl.arange(0, 512)
    acc = tl.full((512,), 0.0, tl.float32)
    for p in tl.static_range(PARTS):
        acc += tl.load(X + p * size + pos, pos < size, 0.0).to(tl.float32)
    tl.store(Y + pos, acc, pos < size)


def combine(result):
    require_sm12x(result.device)
    # Read FP16 partials in a fixed order, with one rounding after the sum.
    parts, m, n = result.shape
    y = torch.empty_like(result[0])
    _combine[(triton.cdiv(m * n, 512),)](result, y, m * n, parts)
    return y
