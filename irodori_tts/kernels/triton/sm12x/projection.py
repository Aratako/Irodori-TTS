"""Dispatch block-scaled projection tiles and combine independent K partitions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _combine(X, Y, size, PARTS: tl.constexpr):
    pos = tl.program_id(0) * 512 + tl.arange(0, 512)
    acc = tl.full((512,), 0.0, tl.float32)
    for p in tl.static_range(PARTS):
        acc += tl.load(X + p * size + pos, pos < size, 0.0).to(tl.float32)
    tl.store(Y + pos, acc, pos < size)


def candidates(m, n, k):
    # M, N, warp rows and columns, stages, K unroll, N-first traversal, K partitions.
    tiles = [(64,), (128,), (64, 128, 2, 2, 3, 4, 0, 1), (128, 128, 2, 2, 2, 2, 0, 1)]
    if m <= 768:
        tiles.append((64, 64, 2, 2, 4, 2, 1, 1))
    if m <= 128:
        tiles.append((32, 64, 2, 2, 4, 2, 1, 1))
    if m <= 256 and n <= 1280 and k >= 1280:
        if m <= 128:
            tiles.append((64, 64, 2, 2, 4, 2, 1, 2))
        if m <= 64:
            tiles.append((64, 64, 2, 2, 4, 2, 1, 4))
        if k >= 3072 and m > 128:
            tiles.append((64, 128, 2, 2, 3, 4, 0, 2))
    return tuple(("cutedsl", tile) for tile in tiles)


def project(a, w, sa, sw, param):
    from ...cutedsl.sm12x.b12x import gemm

    result = gemm(a, w, sa, sw, param[0] if len(param) == 1 else param)
    if result.ndim == 2:
        return result
    # Read FP16 partials in a fixed order, with one rounding after the sum.
    parts, m, n = result.shape
    y = torch.empty_like(result[0])
    _combine[(triton.cdiv(m * n, 512),)](result, y, m * n, parts)
    return y
