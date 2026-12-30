"""Gate/up projection with a SwiGLU epilogue for v5 Small."""

import triton
import triton.language as tl


@triton.jit
def _store(Y, acc, rows, j, M, N: tl.constexpr):
    gate, up = tl.split(tl.permute(tl.reshape(acc, (128, 2, N)), (0, 2, 1)))
    x = gate.to(Y.dtype.element_ty).to(tl.float32)
    out = (x * tl.sigmoid(x)).to(Y.dtype.element_ty) * up.to(Y.dtype.element_ty)
    cols = j + tl.arange(0, N)
    tl.store(
        Y + rows[:, None] * 3680 + cols[None, :],
        out,
        (rows[:, None] < M) & (cols[None, :] < 3680),
    )


@triton.jit
def _tile(M, BN: tl.constexpr, GROUP: tl.constexpr):
    p = tl.program_id(0)
    mt = tl.cdiv(M, 128)
    nt: tl.constexpr = (7360 + BN - 1) // BN
    if GROUP == 0:
        i = p % mt
        j = p // mt
    else:
        first = p // (nt * GROUP) * GROUP
        group = 1 if GROUP == 1 else tl.minimum(mt - first, GROUP)
        i = first + p % group
        j = p % (nt * GROUP) // group
    i *= 128
    j *= BN // 2
    return i, j


@triton.jit
def _swiglu(
    X, W, Y, M, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, HALF: tl.constexpr
):
    i, j = _tile(M, BN, GROUP)
    rows = i + tl.arange(0, 128)
    ACC: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.full((128, BN), 0, ACC)
    for k in range(0, 1280, BK):
        offsets = k + tl.arange(0, BK)
        idx = tl.arange(0, BN)
        cols = j + idx % (BN // 2)
        base = cols + idx // (BN // 2) * 3680
        x = tl.load(X + rows[:, None] * 1280 + offsets[None, :], rows[:, None] < M, 0.0)
        w = tl.load(W + base[:, None] * 1280 + offsets[None, :], cols[:, None] < 3680, 0.0)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=ACC)
    _store(Y, acc, rows, j, M, BN // 2)


def swiglu(x, weight, tile, *, fp16_accum):
    bn, bk, stages, group = tile
    m = x.numel() // 1280
    y = x.new_empty(*x.shape[:-1], 3680)
    grid = (triton.cdiv(m, 128) * triton.cdiv(7360, bn),)
    _swiglu[grid](x, weight, y, m, bn, bk, group, fp16_accum, num_warps=4, num_stages=stages)
    return y
