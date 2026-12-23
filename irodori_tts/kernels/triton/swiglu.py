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
def _swiglu(
    X,
    W,
    Tail,
    Y,
    M,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    HALF: tl.constexpr,
    TMA: tl.constexpr,
):
    p = tl.program_id(0)
    mt = tl.cdiv(M, 128)
    nt: tl.constexpr = (7360 + BN - 1) // BN
    if GROUP == 0:
        i = p % mt
        j = p // mt
    else:
        first = p // (nt * GROUP) * GROUP
        group = tl.minimum(mt - first, GROUP)
        i = first + p % group
        j = p % (nt * GROUP) // group
    i *= 128
    j *= BN // 2
    rows = i + tl.arange(0, 128)
    # The 96-wide tile pairs a 64-column dot with a 32-column dot.
    WIDTH: tl.constexpr = 64 if BN == 96 else BN
    ACC: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.full((128, WIDTH), 0, ACC)
    if BN == 96:
        tail = tl.full((128, 32), 0, ACC)
    for k in range(0, 1280, BK):
        if TMA:
            x = X.load([i, k])
            w = tl.reshape(W.load([0, j, k]), (WIDTH, BK))
        else:
            offsets = k + tl.arange(0, BK)
            idx = tl.arange(0, WIDTH)
            cols = j + idx % (WIDTH // 2)
            base = cols + idx // (WIDTH // 2) * 3680
            x = tl.load(X + rows[:, None] * 1280 + offsets[None, :], rows[:, None] < M, 0.0)
            w = tl.load(W + base[:, None] * 1280 + offsets[None, :], cols[:, None] < 3680, 0.0)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=ACC)
        if BN == 96:
            wt = tl.reshape(Tail.load([0, j + 32, k]), (32, BK))
            tail = tl.dot(x, tl.trans(wt), tail, out_dtype=ACC)
    _store(Y, acc, rows, j, M, WIDTH // 2)
    if BN == 96:
        _store(Y, tail, rows, j + 32, M, 16)


def swiglu(x, weight, tile, *, fp16_accum, tma):
    bn, bk, stages, group = tile
    m = x.numel() // 1280
    y = x.new_empty(*x.shape[:-1], 3680)
    a, b, tail = x, weight, None
    if tma:
        from triton.tools.tensor_descriptor import TensorDescriptor

        # A single 3D transfer reads corresponding rows of both projections.
        a = TensorDescriptor.from_tensor(x.view(m, 1280), [128, bk])
        pair = weight.view(2, 3680, 1280)
        b = TensorDescriptor.from_tensor(pair, [2, 32 if bn == 96 else bn // 2, bk])
        if bn == 96:
            tail = TensorDescriptor.from_tensor(pair, [2, 16, bk])
    grid = (triton.cdiv(m, 128) * triton.cdiv(7360, bn),)
    _swiglu[grid](a, b, tail, y, m, bn, bk, group, fp16_accum, tma, num_warps=4, num_stages=stages)
    return y
