"""SM12x TMA projections with the same tile ordering and stores as the SM80 path."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from ... import require_sm12x
from ..shared import qkvg as qkvg_ops
from ..shared import swiglu as swiglu_ops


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
):
    i, j = swiglu_ops._tile(M, BN, GROUP)
    rows = i + tl.arange(0, 128)
    # The 96-wide tile pairs a 64-column dot with a 32-column dot.
    WIDTH: tl.constexpr = 64 if BN == 96 else BN
    ACC: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.full((128, WIDTH), 0, ACC)
    if BN == 96:
        tail = tl.full((128, 32), 0, ACC)
    for k in range(0, 1280, BK):
        x = X.load([i, k])
        w = tl.reshape(W.load([0, j, k]), (WIDTH, BK))
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=ACC)
        if BN == 96:
            wt = tl.reshape(Tail.load([0, j + 32, k]), (32, BK))
            tail = tl.dot(x, tl.trans(wt), tail, out_dtype=ACC)
    swiglu_ops._store(Y, acc, rows, j, M, WIDTH // 2)
    if BN == 96:
        swiglu_ops._store(Y, tail, rows, j + 32, M, 16)


def swiglu(x, weight, tile, *, fp16_accum):
    require_sm12x(x.device)
    bn, bk, stages, group = tile
    m = x.numel() // 1280
    y = x.new_empty(*x.shape[:-1], 3680)
    a = TensorDescriptor.from_tensor(x.view(-1, 1280), [128, bk])
    # A single 3D transfer reads corresponding rows of both projections.
    pair = weight.view(2, 3680, 1280)
    b = TensorDescriptor.from_tensor(pair, [2, 32 if bn == 96 else bn // 2, bk])
    tail = TensorDescriptor.from_tensor(pair, [2, 16, bk]) if bn == 96 else None
    grid = (triton.cdiv(m, 128) * triton.cdiv(7360, bn),)
    _swiglu[grid](
        a,
        b,
        tail,
        y,
        m,
        bn,
        bk,
        group,
        fp16_accum,
        num_warps=4,
        num_stages=stages,
    )
    return y


@triton.jit
def _project(
    X,
    W,
    Q,
    Keys,
    Values,
    Gate,
    WQ,
    WK,
    Positions,
    M,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HALF: tl.constexpr,
    GROUP: tl.constexpr,
    ORDER: tl.constexpr,
):
    i, j = qkvg_ops._tile(M, BM, BN, GROUP, ORDER)
    r = i + tl.arange(0, BM)
    col = j + tl.arange(0, BN)
    DT: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.full((BM, BN), 0, DT)
    for p in range(0, 1280, BK):
        a = X.load([i, p])
        w = W.load([j, p])
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=DT)
    qkvg_ops._store(acc, Q, Keys, Values, Gate, WQ, WK, Positions, r, j, col, M, EPS, BM, BN)


def qkvg(x, weight, attn, positions, kv, tile, *, fp16_accum):
    require_sm12x(x.device)
    bm, bn, bk = tile[:3]
    operands = (
        TensorDescriptor.from_tensor(x.view(-1, 1280), [bm, bk]),
        TensorDescriptor.from_tensor(weight, [bn, bk]),
    )
    return qkvg_ops._launch(_project, x, operands, attn, positions, kv, tile, fp16_accum)
