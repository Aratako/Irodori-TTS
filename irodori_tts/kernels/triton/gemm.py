"""FP16 and BF16 projection candidates for the kernel tuner."""

import triton
import triton.language as tl


@triton.jit
def _dot32(X, W, rows, cols, start, M, N: tl.constexpr, K: tl.constexpr, acc, ACC: tl.constexpr):
    k = start + tl.arange(0, 32)
    a = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
    b = tl.load(W + cols[None, :] * K + k[:, None], cols[None, :] < N, 0.0)
    return tl.dot(a, b, acc, out_dtype=ACC)


@triton.jit
def _linear(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    FP16_ACCUM: tl.constexpr,
    CHUNK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ACC: tl.constexpr = tl.float16 if FP16_ACCUM else tl.float32
    acc = tl.zeros((BM, BN), ACC)
    STEP: tl.constexpr = 32 * UNROLL
    if CHUNK:
        total = tl.zeros((BM, BN), tl.float32)
    # Keep the outer loop pipelined and check for promotion once per group of dots.
    for start in range(0, K // STEP * STEP, STEP):
        for j in tl.static_range(0, STEP, 32):
            acc = _dot32(X, W, rows, cols, start + j, M, N, K, acc, ACC)
        if CHUNK == STEP:
            total += acc.to(tl.float32)
            acc = tl.zeros((BM, BN), tl.float16)
        elif CHUNK:
            if (start + STEP) % CHUNK == 0:
                total += acc.to(tl.float32)
                acc = tl.zeros((BM, BN), tl.float16)
    # The 3,680-wide down projection has one trailing dot with two-way unrolling.
    for j in tl.static_range(K // STEP * STEP, K, 32):
        acc = _dot32(X, W, rows, cols, j, M, N, K, acc, ACC)
    if CHUNK:
        acc = total + acc.to(tl.float32) if K % CHUNK else total
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def linear(x, weight, tile, *, fp16_accum, chunk_size=0, stages=3, unroll=1):
    n, k = weight.shape
    m = x.numel() // k
    bm, bn = tile
    assert not chunk_size or (fp16_accum and chunk_size % (32 * unroll) == 0)
    y = x.new_empty(*x.shape[:-1], n)
    _linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x,
        weight,
        y,
        m,
        n,
        k,
        bm,
        bn,
        fp16_accum,
        chunk_size,
        unroll,
        num_warps=4,
        num_stages=stages,
    )
    return y
