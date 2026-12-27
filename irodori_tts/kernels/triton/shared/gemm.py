"""FP16 and BF16 projection candidates for the kernel tuner."""

import torch
import triton
import triton.language as tl

from .. import row_index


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
    N_FIRST: tl.constexpr,
    INDEX: tl.constexpr,
):
    pid = tl.program_id(0)
    if N_FIRST:
        # Keep long row counts off grid.y, which is limited to 65535.
        nt: tl.constexpr = (N + BN - 1) // BN
        row_tile, col_tile = pid // nt, pid % nt
    else:
        row_tile, col_tile = pid, tl.program_id(1)
    rows = row_tile.to(INDEX) * BM + tl.arange(0, BM)
    cols = col_tile * BN + tl.arange(0, BN)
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


def linear(x, weight, tile, *, fp16_accum, n_first=False, chunk_size=0, stages=3, unroll=1):
    n, k = weight.shape
    m = x.numel() // k
    bm, bn = tile
    assert not chunk_size or (fp16_accum and chunk_size % (32 * unroll) == 0)
    y = x.new_empty(*x.shape[:-1], n)
    mt, nt = triton.cdiv(m, bm), triton.cdiv(n, bn)
    grid = (mt * nt,) if n_first else (mt, nt)
    _linear[grid](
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
        n_first,
        row_index(mt * bm, max(n, k)),
        num_warps=4,
        num_stages=stages,
    )
    return y


@triton.jit
def _split_linear(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PARTS: tl.constexpr,
    HALF: tl.constexpr,
    ATOMIC: tl.constexpr,
):
    part = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ACC: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.zeros((BM, BN), ACC)
    # Partition whole K tiles so a 3680-channel projection needs no padded loads.
    first = part * (K // 32) // PARTS
    end = (part + 1) * (K // 32) // PARTS
    for tile in range(first, end):
        acc = _dot32(X, W, rows, cols, tile * 32, M, N, K, acc, ACC)
    offset = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if ATOMIC:
        tl.atomic_add(P + offset, acc, mask, sem="relaxed")
    else:
        tl.store(P + part * M * N + offset, acc, mask)


@triton.jit
def _reduce(P, Y, size, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for part in tl.static_range(PARTS):
        total += tl.load(P + part * size + i, i < size, 0.0).to(tl.float32)
    tl.store(Y + i, total, i < size)


def split_linear(x, weight, tile, *, fp16_accum, atomic):
    n, k = weight.shape
    m = x.numel() // k
    bm, bn, parts = tile
    dtype = torch.float16 if fp16_accum else torch.float32
    shape = (*x.shape[:-1], n)
    if atomic:
        partial = torch.zeros(shape, device=x.device, dtype=dtype)
    else:
        partial = torch.empty((parts, m, n), device=x.device, dtype=dtype)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), parts)
    _split_linear[grid](
        x, weight, partial, m, n, k, bm, bn, parts, fp16_accum, atomic, num_warps=4, num_stages=3
    )
    if atomic:
        return partial.to(x.dtype)
    y = x.new_empty(shape)
    _reduce[(triton.cdiv(m * n, 512),)](partial, y, m * n, parts, 512)
    return y
