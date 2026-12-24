"""Channels-last DACVAE operations."""

import torch
import triton
import triton.language as tl

from ..workspace import empty_workspace


def empty_activation(x, b, t, c):
    # The 48 kHz output stage and half-rate 192-channel stage have the same
    # footprint. Size both for clips up to one minute.
    if c in (96, 192):
        return empty_workspace(x, (b, t, c), max_elements=60 * 48000 * 96)
    return x.new_empty(b, t, c)


@triton.jit
def _snake(X, A, Bias, Skip, Y, N, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.0)
    if Bias is not None:
        x = x + tl.load(Bias + i % C)
    if Skip is not None:
        y = x + tl.load(Skip + i, i < N, 0.0)
    else:
        a = tl.load(A + i % C).to(tl.float32)
        x = x.to(tl.float32)
        z = tl.sin(a * x)
        y = x + z * z / (a + 1.0e-9)
    tl.store(Y + i, y, i < N)


def snake(x, alpha, bias=None, skip=None):
    x = x.transpose(1, 2).contiguous()
    if skip is not None:
        skip = skip.transpose(1, 2).contiguous()
        assert skip.shape == x.shape
    y = empty_activation(x, *x.shape)
    with torch.cuda.device_of(x):
        _snake[(triton.cdiv(x.numel(), 1024),)](
            x, alpha, bias, skip, y, x.numel(), x.shape[-1], 1024
        )
    return y.transpose(1, 2)


@triton.jit
def _upsample(
    X,
    W,
    B,
    Y,
    T,
    C: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDE: tl.constexpr,
    INDEX: tl.constexpr,
):
    # With kernel width 2*S, each group of S output positions combines
    # the first S taps for frame r and the last S taps for frame r-1.
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    X += batch * T * (2 * C)
    Y += batch * T * (S * C)
    rows = (pid // (S * C // N) * M + tl.arange(0, M)).to(INDEX)
    col = pid % (S * C // N) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    acc = tl.full((M, N), 0, tl.float32 if WIDE else tl.float16)
    for i in range(0, 4 * C, K):
        r = rows - i // (2 * C)
        idx = r[:, None] * (2 * C) + i % (2 * C) + k[None, :]
        a = tl.load(X + idx, (r[:, None] >= 0) & (r[:, None] < T), 0.0)
        b = tl.load(
            W + (i % (2 * C) + k[:, None]) * (2 * S * C) + (i // (2 * C)) * S * C + col[None, :]
        )
        acc = tl.dot(a, b, acc, out_dtype=tl.float32 if WIDE else tl.float16)
    bias = tl.load(B + col % C)
    y = acc.to(X.dtype.element_ty) + bias[None, :]
    pos = rows[:, None] * (S * C) + col[None, :] - (S // 2) * C
    tl.store(Y + pos, y, (pos >= 0) & (pos < tl.cast(T, INDEX) * S * C))


def _clip_index(rows, width):
    # Batch offsets are always 64-bit. Include masked rows of the last tile
    # when choosing the width of the offsets within each clip.
    return tl.int32 if rows * width < 2**31 else tl.int64


def upsample(x, weight, bias, y, wide, tile):
    b, _, t = x.shape
    c = weight.size(1)
    s = weight.size(-1) // 2
    m, n = tile
    tiles = triton.cdiv(t + 1, m)
    index = _clip_index(tiles * m, s * c)
    _upsample[(tiles * (s * c // n), b)](
        x, weight, bias, y, t, c, s, m, n, 32, wide, index, num_warps=4, num_stages=3
    )


@triton.jit
def _decoder_conv(
    X,
    W,
    Bias,
    Alpha,
    Skip,
    Y,
    T,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    WIDE: tl.constexpr,
    INDEX: tl.constexpr,
):
    # NHWC with singleton height gives [batch, time, channels] and [out, tap, in].
    pid = tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * T * C
    row = (pid // (C // N) * M + tl.arange(0, M)).to(INDEX)
    col = pid % (C // N) * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    xbase = X + base
    if Skip is not None:
        # The pointwise projection is bandwidth limited and can afford wide accumulators.
        acc = tl.full((M, N), 0, tl.float32)
        for k in range(0, C, K):
            x = tl.load(xbase + row[:, None] * C + k + kk[None, :], row[:, None] < T, 0.0)
            w = tl.load(W + col[None, :] * C + k + kk[:, None])
            acc = tl.dot(x, w, acc)
    else:
        # Implicit GEMM with zero padding at each individual clip boundary.
        # At 48 kHz, wider accumulator registers reduce periodic rounding
        # errors in quiet passages without widening the activation buffers.
        acc = tl.full((M, N), 0, tl.float32 if WIDE else tl.float16)
        for k in range(0, 7 * C, K):
            index = row + (k // C - 3) * D
            x = tl.load(
                xbase + index[:, None] * C + (k % C) + kk[None, :],
                (index[:, None] < T) & (index[:, None] >= 0),
                0.0,
            )
            w = tl.load(W + col[None, :] * (7 * C) + k + kk[:, None])
            acc = tl.dot(x, w, acc, out_dtype=tl.float32 if WIDE else tl.float16)
    offset = row[:, None] * C + col[None, :]
    valid = row[:, None] < T
    y = acc.to(X.dtype.element_ty) + tl.load(Bias + col)[None, :]
    if Skip is not None:
        y = y + tl.load(Skip + base + offset, valid, 0.0)
    else:
        a = tl.load(Alpha + col).to(tl.float32)[None, :]
        z = tl.sin(a * y.to(tl.float32))
        y = y.to(tl.float32) + z * z / (a + 1.0e-9)
    tl.store(Y + base + offset, y, valid)


def decoder_conv(x, weight, bias, alpha, dilation, skip, y, wide, tile):
    """Fuse the 7-tap Snake or 1-tap residual epilogue for DACVAE decoder blocks."""
    b, c, t = x.shape
    m, n, k = tile
    tiles = triton.cdiv(t, m)
    index = _clip_index(tiles * m + 3 * dilation, c)
    _decoder_conv[(tiles * (c // n), b)](
        x,
        weight,
        bias,
        alpha,
        skip,
        y,
        t,
        c,
        dilation,
        m,
        n,
        k,
        wide,
        index,
        num_warps=4,
        num_stages=3,
    )
