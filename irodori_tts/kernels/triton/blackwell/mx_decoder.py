"""Window packing and multi-window MXFP8 convolutions for DACVAE."""

import triton
import triton.language as tl

from .mx_scale import quantize_mx


@triton.jit
def centered_mx(
    X, Smooth, Y, T, C: tl.constexpr, BLOCK: tl.constexpr, S, Means, Alpha, GROUPS: tl.constexpr = 1
):
    # Save one FP16 mean per channel per window. Quantize the variations
    # across the 32 input channels independently at each time position.
    start = tl.program_id(0) // (C // (32 * GROUPS)) * BLOCK
    time = start + tl.arange(0, BLOCK)
    channel = tl.program_id(0) % (C // (32 * GROUPS)) * (32 * GROUPS) + tl.arange(0, 32 * GROUPS)
    offset = (tl.program_id(1) * T + time[:, None]) * C + channel[None, :]
    valid = time[:, None] < T
    x = tl.load(X + offset, valid, 0.0).to(tl.float32)
    if Alpha is not None:
        a = tl.load(Alpha + channel).to(tl.float32)[None, :]
        z = tl.sin(a * x)
        x = tl.where(valid, (x + z * z / (a + 1.0e-9)).to(tl.float16).to(tl.float32), 0.0)
    scale = tl.load(Smooth + channel).to(tl.float32)
    mean = tl.sum(x, 0) / tl.minimum(T - start, BLOCK)
    center = (mean / scale).to(tl.float16).to(tl.float32)
    delta = x / scale[None, :] - center[None, :]
    delta = tl.reshape(delta, (BLOCK * GROUPS, 32))
    q, sf = quantize_mx(delta)
    batch = tl.program_id(1)
    group = tl.program_id(0) % (C // (32 * GROUPS))
    window = batch * tl.cdiv(T, BLOCK) + start // BLOCK
    tl.store(Means + window * C + channel, center)
    groups = (batch * (C // (32 * GROUPS)) + group) * GROUPS + tl.arange(0, GROUPS)
    tl.store(
        S + groups[None, :] * T + time[:, None], tl.reshape(sf, (BLOCK, GROUPS)), time[:, None] < T
    )
    tl.store(Y + offset, tl.reshape(q, (BLOCK, 32 * GROUPS)), valid)


@triton.jit
def conv(
    X,
    S,
    W,
    SW,
    Mean,
    Bias,
    Skip,
    Y,
    T,
    C: tl.constexpr,
    D: tl.constexpr,
    TAPS: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    UNROLL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    m = pid // (C // N) * M + tl.arange(0, M)
    n = pid % (C // N) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0, tl.float32)
    # On the two-warp 96-channel tile, unroll the 21 matrix products and
    # stream the mean corrections to keep fewer values live at once.
    for k in tl.range(0, TAPS * C, K, loop_unroll_factor=TAPS * C // K if UNROLL else 1):
        t = m + (k // C - TAPS // 2) * D
        valid = (t >= 0) & (t < T)
        idx = (batch * T + t[:, None]) * C + k % C + tl.arange(0, K)[None, :]
        x = tl.load(X + idx, valid[:, None], 0.0)
        w = tl.load(W + n[None, :] * TAPS * C + k + tl.arange(0, K)[:, None])
        group = tl.arange(0, K // 32)[None, :]
        scale = (batch * (C // 32) + (k % C) // 32 + group) * T + t[:, None]
        sx = tl.load(S + scale, valid[:, None], 127)
        sw = tl.load(SW + (k // 32 + group) * C + n[:, None])
        acc = tl.dot_scaled(x, sx, "e4m3", w, sw, "e4m3", acc)
    for j in tl.range(TAPS, loop_unroll_factor=1 if UNROLL else TAPS):
        t = m + (j - TAPS // 2) * D
        window = batch * tl.cdiv(T, L) + t // L
        mean_idx = (window[:, None] * TAPS + j) * C + n[None, :]
        acc += tl.load(Mean + mean_idx, (t[:, None] >= 0) & (t[:, None] < T), 0.0)
    idx = (batch * T + m[:, None]) * C + n[None, :]
    y = acc.to(tl.float16) + tl.load(Bias + n)[None, :]
    if Skip is not None:
        y += tl.load(Skip + idx, m[:, None] < T, 0.0)
    tl.store(Y + idx, y, m[:, None] < T)
