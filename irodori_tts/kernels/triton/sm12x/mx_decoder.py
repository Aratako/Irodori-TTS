"""Centered MXFP8 implicit GEMM for full DACVAE decoder residual units."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ...f16_dispatcher import half_linear
from ...tuning.autotune import dispatch
from .mx_scale import quantize_mx


@triton.jit
def _centered_mx(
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


WINDOW = {768: 4, 384: 8, 192: 32, 96: 64}


def _pack_centered(x, alpha, smooth, q, scales, means):
    from ...f16_dispatcher import _cute, _vectorizable

    b, t, c = x.shape
    block = WINDOW[c]
    options = {
        768: ((4, 1), (2, 1), (1, 1)),
        384: ((2, 1), (4, 2), (1, 1)),
        192: ((1, 1), (1, 4), (2, 4)),
        96: ((1, 8), (1, 4)),
    }[c]
    if alpha is not None and _vectorizable(x, alpha, smooth) and _cute() is not None:
        options += ((0, 2), (0, 4))

    def run(config):
        groups, warps = config
        if groups:
            grid = (triton.cdiv(t, block) * (c // (32 * groups)), b)
            _centered_mx[grid](
                x, smooth, q, t, c, block, scales, means, alpha, groups, num_warps=warps
            )
        else:
            from ...cutedsl.sm12x.decoder import pack

            pack(x, alpha, smooth, q, scales, means, warps)

    dispatch(
        x,
        ("mx_center", b, t, c),
        tuple(("cutedsl" if not opt[0] else "triton", opt) for opt in options),
        lambda choice: run(choice[1]),
    )


@triton.jit
def _conv(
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


@triton.jit
def _pointwise(
    X,
    Smooth,
    Alpha,
    W,
    SW,
    MeanWeight,
    Bias,
    Skip,
    Y,
    T,
    C: tl.constexpr,
    L: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    # All rows share one window mean. Each tile covers the entire output width
    # so Snake, the input scales and the mean only need to be computed once.
    start = tl.program_id(0) * L
    batch = tl.program_id(1)
    m = start + tl.arange(0, L)
    n = tl.arange(0, N)
    acc = tl.full((L, N), 0, tl.float32)
    mean = tl.full((N,), 0, tl.float32)
    for k in range(0, C, K):
        c = k + tl.arange(0, K)
        idx = (batch * T + m[:, None]) * C + c[None, :]
        x = tl.load(X + idx, m[:, None] < T, 0.0).to(tl.float32)
        a = tl.load(Alpha + c).to(tl.float32)[None, :]
        smooth = tl.load(Smooth + c).to(tl.float32)
        z = tl.sin(a * x)
        h = (x + z * z / (a + 1.0e-9)).to(tl.float16).to(tl.float32)
        center = (tl.sum(h, 0) / tl.minimum(T - start, L) / smooth).to(tl.float16)
        delta = h / smooth[None, :] - center[None, :].to(tl.float32)
        blocks = tl.reshape(delta, (L * K // 32, 32))
        q, sf = quantize_mx(blocks)
        sx = tl.reshape(sf, (L, K // 32))
        wi = n[:, None] * C + c[None, :]
        w = tl.load(W + wi, n[:, None] < C, 0.0)
        group = k // 32 + tl.arange(0, K // 32)[None, :]
        sw = tl.load(SW + group * C + n[:, None], n[:, None] < C, 127)
        fw = tl.load(MeanWeight + wi, n[:, None] < C, 0.0)
        acc = tl.dot_scaled(tl.reshape(q, (L, K)), sx, "e4m3", tl.trans(w), sw, "e4m3", acc)
        mean += tl.sum(fw.to(tl.float32) * center[None, :].to(tl.float32), 1)
    y = (acc + mean.to(tl.float16)[None, :]).to(tl.float16) + tl.load(Bias + n, n < C, 0.0)[None, :]
    idx = (batch * T + m[:, None]) * C + n[None, :]
    valid = (m[:, None] < T) & (n[None, :] < C)
    tl.store(Y + idx, y + tl.load(Skip + idx, valid, 0.0), valid)


def convolution(x, layer, alpha, skip=None):
    b, t, c = x.shape
    block = WINDOW[c]
    taps = layer.taps
    dilation = layer.kwargs["dilation"][1]
    windows = triton.cdiv(t, block)
    if c in (96, 192) and taps == 1 and skip is not None:
        y = torch.empty_like(x)

        def pointwise(warps):
            _pointwise[(windows, b)](
                x,
                layer.smooth,
                alpha,
                layer.mx_data,
                layer.mx_scale,
                layer.mean_weight,
                layer.bias,
                skip,
                y,
                t,
                c,
                block,
                triton.next_power_of_2(c),
                c // 3,
                num_warps=warps,
                num_stages=1,
            )

        dispatch(
            x,
            ("mx_pointwise", b, t, c),
            (("triton", (4,)), ("triton", (8,))),
            lambda choice: pointwise(choice[1][0]),
        )
        return y
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((b, c // 32, t), dtype=torch.uint8)
    means = x.new_empty((b, windows, c))
    _pack_centered(x, alpha, layer.smooth, q, scales, means)
    # Wide accumulation stabilizes short projections across batch sizes and
    # protects the final stage from periodic rounding error.
    use_half = windows >= 128 and (c >= 384 or (c == 192 and taps == 7))
    project = half_linear if use_half else F.linear
    projected = project(means, layer.mean_weight)
    y = torch.empty_like(x)
    shape = (32, 32) if c == 96 else (64, 64)
    sizes = (64, 128, 256) if c == 96 and taps == 7 else (64, 128)

    tiles = [(size, *shape) for size in sizes]
    if c == 96 and taps == 7:
        tiles.append((256, 32, 32, 2))
    if c == 192 and taps == 7:
        tiles.extend(((128, 64, 64, 2), (128, 64, 64, 2, 2)))
    if c >= 384 and taps == 7:
        tiles.append((128, 128, 64))

    def run(tile):
        m, n, k = tile[:3]
        warps = tile[3] if len(tile) >= 4 else 4
        _conv[(triton.cdiv(t, m) * (c // n), b)](
            q,
            scales,
            layer.mx_data,
            layer.mx_scale,
            projected,
            layer.bias,
            skip,
            y,
            t,
            c,
            dilation,
            taps,
            block,
            m,
            n,
            k,
            UNROLL=c == 96 and warps == 2,
            num_warps=warps,
            num_stages=tile[4] if len(tile) == 5 else 3,
        )

    dispatch(
        x,
        ("mx_decoder", b, t, c, dilation, taps),
        tuple(("triton", tile) for tile in tiles),
        lambda choice: run(choice[1]),
    )
    return y


def _chunked_residual(x, layers, limit):
    # Split only oversized launches. Include whole mean windows on either side
    # of a time boundary so both the dilated taps and their means are unchanged.
    b, c, t = x.shape
    window = WINDOW[c]
    radius = 3 * layers[1].kwargs["dilation"][1]
    halo = triton.cdiv(radius, window) * window
    step = (min(limit // c - 64, 65535 * 32) // window - 2 * halo // window) * window
    batch = min(65535, max(1, limit // ((t + 64) * c)))
    y = x.new_empty((b, t, c)).transpose(1, 2)
    for i in range(0, b, batch):
        for start in range(0, t, step):
            end = min(start + step, t)
            left = max(0, start - halo)
            part = residual(x[i : i + batch, :, left : end + halo], layers)
            y[i : i + batch, :, start:end].copy_(part[:, :, start - left : end - left])
    return y


def residual(x, layers):
    first, conv, second, out = layers
    if not x.is_cuda or x.dtype != torch.float16 or x.size(1) != conv.channels:
        raise ValueError("MXFP8 decoder requires a matching CUDA FP16 input")
    if x.numel() == 0:
        return torch.empty_like(x)
    # Leave index space for dilation padding and the last TMA window.
    b, c, t = x.shape
    if b * (t + 64) * c > 2**30 or b > 65535 or t > 65535 * max(32, WINDOW[c]):
        return _chunked_residual(x, layers, 2**30)
    x = x.transpose(1, 2).contiguous()
    h = convolution(x, conv, first.alpha)
    return convolution(h, out, second.alpha, skip=x).transpose(1, 2)
