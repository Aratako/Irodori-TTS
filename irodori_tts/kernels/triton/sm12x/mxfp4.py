"""MXFP4 weights with E8M0 scales for block-scaled SM12x mixed products."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ...tuning.autotune import ProjectionTrial, dispatch
from .mx_scale import quantize_mx


class MXFP4(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    smooth: torch.Tensor | None
    perm: torch.Tensor | None = None
    rotation: torch.Tensor | None = None
    perm_width: int = 1

    @property
    def transformed(self):
        return self.perm is not None or self.rotation is not None


def gemm(a, sa, weight):
    from .projection import candidates, project

    m = a.size(0)
    n = weight.codes.size(0)
    operands = weight.codes, weight.scales

    def run(choice, operands=operands):
        return project(a, operands[0], sa, operands[1], choice[1])

    return dispatch(
        a,
        ("w4a8", m, n, a.size(1)),
        candidates(m, n, a.size(1)),
        run,
        trial=ProjectionTrial(run, operands, m),
    )


@triton.jit
def _restore_tile(
    Dev,
    Mean,
    Bias,
    batch,
    m,
    n,
    T,
    C: tl.constexpr,
    D: tl.constexpr,
    Taps: tl.constexpr,
    L: tl.constexpr,
    PH: tl.constexpr,
):
    row = (batch * D + m % D) * (tl.cdiv(T, D) + Taps - 1) + m // D
    acc = tl.load(Dev + row[:, None] * C + n[None, :], m[:, None] < T, 0.0).to(tl.float32)
    for j in tl.static_range(Taps):
        t = m + (j - Taps // 2) * D
        window = (batch * tl.cdiv(T, L) + t // L) * PH + t % PH
        idx = (window[:, None] * Taps + j) * C + n[None, :]
        acc += tl.load(Mean + idx, (t[:, None] >= 0) & (t[:, None] < T), 0.0)
    return acc.to(tl.float16) + tl.load(Bias + n)[None, :]


@triton.jit
def _prepare(
    X,
    PrevMean,
    PrevBias,
    PrevD: tl.constexpr,
    Alpha,
    Smooth,
    Perm,
    Rotation,
    Q,
    S,
    Means,
    T,
    Stride,
    C: tl.constexpr,
    D: tl.constexpr,
    Taps: tl.constexpr,
    L: tl.constexpr,
    PH: tl.constexpr,
    M: tl.constexpr,
):
    # Rows in one tile share the same basis and can span multiple mean windows.
    start = tl.program_id(1) * M
    group = tl.program_id(0)
    batch = tl.program_id(2)
    time = start + tl.arange(0, M)
    d = tl.arange(0, 32)
    col = group * 32 + d
    src = col
    if Perm is not None:
        src = tl.load(Perm + col)
    if PrevMean is None:
        idx = (batch * T + time[:, None]) * C + src[None, :]
        x = tl.load(X + idx, time[:, None] < T, 0.0).to(tl.float32)
    else:
        h0 = _restore_tile(X, PrevMean, PrevBias, batch, time, src, T, C, PrevD, 7, L, PH)
        x = tl.where(time[:, None] < T, h0, 0.0).to(tl.float32)
    a = tl.load(Alpha + src).to(tl.float32)[None, :]
    z = tl.sin(a * x)
    h = (x + z * z / (a + 1e-9)).to(tl.float16)
    if Smooth is not None:
        h = (h.to(tl.float32) / tl.load(Smooth + col)[None, :].to(tl.float32)).to(tl.float16)
    if Rotation is not None:
        r = tl.load(Rotation + group * 1024 + d[:, None] * 32 + d[None, :])
        h = tl.dot(h, r).to(tl.float16)
    # Keep separate means for each phase of the 12 kHz component at 24 and 48 kHz.
    split = tl.reshape(h.to(tl.float32), (M // L, L // PH, PH, 32))
    window = start // L * PH + tl.arange(0, M // L * PH)
    count = tl.cdiv(T - window // PH * L - window % PH, PH)
    length = tl.maximum(1, tl.minimum(count, L // PH))
    mean = (tl.reshape(tl.sum(split, 1), (M // L * PH, 32)) / length[:, None]).to(tl.float16)
    mi = (batch * tl.cdiv(T, L) * PH + window[:, None]) * C + col[None, :]
    tl.store(Means + mi, mean, window[:, None] // PH * L < T)
    center = tl.reshape(mean.to(tl.float32), (M // L, 1, PH, 32))
    delta = tl.reshape(split - center, (M, 32))
    q, sf = quantize_mx(delta)
    row = (batch * D + time % D) * (tl.cdiv(T, D) + Taps - 1) + time // D + Taps // 2
    if Taps == 1:
        # Pointwise rows have a unique destination in the GEMM scale layout.
        tile = row // 128 * tl.cdiv(C, 128) + group // 4
        off = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + group % 4
        tl.store(S + off, sf, time < T)
        if C % 128 != 0:
            for pad in tl.static_range(1, 1 + (4 - C // 32 % 4)):
                tl.store(S + off + pad, 127, (time < T) & (group == C // 32 - 1))
    else:
        tl.store(S + group * Stride + row, sf, time < T)
    tl.store(Q + row[:, None] * C + col[None, :], q, time[:, None] < T)


@triton.jit
def _clear_padding(
    Q, Rows, Stride, T, D: tl.constexpr, C: tl.constexpr, Taps: tl.constexpr, Block: tl.constexpr
):
    # Each phase can have one fewer sample than ceil(T / D).
    seq = tl.program_id(0)
    pitch = tl.cdiv(T, D) + Taps - 1
    col = tl.arange(0, Block)
    if seq == tl.num_programs(0) - 1:
        for j in range(Rows, Stride):
            tl.store(Q + j * C + col, 0.0, col < C)
    else:
        start = seq * pitch
        stop = start + Taps // 2 + tl.cdiv(T - seq % D, D)
        for j in tl.static_range(Taps // 2):
            tl.store(Q + (start + j) * C + col, 0.0, col < C)
        for j in range(stop, start + pitch):
            tl.store(Q + j * C + col, 0.0, col < C)


@triton.jit
def _window_scales(S, Out, Rows, Stride, Groups: tl.constexpr, Taps: tl.constexpr):
    # A 128x4 scale tile follows the same sliding window as the TMA input.
    pos = tl.arange(0, 512)
    row = tl.program_id(0) * 128 + pos // 16 + pos % 16 // 4 * 32
    group = tl.program_id(1) * 4 + pos % 4
    idx = (group % Groups) * Stride + row + group // Groups
    value = tl.load(S + idx, (row < Rows) & (group < Taps * Groups), 127)
    tile = tl.program_id(0) * tl.cdiv(Groups * Taps, 4) + tl.program_id(1)
    tl.store(Out + tile * 512 + pos, value)


@triton.jit
def _restore(
    Dev,
    Mean,
    Bias,
    Skip,
    Y,
    T,
    C: tl.constexpr,
    D: tl.constexpr,
    Taps: tl.constexpr,
    L: tl.constexpr,
    PH: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    batch = tl.program_id(2)
    m = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * N + tl.arange(0, N)
    y = _restore_tile(Dev, Mean, Bias, batch, m, n, T, C, D, Taps, L, PH)
    idx = (batch * T + m[:, None]) * C + n[None, :]
    if Skip is not None:
        y += tl.load(Skip + idx, m[:, None] < T, 0.0)
    tl.store(Y + idx, y, m[:, None] < T)


def convolution(x, layer, alpha, skip=None, *, defer=False, previous=None):
    """Defer seven-tap restoration to the pointwise layer's Snake and packing kernel.

    With a deferred input, x supplies the batch and time dimensions of the skip path.
    """
    from ...cutedsl.sm12x.b12x import _compile_gemm
    from ...f16_dispatcher import half_linear
    from .mx_decoder import WINDOW

    b, t, c = x.shape
    taps = layer.taps
    d = layer.kwargs["dilation"][1] if taps > 1 else 1
    block = WINDOW[c]
    phases = {96: 4, 192: 2}.get(c, 1)
    windows = triton.cdiv(t, block) * phases
    rows = b * d * (triton.cdiv(t, d) + taps - 1)
    # TMA loads a full padded K-wide window even at the final row.
    stride = rows + triton.cdiv(layer.mx_data.size(1) * 2, c) - 1
    q = x.new_empty((stride, c), dtype=torch.float8_e4m3fn)
    if taps > 1 or stride > rows:
        _clear_padding[(b * d + 1,)](q, rows, stride, t, d, c, taps, triton.next_power_of_2(c))
    grid = triton.cdiv(rows, 128), triton.cdiv(taps * c, 128)
    sa = x.new_empty((grid[0], grid[1], 512), dtype=torch.uint8)
    scales = sa if taps == 1 else x.new_zeros((c // 32, stride), dtype=torch.uint8)
    means = x.new_empty((b, windows, c))
    # Adjacent CTAs consume neighboring channels of the same time tile.
    m = 64 if taps == 7 else max(block, 32)
    source, prev_mean, prev_bias, prev_d = previous if previous is not None else (x, None, None, 1)
    _prepare[(c // 32, triton.cdiv(t, m), b)](
        source,
        prev_mean,
        prev_bias,
        prev_d,
        alpha,
        layer.smooth,
        getattr(layer, "mx_perm", None),
        getattr(layer, "mx_rotation", None),
        q,
        scales,
        means,
        t,
        stride,
        c,
        d,
        taps,
        block,
        phases,
        m,
        num_warps=2 if taps == 7 else 4,
    )
    if taps > 1:
        _window_scales[grid](scales, sa, rows, stride, c // 32, taps)
    use_half = windows >= 128 and (c >= 384 or (c == 192 and taps == 7))
    projected = (half_linear if use_half else F.linear)(means, layer.mean_weight)
    dev = x.new_empty((rows, c))
    # Flattening batch and time preserves phase indices only at window boundaries.
    restore = residual = None
    if (
        taps == 1
        and skip is not None
        and (b == 1 or t % block == 0)
        and skip.shape == x.shape
        and skip.dtype == torch.float16
        and skip.device == x.device
        and skip.is_contiguous()
        and skip.data_ptr() % 16 == 0
        and layer.bias.is_contiguous()
        and layer.bias.data_ptr() % 16 == 0
    ):
        restore = (c, block, phases)
        residual = (projected.data_ptr(), layer.bias.data_ptr(), skip.data_ptr())

    def run(tile):
        fn = _compile_gemm(x.device, tile, True, True, restore)
        fn(q[:rows], layer.mx_data, dev, sa.data_ptr(), layer.mx_scale.data_ptr(), residual)

    with torch.cuda.device(x.device):
        # A single 96-channel tile can use the first three quarters of
        # one scale block. For wider layers, tiles must divide 128.
        tiles = [(64,), (128,)]
        if c == 96:
            tiles = (
                [(128,), (128, 96, 2, 2, 2, 2, 0, 1)]
                if restore
                else [*tiles, (128, 96, 2, 2, 2, 2, 0, 1)]
            )
        elif c == 192:
            if restore:
                tiles = [(64,), (64, 64, 2, 2, 4, 2, 1, 1), (64, 64, 2, 2, 2, 2, 1, 1)]
            elif taps == 7:
                tiles.append((128, 64, 2, 2, 3, 2, 1, 1))
        dispatch(
            x,
            ("w4a8_decoder", b, t, c, taps, d, restore is not None),
            tuple(("cutedsl", tile) for tile in tiles),
            lambda choice: run(choice[1][0] if len(choice[1]) == 1 else choice[1]),
        )
    if restore is not None:
        return dev.view(b, t, c)
    if defer:
        assert taps == 7 and skip is None
        return dev, projected, layer.bias, d
    y = torch.empty_like(x)
    n = 32 if c == 96 else 64
    _restore[(triton.cdiv(t, 64), c // n, b)](
        dev, projected, layer.bias, skip, y, t, c, d, taps, block, phases, 64, n
    )
    return y
