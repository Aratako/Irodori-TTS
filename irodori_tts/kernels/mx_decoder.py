"""MXFP8 DACVAE synthesis and residual convolution dispatch."""

import torch
import torch.nn.functional as F
import triton

from .f16_dispatcher import _cute, _vectorizable, half_linear, sm10x_cute
from .mx_dispatcher import project
from .mx_layout import WINDOW
from .triton.blackwell.mx_decoder import centered_mx, conv
from .triton.blackwell.mx_synthesis import overlap
from .triton.blackwell.mxfp8 import pack
from .tuning.autotune import dispatch


def synthesis(x, layer, *, bias=True):
    x = x.transpose(1, 2).contiguous()
    b, t, _ = x.shape
    c, s = layer.channels, layer.kwargs["stride"][1]
    if b > 65535 or t * s * c >= 2**31:
        raise ValueError(
            "MXFP8 synthesis exceeds CUDA launch limits. Reduce batch size or duration."
        )
    weight = layer.mx_data, layer.mx_scale, layer.smooth
    data, scales = pack(x, smooth=layer.smooth, center=layer.center)
    taps = project((data, scales, x.shape), weight)
    y = x.new_empty(b, t * s, c)
    overlap[(triton.cdiv(t * s * c, 512), b)](
        taps, layer.bias if bias else None, layer.restore, y, t, c, s, 512
    )
    return y.transpose(1, 2)


def _pack_centered(x, alpha, smooth, q, scales, means):
    b, t, c = x.shape
    block = WINDOW[c]
    options = {
        768: ((4, 1), (2, 1), (1, 1)),
        384: ((2, 1), (4, 2), (1, 1)),
        192: ((1, 1), (1, 4), (2, 4)),
        96: ((1, 8), (1, 4)),
    }[c]
    if alpha is not None and _vectorizable(x, alpha, smooth) and _cute() is not None:
        native = ((0, 4), (0, 2))
        options = native if sm10x_cute(x.device) else options + native

    def run(config):
        groups, warps = config
        if groups:
            grid = (triton.cdiv(t, block) * (c // (32 * groups)), b)
            centered_mx[grid](
                x, smooth, q, t, c, block, scales, means, alpha, groups, num_warps=warps
            )
        else:
            from .cutedsl.blackwell.mx_decoder import pack

            pack(x, alpha, smooth, q, scales, means, warps)

    dispatch(
        x,
        ("mx_center", b, t, c),
        tuple(("cutedsl" if not opt[0] else "triton", opt) for opt in options),
        lambda choice: run(choice[1]),
    )


def convolution(x, layer, alpha, skip=None):
    b, t, c = x.shape
    block = WINDOW[c]
    taps = layer.taps
    dilation = layer.kwargs["dilation"][1]
    windows = triton.cdiv(t, block)
    # The single-window pointwise kernel has only 32 or 64 rows. On SM10x
    # use the multi-window kernel instead so dot_scaled lowers to tcgen05.
    major = torch.cuda.get_device_capability(x.device)[0]
    if major == 12 and c in (96, 192) and taps == 1 and skip is not None:
        from .triton.sm12x.mx_pointwise import pointwise

        return pointwise(x, layer, alpha, skip)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((b, c // 32, t), dtype=torch.uint8)
    means = x.new_empty((b, windows, c))
    _pack_centered(x, alpha, layer.smooth, q, scales, means)
    if (
        sm10x_cute(x.device)
        and dilation in (1, 3, 9)
        and _vectorizable(layer.mean_weight, layer.bias)
        and (skip is None or _vectorizable(skip))
        and layer.mx_data.is_contiguous()
        and layer.mx_scale.is_contiguous()
        and (layer.mx_data.data_ptr() | layer.mx_scale.data_ptr()) % 16 == 0
    ):
        from .cutedsl.sm10x import mx_codec, mx_mean

        # Each tap may straddle a different window. Keep the correction
        # separate until the epilogue, without expanding it to sample rate.
        projected = mx_mean.project(means, layer.mean_weight)
        y = torch.empty_like(x)
        mx_codec.conv(q, scales, layer, projected, skip, y)
        return y

    # Wide accumulation stabilizes short projections across batch sizes and
    # protects the final stage from periodic rounding error.
    use_half = windows >= 128 and (c >= 384 or (c == 192 and taps == 7))
    linear = half_linear if use_half else F.linear
    projected = linear(means, layer.mean_weight)
    y = torch.empty_like(x)
    if major == 10:
        # A 128-row MMA keeps E8M0 scales native. Limit the seven-tap
        # restoration epilogue to 32 accumulators per thread to avoid spills.
        if c == 96:
            tiles = [(128, 32, 32)]
        elif c == 192:
            tiles = [(128, 64, 64, 8)]
        else:
            tiles = [(128, 64, 128, 8), (128, 64, 64, 8)]
    else:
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
        conv[(triton.cdiv(t, m) * (c // n), b)](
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
