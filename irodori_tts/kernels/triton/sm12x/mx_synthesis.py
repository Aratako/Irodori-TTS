"""Block-scaled time-major DACVAE synthesis filters with per-tap DC restoration."""

import triton
import triton.language as tl

from .mxfp8 import pack, project


@triton.jit
def _overlap(X, Bias, Restore, Y, T, C: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1).to(tl.int64)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < T * S * C
    acc = tl.zeros((BLOCK,), tl.float32)
    if Bias is not None:
        acc = tl.load(Bias + pos % C).to(tl.float32)
    if S == 1:
        for i in tl.static_range(7):
            frame = pos // C + i - 3
            col = i * C + pos % C
            keep = valid & (frame >= 0) & (frame < T)
            value = tl.load(X + (b * T + frame) * (7 * C) + col, keep, 0.0)
            acc += value.to(tl.float32) + tl.load(Restore + col, keep, 0.0)
    else:
        # The two halves of the kernel overlap at a half-stride offset.
        p = pos + S // 2 * C
        for i in tl.static_range(2):
            frame = p // (S * C) - i
            col = p % (S * C) + i * S * C
            keep = valid & (frame >= 0) & (frame < T)
            value = tl.load(X + (b * T + frame) * (2 * S * C) + col, keep, 0.0)
            acc += value.to(tl.float32) + tl.load(Restore + col, keep, 0.0)
    tl.store(Y + b * T * S * C + pos, acc, valid)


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
    taps = project((data, scales, x.shape), weight, b12x=layer.b12x)
    y = x.new_empty(b, t * s, c)
    _overlap[(triton.cdiv(t * s * c, 512), b)](
        taps, layer.bias if bias else None, layer.restore, y, t, c, s, 512
    )
    return y.transpose(1, 2)
