"""Single-window MXFP8 pointwise decoder convolution for SM12x."""

import torch
import triton
import triton.language as tl

from ... import require_sm12x
from ...mx_layout import WINDOW
from ...tuning.autotune import dispatch
from ..blackwell.mx_scale import quantize_mx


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


def pointwise(x, layer, alpha, skip):
    require_sm12x(x.device)
    b, t, c = x.shape
    block = WINDOW[c]
    windows = triton.cdiv(t, block)
    y = torch.empty_like(x)

    def run(warps):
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
        lambda choice: run(choice[1][0]),
    )
    return y
