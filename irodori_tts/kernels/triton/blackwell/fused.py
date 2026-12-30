"""Pack FP16 normalization and gated attention outputs directly into MXFP8."""

import torch
import triton
import triton.language as tl

from ...mx_layout import mx_buffers, smoothing
from .. import row_index
from ..shared import attention
from ..shared.norm import _rms_values
from ..shared.norm import norm as dense_norm
from .mxfp8 import _store_mx


@triton.jit
def _norm(
    X,
    Y,
    W,
    EPS: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    MOD: tl.constexpr,
    Residual,
    Gate,
    S,
    Smooth,
    INDEX: tl.constexpr,
):
    x, _, col = _rms_values(
        X if Residual is None else Residual,
        W if MOD else None,
        W + D if MOD else W,
        None if Residual is None else X,
        Gate,
        H,
        True,
        EPS,
        D,
        BLOCK,
        INDEX,
    )
    row = tl.program_id(0).to(INDEX)
    x = x.to(tl.float16).to(tl.float32)
    if Smooth is not None:
        x /= tl.load(Smooth + col, col < D, 1.0).to(tl.float32)
    group = tl.arange(0, BLOCK // 32)
    _store_mx(tl.reshape(x, (BLOCK // 32, 32)), Y, S, row, group, group < D // 32, D // 32)


def norm(x, w, eps, *, mod=False, residual=None, gate=None, mx_weight=None):
    if mx_weight is None:
        return dense_norm(x, w, eps, mod=mod, residual=residual, gate=gate)
    x = x.contiguous()
    d = x.shape[-1]
    assert d % 32 == 0
    y, scales = mx_buffers(x, d)
    smooth = smoothing(mx_weight, d)
    _norm[(x.numel() // d,)](
        x,
        y,
        w,
        eps,
        d,
        1 if mod else w.numel() // d,
        triton.next_power_of_2(d),
        mod,
        residual,
        gate,
        scales,
        smooth,
        row_index(x.numel() // d, d),
        num_warps=1 if d <= 128 else 4,
    )
    return y, scales.view(torch.float8_e8m0fnu), x.shape


@triton.jit
def _store_attention(y, Y, S, Smooth, first, T, M: tl.constexpr, HEADS: tl.constexpr):
    pid = tl.program_id(1)
    d = pid * 64 + tl.arange(0, 64)
    y = y.to(tl.float32)
    if Smooth is not None:
        y /= tl.load(Smooth + d)[None, :].to(tl.float32)
    group = tl.arange(0, M * 2)
    pos = tl.program_id(0) * M + group // 2
    col = pid * 2 + group % 2
    _store_mx(tl.reshape(y, (M * 2, 32)), Y, S, first + pos, col, pos < T, HEADS * 2)


def gated_attention(q, gate, mx_weight, *, layout=None, layer=None, half=False, encoder=None):
    b, t, heads, size = q.shape
    d = heads * size
    shape = torch.Size((b, t, d))
    tile = (64, 4, 3)

    def run(y, **kwargs):
        if layout is not None:
            return attention.paged(q[0], layout, layer, gate, y, tile, half, **kwargs)
        return attention.gated_attention(q, *encoder, gate, y, tile, **kwargs)

    y, scales = mx_buffers(q.view(shape), d)
    run(y, store=_store_attention, scales=scales, smooth=smoothing(mx_weight, d))
    return y, scales.view(torch.float8_e8m0fnu), shape
