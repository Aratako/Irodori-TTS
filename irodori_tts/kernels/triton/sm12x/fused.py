"""Pack FP16 normalization and gated attention outputs directly into MXFP8."""

import torch
import triton
import triton.language as tl

from ..attention import gated_attention as dense_attention
from ..norm import _rms_values
from ..norm import norm as dense_norm
from .mxfp8 import _mx_buffers, _smoothing, _store_mx, _transformed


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
    )
    row = tl.program_id(0)
    x = x.to(tl.float16).to(tl.float32)
    if Smooth is not None:
        x /= tl.load(Smooth + col, col < D, 1.0).to(tl.float32)
    group = tl.arange(0, BLOCK // 32)
    _store_mx(tl.reshape(x, (BLOCK // 32, 32)), Y, S, row, group, group < D // 32, D // 32)


def norm(x, w, eps, *, mod=False, residual=None, gate=None, mx_weight=None):
    if mx_weight is None or _transformed(mx_weight):
        return dense_norm(x, w, eps, mod=mod, residual=residual, gate=gate)
    x = x.contiguous()
    d = x.shape[-1]
    assert d % 32 == 0
    y, scales = _mx_buffers(x, d)
    smooth = _smoothing(mx_weight, d)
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
        num_warps=1 if d <= 128 else 4,
    )
    return y, scales.view(torch.float8_e8m0fnu), x.shape


@triton.jit
def _store_attention(y, Y, S, Smooth, T, M: tl.constexpr, HEADS: tl.constexpr):
    pid = tl.program_id(1)
    batch = pid // HEADS
    d = pid % HEADS * 64 + tl.arange(0, 64)
    y = y.to(tl.float32)
    if Smooth is not None:
        y /= tl.load(Smooth + d)[None, :].to(tl.float32)
    group = tl.arange(0, M * 2)
    pos = tl.program_id(0) * M + group // 2
    col = pid % HEADS * 2 + group % 2
    _store_mx(tl.reshape(y, (M * 2, 32)), Y, S, batch * T + pos, col, pos < T, HEADS * 2)


def gated_attention(
    q, k, v, mask, gate, *, mx_weight, encoder=False, context=None, fp16_accum=False
):
    b, t, heads, size = q.shape
    d = heads * size
    shape = torch.Size((b, t, d))
    tile = (64, 4, 3)
    if _transformed(mx_weight):
        return dense_attention(
            q,
            k,
            v,
            mask,
            gate,
            q.new_empty(shape),
            tile,
            encoder=encoder,
            fp16_accum=fp16_accum,
            context=context,
        )
    y, scales = _mx_buffers(q.view(shape), d)
    dense_attention(
        q,
        k,
        v,
        mask,
        gate,
        y,
        tile,
        encoder=encoder,
        fp16_accum=fp16_accum,
        context=context,
        store=_store_attention,
        scales=scales,
        smooth=_smoothing(mx_weight, d),
    )
    return y, scales.view(torch.float8_e8m0fnu), shape
