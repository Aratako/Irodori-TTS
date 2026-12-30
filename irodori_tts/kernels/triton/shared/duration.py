"""Token-sum duration kernels. Token indices are local to a padded row."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ....duration_predictor import DURATION_MAX_LOG_RATE
from ....duration_units import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _layout(
    Ids,
    Mask,
    Codes,
    Opens,
    Closes,
    Units,
    Sources,
    T,
    V: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    OPEN: tl.constexpr,
    CLOSE: tl.constexpr,
    INSIDE: tl.constexpr,
    SELF: tl.constexpr,
):
    row = tl.program_id(0)
    pair = tl.program_id(1)
    pos = tl.arange(0, N)
    off = row * T + pos
    valid = tl.load(Mask + off, pos < T, False).to(tl.int1)
    ids = tl.load(Ids + off, valid, 0).to(tl.int32)
    if pair == P:
        code = tl.load(Codes + tl.maximum(0, tl.minimum(ids, V - 1)), valid, 0).to(tl.int32)
        # A reverse scan identifies the next bracket strictly after each opener.
        nxt = tl.load(Ids + off + 1, pos + 1 < T, 0).to(tl.int32)
        ok = tl.load(Mask + off + 1, pos + 1 < T, False).to(tl.int1)
        flags = tl.load(Codes + tl.maximum(0, tl.minimum(nxt, V - 1)), ok, 0).to(tl.int32)
        # The low four bits hold the bracket flags. Higher bits rank closer events first.
        event = tl.where(flags != 0, (N - pos) * 16 + flags, 0)
        after = tl.associative_scan(event, 0, _maximum, reverse=True)
        # A token containing both a close and another open belongs to the new unit.
        end = N + 2 - after // 16 - ((after & OPEN) != 0).to(tl.int32)
        closed = tl.where(
            (code & INSIDE) != 0,
            tl.where((after & CLOSE) != 0, end, 0),
            tl.where((code & SELF) != 0, pos + 1, 0),
        )
        # Pack (start + 1, exclusive end) in base N + 1. Zero denotes no unit.
        start = tl.where((code & OPEN) != 0, (pos + 1) * (N + 1) + closed, 0)
        span = tl.associative_scan(start, 0, _maximum)
        # Preserve the exclusive end so only the first token has to pool a span.
        unit = tl.where(valid & (pos < span % (N + 1)), span, 0)
        tl.store(Units + off, unit, pos < T)
    else:
        is_open = valid & (ids == tl.load(Opens + pair))
        is_close = valid & (ids == tl.load(Closes + pair))
        tag = is_open | is_close
        # Nonnegative values address the opener. -2 silences a tag and -1 means no scope.
        source = tl.where(tag, -2, -1)
        if tl.max(tag.to(tl.int32), 0) > 0:
            raw = tl.cumsum(is_open.to(tl.int32) - is_close.to(tl.int32), 0)
            depth = raw + tl.associative_scan(tl.maximum(-raw, 0), 0, _maximum)
            # The last opening at the current depth is the enclosing tag,
            # including after a nested tag of the same kind has closed.
            for level in range(1, tl.max(depth, 0) + 1):
                last = tl.associative_scan(
                    tl.where(is_open & (depth == level), pos, -1), 0, _maximum
                )
                source = tl.where(valid & ~tag & (depth == level), last, source)
        tl.store(Sources + (row * P + pair) * T + pos, source, pos < T)


def layout(predictor, ids, mask):
    b, t = ids.shape
    n = max(32, triton.next_power_of_2(t))
    pairs = predictor.scope_open_ids.numel()
    units = ids.new_empty((b, t), dtype=torch.int32)
    sources = ids.new_empty((b, pairs, t), dtype=torch.int32)
    _layout[(b, pairs + 1)](
        ids.contiguous(),
        mask.contiguous(),
        predictor.bracket_codes,
        predictor.scope_open_ids,
        predictor.scope_close_ids,
        units,
        sources,
        t,
        predictor.bracket_codes.numel(),
        pairs,
        n,
        BRACKET_OPEN,
        BRACKET_CLOSE_FIRST,
        BRACKET_INSIDE_AFTER,
        BRACKET_SELF_CLOSED,
        num_warps=1 if n <= 128 else 4,
    )
    return units, sources


@triton.jit
def _modulation_gemv(A, B, C, WA, WB, WC, Bias, Out, M: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, 1024)
    x = tl.load(A + k, k < 768, 0.0).to(tl.float32)
    w = tl.load(WA + row[:, None] * 768 + k[None, :], k[None, :] < 768, 0.0)
    speaker = tl.sum(x[None, :] * w, 1) + tl.load(Bias + row)
    j = tl.arange(0, 512)
    y = tl.load(B + j).to(tl.float32)
    z = tl.load(C + j).to(tl.float32)
    v = tl.load(WB + row[:, None] * 512 + j[None, :])
    s = tl.load(WC + row[:, None] * 512 + j[None, :])
    voice = tl.sum(y[None, :] * v, 1)
    style = tl.sum(z[None, :] * s, 1)
    dtype: tl.constexpr = Out.dtype.element_ty
    tl.store(Out + row, speaker.to(dtype) + voice.to(dtype) + style.to(dtype))


def modulations(speaker, voice, style, weights, bias, tile):
    result = speaker.new_empty(1, bias.numel())
    _modulation_gemv[(bias.numel() // tile,)](
        speaker, voice, style, *weights, bias, result, tile, num_warps=1
    )
    return result, None, None


@triton.jit
def _modulate(
    X,
    Residual,
    PreviousGate,
    W,
    Speaker,
    Voice,
    Style,
    Y,
    Gate,
    T,
    D: tl.constexpr,
    L: tl.constexpr,
    INDEX: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, D)
    off = row * D + col
    batch = row // T
    h = tl.load(X + off)
    if PreviousGate is not None:
        gate = tl.load(PreviousGate + batch * D + col)
        h = tl.load(Residual + off) + h * gate
        tl.store(Residual + off, h)
    x = h.to(tl.float32)
    norm = x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    norm = (norm * tl.load(W + col)).to(h.dtype)
    base = (batch * L + INDEX) * 3 * D + col
    shift = tl.load(Speaker + base)
    scale = tl.load(Speaker + base + D)
    if Voice is not None:
        shift = shift + tl.load(Voice + base) + tl.load(Style + base)
        scale = scale + tl.load(Voice + base + D) + tl.load(Style + base + D)
    scale = (scale.to(tl.float32) + 1.0).to(h.dtype)
    tl.store(Y + off, norm * scale + shift)
    if row % T == 0:
        g = tl.load(Speaker + base + 2 * D)
        if Voice is not None:
            g = g + tl.load(Voice + base + 2 * D) + tl.load(Style + base + 2 * D)
        tl.store(Gate + batch * D + col, libdevice.tanh(g.to(tl.float32)))


def modulate(x, residual, gate, ln, mods, i):
    b, t, d = x.shape
    y = torch.empty_like(x)
    out_gate = x.new_empty((b, d))
    _modulate[(b * t,)](
        x,
        residual,
        gate,
        ln.weight,
        *mods,
        y,
        out_gate,
        t,
        d,
        mods[0].size(1) // (3 * d),
        i,
        ln.eps,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return y, out_gate


@triton.jit
def _logit(x, inv, W, Proj, Bias, col):
    h = (x * inv * tl.load(W + col)).to(W.dtype.element_ty)
    dot = tl.sum(h.to(tl.float32) * tl.load(Proj + col), 0)
    return (dot + tl.load(Bias)).to(W.dtype.element_ty)


@triton.jit
def _positive(logit):
    x = logit.to(tl.float32)
    return (tl.maximum(0.0, x) + libdevice.log1p(libdevice.exp(-tl.abs(x)))).to(logit.dtype)


@triton.jit
def _readout(
    X,
    Residual,
    Gate,
    Units,
    Tokens,
    Rates,
    Shares,
    TW,
    TP,
    TB,
    SW,
    SP,
    SB,
    UW,
    UP,
    UB,
    T,
    D: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    batch = row // T
    pos = row % T
    col = tl.arange(0, D)
    unit = tl.load(Units + row)
    gate = tl.load(Gate + batch * D + col)
    off = row * D + col
    x = (tl.load(Residual + off) + tl.load(X + off) * gate).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(Rates + row, _logit(x, inv, SW, SP, SB, col))
    if unit == 0:
        tl.store(Tokens + row, _positive(_logit(x, inv, TW, TP, TB, col)))
    elif unit // (N + 1) == pos + 1:
        total = tl.zeros((D,), tl.float32)
        count = 0
        for i in range(pos, unit % (N + 1)):
            j = batch * T + i
            offset = j * D + col
            member = tl.load(Units + j) == unit
            val = tl.load(Residual + offset) + tl.load(X + offset) * gate
            total += tl.where(member, val.to(tl.float32), 0.0)
            count += member.to(tl.int32)
        mean = (total / count).to(X.dtype.element_ty).to(tl.float32)
        scale = tl.rsqrt(tl.sum(mean * mean, 0) / D + EPS)
        frames = _positive(_logit(mean, scale, UW, UP, UB, col))
        tl.store(Shares + row, frames.to(tl.float32) / count)


@triton.jit
def _sum(
    Mask,
    Units,
    Sources,
    Tokens,
    Rates,
    Shares,
    Out,
    T,
    N: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    LIMIT: tl.constexpr,
):
    batch = tl.program_id(0)
    pos = tl.arange(0, N)
    row = batch * T + pos
    valid = tl.load(Mask + row, pos < T, False).to(tl.int1)
    unit = tl.load(Units + row, valid, 0)
    pairs = tl.arange(0, K)
    source = tl.load(
        Sources + (batch * P + pairs[:, None]) * T + pos[None, :],
        (pairs[:, None] < P) & valid[None, :],
        -1,
    )
    alpha = tl.load(Rates + batch * T + source, source >= 0, 0.0)
    log_rate = tl.sum(alpha.to(tl.float32), 0).to(alpha.dtype).to(tl.float32)
    silent = tl.min(source, 0) == -2
    factor = libdevice.exp(tl.maximum(-LIMIT, tl.minimum(log_rate, LIMIT))).to(alpha.dtype)
    tokens = tl.load(Tokens + row, valid & ~silent & (unit == 0), 0.0)
    share = tl.load(Shares + batch * T + unit // (N + 1) - 1, unit != 0, 0.0)
    frames = tl.where(unit != 0, share, tokens * factor)
    # A fixed reduction order avoids races when multiple tokens share a row.
    total = tl.sum(frames.to(tl.float32), 0)
    tl.store(Out + batch, libdevice.log1p(total))


def readout(predictor, x, residual, gate, units, outputs, warps):
    b, t, d = x.shape
    n = max(32, triton.next_power_of_2(t))
    params = []
    for norm, proj in (
        (predictor.token_out_norm, predictor.token_out_proj),
        (predictor.scope_rate_norm, predictor.scope_rate_out_proj),
        (predictor.unit_out_norm, predictor.unit_out_proj),
    ):
        params.extend((norm.weight, proj.weight, proj.bias))

    _readout[(b * t,)](
        x,
        residual,
        gate,
        units,
        *outputs,
        *params,
        t,
        d,
        n,
        predictor.token_out_norm.eps,
        enable_fp_fusion=False,
        num_warps=warps,
    )


def sum_duration(mask, units, sources, outputs):
    tokens, rates, shares = outputs
    b, t = tokens.shape
    n = max(32, triton.next_power_of_2(t))
    p = sources.size(1)
    # Rounding the log in half precision can move a clip across the split threshold.
    out = tokens.new_empty(b, dtype=torch.float32)
    _sum[(b,)](
        mask,
        units,
        sources,
        tokens,
        rates,
        shares,
        out,
        t,
        n,
        p,
        triton.next_power_of_2(p),
        DURATION_MAX_LOG_RATE,
        num_warps=1 if n <= 64 else 4,
    )
    return out


@triton.jit
def _pool(X, Mask, Null, Y, T, C: tl.constexpr, BLOCK: tl.constexpr, WIDTH: tl.constexpr):
    batch = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    t = tl.arange(0, BLOCK)
    valid = tl.load(Mask + batch * T + t, t < T, False).to(tl.int1)
    count = tl.sum(valid.to(tl.int32), 0)
    if Null is not None:
        state = tl.load(X + batch * T * C + col)
        value = tl.where(count > 0, state, tl.load(Null + col))
    else:
        x = tl.load(X + (batch * T + t[:, None]) * C + col[None, :], valid[:, None], 0.0)
        total = tl.sum(x.to(tl.float32), 0).to(X.dtype.element_ty)
        value = (total.to(tl.float32) / tl.maximum(count, 1)).to(X.dtype.element_ty)
    h = value.to(tl.float32)
    tl.store(Y + batch * C + col, tl.div_rn(h, 1.0 + libdevice.exp(-h)))


def pool(x, mask, null=None):
    b, t, c = x.shape
    size = triton.next_power_of_2(t)
    width = min(128, max(8, 4096 // size))
    y = x.new_empty(b, c)
    _pool[(b, c // width)](
        x.contiguous(), mask.contiguous(), null, y, t, c, size, width, num_warps=2
    )
    return y
