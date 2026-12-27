"""INT8 or MXFP8 Q/K with block-scaled MXFP8 P/V for the v5 Small transformer."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...mx_layout import mx_buffers, smoothing
from ...tuning.autotune import dispatch
from .mxfp8 import _store_mx


@triton.jit
def _quantize(x):
    peak = tl.max(tl.abs(x), 1).to(tl.float32)
    # Round the scale up to a power of two. E8M0 and FP32 share the same bias.
    bits = (tl.maximum(peak, 2.0**-24) / 448.0).to(tl.uint32, bitcast=True)
    exponent = (bits + 0x7FFFFF) >> 23
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    q = x.to(tl.float32) * inv[:, None]
    return q.to(tl.float8e4nv), exponent.to(tl.uint8)


@triton.jit
def _i8(x):
    peak = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-6)
    q = libdevice.rint(x * (127.0 / peak)[:, None]).to(tl.int8)
    return q, peak / 127.0


@triton.jit
def _cache_context(
    CK,
    CV,
    Mask,
    K,
    V,
    SK,
    SV,
    T,
    Width,
    Base,
    Rows,
    TagStart,
    B,
    Span,
    KS,
    VS,
    ContextStride: tl.constexpr,
    INT8: tl.constexpr,
):
    tile, pid, layer = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch = pid // 20
    head = pid % 20
    row = tl.where(batch < TagStart, batch % Rows, Rows + batch - TagStart)
    unique = Rows + B - TagStart
    col = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    if ContextStride:
        slots = Base + layer + (row * Width + col) * ContextStride
    else:
        slots = Base + (layer * unique + row) * Width + col
    src = slots[:, None].to(tl.int64) * 1280 + head * 64 + d[None, :]
    if (batch < Rows) | (batch >= TagStart):
        k = tl.load(CK + src, col[:, None] < Width, 0.0)
        dst = B * 20 * T + ((layer * unique + row) * 20 + head) * Span + col
        if INT8:
            q, scale = _i8(k.to(tl.float32))
            tl.store(SK + dst, scale)
        else:
            q, scale = _quantize(tl.reshape(k, (64, 32)))
            tl.store(SK + dst[:, None] + tl.arange(0, 2)[None, :] * KS, tl.reshape(scale, (32, 2)))
        tl.store(K + dst[:, None] * 64 + d[None, :], tl.reshape(q, (32, 64)))
    # K scales are per token and can be shared. V scales cover 32 tokens
    # and must exclude the tokens dropped by this particular CFG branch.
    keep = tl.load(Mask + batch * (T + Width) + T + col, col < Width, 0)
    v = tl.load(CV + src, keep[:, None], 0.0)
    qv, scalev = _quantize(tl.trans(v))
    base = B * 20 * T + (layer * B * 20 + pid) * Span
    tl.store(V + d[:, None] * VS + base + col[None, :], qv)
    tl.store(SV + (base // 32 + tile) * 64 + d, scalev)


def _check_batch(rows):
    # CUDA grid.y has one block per (row, head).
    limit = 65535 // 20
    if rows > limit:
        raise ValueError(
            f"MXFP8 attention supports at most {limit} rows after CFG expansion, got {rows}. "
            "Reduce the batch size."
        )


def prepare_context(kv, mask, layouts, t, layers, int8, *, context_stride=0):
    if not 0 < layers <= 65535 or t % 32:
        return None
    b, length = mask.shape
    _check_batch(b)
    _, base, rows, tag_start = layouts[0]
    width = length - t
    span = triton.cdiv(length, 64) * 64 - t
    unique = rows + b - tag_start
    if not width:
        return None
    # One target prefix is reused by all layers. Limit the persistent graph
    # workspace for large batches and fall back to packing one layer at a time.
    ks = 20 * (b * t + layers * unique * span)
    vs = 20 * (b * t + layers * b * span)
    if (ks + vs) * 66 > 128 << 20:
        return None
    k = mask.new_empty((ks, 64), dtype=torch.int8 if int8 else torch.float8_e4m3fn)
    v = mask.new_empty((64, vs), dtype=torch.float8_e4m3fn)
    sk = (
        mask.new_empty(ks, dtype=torch.half) if int8 else mask.new_empty((2, ks), dtype=torch.uint8)
    )
    sv = mask.new_empty((vs // 32, 64), dtype=torch.uint8)
    _cache_context[(span // 32, b * 20, layers)](
        kv[0].contiguous(),
        kv[1].contiguous(),
        mask,
        k,
        v,
        sk,
        sv,
        t,
        width,
        base,
        rows,
        tag_start,
        b,
        span,
        ks,
        vs,
        context_stride,
        int8,
        num_warps=4,
    )
    return k, v, sk, sv


@triton.jit
def _prepare(
    X,
    CK,
    CV,
    Mask,
    WQ,
    WK,
    Start,
    Restore,
    ContextStride: tl.constexpr,
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    T,
    L,
    Width,
    Base,
    Rows,
    TagStart,
    KS,
    VS,
    EPS: tl.constexpr,
    INT8: tl.constexpr,
):
    tile = tl.program_id(0)
    pid = tl.program_id(1)
    batch = pid // 20
    head = pid % 20
    m = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 64)
    pair = tl.arange(0, 32)
    target = m < T
    context = (m >= T) & (m < T + Width)
    if Restore is None:
        packed = batch * T + m
    else:
        target = target & tl.load(Mask + batch * (T + Width) + m, target, 0)
        packed = tl.load(Restore + batch * T + m, target, 0)
    src = packed[:, None] * 5120 + head * 64 + d[None, :]
    row = tl.where(batch < TagStart, batch % Rows, Rows + batch - TagStart)
    ctx = (
        (Base + (row * Width + m[:, None] - T) * ContextStride).to(tl.int64) * 1280
        + head * 64
        + d[None, :]
    )
    if CK is None:
        k = tl.full((32, 64), 0.0, tl.float16)
        v = tl.full((32, 64), 0.0, tl.float16)
    else:
        k = tl.load(CK + ctx, context[:, None], 0.0)
        v = tl.load(CV + ctx, context[:, None], 0.0)
    # A tile can straddle the last target and the first context key.
    # Context keys already include normalization and positional encoding.
    if CK is None or tile * 32 < T:
        if Restore is None:
            position = tl.load(Start + batch) + m
        else:
            position = tl.load(Start + packed, target, 0)
        angle = position.to(tl.float32)[:, None] * tl.exp2(-0.41524101186 * pair)[None, :]
        c = tl.where(head < 10, tl.cos(angle), 1.0)
        s = tl.where(head < 10, tl.sin(angle), 0.0)
        for i in tl.static_range(2):
            x = tl.load(X + src + i * 1280, target[:, None], 0.0).to(tl.float32)
            a, b = tl.split(tl.reshape(x, (32, 32, 2)))
            inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / 64.0 + EPS)
            weight = WQ if i == 0 else WK
            wa, wb = tl.split(tl.reshape(tl.load(weight + head * 64 + d), (32, 2)))
            a = a * inv[:, None] * wa[None, :]
            b = b * inv[:, None] * wb[None, :]
            rot = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (32, 64)).to(tl.float16)
            if i == 0:
                if INT8:
                    q, sq = _i8(rot.to(tl.float32))
                    tl.store(Q + (pid * T + m[:, None]) * 64 + d[None, :], q, target[:, None])
                    tl.store(SQ + pid * T + m, sq, target)
                else:
                    q, sq = _quantize(tl.reshape(rot, (64, 32)))
                    tl.store(
                        Q + (pid * T + m[:, None]) * 64 + d[None, :],
                        tl.reshape(q, (32, 64)),
                        target[:, None],
                    )
                    tl.store(
                        SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None],
                        tl.reshape(sq, (32, 2)),
                        target[:, None],
                    )
            else:
                k = tl.where(target[:, None], rot, k)
        v = tl.where(target[:, None], tl.load(X + src + 2560, target[:, None], 0.0), v)

    if INT8:
        k8, sk = _i8(k.to(tl.float32))
        tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], k8)
        tl.store(SK + pid * L + m, sk)
    else:
        k8, sk = _quantize(tl.reshape(k, (64, 32)))
        tl.store(K + (pid * L + m[:, None]) * 64 + d[None, :], tl.reshape(k8, (32, 64)))
        tl.store(
            SK
            + (
                pid * L + m[:, None] + tl.arange(0, 2)[None, :] * KS
                if CK is None
                else (pid * 2 + tl.arange(0, 2)[None, :]) * L + m[:, None]
            ),
            tl.reshape(sk, (32, 2)),
        )
    # V is the right operand of P @ V. Group its scales across key positions,
    # excluding masked context so its values cannot affect the block maxima.
    keep = tl.load(Mask + batch * (T + Width) + m, m < T + Width, 0)
    v8, sv = _quantize(tl.trans(tl.where(keep[:, None], v, 0.0).to(tl.float16)))
    if CK is None:
        tl.store(V + d[:, None] * VS + pid * L + m[None, :], v8)
    else:
        tl.store(V + (pid * 64 + d[:, None]) * L + m[None, :], v8)
    tl.store(SV + (pid * (L // 32) + tile) * 64 + d, sv)


@triton.jit
def _attention(
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    Mask,
    Gate,
    Restore,
    Y,
    S,
    Smooth,
    T,
    L,
    Length,
    KS,
    VS,
    KBase,
    VBase,
    Rows,
    TagStart,
    CACHED: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    Aligned: tl.constexpr,
    INT8: tl.constexpr,
):
    pid = tl.program_id(1)
    batch = pid // 20
    d = tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    q = tl.load(Q + (pid * T + m[:, None]) * 64 + d[None, :], m[:, None] < T, 0.0)
    if INT8:
        sq = tl.load(SQ + pid * T + m, m < T, 0.0).to(tl.float32)
    else:
        sq = tl.load(
            SQ + (pid * 2 + tl.arange(0, 2)[None, :]) * T + m[:, None], m[:, None] < T, 127
        )
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    if CACHED:
        row = tl.where(batch < TagStart, batch % Rows, Rows + batch - TagStart)
        kb = KBase + (row * 20 + pid % 20) * (L - T) - T
        vb = VBase + pid * (L - T) - T
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        group = start // 32 + tl.arange(0, N // 32)
        if CACHED:
            ki = tl.max_contiguous(tl.multiple_of(tl.where(n < T, pid * T, kb) + n, 32), 32)
            vi = tl.max_contiguous(tl.multiple_of(tl.where(n < T, pid * T, vb) + n, 32), 32)
            gi = tl.where(group * 32 < T, pid * T // 32, vb // 32) + group
            v = tl.load(V + d[None, :] * VS + vi[:, None])
        else:
            ki = pid * L + n
            gi = pid * (L // 32) + group
            v = tl.load(V + (pid * 64 + d[None, :]) * L + n[:, None])
        k = tl.load(K + ki[:, None] * 64 + d[None, :])
        if INT8:
            sk = tl.load(SK + ki).to(tl.float32)
        elif CACHED:
            sk = tl.load(SK + ki[:, None] + tl.arange(0, 2)[None, :] * KS)
        else:
            sk = tl.load(SK + (pid * 2 + tl.arange(0, 2)[None, :]) * L + n[:, None])
        sv = tl.load(SV + gi[None, :] * 64 + d[:, None])
        if Aligned:
            keep = tl.load(Mask + batch * Length + n)
        else:
            keep = tl.load(Mask + batch * Length + n, n < Length, 0)
        if INT8:
            score = (
                tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
                * sq[:, None]
                * sk[None, :]
            )
        else:
            score = tl.dot_scaled(q, sq, "e4m3", tl.trans(k), sk, "e4m3")
        score = tl.where(keep[None, :], score, -float("inf"))
        mx = tl.maximum(top, tl.max(score, 1))
        scale: tl.constexpr = 0.18033688011112042  # log2(e) / sqrt(64)
        ratio = tl.exp2((top - mx) * scale)
        p = tl.exp2(score * scale - (mx * scale)[:, None])
        denom = denom * ratio + tl.sum(p, 1)
        # Probabilities lie in [0, 1]. E8M0 exponent 119 represents 2**-8.
        sp = tl.full((M, N // 32), 119, tl.uint8)
        pf = (p * 256.0).to(tl.float8e4nv)
        acc = tl.dot_scaled(pf, sp, "e4m3", v, sv, "e4m3", acc * ratio[:, None])
        top = mx
    valid = m < T
    if Restore is None:
        row = batch * T + m
    else:
        valid = valid & tl.load(Mask + batch * Length + m, valid, 0)
        row = tl.load(Restore + batch * T + m, valid, 0)
    col = pid % 20 * 64 + d
    gate = tl.load(Gate + row[:, None] * 5120 + col[None, :], valid[:, None], 0.0)
    y = (acc / tl.maximum(denom, 1.0)[:, None]).to(tl.float16)
    y *= tl.sigmoid(gate.to(tl.float32)).to(tl.float16)
    if S is None:
        tl.store(Y + row[:, None] * 1280 + col[None, :], y, valid[:, None])
    else:
        y = y.to(tl.float32)
        if Smooth is not None:
            y /= tl.load(Smooth + col)[None, :].to(tl.float32)
        group = tl.arange(0, M * 2)
        block = pid % 20 * 2 + group % 2
        rows = tl.reshape(tl.join(row, row), (M * 2,))
        keep_rows = tl.reshape(tl.join(valid, valid), (M * 2,))
        _store_mx(tl.reshape(y, (M * 2, 32)), Y, S, rows, block, keep_rows, 40)


def attention(
    x,
    attn,
    start,
    mask,
    kv,
    mx_weight,
    *,
    context,
    qk_precision="int8",
    cache=None,
    layer=0,
    restore=None,
    context_stride=1,
):
    """Pack projected targets and context, then return gated values or MXFP8 blocks."""
    if qk_precision not in ("int8", "mxfp8"):
        raise ValueError("Block-scaled attention requires INT8 or MXFP8 Q/K")
    int8 = qk_precision == "int8"
    b, t = x.shape[:2] if restore is None else restore.shape
    _check_batch(b)
    shape = torch.Size((*x.shape[:2], 1280))
    length = mask.size(1)
    width = length - t
    assert x.size(-1) == 5120 and x.is_contiguous() and x.dtype == torch.float16
    assert mask.shape == (b, length) and mask.is_contiguous()
    assert start.numel() == (b if restore is None else x.size(1))
    assert attn.q_norm.weight.numel() == attn.k_norm.weight.numel() == 1280
    ck, cv = kv
    _, base, rows, tag_start = context
    padded = triton.cdiv(length, 64) * 64
    if b * padded * 1280 >= 2**31 or (restore is None and x.numel() >= 2**31):
        raise ValueError("MXFP8 attention exceeds 32-bit indexing. Reduce the batch size.")
    q = x.new_empty((b, 20, t, 64), dtype=torch.int8 if int8 else torch.float8_e4m3fn)
    sq = x.new_empty((b, 20, t)) if int8 else x.new_empty((b, 20, 2, t), dtype=torch.uint8)
    ks = vs = kbase = vbase = 0
    if cache is None:
        k = x.new_empty((b, 20, padded, 64), dtype=q.dtype)
        v = x.new_empty((b, 20, 64, padded), dtype=torch.float8_e4m3fn)
        sk = (
            x.new_empty((b, 20, padded))
            if int8
            else x.new_empty((b, 20, 2, padded), dtype=torch.uint8)
        )
        sv = x.new_empty((b, 20, padded // 32, 64), dtype=torch.uint8)
        target = padded
    else:
        k, v, sk, sv = cache
        ks, vs = k.size(0), v.size(1)
        ck = cv = None
        target = t
        kbase = 20 * (b * t + layer * (rows + b - tag_start) * (padded - t))
        vbase = 20 * (b * t + layer * b * (padded - t))
    _prepare[(target // 32, b * 20)](
        x,
        ck.contiguous() if ck is not None else None,
        cv.contiguous() if cv is not None else None,
        mask,
        attn.q_norm.weight,
        attn.k_norm.weight,
        start.contiguous(),
        restore,
        context_stride,
        q,
        k,
        v,
        sq,
        sk,
        sv,
        t,
        target,
        width,
        base,
        rows,
        tag_start,
        ks,
        vs,
        attn.q_norm.eps,
        int8,
        num_warps=4,
    )
    if mx_weight is None:
        y, scales, smooth = x.new_empty(shape), None, None
    else:
        y, scales = mx_buffers(x, 1280)
        smooth = smoothing(mx_weight, 1280)

    def run(config):
        m, warps, stages = config[:3]
        _attention[(triton.cdiv(t, m), b * 20)](
            q,
            k,
            v,
            sq,
            sk,
            sv,
            mask,
            x[..., 3840:],
            restore,
            y,
            scales,
            smooth,
            t,
            padded,
            length,
            ks,
            vs,
            kbase,
            vbase,
            rows,
            tag_start,
            cache is not None,
            m,
            64,
            padded == length,
            int8,
            num_warps=warps,
            num_stages=stages,
            maxnreg=config[3] if len(config) == 4 else None,
        )

    # On SM10x a 64-row dot_scaled lowers to a converted dense product.
    # A full 128 rows allows native tcgen05 block scales for both Q/K and P/V.
    if torch.cuda.get_device_capability(x.device)[0] == 10:
        tiles = [(128, 4, 2), (128, 4, 3)]
    else:
        tiles = [(64, 4, 2), (64, 4, 3), (128, 4, 2)]
        # Long sequences can benefit from an extra resident CTA per SM.
        if t >= 320:
            tiles.append((64, 4, 2, 128 if int8 else 160))
            if not int8:
                tiles.append((64, 2, 2))
    dispatch(
        x,
        ("int8_attention" if int8 else "mx_attention", b, t, length, scales is not None),
        tuple(("triton", tile) for tile in tiles),
        lambda choice: run(choice[1]),
    )
    if scales is None:
        return y
    return y, scales.view(torch.float8_e8m0fnu), shape
