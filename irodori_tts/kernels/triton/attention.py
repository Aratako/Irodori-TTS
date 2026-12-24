"""Masked FP16 and BF16 attention with a fused output gate for diffusion and latent encoders."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_key_mask(Mask, Packed, length, words, PREFIX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    dst = Packed + row * (words + PREFIX)
    first = words
    for start in range(0, words, BLOCK):
        word = start + tl.arange(0, BLOCK)
        bit = tl.arange(0, 32)
        col = word[:, None] * 32 + bit[None, :]
        valid = tl.load(Mask + row * length + col, col < length, 0)
        bits = tl.sum(valid.to(tl.int32) << bit[None, :], axis=1)
        tl.store(dst + word, bits, word < words)
        if PREFIX:
            first = tl.minimum(first, tl.min(tl.where(bits == -1, words, word), axis=0))
    if PREFIX:
        tl.store(dst + words, first)


def pack_key_mask(mask, *, prefix):
    """Pack keys low bit first, optionally appending the number of leading full words."""
    b, length = mask.shape
    assert mask.is_contiguous() and mask.dtype == torch.bool and length > 0
    words = triton.cdiv(length, 32)
    packed = mask.new_empty((b, words + int(prefix)), dtype=torch.int32)
    _pack_key_mask[(b,)](mask, packed, length, words, int(prefix), 64)
    return packed


@triton.jit
def _latent_qk(X, Q, K, WQ, WK, Cos, Sin, T, HEADS: tl.constexpr, EPS: tl.constexpr):
    # Latent encoders rotate every head at patch positions.
    idx = tl.program_id(0)
    row, head = idx // HEADS, idx % HEADS
    col = head * 64 + tl.arange(0, 64)
    phase_idx = (row % T) * 32 + tl.arange(0, 32)
    c, s = tl.load(Cos + phase_idx), tl.load(Sin + phase_idx)
    for i in tl.static_range(2):
        x = tl.load(X + (row * 4 + i) * HEADS * 64 + col).to(tl.float32)
        w = WQ if i == 0 else WK
        x = x * tl.rsqrt(tl.sum(x * x, 0) / 64.0 + EPS) * tl.load(w + col)
        a, b = tl.split(tl.reshape(x.to(X.dtype.element_ty), (32, 2)))
        y = tl.join(a * c - b * s, a * s + b * c)
        dst = Q if i == 0 else K
        tl.store(dst + row * HEADS * 64 + col, tl.reshape(y, (64,)))


def latent_qkv(combined, attn, factors):
    b, t, width = combined.shape
    d = width // 4
    assert d == attn.heads * 64 and combined.is_contiguous()
    q = combined.new_empty(b, t, attn.heads, 64)
    k = torch.empty_like(q)
    _latent_qk[(b * t * attn.heads,)](
        combined,
        q,
        k,
        attn.q_norm.weight,
        attn.k_norm.weight,
        *factors,
        t,
        attn.heads,
        attn.q_norm.eps,
        num_warps=1,
        enable_fp_fusion=False,
    )
    v = combined.view(b, t, 4, attn.heads, 64)[:, :, 2]
    return q, k, v


@triton.jit
def _attention(
    Q,
    K,
    V,
    Mask,
    Gate,
    Y,
    T,
    L,
    Context,
    Rows,
    TagStart,
    M: tl.constexpr,
    N: tl.constexpr,
    ALIGNED: tl.constexpr,
    HEADS: tl.constexpr,
    ENCODER: tl.constexpr,
    FP16_ACCUM: tl.constexpr,
    PREFIX: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    Store: tl.constexpr,
    Scales,
    Smooth,
):
    D: tl.constexpr = HEADS * 64
    pid = tl.program_id(1)
    batch = pid // HEADS
    d = pid % HEADS * 64 + tl.arange(0, 64)
    m = tl.program_id(0) * M + tl.arange(0, M)
    qoff = (batch * T + m[:, None]) * D + d[None, :]
    q = tl.load(Q + qoff, m[:, None] < T, 0.0)
    if Context is not None:
        # The trailing tag-drop rows have their own projected text states.
        row = tl.where(batch < TagStart, batch % Rows, Rows + batch - TagStart)
        context_base = Context + row * (L - T) - T
    top = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 64), tl.float32)
    for start in range(0, L, N):
        n = start + tl.arange(0, N)
        if Context is not None:
            base = tl.where(n < T, batch * T, context_base)
            # Shared K/V spans every layer, so element offsets can exceed int32.
            rows = ((base + n).to(tl.int64) * D)[:, None]
        else:
            rows = (batch * L + n[:, None]) * D
        off = rows + d[None, :]
        voff = rows * 4 + d[None, :] if ENCODER else off
        if ALIGNED:
            k = tl.load(K + off)
            v = tl.load(V + voff)
        else:
            k = tl.load(K + off, n[:, None] < L, 0.0)
            v = tl.load(V + voff, n[:, None] < L, 0.0)
        if not FP16_ACCUM:
            score = tl.dot(q, tl.trans(k))
        else:
            score = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32)
        if Mask.dtype.element_ty == tl.int32:
            bits = tl.load(Mask + batch * (tl.cdiv(L, N) + PREFIX) + start // N)
            keep = ((bits >> tl.arange(0, N)) & 1) != 0
        elif ALIGNED:
            keep = tl.load(Mask + batch * L + n)
        else:
            keep = tl.load(Mask + batch * L + n, n < L, 0)
        score = tl.where(keep[None, :], score, -float("inf"))
        mx = tl.maximum(top, tl.max(score, 1))
        scale: tl.constexpr = 0.18033688011112042  # log2(e) / sqrt(head_dim)
        ratio = tl.exp2((top - mx) * scale)
        p = tl.exp2(score * scale - (mx * scale)[:, None])
        denom = denom * ratio + tl.sum(p, 1)
        if not FP16_ACCUM:
            acc = tl.dot(p.to(v.dtype), v, acc * ratio[:, None])
        else:
            acc = acc * ratio[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float16).to(
                tl.float32
            )
        top = mx
    gate = tl.load(Gate + (batch * T + m[:, None]) * GATE_STRIDE + d[None, :], m[:, None] < T, 0.0)
    y = (acc / tl.maximum(denom, 1.0)[:, None]).to(gate.dtype)
    y *= tl.sigmoid(gate.to(tl.float32)).to(gate.dtype)
    if Store is None:
        tl.store(Y + qoff, y, m[:, None] < T)
    else:
        Store(y, Y, Scales, Smooth, T, M, HEADS)


def gated_attention(
    q,
    k,
    v,
    mask,
    gate,
    y,
    config,
    *,
    encoder,
    fp16_accum,
    context=None,
    store=None,
    scales=None,
    smooth=None,
):
    b, t, heads, size = q.shape
    d = heads * size
    assert size == 64 and q.is_contiguous() and k.is_contiguous() and mask.is_contiguous()
    assert v.stride(-3) == 4 * d if encoder else v.is_contiguous()
    assert gate.stride(-2) in (d, 4 * d) and gate.stride(-1) == 1

    length, base, rows, tag_start = (
        context if context is not None else (k.size(1), None, None, None)
    )
    prefix = 0
    if mask.dtype == torch.int32:
        prefix = mask.size(1) - triton.cdiv(length, 32)
        assert mask.size(0) == b and prefix in (0, 1)

    m, warps, stages = config
    _attention[(triton.cdiv(t, m), b * heads)](
        q,
        k,
        v,
        mask,
        gate,
        y,
        t,
        length,
        base,
        rows,
        tag_start,
        m,
        32,
        length % 32 == 0,
        heads,
        encoder,
        fp16_accum,
        prefix,
        gate.stride(-2),
        store,
        scales,
        smooth,
        num_warps=warps,
        num_stages=stages,
    )
    return y


@triton.jit
def _phase(P, C, S, N, BASE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    pos = tl.load(P + i // 32, i < N, 0)
    angle = pos.to(tl.float32) * tl.exp2(BASE * (i % 32))
    tl.store(C + i, tl.cos(angle), i < N)
    tl.store(S + i, tl.sin(angle), i < N)


def phase(positions, *, dtype, base=10000.0):
    import math

    positions = positions.contiguous()
    c = positions.new_empty((*positions.shape, 32), dtype=dtype)
    s = torch.empty_like(c)
    _phase[(triton.cdiv(c.numel(), 256),)](positions, c, s, c.numel(), -math.log2(base) / 32)
    return c.unsqueeze(-2), s.unsqueeze(-2)
