"""Fused normalizations for the NVIDIA inference graphs."""

import torch
import triton
import triton.language as tl

from .. import row_index


@triton.jit
def _gated_product(
    X, Y, Out, SX, SY, D: tl.constexpr, SILU: tl.constexpr, BLOCK: tl.constexpr, INDEX: tl.constexpr
):
    row = tl.program_id(0).to(INDEX)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * SX + col, col < D, 0.0).to(tl.float32)
    y = tl.load(Y + row * SY + col, col < D, 0.0)
    a = tl.sigmoid(x)
    if SILU:
        a = x * a
    tl.store(Out + row * D + col, a.to(y.dtype) * y, col < D)


def gated_product(x, y, *, silu=False):
    """Round the activation to the projection dtype before the gate product."""
    width = x.shape[-1]
    out = x.new_empty(x.shape)
    rows = x.numel() // width
    sx, sy = x.stride(-2), y.stride(-2)
    _gated_product[(rows, triton.cdiv(width, 1024))](
        x, y, out, sx, sy, width, silu, 1024, row_index(rows, max(sx, sy, width))
    )
    return out


@triton.jit
def _pack_kv(
    K,
    V,
    CK,
    CV,
    Index,
    OutK,
    OutV,
    Tokens,
    FrameStride,
    ContextStride,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(Index + row)
    col = tl.arange(0, BLOCK)
    # Select the row before loading so the frame and context paths share vector loads.
    frame = source < Tokens
    offset = tl.where(frame, source * FrameStride, (source - Tokens) * ContextStride)
    src_k = tl.where(frame, K, CK)
    src_v = tl.where(frame, V, CV)
    k = tl.load(src_k + offset + col, col < D, 0.0)
    v = tl.load(src_v + offset + col, col < D, 0.0)
    tl.store(OutK + row * D + col, k, col < D)
    tl.store(OutV + row * D + col, v, col < D)


def pack_kv(k, v, key, value, index):
    """Gather frame and condition rows directly into the two FlashAttention inputs."""
    dim = k.shape[-2] * k.shape[-1]
    keys = k.new_empty(len(index), *k.shape[-2:])
    values = torch.empty_like(keys)
    _pack_kv[(len(index),)](
        k,
        v,
        key,
        value,
        index,
        keys,
        values,
        k.shape[1],
        k.stride(1),
        key.stride(1),
        dim,
        triton.next_power_of_2(dim),
        num_warps=8 if dim > 1024 else 4,
    )
    return keys, values


@triton.jit
def _bert_rope(QKV, Cos, Sin, WIDTH, HEADS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # ModernBERT pairs the two halves of each head, unlike the DiT's even/odd pairs.
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < HEADS * D
    angle = (row % WIDTH) * D + col % (D // 2)
    c = tl.load(Cos + angle, valid, 1.0).to(tl.float32)
    s = tl.load(Sin + angle, valid, 0.0).to(tl.float32)
    ptr = QKV + row * 3 * HEADS * D + col // (D // 2) * D + col % (D // 2)
    a = tl.load(ptr, valid, 0.0).to(tl.float32)
    b = tl.load(ptr + D // 2, valid, 0.0).to(tl.float32)
    tl.store(ptr, a * c - b * s, valid)
    tl.store(ptr + D // 2, a * s + b * c, valid)


def bert_rope(qkv, cos, sin):
    heads, dim = qkv.shape[-2:]
    _bert_rope[(len(qkv),)](
        qkv, cos, sin, cos.shape[1], heads, dim, triton.next_power_of_2(heads * dim)
    )


@triton.jit
def _rms_values(
    X,
    Shift,
    Scale,
    Update,
    Gate,
    Groups: tl.constexpr,
    Prescaled: tl.constexpr,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0).to(INDEX) * DIM + col
    x = tl.load(X + offset, col < DIM, 0.0).to(tl.float32)
    if Update is not None:
        update = tl.load(Update + offset, col < DIM, 0.0).to(tl.float32)
        if Gate is not None:
            gate = tl.load(Gate + col, col < DIM, 0.0).to(tl.float32)
            update *= gate
            if not Prescaled:
                # Standard graph projections round the gate product before addition.
                update = update.to(X.dtype.element_ty).to(tl.float32)
        x = (x + update).to(X.dtype.element_ty).to(tl.float32)
        tl.store(X + offset, x, col < DIM)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    scale = tl.load(Scale + (tl.program_id(0) % Groups) * DIM + col, col < DIM, 0.0)
    if not Prescaled:
        scale = (1.0 + scale).to(scale.dtype)
    result = x * inv * scale.to(tl.float32)
    if Shift is not None:
        result += tl.load(Shift + col, col < DIM, 0.0).to(tl.float32)
    return result, offset, col


@triton.jit
def _modulated_rms(
    X,
    Shift,
    Scale,
    Y,
    Update,
    Gate,
    Groups: tl.constexpr,
    Prescaled: tl.constexpr,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX: tl.constexpr,
):
    result, offset, col = _rms_values(
        X, Shift, Scale, Update, Gate, Groups, Prescaled, EPS, DIM, BLOCK, INDEX
    )
    tl.store(Y + offset, result, col < DIM)


def norm(x, w, eps, *, mod=False, residual=None, gate=None):
    """Fused graph weights contain the complete scale, including the AdaLN offset."""
    x = x.contiguous()
    dim = x.shape[-1]
    out = torch.empty_like(x)
    _modulated_rms[(x.numel() // dim,)](
        x if residual is None else residual,
        w[0] if mod else None,
        w[1] if mod else w,
        out,
        None if residual is None else x,
        gate,
        1 if mod else w.numel() // dim,
        True,
        eps,
        dim,
        triton.next_power_of_2(dim),
        row_index(x.numel() // dim, dim),
        num_warps=1 if dim <= 128 else 4,
    )
    return out


def modulated_rms(x, shift, scale, eps, update=None, gate=None):
    dim = x.shape[-1]
    out = torch.empty_like(x)
    _modulated_rms[(x.numel() // dim,)](
        x,
        shift,
        scale,
        out,
        update,
        gate,
        1,
        False,
        eps,
        dim,
        triton.next_power_of_2(dim),
        row_index(x.numel() // dim, dim),
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _norm_rope(
    Q,
    K,
    V,
    Keys,
    Values,
    OutQ,
    Positions,
    STRIDE: tl.constexpr,
    Wq,
    Wk,
    Cos,
    Sin,
    EPS: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX: tl.constexpr,
):
    # One row may contain the entire QKVG projection.
    row = tl.program_id(0).to(INDEX)
    if tl.program_id(1) == 0:
        X, W = Q, Wq
    else:
        X, W = K, Wk
    col = tl.arange(0, BLOCK)
    offset = row * STRIDE + col
    valid = col < HEADS * D
    x = tl.load(X + offset, valid, 0.0).to(tl.float32)
    weight = tl.load(W + col, valid, 0.0).to(tl.float32)
    squares = tl.reshape(x * x, (BLOCK // D, D))
    inv = tl.rsqrt(tl.sum(squares, axis=1) / D + EPS)
    y = tl.reshape(tl.reshape(x, (BLOCK // D, D)) * inv[:, None], (BLOCK,)) * weight
    if Positions is None:
        y = y.to(X.dtype.element_ty).to(tl.float32)
    even, odd = tl.split(tl.reshape(y, (BLOCK // 2, 2)))
    pair = tl.arange(0, BLOCK // 2)
    angle = row * (D // 2) + pair % (D // 2)
    rotate = pair < ((HEADS + 1) // 2) * (D // 2)
    if Positions is None:
        c = tl.load(Cos + angle, rotate, 1.0)
        s = tl.load(Sin + angle, rotate, 0.0)
    else:
        pos = tl.load(Positions + row)
        theta = pos.to(tl.float32) * tl.exp2((-2.0 * 13.28771237955 / D) * (pair % (D // 2)))
        c = tl.where(rotate, tl.cos(theta), 1.0)
        s = tl.where(rotate, tl.sin(theta), 0.0)
    result = tl.join(even * c - odd * s, even * s + odd * c)
    if Keys is not None and tl.program_id(1) == 1:
        slot = row * HEADS * D + col
        tl.store(Keys + slot, tl.reshape(result, (BLOCK,)), valid)
        if Values is not None:
            tl.store(Values + slot, tl.load(V + offset, valid, 0.0), valid)
    elif OutQ is not None:
        tl.store(OutQ + row * HEADS * D + col, tl.reshape(result, (BLOCK,)), valid)
    else:
        tl.store(X + offset, tl.reshape(result, (BLOCK,)), valid)


def norm_rope(
    q, k, attention, cos, sin, v=None, keys=None, values=None, *, out_q=None, positions=None
):
    heads, d = attention.heads, attention.head_dim
    _norm_rope[(q.shape[0] * q.shape[1], 2)](
        q,
        k,
        v,
        keys,
        values,
        out_q,
        positions,
        q.stride(1),
        attention.q_norm.weight,
        attention.k_norm.weight,
        cos,
        sin,
        attention.q_norm.eps,
        heads,
        d,
        triton.next_power_of_2(heads * d),
        row_index(q.shape[0] * q.shape[1], q.stride(1)),
    )


def qk(x, attn, positions, kv=None):
    """Write contiguous queries and fill the target slots of the K/V destination."""
    b, t, _ = x.shape
    q = x.new_empty(b, t, attn.heads, attn.head_dim)
    k, v = (torch.empty_like(q), None) if kv is None else kv
    q_in, k_in, v_in, _ = x.chunk(4, -1)
    norm_rope(q_in, k_in, attn, None, None, v_in, k, v, out_q=q, positions=positions.contiguous())
    return q, k
