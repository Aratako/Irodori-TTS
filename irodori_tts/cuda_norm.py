"""Fused normalizations for the NVIDIA inference graphs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _modulated_rms(X, Shift, Scale, Y, EPS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * DIM + col
    x = tl.load(X + offset, col < DIM, 0.0).to(tl.float32)
    shift = tl.load(Shift + col, col < DIM, 0.0).to(tl.float32)
    scale = tl.load(Scale + col, col < DIM, 0.0)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    # AdaLN adds 1 in the projection dtype before the float32 multiplication.
    factor = (1.0 + scale).to(scale.dtype).to(tl.float32)
    tl.store(Y + offset, x * inv * factor + shift, col < DIM)


def modulated_rms(x, shift, scale, eps):
    dim = x.shape[-1]
    out = torch.empty_like(x)
    _modulated_rms[(x.numel() // dim,)](x, shift, scale, out, eps, dim, triton.next_power_of_2(dim))
    return out


@triton.jit
def _norm_rope(
    Q,
    K,
    Wq,
    Wk,
    Cos,
    Sin,
    EPS: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Q and K are fresh contiguous projections. Each program owns one frame.
    row = tl.program_id(0)
    if tl.program_id(1) == 0:
        X, W = Q, Wq
    else:
        X, W = K, Wk
    col = tl.arange(0, BLOCK)
    offset = row * HEADS * D + col
    valid = col < HEADS * D
    x = tl.load(X + offset, valid, 0.0).to(tl.float32)
    weight = tl.load(W + col, valid, 0.0).to(tl.float32)
    squares = tl.reshape(x * x, (BLOCK // D, D))
    inv = tl.rsqrt(tl.sum(squares, axis=1) / D + EPS)
    y = tl.reshape(tl.reshape(x, (BLOCK // D, D)) * inv[:, None], (BLOCK,)) * weight
    y = y.to(X.dtype.element_ty).to(tl.float32)
    even, odd = tl.split(tl.reshape(y, (BLOCK // 2, 2)))
    pair = tl.arange(0, BLOCK // 2)
    angle = row * (D // 2) + pair % (D // 2)
    rotate = pair < ((HEADS + 1) // 2) * (D // 2)
    c = tl.load(Cos + angle, rotate, 1.0)
    s = tl.load(Sin + angle, rotate, 0.0)
    result = tl.join(even * c - odd * s, even * s + odd * c)
    tl.store(X + offset, tl.reshape(result, (BLOCK,)), valid)


def norm_rope(q, k, attention, cos, sin):
    heads, d = attention.heads, attention.head_dim
    _norm_rope[(q.shape[0] * q.shape[1], 2)](
        q,
        k,
        attention.q_norm.weight,
        attention.k_norm.weight,
        cos,
        sin,
        attention.q_norm.eps,
        heads,
        d,
        triton.next_power_of_2(heads * d),
    )
