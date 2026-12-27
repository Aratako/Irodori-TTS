"""v5 Small DiT QKVG projection with per-head RMSNorm, rotary and direct cache stores."""

import triton
import triton.language as tl


@triton.jit
def _tile(M, BM: tl.constexpr, BN: tl.constexpr, GROUP: tl.constexpr, ORDER: tl.constexpr):
    pid = tl.program_id(0)
    NT: tl.constexpr = 5120 // BN
    rows = tl.cdiv(M, BM)
    first = pid // (NT * GROUP) * GROUP
    height = 1 if GROUP == 1 else tl.minimum(rows - first, GROUP)
    i = (first + pid % height) * BM
    tile = pid % (NT * GROUP) // height
    if ORDER == 1:
        tile = tile % 4 * (1280 // BN) + tile // 4
    j = tile * BN
    return i, j


@triton.jit
def _store(
    acc,
    Q,
    Keys,
    Values,
    Gate,
    WQ,
    WK,
    Positions,
    r,
    j,
    col,
    M,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    raw = acc.to(Q.dtype.element_ty)
    dest = r * 1280
    if j < 2560:
        src = tl.where(j < 1280, WQ, WK)
        weight = tl.load(src + col % 1280).to(tl.float32)
        x = tl.reshape(raw.to(tl.float32), (BM * (BN // 64), 64))
        inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 64.0) + EPS)
        y = tl.reshape(x * inv[:, None], (BM, BN)) * weight[None, :]
        # Only the first ten heads of each projection use rotary embeddings.
        if j % 1280 < 640:
            pair = tl.arange(0, BN // 2)
            pos = tl.load(Positions + r, r < M, 0).to(tl.int32)
            freq = tl.exp2(-0.41524101186 * (pair % 32))
            theta = pos[:, None].to(tl.float32) * freq[None, :]
            c, s = tl.cos(theta), tl.sin(theta)
            a0, a1 = tl.split(tl.reshape(y, (BM, BN // 2, 2)))
            y = tl.reshape(tl.join(a0 * c - a1 * s, a0 * s + a1 * c), (BM, BN))
        if j < 1280:
            tl.store(Q + r[:, None] * 1280 + col[None, :], y, r[:, None] < M)
        else:
            tl.store(Keys + dest[:, None] + (col[None, :] - 1280), y, r[:, None] < M)
    else:
        if j < 3840:
            tl.store(Values + dest[:, None] + (col[None, :] - 2560), raw, r[:, None] < M)
        else:
            tl.store(Gate + r[:, None] * 1280 + (col[None, :] - 3840), raw, r[:, None] < M)


@triton.jit
def _project(
    X,
    W,
    Q,
    Keys,
    Values,
    Gate,
    WQ,
    WK,
    Positions,
    M,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HALF: tl.constexpr,
    GROUP: tl.constexpr,
    ORDER: tl.constexpr,
):
    i, j = _tile(M, BM, BN, GROUP, ORDER)
    r = i + tl.arange(0, BM)
    col = j + tl.arange(0, BN)
    DT: tl.constexpr = tl.float16 if HALF else tl.float32
    acc = tl.full((BM, BN), 0, DT)
    for p in range(0, 1280, BK):
        k = p + tl.arange(0, BK)
        a = tl.load(X + r[:, None] * 1280 + k[None, :], r[:, None] < M, 0.0)
        w = tl.load(W + col[:, None] * 1280 + k[None, :])
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=DT)
    _store(acc, Q, Keys, Values, Gate, WQ, WK, Positions, r, j, col, M, EPS, BM, BN)


def _launch(kernel, x, operands, attn, positions, kv, tile, fp16_accum):
    b, t, _ = x.shape
    bm, bn, bk, stages, group, order = tile
    q = x.new_empty(b, t, 20, 64)
    gate = x.new_empty(b, t, 1280)
    kernel[(triton.cdiv(b * t, bm) * (5120 // bn),)](
        *operands,
        q,
        *kv,
        gate,
        attn.q_norm.weight,
        attn.k_norm.weight,
        positions.contiguous(),
        b * t,
        attn.q_norm.eps,
        bm,
        bn,
        bk,
        fp16_accum,
        group,
        order,
        num_warps=4,
        num_stages=stages,
    )
    return q, gate


def project(x, w, attn, positions, kv, tile, *, fp16_accum):
    return _launch(_project, x, (x, w), attn, positions, kv, tile, fp16_accum)
