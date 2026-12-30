"""Redistribute FP16 MMA fragments into contiguous vectors using the operand buffer."""

import cutlass as c
from cutlass import cute
from cutlass.cute.nvgpu import warp

from ... import require_sm12x
from ..shared.fusions import read, write
from ..shared.gemm import compile_gemm


@cute.jit
def shared_store(
    mma,
    acc,
    ptr,
    y,
    i,
    j,
    m,
    tid,
    bm: c.Constexpr,
    bn: c.Constexpr,
    wn: c.Constexpr,
    nthreads: c.Constexpr,
    n: c.Constexpr,
    trans: c.Constexpr,
    glu: c.Constexpr = False,
    qkvg: c.Constexpr = False,
):
    # The operand stages are dead once every warp has loaded the final K tile.
    dt = c.Float16
    cute.arch.sync_threads()
    if c.const_expr(trans):
        layout = cute.make_layout(((32, bn // 32), bm), stride=((1, bm * 32), 32))
    else:
        layout = cute.make_layout((bm, (32, bn // 32)), stride=(32, (1, bm * 32)))
    scratch = cute.make_tensor(
        ptr, cute.make_composed_layout(cute.make_swizzle(2, 3, 3), 0, layout)
    )
    st = cute.make_tiled_copy_C(
        cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(trans, 2 if (bm if trans else bn) % (16 * wn) else 4), dt
        ),
        mma,
    )
    th = st.get_slice(tid)
    cute.copy(st, th.retile(acc), th.partition_D(scratch))
    cute.arch.sync_threads()
    if c.const_expr(qkvg):
        _store_qkvg(ptr, y, i, j, m, tid, bm, bn, nthreads)
    else:
        _store_vectors(ptr, y, i, j, m, tid, bm, bn, nthreads, n, glu)


@cute.jit
def _store_vectors(
    ptr,
    y,
    i,
    j,
    m,
    tid,
    bm: c.Constexpr,
    bn: c.Constexpr,
    nthreads: c.Constexpr,
    n: c.Constexpr,
    glu: c.Constexpr,
):
    dt = c.Float16
    width = bn // 2 if glu else bn
    columns = n // 2 if glu else n
    for z in c.range_constexpr(bm * width // (8 * nthreads)):
        p = tid + z * nthreads
        r = i * bm + (p // 4) % bm
        col = j * width + (p // (bm * 4)) * 32 + (p % 4) * 8
        # Undo the shared swizzle in units of eight contiguous elements.
        src = p ^ ((p // 8) % 4)
        vec = cute.make_rmem_tensor((8,), dt)
        cute.autovec_copy(cute.make_tensor((ptr + src * 8).align(16), cute.make_layout((8,))), vec)
        if c.const_expr(glu):
            up = cute.make_rmem_tensor((8,), dt)
            cute.autovec_copy(
                cute.make_tensor((ptr + src * 8 + bm * bn // 2).align(16), cute.make_layout((8,))),
                up,
            )
            for e in c.range_constexpr(8):
                h = vec[e].to(c.Float32)
                sig = cute.arch.rcp_approx(1.0 + cute.math.exp(-h, fastmath=True))
                vec[e] = dt(h * sig) * up[e]
        if r < m and col < columns:
            cute.autovec_copy(vec, cute.local_tile(y, (8,), (r * (columns // 8) + col // 8,)))


@cute.jit
def _store_qkvg(ptr, y, i, j, m, tid, bm: c.Constexpr, bn: c.Constexpr, nthreads: c.Constexpr):
    # Eight lanes own one 64-channel head, including in partial row tiles.
    q, keys, values, gate, wq, wk, positions, eps = y
    dt = c.Float16
    for z in c.range(bm * bn // (8 * nthreads), unroll=1):
        p = tid + z * nthreads
        row = (p // 8) % bm
        r = i * bm + row
        col = (p // (bm * 8)) * 8 + p % 8
        src = (col // 4) * bm * 4 + row * 4 + col % 4
        src = src ^ ((src // 8) % 4)
        reg = cute.make_rmem_tensor((8,), dt)
        cute.autovec_copy(cute.make_tensor((ptr + src * 8).align(16), cute.make_layout((8,))), reg)
        # Q, K, V and gate each span 160 vectors of eight elements.
        offset = j * (bn // 8) + col
        dest = r * 160
        if offset < 320:
            h = offset % 160
            x = reg.load().to(c.Float32)
            u = (x * x).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            inv = cute.math.rsqrt(
                cute.arch.warp_reduction_sum(u, threads_in_group=8) / 64.0 + eps, fastmath=True
            )
            tmp = cute.make_rmem_tensor((8,), c.Float32)
            if offset < 160:
                tmp.store(x * inv * read(wq, h).to(c.Float32))
            else:
                tmp.store(x * inv * read(wk, h).to(c.Float32))
            if h < 80 and r < m:
                pos = c.Float32(c.Int32(positions[r]))
                for e in c.range_constexpr(4):
                    ang = pos * cute.math.exp2(
                        -0.41524101186 * c.Float32(h % 8 * 4 + e), fastmath=True
                    )
                    cs = cute.math.cos(ang, fastmath=False)
                    sn = cute.math.sin(ang, fastmath=False)
                    xr = tmp[2 * e]
                    xi = tmp[2 * e + 1]
                    tmp[2 * e] = xr * cs - xi * sn
                    tmp[2 * e + 1] = xr * sn + xi * cs
            if r < m:
                if offset < 160:
                    write(q, r * 160 + h, tmp.load())
                else:
                    write(keys, dest + h, tmp.load())
        else:
            if r < m:
                if offset < 480:
                    write(values, dest + offset - 320, reg.load())
                else:
                    write(gate, r * 160 + offset - 480, reg.load())


def linear(x, weight, tile, *, n_first=False):
    require_sm12x(x.device)
    n, k = weight.shape
    y = x.new_empty(*x.shape[:-1], n)
    group = (n + tile[1] - 1) // tile[1] if n_first else 1
    kernel = compile_gemm(x.device, x.dtype, True, n, k, tile, group, shared_store=shared_store)
    kernel(x.view(-1, k), weight, y.view(-1))
    return y


def qkvg(x, w, attn, positions, kv, tile, *, n_first=False):
    require_sm12x(x.device)
    b, t, _ = x.shape
    q = x.new_empty(b, t, 20, 64)
    gate = x.new_empty(b, t, 1280)
    args = (
        *(v.view(-1) for v in (q, *kv, gate, attn.q_norm.weight, attn.k_norm.weight)),
        positions.contiguous().view(-1),
        attn.q_norm.eps,
    )
    group = 5120 // tile[1] if n_first else 1
    kernel = compile_gemm(
        x.device, x.dtype, True, 5120, 1280, tile, group, shared_store=shared_store, qkvg=True
    )
    kernel(x.view(-1, 1280), w, args)
    return q, gate
