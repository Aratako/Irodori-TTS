"""Single-wave QKVG through gated paged attention for v5 Small.

One cluster owns a sequence and head. Partition the cluster by 128-frame
query tile, then by projection panel. Each query owner keeps its own Q and
gate and receives K/V from all tiles via distributed shared memory. Only
the gated attention result goes to global memory.
"""

from functools import cache

import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.memory import SmemAllocator

from .. import element_type
from ..shared.fusions import _rotate, fake, read, write
from ..sm90_plus.norm import _normalize
from .attention import _Attention, _commit, _issue, _wait
from .projection import _Projection


class _Joint:
    def __init__(self, dtype, tiles, panels, ldred):
        self.dtype = dtype
        self.input_type = dtype
        self.tmem = 256
        self.parallel = False
        self.dual = False
        self.context = 128
        self.tiles = tiles
        self.panels = panels
        self.ranks = tiles * panels
        self.n = 256 // panels
        self.stages = {1: 4, 2: 7, 4: 9}[panels]
        # The gathered context adds at most one 128-key block.
        self.kv_tiles = tiles + 1
        self.gate_slot = 1 + 2 * self.kv_tiles
        self.projection = _Projection(dtype, (self.n, self.stages), False, 0)
        self.attention = _Attention(dtype, 1, ldred, True, 32, 20, None, stages=self.kv_tiles)

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, dest, stream):
        a, b, ga, gb, la, lb, mma = self.projection.operands(x, w, 128, tcgen05.CtaGroup.ONE, 64)
        qk, pv, lq, lk, lv = self.attention.operands()
        sequences = dest[7].shape[0] - 1
        self.kernel(
            a, b, ga, gb, la, lb, mma, qk, pv, lq, lk, lv, dest, x.shape[0], None, None
        ).launch(
            grid=(sequences * 20 * self.ranks, 1, 1),
            cluster=(self.ranks, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def exchange(
        self,
        acc,
        scratch,
        tmp,
        tile,
        panel,
        head,
        tid,
        rows,
        begin,
        live,
        length,
        pages,
        dest,
        ready,
    ):
        wq, wk, cos, sin, keys, values, _, _, _, _, eps = dest
        # Hide both the indirect page reads and the RoPE table behind the GEMM.
        # Warps 0:4 transpose the projection, 4:6 issue MMA/TMA, 6:8 gather KV.
        first = tid % 128 // 32 * 32 + tid % 32 // 8
        col = head * 8 + tid % 8
        wt = cute.make_rmem_tensor((8, 2), self.dtype)
        cs = cute.make_rmem_tensor((4, 8), c.Float32)
        sn = cute.make_rmem_tensor((4, 8), c.Float32)
        ctx = cute.make_rmem_tensor((8, 2, self.context // 8), self.dtype)
        if (tid < 128) & (panel < 2):
            if panel == 0:
                wt[None, 0].store(read(wq, col))
            else:
                wt[None, 0].store(read(wk, col))
            if c.const_expr(self.panels == 1):
                wt[None, 1].store(read(wk, col))
            if head < 10:
                for d in c.range_constexpr(8):
                    angle = c.min(begin + tile * 128 + first + d * 4, rows - 1) * 8 + tid % 8
                    cute.autovec_copy(cute.local_tile(cos, (4,), (angle,)), cs[None, d])
                    cute.autovec_copy(cute.local_tile(sin, (4,), (angle,)), sn[None, d])
        if (tid >= 192) & (panel == 0):
            ctx.fill(0.0)
            for j in c.range_constexpr(self.context // 8):
                r = live + j * 8 + tid % 64 // 8
                if r < length:
                    idx = pages[r] * 160 + col
                    ctx[None, 0, j].store(read(keys, idx))
                    ctx[None, 1, j].store(read(values, idx))

        # Reclaim both GEMM rings for [Q, K..., V..., gate] and transpose
        # scratch. No remote store may race a peer's last MMA.
        _wait(ready, 0)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if (tid >= 192) & (panel == 0):
            # Retire context registers before transposing projection panels.
            # Even masked PV multiplies by V, so clear the rest of its tile.
            zero = cute.make_rmem_tensor((8,), self.dtype)
            zero.fill(0.0)
            for j in c.range_constexpr(self.context // 8):
                r = live + j * 8 + tid % 64 // 8
                vec = r * 8 + ((r % 8) ^ (tid % 8))
                write(scratch, 1024 + vec, ctx[None, 0, j].load())
                write(scratch, (1 + self.kv_tiles) * 1024 + vec, ctx[None, 1, j].load())
                if c.const_expr(self.dual):
                    # Both PV tiles execute even if every key in the second is masked.
                    for offset in c.range_constexpr(self.context, 256, self.context):
                        if r + offset < 256:
                            write(
                                scratch, (1 + self.kv_tiles) * 1024 + offset * 8 + vec, zero.load()
                            )
                else:
                    if r + 128 < cute.ceil_div(length, 128) * 128:
                        write(scratch, 2048 + vec, zero.load())
                        write(scratch, (2 + self.kv_tiles) * 1024 + vec, zero.load())
        # Paired panels can transpose V/gate on the producer warpgroup
        # while the first group normalizes Q/K. Give each its own scratch.
        groups = 2 if self.parallel else 1
        if tid < groups * 128:
            for t in c.range_constexpr(self.n // (64 * groups)):
                if c.const_expr(self.parallel):
                    warpgroup = tid // 128
                    part = panel if warpgroup == 0 else 3 - panel
                    area = cute.make_tensor(
                        (tmp.iterator + warpgroup * 8192).align(1024), tmp.layout
                    )
                    vals = self.projection.head_tile(acc, area, warpgroup, tid % 128, first)
                else:
                    part = t if c.const_expr(self.panels == 1) else (panel if t == 0 else 3 - panel)
                    vals = self.projection.head_tile(acc, tmp, t, tid, first)
                if part < 2:
                    for d in c.range_constexpr(8):
                        y = _normalize(
                            vals[None, d].load(), wt[None, t % 2].load(), eps, packed=True
                        )
                        vals[None, d].store(y.to(self.dtype))
                    if head < 10:
                        for d in c.range_constexpr(8):
                            y = _rotate(
                                vals[None, d].load().to(c.Float32), cs[None, d], sn[None, d]
                            )
                            vals[None, d].store(y.to(self.dtype))
                for d in c.range_constexpr(8):
                    r = first + d * 4
                    vec = r * 8 + ((r % 8) ^ (tid % 8))
                    if part == 0:
                        write(scratch, vec, vals[None, d].load())
                    elif part == 3:
                        if c.const_expr(self.panels == 4):
                            gate = cute.make_tensor(
                                cute.arch.map_dsmem_ptr(scratch.iterator, 0), scratch.layout
                            )
                        else:
                            gate = scratch
                        write(gate, vec + self.gate_slot * 1024, vals[None, d].load())
                    elif tile * 128 + r < live:
                        slot = 1 + (part - 1) * self.kv_tiles + tile
                        for peer in c.range_constexpr(self.tiles):
                            remote = cute.make_tensor(
                                cute.arch.map_dsmem_ptr(scratch.iterator, peer * self.panels),
                                scratch.layout,
                            )
                            write(remote, slot * 1024 + vec, vals[None, d].load())
            cute.arch.fence_view_async_tmem_op("load")
        cute.arch.fence_view_async_shared()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    @cute.jit
    def attend(
        self, qk, pv, lq, lk, lv, scratch, base, bars, length, begin, live, head, tid, wid, y
    ):
        sq = cute.make_tensor(cute.recast_ptr(scratch.iterator, lq.inner), lq.outer)
        sk = cute.make_tensor(
            cute.recast_ptr((scratch.iterator + 8192).align(1024), lk.inner), lk.outer
        )
        sv = cute.make_tensor(
            cute.recast_ptr((scratch.iterator + (1 + self.kv_tiles) * 8192).align(1024), lv.inner),
            lv.outer,
        )
        sg = cute.make_tensor(
            (scratch.iterator + self.gate_slot * 8192).align(1024), cute.make_layout(8192)
        )
        if c.const_expr(self.dual):
            self.dual_attention(
                qk, pv, sq, sk, sv, sg, scratch, base, bars, length, begin, live, head, tid, wid, y
            )
        else:
            self.stream_attention(
                qk, pv, sq, sk, sv, sg, base, bars, length, begin, live, head, tid, wid, y
            )

    @cute.jit
    def stream_attention(
        self, qk, pv, sq, sk, sv, sg, base, bars, length, begin, live, head, tid, wid, y
    ):
        score_ready, free, prob_ready, done = bars
        score = cute.make_tensor(base, qk.make_fragment_C(qk.partition_shape_C((128, 128))).layout)
        prob = cute.make_tensor(
            cute.recast_ptr(base + 128, dtype=self.dtype),
            pv.make_fragment_A(pv.partition_shape_A((128, 128))).layout,
        )
        out = cute.make_tensor(
            base + 192, pv.make_fragment_C(pv.partition_shape_C((128, 64))).layout
        )
        # Consume the partial tile first. Its PV overlaps the unmasked softmax.
        last = (length - 1) // 128
        if wid == 4:
            qa = qk.make_fragment_A(sq)
            kb = qk.make_fragment_B(sk)
            vb = pv.make_fragment_B(sv)
            _issue(qk, qa[None, None, None, 0], kb[None, None, None, last], score, False)
            _commit(score_ready)
            for i in c.range(0, last, unroll=1):
                _wait(free, i & 1)
                _issue(
                    qk, qa[None, None, None, 0], kb[None, None, None, last - 1 - i], score, False
                )
                _commit(score_ready)
                _wait(prob_ready, i & 1)
                _issue(pv, prob, vb[None, None, None, last - i], out, i > 0)
                _commit(done)
            _wait(prob_ready, last & 1)
            _issue(pv, prob, vb[None, None, None, 0], out, length > 128)
            _commit(done)
        elif wid < 4:
            top, total = c.Float32(-c.Float32.inf), c.Float32(0.0)
            s = score[(None, None), 0, 0]
            top, total = self.attention.update(
                0,
                True,
                (length - 1) % 128 + 1,
                0,
                s,
                prob,
                out,
                top,
                total,
                score_ready,
                free,
                prob_ready,
                done,
                tid,
            )
            for i in c.range(1, last + 1, unroll=1):
                top, total = self.attention.update(
                    i,
                    False,
                    128,
                    0,
                    s,
                    prob,
                    out,
                    top,
                    total,
                    score_ready,
                    free,
                    prob_ready,
                    done,
                    tid,
                )
            _wait(done, last & 1)
            self.attention.epilogue(
                out, total, sq[None, None, None, 0], sg, y, begin, begin + live, head, tid
            )

    @cute.jit
    def pad(self, y, row, col, zero):
        write(y, row * 160 + col, zero)

    @cute.jit
    def zero_rows(self, y, start, stop, head, tid):
        zero = cute.make_rmem_tensor((8,), self.dtype)
        zero.fill(0.0)
        for r in c.range(start + tid // 8, stop, 32):
            self.pad(y, r, head * 8 + tid % 8, zero.load())

    @cute.kernel
    def kernel(
        self,
        a: cute.CopyAtom,
        b: cute.CopyAtom,
        ga: cute.Tensor,
        gb: cute.Tensor,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        mma: cute.TiledMma,
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        lq: cute.ComposedLayout,
        lk: cute.ComposedLayout,
        lv: cute.ComposedLayout,
        dest,
        rows: c.Int32,
        sx,
        sw,
    ):
        bid, _, _ = cute.arch.block_idx()
        seq, head, rank = bid // (20 * self.ranks), bid // self.ranks % 20, bid % self.ranks
        tid, _, _ = cute.arch.thread_idx()
        wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile, panel = rank // self.panels, rank % self.panels
        pages, counts, cu, y = dest[6:10]
        begin = cu[seq]
        live = cu[seq + 1] - begin
        length = counts[seq]
        smem = SmemAllocator()
        ptr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        full = smem.allocate_tensor(
            c.Int64, 2 * self.stages + (6 if sx is not None else 5), byte_alignment=8
        ).iterator
        empty = full + self.stages
        ready = empty + self.stages
        bars = (ready + 1, ready + 2, ready + 3, ready + 4)
        if wid == 5:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for s in c.range_constexpr(2 * self.stages + 2):
                    cute.arch.mbarrier_init(full + s, 1)
                if c.const_expr(not self.dual):
                    cute.arch.mbarrier_init(ready + 2, 4)
                    cute.arch.mbarrier_init(ready + 3, 4)
                if c.const_expr(sx is not None):
                    cute.arch.mbarrier_init(ready + 5, 4)
                cute.arch.mbarrier_init(ready + 4, 1)
            cute.arch.mbarrier_init_fence()
        if wid == 0:
            cute.arch.alloc_tmem(self.tmem, ptr, False)
            cute.arch.relinquish_tmem_alloc_permit(False)
        cute.arch.barrier()
        # Explicitly alias dead GEMM storage. With four panels per CTA the
        # attention scratch extends past the A ring into the B ring.
        arena = smem.allocate_tensor(
            self.dtype, (128 + self.n) * 64 * self.stages, byte_alignment=1024
        )
        sa = cute.make_tensor(
            cute.recast_ptr(arena.iterator, la.inner, dtype=self.input_type), la.outer
        )
        sb = cute.make_tensor(
            cute.recast_ptr(
                (arena.iterator + 8192 * self.stages).align(1024), lb.inner, dtype=self.input_type
            ),
            lb.outer,
        )
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
        acc = cute.make_tensor(
            base, mma.make_fragment_C(mma.partition_shape_C((128, self.n))).layout
        )
        if c.const_expr(self.panels == 1):
            weights = (head, head + 20, head + 40, head + 60)
        elif c.const_expr(self.panels == 2):
            # Pair Q/gate and K/V to keep both consumer inputs local.
            weights = (head + panel * 20, head + (3 - panel) * 20)
        else:
            weights = (head + panel * 20,)
        if c.const_expr(sx is not None):
            self.mx_mainloop(
                smem,
                tid,
                wid,
                a,
                b,
                ga,
                gb,
                sa,
                sb,
                mma,
                acc,
                full,
                empty,
                ready,
                weights,
                sx,
                sw,
                rows,
                begin + tile * 128,
            )
        else:
            self.projection.short_mainloop(
                wid - 4,
                a,
                b,
                cute.domain_offset((begin + tile * 128, 0), ga),
                gb,
                sa,
                sb,
                mma,
                acc,
                full,
                empty,
                ready,
                weights,
            )
        scratch = cute.make_tensor(arena.iterator, cute.make_layout((self.gate_slot + 1) * 8192))
        tmp = cute.make_tensor(
            (arena.iterator + (self.gate_slot + 1) * 8192).align(1024), cute.make_layout(8192)
        )
        self.exchange(
            acc[(None, None), 0, 0],
            scratch,
            tmp,
            tile,
            panel,
            head,
            tid,
            rows,
            begin,
            live,
            length,
            pages[seq, None],
            dest,
            ready,
        )
        if (panel == 0) & (live > tile * 128) & (length > 0):
            self.attend(
                qk,
                pv,
                lq,
                lk,
                lv,
                scratch,
                base,
                bars,
                length,
                begin + tile * 128,
                c.min(live - tile * 128, 128),
                head,
                tid,
                wid,
                y,
            )
        if (rank == 0) & (length == 0):
            self.zero_rows(y, begin, begin + live, head, tid)
        if (rank == self.ranks - 1) & (seq == 0):
            # Spare graph rows have no cluster, but residuals still consume them.
            self.zero_rows(y, cu[counts.shape[0] - 1], rows, head, tid)
        cute.arch.barrier()
        if wid == 0:
            cute.arch.dealloc_tmem(base, self.tmem, False)


@cache
def _compile(device, dtype, tiles, panels):
    dt = element_type(dtype)
    ldred = torch.cuda.get_device_capability(device) == (10, 3)

    def matrix(rows):
        return cute.runtime.make_fake_compact_tensor(
            dt, (rows, 1280), stride_order=(1, 0), assumed_align=16
        )

    pages = cute.runtime.make_fake_compact_tensor(
        c.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4
    )
    dest = (
        fake(dt),
        fake(dt),
        fake(c.Float32),
        fake(c.Float32),
        fake(dt),
        fake(dt),
        pages,
        fake(c.Int32, 4),
        fake(c.Int32, 4),
        fake(dt),
        c.Float32(0),
    )
    with torch.cuda.device(device):
        return cute.compile(
            _Joint(dt, tiles, panels, ldred),
            matrix(cute.sym_int()),
            matrix(5120),
            dest,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def projected_attention(x, weight, attn, cos, sin, layout, layer):
    out = torch.empty_like(x)
    tensors = (attn.q_norm.weight, attn.k_norm.weight, cos, sin, layout.keys, layout.values)
    dest = (
        *(t.view(-1) for t in tensors),
        layout.pages[layer],
        layout.counts,
        layout.cu_q,
        out.view(-1),
        attn.q_norm.eps,
    )
    tiles = (layout.max_q + 127) // 128
    # Keep at most seven 20-head CTA sets in one wave.
    sets = tiles * (len(layout.counts) - 1)
    panels = 4 if sets == 1 else 2 if sets <= 3 else 1
    _compile(x.device, x.dtype, tiles, panels)(x.view(-1, 1280), weight, dest)
    return out
