"""SM10x block-scaled MXFP8 projections on checkpoint layouts."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as bw
import cutlass.utils.blockscaled_layout as sf
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum

from ...mx_layout import mx_buffers
from ..shared.fusions import read, reciprocal

# Three stages fit two 128x128 CTAs per SM, six favor a single wave.
# Pairs of SMs can prefetch eight stages for a 256x128 tile or keep
# six stages in flight alongside a persistent 256x256 tile's epilogue.
# A second field selects the N dimension of a two-SM tile.
CANDIDATES = tuple(("cutedsl", p) for p in ((3,), (6,), (8, 128), (6, 256)))


@cute.jit
def scale_copy(x, dst, stage, group: c.Constexpr = tcgen05.CtaGroup.ONE):
    """Broadcast one shared E8M0 tile across the MMA's tensor-memory datapaths."""
    op = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(group), c.Float8E8M0FNU)
    compact = cute.filter_zeros(dst)
    cp = tcgen05.make_s2t_copy(op, compact)
    thr = cp.get_slice(0)
    src = tcgen05.get_s2t_smem_desc_tensor(cp, thr.partition_S(cute.filter_zeros(x)))
    cute.copy(cp, src[None, None, None, None, stage], thr.partition_D(compact))


class _Projection:
    def __init__(self, stages, k, fused, sms, cluster_n, split=1):
        self.fused = fused
        self.sms = sms
        self.split = split
        self.narrow = cluster_n == 64
        self.paired = cluster_n >= 128
        self.wide = cluster_n == 256
        self.group = tcgen05.CtaGroup.TWO if self.paired else tcgen05.CtaGroup.ONE
        self.slots = 2 if fused and sms else 1
        self.loader = (4 if self.narrow else 8) if fused or self.wide else 0
        self.stages = stages
        self.k = k
        # Specialize the two hot DiT mainloops, share one dynamic kernel
        # across the backbone, latent encoder and overlapping codec windows.
        self.unroll = 1 if self.paired else ((k - 1) // (128 * split) + 1 if k else stages)
        self.tile = (256 if self.paired else 128, cluster_n or 128, 128)
        self.panel = (128, 32 if self.wide else 64)
        self.b_rows = self.tile[1] // (2 if self.paired else 1)
        self.b_scales = max(1, self.tile[1] // 128)
        self.glu_pairs = self.tile[1] // 64
        self.glu_tiles = (115 + self.glu_pairs - 1) // self.glu_pairs

    @cute.jit
    def operand(self, tensor, rows: c.Constexpr):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, c.Float8E4M3FN)
        layout = cute.tile_to_shape(atom, (rows, 128, self.stages), order=(0, 1, 2))
        op, g = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.group),
            tensor,
            cute.slice_(layout, (None, None, 0)),
            (rows, 128),
        )
        return op, g, layout

    @cute.jit
    def scales(self, ptr, rows, steps, atoms: c.Constexpr):
        # A scale atom is already in tcgen05.cp order: 128 rows x four E8M0 bytes.
        raw = cute.make_tensor(ptr, cute.make_layout((128, steps, cute.ceil_div(rows, 128))))
        shape = (128, 1, atoms)
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(self.group), raw, cute.make_layout(shape), shape
        )

    @cute.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, y: cute.Tensor, sa, sb, params, stream: cuda.CUstream
    ):
        steps = cute.ceil_div(a.shape[1], 128)
        mma = cute.make_tiled_mma(
            tcgen05.MmaMXF8F6F4Op(
                c.Float8E4M3FN,
                c.Float8E4M3FN,
                self.tile[:2],
                self.group,
                tcgen05.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )
        if c.const_expr(self.fused):
            output = (params, y)
            count = cute.ceil_div(a.shape[0], 128) * self.glu_tiles
            grid = (self.sms if c.const_expr(self.sms) else count, 1, 1)
        elif c.const_expr(self.split > 1):
            output = y
            grid = (cute.ceil_div(b.shape[0], 64) * self.split, cute.ceil_div(a.shape[0], 128), 1)
        else:
            tiles_n = cute.ceil_div(b.shape[0], self.tile[1])
            tiles_m = cute.ceil_div(a.shape[0], self.tile[0])
            epi = bw.make_smem_layout_epi(c.Float16, LayoutEnum.ROW_MAJOR, self.panel, 2)
            store, gy = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), y, cute.slice_(epi, (None, None, 0)), self.panel
            )
            if c.const_expr(self.wide):
                count = tiles_m * tiles_n
                grid = (2 * c.min(count, self.sms // 2), 1, 1)
                output = (store, gy, epi, count, cute.fast_divmod_create_divisor(tiles_n))
            else:
                grid = (tiles_n * (2 if self.paired else 1), tiles_m, 1)
                output = (store, gy, epi)
        ranks = 2 if self.paired else self.split
        self.kernel(
            self.operand(a, 128),
            self.operand(b, self.b_rows),
            self.scales(sa, a.shape[0], steps, 1),
            self.scales(sb, b.shape[0], steps, self.b_scales),
            mma,
            output,
            a.shape[1],
        ).launch(
            grid=grid,
            block=((self.loader + 2) * 32 if self.loader else 128, 1, 1),
            cluster=(ranks, 1, 1) if ranks > 1 else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a, b, sa, sb, mma: cute.TiledMma, y, k: c.Int32):
        j, i, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        barriers = 2 * self.stages + self.slots + (1 if self.split > 1 else 0)
        full = smem.allocate_tensor(
            c.Int64, barriers + (self.slots if self.sms else 0), byte_alignment=8
        ).iterator
        empty = full + self.stages
        ready = empty + self.stages
        done = ready + self.slots
        addr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        if warp == self.loader:
            cpasync.prefetch_descriptor(a[0])
            cpasync.prefetch_descriptor(b[0])
            cpasync.prefetch_descriptor(sa[0])
            cpasync.prefetch_descriptor(sb[0])
            if c.const_expr(not self.fused and self.split == 1):
                cpasync.prefetch_descriptor(y[0])
            with cute.arch.elect_one():
                for t in c.range_constexpr(barriers):
                    cute.arch.mbarrier_init(full + t, 1)
                if c.const_expr(self.sms):
                    for t in c.range_constexpr(self.slots):
                        cute.arch.mbarrier_init(done + t, 16 if self.wide else 8)
            cute.arch.mbarrier_init_fence()
        if c.const_expr(self.paired):
            # The pair owns all of TMEM, so its base is zero. Overlap the
            # allocation with the cluster handshake and first TMA requests.
            cute.arch.cluster_arrive_relaxed()
            if warp == self.loader + 1:
                cute.arch.alloc_tmem(512, addr, True)
                cute.arch.relinquish_tmem_alloc_permit(True)
            cute.arch.cluster_wait()
            base = cute.make_ptr(c.Float32, 0, c.AddressSpace.tmem, assumed_align=16)
        else:
            if warp == self.loader + 1:
                cute.arch.alloc_tmem(256 * self.slots, addr)
                cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.sync_threads()
            base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, addr)
        la = a[2]
        lb = b[2]
        xa = smem.allocate_tensor(c.Float8E4M3FN, la.outer, byte_alignment=1024, swizzle=la.inner)
        xb = smem.allocate_tensor(c.Float8E4M3FN, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        lsa = sf.make_smem_layout_sfa(mma, self.tile, 32, self.stages)
        lsb = sf.make_smem_layout_sfb(mma, self.tile, 32, self.stages)
        xsa = smem.allocate_tensor(c.Float8E8M0FNU, lsa, byte_alignment=128)
        xsb = smem.allocate_tensor(c.Float8E8M0FNU, lsb, byte_alignment=128)
        shape = cute.append(mma.partition_shape_C(self.tile[:2]), self.slots)
        tmem = cute.make_tensor(base, mma.make_fragment_C(shape).layout)
        if c.const_expr(self.fused):
            # Ten K tiles wrap a five-stage pipeline exactly twice. The TMA
            # and MMA phases therefore restart at zero on every output tile.
            loops = 1
            if c.const_expr(self.sms):
                count = cute.ceil_div(y[1].shape[0], 128) * self.glu_tiles
                loops = cute.ceil_div(count - j, self.sms)
            if warp == self.loader:
                for it in range(loops):
                    idx = j + it * self.sms
                    self.load(
                        a,
                        b,
                        sa,
                        sb,
                        xa,
                        xb,
                        xsa,
                        xsb,
                        full,
                        empty,
                        idx // self.glu_tiles,
                        idx % self.glu_tiles,
                        k,
                    )
            if warp == self.loader + 1:
                for it in range(loops):
                    slot = it % self.slots
                    if c.const_expr(self.sms):
                        cute.arch.mbarrier_wait(done + slot, ((it // 2) & 1) ^ 1)
                    self.compute(mma, xa, xb, xsa, xsb, tmem, slot, full, empty, ready + slot, k)
            if warp < self.loader:
                tid, _, _ = cute.arch.thread_idx()
                for it in range(loops):
                    idx = j + it * self.sms
                    slot = it % self.slots
                    self.pack(
                        tmem[(None, None), 0, 0, slot],
                        y,
                        idx // self.glu_tiles,
                        idx % self.glu_tiles,
                        tid,
                        ready + slot,
                        (it // 2) & 1,
                        done + slot,
                    )
            cute.arch.sync_threads()
            if warp == self.loader + 1:
                cute.arch.dealloc_tmem(base, 256 * self.slots)
        elif c.const_expr(self.wide):
            # Only one 256-column accumulator fits alongside scales. Both
            # CTAs release it as soon as their warpgroups have read it.
            pair, rank = j // 2, j % 2
            pairs = self.sms // 2
            loops = cute.ceil_div(y[3] - pair, pairs)
            scratch = smem.allocate_tensor(c.Float16, 128 * 64, byte_alignment=1024)
            if warp == self.loader:
                for it in range(loops):
                    row, col = divmod(pair + it * pairs, y[4])
                    self.load(
                        a,
                        b,
                        sa,
                        sb,
                        xa,
                        xb,
                        xsa,
                        xsb,
                        full,
                        empty,
                        2 * row + rank,
                        2 * col + rank,
                        k,
                        it,
                    )
            if (warp == self.loader + 1) & (rank == 0):
                for it in range(loops):
                    cute.arch.mbarrier_wait(done, (it & 1) ^ 1)
                    self.compute(mma, xa, xb, xsa, xsb, tmem, 0, full, empty, ready, k, it)
            if warp < self.loader:
                for it in range(loops):
                    row, col = divmod(pair + it * pairs, y[4])
                    cute.arch.mbarrier_wait(ready, it & 1)
                    self.writeback(
                        tmem[None, None, None, 0],
                        y,
                        scratch.iterator,
                        2 * row + rank,
                        col,
                        warp,
                        done,
                    )
                if warp % 4 == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            if warp == self.loader + 1:
                cute.arch.dealloc_tmem(base, 512, True)
        elif c.const_expr(self.split > 1):
            cols = 64 // self.split
            scratch = smem.allocate_tensor(
                c.Float32, cute.make_layout((4, 128, cols // 4, self.split - 1)), byte_alignment=128
            )
            cute.arch.cluster_arrive_relaxed()
            if warp == 2:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(done, 128 * cols * 4 * (self.split - 1))
            col = j // self.split
            if warp == 0:
                self.load(a, b, sa, sb, xa, xb, xsa, xsb, full, empty, i, col, k)
            if warp == 1:
                self.compute(mma, xa, xb, xsa, xsb, tmem, 0, full, empty, ready, k)
            cute.arch.mbarrier_wait(ready, 0)
            self.reduce(tmem[(None, None), 0, 0, 0], scratch, y, i, j, warp, done)
        else:
            if c.const_expr(self.paired):
                i = i * 2 + j % 2
            if warp == 0:
                self.load(a, b, sa, sb, xa, xb, xsa, xsb, full, empty, i, j, k)
            if (warp == 1) & (c.const_expr(not self.paired) or j % 2 == 0):
                self.compute(mma, xa, xb, xsa, xsb, tmem, 0, full, empty, ready, k)
            cute.arch.mbarrier_wait(ready, 0)
            col = j // 2 if c.const_expr(self.paired) else j
            self.writeback(tmem[None, None, None, 0], y, xa.iterator, i, col, warp, done)

    @cute.jit
    def data_partition(self, operand, x, row, rows: c.Constexpr):
        g = cute.local_tile(operand[1], (rows, 128), (row, None))
        return cpasync.tma_partition(
            operand[0], 0, cute.make_layout(1), cute.group_modes(x, 0, 2), cute.group_modes(g, 0, 2)
        )

    @cute.jit
    def scale_partition(self, operand, x, row, atoms: c.Constexpr):
        g = cute.local_tile(operand[1], (128, 1, atoms), (0, None, row))
        raw = cute.make_tensor(
            cute.recast_ptr(x.iterator, dtype=c.Uint32),
            cute.make_layout((128 * atoms, self.stages)),
        )
        return cpasync.tma_partition(
            operand[0], 0, cute.make_layout(1), raw, cute.group_modes(g, 0, 3)
        )

    @cute.jit
    def load(self, a, b, sa, sb, xa, xb, xsa, xsb, full, empty, i, j, k, it=0):
        # Each CTA supplies half the rows and half the weights, but needs
        # all of the B scales for its own output rows.
        col = j // 2 if c.const_expr(self.paired or self.narrow) else j
        da, ga = self.data_partition(a, xa, i, 128)
        db, gb = self.data_partition(b, xb, j, self.b_rows)
        dsa, gsa = self.scale_partition(sa, xsa, i, 1)
        dsb, gsb = self.scale_partition(sb, xsb, col, self.b_scales)
        tx = (128 + self.b_rows) * 128 + (1 + self.b_scales) * 512
        width = self.k if c.const_expr(self.k) else k
        steps = cute.ceil_div(width, 128 * self.split)
        rank = cute.arch.block_idx()[0] % self.split
        for t in c.range(steps, unroll=self.unroll):
            index = t + it * steps if c.const_expr(self.wide) else t
            p = index % self.stages
            if c.const_expr(self.sms != 0) or t >= self.stages:
                cute.arch.mbarrier_wait(empty + p, (index // self.stages + 1) % 2)
            if c.const_expr(not self.paired) or j % 2 == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + p, tx * (2 if self.paired else 1)
                    )
            # Interleave K tiles so split ranks differ by at most one tile.
            tile = t * self.split + rank
            cute.copy(a[0], ga[None, tile], da[None, p], tma_bar_ptr=full + p)
            cute.copy(b[0], gb[None, tile], db[None, p], tma_bar_ptr=full + p)
            cute.copy(sa[0], gsa[None, tile], dsa[None, p], tma_bar_ptr=full + p)
            cute.copy(sb[0], gsb[None, tile], dsb[None, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(self, mma, xa, xb, xsa, xsb, tmem, slot, full, empty, done, k, it=0):
        acc = tmem[None, None, None, slot]
        if c.const_expr(self.paired):
            a = bw.make_smem_layout_a(mma, self.tile, c.Float8E4M3FN, self.stages)
            b = bw.make_smem_layout_b(mma, self.tile, c.Float8E4M3FN, self.stages)
            ra = mma.make_fragment_A(cute.make_tensor(xa.iterator, a.outer))
            rb = mma.make_fragment_B(cute.make_tensor(xb.iterator, b.outer))
        else:
            thr = mma.get_slice(0)
            ra = mma.make_fragment_A(thr.partition_A(xa))
            rb = mma.make_fragment_B(thr.partition_B(xb))
        la = sf.make_tmem_layout_sfa(mma, self.tile, 32, xsa[None, None, None, 0].layout)
        lb = sf.make_tmem_layout_sfb(mma, self.tile, 32, xsb[None, None, None, 0].layout)
        scales = tmem.iterator + self.tile[1] * self.slots
        sa = cute.make_tensor(cute.recast_ptr(scales, dtype=c.Float8E8M0FNU), la)
        offset = tcgen05.find_tmem_tensor_col_offset(sa)
        sb = cute.make_tensor(cute.recast_ptr(scales + offset, dtype=c.Float8E8M0FNU), lb)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        width = self.k if c.const_expr(self.k) else k
        steps = cute.ceil_div(width, 128 * self.split)
        j = cute.arch.block_idx()[0]
        rank = j % self.split
        # Neighboring 64-column projections use opposite halves of a single
        # 128-row scale atom. Each 32-row group occupies one TMEM word.
        shift = (j // self.split % 2) * 8 if c.const_expr(self.narrow) else 0
        mask = 3 if self.paired else None
        for t in c.range(steps, unroll=self.unroll):
            index = t + it * steps if c.const_expr(self.wide) else t
            p = index % self.stages
            cute.arch.mbarrier_wait(full + p, index // self.stages % 2)
            scale_copy(xsa, sa, p, self.group)
            scale_copy(xsb, sb, p, self.group)
            for q in c.range_constexpr(4):
                # Never consume padding scales: 0xff means NaN, even for zero-filled data.
                if (t * self.split + rank) * 128 + q * 32 < width:
                    mma.set(tcgen05.Field.SFA, sa[None, None, q].iterator)
                    mma.set(tcgen05.Field.SFB, sb[None, None, q].iterator + shift)
                    cute.gemm(mma, acc, ra[None, None, q, p], rb[None, None, q, p], acc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(empty + p, mask, self.group)
        with cute.arch.elect_one():
            tcgen05.commit(done, mask, self.group)

    @cute.jit
    def reduce(self, acc, scratch, y, i, j, warp, done):
        # Rank r owns columns r * cols : (r + 1) * cols. Send the other
        # slices directly to the corresponding owners. Each lane owns a row.
        rank = j % self.split
        cols = 64 // self.split
        tid, _, _ = cute.arch.thread_idx()
        blocks = cute.flat_divide(acc, (128, cols))
        rep = tcgen05.Repetition.x32 if self.split == 2 else tcgen05.Repetition.x16
        op = cute.make_copy_atom(tcgen05.Ld32x32bOp(rep, tcgen05.Pack.NONE), c.Float32)
        cp = tcgen05.make_tmem_copy(op, blocks[None, None, 0, 0])
        thr = cp.get_slice(tid)
        src = thr.partition_S(blocks)
        dst = thr.partition_D(cute.make_identity_tensor((128, cols)))
        vals = cute.make_rmem_tensor(cute.append(dst.shape, self.split), c.Float32)
        for part in c.range_constexpr(self.split):
            owner = (rank + part + 1) % self.split
            cute.copy(cp, src[None, None, None, 0, owner], vals[None, None, None, part])
        cute.arch.fence_view_async_tmem_load()
        cute.arch.cluster_wait()
        # Store four consecutive columns per lane, with distinct peer slots.
        vec = cute.make_tensor(vals.iterator, cute.make_layout((4, cols // 4, self.split)))
        for part in c.range_constexpr(self.split - 1):
            owner = (rank + part + 1) % self.split
            for u in c.range_constexpr(cols // 4):
                dst = scratch[None, tid, u, part].iterator.align(16)
                words = tuple(vec[d, u, part].bitcast(c.Int32) for d in range(4))
                cute.arch.store_async_dsmem(dst, words, done, owner)
        # The incoming stores complete our barrier. The relaxed rendezvous
        # keeps all peers alive through that exchange without a GPU fence.
        cute.arch.mbarrier_wait(done, 0)
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if warp == 1:
            cute.arch.dealloc_tmem(acc.iterator, 256)
        # Local partial first, then peers in a fixed order, all in FP32.
        total = vals[None, None, None, self.split - 1].load()
        for part in c.range_constexpr(self.split - 1):
            for u in c.range_constexpr(cols // 4):
                cute.autovec_copy(scratch[None, tid, u, part], vec[None, u, part])
            total = total + vals[None, None, None, part].load()
        row = i * 128 + tid
        if row < y.shape[0]:
            out = cute.make_rmem_tensor(cols, c.Float16)
            out.store(total.to(c.Float16))
            cute.autovec_copy(out, cute.local_tile(y, (1, cols), (row, j))[0, None])

    @cute.jit
    def pack(self, acc, output, i, j, tid, ready, phase, done):
        # Each warpgroup takes one complete (gate[32], up[32]) pair. A
        # 32-datapath load gives each lane a row, including its entire scale
        # group, so the FP16 intermediate never passes through shared memory.
        params, y = output
        group = j * self.glu_pairs + tid // 128
        row = i * 128 + tid % 128
        sm = cute.make_tensor(params[0], cute.make_layout(3680))
        scales = cute.make_tensor(
            params[1], cute.make_layout(cute.ceil_div(y.shape[0], 128) * 29 * 512)
        )
        blocks = cute.flat_divide(acc, (128, 64))
        op = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x64, tcgen05.Pack.NONE), c.Float32
        )
        copy = tcgen05.make_tmem_copy(op, blocks[None, None, 0, 0])
        thr = copy.get_slice(tid % 128)
        src = thr.partition_S(blocks)
        dst = thr.partition_D(cute.make_identity_tensor((128, 64)))
        r = cute.make_rmem_tensor(dst.shape, c.Float32)
        smooth = cute.make_rmem_tensor(32, c.Float32)
        for v in c.range_constexpr(4):
            # The last tile has only one pair. Keep the prefetch in bounds.
            vec = read(sm, c.min(group, 114) * 4 + v)
            cute.local_tile(smooth, (8,), (v,)).store(reciprocal(vec.to(c.Float32)))
        cute.arch.mbarrier_wait(ready, phase)
        cute.copy(copy, src[None, None, None, 0, tid // 128], r)
        cute.arch.fence_view_async_tmem_load()
        if c.const_expr(self.sms):
            # Release the slot before doing any of the activation math.
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(done)
        if group < 115:
            h = cute.make_rmem_tensor(32, c.Float32)
            for d in c.range_constexpr(32):
                a = c.Float32(c.Float16(r[d]))
                b = c.Float32(c.Float16(r[d + 32]))
                sig = cute.arch.rcp_approx(
                    1.0 + cute.math.exp2(-1.4426950408889634 * a, fastmath=True)
                )
                h[d] = a * sig * b * smooth[d]
            peak = cute.math.abs(h.load()).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
            # Round peak / 448 up to a power of two in biased E8M0.
            exp = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
            inv = ((254 - exp) << 23).bitcast(c.Float32)
            out = cute.make_rmem_tensor(32, c.Float8E4M3FN)
            out.store((h.load() * inv).to(c.Float8E4M3FN))
            if row < y.shape[0]:
                cute.autovec_copy(out, cute.local_tile(y, (1, 32), (row, group))[0, None])
            slot = (i * 29 + group // 4) * 512 + tid % 32 * 16 + tid % 128 // 32 * 4 + group % 4
            scales[slot] = c.Uint8(exp if row < y.shape[0] else 127)
            if group == 114:
                scales[slot + 1] = c.Uint8(127)

    @cute.jit
    def writeback(self, acc, y, scratch, i, j, warp, done):
        # Nonpersistent CTAs reuse the first two A stages for the FP16 output.
        store, gy, epi = y[:3]
        shared = cute.make_tensor(cute.recast_ptr(scratch, epi.inner, dtype=c.Float16), epi.outer)
        tid, _, _ = cute.arch.thread_idx()
        tile = cute.flat_divide(acc[(None, None), 0, 0], self.panel)
        load = bw.get_tmem_load_op(
            self.tile, LayoutEnum.ROW_MAJOR, c.Float16, c.Float32, self.panel, False
        )
        cp = tcgen05.make_tmem_copy(load, tile[None, None, 0, 0])
        st = cute.make_tiled_copy_D(
            bw.get_smem_store_op(LayoutEnum.ROW_MAJOR, c.Float16, c.Float32, cp), cp
        )
        thr = cp.get_slice(tid % 128)
        src = thr.partition_S(tile)
        frag = thr.partition_D(cute.make_identity_tensor(self.panel))
        dst = st.get_slice(tid % 128).partition_D(shared)
        group = tid // 128
        parts = 4 if self.wide else self.tile[1] // self.panel[1]
        r = cute.make_rmem_tensor(cute.append(frag.shape, parts), c.Float32)
        for g in c.range_constexpr(parts):
            part = 2 * g + group if c.const_expr(self.wide) else g
            cute.copy(cp, src[None, None, None, 0, part], r[None, None, None, g])
        cute.arch.fence_view_async_tmem_load()
        if c.const_expr(self.wide):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(done, 0)
        out = cute.local_tile(gy, self.panel, (i, None))
        ss, gg = cpasync.tma_partition(
            store,
            0,
            cute.make_layout(1),
            cute.group_modes(shared, 0, 2),
            cute.group_modes(out, 0, 2),
        )
        for g in c.range_constexpr(parts):
            h = cute.make_rmem_tensor(frag.shape, c.Float16)
            h.store(r[None, None, None, g].load().to(c.Float16))
            if c.const_expr(self.wide):
                # Each warpgroup recycles one 8 KiB panel. Keeping the rest
                # in registers frees three quarters of the output staging
                # space for two more K stages. Wait only before reuse.
                if warp % 4 == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.barrier(barrier_id=1 + group, number_of_threads=128, aligned=False)
                cute.copy(st, st.retile(h), dst[None, None, None, group])
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=1 + group, number_of_threads=128, aligned=False)
                if warp % 4 == 0:
                    cute.copy(store, ss[None, group], gg[None, j * 8 + 2 * g + group])
                    cute.arch.cp_async_bulk_commit_group()
            else:
                cute.copy(st, st.retile(h), dst[None, None, None, g])
        if c.const_expr(not self.wide):
            cute.arch.fence_proxy("async.shared", space="cta")
            if c.const_expr(self.paired):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
                if warp == 1:
                    cute.arch.dealloc_tmem(acc.iterator, 512, True)
            else:
                cute.arch.sync_threads()
                if warp == 1:
                    cute.arch.dealloc_tmem(acc.iterator, 256)
            if warp == 0:
                for part in c.range_constexpr(parts):
                    cute.copy(store, ss[None, part], gg[None, j * parts + part])
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)


@cache
def _compile(device, stages, width, fused=False, sms=0, cluster_n=0, split=1):
    m = cute.sym_int()
    if fused:
        n, k = 7360, 1280
    else:
        n, k = cute.sym_int(divisibility=32), cute.sym_int(divisibility=32)
    a = cute.runtime.make_fake_tensor(
        c.Float8E4M3FN, (m, k), (cute.sym_int(divisibility=16), 1), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        c.Float8E4M3FN, (n, k), stride_order=(1, 0), assumed_align=16
    )
    y = cute.runtime.make_fake_compact_tensor(
        c.Float8E4M3FN if fused else c.Float16,
        (m, 3680 if fused else n),
        stride_order=(1, 0),
        assumed_align=16,
    )
    scale = cute.runtime.make_ptr(c.Uint32, 16, c.AddressSpace.gmem, 16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    params = None
    if fused:
        params = (
            cute.runtime.make_ptr(c.Float16, 16, c.AddressSpace.gmem, 16),
            cute.runtime.make_ptr(c.Uint8, 16, c.AddressSpace.gmem, 16),
        )
    return cute.compile(
        _Projection(stages, width, fused, sms, cluster_n, split),
        a,
        b,
        y,
        scale,
        scale,
        params,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def gemm(a, w, sa, sw, param=(3,)):
    """Project E4M3 rows, including overlapping windows, with packed MX weights."""
    m, k = a.shape
    n, wk = w.shape
    stride = ((k + 127) // 128) * 512
    if not (
        a.is_cuda
        and a.device == w.device == sa.device == sw.device
        and a.dtype == w.dtype == torch.float8_e4m3fn
        and sa.dtype == sw.dtype == torch.float8_e8m0fnu
        and wk == k
        and min(m, n, k) > 0
        and n % 32 == k % 32 == 0
        and sa.numel() == ((m + 127) // 128) * stride
        and sw.numel() == ((n + 127) // 128) * stride
        and a.stride(1) == 1
        and a.stride(0) % 16 == a.data_ptr() % 16 == 0
        and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (w, sa, sw))
    ):
        raise ValueError("Expected aligned E4M3 matrices and packed 128x4 E8M0 scales")
    with torch.cuda.device(a.device):
        # One wave of 128x64 CTAs for short DiT sequences. The longer
        # down projection can also divide K among two or four cluster peers.
        if n == 1280 and k == 3680 and m <= 384:
            split = 4 if m <= 128 else 2
            fn = _compile(a.device, 8 if split == 4 else 7, k, cluster_n=64, split=split)
        elif n == k == 1280 and m <= 384:
            fn = _compile(a.device, 9, k, cluster_n=64)
        else:
            cluster_n = param[1] if len(param) == 2 else 0
            sms = (
                torch.cuda.get_device_properties(a.device).multi_processor_count
                if cluster_n == 256
                else 0
            )
            fn = _compile(
                a.device, param[0], k if k in (1280, 3680) else 0, sms=sms, cluster_n=cluster_n
            )
        y = a.new_empty((m, n), dtype=torch.half)
        fn(a, w, y, sa.data_ptr(), sw.data_ptr(), None)
    return y


def swiglu(a, w, sa, sw, smooth):
    """Emit the MX input for the down projection instead of storing both FP16 halves."""
    with torch.cuda.device(a.device):
        assert a.shape[1] == 1280 and w.shape == (7360, 1280) and smooth.shape == (3680,)
        # A short sequence fits one complete gate/up pair per SM. Widen
        # to two pairs before overlapping the next tile's MMA with packing.
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        if a.shape[0] <= 128 and sms >= 115:
            fn = _compile(a.device, 9, 1280, True, cluster_n=64)
        else:
            single = ((a.shape[0] + 127) // 128) * 58 <= sms
            fn = _compile(a.device, 6 if single else 5, 1280, True, 0 if single else sms)
        y, sy = mx_buffers(a, 3680)
        fn(a, w, y, sa.data_ptr(), sw.data_ptr(), (smooth.data_ptr(), sy.data_ptr()))
    return y, sy.view(torch.float8_e8m0fnu)
