"""Single-wave and persistent two-CTA DiT projections for paged FlashAttention graphs."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warp, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import blackwell_helpers as sm100

from ...tuning import SM10X_SINGLE_TILES
from .. import element_type
from ..shared.fusions import _rotate, fake, read, write
from ..sm90_plus.norm import _normalize

_GROUP = tcgen05.CtaGroup.TWO


class _Projection:
    def __init__(self, dtype, tile, glu, sms):
        self.dtype = dtype
        self.n, self.stages = tile
        self.glu = glu
        self.clusters = sms // 2
        self.width = self.n // 2
        # Single-wave CTAs own 128 rows and as many complete heads as fit.
        # Persistent clusters instead keep two accumulators per consumer.
        self.single = tile in SM10X_SINGLE_TILES
        self.groups = self.n // 64 if self.single and self.n < 256 else 2
        self.epi_warps = 4 * self.groups
        self.head_tiles = (1280 + self.n - 1) // self.n
        self.tiles = (3680 + self.width - 1) // self.width if glu else 4 * self.head_tiles
        self.tmem = 256 if self.n <= 128 else 512
        self.redistribute = self.groups == 2 and not glu
        self.prefetch = 4 if self.single and self.n >= 192 else 8

    @cute.jit
    def operands(self, x, w, m: c.Constexpr, group: c.Constexpr, width: c.Constexpr):
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                self.dtype,
                c.Float32,
                (m, self.n, 16),
                group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        tile = (m, self.n, 64)
        la = sm100.make_smem_layout_a(mma, tile, self.dtype, self.stages)
        lb = sm100.make_smem_layout_b(mma, tile, self.dtype, self.stages)
        op = cpasync.CopyBulkTensorTileG2SOp(group)
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        a, ga = cpasync.make_tiled_tma_atom(
            op, x, cute.tile_to_shape(atom, (128, 64), order=(0, 1)), (128, 64)
        )
        shape = (width, 64)
        b, gb = cpasync.make_tiled_tma_atom(
            op, w, cute.tile_to_shape(atom, shape, order=(0, 1)), shape
        )
        return a, b, ga, gb, la, lb, mma

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, y, stream: cuda.CUstream):
        m = 128 if self.single else 256
        group = tcgen05.CtaGroup.ONE if self.single else _GROUP
        width = self.n if self.single and not self.glu else self.width
        a, b, ga, gb, la, lb, mma = self.operands(x, w, m, group, width)
        if c.const_expr(self.glu):
            # A single TMA store also masks both tails for widths not dividing 3680.
            atom_c = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW32, self.dtype
            )
            shape_c = (128, 16, self.width // 16)
            out = cute.tile_to_shape(atom_c, shape_c, order=(0, 1, 2))
            result = cute.make_tensor(
                y.iterator, cute.make_layout((x.shape[0], 16, 230), stride=(3680, 1, 16))
            )
            store, gy = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), result, out, shape_c
            )
            dest = (store, gy, out)
        else:
            dest = y
        if c.const_expr(self.single):
            self.short_kernel(a, b, ga, gb, la, lb, mma, dest, x.shape[0]).launch(
                grid=(self.tiles, cute.ceil_div(x.shape[0], 128), 1),
                block=((self.epi_warps + (4 if self.redistribute else 2)) * 32, 1, 1),
                stream=stream,
            )
        else:
            count = cute.ceil_div(x.shape[0], m) * self.tiles
            self.kernel(
                a,
                b,
                ga,
                gb,
                la,
                lb,
                mma,
                dest,
                x.shape[0],
                count,
                cute.fast_divmod_create_divisor(cute.ceil_div(x.shape[0], m)),
            ).launch(
                grid=(2 * c.min(self.clusters, count), 1, 1),
                block=((self.epi_warps + (2 if self.glu else 4)) * 32, 1, 1),
                cluster=(2, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    @cute.kernel
    def short_kernel(
        self,
        a: cute.CopyAtom,
        b: cute.CopyAtom,
        ga: cute.Tensor,
        gb: cute.Tensor,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        mma: cute.TiledMma,
        dest,
        rows: c.Int32,
    ):
        # A CTA finishes one tile. Reclaim the A ring for the epilogue once
        # the last MMA has consumed it; there is no subsequent tile to stage.
        j, i, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        ptr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        full = smem.allocate_tensor(c.Int64, 2 * self.stages + 1, byte_alignment=8).iterator
        empty = full + self.stages
        ready = empty + self.stages
        if wid == self.epi_warps + 1:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for s in c.range_constexpr(2 * self.stages + 1):
                    cute.arch.mbarrier_init(full + s, 1)
            cute.arch.mbarrier_init_fence()
        if wid == 0:
            cute.arch.alloc_tmem(256, ptr, False)
            cute.arch.relinquish_tmem_alloc_permit(False)
        cute.arch.barrier()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        scratch = cute.make_tensor(
            cute.recast_ptr(sa.iterator, cute.make_swizzle(0, 4, 3), dtype=self.dtype),
            cute.make_layout(128 * 64 * self.stages),
        )
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
        layout = mma.make_fragment_C(mma.partition_shape_C((128, self.n))).layout
        acc = cute.make_tensor(base, layout)
        if c.const_expr(self.glu):
            panels = (j, j)
        elif c.const_expr(self.n == 192):
            # Each projection ends in a two-head tile. Restart at the next
            # 1280-channel boundary instead of treating that as a full tile.
            gb = cute.domain_offset((1280 * (j // self.head_tiles), 0), gb)
            panels = (j % self.head_tiles,)
        else:
            panels = (j,)
        if wid // 4 == self.groups:
            if c.const_expr(self.redistribute):
                cute.arch.setmaxregister_decrease(64)
            self.short_mainloop(
                wid - self.epi_warps,
                a,
                b,
                cute.domain_offset((128 * i, 0), ga),
                gb,
                sa,
                sb,
                mma,
                acc,
                full,
                empty,
                ready,
                panels,
            )
        else:
            if c.const_expr(self.redistribute):
                cute.arch.setmaxregister_increase(216)
            fragment = acc[(None, None), 0, 0]
            if c.const_expr(self.glu):
                cute.arch.mbarrier_wait(ready, 0)
                self.swiglu(fragment, scratch, dest, i, j, tid)
                if wid == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            else:
                self.qkvg(fragment, scratch, dest, i, j, tid, rows, ready, 0)
            cute.arch.fence_view_async_tmem_op("load")
        cute.arch.barrier()
        if wid == 0:
            cute.arch.dealloc_tmem(base, 256, False)

    @cute.jit
    def short_mainloop(
        self,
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
        panels,
        steps: c.Constexpr = 20,
    ):
        if wid == 1:
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
            xa = cute.make_tensor(
                sa.iterator, cute.tile_to_shape(atom, (128, 64, self.stages), order=(0, 1, 2)).outer
            )
            # A single MMA tile can span non-adjacent gate/up or Q/K/V/gate panels.
            width = self.n // len(panels)
            xb = cute.make_tensor(
                sb.iterator,
                cute.tile_to_shape(
                    atom, (width, 64, self.n // width, self.stages), order=(0, 1, 2, 3)
                ).outer,
            )
            da, aa = cpasync.tma_partition(
                a,
                0,
                cute.make_layout(1),
                cute.group_modes(xa, 0, 2),
                cute.group_modes(cute.local_tile(ga, (128, 64), (None, None)), 0, 2),
            )
            db, bb = cpasync.tma_partition(
                b,
                0,
                cute.make_layout(1),
                cute.group_modes(xb, 0, 2),
                cute.group_modes(cute.local_tile(gb, (width, 64), (None, None)), 0, 2),
            )
            if c.const_expr(self.glu):
                # 3680 is not a whole number of wide panels. Offset the
                # TMA origin in rows, not tiles, preserving unpadded weights.
                _, bu = cpasync.tma_partition(
                    b,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(xb, 0, 2),
                    cute.group_modes(
                        cute.local_tile(
                            cute.domain_offset((3680, 0), gb), (width, 64), (None, None)
                        ),
                        0,
                        2,
                    ),
                )
            for step in c.range_constexpr(steps):
                p = step % self.stages
                if c.const_expr(step >= self.stages):
                    cute.arch.mbarrier_wait(empty + p, (step // self.stages - 1) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + p, (128 + self.n) * 128)
                for panel in c.range_constexpr(len(panels)):
                    src = bu if c.const_expr(self.glu and panel == 1) else bb
                    cute.copy(
                        b, src[None, panels[panel], step], db[None, panel, p], tma_bar_ptr=full + p
                    )
                cute.copy(a, aa[None, 0, step], da[None, p], tma_bar_ptr=full + p)
        elif wid == 0:
            ra = mma.make_fragment_A(sa)
            rb = mma.make_fragment_B(sb)
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for step in c.range_constexpr(steps):
                p = step % self.stages
                cute.arch.mbarrier_wait(full + p, (step // self.stages) & 1)
                for k in c.range_constexpr(4):
                    cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                if c.const_expr(step + self.stages < steps):
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + p)
            with cute.arch.elect_one():
                tcgen05.commit(ready)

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
        dest,
        rows: c.Int32,
        count: c.Int32,
        tiles: cute.FastDivmodDivisor,
    ):
        block, _, _ = cute.arch.block_idx()
        bid, rank = block // 2, block % 2
        tid, _, _ = cute.arch.thread_idx()
        wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        ptr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        full = smem.allocate_tensor(c.Int64, 2 * self.stages + 4, byte_alignment=8).iterator
        empty = full + self.stages
        ready = empty + self.stages
        done = ready + 2
        if wid == self.epi_warps + 1:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for i in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + i, 1)
                    cute.arch.mbarrier_init(empty + i, 1)
                # Two independent TMEM slots let the next GEMM overlap writeback.
                for i in c.range_constexpr(2):
                    cute.arch.mbarrier_init(ready + i, 1)
                    cute.arch.mbarrier_init(done + i, 2 * self.epi_warps)
            cute.arch.mbarrier_init_fence()
        if wid == 0:
            cute.arch.alloc_tmem(self.tmem, ptr, True)
            cute.arch.relinquish_tmem_alloc_permit(True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        scratch = smem.allocate_tensor(
            self.dtype, 128 * (self.width if self.glu else 128), byte_alignment=1024
        )
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
        layout = mma.make_fragment_C(cute.append(mma.partition_shape_C((256, self.n)), 2)).layout
        tmem = cute.make_tensor(base, layout)
        loops = cute.ceil_div(count - bid, self.clusters)
        # RoPE prefetch keeps 64 angle registers live across the TMEM load.
        # Give both consumer warpgroups 216 registers without spilling.
        if wid // 4 == self.groups:
            if c.const_expr(not self.glu):
                cute.arch.setmaxregister_decrease(64)
            if wid == self.epi_warps + 1:
                self.load(a, b, ga, gb, sa, sb, full, empty, bid, rank, loops, tiles)
            elif (wid == self.epi_warps) & (rank == 0):
                self.compute(mma, sa, sb, tmem, full, empty, ready, done, loops)
        else:
            if c.const_expr(not self.glu):
                cute.arch.setmaxregister_increase(216)
            for it in range(loops):
                idx = bid + it * self.clusters
                i, j = self.tile_index(idx, tiles)
                i = i * 2 + rank
                slot = it % 2
                acc = tmem[(None, None), 0, 0, slot]
                if c.const_expr(self.glu):
                    cute.arch.mbarrier_wait(ready + slot, (it // 2) & 1)
                    self.swiglu(acc, scratch, dest, i, j, tid)
                else:
                    self.qkvg(acc, scratch, dest, i, j, tid, rows, ready + slot, (it // 2) & 1)
                cute.arch.fence_view_async_tmem_op("load")
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(done + slot, 0)
            if c.const_expr(self.glu):
                if wid == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        # Both halves must finish their TMEM reads before either CTA frees the pair.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wid == 0:
            cute.arch.dealloc_tmem(base, self.tmem, True)

    @cute.jit
    def tile_index(self, idx, tiles):
        # Run expensive Q/K panels first: later V and gate panels can drain
        # while the final RMS reductions finish. SwiGLU instead reuses X.
        if c.const_expr(self.glu):
            return idx // self.tiles, idx % self.tiles
        else:
            j, i = divmod(idx, tiles)
            return i, j

    @cute.jit
    def load(self, a, b, ga, gb, sa, sb, full, empty, bid, rank, loops, tiles):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        xa = cute.make_tensor(
            sa.iterator, cute.tile_to_shape(atom, (128, 64, self.stages), order=(0, 1, 2)).outer
        )
        xb = cute.make_tensor(
            sb.iterator,
            cute.tile_to_shape(atom, (self.width, 64, self.stages), order=(0, 1, 2)).outer,
        )
        if c.const_expr(self.glu):
            # The two CTAs supply gate and up respectively, but each owns complete
            # output rows. No interleaving or copies when a LoRA adapter changes W.
            gb = cute.domain_offset((rank * 3680, 0), gb)
        da, aa = cpasync.tma_partition(
            a,
            0,
            cute.make_layout(1),
            cute.group_modes(xa, 0, 2),
            cute.group_modes(cute.local_tile(ga, (128, 64), (None, None)), 0, 2),
        )
        db, bb = cpasync.tma_partition(
            b,
            0,
            cute.make_layout(1),
            cute.group_modes(xb, 0, 2),
            cute.group_modes(cute.local_tile(gb, (self.width, 64), (None, None)), 0, 2),
        )
        p, phase = c.Int32(0), c.Int32(1)
        for it in range(loops):
            idx = bid + it * self.clusters
            i, j = self.tile_index(idx, tiles)
            if c.const_expr(not self.glu):
                j = j * 2 + rank
            for step in c.range(20, unroll=1):
                cute.arch.mbarrier_wait(empty + p, phase)
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + p, (256 + self.n) * 128)
                cute.copy(a, aa[None, i * 2 + rank, step], da[None, p], tma_bar_ptr=full + p)
                cute.copy(b, bb[None, j, step], db[None, p], tma_bar_ptr=full + p)
                phase ^= c.Int32(p == self.stages - 1)
                p = 0 if p == self.stages - 1 else p + 1

    @cute.jit
    def compute(self, mma, sa, sb, tmem, full, empty, ready, done, loops):
        ra = mma.make_fragment_A(sa)
        rb = mma.make_fragment_B(sb)
        p, phase = c.Int32(0), c.Int32(0)
        for it in range(loops):
            slot = it % 2
            cute.arch.mbarrier_wait(done + slot, ((it // 2) & 1) ^ 1)
            acc = tmem[None, None, None, slot]
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for _step in c.range(20, unroll=1):
                cute.arch.mbarrier_wait(full + p, phase)
                for k in c.range_constexpr(4):
                    cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + p, 3, _GROUP)
                phase ^= c.Int32(p == self.stages - 1)
                p = 0 if p == self.stages - 1 else p + 1
            with cute.arch.elect_one():
                tcgen05.commit(ready + slot, 3, _GROUP)

    @cute.jit
    def fragments(self, acc, tid, width: c.Constexpr):
        blocks = cute.flat_divide(acc, (128, width))
        op = cute.make_copy_atom(
            tcgen05.Ld16x256bOp(tcgen05.Repetition(width // 8), tcgen05.Pack.NONE), c.Float32
        )
        copy = tcgen05.make_tmem_copy(op, blocks[None, None, 0, 0])
        src = copy.get_slice(tid).partition_S(blocks)
        dst = copy.get_slice(tid).partition_D(cute.make_identity_tensor((128, width)))
        st = cute.make_tiled_copy_D(
            cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), self.dtype), copy
        )
        return copy, src, dst, st

    @cute.jit
    def swiglu(self, acc, scratch, dest, i, j, tid):
        store, gy, out = dest
        s = cute.make_tensor(cute.recast_ptr(scratch.iterator, out.inner), out.outer)
        width = 32
        copy, src, dst, st = self.fragments(acc, tid % 128, width)
        thr = st.get_slice(tid % 128)
        tiles = cute.flat_divide(cute.group_modes(s, 1, 3), (128, width))
        if tid < 32:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier(barrier_id=1, number_of_threads=self.epi_warps * 32, aligned=False)
        for tile in c.range_constexpr(self.width // (width * self.groups)):
            t = tile * self.groups + tid // 128
            gate = cute.make_rmem_tensor(dst.shape, c.Float32)
            up = cute.make_rmem_tensor(dst.shape, c.Float32)
            cute.copy(copy, src[None, None, None, 0, t], gate)
            cute.copy(copy, src[None, None, None, 0, t + self.width // width], up)
            vec = cute.make_rmem_tensor(dst.shape, self.dtype)
            # Match both rounding points of the separate half-precision kernels.
            for d in c.range_constexpr(width):
                x = c.Float32(self.dtype(gate[d]))
                sig = cute.arch.rcp_approx(
                    1.0 + cute.math.exp2(-1.4426950408889634 * x, fastmath=True)
                )
                vec[d] = self.dtype(x * sig) * self.dtype(up[d])
            cute.copy(st, thr.retile(vec), thr.partition_D(tiles[None, None, 0, t]))
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=1, number_of_threads=self.epi_warps * 32, aligned=False)
        if tid < 32:
            g = cute.local_tile(gy, (128, 16, self.width // 16), (i, 0, j))
            ss, gg = cpasync.tma_partition(
                store, 0, cute.make_layout(1), cute.group_modes(s, 0, 3), cute.group_modes(g, 0, 3)
            )
            cute.copy(store, ss, gg)
            cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def head_tile(self, acc, buf, t, tid, first):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        sw = cute.tile_to_shape(atom, (128, 64), order=(0, 1))
        s = cute.make_tensor(cute.recast_ptr(buf.iterator, sw.inner), sw.outer)
        copy, src, dst, st = self.fragments(acc, tid, 64)
        thr = st.get_slice(tid)
        r = cute.make_rmem_tensor(dst.shape, c.Float32)
        cute.copy(copy, src[None, None, None, 0, t], r)
        vec = cute.make_rmem_tensor(r.shape, self.dtype)
        vec.store(r.load().to(self.dtype))
        cute.copy(st, thr.retile(vec), thr.partition_D(s))
        cute.arch.sync_warp()
        # Transpose all eight rows before branching on the head. This keeps
        # independent RMS reductions and angle loads in flight together.
        vals = cute.make_rmem_tensor((8, 8), self.dtype)
        for d in c.range_constexpr(8):
            row = first + d * 4
            vals[None, d].store(read(buf, row * 8 + ((row % 8) ^ (tid % 8))))
        cute.arch.sync_warp()
        return vals

    @cute.jit
    def qkvg(self, acc, scratch, dest, i, j, tid, rows, ready=None, phase=0):
        q, k, v, gate, wq, wk, cos, sin, eps = dest
        part = j // self.head_tiles
        head = (j % self.head_tiles) * (self.n // 64)
        target = q.iterator
        if part == 1:
            target = k.iterator
        elif part == 2:
            target = v.iterator
        elif part == 3:
            target = gate.iterator
        result = cute.make_tensor(target, cute.make_layout(rows * 1280))
        group = tid // 128
        tid = tid % 128
        buf = cute.make_tensor(
            (scratch.iterator + group * 8192).align(1024), cute.make_layout(8192)
        )
        first = tid // 32 * 32 + tid % 32 // 8
        pos = i * 128 + first
        # All tiles in a warpgroup share positions, even at the rotary boundary.
        cs = cute.make_rmem_tensor((4, 8), c.Float32)
        sn = cute.make_rmem_tensor((4, 8), c.Float32)
        wt = cute.make_rmem_tensor((8, self.n // (64 * self.groups)), self.dtype)
        if part < 2:
            for tile in c.range_constexpr(self.n // (64 * self.groups)):
                col = (head + tile * self.groups + group) * 8 + tid % 8
                if c.const_expr(self.n == 192):
                    col = c.min(col, 159)
                if part == 0:
                    wt[None, tile].store(read(wq, col))
                else:
                    wt[None, tile].store(read(wk, col))
            if head < 10:
                # Wide single-CTA tiles spill when holding all angles across
                # the TMEM read. Fetch the second half during rotation.
                for d in c.range_constexpr(self.prefetch):
                    angle = c.min(pos + d * 4, rows - 1) * 8 + tid % 8
                    cute.autovec_copy(cute.local_tile(cos, (4,), (angle,)), cs[None, d])
                    cute.autovec_copy(cute.local_tile(sin, (4,), (angle,)), sn[None, d])
        if c.const_expr(ready is not None):
            cute.arch.mbarrier_wait(ready, phase)
        for tile in c.range_constexpr(self.n // (64 * self.groups)):
            t = tile * self.groups + group
            col = (head + t) * 8 + tid % 8
            vals = self.head_tile(acc, buf, t, tid, first)
            if part < 2:
                # All lanes must participate in the shuffles, even in the tail.
                for d in c.range_constexpr(8):
                    y = _normalize(vals[None, d].load(), wt[None, tile].load(), eps, packed=True)
                    vals[None, d].store(y.to(self.dtype))
                if col < 80:
                    for d in c.range_constexpr(8):
                        if c.const_expr(d >= self.prefetch):
                            angle = c.min(pos + d * 4, rows - 1) * 8 + tid % 8
                            cute.autovec_copy(cute.local_tile(cos, (4,), (angle,)), cs[None, d])
                            cute.autovec_copy(cute.local_tile(sin, (4,), (angle,)), sn[None, d])
                        y = _rotate(vals[None, d].load().to(c.Float32), cs[None, d], sn[None, d])
                        vals[None, d].store(y.to(self.dtype))
            for d in c.range_constexpr(8):
                valid = pos + d * 4 < rows
                if c.const_expr(self.n == 192):
                    valid = valid & (col < 160)
                if valid:
                    write(result, (pos + d * 4) * 160 + col, vals[None, d].load())


@cache
def _compile(device, dtype, tile, glu):
    dt = element_type(dtype)

    def matrix(m, n):
        return cute.runtime.make_fake_compact_tensor(
            dt, (m, n), stride_order=(1, 0), assumed_align=16
        )

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    dest = (
        fake(dt)
        if glu
        else (*[fake(dt) for _ in range(6)], fake(c.Float32), fake(c.Float32), c.Float32(0))
    )
    return cute.compile(
        _Projection(dt, tile, glu, sms),
        matrix(cute.sym_int(), 1280),
        matrix(7360 if glu else 5120, 1280),
        dest,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --divmod-semantics=legacy",
    )


def project(x, weight, tile):
    y = x.new_empty(*x.shape[:-1], 3680)
    _compile(x.device, x.dtype, tile, True)(x.view(-1, 1280), weight, y.view(-1))
    return y


def qkvg(x, weight, tile, attn, cos, sin, keys, values):
    q, gate = x.new_empty(2, *x.shape).unbind()
    tensors = (q, keys, values, gate, attn.q_norm.weight, attn.k_norm.weight, cos, sin)
    _compile(x.device, x.dtype, tile, False)(
        x.view(-1, 1280), weight, (*(t.view(-1) for t in tensors), attn.q_norm.eps)
    )
    return q, gate
