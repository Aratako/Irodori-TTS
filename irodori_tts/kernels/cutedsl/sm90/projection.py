"""Hopper DiT input projections with SwiGLU, packed QKVG or raw GEMM writeback."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import hopper_helpers

from .. import element_type
from ..fusions import fake, read, write
from .norm import _normalize, _rotate


class _Projection:
    def __init__(self, dtype, tile, output, paired):
        self.dtype = dtype
        self.m, self.n, self.stages, self.column_first = tile
        self.fused = output == "swiglu"
        self.qkvg = output == "qkvg"
        self.width = self.n // 2 if self.fused else self.n
        # For two waves, alternate full tiles between two consumer warpgroups.
        # A whole number of rings per tile keeps the GMMA descriptors static.
        self.paired = paired
        self.consumers = 128 if paired else self.m * 2
        if paired:
            assert 20 % self.stages == 0 and ((7360 + self.n - 1) // self.n) % 2 == 0

    @cute.jit
    def mma(self, width: c.Constexpr):
        return hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            c.Float32,
            (self.consumers // 128, 1, 1),
            tiler_mn=(64, width),
        )

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, y, stream: cuda.CUstream):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        la = cute.tile_to_shape(atom, (self.m, 64, self.stages), order=(0, 1, 2))
        lb = cute.tile_to_shape(atom, (self.n, 64, self.stages), order=(0, 1, 2))
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), x, cute.slice_(la, (None, None, 0)), (self.m, 64)
        )
        if c.const_expr(self.fused):
            # One 3-D transaction pairs gate and up without repacking live LoRA weights.
            shape = (self.width, 64, 2)
            layout = cute.tile_to_shape(atom, shape, order=(0, 1, 2))
            w = cute.make_tensor(
                w.iterator, cute.make_layout((3680, 1280, 2), stride=(1280, 1, 3680 * 1280))
            )
        else:
            shape = (self.n, 64)
            layout = cute.slice_(lb, (None, None, 0))
        b, gb = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), w, layout, shape)
        if c.const_expr(self.qkvg):
            destination = (x.shape[0], y)
            cols = 5120 // self.n
        else:
            if c.const_expr(self.fused):
                shape_c = (self.m, self.width)
                out = cute.make_layout(shape_c, stride=(self.width, 1))
            else:
                # One 3-D TMA store for all 32-byte strips of the swizzled output.
                shape_c = (self.m, 16, self.n // 16)
                y = cute.make_tensor(
                    y.iterator, cute.make_layout((y.shape[0], 16, 460), stride=(7360, 1, 16))
                )
                epi = warpgroup.make_smem_layout_atom(
                    warpgroup.SmemLayoutAtomKind.K_SW32, self.dtype
                )
                out = cute.tile_to_shape(epi, shape_c, order=(0, 1, 2))
            store, gy = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), y, out, shape_c
            )
            destination = (store, gy, out)
            cols = cute.ceil_div(7360, self.n)
        # Walking N first reuses each activation strip before the next rows
        # evict it from L2. Paired consumers stay adjacent in logical N.
        m_tiles = cute.ceil_div(x.shape[0], self.m)
        n_tiles = cols // 2 if self.paired else cols
        grid = (n_tiles, m_tiles, 1) if c.const_expr(self.column_first) else (m_tiles, n_tiles, 1)
        self.kernel(a, b, ga, gb, la, lb, self.mma(self.n), destination).launch(
            grid=grid,
            block=(384 if self.paired else self.consumers + 32, 1, 1),
            stream=stream,
        )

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
        destination,
    ):
        i, j, _ = cute.arch.block_idx()
        if c.const_expr(self.column_first):
            i, j = j, i
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        full = smem.allocate_tensor(
            c.Int64, cute.make_layout(2 * self.stages + int(self.paired)), byte_alignment=8
        ).iterator
        empty = full + self.stages
        if warp == 0:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for p in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + p, 1)
                    cute.arch.mbarrier_init(empty + p, self.consumers // 32)
                if c.const_expr(self.paired):
                    cute.arch.mbarrier_init(empty + self.stages, 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        scratch = cute.recast_ptr(sa.iterator, cute.make_swizzle(0, 4, 3), dtype=self.dtype)
        if c.const_expr(self.paired):
            # Only the last consumer can overwrite the operand ring.
            smem.allocate_tensor(
                self.dtype, cute.make_layout(self.m * self.width), byte_alignment=128
            )
            if warp >= 8:
                cute.arch.setmaxregister_decrease(24)
                if warp == 8:
                    self.load(a, b, ga, gb, sa, sb, full, empty, i, 2 * j)
            else:
                cute.arch.setmaxregister_increase(240)
                group = warp // 4
                offset = (1 - group) * (self.m + self.n) * 64 * self.stages
                dst = (scratch + offset).align(128)
                # Phase bits repeat. The second group must not consume a full
                # stage from the first tile, even if it reaches the wait first.
                if group == 1:
                    cute.arch.mbarrier_wait(empty + self.stages, 0)
                phase = group * ((20 // self.stages) % 2)
                acc = self.compute(mma, sa, sb, full, empty, 0, phase)
                self.writeback(acc, dst, destination, i, 2 * j + group, warp, group)
        else:
            if warp == self.consumers // 32:
                self.load(a, b, ga, gb, sa, sb, full, empty, i, j)
            else:
                acc = self.compute(mma, sa, sb, full, empty, warp // 4 * 128, 0)
                if c.const_expr(self.qkvg):
                    self.write_qkvg(mma, acc, scratch, destination, i, j)
                else:
                    self.writeback(acc, scratch, destination, i, j, warp, 0)

    @cute.jit
    def load(self, a, b, ga, gb, sa, sb, full, empty, i, j):
        xa = cute.local_tile(ga, (self.m, 64), (i, None))
        da, aa = cpasync.tma_partition(
            a, 0, cute.make_layout(1), cute.group_modes(sa, 0, 2), cute.group_modes(xa, 0, 2)
        )
        tx = (self.m + self.n) * 64 * 2
        for tile in c.range_constexpr(2 if self.paired else 1):
            if c.const_expr(self.fused):
                xb = cute.local_tile(gb, (self.width, 64, 2), (j + tile, None, 0))
            else:
                xb = cute.local_tile(gb, (self.n, 64), (j + tile, None))
            db, bb = cpasync.tma_partition(
                b,
                0,
                cute.make_layout(1),
                cute.group_modes(sb, 0, 2),
                cute.group_modes(xb, 0, 3 if self.fused else 2),
            )
            for t in c.range(20, unroll_full=True):
                p = t % self.stages
                step = tile * 20 + t
                if step >= self.stages:
                    cute.arch.mbarrier_wait(empty + p, (step // self.stages + 1) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + p, tx)
                cute.copy(a, aa[None, t], da[None, p], tma_bar_ptr=full + p)
                cute.copy(b, bb[None, t], db[None, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(self, mma, sa, sb, full, empty, lane, phase):
        thr = mma.get_slice(lane)
        ra = mma.make_fragment_A(thr.partition_A(sa))
        rb = mma.make_fragment_B(thr.partition_B(sb))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((self.m, self.n)), c.Float32)
        if c.const_expr(self.paired):
            # Unroll just one ring: keeping 20 stages of GMMA descriptors live
            # would spill registers alongside the 176 FP32 accumulators.
            for cycle in c.range(20 // self.stages, unroll=1):
                mma.set(warpgroup.Field.ACCUMULATE, cycle != 0)
                for p in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_wait(full + p, phase ^ (cycle % 2))
                    self.issue(mma, acc, ra, rb, p)
                    if c.const_expr(p == self.stages - 1):
                        if cycle == 20 // self.stages - 1:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(empty + self.stages)
                    warpgroup.wait_group(1)
                    if cycle * self.stages + p > 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(empty + ((p - 1) % self.stages))
        else:
            mma.set(warpgroup.Field.ACCUMULATE, False)
            for t in c.range_constexpr(20):
                p = t % self.stages
                cute.arch.mbarrier_wait(full + p, t // self.stages % 2)
                self.issue(mma, acc, ra, rb, p)
                warpgroup.wait_group(1)
                if c.const_expr(0 < t <= 20 - self.stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty + (t - 1) % self.stages)
        warpgroup.wait_group(0)
        if c.const_expr(self.paired):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + (self.stages - 1))
        return acc

    @cute.jit
    def issue(self, mma, acc, ra, rb, p: c.Constexpr):
        warpgroup.fence()
        for k in c.range_constexpr(4):
            cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
            mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def write_qkvg(self, mma, acc, scratch, destination, i, j):
        rows, tensors = destination
        q, k, v, gate, wq, wk, cos, sin, eps = tensors
        tid, _, _ = cute.arch.thread_idx()
        # Exchange 64-column heads through the dead operand ring. Eight lanes
        # own a head and can reduce it without another block barrier.
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        layout = cute.tile_to_shape(atom, (self.m, 64, self.n // 64), order=(0, 1, 2))
        mat = cute.make_tensor(cute.recast_ptr(scratch, layout.inner), layout.outer)
        frag = cute.make_rmem_tensor_like(acc, self.dtype)
        frag.store(acc.load().to(self.dtype))
        st = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.dtype), mma
        )
        thr = st.get_slice(tid)
        cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers, aligned=False)
        cute.copy(st, thr.retile(frag), thr.partition_D(cute.group_modes(mat, 1, 3)))
        cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers, aligned=False)
        # Each CTA writes just one of Q, K, V and gate. Never touch context pages.
        part = j // (1280 // self.n)
        for z in c.range_constexpr(self.n // 16):
            p = tid + z * self.consumers
            row = i * self.m + (p // 8) % self.m
            col = j * (self.n // 8) % 160 + p // (8 * self.m) * 8 + p % 8
            dst = row * 160 + col
            src = p ^ ((p // 8) % 8)
            vec = cute.make_rmem_tensor((8,), self.dtype)
            cute.autovec_copy(
                cute.make_tensor((scratch + src * 8).align(16), cute.make_layout((8,))), vec
            )
            if row < rows:
                if part < 2:
                    weight = cute.make_rmem_tensor((8,), self.dtype)
                    if part == 0:
                        weight.store(read(wq, col))
                    else:
                        weight.store(read(wk, col))
                    a = _normalize(vec.load(), weight.load(), eps)
                    if col < 80:
                        angle = row * 8 + col % 8
                        cs = cute.make_rmem_tensor((4,), c.Float32)
                        sn = cute.make_rmem_tensor((4,), c.Float32)
                        cute.autovec_copy(cute.local_tile(cos, (4,), (angle,)), cs)
                        cute.autovec_copy(cute.local_tile(sin, (4,), (angle,)), sn)
                        a = _rotate(a, cs, sn)
                    if part == 0:
                        write(q, dst, a)
                    else:
                        write(k, dst, a)
                else:
                    if part == 2:
                        write(v, dst, vec.load())
                    else:
                        write(gate, dst, vec.load())

    @cute.jit
    def writeback(self, acc, scratch, destination, i, j, warp, group):
        store, gy, out = destination
        mma = self.mma(self.width)
        tid, _, _ = cute.arch.thread_idx()
        shape = (self.m, self.width)
        r = cute.make_rmem_tensor(mma.get_slice(0).partition_shape_C(shape), self.dtype)
        if c.const_expr(self.fused):
            # WGMMA assigns corresponding halves to the same lane. Preserve the
            # rounding of the projection and of SiLU before multiplying by up.
            # Each 64-row fragment has its own [gate, up] register pair.
            half = self.width // 2
            for q in c.range_constexpr(cute.size(r)):
                idx = q + (q // half) * half
                gate = c.Float32(self.dtype(acc[idx]))
                up = self.dtype(acc[idx + half])
                sig = cute.arch.rcp_approx(
                    1.0 + cute.math.exp2(-1.4426950408889634 * gate, fastmath=True)
                )
                r[q] = self.dtype(gate * sig) * up
        else:
            r.store(acc.load().to(self.dtype))
        if c.const_expr(self.fused):
            dst = cute.make_tensor(scratch, out)
        else:
            dst = cute.make_tensor(cute.recast_ptr(scratch, out.inner), out.outer)
        st = cute.make_tiled_copy_C(
            cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(False, 2 if self.width % 16 else 4), self.dtype
            ),
            mma,
        )
        thr = st.get_slice(tid - group * 128)
        if c.const_expr(not self.paired):
            cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers, aligned=False)
        matrix = dst if self.fused else cute.group_modes(dst, 1, 3)
        cute.copy(st, thr.retile(r), thr.partition_D(matrix))
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1 + group, number_of_threads=self.consumers, aligned=False)
        if warp == group * 4:
            if c.const_expr(self.fused):
                tile = cute.local_tile(gy, shape, (i, j))
            else:
                tile = cute.local_tile(gy, (self.m, 16, self.n // 16), (i, 0, j))
            rank = 2 if self.fused else 3
            ss, gg = cpasync.tma_partition(
                store,
                0,
                cute.make_layout(1),
                cute.group_modes(dst, 0, rank),
                cute.group_modes(tile, 0, rank),
            )
            cute.copy(store, ss, gg)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cache
def _compile(device, dtype, tile, output, paired):
    dt = element_type(dtype)

    def matrix(m, n):
        return cute.runtime.make_fake_compact_tensor(
            dt, (m, n), stride_order=(1, 0), assumed_align=16
        )

    rows = cute.sym_int()
    if output == "qkvg":
        result = (*[fake(dt) for _ in range(6)], fake(c.Float32), fake(c.Float32), c.Float32(0))
    else:
        result = matrix(rows, 3680 if output == "swiglu" else 7360)
    return cute.compile(
        _Projection(dt, tile, output, paired),
        matrix(rows, 1280),
        matrix(5120 if output == "qkvg" else 7360, 1280),
        result,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --divmod-semantics=legacy",
    )


def project(x, weight, tile, *, fused=True):
    width = 3680 if fused else 7360
    y = x.new_empty(*x.shape[:-1], width)
    # Three-stage tiles fit two independent CTAs per SM. The 224-wide
    # schedule has an odd column count, so it also uses cooperative consumers.
    paired = x.numel() > 384 * 1280 and tile[2] >= 4 and tile[1] != 224
    kernel = _compile(x.device, x.dtype, tile, "swiglu" if fused else "raw", paired)
    kernel(x.view(-1, 1280), weight, y.view(-1, width))
    return y


def qkvg(x, weight, tile, attn, cos, sin, keys, values):
    q, gate = x.new_empty(2, *x.shape).unbind()
    kernel = _compile(x.device, x.dtype, tile, "qkvg", False)
    tensors = (q, keys, values, gate, attn.q_norm.weight, attn.k_norm.weight, cos, sin)
    kernel(x.view(-1, 1280), weight, (*(t.view(-1) for t in tensors), attn.q_norm.eps))
    return q, gate
