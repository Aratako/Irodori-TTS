"""Packed Hopper attention. Long sequences share a K/V ring between two warpgroups."""

from functools import cache

import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import hopper_helpers

from ...tuning import HOPPER_LONG_PAGED
from .. import element_type


class _Paged:
    def __init__(self, dtype, gated, kv_index, n, sequences_first, streamed):
        self.streamed = streamed
        self.groups = 2 if streamed else 1
        self.stages = 4 if streamed else 2
        self.dtype = dtype
        self.gated = gated
        self.kv_index = kv_index
        self.n = n
        self.sequences_first = sequences_first

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pages: cute.Tensor,
        counts: cute.Tensor,
        cu: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        max_q: c.Int32,
        stream,
    ):
        qk = hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            c.Float32,
            (1, 1, 1),
            tiler_mn=(64, self.n),
        )
        pv = hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            c.Float32,
            (1, 1, 1),
            tiler_mn=(64, 64),
            a_source=warpgroup.OperandSource.RMEM,
        )
        tiles = cute.ceil_div(max_q, 64 * self.groups)
        grid = (tiles, 20, counts.shape[0])
        if c.const_expr(self.sequences_first):
            grid = (counts.shape[0], 20, tiles)
        tk, tv = None, None
        if c.const_expr(self.streamed):
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
            shape = (self.n, 64)
            sw = cute.tile_to_shape(atom, shape, order=(0, 1))
            tk = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), k, sw, shape)
            tv = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), v, sw, shape)
        self.kernel(q, k, v, pages, counts, cu, gate, out, qk, pv, tk, tv).launch(
            grid=grid, block=(320 if self.streamed else 128, 1, 1), stream=stream
        )

    @cute.jit
    def stage(self, smem, rows):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        layout = cute.tile_to_shape(atom, (rows, 64), order=(0, 1))
        return smem.allocate_tensor(
            self.dtype, layout.outer, byte_alignment=1024, swizzle=layout.inner
        )

    @cute.jit
    def load(self, x, row, col, sx, r, d):
        op = cute.make_copy_atom(cpasync.CopyG2SOp(), self.dtype, num_bits_per_copy=128)
        # A head occupies one SW128 row. The vector permutation depends only
        # on the lane, not the ring stage or the 16-row copy iteration.
        raw = cute.recast_ptr(sx.iterator, cute.make_swizzle(0, 4, 3), dtype=self.dtype)
        vec = r * 8 + (d ^ (r % 8))
        cute.copy(
            op,
            cute.local_tile(x, (1, 8), (row, col))[0, None],
            cute.make_tensor((raw + vec * 8).align(16), cute.make_layout((8,))),
        )

    @cute.jit
    def prefetch(self, k, v, sk, sv, pages, seq, start, length, count, block, tid, col):
        # Branch once for the whole tile. Keep page-table address generation
        # out of the contiguous frame loop; only the mixed/context tail gathers.
        base = block * self.n
        if base + self.n <= length:
            for j in c.range_constexpr(self.n // 16):
                r = tid // 8 + j * 16
                page = start + base + r
                dst = (block % 2) * self.n + r
                self.load(k, self.kv_index(page), col, sk, dst, tid % 8)
                self.load(v, self.kv_index(page), col, sv, dst, tid % 8)
        else:
            for j in c.range_constexpr(self.n // 16):
                r = tid // 8 + j * 16
                page = pages[seq, min(base + r, count - 1)]
                dst = (block % 2) * self.n + r
                self.load(k, self.kv_index(page), col, sk, dst, tid % 8)
                self.load(v, self.kv_index(page), col, sv, dst, tid % 8)

    @cute.jit
    def produce(self, x, s, tma, pages, seq, start, length, count, head, lane, full, empty):
        # The K and V warps advance together: a slot cannot be reused until
        # both consumer warpgroups have retired its PV instructions.
        for block in c.range(cute.ceil_div(count, self.n), unroll=1):
            slot = block % self.stages
            if block >= self.stages:
                cute.arch.mbarrier_wait(empty + slot, (block // self.stages - 1) & 1)
            base = block * self.n
            if base + self.n <= length:
                # Match the 32 arrivals from a warp's indirect cp.async loads.
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + slot, 128 * self.n)
                    cute.arch.mbarrier_arrive(full + slot, arrive_count=31)
                src = cute.local_tile(
                    cute.domain_offset((start + base, 0), tma[1]), (self.n, 64), (0, head)
                )
                dst = cute.local_tile(s, (self.n, 64), (slot, 0))
                sm, gm = cpasync.tma_partition(
                    tma[0],
                    0,
                    cute.make_layout(1),
                    cute.group_modes(dst, 0, 2),
                    cute.group_modes(src, 0, 2),
                )
                cute.copy(tma[0], gm, sm, tma_bar_ptr=full + slot)
            else:
                for j in c.range_constexpr(self.n // 4):
                    r = lane // 8 + 4 * j
                    page = pages[seq, min(base + r, count - 1)]
                    self.load(
                        x, self.kv_index(page), head * 8 + lane % 8, s, slot * self.n + r, lane % 8
                    )
                cute.arch.cp_async_mbarrier_arrive_noinc(full + slot)

    @cute.jit
    def gemm(self, mma, a, b, acc, depth: c.Constexpr, accumulate):
        warpgroup.fence()
        mma.set(warpgroup.Field.ACCUMULATE, accumulate)
        for i in c.range_constexpr(depth // 16):
            cute.gemm(mma, acc, a[None, None, i], b[None, None, i], acc)
            mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def softmax(self, scores, probs, acc, top, denom, left, tid):
        # Each quad owns two rows, with each lane getting two of every eight
        # columns. The FP32 sums need a cross-lane reduction only at the end.
        scale = 0.18033688011112042  # log2(e) / sqrt(64)
        # The last key tile is the only one that needs per-column masking.
        if left < self.n:
            for j in c.range_constexpr(self.n // 8):
                for i in c.range_constexpr(2):
                    if (tid % 4) * 2 + 8 * j + i >= left:
                        scores[4 * j + i] = -float("inf")
                        scores[4 * j + 2 + i] = -float("inf")
        for r in c.range_constexpr(2):
            values = cute.make_rmem_tensor((self.n // 4,), c.Float32)
            for j in c.range_constexpr(self.n // 8):
                for i in c.range_constexpr(2):
                    values[j * 2 + i] = scores[4 * j + 2 * r + i]
            best = values.load().reduce(cute.ReductionOp.MAX, top[r], 0)
            best = cute.arch.warp_reduction_max(best, threads_in_group=4)
            ratio = cute.math.exp2((top[r] - best) * scale, fastmath=True)
            top[r] = best
            # Preserve FMA rounding across RF steps, including high-gain
            # heads. At 2**16 the FP32 spacing reaches 2**-7 (one BF16 ULP
            # at 1); center first so cancellation cannot overflow exp2.
            shift = best * scale
            if (shift >= 65536.0) | (shift <= -65536.0):
                for j in c.range_constexpr(self.n // 4):
                    values[j] -= best
                shift = c.Float32(0.0)
            for j in c.range_constexpr(self.n // 8):
                for i in c.range_constexpr(2):
                    p = cute.math.exp2(values[2 * j + i] * scale - shift, fastmath=True)
                    probs[4 * j + 2 * r + i] = self.dtype(p)
                    values[2 * j + i] = p
            partial = values.load().reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            denom[r] = denom[r] * ratio + partial
            for j in c.range_constexpr(8):
                for i in c.range_constexpr(2):
                    acc[4 * j + 2 * r + i] *= ratio

    @cute.jit
    def store(self, value, gate, g, d, out, row, col):
        if c.const_expr(self.gated):
            vec = cute.make_rmem_tensor((8,), self.dtype)
            cute.autovec_copy(cute.local_tile(gate, (1, 8), (g, d))[0, None], vec)
            for i in c.range_constexpr(8):
                sig = cute.arch.rcp_approx(
                    1.0 + cute.math.exp2(-1.4426950408889634 * c.Float32(vec[i]), fastmath=True)
                )
                value[i] *= self.dtype(sig)
        cute.autovec_copy(value, cute.local_tile(out, (1, 8), (self.kv_index(row), col))[0, None])

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pages: cute.Tensor,
        counts: cute.Tensor,
        cu: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        tk,
        tv,
    ):
        tile, head, seq = cute.arch.block_idx()
        if c.const_expr(self.sequences_first):
            tile, seq = seq, tile
        thread, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        group = warp // 4
        tid = thread % 128
        start, stop = cu[seq], cu[seq + 1]
        first = start + tile * 64 * self.groups
        base = first + group * 64
        col = head * 8 + tid % 8
        if first < stop:
            count = counts[seq]
            if seq == counts.shape[0] - 1 or count == 0:
                # Padding attends to page 0. A real row without keys must
                # return zero without even prefetching a page.
                grid = cute.arch.grid_dim()[2 if c.const_expr(self.sequences_first) else 0]
                if group < self.groups:
                    for row in range(base + tid // 8, stop, grid * 64 * self.groups):
                        for j in c.range_constexpr(4):
                            m = row + 16 * j
                            if m < stop:
                                value = cute.make_rmem_tensor((8,), self.dtype)
                                if count == 0:
                                    value.fill(0.0)
                                else:
                                    cute.autovec_copy(
                                        cute.local_tile(v, (1, 8), (0, col))[0, None], value
                                    )
                                self.store(value, gate, m, col, out, m, col)
            else:
                # Only a complete frame prefix can bypass the page table.
                length = stop - start
                if k.shape[0] < q.shape[0] or count < length:
                    length = 0
                smem = SmemAllocator()
                full, empty = None, None
                if c.const_expr(self.streamed):
                    full = smem.allocate_tensor(c.Int64, 2 * self.stages, byte_alignment=8).iterator
                    empty = full + self.stages
                    if warp == 8:
                        cpasync.prefetch_descriptor(tk[0])
                        cpasync.prefetch_descriptor(tv[0])
                        with cute.arch.elect_one():
                            for i in c.range_constexpr(self.stages):
                                cute.arch.mbarrier_init(full + i, 64)
                                cute.arch.mbarrier_init(empty + i, 8)
                        cute.arch.mbarrier_init_fence()
                    cute.arch.sync_threads()
                sk = self.stage(smem, self.n * self.stages)
                sv = self.stage(smem, self.n * self.stages)
                sq = self.stage(smem, 64 * self.groups)
                sg = self.stage(smem, 64 * self.groups) if c.const_expr(self.gated) else sq
                if c.const_expr(self.streamed):
                    if warp == 8:
                        self.produce(
                            k,
                            sk,
                            tk,
                            pages,
                            seq,
                            start,
                            length,
                            count,
                            head,
                            thread % 32,
                            full,
                            empty,
                        )
                    elif warp == 9:
                        self.produce(
                            v,
                            sv,
                            tv,
                            pages,
                            seq,
                            start,
                            length,
                            count,
                            head,
                            thread % 32,
                            full,
                            empty,
                        )
                if group < self.groups:
                    # Even a masked second group must release every ring slot.
                    self.consume(
                        q,
                        gate,
                        out,
                        qk,
                        pv,
                        (k, v, pages, seq, start, stop, count, length),
                        (sk, sv, full, empty),
                        base,
                        col,
                        tid,
                        group,
                        cute.local_tile(sq, (64, 64), (group, 0)),
                        cute.local_tile(sg, (64, 64), (group, 0)),
                    )

    @cute.jit
    def consume(self, q, gate, out, qk, pv, layout, ring, base, col, tid, group, sq, sg):
        k, v, pages, seq, start, stop, count, length = layout
        sk, sv, full, empty = ring
        for j in c.range_constexpr(4):
            r = tid // 8 + j * 16
            self.load(q, min(base + r, stop - 1), col, sq, r, tid % 8)
        cute.arch.cp_async_commit_group()
        if c.const_expr(self.gated):
            for j in c.range_constexpr(4):
                r = tid // 8 + j * 16
                self.load(gate, min(base + r, stop - 1), col, sg, r, tid % 8)
        if c.const_expr(not self.streamed):
            self.prefetch(k, v, sk, sv, pages, seq, start, length, count, 0, tid, col)
        cute.arch.cp_async_commit_group()
        tq = qk.get_slice(0)
        tv = pv.get_slice(0)
        qa = qk.make_fragment_A(tq.partition_A(sq))
        probs = pv.make_fragment_A(tv.partition_shape_A((64, self.n)))
        scores = cute.make_rmem_tensor(tq.partition_shape_C((64, self.n)), c.Float32)
        acc = cute.make_rmem_tensor(tv.partition_shape_C((64, 64)), c.Float32)
        acc.fill(0.0)
        top = cute.make_rmem_tensor((2,), c.Float32)
        top.fill(-float("inf"))
        denom = cute.make_rmem_tensor((2,), c.Float32)
        denom.fill(0.0)
        if c.const_expr(self.streamed):
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier(barrier_id=group + 1, number_of_threads=128, aligned=False)
            # Barriers 3 and 4 hand off between the two consumer groups.
            # Let group 0 issue QK first, even when group 1 has no live rows.
            if group == 1:
                cute.arch.barrier_arrive(barrier_id=3, number_of_threads=256, aligned=False)
        for block in c.range(cute.ceil_div(count, self.n), unroll=1):
            stage = block % self.stages
            ks = cute.local_tile(sk, (self.n, 64), (stage, 0))
            kb = qk.make_fragment_B(tq.partition_B(ks))
            if c.const_expr(self.streamed):
                cute.arch.mbarrier_wait(full + stage, (block // self.stages) & 1)
                cute.arch.barrier(barrier_id=3 + group, number_of_threads=256, aligned=False)
            else:
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            self.gemm(qk, qa, kb, scores, 64, False)
            if c.const_expr(not self.streamed):
                if count > (block + 1) * self.n:
                    self.prefetch(
                        k, v, sk, sv, pages, seq, start, length, count, block + 1, tid, col
                    )
                cute.arch.cp_async_commit_group()
            vs = cute.local_tile(sv, (self.n, 64), (stage, 0))
            vt = cute.make_tensor(vs.iterator, cute.make_layout((64, self.n), stride=(1, 64)))
            vb = pv.make_fragment_B(tv.partition_B(vt))
            warpgroup.wait_group(0)
            self.softmax(scores, probs, acc, top, denom, count - block * self.n, tid)
            if c.const_expr(self.streamed):
                # Stagger softmax and WGMMA without keeping another score
                # fragment live, which would cost a resident CTA on Hopper.
                cute.arch.barrier_arrive(barrier_id=4 - group, number_of_threads=256, aligned=False)
            self.gemm(pv, probs, vb, acc, self.n, True)
            warpgroup.wait_group(0)
            if c.const_expr(self.streamed):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(empty + stage)
        result = cute.make_rmem_tensor_like(acc, self.dtype)
        for r in c.range_constexpr(2):
            inv = cute.arch.rcp_approx(cute.arch.warp_reduction_sum(denom[r], threads_in_group=4))
            for j in c.range_constexpr(8):
                for i in c.range_constexpr(2):
                    idx = 4 * j + 2 * r + i
                    result[idx] = self.dtype(acc[idx] * inv)
        copy = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.dtype), pv
        )
        thr = copy.get_slice(tid)
        cute.copy(copy, thr.retile(result), thr.partition_D(sq))
        if c.const_expr(self.streamed):
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=group + 1, number_of_threads=128, aligned=False)
        else:
            cute.arch.sync_threads()
        for j in c.range_constexpr(4):
            r = tid // 8 + j * 16
            if base + r < stop:
                value = cute.make_rmem_tensor((8,), self.dtype)
                cute.autovec_copy(cute.local_tile(sq, (1, 8), (r, tid % 8))[0, None], value)
                self.store(value, sg, r, tid % 8, out, base + r, col)


@cache
def _compile(device, dtype, gated, kv_bits, stride_bits, n, sequences_first, streamed):
    dt = element_type(dtype)

    def matrix(strided=False):
        stride = cute.sym_int(stride_bits, divisibility=8) if strided else 1280
        return cute.runtime.make_fake_tensor(
            dt, (cute.sym_int(kv_bits), 1280), stride=(stride, 1), assumed_align=16
        )

    def indices():
        return cute.runtime.make_fake_compact_tensor(c.Int32, (cute.sym_int(),))

    with torch.cuda.device(device):
        return cute.compile(
            _Paged(dt, gated, c.Int64 if kv_bits == 64 else c.Int32, n, sequences_first, streamed),
            matrix(strided=True),
            matrix(),
            matrix(),
            cute.runtime.make_fake_tensor(
                c.Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int(), 1)
            ),
            indices(),
            indices(),
            matrix(strided=True),
            matrix(),
            c.Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def _rows(x):
    x = x.reshape(-1, 1280)
    # Joined Q/K/V/gate views already satisfy the 128-bit copy alignment.
    if x.stride(0) % 8 or x.stride(1) != 1 or x.data_ptr() % 16:
        return x.clone(memory_format=torch.contiguous_format)
    return x


def paged(q, layout, layer, gate=None, *, n=112):
    out = q.new_empty(q.shape)
    query = _rows(q)
    gating = _rows(gate) if gate is not None else query
    # Q and gate can be 1280-wide views of a joined 5120-wide projection.
    # Widen their strides independently of the repeated K/V loads.
    span = len(query) * max(query.stride(0), gating.stride(0))
    stride_bits = 64 if span >= 2**31 else 32
    # Output stores use the same index type as K/V loads, but shared pages
    # can occupy fewer rows than the packed queries.
    kv_bits = 64 if max(layout.keys.numel(), out.numel()) >= 2**31 else 32
    # For medium clips, share K/V only when pairing 64-row tiles adds
    # no extra tile and the packed grid is large enough to fill the SMs.
    paired = layout.max_q >= 384 and (layout.max_q + 63) // 64 % 2 == 0 and len(query) >= 1536
    # CUDA limits grid.z to 65535, including the independent padding sequence.
    kernel = _compile(
        q.device,
        q.dtype,
        gate is not None,
        kv_bits,
        stride_bits,
        n,
        len(layout.counts) > 65535,
        n == 64 and (layout.max_q >= HOPPER_LONG_PAGED or paired),
    )
    kernel(
        query,
        layout.keys.view(-1, 1280),
        layout.values.view(-1, 1280),
        layout.pages[layer],
        layout.counts,
        layout.cu_q,
        gating,
        out.view(-1, 1280),
        layout.max_q,
    )
    return out
