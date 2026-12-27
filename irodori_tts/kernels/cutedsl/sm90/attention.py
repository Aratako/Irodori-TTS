"""Packed Hopper attention, one warpgroup per 64 queries and head."""

from functools import cache

import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import hopper_helpers

from .. import element_type


class _Paged:
    def __init__(self, dtype, gated, kv_index, n):
        self.dtype = dtype
        self.gated = gated
        self.kv_index = kv_index
        self.n = n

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
        self.kernel(q, k, v, pages, counts, cu, gate, out, qk, pv).launch(
            grid=(cute.ceil_div(max_q, 64), 20, counts.shape[0]), block=(128, 1, 1), stream=stream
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
            for j in c.range_constexpr(self.n // 8):
                for i in c.range_constexpr(2):
                    p = cute.math.exp2(values[2 * j + i] * scale - best * scale, fastmath=True)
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
        cute.autovec_copy(value, cute.local_tile(out, (1, 8), (row, col))[0, None])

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
    ):
        tile, head, seq = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        start, stop = cu[seq], cu[seq + 1]
        base = start + tile * 64
        col = head * 8 + tid % 8
        if base < stop:
            if seq == counts.shape[0] - 1:
                # Unused graph slots form one independent sequence with page 0.
                grid, _, _ = cute.arch.grid_dim()
                for row in range(base + tid // 8, stop, grid * 64):
                    for j in c.range_constexpr(4):
                        m = row + 16 * j
                        if m < stop:
                            value = cute.make_rmem_tensor((8,), self.dtype)
                            cute.autovec_copy(cute.local_tile(v, (1, 8), (0, col))[0, None], value)
                            self.store(value, gate, m, col, out, m, col)
            else:
                count = counts[seq]
                smem = SmemAllocator()
                sq = self.stage(smem, 64)
                sk = self.stage(smem, self.n * 2)
                sv = self.stage(smem, self.n * 2)
                for j in c.range_constexpr(4):
                    r = tid // 8 + j * 16
                    self.load(q, min(base + r, stop - 1), col, sq, r, tid % 8)
                if c.const_expr(self.gated):
                    sg = self.stage(smem, 64)
                    for j in c.range_constexpr(4):
                        r = tid // 8 + j * 16
                        self.load(gate, min(base + r, stop - 1), col, sg, r, tid % 8)
                else:
                    sg = sq
                cute.arch.cp_async_commit_group()
                self.prefetch(k, v, sk, sv, pages, seq, start, stop - start, count, 0, tid, col)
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
                for block in range(cute.ceil_div(count, self.n)):
                    stage = block % 2
                    ks = cute.local_tile(sk, (self.n, 64), (stage, 0))
                    kb = qk.make_fragment_B(tq.partition_B(ks))
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    # Issue QK before computing the next tile's page addresses.
                    # The same barrier above also protects ring reuse after PV.
                    self.gemm(qk, qa, kb, scores, 64, False)
                    if count > (block + 1) * self.n:
                        self.prefetch(
                            k,
                            v,
                            sk,
                            sv,
                            pages,
                            seq,
                            start,
                            stop - start,
                            count,
                            block + 1,
                            tid,
                            col,
                        )
                    cute.arch.cp_async_commit_group()
                    vs = cute.local_tile(sv, (self.n, 64), (stage, 0))
                    vt = cute.make_tensor(
                        vs.iterator, cute.make_layout((64, self.n), stride=(1, 64))
                    )
                    vb = pv.make_fragment_B(tv.partition_B(vt))
                    warpgroup.wait_group(0)
                    self.softmax(scores, probs, acc, top, denom, count - block * self.n, tid)
                    self.gemm(pv, probs, vb, acc, self.n, True)
                    warpgroup.wait_group(0)
                result = cute.make_rmem_tensor_like(acc, self.dtype)
                for r in c.range_constexpr(2):
                    inv = cute.arch.rcp_approx(
                        cute.arch.warp_reduction_sum(denom[r], threads_in_group=4)
                    )
                    for j in c.range_constexpr(8):
                        for i in c.range_constexpr(2):
                            idx = 4 * j + 2 * r + i
                            result[idx] = self.dtype(acc[idx] * inv)
                copy = cute.make_tiled_copy_C(
                    cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.dtype), pv
                )
                thr = copy.get_slice(tid)
                cute.copy(copy, thr.retile(result), thr.partition_D(sq))
                cute.arch.sync_threads()
                for j in c.range_constexpr(4):
                    r = tid // 8 + j * 16
                    if base + r < stop:
                        value = cute.make_rmem_tensor((8,), self.dtype)
                        cute.autovec_copy(cute.local_tile(sq, (1, 8), (r, tid % 8))[0, None], value)
                        self.store(value, sg, r, tid % 8, out, base + r, col)


@cache
def _compile(device, dtype, gated, kv_bits, n):
    dt = element_type(dtype)

    def matrix(stride=1280, bits=32):
        return cute.runtime.make_fake_tensor(
            dt, (cute.sym_int(bits), 1280), stride=(stride, 1), assumed_align=16
        )

    def indices():
        return cute.runtime.make_fake_compact_tensor(c.Int32, (cute.sym_int(),))

    with torch.cuda.device(device):
        return cute.compile(
            _Paged(dt, gated, c.Int64 if kv_bits == 64 else c.Int32, n),
            matrix(cute.sym_int(divisibility=8)),
            matrix(bits=kv_bits),
            matrix(bits=kv_bits),
            cute.runtime.make_fake_tensor(
                c.Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int(), 1)
            ),
            indices(),
            indices(),
            matrix(cute.sym_int(divisibility=8)),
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
    kv_bits = 64 if layout.keys.numel() >= 2**31 else 32
    kernel = _compile(q.device, q.dtype, gate is not None, kv_bits, n)
    query = _rows(q)
    kernel(
        query,
        layout.keys.view(-1, 1280),
        layout.values.view(-1, 1280),
        layout.pages[layer],
        layout.counts,
        layout.cu_q,
        _rows(gate) if gate is not None else query,
        out.view(-1, 1280),
        layout.max_q,
    )
    return out
