# Copyright 2025-2026 NVIDIA
# Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)
# SPDX-License-Identifier: Apache-2.0
"""TMA-fed FP16 projections with warp-level MMA.

Adapted from FlashInfer experimental/b12x/gemm/bf16_gemv/_prefill.py
with a shared producer/consumer warp group and a vectorized output exchange.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, const_expr, cute
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.memory import SmemAllocator

from ... import require_sm12x
from .gemm import shared_store


class _Projection:
    def __init__(self, n, k, tile, glu, n_first):
        self.glu = glu
        self.n_first = n_first
        bm, bn, bk, st, wm, wn, unroll, trans = tile
        self.tile_m, self.tile_n, self.tile_k, self.num_stages = bm, bn, bk, st
        self.dtype = cutlass.Float16
        self.n = n
        self.k_tiles = (k + bk - 1) // bk
        self.n_tiles = (n + bn - 1) // bn
        assert bk == 64 and self.k_tiles >= st
        self.wm, self.wn, self.unroll, self.trans = wm, wn, unroll, bool(trans)
        self.num_threads = wm * wn * 32
        assert (
            bm * bn <= (bm + bn) * bk * st
            and bm * bn % (8 * self.num_threads) == 0
            and bn % 32 == 0
        )
        self.wide = (bm if trans else bn) % (16 * wn) == 0

    def _get_tiled_mma(self):
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(self.dtype, self.dtype, (16, 8, 16)),
            (self.wm, self.wn, 1),
            permutation_mnk=(
                16 * self.wm,
                (16 if self.wide else 8) * self.wn,
                16,
            ),
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        y: cute.Tensor,
        m: Int32,
        stream: cuda.CUstream,
    ):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        la = cute.tile_to_shape(atom, (self.tile_m, self.tile_k, self.num_stages), order=(0, 1, 2))
        lb = cute.tile_to_shape(atom, (self.tile_n, self.tile_k, self.num_stages), order=(0, 1, 2))
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            x,
            cute.slice_(la, (None, None, 0)),
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        if const_expr(self.glu):
            # A single transfer pairs gate and up from the two halves of the checkpoint.
            shape_b = (self.tile_n // 2, self.tile_k, 2)
            layout_b = cute.tile_to_shape(atom, shape_b, order=(0, 1, 2))
            w = cute.make_tensor(
                w.iterator, cute.make_layout((3680, 1280, 2), stride=(1280, 1, 3680 * 1280))
            )
        else:
            shape_b = (self.tile_n, self.tile_k)
            layout_b = cute.slice_(lb, (None, None, 0))
        b, gb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w,
            layout_b,
            shape_b,
            num_multicast=1,
        )
        mma = self._get_tiled_mma()
        gm = (m + self.tile_m - 1) // self.tile_m
        self.fused(ga, gb, y, a, b, la, lb, mma, m).launch(
            grid=(self.n_tiles, gm, 1) if const_expr(self.n_first) else (gm, self.n_tiles, 1),
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def fused(
        self,
        ga: cute.Tensor,
        gb: cute.Tensor,
        y: cute.Tensor,
        a: cute.CopyAtom,
        b: cute.CopyAtom,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        mma: cute.TiledMma,
        m: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        i, j, _ = cute.arch.block_idx()
        if const_expr(self.n_first):
            i, j = j, i
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        bar = smem.allocate_tensor(
            cutlass.Int64, cute.make_layout((self.num_stages,)), byte_alignment=8
        ).iterator
        # TMA swizzling requires a 1024-byte aligned start. The epilogue uses the
        # same storage as both operands after the last stage has been consumed.
        raw = smem.allocate_tensor(
            self.dtype, cute.make_layout((cute.cosize(la) + cute.cosize(lb),)), byte_alignment=1024
        ).iterator
        sa = cute.make_tensor(cute.recast_ptr(raw, la.inner), la.outer)
        sb = cute.make_tensor(
            cute.recast_ptr((raw + cute.cosize(la)).align(1024), lb.inner), lb.outer
        )
        if warp_id == 0:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(bar + s, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        xa = cute.local_tile(ga, (self.tile_m, self.tile_k), (None, None))
        if const_expr(self.glu):
            xb = cute.local_tile(gb, (self.tile_n // 2, self.tile_k, 2), (None, None, 0))
        else:
            xb = cute.local_tile(gb, (self.tile_n, self.tile_k), (None, None))
        da, srca = cpasync.tma_partition(
            a,
            0,
            cute.make_layout(1),
            cute.group_modes(sa, 0, 2),
            cute.group_modes(xa, 0, 2),
        )
        db, srcb = cpasync.tma_partition(
            b,
            0,
            cute.make_layout(1),
            cute.group_modes(sb, 0, 2),
            cute.group_modes(xb, 0, 3 if self.glu else 2),
        )
        tx = (self.tile_m + self.tile_n) * self.tile_k * 2
        if warp_id == 0:
            for s in cutlass.range_constexpr(self.num_stages):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar + s, tx)
                cute.copy(a, srca[(None, i, s)], da[(None, s)], tma_bar_ptr=bar + s)
                cute.copy(b, srcb[(None, j, s)], db[(None, s)], tma_bar_ptr=bar + s)
        if const_expr(self.trans):
            sa, sb = sb, sa
        thr = mma.get_slice(tid)
        ra = thr.make_fragment_A(thr.partition_A(sa)[None, None, None, 0])
        rb = thr.make_fragment_B(thr.partition_B(sb)[None, None, None, 0])
        acc = cute.make_rmem_tensor(
            thr.partition_shape_C(
                (self.tile_n, self.tile_m) if const_expr(self.trans) else (self.tile_m, self.tile_n)
            ),
            self.dtype,
        )
        for z in cutlass.range_constexpr(cute.size(acc)):
            acc[z] = self.dtype(0.0)
        opa = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), self.dtype)
        opb = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4 if self.wide else 2), self.dtype)
        ca = cute.make_tiled_copy_A(opa, mma).get_slice(tid)
        cb = cute.make_tiled_copy_B(opb, mma).get_slice(tid)
        pa = ca.partition_S(sa)
        pb = cb.partition_S(sb)
        for t in cutlass.range(self.k_tiles, unroll=self.unroll):
            idx = t % self.num_stages
            phase = (t // self.num_stages) % 2
            nxt = t + self.num_stages
            cute.arch.mbarrier_wait(bar + idx, phase)
            va = ca.retile(ra)
            vb = cb.retile(rb)
            for q in cutlass.range_constexpr(self.tile_k // 16):
                cute.copy(ca, pa[None, None, q, idx], va[None, None, q])
                cute.copy(cb, pb[None, None, q, idx], vb[None, None, q])
                if const_expr(q > 0):
                    cute.gemm(thr, acc, ra[None, None, q - 1], rb[None, None, q - 1], acc)
            # Refill the stage while its final MMA uses register operands.
            cute.arch.sync_threads()
            if warp_id == 0 and nxt < self.k_tiles:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar + idx, tx)
                cute.copy(a, srca[(None, i, nxt)], da[(None, idx)], tma_bar_ptr=bar + idx)
                cute.copy(b, srcb[(None, j, nxt)], db[(None, idx)], tma_bar_ptr=bar + idx)
            cute.gemm(
                thr,
                acc,
                ra[None, None, self.tile_k // 16 - 1],
                rb[None, None, self.tile_k // 16 - 1],
                acc,
            )
        shared_store(
            mma,
            acc,
            raw,
            y,
            i,
            j,
            m,
            tid,
            self.tile_m,
            self.tile_n,
            self.wn,
            self.num_threads,
            self.n,
            self.trans,
            self.glu,
        )


@cache
def _compile(device, n, k, tile, glu, n_first):
    dt = cutlass.Float16
    op = _Projection(n, k, tile, glu, n_first)
    m = cute.sym_int()

    def fake(rows, cols):
        return cute.runtime.make_fake_compact_tensor(
            dt, (rows, cols), stride_order=(1, 0), assumed_align=16
        )

    y = cute.runtime.make_fake_compact_tensor(
        dt, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    return cute.compile(
        op,
        fake(m, k),
        fake(n, k),
        y,
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --divmod-semantics=legacy",
    )


def linear(x, w, tile, *, glu=False, n_first=False):
    require_sm12x(x.device)
    n, k = w.shape
    m = x.numel() // k
    y = x.new_empty(*x.shape[:-1], n // 2 if glu else n)
    kernel = _compile(x.device, n, k, tile, glu, n_first)
    kernel(x.view(m, k), w, y.view(-1), m)
    return y
