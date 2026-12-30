"""Short FP32-accumulating projections of the centered MX decoder's window means."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05, warpgroup
from cutlass.memory import SmemAllocator

from .projection import _Projection


class _Means:
    def __init__(self, channels):
        self.steps = (channels + 63) // 64
        self.stages = min(3, self.steps)
        self.projection = _Projection(c.Float16, (128, self.stages), False, 0)

    @cute.jit
    def __call__(self, a: cute.Tensor, w: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        operands = self.projection.operands(a, w, 128, tcgen05.CtaGroup.ONE, 128)
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, c.Float16)
        epi = cute.tile_to_shape(atom, (128, 64, 2), order=(0, 1, 2))
        store, gy = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), y, cute.slice_(epi, (None, None, 0)), (128, 64)
        )
        self.kernel(*operands, store, gy, epi).launch(
            grid=(cute.ceil_div(a.shape[0], 128), cute.ceil_div(w.shape[0], 128), 1),
            block=(128, 1, 1),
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
        store: cute.CopyAtom,
        gy: cute.Tensor,
        epi: cute.ComposedLayout,
    ):
        i, j, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        ptr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        full = smem.allocate_tensor(c.Int64, 2 * self.stages + 1, byte_alignment=8).iterator
        empty = full + self.stages
        ready = empty + self.stages
        if wid == 1:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            cpasync.prefetch_descriptor(store)
            with cute.arch.elect_one():
                for s in c.range_constexpr(2 * self.stages + 1):
                    cute.arch.mbarrier_init(full + s, 1)
            cute.arch.mbarrier_init_fence()
        if wid == 0:
            cute.arch.alloc_tmem(128, ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()
        sa = smem.allocate_tensor(c.Float16, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(c.Float16, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
        acc = cute.make_tensor(base, mma.make_fragment_C(mma.partition_shape_C((128, 128))).layout)
        self.projection.short_mainloop(
            wid,
            a,
            b,
            cute.domain_offset((i * 128, 0), ga),
            gb,
            sa,
            sb,
            mma,
            acc,
            full,
            empty,
            ready,
            (j,),
            self.steps,
        )
        cute.arch.mbarrier_wait(ready, 0)
        # Once the MMA has retired, two operand stages can hold the whole output.
        shared = cute.make_tensor(cute.recast_ptr(sa.iterator, epi.inner), epi.outer)
        cp, src, dst, st = self.projection.fragments(acc[(None, None), 0, 0], tid, 64)
        thr = st.get_slice(tid)
        for t in c.range_constexpr(2):
            r = cute.make_rmem_tensor(dst.shape, c.Float32)
            cute.copy(cp, src[None, None, None, 0, t], r)
            h = cute.make_rmem_tensor(dst.shape, c.Float16)
            h.store(r.load().to(c.Float16))
            cute.copy(st, thr.retile(h), thr.partition_D(shared[None, None, t]))
        cute.arch.fence_view_async_tmem_load()
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()
        if wid == 0:
            cute.arch.dealloc_tmem(base, 128)
        if wid == 1:
            out = cute.local_tile(gy, (128, 64), (i, None))
            ss, gg = cpasync.tma_partition(
                store,
                0,
                cute.make_layout(1),
                cute.group_modes(shared, 0, 2),
                cute.group_modes(out, 0, 2),
            )
            for t in c.range_constexpr(2):
                cute.copy(store, ss[None, t], gg[None, 2 * j + t])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)


@cache
def _compile(device, channels):
    m, n = cute.sym_int(), cute.sym_int(divisibility=32)

    def matrix(rows, cols):
        return cute.runtime.make_fake_compact_tensor(
            c.Float16, (rows, cols), stride_order=(1, 0), assumed_align=16
        )

    with torch.cuda.device(device):
        return cute.compile(
            _Means(channels),
            matrix(m, channels),
            matrix(n, channels),
            matrix(m, n),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def project(x, w):
    """Project each window once, keeping independent tap corrections in adjacent panels."""
    n, k = w.shape
    y = x.new_empty(*x.shape[:-1], n)
    _compile(x.device, k)(x.view(-1, k), w, y.view(-1, n))
    return y
