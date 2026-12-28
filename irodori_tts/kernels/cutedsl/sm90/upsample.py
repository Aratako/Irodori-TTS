"""Hopper DACVAE transposed convolutions and final mono projection."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import hopper_helpers

from .. import element_type
from ..fusions import read, reciprocal, write


class _Upsample:
    def __init__(self, dtype, channels, stride, wide, tile):
        self.dtype = dtype
        self.acc_type = c.Float32 if wide or dtype == c.BFloat16 else c.Float16
        self.channels = channels
        self.width = stride * channels
        self.m, self.n = tile
        self.steps = 2 * channels // 64
        self.stages = 3
        # The store maps whole 128-thread panels; the ring must wrap
        # exactly between pairs of taps.
        assert self.m in (64, 128, 192) and self.n in (64, 128)
        assert self.width % self.n == 0 and 2 * channels % 64 == 0
        assert 2 * self.steps % self.stages == 0

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        y: cute.Tensor,
        alpha,
        activated,
        stream: cuda.CUstream,
    ):
        mma = hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            self.acc_type,
            (1, 1, 1),
            tiler_mn=(64, self.n),
        )
        ka = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        nb = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.MN_SW128, self.dtype)
        la = cute.tile_to_shape(ka, (self.m, 64, self.stages), order=(0, 1, 2))
        lb = cute.tile_to_shape(nb, (self.n, 64, self.stages), order=(1, 0, 2))
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            x,
            cute.slice_(la, (None, None, 0)),
            (self.m, 64),
        )
        b, gb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w,
            cute.slice_(lb, (None, None, 0)),
            (self.n, 64),
        )
        self.kernel(a, b, ga, gb, la, lb, mma, bias, y, x.shape[0], alpha, activated).launch(
            grid=(cute.ceil_div(x.shape[0] + 1, self.m) * (self.width // self.n), x.shape[2], 1),
            block=(160, 1, 1),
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
        bias: cute.Tensor,
        y: cute.Tensor,
        length: c.Int32,
        alpha,
        activated,
    ):
        pid, batch, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        i = pid // (self.width // self.n)
        j = pid % (self.width // self.n)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        full = smem.allocate_tensor(
            c.Int64, cute.make_layout(2 * self.stages), byte_alignment=8
        ).iterator
        empty = full + self.stages
        if warp == 4:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for p in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + p, 1)
                    cute.arch.mbarrier_init(empty + p, 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        if warp == 4:
            # The first half of the filter consumes the current frame, the
            # second half consumes the preceding frame. TMA pads both ends.
            for tap in c.range_constexpr(2):
                xa = cute.local_tile(
                    cute.domain_offset((-tap, 0), ga[None, None, batch]), (self.m, 64), (i, None)
                )
                xb = cute.local_tile(gb, (self.n, 64), (j + tap * (self.width // self.n), None))
                da, aa = cpasync.tma_partition(
                    a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sa, 0, 2),
                    cute.group_modes(xa, 0, 2),
                )
                db, bb = cpasync.tma_partition(
                    b,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sb, 0, 2),
                    cute.group_modes(xb, 0, 2),
                )
                for k in c.range(self.steps, unroll=self.stages):
                    step = tap * self.steps + k
                    p = step % self.stages
                    if step >= self.stages:
                        cute.arch.mbarrier_wait(empty + p, (step // self.stages + 1) % 2)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + p, (self.m + self.n) * 128)
                    cute.copy(a, aa[None, k], da[None, p], tma_bar_ptr=full + p)
                    cute.copy(b, bb[None, k], db[None, p], tma_bar_ptr=full + p)
        else:
            thr = mma.get_slice(tid)
            ra = mma.make_fragment_A(thr.partition_A(sa))
            rb = mma.make_fragment_B(thr.partition_B(sb))
            shape = (self.m, self.n)
            acc = cute.make_rmem_tensor(thr.partition_shape_C(shape), self.acc_type)
            # Unroll one ring, not the whole filter. The three WGMMA descriptors
            # stay static without keeping up to 48 stages of addresses live.
            for cycle in c.range(2 * self.steps // self.stages, unroll=1):
                mma.set(warpgroup.Field.ACCUMULATE, cycle != 0)
                for p in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_wait(full + p, cycle % 2)
                    warpgroup.fence()
                    for k in c.range_constexpr(4):
                        cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
                        mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    if cycle * self.stages + p > 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(empty + (p - 1) % self.stages)
            warpgroup.wait_group(0)
            # Reuse the operand ring to transpose the MMA fragments into
            # eight-channel vectors before bias addition and cropped stores.
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
            out = cute.tile_to_shape(atom, shape, order=(0, 1))
            dst = cute.make_tensor(cute.recast_ptr(sa.iterator, out.inner), out.outer)
            st = cute.make_tiled_copy_C(
                cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.dtype), mma
            )
            rounded = cute.make_rmem_tensor_like(acc, self.dtype)
            rounded.store(acc.load().to(self.dtype))
            cp = st.get_slice(tid)
            cute.arch.barrier(barrier_id=1, number_of_threads=128, aligned=False)
            cute.copy(st, cp.retile(rounded), cp.partition_D(dst))
            cute.arch.barrier(barrier_id=1, number_of_threads=128, aligned=False)

            lanes = self.n // 8
            col = j * self.n + tid % lanes * 8
            crop = c.Int32(col < self.width // 2)
            biasval = cute.make_rmem_tensor((8,), self.dtype)
            cute.autovec_copy(cute.local_tile(bias, (8,), ((col % self.channels) // 8,)), biasval)
            if c.const_expr(alpha is not None):
                gain = read(alpha, (col % self.channels) // 8).to(c.Float32)
                inv = reciprocal(gain + 1.0e-9)
            for part in c.range_constexpr(self.m * lanes // 128):
                dr = tid // lanes + part * (128 // lanes)
                row = i * self.m + dr
                reg = cute.make_rmem_tensor((8,), self.dtype)
                src = cute.local_tile(dst, (1, 8), (dr, tid % lanes))
                cute.autovec_copy(src[0, None], reg)
                reg.store(reg.load() + biasval.load())
                # Test frame indices before flattening: the left half of
                # each packed row belongs to the preceding output frame.
                if c.Uint32(row - crop) < c.Uint32(length):
                    base = (c.Int64(batch) * length + row) * (self.width // 8)
                    pos = base + col // 8 - self.width // 16
                    cute.autovec_copy(reg, cute.local_tile(y, (8,), (pos,)))
                    if c.const_expr(alpha is not None):
                        v = reg.load().to(c.Float32)
                        wave = cute.math.sin(v * gain, fastmath=True)
                        write(activated, pos, v + wave * wave * inv)


@cache
def _compile(device, dtype, channels, stride, wide, tile, snake):
    dt = element_type(dtype)
    fake = cute.runtime.make_fake_compact_tensor
    with torch.cuda.device(device):
        return cute.compile(
            _Upsample(dt, channels, stride, wide, tile),
            fake(
                dt,
                (cute.sym_int(), 2 * channels, cute.sym_int()),
                stride_order=(1, 0, 2),
                assumed_align=16,
            ),
            fake(dt, (2 * stride * channels, 2 * channels), assumed_align=16),
            fake(dt, (channels,), assumed_align=2),
            fake(dt, (cute.sym_int(64),), assumed_align=16),
            fake(dt, (channels,), assumed_align=16) if snake else None,
            fake(dt, (cute.sym_int(64),), assumed_align=16) if snake else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def upsample(x, weight, bias, y, wide, tile, alpha=None, activated=None):
    channels = weight.size(1)
    stride = weight.size(-1) // 2
    kernel = _compile(x.device, x.dtype, channels, stride, wide, tile, alpha is not None)
    w = weight.permute(2, 3, 1, 0).view(2 * stride * channels, 2 * channels)
    kernel(
        x.permute(2, 1, 0),
        w,
        bias,
        y.view(-1),
        alpha.view(-1) if alpha is not None else None,
        activated.view(-1) if activated is not None else None,
    )


@cute.kernel
def _mono(
    x: cute.Tensor, w: cute.Tensor, bias: cute.Tensor, y: cute.Tensor, length: c.Int32, alpha
):
    block, batch, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    group, col = lane // 4, lane % 4
    row = (block * 4 + tid // 32) * 24 + group
    base = c.Int64(batch) * length
    start = (base + row - 3) * 12 + col
    dt = x.element_type
    b = bias[0]

    # A warp projects 32 input rows onto seven taps (padded to eight).
    # The last eight rows provide the halo for 24 consecutive outputs.
    mma = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(dt, c.Float32, (16, 8, 16)))
    acc = cute.make_rmem_tensor((2, 4), c.Float32)
    acc.fill(0.0)
    for k in c.range_constexpr(3):
        weights = cute.make_rmem_tensor((8,), dt)
        weights.fill(0.0)
        if group < 7:
            src = cute.local_tile(w, (8,), (group * 12 + k * 4 + col,))
            cute.autovec_copy(src, weights)
        if c.const_expr(alpha is not None):
            a = read(alpha, k * 4 + col).to(c.Float32)
            inv = reciprocal(a + 1.0e-9)
        for m in c.range_constexpr(2):
            values = cute.make_rmem_tensor((8, 2), dt)
            values.fill(0.0)
            for i in c.range_constexpr(2):
                offset = m * 16 + i * 8
                r = row + offset - 3
                if r >= 0 and r < length:
                    raw = read(x, start + offset * 12 + k * 4)
                    if c.const_expr(alpha is not None):
                        v = raw.to(c.Float32)
                        wave = cute.math.sin(v * a, fastmath=True)
                        raw = (v + wave * wave * inv).to(dt)
                    values[None, i].store(raw)

            # Both operands use the same channel permutation. Split each
            # lane's eight channels between two K=16 MMAs, interleaving rows.
            dst = cute.make_tensor(acc[None, m * 2].iterator, cute.make_layout((4, 1, 1)))
            for t in c.range_constexpr(2):
                lhs = cute.make_rmem_tensor((8, 1, 1), dt)
                rhs = cute.make_rmem_tensor((4, 1, 1), dt)
                for j in c.range_constexpr(4):
                    rhs[j, 0, 0] = weights[t * 4 + j]
                    for i in c.range_constexpr(2):
                        lhs[j // 2 * 4 + i * 2 + j % 2, 0, 0] = values[t * 4 + j, i]
                cute.gemm(mma, dst, lhs, rhs, dst)

    # Sum the diagonals: rotate each tap's dot products back by its delay,
    # taking wrapped rows from the next group of eight before the shuffle.
    for u in c.range_constexpr(3):
        total = c.Float32(0)
        for p in c.range_constexpr(2):
            tap = col * 2 + p
            part = acc[p, u]
            if group < tap:
                part = acc[p, u + 1]
            term = cute.arch.shuffle_sync(part, (lane + tap * 4) % 32)
            if tap < 7:
                total += term
        value = cute.arch.warp_reduction_sum(total, threads_in_group=4)
        r = row + 8 * u
        if col == 0 and r < length:
            y[base + r] = dt(value) + b


@cute.jit
def _launch_mono(
    x: cute.Tensor,
    w: cute.Tensor,
    bias: cute.Tensor,
    y: cute.Tensor,
    length: c.Int32,
    batch: c.Int32,
    alpha,
    stream: cuda.CUstream,
):
    _mono(x, w, bias, y, length, alpha).launch(
        grid=(cute.ceil_div(length, 96), batch, 1), block=(128, 1, 1), stream=stream
    )


@cache
def _compile_mono(device, dtype, align, snake):
    dt = element_type(dtype)
    fake = cute.runtime.make_fake_compact_tensor
    with torch.cuda.device(device):
        return cute.compile(
            _launch_mono,
            fake(dt, (cute.sym_int(64),), assumed_align=align),
            fake(dt, (672,), assumed_align=align),
            fake(dt, (1,), assumed_align=2),
            fake(dt, (cute.sym_int(64),), assumed_align=16),
            c.Int32(1),
            c.Int32(1),
            fake(dt, (96,), assumed_align=align) if snake else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def mono(x, weight, bias, alpha=None):
    batch, _, samples = x.shape
    y = x.new_empty(batch, 1, samples)
    pointers = x.data_ptr() | weight.data_ptr()
    if alpha is not None:
        pointers |= alpha.data_ptr()
        alpha = alpha.view(-1)
    kernel = _compile_mono(x.device, x.dtype, 2 if pointers % 16 else 16, alpha is not None)
    w = weight.permute(0, 2, 3, 1).view(-1)
    kernel(x.transpose(1, 2).view(-1), w, bias, y.view(-1), samples, batch, alpha)
    return y
