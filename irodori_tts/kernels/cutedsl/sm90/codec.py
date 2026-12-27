"""Hopper implicit GEMM for the channels-last DACVAE residual stages."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import hopper_helpers

from .. import element_type
from ..fusions import read, reciprocal, write


class _Conv:
    def __init__(self, dtype, channels, snake, wide, tile, fused):
        self.dtype = dtype
        self.channels = channels
        self.snake = snake
        self.fused = fused
        self.acc_type = c.Float32 if wide or not snake or dtype == c.BFloat16 else dtype
        self.m, self.n, self.strip = tile
        self.k = channels if fused else self.strip
        self.chunks = channels // self.k
        self.steps = self.chunks * (7 if snake else 1)
        self.consumers = 2 * self.m
        # Unroll a whole ring to keep all of the WGMMA descriptors static.
        self.stages = 6 if self.n == 96 and channels == 768 else 3
        assert channels % self.n == 0 and self.n % 32 == 0
        if fused:
            assert snake and channels == self.n == 96 and self.strip == 32 and self.m <= 192
            self.stages = 7 if self.m == 192 else 3
        self.unroll = self.steps if fused else self.stages
        # Six intervals at dilation nine, rounded up to whole 8-row panels.
        self.rows = self.m + 56 if fused else self.m
        self.x_strip = 8 if fused else self.strip
        self.redistribute = fused and self.m == 192

    @cute.jit
    def mma(self, proj: c.Constexpr):
        return hopper_helpers.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            c.Float32 if proj else self.acc_type,
            (self.m // 64, 1, 1),
            tiler_mn=(64, self.n),
            a_source=warpgroup.OperandSource.RMEM if proj else warpgroup.OperandSource.SMEM,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        extra: cute.Tensor,
        y: cute.Tensor,
        dilation: c.Int32,
        proj,
        proj_bias,
        skip,
        stream: cuda.CUstream,
    ):
        kind = (
            warpgroup.SmemLayoutAtomKind.K_SW128
            if self.strip == 64
            else warpgroup.SmemLayoutAtomKind.K_SW64
        )
        atom = warpgroup.make_smem_layout_atom(kind, self.dtype)
        x_atom = atom
        if c.const_expr(self.fused):
            # All seven taps share one halo. Interleaved 16-byte rows let
            # WGMMA start at any sample, even for odd dilations.
            x_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_INTER, self.dtype
            )
        la = cute.tile_to_shape(
            x_atom, (self.rows, self.k, 1 if self.fused else self.stages), order=(0, 1, 2)
        )
        lb = cute.tile_to_shape(atom, (self.n, self.k, self.stages), order=(0, 1, 2))
        # Keep time and batch separate on the TMA descriptor. Out-of-range
        # taps must zero-fill, not read the preceding or following clip.
        batch, length, _ = x.shape
        x = cute.make_tensor(
            x.iterator,
            cute.make_layout(
                (length, self.x_strip, self.channels // self.x_strip, batch),
                stride=(self.channels, 1, self.x_strip, x.stride[0]),
            ),
        )
        shape = (self.rows, self.x_strip, self.k // self.x_strip, 1)
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            x,
            cute.tile_to_shape(x_atom, shape, order=(0, 1, 2, 3)),
            shape,
        )
        b, gb = self.weight(atom, w)
        p, gp = None, None
        if c.const_expr(self.fused):
            p, gp = self.weight(atom, proj)
        tiles = cute.ceil_div(c.Int32(length), self.m) * (self.channels // self.n)
        self.kernel(
            a,
            b,
            ga,
            gb,
            la,
            lb,
            self.mma(False),
            bias,
            extra,
            y,
            c.Int32(length),
            dilation,
            p,
            gp,
            proj_bias,
            skip,
        ).launch(
            grid=(tiles, batch, 1),
            block=(self.consumers + (128 if self.redistribute else 32), 1, 1),
            stream=stream,
        )

    @cute.jit
    def weight(self, atom, w):
        width = w.shape[1]
        w = cute.make_tensor(
            w.iterator,
            cute.make_layout(
                (self.channels, self.strip, width // self.strip), stride=(width, 1, self.strip)
            ),
        )
        shape = (self.n, self.strip, self.k // self.strip)
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w,
            cute.tile_to_shape(atom, shape, order=(0, 1, 2)),
            shape,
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
        extra: cute.Tensor,
        y: cute.Tensor,
        length: c.Int32,
        dilation: c.Int32,
        proj,
        gp,
        proj_bias,
        skip,
    ):
        tile, batch, _ = cute.arch.block_idx()
        i, j = tile // (self.channels // self.n), tile % (self.channels // self.n)
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = SmemAllocator()
        full = smem.allocate_tensor(
            c.Int64, cute.make_layout(2 * self.stages + int(self.fused)), byte_alignment=8
        ).iterator
        empty = full + self.stages
        ready = empty + self.stages
        if warp_id == 0:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            if c.const_expr(self.fused):
                cpasync.prefetch_descriptor(proj)
            with cute.arch.elect_one():
                for p in c.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(full + p, 1)
                    cute.arch.mbarrier_init(empty + p, self.consumers // 32)
                if c.const_expr(self.fused):
                    cute.arch.mbarrier_init(ready, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        if c.const_expr(self.fused):
            atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW64, self.dtype)
            lp = cute.tile_to_shape(atom, (self.n, self.k, self.chunks), order=(0, 1, 2))
            sp = smem.allocate_tensor(self.dtype, lp.outer, byte_alignment=1024, swizzle=lp.inner)
        if warp_id >= self.consumers // 32:
            if c.const_expr(self.redistribute):
                cute.arch.setmaxregister_decrease(32)
            if warp_id == self.consumers // 32:
                self.load(a, b, ga, gb, sa, sb, full, empty, i, j, batch, dilation)
                if c.const_expr(self.fused):
                    w = cute.local_tile(gp, (self.n, self.strip, self.k // self.strip), (0, 0, 0))
                    dp, pp = cpasync.tma_partition(
                        proj,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sp, 0, 2),
                        cute.group_modes(w, 0, 3),
                    )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(ready, self.n * self.n * 2)
                    cute.copy(proj, pp, dp[None, 0], tma_bar_ptr=ready)
        else:
            if c.const_expr(self.redistribute):
                # Keep both the shortcut and the Snake operands live across
                # the WGMMA loop without spilling the three consumer groups.
                cute.arch.setmaxregister_increase(160)
            lane = warp_id // 4 * 128
            if c.const_expr(self.fused or not self.snake):
                residual = self.preload(skip if self.fused else extra, i, j, batch, length)
            acc = self.compute(mma, sa, sb, full, empty, lane, dilation)
            ptr = cute.recast_ptr(sa.iterator, cute.make_swizzle(0, 4, 3), dtype=self.dtype)
            if c.const_expr(self.fused):
                proj_mma = self.mma(True)
                out = self.project(proj_mma, acc, sp, ready, lane, bias, extra)
                self.epilogue(proj_mma, out, ptr, proj_bias, residual, y, i, j, batch, length)
            else:
                operand = extra if self.snake else residual
                self.epilogue(mma, acc, ptr, bias, operand, y, i, j, batch, length)

    @cute.jit
    def load(self, a, b, ga, gb, sa, sb, full, empty, i, j, batch, dilation):
        w = cute.local_tile(gb, (self.n, self.strip, self.k // self.strip), (j, 0, None))
        db, bb = cpasync.tma_partition(
            b, 0, cute.make_layout(1), cute.group_modes(sb, 0, 2), cute.group_modes(w, 0, 3)
        )
        for t in c.range(self.steps, unroll=self.unroll):
            p = t % self.stages
            row = i * self.m + (t // self.chunks - 3) * dilation if self.snake else i * self.m
            src = cute.domain_offset((row, 0, 0, 0), ga)
            x = cute.local_tile(
                src,
                (self.rows, self.x_strip, self.k // self.x_strip, 1),
                (0, 0, t % self.chunks, batch),
            )
            da, aa = cpasync.tma_partition(
                a, 0, cute.make_layout(1), cute.group_modes(sa, 0, 2), cute.group_modes(x, 0, 4)
            )
            if t >= self.stages:
                cute.arch.mbarrier_wait(empty + p, (t // self.stages + 1) % 2)
            if c.const_expr(self.fused):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + p, (self.n + self.rows * c.Int32(t == 0)) * self.k * 2
                    )
                if t == 0:
                    cute.copy(a, aa, da[None, 0], tma_bar_ptr=full)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + p, (self.m + self.n) * self.k * 2
                    )
                cute.copy(a, aa, da[None, p], tma_bar_ptr=full + p)
            cute.copy(b, bb[None, t], db[None, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(self, mma, sa, sb, full, empty, lane, dilation):
        thr = mma.get_slice(lane)
        if c.const_expr(not self.fused):
            ra = mma.make_fragment_A(thr.partition_A(sa))
        rb = mma.make_fragment_B(thr.partition_B(sb))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((self.m, self.n)), self.acc_type)
        for t in c.range(self.steps, unroll=self.unroll):
            p = t % self.stages
            if c.const_expr(self.fused):
                layout = cute.make_layout((self.m, (8, 12)), stride=(8, (1, self.rows * 8)))
                tap = cute.make_tensor((sa.iterator + t * dilation * 8).align(16), layout)
                tap_a = mma.make_fragment_A(thr.partition_A(tap))
            cute.arch.mbarrier_wait(full + p, (t // self.stages) % 2)
            mma.set(warpgroup.Field.ACCUMULATE, t != 0)
            warpgroup.fence()
            for k in c.range_constexpr(self.k // 16):
                if c.const_expr(self.fused):
                    cute.gemm(mma, acc, tap_a[None, None, k], rb[None, None, k, p], acc)
                else:
                    cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
                mma.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            if (t > 0) & (t <= self.steps - self.stages):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(empty + (t - 1) % self.stages)
        warpgroup.wait_group(0)
        return acc

    @cute.jit
    def preload(self, skip, i, j, batch, length):
        tid, _, _ = cute.arch.thread_idx()
        values = cute.make_rmem_tensor((8, self.n // 16), self.dtype)
        for half in c.range_constexpr(2):
            row = i * self.m + tid // 4 + half * (self.m // 2)
            if row < length:
                base = (c.Int64(batch) * length + row) * (self.channels // 8)
                for stripe in c.range_constexpr(self.n // 32):
                    col = j * (self.n // 8) + stripe * 4 + tid % 4
                    values[None, stripe * 2 + half].store(read(skip, base + col))
        return values

    @cute.jit
    def project(self, mma, acc, sp, ready, lane, bias, alpha):
        # Each lane owns two adjacent columns in two rows of every 8-column
        # panel. Two consecutive panels are the register A operand for K=16.
        tid, _, _ = cute.arch.thread_idx()
        thr = mma.get_slice(lane)
        ra = cute.make_rmem_tensor(mma.partition_shape_A((self.m, self.n)), self.dtype)
        for panel in c.range_constexpr(self.n // 8):
            col = panel * 4 + tid % 4
            b = cute.make_rmem_tensor((2,), self.dtype)
            scale = cute.make_rmem_tensor((2,), self.dtype)
            cute.autovec_copy(cute.local_tile(bias, (2,), (col,)), b)
            cute.autovec_copy(cute.local_tile(alpha, (2,), (col,)), scale)
            for pair in c.range_constexpr(2):
                a = c.Float32(scale[pair])
                inv = cute.arch.rcp_approx(a + 1.0e-9)
                for row in c.range_constexpr(2):
                    q = panel * 4 + row * 2 + pair
                    v = c.Float32(self.dtype(acc[q]) + b[pair])
                    wave = cute.math.sin(a * v, fastmath=True)
                    ra[q] = self.dtype(v + wave * wave * inv)
        rb = mma.make_fragment_B(thr.partition_B(sp))
        out = cute.make_rmem_tensor(thr.partition_shape_C((self.m, self.n)), c.Float32)
        cute.arch.mbarrier_wait(ready, 0)
        mma.set(warpgroup.Field.ACCUMULATE, False)
        warpgroup.fence()
        for k in c.range_constexpr(self.n // 16):
            cute.gemm(mma, out, ra[None, None, k], rb[None, None, k, 0], out)
            mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        return out

    @cute.jit
    def epilogue(self, mma, acc, ptr, bias, extra, y, i, j, batch, length):
        # Reuse the operand ring to exchange WGMMA fragments in 32-channel
        # stripes. Each thread now handles eight consecutive channels per row.
        tid, _, _ = cute.arch.thread_idx()
        layout = cute.make_layout((self.m, (32, self.n // 32)), stride=(32, (1, self.m * 32)))
        dst = cute.make_tensor(
            ptr, cute.make_composed_layout(cute.make_swizzle(2, 3, 3), 0, layout)
        )
        st = cute.make_tiled_copy_C(
            cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), self.dtype), mma
        )
        part = st.get_slice(tid)
        frag = cute.make_rmem_tensor_like(acc, self.dtype)
        frag.store(acc.load().to(self.dtype))
        cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers, aligned=False)
        cute.copy(st, part.retile(frag), part.partition_D(dst))
        cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers, aligned=False)
        shared = cute.make_tensor(ptr, cute.make_layout(self.m * self.n))
        for stripe in c.range_constexpr(self.n // 32):
            col = j * (self.n // 8) + stripe * 4 + tid % 4
            b = read(bias, col)
            if c.const_expr(self.snake and not self.fused):
                alpha = read(extra, col).to(c.Float32)
                inv = reciprocal(alpha + 1.0e-9)
            for half in c.range_constexpr(2):
                row = i * self.m + tid // 4 + half * (self.m // 2)
                offset = (c.Int64(batch) * length + row) * (self.channels // 8) + col
                p = tid + (stripe * 2 + half) * self.consumers
                z = read(shared, p ^ ((p // 8) % 4)) + b
                if row < length:
                    if c.const_expr(self.snake and not self.fused):
                        v = z.to(c.Float32)
                        wave = cute.math.sin(alpha * v, fastmath=True)
                        write(y, offset, v + wave * wave * inv)
                    else:
                        write(y, offset, z + extra[None, stripe * 2 + half].load())


@cache
def _compile(device, dtype, channels, snake, wide, tile, fused):
    dt = element_type(dtype)
    taps = 7 if snake else 1

    def vector():
        return cute.runtime.make_fake_compact_tensor(dt, (cute.sym_int64(),), assumed_align=16)

    def matrix(n):
        return cute.runtime.make_fake_compact_tensor(
            dt, (channels, n), stride_order=(1, 0), assumed_align=16
        )

    with torch.cuda.device(device):
        return cute.compile(
            _Conv(dt, channels, snake, wide, tile, fused),
            cute.runtime.make_fake_compact_tensor(
                dt,
                (cute.sym_int(), cute.sym_int64(), channels),
                stride_order=(2, 1, 0),
                assumed_align=16,
            ),
            matrix(taps * channels),
            vector(),
            vector(),
            vector(),
            c.Int32(1),
            matrix(channels) if fused else None,
            vector() if fused else None,
            vector() if fused else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def conv(x, weight, bias, alpha, dilation, skip, y, wide, tile, proj=None, proj_bias=None):
    """Write BTC output from channels-last BCT input and OI1K filters.

    Use seven taps and Snake, a pointwise residual, or both at 96 channels.
    """
    channels = x.size(1)
    snake = alpha is not None
    fused = proj is not None
    if fused:
        assert dilation <= 9
    extra = alpha if snake else skip.transpose(1, 2)
    _compile(x.device, x.dtype, channels, snake, wide and snake, tile, fused)(
        x.transpose(1, 2),
        weight.permute(0, 2, 3, 1).view(channels, -1),
        bias.view(-1),
        extra.view(-1),
        y.view(-1),
        dilation,
        proj.view(channels, channels) if fused else None,
        proj_bias.view(-1) if fused else None,
        skip.transpose(1, 2).view(-1) if fused else None,
    )
