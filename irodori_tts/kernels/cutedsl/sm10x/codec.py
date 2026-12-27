"""Persistent two-CTA DACVAE convolutions with a resident input halo and FP32 MMA."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warp, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import blackwell_helpers as sm100

from .. import element_type
from ..shared.fusions import fake, read, reciprocal, write

_GROUP = tcgen05.CtaGroup.TWO


class _Conv:
    def __init__(self, dtype, channels, tile, fused, pointwise, sms):
        self.dtype = dtype
        self.channels = channels
        self.m, self.n, self.k = tile
        self.fused = fused
        self.pointwise = pointwise
        assert tile == ((256, 96, 96) if channels == 96 else (256, 192, 64))
        assert channels in (96, 192, 384) and (not fused or channels == self.n)
        self.clusters = sms // 2
        self.width = self.n // 2
        self.strip = 32 if channels == 96 else 64
        self.chunks = channels // self.k
        # For seven taps at dilation 9 each CTA needs 128 samples plus a
        # 54-sample halo rounded to a swizzle panel. Pointwise has no halo.
        self.rows = 128 if pointwise else 184
        self.steps = self.chunks if pointwise else 7 * self.chunks
        # Keep whole rings per tile. At C192 a seven-panel weight ring
        # spills the unrolled TMA producer into local memory.
        self.ring = self.chunks if pointwise else (7 if channels == 96 else 3)
        self.stages = self.ring + (self.chunks if fused else 0)
        self.tmem = 256 if self.n == 96 else 512
        self.scratch = 128 * (self.n if fused else 96)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        alpha,
        y: cute.Tensor,
        dilation: c.Int32,
        proj,
        shortcut,
        stream: cuda.CUstream,
    ):
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                self.dtype,
                c.Float32,
                (self.m, self.n, 16),
                _GROUP,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        kind = (
            warpgroup.SmemLayoutAtomKind.K_SW128
            if self.strip == 64
            else warpgroup.SmemLayoutAtomKind.K_SW64
        )
        atom = warpgroup.make_smem_layout_atom(kind, self.dtype)
        # TMA bounds-checks time separately from batch, even on a partial
        # final tile. Neighbouring clips must not contribute to the halo.
        batch, length, _ = x.shape
        x = cute.make_tensor(
            x.iterator,
            cute.make_layout(
                (length, self.strip, self.channels // self.strip, batch),
                stride=(self.channels, 1, self.strip, x.stride[0]),
            ),
        )
        shape = (self.rows, self.strip, self.k // self.strip, 1)
        la = cute.tile_to_shape(atom, (self.rows, self.k, self.chunks), order=(0, 1, 2))
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(_GROUP),
            x,
            cute.tile_to_shape(atom, shape, order=(0, 1, 2, 3)),
            shape,
        )
        b, gb = self.weight(atom, w)
        if c.const_expr(self.fused):
            proj = self.weight(atom, proj)
        lb = sm100.make_smem_layout_b(mma, (self.m, self.n, self.k), self.dtype, self.stages)
        tiles = cute.ceil_div(c.Int32(length), self.m) * (self.channels // self.n)
        self.kernel(
            a,
            b,
            ga,
            gb,
            la,
            lb,
            mma,
            bias,
            alpha,
            y,
            c.Int32(length),
            dilation,
            proj,
            shortcut,
            tiles,
        ).launch(
            grid=(2 * c.min(tiles, self.clusters), batch, 1),
            block=(448, 1, 1),
            cluster=(2, 1, 1),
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
        shape = (self.width, self.strip, self.k // self.strip)
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(_GROUP),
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
        alpha,
        y: cute.Tensor,
        length: c.Int32,
        dilation: c.Int32,
        proj,
        shortcut,
        tiles: c.Int32,
    ):
        block, batch, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile, rank = block // 2, block % 2
        loops = cute.ceil_div(tiles - tile, self.clusters)
        smem = SmemAllocator()
        ptr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        count = 2 * self.ring + 4 + self.chunks + 2 * int(self.fused)
        full = smem.allocate_tensor(c.Int64, count, byte_alignment=8).iterator
        empty = full + self.ring
        ready = empty + self.ring
        free = ready + 2
        done = free + self.chunks
        snake = done + 2
        projected = snake + 1
        # Three warpgroups per CTA handle the epilogue. Two more warps
        # issue MMA (leader CTA only) and TMA independently of writeback.
        if wid == 13:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for s in c.range_constexpr(2 * self.ring + 2 + self.chunks):
                    cute.arch.mbarrier_init(full + s, 1)
                for s in c.range_constexpr(2):
                    cute.arch.mbarrier_init(done + s, 24)
                if c.const_expr(self.fused):
                    cute.arch.mbarrier_init(snake, 24)
                    cute.arch.mbarrier_init(projected, 1)
            cute.arch.mbarrier_init_fence()
        if wid == 0:
            cute.arch.alloc_tmem(self.tmem, ptr, True)
            cute.arch.relinquish_tmem_alloc_permit(True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        sa = smem.allocate_tensor(self.dtype, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(self.dtype, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        scratch = smem.allocate_tensor(self.dtype, self.scratch, byte_alignment=1024).iterator
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
        layout = mma.make_fragment_C(cute.append(mma.partition_shape_C((self.m, self.n)), 2)).layout
        acc = cute.make_tensor(base, layout)
        if wid == 13:
            self.load(
                a, b, ga, gb, sa, sb, full, empty, free, tile, rank, batch, dilation, proj, loops
            )
        elif (wid == 12) & (rank == 0):
            self.compute(
                mma,
                sa,
                sb,
                acc,
                scratch,
                full,
                empty,
                free,
                ready,
                done,
                snake,
                projected,
                dilation,
                loops,
            )
        elif wid < 12:
            for it in range(loops):
                row, j = self.coords(tile + it * self.clusters, rank)
                slot = it % 2
                frag = acc[(None, None), 0, 0, slot]
                if c.const_expr(self.fused or self.pointwise):
                    skip, pbias, post = shortcut
                    # At 192 channels a second Snake needs the registers for
                    # sine and reciprocal. Defer that shortcut until the add.
                    if c.const_expr(post is None or self.n == 96):
                        residual = self.preload(skip, tid, row, j, batch, length)
                    else:
                        residual = None
                cute.arch.mbarrier_wait(ready + slot, (it // 2) & 1)
                self.epilogue(
                    frag,
                    scratch,
                    tid,
                    bias,
                    alpha,
                    y,
                    row,
                    j,
                    batch,
                    length,
                    residual if c.const_expr(self.pointwise) else None,
                )
                cute.arch.fence_view_async_tmem_op("load")
                if c.const_expr(self.fused):
                    cute.arch.fence_view_async_shared()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(snake, 0)
                    cute.arch.mbarrier_wait(projected, it & 1)
                    self.epilogue(
                        frag, scratch, tid, pbias, post, y, row, j, batch, length, residual, skip
                    )
                    cute.arch.fence_view_async_tmem_op("load")
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(done + slot, 0)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wid == 0:
            cute.arch.dealloc_tmem(base, self.tmem, True)

    @cute.jit
    def coords(self, tile, rank):
        panels = self.channels // self.n
        return tile // panels * self.m + rank * 128, tile % panels

    @cute.jit
    def load(
        self, a, b, ga, gb, sa, sb, full, empty, free, tile, rank, batch, dilation, proj, loops
    ):
        # Each CTA loads half the output channels of B, but computes all
        # channels for its own half of the time samples.
        layout = cute.make_layout(
            (self.width, (self.strip, self.k // self.strip), self.stages),
            stride=(self.strip, (1, self.width * self.strip), self.width * self.k),
        )
        xb = cute.make_tensor(sb.iterator, layout)
        shape = (self.width, self.strip, self.k // self.strip)
        w = cute.local_tile(gb, shape, (None, 0, None))
        db, bb = cpasync.tma_partition(
            b, 0, cute.make_layout(1), cute.group_modes(xb, 0, 2), cute.group_modes(w, 0, 3)
        )
        if c.const_expr(self.fused):
            # Keep the entire pointwise weight beyond the rotating tap panels.
            atom, gp = proj
            pw = cute.local_tile(gp, shape, (rank, 0, None))
            dp, pp = cpasync.tma_partition(
                atom, 0, cute.make_layout(1), cute.group_modes(xb, 0, 2), cute.group_modes(pw, 0, 3)
            )
            for t in c.range_constexpr(self.chunks):
                cute.copy(atom, pp[None, t], dp[None, self.ring + t], tma_bar_ptr=full)
        for it in range(loops):
            row, j = self.coords(tile + it * self.clusters, rank)
            start = row if c.const_expr(self.pointwise) else row - 3 * dilation
            src = cute.domain_offset((start, 0, 0, 0), ga)
            x = cute.local_tile(
                src, (self.rows, self.strip, self.k // self.strip, 1), (0, 0, None, batch)
            )
            da, aa = cpasync.tma_partition(
                a, 0, cute.make_layout(1), cute.group_modes(sa, 0, 2), cute.group_modes(x, 0, 4)
            )
            for t in c.range_constexpr(self.steps):
                p = t % self.ring
                phase = (it * (self.steps // self.ring) + t // self.ring) & 1
                if c.const_expr(t < self.chunks):
                    cute.arch.mbarrier_wait(free + t, (it + 1) & 1)
                cute.arch.mbarrier_wait(empty + p, phase ^ 1)
                if rank == 0:
                    with cute.arch.elect_one():
                        size = (self.width + (self.rows if t < self.chunks else 0)) * self.k
                        if c.const_expr(self.fused and t == 0):
                            size = size + self.width * self.channels * c.Int32(it == 0)
                        cute.arch.mbarrier_arrive_and_expect_tx(full + p, 4 * size)
                if c.const_expr(t < self.chunks):
                    cute.copy(a, aa[None, t], da[None, t], tma_bar_ptr=full + p)
                cute.copy(b, bb[None, j * 2 + rank, t], db[None, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(
        self,
        mma,
        sa,
        sb,
        acc,
        scratch,
        full,
        empty,
        free,
        ready,
        done,
        snake,
        projected,
        dilation,
        loops,
    ):
        rb = mma.make_fragment_B(sb)
        layout = cute.make_layout(
            (128, (self.strip, self.k // self.strip)),
            stride=(self.strip, (1, self.rows * self.strip)),
        )
        ptr = cute.recast_ptr(sa.iterator, cute.make_swizzle(0, 4, 3), dtype=self.dtype)
        sw = cute.make_swizzle(3 if self.strip == 64 else 2, 4, 3)
        for it in range(loops):
            slot = it % 2
            frag = acc[None, None, None, slot]
            cute.arch.mbarrier_wait(done + slot, ((it // 2) & 1) ^ 1)
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for t in c.range_constexpr(self.steps):
                p = t % self.ring
                phase = (it * (self.steps // self.ring) + t // self.ring) & 1
                # Move by physical rows, then restore the descriptor swizzle.
                # Only the last tap releases the input strip for the next tile.
                strip = t % self.chunks
                offset = t // self.chunks * dilation * self.strip + strip * self.k * self.rows
                pos = (ptr + offset).align(2 * self.strip)
                tap = cute.make_tensor(cute.recast_ptr(pos, sw, dtype=self.dtype), layout)
                ra = mma.make_fragment_A(mma.get_slice(0).partition_A(tap))
                cute.arch.mbarrier_wait(full + p, phase)
                for k in c.range_constexpr(self.k // 16):
                    cute.gemm(mma, frag, ra[None, None, k], rb[None, None, k, p], frag)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + p, 3, _GROUP)
                    if c.const_expr(t >= self.steps - self.chunks):
                        tcgen05.commit(free + strip, 3, _GROUP)
            with cute.arch.elect_one():
                tcgen05.commit(ready + slot, 3, _GROUP)
            if c.const_expr(self.fused):
                # The epilogue's 32-column panels are already an MMA A operand.
                atom = warpgroup.make_smem_layout_atom(
                    warpgroup.SmemLayoutAtomKind.K_SW64, self.dtype
                )
                la = cute.tile_to_shape(atom, (128, self.n), order=(0, 1))
                activation = cute.make_tensor(cute.recast_ptr(scratch, la.inner), la.outer)
                rp = mma.make_fragment_A(mma.get_slice(0).partition_A(activation))
                cute.arch.mbarrier_wait(snake, it & 1)
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for k in c.range_constexpr(self.n // 16):
                    panel = k % (self.k // 16)
                    stage = self.ring + k // (self.k // 16)
                    cute.gemm(mma, frag, rp[None, None, k], rb[None, None, panel, stage], frag)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(projected, 3, _GROUP)

    @cute.jit
    def preload(self, skip, tid, row, j, batch, length):
        values = cute.make_rmem_tensor((8, 4 * (self.n // 96)), self.dtype)
        for q in c.range_constexpr(self.n // 96):
            col = j * (self.n // 8) + (q * 3 + tid // 128) * 4 + tid % 4
            for i in c.range_constexpr(4):
                t = row + tid % 128 // 32 * 32 + i * 8 + tid % 32 // 4
                if t < length:
                    offset = (c.Int64(batch) * length + t) * (self.channels // 8) + col
                    values[None, q * 4 + i].store(read(skip, offset))
        return values

    @cute.jit
    def epilogue(
        self, acc, scratch, tid, bias, alpha, y, row, j, batch, length, residual=None, skip=None
    ):
        # Each warp transposes its 32x32 TMEM fragment via STMatrix, then
        # reads eight adjacent channels per lane. No cross-warp exchange.
        lane = tid % 128
        blocks = cute.flat_divide(acc, (128, 32))
        op = cute.make_copy_atom(
            tcgen05.Ld16x256bOp(tcgen05.Repetition(4), tcgen05.Pack.NONE), c.Float32
        )
        copy = tcgen05.make_tmem_copy(op, blocks[None, None, 0, 0])
        src = copy.get_slice(lane).partition_S(blocks)
        dst = copy.get_slice(lane).partition_D(cute.make_identity_tensor((128, 32)))
        st = cute.make_tiled_copy_D(
            cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), self.dtype), copy
        )
        thr = st.get_slice(lane)
        layout = cute.make_layout((128, 32), stride=(32, 1))
        for q in c.range_constexpr(self.n // 96):
            stripe = q * 3 + tid // 128
            ptr = (scratch + (stripe if self.fused else tid // 128) * 4096).align(1024)
            s = cute.make_tensor(
                ptr, cute.make_composed_layout(cute.make_swizzle(2, 3, 3), 0, layout)
            )
            buf = cute.make_tensor(ptr, cute.make_layout(4096))
            col = j * (self.n // 8) + stripe * 4 + tid % 4
            b = read(bias, col)
            if c.const_expr(alpha is not None):
                a = read(alpha, col).to(c.Float32)
                inv = reciprocal(a + 1.0e-9)
            r = cute.make_rmem_tensor(dst.shape, c.Float32)
            cute.copy(copy, src[None, None, None, 0, stripe], r)
            vec = cute.make_rmem_tensor(r.shape, self.dtype)
            vec.store(r.load().to(self.dtype))
            cute.copy(st, thr.retile(vec), thr.partition_D(s))
            cute.arch.sync_warp()
            for i in c.range_constexpr(4):
                p = lane // 32 * 128 + i * 32 + lane % 32
                t = row + p // 4
                index = p ^ ((p // 8) % 4)
                z = read(buf, index) + b
                offset = (c.Int64(batch) * length + t) * (self.channels // 8) + col
                if c.const_expr(residual is not None):
                    z = z + residual[None, q * 4 + i].load()
                elif c.const_expr(skip is not None):
                    if t < length:
                        z = z + read(skip, offset)
                if c.const_expr(skip is not None and alpha is not None):
                    if t < length:
                        write(skip, offset, z)
                if c.const_expr(alpha is not None):
                    v = z.to(c.Float32)
                    wave = cute.math.sin(a * v, fastmath=True)
                    z = v + wave * wave * inv
                if c.const_expr(self.fused and skip is None):
                    write(buf, index, z)
                else:
                    if t < length:
                        write(y, offset, z)
            cute.arch.sync_warp()


@cache
def _compile(device, dtype, channels, tile, fused, activate, pointwise):
    dt = element_type(dtype)

    def matrix(n):
        return cute.runtime.make_fake_compact_tensor(
            dt, (channels, n), stride_order=(1, 0), assumed_align=16
        )

    with torch.cuda.device(device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return cute.compile(
            _Conv(dt, channels, tile, fused, pointwise, sms),
            cute.runtime.make_fake_compact_tensor(
                dt,
                (cute.sym_int(), cute.sym_int64(), channels),
                stride_order=(2, 1, 0),
                assumed_align=16,
            ),
            matrix(channels if pointwise else 7 * channels),
            fake(dt),
            None if pointwise else fake(dt),
            fake(dt, bits=64),
            c.Int32(1),
            matrix(channels) if fused else None,
            (fake(dt, bits=64), fake(dt) if fused else None, fake(dt) if activate else None)
            if fused or pointwise
            else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def conv(
    x, weight, bias, alpha, dilation, y, tile, proj=None, proj_bias=None, skip=None, next_alpha=None
):
    """Write BTC Snake output, shortcut projection or both with optional next Snake."""
    channels = x.size(1)
    shortcut = None
    if skip is not None:
        shortcut = (
            skip.transpose(1, 2).view(-1),
            proj_bias.view(-1) if proj_bias is not None else None,
            next_alpha.view(-1) if next_alpha is not None else None,
        )
    kernel = _compile(
        x.device, x.dtype, channels, tile, proj is not None, next_alpha is not None, alpha is None
    )
    kernel(
        x.transpose(1, 2),
        weight.permute(0, 2, 3, 1).view(channels, -1),
        bias.view(-1),
        alpha.view(-1) if alpha is not None else None,
        y.view(-1),
        dilation,
        proj.view(channels, channels) if proj is not None else None,
        shortcut,
    )
