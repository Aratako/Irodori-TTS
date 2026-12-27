"""SM10x centered MXFP8 DACVAE convolution with a resident time halo."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import cutlass.cute as cute
import cutlass.utils.blockscaled_layout as sf
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warpgroup
from cutlass.memory import SmemAllocator

from ...mx_layout import WINDOW
from ..shared.fusions import fake, read, write
from .mx import scale_copy


class _Conv:
    def __init__(self, channels, taps, window, phases):
        self.channels = channels
        self.phases = phases
        self.taps = taps
        self.window = window
        # K=96 uses three swizzled 32-byte strips per tap. Wider layers
        # divide into whole K=128 scale atoms and can use a single strip.
        self.n = 96 if channels <= 192 else 128
        self.k = self.n
        self.strip = 32 if self.k == 96 else 128
        self.chunks = channels // self.k
        # Round the 6 * 9 sample halo up to a complete swizzle panel.
        self.rows = 128 if taps == 1 else 184
        self.steps = taps * self.chunks
        # Keep all taps' scale words resident. Sharing corrections within
        # a warp lets C96 fit three CTAs per SM with four weight slots.
        slots = {96: 4 if phases else 7, 192: 7, 384: 4, 768: 2}[channels]
        self.ring = min(self.steps, slots)
        self.groups = self.n // 32
        self.warps = 4 * self.groups
        self.tmem = 128 if self.n == 96 else 256

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        sx,
        sw,
        bias,
        means,
        skip,
        y,
        dilation: c.Int32,
        stream: cuda.CUstream,
    ):
        mma = cute.make_tiled_mma(
            tcgen05.MmaMXF8F6F4Op(
                c.Float8E4M3FN,
                c.Float8E4M3FN,
                (128, self.n),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        kind = (
            warpgroup.SmemLayoutAtomKind.K_SW32
            if self.strip == 32
            else warpgroup.SmemLayoutAtomKind.K_SW128
        )
        atom = warpgroup.make_smem_layout_atom(kind, c.Float8E4M3FN)
        batch, length, _ = x.shape
        # TMA applies zero fill on the time dimension independently for each clip.
        x = cute.make_tensor(
            x.iterator,
            cute.make_layout(
                (length, self.strip, self.channels // self.strip, batch),
                stride=(self.channels, 1, self.strip, x.stride[0]),
            ),
        )
        shape = (self.rows, self.strip, self.k // self.strip, 1)
        a, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            x,
            cute.tile_to_shape(atom, shape, order=(0, 1, 2, 3)),
            shape,
        )
        width = self.taps * self.channels
        w = cute.make_tensor(
            w.iterator,
            cute.make_layout(
                (self.channels, self.strip, width // self.strip), stride=(width, 1, self.strip)
            ),
        )
        shape = (self.n, self.strip, self.k // self.strip)
        b, gb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w,
            cute.tile_to_shape(atom, shape, order=(0, 1, 2)),
            shape,
        )
        la = cute.tile_to_shape(atom, (self.rows, self.k, self.chunks), order=(0, 1, 2))
        lb = cute.tile_to_shape(atom, (self.n, self.k, self.ring), order=(0, 1, 2))
        self.kernel(
            a, b, ga, gb, la, lb, mma, sx, sw, bias, means, skip, y, length, dilation
        ).launch(
            grid=(cute.ceil_div(length, 128) * (self.channels // self.n), batch, 1),
            block=((self.warps + 2) * 32, 1, 1),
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
        sx,
        sw,
        bias,
        means,
        skip,
        y,
        length: c.Int32,
        dilation: c.Int32,
    ):
        pid, batch, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        row = pid // (self.channels // self.n) * 128
        panel = pid % (self.channels // self.n)
        start = row - (self.taps // 2) * dilation
        smem = SmemAllocator()
        addr = smem.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
        full = smem.allocate_tensor(c.Int64, 2 * self.ring + 2, byte_alignment=8).iterator
        empty = full + self.ring
        ready = empty + self.ring
        scaled = ready + 1
        if warp == self.warps:
            cpasync.prefetch_descriptor(a)
            cpasync.prefetch_descriptor(b)
            with cute.arch.elect_one():
                for p in c.range_constexpr(2 * self.ring + 1):
                    cute.arch.mbarrier_init(full + p, 1)
                cute.arch.mbarrier_init(scaled, self.warps)
            cute.arch.mbarrier_init_fence()
        if warp == self.warps + 1:
            cute.arch.alloc_tmem(self.tmem, addr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()
        xa = smem.allocate_tensor(c.Float8E4M3FN, la.outer, byte_alignment=1024, swizzle=la.inner)
        xb = smem.allocate_tensor(c.Float8E4M3FN, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        tile = (128, self.n, 128)
        lsa = sf.make_smem_layout_sfa(mma, tile, 32, self.steps)
        lsb = sf.make_smem_layout_sfb(mma, tile, 32, self.steps)
        xsa = smem.allocate_tensor(c.Float8E8M0FNU, lsa, byte_alignment=128)
        xsb = smem.allocate_tensor(c.Float8E8M0FNU, lsb, byte_alignment=128)
        # The seven-tap weight ring has room for the FP16 transpose once
        # the MMA commits. A pointwise tile can have just one weight slot.
        if c.const_expr(self.taps == 1):
            scratch = smem.allocate_tensor(c.Float16, 128 * self.n, byte_alignment=1024).iterator
        else:
            scratch = cute.recast_ptr(xb.iterator, cute.make_swizzle(0, 4, 3), dtype=c.Float16)
        base = cute.arch.retrieve_tmem_ptr(c.Float32, 16, addr)
        acc = cute.make_tensor(base, mma.make_fragment_C(mma.partition_shape_C(tile[:2])).layout)
        if warp == self.warps:
            self.load(a, b, ga, gb, xa, xb, full, empty, batch, start, panel)
        elif warp == self.warps + 1:
            self.compute(mma, xa, xb, xsa, xsb, acc, full, empty, ready, scaled, dilation)
        else:
            self.scales(sx, sw, xsa, xsb, tid, batch, start, panel, length, dilation)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(scaled)
            self.epilogue(
                acc, scratch, bias, means, skip, y, tid, batch, row, panel, length, dilation, ready
            )
        cute.arch.sync_threads()
        if warp == self.warps + 1:
            cute.arch.dealloc_tmem(base, self.tmem)

    @cute.jit
    def scales(self, sx, sw, xsa, xsb, tid, batch, start, panel, length, dilation):
        # Pack one scale word per row in tcgen05.cp order. The fourth byte
        # for K=96 is never selected by an MMA.
        layout = cute.make_layout((128, self.steps))
        sa = cute.make_tensor(cute.recast_ptr(xsa.iterator, dtype=c.Uint32), layout)
        sb = cute.make_tensor(cute.recast_ptr(xsb.iterator, dtype=c.Uint32), layout)
        lane = tid % 128
        index = lane % 32 * 4 + lane // 32
        col = panel * self.n + lane
        for group in c.range_constexpr((self.steps + self.groups - 1) // self.groups):
            step = group * self.groups + tid // 128
            if step < self.steps:
                t = start + (step // self.chunks) * dilation + lane
                a = c.Uint32(0)
                b = c.Uint32(0)
                if (t >= 0) & (t < length):
                    base = batch * (self.channels // 32) + step % self.chunks * (self.k // 32)
                    for k in c.range_constexpr(self.k // 32):
                        a = a | (c.Uint32(sx[(base + k) * length + t]) << (8 * k))
                if lane < self.n:
                    for k in c.range_constexpr(self.k // 32):
                        pos = (step * (self.k // 32) + k) * self.channels + col
                        b = b | (c.Uint32(sw[pos]) << (8 * k))
                sa[index, step] = a
                sb[index, step] = b

    @cute.jit
    def load(self, a, b, ga, gb, xa, xb, full, empty, batch, start, panel):
        src = cute.domain_offset((start, 0, 0, 0), ga)
        x = cute.local_tile(
            src, (self.rows, self.strip, self.k // self.strip, 1), (0, 0, None, batch)
        )
        w = cute.local_tile(gb, (self.n, self.strip, self.k // self.strip), (panel, 0, None))
        da, aa = cpasync.tma_partition(
            a, 0, cute.make_layout(1), cute.group_modes(xa, 0, 2), cute.group_modes(x, 0, 4)
        )
        db, bb = cpasync.tma_partition(
            b, 0, cute.make_layout(1), cute.group_modes(xb, 0, 2), cute.group_modes(w, 0, 3)
        )
        for t in c.range_constexpr(self.steps):
            p = t % self.ring
            if c.const_expr(t >= self.ring):
                cute.arch.mbarrier_wait(empty + p, (t // self.ring - 1) % 2)
            with cute.arch.elect_one():
                size = (self.n + (self.rows if t < self.chunks else 0)) * self.k
                cute.arch.mbarrier_arrive_and_expect_tx(full + p, size)
            if c.const_expr(t < self.chunks):
                cute.copy(a, aa[None, t], da[None, t], tma_bar_ptr=full + p)
            cute.copy(b, bb[None, t], db[None, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(self, mma, xa, xb, xsa, xsb, acc, full, empty, ready, scaled, dilation):
        rb = mma.make_fragment_B(mma.get_slice(0).partition_B(xb))
        tile = (128, self.n, 128)
        la = sf.make_tmem_layout_sfa(mma, tile, 32, xsa[None, None, None, 0].layout)
        lb = sf.make_tmem_layout_sfb(mma, tile, 32, xsb[None, None, None, 0].layout)
        ptr = acc.iterator + self.n
        sa = cute.make_tensor(cute.recast_ptr(ptr, dtype=c.Float8E8M0FNU), la)
        ptr = ptr + tcgen05.find_tmem_tensor_col_offset(sa)
        sb = cute.make_tensor(cute.recast_ptr(ptr, dtype=c.Float8E8M0FNU), lb)
        layout = cute.make_layout(
            (128, (self.strip, self.k // self.strip)),
            stride=(self.strip, (1, self.rows * self.strip)),
        )
        raw = cute.recast_ptr(xa.iterator, cute.make_swizzle(0, 4, 3), dtype=c.Float8E4M3FN)
        swizzle = cute.make_swizzle(1 if self.strip == 32 else 3, 4, 3)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        cute.arch.mbarrier_wait(scaled, 0)
        for t in c.range_constexpr(self.steps):
            p = t % self.ring
            offset = t // self.chunks * dilation * self.strip + t % self.chunks * self.k * self.rows
            pos = (raw + offset).align(self.strip)
            tap = cute.make_tensor(cute.recast_ptr(pos, swizzle, dtype=c.Float8E4M3FN), layout)
            ra = mma.make_fragment_A(mma.get_slice(0).partition_A(tap))
            scale_copy(xsa, sa, t)
            scale_copy(xsb, sb, t)
            cute.arch.mbarrier_wait(full + p, t // self.ring % 2)
            for k in c.range_constexpr(self.k // 32):
                mma.set(tcgen05.Field.SFA, sa[None, None, k].iterator)
                mma.set(tcgen05.Field.SFB, sb[None, None, k].iterator)
                cute.gemm(mma, acc, ra[None, None, k], rb[None, None, k, p], acc)
                mma.set(tcgen05.Field.ACCUMULATE, True)
            if c.const_expr(t + self.ring < self.steps):
                with cute.arch.elect_one():
                    tcgen05.commit(empty + p)
        with cute.arch.elect_one():
            tcgen05.commit(ready)

    @cute.jit
    def corrections(self, means, batch, windows, t, col, length, dilation):
        # A warp's 32 samples lie within one complete window. The sum of
        # projected means changes only when a tap crosses a window edge.
        # Four lanes compute each of the seven distinct 32-channel sums.
        lane = cute.arch.lane_idx()
        phase = lane // 4
        start = phase * dilation
        if phase >= 4:
            start = start + self.window - 7 * dilation
        if c.const_expr(self.window == 32):
            # At dilation 9 the two sets of boundaries interleave:
            # 0, 5, 9, 14, 18, 23, 27 rather than 0, d, 2d, 3d, W-3d, ...
            if dilation == 9:
                start = phase // 2 * 9 + phase % 2 * 5
        total = cute.make_rmem_tensor((8,), c.Float32)
        total.fill(0.0)
        for tap in c.range_constexpr(7):
            pos = t // self.window * self.window + start + (tap - 3) * dilation
            if (pos >= 0) & (pos < length):
                window = batch * windows + pos // self.window
                base = (window * 7 + tap) * (self.channels // 8) + col + lane % 4
                total.store(total.load() + read(means, base).to(c.Float32))

        # Count the boundaries passed by this lane's actual output sample.
        local = t % self.window
        slot = c.Int32(0)
        for j in c.range_constexpr(1, 4):
            slot += c.Int32(local >= j * dilation) + c.Int32(local + j * dilation >= self.window)
        return total, slot

    @cute.jit
    def epilogue(
        self, acc, scratch, bias, means, skip, y, tid, batch, row, panel, length, dilation, ready
    ):
        stripe = tid // 128
        lane = tid % 128
        t = row + lane
        col = (panel * self.n + stripe * 32) // 8
        # Stream short TMEM stripes when the correction can be broadcast
        # on demand or we also need to hold the residual in registers.
        width = 8 if self.taps == 1 else self.channels // 12 if self.phases else 32
        blocks = cute.flat_divide(acc[(None, None), 0, 0], (128, width))
        op = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(width), tcgen05.Pack.NONE), c.Float32
        )
        copy = tcgen05.make_tmem_copy(op, blocks[None, None, 0, 0])
        thr = copy.get_slice(lane)
        src = thr.partition_S(blocks)
        dst = thr.partition_D(cute.make_identity_tensor((128, width)))
        r = cute.make_rmem_tensor(dst.shape, c.Float32)
        residual = cute.make_rmem_tensor((8, 4), c.Float16)
        if c.const_expr(skip is not None):
            for i in c.range_constexpr(4):
                dest = row + lane // 32 * 32 + i * 8 + lane % 32 // 4
                offset = (batch * length + dest) * (self.channels // 8) + col + lane % 4
                if dest < length:
                    residual[None, i].store(read(skip, offset))

        # Each lane owns a row. Sum its projected means in FP32 while the
        # MMA runs, excluding out-of-clip taps just like TMA zero fill.
        windows = cute.ceil_div(length, self.window)
        if c.const_expr(self.phases):
            total, slot = self.corrections(means, batch, windows, t, col, length, dilation)
            values = cute.make_rmem_tensor((8,), c.Float32)
        elif c.const_expr(self.taps == 1):
            window = batch * windows + c.min(t // self.window, windows - 1)
            values = cute.make_rmem_tensor((8, 4), c.Float16)
            for i in c.range_constexpr(4):
                values[None, i].store(read(means, window * (self.channels // 8) + col + i))
        else:
            values = cute.make_rmem_tensor((8, 4), c.Float32)
            values.fill(0.0)
            for tap in c.range_constexpr(self.taps):
                pos = t + (tap - self.taps // 2) * dilation
                if (pos >= 0) & (pos < length):
                    window = batch * windows + pos // self.window
                    base = (window * self.taps + tap) * (self.channels // 8) + col
                    for i in c.range_constexpr(4):
                        v = values[None, i]
                        v.store(v.load() + read(means, base + i).to(c.Float32))
        b = read(bias, col + lane % 4)
        cute.arch.mbarrier_wait(ready, 0)

        # Transpose each warp's 32x32 panel in eight-half vectors. XOR
        # distributes both the strided writes and linear reads across banks.
        buf = cute.make_tensor(scratch, cute.make_layout(128 * self.n))
        accum = cute.make_tensor(r.iterator, cute.make_layout((8, width // 8)))
        for part in c.range_constexpr(32 // width):
            cute.copy(copy, src[None, None, None, 0, stripe * (32 // width) + part], r)
            for v in c.range_constexpr(width // 8):
                i = part * (width // 8) + v
                p = tid * 4 + i
                index = p ^ ((p // 8) % 4)
                if c.const_expr(self.phases):
                    for j in c.range_constexpr(8):
                        values[j] = cute.arch.shuffle_sync(total[j], 4 * slot + i)
                    correction = values.load()
                else:
                    correction = values[None, i].load().to(c.Float32)
                write(buf, index, correction + accum[None, v].load())
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        for i in c.range_constexpr(4):
            p = tid // 32 * 128 + i * 32 + tid % 32
            dest = row + p % 512 // 4
            index = p ^ ((p // 8) % 4)
            z = read(buf, index) + b
            if c.const_expr(skip is not None):
                z = z + residual[None, i].load()
            offset = (batch * length + dest) * (self.channels // 8) + col + lane % 4
            if dest < length:
                write(y, offset, z)


@cache
def _compile(device, channels, taps, window, residual, phases):
    with torch.cuda.device(device):
        return cute.compile(
            _Conv(channels, taps, window, phases),
            cute.runtime.make_fake_compact_tensor(
                c.Float8E4M3FN,
                (cute.sym_int(), cute.sym_int(), channels),
                stride_order=(2, 1, 0),
                assumed_align=16,
            ),
            cute.runtime.make_fake_compact_tensor(
                c.Float8E4M3FN, (channels, taps * channels), stride_order=(1, 0), assumed_align=16
            ),
            fake(c.Uint8),
            fake(c.Uint8),
            fake(c.Float16),
            fake(c.Float16),
            fake(c.Float16) if residual else None,
            fake(c.Float16),
            c.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def conv(q, scales, layer, projected, skip, y):
    """Restore per-tap projected means and write contiguous FP16 BTC output."""
    channels = q.size(2)
    dilation = layer.kwargs["dilation"][1]
    if layer.taps not in (1, 7) or (layer.taps == 7 and not 1 <= dilation <= 9):
        raise ValueError(f"Unsupported MX decoder taps={layer.taps}, dilation={dilation}")
    window = WINDOW[channels]
    phases = layer.taps == 7 and window >= 32 and q.size(1) % window == 0 and dilation in (1, 3, 9)
    kernel = _compile(q.device, channels, layer.taps, window, skip is not None, phases)
    kernel(
        q,
        layer.mx_data.view(torch.float8_e4m3fn).view(channels, -1),
        scales.view(-1),
        layer.mx_scale.view(-1),
        layer.bias.view(-1),
        projected.view(-1),
        skip.view(-1) if skip is not None else None,
        y.view(-1),
        dilation,
    )
