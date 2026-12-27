"""Warp-local Snake, time-window centering and MXFP8 packing for DACVAE."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from ...mx_layout import WINDOW
from ..shared.fusions import fake, read, reciprocal, write


def build(channels, warps, full_windows=False):
    window = WINDOW[channels]
    stripes = max(1, window // 8)
    steps = min(8, window)
    groups = channels // 32
    # A 4-sample window at 768 channels occupies only half a warp.
    lanes = steps * 4
    windows = warps * 32 // lanes

    @cute.kernel
    def kernel(
        x: cute.Tensor,
        alpha: cute.Tensor,
        smooth: cute.Tensor,
        q: cute.Tensor,
        scales: cute.Tensor,
        means: cute.Tensor,
        t: c.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, batch, _ = cute.arch.block_idx()
        idx = bid * windows + tid // lanes
        col = idx % groups * 4 + tid % 4
        start = idx // groups * window
        if start < t:
            a = read(alpha, col).to(c.Float32)
            iscale = reciprocal(read(smooth, col).to(c.Float32))
            ia = reciprocal(a + 1e-9)
            vals = cute.make_rmem_tensor((8, stripes), c.Float16)
            vals.fill(0.0)
            total = cute.make_rmem_tensor((8,), c.Float32)
            total.fill(0.0)
            for j in c.range_constexpr(stripes):
                row = start + tid % lanes // 4 + j * steps
                if c.const_expr(full_windows) or row < t:
                    z = read(x, (batch * t + row) * (channels // 8) + col).to(c.Float32)
                    w = cute.math.sin(z * a, fastmath=True)
                    y = (z + w * w * ia).to(c.Float16)
                    vals[None, j].store(y)
                    total.store(total.load() + y.to(c.Float32))
            # Four lanes hold a time sample. Reduce the matching channels across samples.
            for offset in c.range_constexpr(3):
                if c.const_expr(4 << offset < steps * 4):
                    for i in c.range_constexpr(8):
                        total[i] += cute.arch.shuffle_sync_bfly(total[i], 4 << offset)
            count = c.Float32(window if c.const_expr(full_windows) else min(window, t - start))
            mean = (total.load() * cute.arch.rcp_approx(count) * iscale).to(c.Float16)
            if tid % lanes < 4:
                win = batch * cute.ceil_div(t, window) * groups + idx
                write(means, win * 4 + tid % 4, mean)
            for j in c.range_constexpr(stripes):
                row = start + tid % lanes // 4 + j * steps
                delta = vals[None, j].load().to(c.Float32) * iscale - mean.to(c.Float32)
                peak = cute.math.abs(delta).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
                peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
                sf = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
                gain = ((254 - sf) << 23).bitcast(c.Float32)
                if c.const_expr(full_windows) or row < t:
                    write(q, (batch * t + row) * (channels // 8) + col, delta * gain)
                    if tid % 4 == 0:
                        scales[(batch * groups + idx % groups) * t + row] = c.Uint8(sf)

    @cute.jit
    def launch(
        x: cute.Tensor,
        alpha: cute.Tensor,
        smooth: cute.Tensor,
        q: cute.Tensor,
        scales: cute.Tensor,
        means: cute.Tensor,
        t: c.Int32,
        batch: c.Int32,
        stream,
    ):
        kernel(x, alpha, smooth, q, scales, means, t).launch(
            grid=[cute.ceil_div(cute.ceil_div(t, window) * groups, windows), batch, 1],
            block=[warps * 32, 1, 1],
            stream=stream,
        )

    return launch


@cache
def compile_pack(device, channels, warps, full_windows=False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build(channels, warps, full_windows),
            fake(c.Float16),
            fake(c.Float16),
            fake(c.Float16),
            fake(c.Float8E4M3FN),
            fake(c.Uint8),
            fake(c.Float16),
            c.Int32(0),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def pack(x, alpha, smooth, q, scales, means, warps):
    batch, t, channels = x.shape
    # DACVAE upsampling produces whole windows. Keep just the warp-level
    # guard on that path so all stripes can load before the first Snake.
    compile_pack(x.device, channels, warps, t % WINDOW[channels] == 0)(
        x.view(-1),
        alpha.view(-1),
        smooth.view(-1),
        q.view(-1),
        scales.view(-1),
        means.view(-1),
        t,
        batch,
    )
