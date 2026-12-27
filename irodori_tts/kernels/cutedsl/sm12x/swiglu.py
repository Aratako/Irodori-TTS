"""Fused SwiGLU, channel smoothing and MXFP8 packing for v5 Small."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from ... import require_sm12x
from ...mx_layout import mx_buffers
from ..shared.fusions import fake, read, reciprocal, write


@cute.jit
def _quad_max(peak, tid):
    # A tail tile can leave only some four-lane scale groups active in the warp.
    mask = c.Int32(15) << (tid % 32 // 4 * 4)
    for offset in c.range_constexpr(2):
        other = cute.arch.shuffle_sync_bfly(peak, 2 >> offset, mask=mask)
        peak = cute.arch.fmax(peak, other)
    return peak


def build_pack(threads, paired):
    @cute.kernel
    def kernel(x: cute.Tensor, smooth: cute.Tensor, y: cute.Tensor, s: cute.Tensor, rows: c.Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * threads + tid
        # Four adjacent lanes own a 32-channel group. Each half of the
        # projection has 460 vectors, so groups never cross a row boundary.
        row = i // 460
        col = i % 460
        if row < rows:
            src = row * 920 + col
            if c.const_expr(paired):
                src += col // 4 * 4
            a = read(x, src).to(c.Float32)
            b = read(x, src + (4 if c.const_expr(paired) else 460)).to(c.Float32)
            h = (
                a
                * reciprocal(1.0 + cute.math.exp2(-1.4426950408889634 * a, fastmath=True))
                * b
                * reciprocal(read(smooth, col).to(c.Float32))
            )
            peak = cute.math.abs(h).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
            peak = _quad_max(peak, tid)
            # For positive normal peaks, ceil(log2(peak / 448)) changes
            # exponent just above 1.75 * 2**e. Add a carry for that range.
            sf = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
            inv = ((254 - sf) << 23).bitcast(c.Float32)
            write(y, i, h * inv)
            if tid % 4 == 0:
                g = col // 4
                tile = (row // 128) * 29 + g // 4
                slot = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + g % 4
                s[slot] = c.Uint8(sf)
                # TMA fills the final 32 channels with zero. Give them a finite scale.
                if g == 114:
                    s[slot + 1] = c.Uint8(127)

    @cute.jit
    def launch(
        x: cute.Tensor, smooth: cute.Tensor, y: cute.Tensor, s: cute.Tensor, rows: c.Int32, stream
    ):
        kernel(x, smooth, y, s, rows).launch(
            grid=[cute.ceil_div(rows * 460, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_pack(device, threads, paired=False):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_pack(threads, paired),
            fake(c.Float16),
            fake(c.Float16),
            fake(c.Float8E4M3FN),
            fake(c.Uint8),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def pack(x, smooth, threads, paired=False):
    require_sm12x(x.device)
    assert x.shape[-1] == 7360 and smooth.shape == (3680,)
    y, s = mx_buffers(x, 3680)
    compile_pack(x.device, threads, paired)(x.view(-1), smooth, y.view(-1), s, x.numel() // 7360)
    return y, s.view(torch.float8_e8m0fnu)


# The 128x128 tile contains two pairs of 32-column gate and up groups.
@cute.jit
def smoothed_epilogue(sC, out, params, minor, major, tidx):
    threads = 8 * 32
    per_row = 128 // 16
    sm = cute.make_tensor(params[0], cute.make_layout(3680))
    scales = cute.make_tensor(
        params[1], cute.make_layout(cute.ceil_div(out.shape[0], 128) * (29 * 512))
    )
    y = cute.make_tensor(
        cute.recast_ptr(out.iterator, dtype=c.Float8E4M3FN), cute.make_layout(out.shape[0] * 3680)
    )
    for i in c.range_constexpr(128 * per_row // threads):
        vec = tidx + i * threads
        r = vec // per_row
        j = vec % per_row
        row = minor * 128 + r
        col = major * per_row + j
        if row < out.shape[0] and col < 460:
            a = cute.make_rmem_tensor((8,), c.Float16)
            b = cute.make_rmem_tensor((8,), c.Float16)
            start = j // 4 * 8 + j % 4
            cute.autovec_copy(cute.local_tile(sC[None, None, 0], (1, 8), (r, start))[0, None], a)
            cute.autovec_copy(
                cute.local_tile(sC[None, None, 0], (1, 8), (r, start + 4))[0, None], b
            )
            f = a.load().to(c.Float32)
            h = (
                f
                * reciprocal(1.0 + cute.math.exp2(-1.4426950408889634 * f, fastmath=True))
                * b.load().to(c.Float32)
                * reciprocal(read(sm, col).to(c.Float32))
            )
            peak = cute.math.abs(h).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
            peak = _quad_max(peak, tidx)
            sf = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
            inv = ((254 - sf) << 23).bitcast(c.Float32)
            write(y, row * 460 + col, h * inv)
            if tidx % 4 == 0:
                g = col // 4
                slot = (
                    (row // 128 * 29 + g // 4) * 512 + row % 32 * 16 + row % 128 // 32 * 4 + g % 4
                )
                scales[slot] = c.Uint8(sf)
                if g == 114:
                    scales[slot + 1] = c.Uint8(127)
