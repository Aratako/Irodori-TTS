"""Fused SwiGLU, channel smoothing and MXFP8 packing for v5 Small."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from ..fusions import fake, read, reciprocal, write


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
            peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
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
    from ...triton.sm12x.mxfp8 import _mx_buffers

    assert x.shape[-1] == 7360 and smooth.shape == (3680,)
    y, s = _mx_buffers(x, 3680)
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
            peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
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


# One warp rotates a 16x32 tile. Four lanes hold each row, so the
# FP16 rotation and the MXFP8 reduction share the same register layout.
@cute.jit
def rotated_epilogue(sC, out, params, minor, major, tidx):
    mma = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(c.Float16, c.Float32, (16, 8, 16)))
    rot = cute.make_tensor(cute.recast_ptr(params[0], dtype=c.Uint32), cute.make_layout(115 * 512))
    scales = cute.make_tensor(
        params[1], cute.make_layout(cute.ceil_div(out.shape[0], 128) * (29 * 512))
    )
    y = cute.make_tensor(
        cute.recast_ptr(out.iterator, dtype=c.Uint16), cute.make_layout(out.shape[0] * 1840)
    )
    warp = tidx // 32
    lane = tidx % 32
    rowgrp = lane // 4
    quad_lane = lane % 4
    groups = 128 // 64
    tiles = 128 // 16 * groups
    for u in c.range_constexpr(tiles // 8):
        tile = warp + u * 8
        g = major * groups + tile % groups
        r = tile // groups * 16 + rowgrp
        if g < 115:
            acc = cute.make_rmem_tensor((4, 4), c.Float32)
            acc.fill(0.0)
            for p in c.range_constexpr(2):
                left = cute.make_rmem_tensor((8,), c.Float16)
                right = cute.make_rmem_tensor((8,), c.Float16)
                for a in c.range_constexpr(4):
                    row = r + a % 2 * 8
                    off = tile % groups * 64 + p * 16 + a // 2 * 8 + 2 * quad_lane
                    for i in c.range_constexpr(2):
                        left[a * 2 + i] = sC[row, off + i, 0]
                        right[a * 2 + i] = sC[row, off + 32 + i, 0]
                f = left.load().to(c.Float32)
                h = (
                    f
                    * reciprocal(1.0 + cute.math.exp2(-1.4426950408889634 * f, fastmath=True))
                    * right.load().to(c.Float32)
                )
                left.store(h.to(c.Float16))
                for j in c.range_constexpr(4):
                    b = cute.make_rmem_tensor((2,), c.Uint32)
                    for i in c.range_constexpr(2):
                        b[i] = rot[(g * 32 + j * 8 + rowgrp) * 16 + p * 8 + i * 4 + quad_lane]
                    dst = cute.make_tensor(acc[None, j].iterator, cute.make_layout((4, 1, 1)))
                    lhs = cute.make_tensor(left.iterator, cute.make_layout((8, 1, 1)))
                    rhs = cute.make_tensor(
                        cute.recast_tensor(b, c.Float16).iterator, cute.make_layout((4, 1, 1))
                    )
                    cute.gemm(mma, dst, lhs, rhs, dst)
            for a in c.range_constexpr(2):
                row = minor * 128 + r + a * 8
                f = cute.make_rmem_tensor((8,), c.Float32)
                for j in c.range_constexpr(4):
                    for i in c.range_constexpr(2):
                        f[2 * j + i] = c.Float32(c.Float16(acc[2 * a + i, j]))
                peak = cute.math.abs(f.load()).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
                peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
                sf = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
                inv = ((254 - sf) << 23).bitcast(c.Float32)
                codes = cute.make_rmem_tensor((8,), c.Float8E4M3FN)
                codes.store((f.load() * inv).to(c.Float8E4M3FN))
                if row < out.shape[0]:
                    for j in c.range_constexpr(4):
                        y[(row * 115 + g) * 16 + quad_lane + j * 4] = cute.recast_tensor(
                            codes, c.Uint16
                        )[j]
                    if quad_lane == 0:
                        slot = (
                            (row // 128 * 29 + g // 4) * 512
                            + row % 32 * 16
                            + row % 128 // 32 * 4
                            + g % 4
                        )
                        scales[slot] = c.Uint8(sf)
                        if g == 114:
                            scales[slot + 1] = c.Uint8(127)
