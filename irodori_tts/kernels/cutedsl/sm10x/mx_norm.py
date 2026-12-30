"""Five warps cover one 1280-wide AdaLN row, including the MX scale reductions."""

from functools import cache

import cutlass as c
import torch
from cutlass import cute
from cutlass.memory import SmemAllocator

from ...mx_layout import mx_buffers
from ..shared.fusions import fake, read, reciprocal, write
from ..sm90_plus.norm import _packed_squares


@cute.jit
def scale_index(row, col):
    # Four consecutive scale bytes encode 128 consecutive channels. The
    # inner tile interleaves four sets of 32 rows for block-scaled MMA.
    tile = row // 128 * 10 + col // 16
    return tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + col // 4 % 4


@cute.jit
def pack8(y, scales, row, col, v, valid=True):
    # Four consecutive lanes own one E8M0 scale and 32 E4M3 values.
    peak = cute.math.abs(v).reduce(cute.ReductionOp.MAX, c.Float32(4.48e-18), 0)
    peak = cute.arch.warp_reduction_max(peak, threads_in_group=4)
    # Ceil to a power of two after dividing by the E4M3 limit (448).
    exponent = ((peak.bitcast(c.Int32) + 0x1FFFFF) >> 23) - 8
    inv = ((254 - exponent) << 23).bitcast(c.Float32)
    if valid:
        write(y, row * 160 + col, v * inv)
    if valid & (col % 4 == 0):
        scales[scale_index(row, col)] = c.Uint8(exponent)


@cache
def _compile(device, residual):
    @cute.kernel
    def kernel(
        x: cute.Tensor,
        w: cute.Tensor,
        update: cute.Tensor,
        gate: cute.Tensor,
        smooth: cute.Tensor,
        y: cute.Tensor,
        scales: cute.Tensor,
        eps: c.Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        idx = row * 160 + tid
        a = read(x, idx)
        gain = read(w, tid + 160).to(c.Float32)
        shift = read(w, tid).to(c.Float32)
        smooth_inv = reciprocal(read(smooth, tid).to(c.Float32))
        if c.const_expr(residual):
            a = (
                a.to(c.Float32) + read(update, idx).to(c.Float32) * read(gate, tid).to(c.Float32)
            ).to(c.Float16)
            write(x, idx, a)
        u = a.to(c.Float32)
        even, odd = _packed_squares(u)
        total = cute.arch.warp_reduction_sum(even + odd)
        buf = SmemAllocator().allocate_tensor(c.Float32, 5, byte_alignment=4)
        if tid % 32 == 0:
            buf[tid // 32] = total
        cute.arch.barrier()
        total = ((buf[0] + buf[4]) + buf[2]) + (buf[1] + buf[3])
        inv = cute.math.rsqrt(total * (1.0 / 1280) + eps, fastmath=True)
        val = (u * inv * gain + shift).to(c.Float16).to(c.Float32)
        pack8(y, scales, row, tid, val * smooth_inv)

    @cute.jit
    def launch(
        x: cute.Tensor,
        w: cute.Tensor,
        update: cute.Tensor,
        gate: cute.Tensor,
        smooth: cute.Tensor,
        y: cute.Tensor,
        scales: cute.Tensor,
        eps: c.Float32,
        stream,
    ):
        kernel(x, w, update, gate, smooth, y, scales, eps).launch(
            grid=(x.shape[0] // 1280, 1, 1), block=(160, 1, 1), stream=stream
        )

    with torch.cuda.device(device):
        return cute.compile(
            launch,
            *[fake(c.Float16) for _ in range(5)],
            fake(c.Float8E4M3FN),
            fake(c.Uint8),
            c.Float32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def norm(residual, w, eps, update, gate, smooth):
    y, scales = mx_buffers(residual, 1280)
    _compile(residual.device, update is not None)(
        residual.view(-1),
        w.view(-1),
        (residual if update is None else update).view(-1),
        (w if gate is None else gate).view(-1),
        smooth,
        y.view(-1),
        scales,
        eps,
    )
    return y, scales.view(torch.float8_e8m0fnu), residual.shape
