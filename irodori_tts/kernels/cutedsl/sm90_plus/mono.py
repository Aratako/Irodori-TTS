"""Seven-tap DACVAE mono projection with optional Snake activation."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass import cute

from .. import element_type
from ..shared.fusions import read, reciprocal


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
