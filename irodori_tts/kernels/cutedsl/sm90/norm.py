"""Hopper normalization kernels for the v5 Small packed velocity graph."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.memory import SmemAllocator

from .. import element_type
from ..fusions import fake, read, write


@cute.jit
def _squares(x):
    # Preserve the pairwise reduction tree within each 128-bit load.
    s = x * x
    lo = (s[0] + s[1]) + (s[2] + s[3])
    hi = (s[4] + s[5]) + (s[6] + s[7])
    return lo + hi


@cache
def _compile_rms(device, dtype, num_warps, residual, gated, shifted):
    dt = element_type(dtype)
    threads = num_warps * 32
    chunks = (160 + threads - 1) // threads

    @cute.kernel
    def kernel(
        x: cute.Tensor,
        shift: cute.Tensor,
        scale: cute.Tensor,
        update: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        eps: c.Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        regs = cute.make_rmem_tensor((8, chunks), dt)
        gains = cute.make_rmem_tensor((8, chunks), dt)
        shifts = cute.make_rmem_tensor((8, chunks), dt)
        total = c.Float32(0.0)
        for i in c.range_constexpr(chunks):
            col = tid + i * threads
            if col < 160:
                idx = row * 160 + col
                # Fetch the modulation before the row-reduction barrier.
                gains[None, i].store(read(scale, col))
                if c.const_expr(shifted):
                    shifts[None, i].store(read(shift, col))
                a = read(x, idx)
                if c.const_expr(residual):
                    u = read(update, idx)
                    if c.const_expr(gated):
                        u = u * read(gate, col)
                    a = a + u
                    write(x, idx, a)
                regs[None, i].store(a)
                total += _squares(a.to(c.Float32))

        partials = SmemAllocator().allocate_tensor(c.Float32, num_warps, byte_alignment=4)
        total = cute.arch.warp_reduction_sum(total)
        if tid % 32 == 0:
            partials[tid // 32] = total
        cute.arch.barrier()
        # Five warps cover 1280 values with one 128-bit load per lane.
        # Fold warp 4 into warp 0 first to preserve the padded butterfly order.
        even, odd = partials[0], partials[1]
        if c.const_expr(num_warps >= 5):
            even += partials[4]
        if c.const_expr(num_warps >= 4):
            even += partials[2]
            odd += partials[3]
        total = even + odd
        mean = cute.math.mul(total, 1.0 / 1280, rounding=cute.RoundingMode.NEAREST_EVEN)
        inv = cute.math.rsqrt(mean + eps, fastmath=True)

        for i in c.range_constexpr(chunks):
            col = tid + i * threads
            if col < 160:
                gain = (gains[None, i].load() + dt(1.0)).to(c.Float32)
                z = regs[None, i].load().to(c.Float32) * inv
                # Keep the product separate from the shift, not contracted to FMA.
                product = cute.make_rmem_tensor((8,), c.Float32)
                for j in c.range_constexpr(8):
                    product[j] = cute.math.mul(
                        z[j], gain[j], rounding=cute.RoundingMode.NEAREST_EVEN
                    )
                y = product.load()
                if c.const_expr(shifted):
                    y = y + shifts[None, i].load().to(c.Float32)
                write(out, row * 160 + col, y)

    @cute.jit
    def launch(
        x: cute.Tensor,
        shift: cute.Tensor,
        scale: cute.Tensor,
        update: cute.Tensor,
        gate: cute.Tensor,
        out: cute.Tensor,
        eps: c.Float32,
        stream,
    ):
        kernel(x, shift, scale, update, gate, out, eps).launch(
            grid=[x.shape[0] // 1280, 1, 1], block=[threads, 1, 1], stream=stream
        )

    options = "--enable-tvm-ffi"
    if gated:
        # Keep packed gate multiplication and residual addition separately rounded.
        options += " --ptxas-options=--fmad=false"
    with torch.cuda.device(device):
        return cute.compile(
            launch,
            *[fake(dt) for _ in range(6)],
            c.Float32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=options,
        )


def modulated_rms(x, shift, scale, eps, update=None, gate=None, *, num_warps=4):
    """Commit a pending update to x and return the separately modulated 1280-wide rows."""
    out = torch.empty_like(x)
    _compile_rms(
        x.device, x.dtype, num_warps, update is not None, gate is not None, shift is not None
    )(
        x.view(-1),
        (scale if shift is None else shift).view(-1),
        scale.view(-1),
        (x if update is None else update).view(-1),
        (scale if gate is None else gate).view(-1),
        out.view(-1),
        eps,
    )
    return out


@cute.jit
def _normalize(x, w, eps):
    a = x.to(c.Float32)
    total = cute.arch.warp_reduction_sum(_squares(a), threads_in_group=8)
    inv = cute.math.rsqrt(total * (1.0 / 64) + eps, fastmath=True)
    # The packed projection rounds to the activation dtype before rotation.
    return (a * inv * w.to(c.Float32)).to(x.dtype).to(c.Float32)


@cute.jit
def _rotate(a, cs, sn):
    out = cute.make_rmem_tensor((8,), c.Float32)
    for j in c.range_constexpr(4):
        even, odd = a[2 * j], a[2 * j + 1]
        out[2 * j] = cute.math.fma(even, cs[j], -odd * sn[j])
        out[2 * j + 1] = cute.math.fma(odd, cs[j], even * sn[j])
    return out.load()


@cache
def _compile_rope(device, dtype):
    dt = element_type(dtype)

    @cute.kernel
    def kernel(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        keys: cute.Tensor,
        values: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        eps: c.Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        col, _, _ = cute.arch.thread_idx()
        dst = row * 160 + col
        a = _normalize(read(q[row, None], col), read(wq, col), eps)
        b = _normalize(read(k[row, None], col), read(wk, col), eps)
        write(values, dst, read(v[row, None], col))
        if col < 80:
            # Only the first ten heads rotate; Q and K share one set of factors.
            angle = row * 8 + col % 8
            cs = cute.make_rmem_tensor((4,), c.Float32)
            sn = cute.make_rmem_tensor((4,), c.Float32)
            cute.autovec_copy(cute.local_tile(cos, (4,), (angle,)), cs)
            cute.autovec_copy(cute.local_tile(sin, (4,), (angle,)), sn)
            a = _rotate(a, cs, sn)
            b = _rotate(b, cs, sn)
        write(q[row, None], col, a)
        write(keys, dst, b)

    @cute.jit
    def launch(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        keys: cute.Tensor,
        values: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        cos: cute.Tensor,
        sin: cute.Tensor,
        eps: c.Float32,
        stream,
    ):
        kernel(q, k, v, keys, values, wq, wk, cos, sin, eps).launch(
            grid=[q.shape[0], 1, 1], block=[160, 1, 1], stream=stream
        )

    def projection():
        return cute.runtime.make_fake_tensor(
            dt, (cute.sym_int32(), 1280), stride=(cute.sym_int32(8), 1), assumed_align=16
        )

    with torch.cuda.device(device):
        return cute.compile(
            launch,
            *[projection() for _ in range(3)],
            *[fake(dt) for _ in range(4)],
            fake(c.Float32),
            fake(c.Float32),
            c.Float32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def norm_rope(q, k, attention, cos, sin, v, keys, values):
    """Normalize 20x64 Q in place and populate only the frame prefix of the KV pages."""
    _compile_rope(q.device, q.dtype)(
        q.view(-1, 1280),
        k.view(-1, 1280),
        v.view(-1, 1280),
        keys.view(-1),
        values.view(-1),
        attention.q_norm.weight.view(-1),
        attention.k_norm.weight.view(-1),
        cos.view(-1),
        sin.view(-1),
        attention.q_norm.eps,
    )
