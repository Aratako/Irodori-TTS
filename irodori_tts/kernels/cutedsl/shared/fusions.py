"""Vectorized FP16 and BF16 DiT and DACVAE kernels for v5 Small using the current CUDA stream."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from ...workspace import empty_activation
from .. import element_type


@cute.jit
def read(x, index):
    reg = cute.make_rmem_tensor((8,), x.element_type)
    cute.autovec_copy(cute.local_tile(x, (8,), (index,)), reg)
    return reg.load()


@cute.jit
def write(y, index, value):
    reg = cute.make_rmem_tensor((8,), y.element_type)
    reg.store(value.to(y.element_type))
    cute.autovec_copy(reg, cute.local_tile(y, (8,), (index,)))


@cute.jit
def reciprocal(v):
    tmp = cute.make_rmem_tensor((8,), c.Float32)
    tmp.store(v)
    for j in c.range_constexpr(8):
        tmp[j] = cute.arch.rcp_approx(tmp[j])
    return tmp.load()


def fake(dtype, align=16, *, bits=32):
    return cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(bits),), assumed_align=align)


@cute.jit
def _rotate(a, cs, sn):
    out = cute.make_rmem_tensor((8,), c.Float32)
    for j in c.range_constexpr(4):
        even, odd = a[2 * j], a[2 * j + 1]
        out[2 * j] = cute.math.fma(even, cs[j], -odd * sn[j])
        out[2 * j + 1] = cute.math.fma(odd, cs[j], even * sn[j])
    return out.load()


def build_qk(threads):
    @cute.kernel
    def kernel(
        x: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        positions: cute.Tensor,
        rows: c.Int32,
        eps: c.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * threads + tid
        row = idx // 160
        col = idx % 160
        if row < rows:
            pos = c.Float32(c.Int32(positions[row]))
            src = row * 640 + col
            a = read(x, src).to(c.Float32)
            h = read(x, src + 160).to(c.Float32)
            write(v, idx, read(x, src + 320))
            u = (a * a).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            z = (h * h).reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
            ai = cute.math.rsqrt(
                cute.arch.warp_reduction_sum(u, threads_in_group=8) / 64.0 + eps, fastmath=True
            )
            hi = cute.math.rsqrt(
                cute.arch.warp_reduction_sum(z, threads_in_group=8) / 64.0 + eps, fastmath=True
            )
            aa = cute.make_rmem_tensor((8,), c.Float32)
            hh = cute.make_rmem_tensor((8,), c.Float32)
            aa.store(a * ai * read(wq, col).to(c.Float32))
            hh.store(h * hi * read(wk, col).to(c.Float32))
            # Only the first ten of the twenty heads use RoPE.
            if col < 80:
                for j in c.range_constexpr(4):
                    angle = pos * cute.math.exp2(
                        -0.41524101186 * c.Float32(col % 8 * 4 + j), fastmath=True
                    )
                    cs = cute.math.cos(angle, fastmath=False)
                    sn = cute.math.sin(angle, fastmath=False)
                    ar = aa[j * 2]
                    av = aa[j * 2 + 1]
                    hr = hh[j * 2]
                    hv = hh[j * 2 + 1]
                    aa[j * 2] = ar * cs - av * sn
                    aa[j * 2 + 1] = ar * sn + av * cs
                    hh[j * 2] = hr * cs - hv * sn
                    hh[j * 2 + 1] = hr * sn + hv * cs
            write(q, idx, aa.load())
            write(k, idx, hh.load())

    @cute.jit
    def launch(
        x: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        q: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        positions: cute.Tensor,
        rows: c.Int32,
        eps: c.Float32,
        stream,
    ):
        kernel(x, k, v, q, wq, wk, positions, rows, eps).launch(
            grid=[cute.ceil_div(rows * 160, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_qk(device, dtype, threads):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_qk(threads),
            *[fake(element_type(dtype)) for _ in range(6)],
            fake(c.Int64, 8),
            c.Int32(0),
            c.Float32(0.0),
            stream,
            options="--enable-tvm-ffi",
        )


def qk(x, attn, positions, kv, threads=128):
    b, t, _ = x.shape
    k, v = kv
    q = x.new_empty(b, t, 20, 64)
    compile_qk(x.device, x.dtype, threads)(
        x.view(-1),
        k.view(-1),
        v.view(-1),
        q.view(-1),
        attn.q_norm.weight.view(-1),
        attn.k_norm.weight.view(-1),
        positions.contiguous().view(-1),
        b * t,
        attn.q_norm.eps,
    )
    return q, k


def build_snake(width, threads, biased, index_type):
    cols = width // 8

    @cute.kernel
    def kernel(
        x: cute.Tensor, alpha: cute.Tensor, bias: cute.Tensor, y: cute.Tensor, count: index_type
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = index_type(bid) * threads + tid
        if i < count:
            col = i % cols
            h = read(x, i)
            if c.const_expr(biased):
                h = h + read(bias, col)
            a = read(alpha, col).to(c.Float32)
            z = h.to(c.Float32)
            wave = cute.math.sin(z * a, fastmath=True)
            write(y, i, z + wave * wave * reciprocal(a + 1.0e-9))

    @cute.jit
    def launch(
        x: cute.Tensor,
        alpha: cute.Tensor,
        bias: cute.Tensor,
        y: cute.Tensor,
        count: index_type,
        stream,
    ):
        blocks = c.Int32((count + threads - 1) // threads)
        kernel(x, alpha, bias, y, count).launch(
            grid=[blocks, 1, 1], block=[threads, 1, 1], stream=stream
        )

    return launch


@cache
def compile_snake(device, dtype, width, threads, biased, bits):
    index_type = c.Int64 if bits == 64 else c.Int32
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build_snake(width, threads, biased, index_type),
            *[fake(element_type(dtype), bits=bits) for _ in range(4)],
            index_type(0),
            stream,
            options="--enable-tvm-ffi",
        )


def snake(x, alpha, bias=None, *, threads=64):
    y = empty_activation(x, *x.shape)
    bits = 32 if x.numel() < 2**31 else 64
    compile_snake(x.device, x.dtype, x.size(-1), threads, bias is not None, bits)(
        x.view(-1),
        alpha.view(-1),
        (alpha if bias is None else bias).view(-1),
        y.view(-1),
        x.numel() // 8,
    )
    return y
