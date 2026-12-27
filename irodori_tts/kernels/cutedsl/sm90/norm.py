"""Hopper packed query normalization and rotary KV cache updates."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch

from .. import element_type
from ..shared.fusions import _rotate, fake, read, write
from ..sm90_plus.norm import _normalize


@cache
def _compile_rope(device, dtype, stride_bits):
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
            dt,
            (cute.sym_int32(), 1280),
            stride=(cute.sym_int(stride_bits, divisibility=8), 1),
            assumed_align=16,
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


def _projection_rows(x, name):
    if x.shape[-1:] != (1280,) and x.shape[-2:] != (20, 64):
        raise ValueError(f"{name} must have 1280-wide rows or 20 heads of width 64")
    # Q is updated in place, so reshaping must never materialize a copy.
    x = x.view(-1, 1280)
    if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
        raise ValueError(f"{name} requires contiguous, 16-byte aligned rows")
    return x


def _prefix(x, size, name):
    if not x.is_contiguous() or x.data_ptr() % 16 or x.numel() < size:
        raise ValueError(f"{name} requires at least {size} contiguous, 16-byte aligned elements")
    flat = x.view(-1)
    return flat if flat.numel() == size else flat[:size]


def norm_rope(q, k, attention, cos, sin, v, keys, values):
    """Normalize 20x64 Q in place and populate only the frame prefix of the KV pages."""
    q = _projection_rows(q, "q")
    k = _projection_rows(k, "k")
    v = _projection_rows(v, "v")
    if not 0 < q.numel() < 2**31 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v require matching, nonempty rows with int32 element counts")
    if q.stride(0) < 1280:
        raise ValueError("in-place q rows must not overlap")
    span = len(q) * max(q.stride(0), k.stride(0), v.stride(0))
    bits = 64 if span >= 2**31 else 32
    _compile_rope(q.device, q.dtype, bits)(
        q,
        k,
        v,
        _prefix(keys, q.numel(), "keys"),
        _prefix(values, q.numel(), "values"),
        _prefix(attention.q_norm.weight, 1280, "q_norm.weight"),
        _prefix(attention.k_norm.weight, 1280, "k_norm.weight"),
        _prefix(cos, len(q) * 32, "cos"),
        _prefix(sin, len(q) * 32, "sin"),
        attention.q_norm.eps,
    )
