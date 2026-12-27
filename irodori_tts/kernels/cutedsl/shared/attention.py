"""Warp-level gated attention over packed frames with paged context."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.memory import SmemAllocator

from .. import element_type
from .fusions import write

_SCALE = 0.18033688011112042  # log2(e) / sqrt(64)


@cute.jit
def _softmax_bias(scores, best):
    # A rounded bias in fma(score, scale, bias) can make even the maximum
    # overflow or underflow after exp2. Center first for high-gain heads.
    bias = -best * _SCALE
    if (bias >= 65536.0) | (bias <= -65536.0):
        scores.store(scores.load() - best)
        bias = c.Float32(0.0)
    return bias


@cute.jit
def _zero_head(y, start, stop, head, tid, threads: c.Constexpr, heads: c.Constexpr):
    zero = cute.make_rmem_tensor((8,), y.element_type)
    zero.fill(0.0)
    for row in c.range(start + tid // 8, stop, threads // 8):
        write(y, (c.Int64(row) * heads + head) * 8 + tid % 8, zero.load())


def build(warps, n, dtype, major, fp16_accum, kv_bits, sum128):
    kv_index = c.Int64 if kv_bits == 64 else c.Int32
    accumulator = dtype if fp16_accum and dtype == c.Float16 else c.Float32

    # Wide tiles overlap each copy with the product consuming the other operand.
    reverse = sum128 is not None
    stagger = n >= 64
    stages = 1 if stagger else 2

    @cute.jit
    def prefetch(k, sk, tid, target, head, t, pages, page_base, length, start, v=None, sv=None):
        op = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), dtype, num_bits_per_copy=128)
        for j in c.range_constexpr(n * 8 // (warps * 32)):
            vec = tid + j * warps * 32
            row = vec // 8
            col = (vec % 8) ^ (row % 8)
            # Full frame tiles are contiguous. Only the mixed and context
            # tiles need to gather page addresses.
            page = target + start + row
            if start + n > t:
                page = pages[page_base + min(start + row, length - 1)]
            src = kv_index(page) * 160 + head * 8 + vec % 8
            dst = (row * 8 + col) * 8
            cute.copy(
                op,
                cute.local_tile(k, (8,), (src,)),
                cute.make_tensor((sk.iterator + dst).align(16), cute.make_layout((8,))),
            )
            if c.const_expr(v is not None):
                cute.copy(
                    op,
                    cute.local_tile(v, (8,), (src,)),
                    cute.make_tensor((sv.iterator + dst).align(16), cute.make_layout((8,))),
                )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pages: cute.Tensor,
        counts: cute.Tensor,
        cu: cute.Tensor,
        gate: cute.Tensor,
        y: cute.Tensor,
        width: c.Int32,
        mma: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, head, batch = cute.arch.block_idx()
        target = cu[batch]
        t = cu[batch + 1] - target
        length = counts[batch]
        page_base = batch * width
        lane = tid % 32
        warp = tid // 32
        pair = (lane % 4) * 2
        base = (bid * warps + warp) * 16
        if length == 0:
            start = target + bid * warps * 16
            _zero_head(y, start, c.min(start + warps * 16, target + t), head, tid, warps * 32, 20)
        elif bid * warps * 16 < t:
            # Only complete frame prefixes can bypass the page table.
            prefix = t
            if length < t or target + t > k.shape[0] // 1280:
                prefix = 0
            thr = mma.get_slice(lane)
            qa = thr.make_fragment_A(thr.partition_shape_A((16, 64)))
            kb = thr.make_fragment_B(thr.partition_shape_B((n, 64)))
            vb = thr.make_fragment_B(thr.partition_shape_B((64, n)))
            scores = thr.make_fragment_C(thr.partition_shape_C((16, n)))
            probs = thr.make_fragment_A(thr.partition_shape_A((16, n)))
            pv = thr.make_fragment_C(thr.partition_shape_C((16, 64)))
            acc = cute.make_rmem_tensor_like(pv, c.Float32)
            acc.fill(0.0)
            mx = cute.make_rmem_tensor((2,), c.Float32)
            mx.fill(-c.Float32.inf)
            denom = cute.make_rmem_tensor((2,), c.Float32)
            denom.fill(0.0)
            shared = SmemAllocator()
            # Q and the output share one swizzled tile per warp.
            scratch = shared.allocate_tensor(
                dtype, cute.make_layout((warps * 1024,)), byte_alignment=128
            )
            layout = cute.make_layout((n, 64), stride=(64, 1))
            swizzle = cute.make_swizzle(3, 3, 3)
            sk = shared.allocate_tensor(
                dtype, cute.make_layout((stages * n, 64), stride=(64, 1)), byte_alignment=128
            )
            sv = shared.allocate_tensor(
                dtype, cute.make_layout((stages * n, 64), stride=(64, 1)), byte_alignment=128
            )
            ks = cute.make_tensor(sk.iterator, cute.make_composed_layout(swizzle, 0, layout))
            vs = cute.make_tensor(
                sv.iterator,
                cute.make_composed_layout(swizzle, 0, cute.make_layout((64, n), stride=(1, 64))),
            )
            kcopy = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), dtype), mma
            )
            vcopy = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), dtype), mma
            )
            kt = kcopy.get_slice(lane)
            vt = vcopy.get_slice(lane)
            kregs = kt.retile(kb)
            vregs = vt.retile(vb)
            first = (length - 1) // n * n if c.const_expr(reverse) else 0
            if c.const_expr(stagger):
                prefetch(k, sk, tid, target, head, prefix, pages, page_base, length, first)
            else:
                prefetch(k, sk, tid, target, head, prefix, pages, page_base, length, 0, v, sv)
            gates = cute.make_rmem_tensor((8, 4), dtype)
            col = head * 8 + lane % 8
            for j in c.range_constexpr(4):
                r = j * 4 + lane // 8
                row = base + r
                frag = cute.make_rmem_tensor((8,), dtype)
                frag.fill(0.0)
                if row < t:
                    index = (target + row, col)
                    cute.autovec_copy(cute.local_tile(q, (1, 8), index)[0, None], frag)
                    if c.const_expr(reverse):
                        cute.autovec_copy(
                            cute.local_tile(gate, (1, 8), index)[0, None], gates[None, j]
                        )
                dst = warp * 128 + r * 8 + ((lane % 8) ^ (r % 8))
                cute.autovec_copy(frag, cute.local_tile(scratch, (8,), (dst,)))
            cute.arch.sync_warp()
            qcopy = cute.make_tiled_copy_A(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), dtype), mma
            )
            qt = qcopy.get_slice(lane)
            qs = cute.make_tensor(
                (scratch.iterator + warp * 1024).align(128),
                cute.make_composed_layout(swizzle, 0, cute.make_layout((16, 64), stride=(64, 1))),
            )
            cute.copy(qcopy, qt.partition_S(qs), qt.retile(qa))
            # Peel off the tail so full tiles never predicate individual scores.
            for part in c.range_constexpr(2):
                masked = part == (0 if reverse else 1)
                if c.const_expr(reverse):
                    lo = part
                    hi = 1 if c.const_expr(masked) else cute.ceil_div(length, n)
                else:
                    lo = length // n if c.const_expr(masked) else 0
                    hi = cute.ceil_div(length, n) if c.const_expr(masked) else length // n
                for block in range(lo, hi):
                    start = first - block * n if c.const_expr(reverse) else block * n
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if c.const_expr(stagger):
                        dk, dv = ks, vs
                        prefetch(v, sv, tid, target, head, prefix, pages, page_base, length, start)
                    else:
                        offset = (block % 2) * n * 64
                        dk = cute.make_tensor((sk.iterator + offset).align(128), ks.layout)
                        dv = cute.make_tensor((sv.iterator + offset).align(128), vs.layout)
                        if start + n < length:
                            other = n * 64 - offset
                            next_k = cute.make_tensor((sk.iterator + other).align(128), layout)
                            next_v = cute.make_tensor((sv.iterator + other).align(128), layout)
                            prefetch(
                                k,
                                next_k,
                                tid,
                                target,
                                head,
                                prefix,
                                pages,
                                page_base,
                                length,
                                start + n,
                                v,
                                next_v,
                            )
                    cute.copy(kcopy, kt.partition_S(dk), kregs)
                    scores.fill(0.0)
                    cute.gemm(mma, scores, qa, kb, scores)
                    if c.const_expr(stagger):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        more = start > 0 if c.const_expr(reverse) else start + n < length
                        if more:
                            nxt = start - n if c.const_expr(reverse) else start + n
                            prefetch(
                                k, sk, tid, target, head, prefix, pages, page_base, length, nxt
                            )
                    for r in c.range_constexpr(2):
                        values = cute.make_rmem_tensor((n // 4,), c.Float32)
                        for j in c.range_constexpr(n // 8):
                            for i in c.range_constexpr(2):
                                score = c.Float32(scores[i + 2 * r, 0, j])
                                if c.const_expr(masked):
                                    score = (
                                        score
                                        if start + pair + j * 8 + i < length
                                        else -float("inf")
                                    )
                                values[j * 2 + i] = score
                        best = mx[r]
                        for j in c.range_constexpr(n // 8):
                            a, b = values[2 * j], values[2 * j + 1]
                            if c.const_expr(major >= 10):
                                best = cute.arch.fmax(best, a, b)
                            else:
                                best = cute.arch.fmax(best, cute.arch.fmax(a, b))
                        best = cute.arch.warp_reduction_max(best, threads_in_group=4)
                        gap = (mx[r] - best) * _SCALE
                        if c.const_expr(reverse and masked):
                            rescale = c.Float32(0.0)
                        elif c.const_expr(reverse):
                            # As in FA4, keep the old scale until probabilities
                            # would grow by more than 2**8 before conversion.
                            best = best if gap < -8.0 else mx[r]
                            rescale = (
                                cute.math.exp2(gap, fastmath=True) if gap < -8.0 else c.Float32(1.0)
                            )
                        else:
                            rescale = cute.math.exp2(gap, fastmath=True)
                        mx[r] = best
                        bias = _softmax_bias(values, best)
                        sums = cute.make_rmem_tensor((n // 4,), c.Float32)
                        for j in c.range_constexpr(n // 8):
                            for i in c.range_constexpr(2):
                                p = cute.math.exp2(values[j * 2 + i] * _SCALE + bias, fastmath=True)
                                probs[i + r * 2 + (j % 2) * 4, 0, j // 2] = dtype(p)
                                sums[j * 2 + i] = p
                        if c.const_expr(reverse):
                            denom[r] = sum128(sums, denom[r] * rescale, pair)
                        else:
                            partial = sums.load().reduce(cute.ReductionOp.ADD, c.Float32(0.0), 0)
                            denom[r] = denom[r] * rescale + partial
                        for j in c.range_constexpr(8):
                            for i in c.range_constexpr(2):
                                acc[i + 2 * r, 0, j] *= rescale
                    cute.copy(vcopy, vt.partition_S(dv), vregs)
                    if c.const_expr(accumulator == c.Float32):
                        cute.gemm(mma, acc, probs, vb, acc)
                    else:
                        pv.fill(0.0)
                        cute.gemm(mma, pv, probs, vb, pv)
                        acc.store(acc.load() + pv.load().to(c.Float32))
            out = cute.make_rmem_tensor_like(acc, dtype)
            for r in c.range_constexpr(2):
                total = denom[r]
                if c.const_expr(not reverse):
                    total = cute.arch.fmax(
                        cute.arch.warp_reduction_sum(total, threads_in_group=4), 1.0
                    )
                inv = cute.arch.rcp_approx(total)
                for j in c.range_constexpr(8):
                    for i in c.range_constexpr(2):
                        out[i + 2 * r, 0, j] = dtype(acc[i + 2 * r, 0, j] * inv)
            if c.const_expr(major >= 9):
                store = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), dtype)
            else:
                store = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=32
                )
            ocopy = cute.make_tiled_copy_C(store, mma)
            ot = ocopy.get_slice(lane)
            cute.copy(ocopy, ot.retile(out), ot.partition_D(qs))
            cute.arch.sync_warp()
            for j in c.range_constexpr(4):
                r = j * 4 + lane // 8
                row = base + r
                if row < t:
                    dst = (target + row) * 160 + col
                    off = warp * 128 + r * 8 + ((lane % 8) ^ (r % 8))
                    vec_out = cute.make_rmem_tensor((8,), dtype)
                    gate_vec = gates[None, j]
                    cute.autovec_copy(cute.local_tile(scratch, (8,), (off,)), vec_out)
                    if c.const_expr(not reverse):
                        src = cute.local_tile(gate, (1, 8), (target + row, col))
                        cute.autovec_copy(src[0, None], gate_vec)
                    for i in c.range_constexpr(8):
                        g = c.Float32(gate_vec[i])
                        vec_out[i] = vec_out[i] * dtype(
                            cute.arch.rcp_approx(1.0 + cute.math.exp(-g, fastmath=True))
                        )
                    cute.autovec_copy(vec_out, cute.local_tile(y, (8,), (dst,)))

    @cute.jit
    def launch(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pages: cute.Tensor,
        counts: cute.Tensor,
        cu: cute.Tensor,
        gate: cute.Tensor,
        y: cute.Tensor,
        b: c.Int32,
        t: c.Int32,
        width: c.Int32,
        stream,
    ):
        op = cute.nvgpu.warp.MmaF16BF16Op(dtype, accumulator, (16, 8, 16))
        mma = cute.make_tiled_mma(op)
        kernel(q, k, v, pages, counts, cu, gate, y, width, mma).launch(
            grid=[cute.ceil_div(t, 16 * warps), 20, b], block=[warps * 32, 1, 1], stream=stream
        )

    return launch


@cache
def compiled(device, torch_dtype, warps, n, fp16_accum, q_stride, gate_stride, kv_bits, sum128):
    dtype = element_type(torch_dtype)

    def rows(stride):
        return cute.runtime.make_fake_tensor(
            dtype, (cute.sym_int(), 1280), stride=(stride, 1), assumed_align=16
        )

    def fake(dtype=dtype, *, bits=32, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int(bits),), assumed_align=align
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            build(
                warps,
                n,
                dtype,
                torch.cuda.get_device_capability(device)[0],
                fp16_accum,
                kv_bits,
                sum128,
            ),
            rows(q_stride),
            fake(bits=kv_bits),
            fake(bits=kv_bits),
            fake(c.Int32, align=4),
            fake(c.Int32, align=4),
            fake(c.Int32, align=4),
            rows(gate_stride),
            fake(),
            c.Int32(0),
            c.Int32(0),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def paged(q, layout, layer, gate, y, *, n=32, fp16_accum=True, sum128=None):
    k, v = layout.keys, layout.values
    kv_bits = 64 if max(k.numel(), v.numel()) >= 2**31 else 32
    q, gate = q.view(-1, 1280), gate.view(-1, 1280)
    compiled(q.device, q.dtype, 4, n, fp16_accum, q.stride(0), gate.stride(0), kv_bits, sum128)(
        q,
        k.view(-1),
        v.view(-1),
        layout.pages[layer].view(-1),
        layout.counts,
        layout.cu_q,
        gate,
        y.view(-1),
        len(layout.counts),
        layout.max_q,
        layout.pages.size(-1),
    )
    return y
