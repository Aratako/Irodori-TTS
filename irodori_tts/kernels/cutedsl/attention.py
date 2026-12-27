"""Warp-level gated attention over packed frames with paged context."""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass.memory import SmemAllocator

from . import element_type


def build(warps, n, dtype, major, fp16_accum, gate_width, kv_bits):
    kv_index = c.Int64 if kv_bits == 64 else c.Int32
    gate_stride = gate_width // 8
    accumulator = dtype if fp16_accum and dtype == c.Float16 else c.Float32

    # Both 32- and 64-key tiles fit in 16 KiB for K/V. The wider tile
    # overlaps each copy with the product that consumes the other operand.
    stagger = n == 64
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
        bid, pid, _ = cute.arch.block_idx()
        batch = pid // 20
        head = pid % 20
        target = cu[batch]
        t = cu[batch + 1] - target
        length = counts[batch]
        page_base = batch * width
        lane = tid % 32
        warp = tid // 32
        pair = (lane % 4) * 2
        base = (bid * warps + warp) * 16
        if bid * warps * 16 < t:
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
            mx.fill(-1.0e30)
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
            if c.const_expr(stagger):
                prefetch(k, sk, tid, target, head, t, pages, page_base, length, 0)
            else:
                prefetch(k, sk, tid, target, head, t, pages, page_base, length, 0, v, sv)
            for j in c.range_constexpr(4):
                r = j * 4 + lane // 8
                row = base + r
                frag = cute.make_rmem_tensor((8,), dtype)
                frag.fill(0.0)
                if row < t:
                    i = (target + row) * 160 + head * 8 + lane % 8
                    cute.autovec_copy(cute.local_tile(q, (8,), (i,)), frag)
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
            # Only the final partial tile needs a per-score mask.
            for part in c.range_constexpr(2):
                masked = part == 1
                lo = length // n if c.const_expr(masked) else 0
                hi = cute.ceil_div(length, n) if c.const_expr(masked) else length // n
                for block in range(lo, hi):
                    start = block * n
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if c.const_expr(stagger):
                        dk, dv = ks, vs
                        prefetch(v, sv, tid, target, head, t, pages, page_base, length, start)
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
                                t,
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
                        if start + n < length:
                            prefetch(
                                k, sk, tid, target, head, t, pages, page_base, length, start + n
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
                        rescale = cute.math.exp2(
                            (mx[r] - best) * 0.18033688011112042, fastmath=True
                        )
                        mx[r] = best
                        sums = cute.make_rmem_tensor((n // 4,), c.Float32)
                        for j in c.range_constexpr(n // 8):
                            for i in c.range_constexpr(2):
                                p = cute.math.exp2(
                                    values[j * 2 + i] * 0.18033688011112042
                                    - best * 0.18033688011112042,
                                    fastmath=True,
                                )
                                probs[i + r * 2 + (j % 2) * 4, 0, j // 2] = dtype(p)
                                sums[j * 2 + i] = p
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
                total = cute.arch.warp_reduction_sum(denom[r], threads_in_group=4)
                inv = cute.arch.rcp_approx(cute.arch.fmax(total, 1.0))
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
                    dst = (target + row) * 160 + head * 8 + lane % 8
                    src = (target + row) * gate_stride + (gate_stride - 160) + head * 8 + lane % 8
                    off = warp * 128 + r * 8 + ((lane % 8) ^ (r % 8))
                    vec_out = cute.make_rmem_tensor((8,), dtype)
                    gate_vec = cute.make_rmem_tensor((8,), dtype)
                    cute.autovec_copy(cute.local_tile(scratch, (8,), (off,)), vec_out)
                    cute.autovec_copy(cute.local_tile(gate, (8,), (src,)), gate_vec)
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
            grid=[cute.ceil_div(t, 16 * warps), b * 20, 1], block=[warps * 32, 1, 1], stream=stream
        )

    return launch


@cache
def compiled(device, torch_dtype, warps, n, fp16_accum, gate_width, kv_bits):
    dtype = element_type(torch_dtype)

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
                gate_width,
                kv_bits,
            ),
            fake(),
            fake(bits=kv_bits),
            fake(bits=kv_bits),
            fake(c.Int32, align=4),
            fake(c.Int32, align=4),
            fake(c.Int32, align=4),
            fake(),
            fake(),
            c.Int32(0),
            c.Int32(0),
            c.Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def paged(q, layout, layer, x, y, *, n=32, fp16_accum=True):
    k, v = layout.keys, layout.values
    kv_bits = 64 if max(k.numel(), v.numel()) >= 2**31 else 32
    compiled(x.device, x.dtype, 4, n, fp16_accum, x.size(-1), kv_bits)(
        q.view(-1),
        k.view(-1),
        v.view(-1),
        layout.pages[layer].view(-1),
        layout.counts,
        layout.cu_q,
        x.view(-1),
        y.view(-1),
        len(layout.counts),
        layout.max_q,
        layout.pages.size(-1),
    )
    return y
