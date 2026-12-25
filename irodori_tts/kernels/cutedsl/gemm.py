# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


"""Dense and fused projections with the CUTLASS tensorop_gemm.py cp.async pipeline."""

from functools import cache

import cutlass as c
from cutlass import cute
from cutlass.cute.nvgpu import cpasync, warp

from . import element_type


@cache
def compile_gemm(device, dtype, fp16_accum, n, k, tile, group=1, *, shared_store=None, qkvg=False):
    """Compile on the active device with a shared-memory epilogue or direct SwiGLU stores."""
    glu = shared_store is None
    dt = element_type(dtype)
    acc_type = dt if fp16_accum else c.Float32
    bm, bn, bk, stages, wm, wn = tile
    lanes = bk // 8
    inner = bk // 16
    nthreads = 32 * wm * wn
    stride = nthreads // lanes
    pm = (bm + stride - 1) // stride * stride
    pn = (bn + stride - 1) // stride * stride
    k_tiles = (k + bk - 1) // bk
    pad = k_tiles * bk - k
    if not glu:
        assert bm * bn <= (pm + pn) * bk * stages
        assert bm * bn % (8 * nthreads) == 0 and bn % 32 == 0
    assert k_tiles >= stages and pad in (0, 32)

    @cute.jit
    def load_tile(src, dst, copy, idx, limit, tid, width: c.Constexpr):
        thread = copy.get_slice(tid)
        g = thread.partition_S(src)
        s = thread.partition_D(dst)
        pred = cute.make_rmem_tensor((1, (width + stride - 1) // stride, 1), c.Boolean)
        for r in c.range_constexpr((width + stride - 1) // stride):
            pred[0, r, 0] = (idx * width + r * stride + tid // lanes < limit) & (
                r * stride + tid // lanes < width
            )
        return g, s, pred

    @cute.jit
    def store_swiglu(thr, acc, y, i, j, m, tid):
        # The accumulator owns two adjacent columns from each half of a gate/up pair.
        xy = thr.partition_C(cute.make_identity_tensor((bm, bn)))
        for u in c.range_constexpr(bm // (16 * wm)):
            for v in c.range_constexpr(2):
                row = i * bm + xy[2 * v, u, 0][0]
                if row < m:
                    for q in c.range_constexpr(bn // (16 * wn)):
                        col = j * (bn // 2) + xy[2 * v, u, 2 * q][1] // 16 * 8 + tid % 4 * 2
                        pair = cute.make_rmem_tensor((2,), dt)
                        for e in c.range_constexpr(2):
                            x = dt(acc[2 * v + e, u, 2 * q]).to(c.Float32)
                            w = dt(acc[2 * v + e, u, 2 * q + 1])
                            sig = cute.arch.rcp_approx(1.0 + cute.math.exp(-x, fastmath=True))
                            pair[e] = dt(x * sig) * w
                        if col < 3680:
                            cute.autovec_copy(
                                pair, cute.local_tile(y, (2,), (row * 1840 + col // 2,))
                            )

    @cute.kernel
    def kernel(x: cute.Tensor, w: cute.Tensor, y, mma: cute.TiledMma, copy: cute.TiledCopy):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        i, j = (bx // group, by * group + bx % group)
        if j * bn < n:
            a = cute.local_tile(cute.domain_offset((i * bm, -pad), x), (pm, bk), (0, None))
            if c.const_expr(glu):
                # Place corresponding gate and up vectors in adjacent eight-column groups.
                b_layout = cute.make_layout(
                    ((8, 2, bn // 16), bk, k_tiles),
                    stride=((k, (n // 2) * k, 8 * k), 1, bk),
                )
                b = cute.make_tensor((w.iterator + j * (bn // 2) * k).align(16), b_layout)
            else:
                b = cute.local_tile(cute.domain_offset((j * bn, -pad), w), (pn, bk), (0, None))
            smem = c.memory.SmemAllocator()
            swizzle = cute.make_swizzle(3 if bk == 64 else 2, 4, 3)
            # Both operand buffers become a single output tile in the epilogue.
            raw = smem.allocate_tensor(
                dt, cute.make_layout(((pm + pn) * bk * stages,)), byte_alignment=16
            ).iterator
            sa = cute.make_tensor(
                cute.recast_ptr(raw, swizzle),
                cute.make_layout((pm, bk, stages), stride=(bk, 1, pm * bk)),
            )
            sb = cute.make_tensor(
                cute.recast_ptr((raw + pm * bk * stages).align(16), swizzle),
                cute.make_layout((pn, bk, stages), stride=(bk, 1, pn * bk)),
            )
            ga, da, pred_a = load_tile(a, sa, copy, i, x.shape[0], tid, bm)
            gb, db, pred_b = load_tile(b, sb, copy, j, n, tid, bn)
            # Mask a partial K tile once in the prologue, keeping every loop copy uniform.
            if c.const_expr(pad):
                pa0 = cute.make_rmem_tensor_like(pred_a)
                pb0 = cute.make_rmem_tensor_like(pred_b)
                for idx in c.range_constexpr(cute.size(pred_a)):
                    pa0[idx] = pred_a[idx] & (tid % lanes >= pad // 8)
                for idx in c.range_constexpr(cute.size(pred_b)):
                    pb0[idx] = pred_b[idx] & (tid % lanes >= pad // 8)
                cute.copy(copy, ga[None, None, None, 0], da[None, None, None, 0], pred=pa0)
                cute.copy(copy, gb[None, None, None, 0], db[None, None, None, 0], pred=pb0)
                cute.arch.cp_async_commit_group()
            for t in c.range_constexpr(1 if pad else 0, stages - 1):
                cute.copy(copy, ga[None, None, None, t], da[None, None, None, t], pred=pred_a)
                cute.copy(copy, gb[None, None, None, t], db[None, None, None, t], pred=pred_b)
                cute.arch.cp_async_commit_group()

            sa = cute.make_tensor(
                sa.iterator, cute.make_layout((bm, bk, stages), stride=(bk, 1, pm * bk))
            )
            sb = cute.make_tensor(
                sb.iterator, cute.make_layout((bn, bk, stages), stride=(bk, 1, pn * bk))
            )
            thr = mma.get_slice(tid)
            acc = cute.make_rmem_tensor(thr.partition_shape_C((bm, bn)), acc_type)
            if c.const_expr(glu):
                acc.fill(0.0)
            else:
                # A whole-vector fill can split packed FP16 accumulators across loop iterations.
                for z in c.range_constexpr(cute.size(acc)):
                    acc[z] = dt(0.0)
            ra = mma.make_fragment_A(thr.partition_A(sa)[None, None, None, 0])
            rb = mma.make_fragment_B(thr.partition_B(sb)[None, None, None, 0])
            ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), dt)
            ca = cute.make_tiled_copy_A(ld, mma)
            cb = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 2 if bn % (16 * wn) else 4), dt),
                mma,
            )
            ta, tb = ca.get_slice(tid), cb.get_slice(tid)
            la, lb = ta.partition_S(sa), tb.partition_S(sb)
            va, vb = ta.retile(ra), tb.retile(rb)

            cute.arch.cp_async_wait_group(stages - 2)
            cute.arch.sync_threads()
            cute.copy(ca, la[None, None, 0, 0], va[None, None, 0])
            cute.copy(cb, lb[None, None, 0, 0], vb[None, None, 0])
            read, write = c.Int32(0), c.Int32(stages - 1)
            for t in c.range(k_tiles, unroll=1):
                cute.copy(ca, la[None, None, 1, read], va[None, None, 1])
                cute.copy(cb, lb[None, None, 1, read], vb[None, None, 1])
                nxt = t + stages - 1
                if nxt < k_tiles:
                    cute.copy(
                        copy, ga[None, None, None, nxt], da[None, None, None, write], pred=pred_a
                    )
                    cute.copy(
                        copy, gb[None, None, None, nxt], db[None, None, None, write], pred=pred_b
                    )
                cute.arch.cp_async_commit_group()
                for u in c.range_constexpr(inner - 2):
                    cute.gemm(mma, acc, ra[None, None, u], rb[None, None, u], acc)
                    cute.copy(ca, la[None, None, u + 2, read], va[None, None, u + 2])
                    cute.copy(cb, lb[None, None, u + 2, read], vb[None, None, u + 2])
                write = read
                read += 1
                if read == stages:
                    read = 0
                cute.gemm(mma, acc, ra[None, None, inner - 2], rb[None, None, inner - 2], acc)
                cute.arch.cp_async_wait_group(stages - 2)
                cute.arch.sync_threads()
                cute.copy(ca, la[None, None, 0, read], va[None, None, 0])
                cute.copy(cb, lb[None, None, 0, read], vb[None, None, 0])
                cute.gemm(mma, acc, ra[None, None, inner - 1], rb[None, None, inner - 1], acc)
            cute.arch.cp_async_wait_group(0)
            if c.const_expr(glu):
                store_swiglu(thr, acc, y, i, j, x.shape[0], tid)
            else:
                shared_store(
                    mma,
                    acc,
                    raw,
                    y,
                    i,
                    j,
                    x.shape[0],
                    tid,
                    bm,
                    bn,
                    wn,
                    nthreads,
                    n,
                    trans=False,
                    qkvg=qkvg,
                )

    @cute.jit
    def launch(x: cute.Tensor, w: cute.Tensor, y, stream):
        copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                dt,
                num_bits_per_copy=128,
            ),
            cute.make_layout((stride, lanes), stride=(lanes, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(dt, acc_type, (16, 8, 16)),
            (wm, wn, 1),
            permutation_mnk=(
                16 * wm,
                cute.make_layout((8, wn, 2), stride=(1, 16, 8))
                if glu
                else (8 if bn % (16 * wn) else 16) * wn,
                16,
            ),
        )
        kernel(x, w, y, mma, copy).launch(
            grid=[cute.ceil_div(x.shape[0], bm) * group, cute.ceil_div(n, bn * group), 1],
            block=[nthreads, 1, 1],
            stream=stream,
        )

    def fake(rows):
        return cute.runtime.make_fake_compact_tensor(
            dt, (rows, k), stride_order=(1, 0), assumed_align=16
        )

    def vector(dtype):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int(),), assumed_align=16 if dtype != c.Int64 else 8
        )

    output = vector(dt)
    if qkvg:
        output = (
            *[vector(dt) for _ in range(6)],
            vector(c.Int64),
            c.Int32(1),
            c.Int32(1),
            c.Float32(1.0e-6),
        )

    return cute.compile(
        launch,
        fake(cute.sym_int()),
        fake(n),
        output,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --divmod-semantics=legacy",
    )


def swiglu(x, weight, tile, *, fp16_accum, n_first=False):
    bm, bn, stages, group = tile
    if n_first:
        group = (7360 + bn - 1) // bn
    config = (bm, bn, 32, stages, 2, 2)
    y = x.new_empty(*x.shape[:-1], 3680)
    compile_gemm(x.device, x.dtype, fp16_accum, 7360, 1280, config, group)(
        x.view(-1, 1280), weight, y.view(-1)
    )
    return y
