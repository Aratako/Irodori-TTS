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


"""Gate/up projection with a SwiGLU epilogue for v5 Small.

The cp.async pipeline is adapted from CUTLASS CuTe DSL tensorop_gemm.py.
"""

from functools import cache

import cutlass as c
from cutlass import cute
from cutlass.cute.nvgpu import cpasync, warp

from . import element_type


@cache
def _compile(dtype, fp16_accum, tile):
    dt = element_type(dtype)
    acc_type = dt if fp16_accum else c.Float32
    bm, bn, stages, group = tile
    # Four warps load one vector of eight elements per thread and copy.
    bk = 32
    k_tiles = 1280 // bk

    @cute.jit
    def load_tile(src, dst, copy, idx, limit, tid, width: c.Constexpr):
        thread = copy.get_slice(tid)
        g = thread.partition_S(src)
        s = thread.partition_D(dst)
        pred = cute.make_rmem_tensor((1, width // 32, 1), c.Boolean)
        for r in c.range_constexpr(width // 32):
            pred[0, r, 0] = idx * width + r * 32 + tid // 4 < limit
        return g, s, pred

    @cute.jit
    def store(thr, acc, y, i, j, m, tid):
        # The accumulator owns two adjacent columns from each half of a gate/up pair.
        xy = thr.partition_C(cute.make_identity_tensor((bm, bn)))
        for u in c.range_constexpr(bm // 32):
            for v in c.range_constexpr(2):
                row = i * bm + xy[2 * v, u, 0][0]
                if row < m:
                    for q in c.range_constexpr(bn // 32):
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
    def kernel(
        x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, mma: cute.TiledMma, copy: cute.TiledCopy
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        i, j = bx // group, by * group + bx % group
        if j * bn < 7360:
            a = cute.local_tile(x, (bm, bk), (i, None))
            # Consecutive groups of eight in shared memory come from opposite
            # halves of the joined checkpoint. Only the load addresses change.
            b_layout = cute.make_layout(
                ((8, 2, bn // 16), bk, k_tiles),
                stride=((1280, 3680 * 1280, 8 * 1280), 1, bk),
            )
            b = cute.make_tensor((w.iterator + j * (bn // 2) * 1280).align(16), b_layout)
            smem = c.memory.SmemAllocator()
            swizzle = cute.make_swizzle(2, 4, 3)
            sa = smem.allocate_tensor(
                dt,
                cute.make_layout((bm, bk, stages), stride=(bk, 1, bm * bk)),
                byte_alignment=16,
                swizzle=swizzle,
            )
            sb = smem.allocate_tensor(
                dt,
                cute.make_layout((bn, bk, stages), stride=(bk, 1, bn * bk)),
                byte_alignment=16,
                swizzle=swizzle,
            )
            ga, da, pred_a = load_tile(a, sa, copy, i, x.shape[0], tid, bm)
            gb, db, pred_b = load_tile(b, sb, copy, j, 7360, tid, bn)
            for t in c.range_constexpr(stages - 1):
                cute.copy(copy, ga[None, None, None, t], da[None, None, None, t], pred=pred_a)
                cute.copy(copy, gb[None, None, None, t], db[None, None, None, t], pred=pred_b)
                cute.arch.cp_async_commit_group()

            thr = mma.get_slice(tid)
            acc = cute.make_rmem_tensor(thr.partition_shape_C((bm, bn)), acc_type)
            acc.fill(0.0)
            ra = mma.make_fragment_A(thr.partition_A(sa)[None, None, None, 0])
            rb = mma.make_fragment_B(thr.partition_B(sb)[None, None, None, 0])
            ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), dt)
            ca = cute.make_tiled_copy_A(ld, mma)
            cb = cute.make_tiled_copy_B(ld, mma)
            ta, tb = ca.get_slice(tid), cb.get_slice(tid)
            la, lb = ta.partition_S(sa), tb.partition_S(sb)
            va, vb = ta.retile(ra), tb.retile(rb)

            # Double-buffer the two K=16 MMA steps in registers. The first
            # step of the next tile overlaps the last step of this one.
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
                write = read
                read += 1
                if read == stages:
                    read = 0
                cute.gemm(mma, acc, ra[None, None, 0], rb[None, None, 0], acc)
                cute.arch.cp_async_wait_group(stages - 2)
                cute.arch.sync_threads()
                cute.copy(ca, la[None, None, 0, read], va[None, None, 0])
                cute.copy(cb, lb[None, None, 0, read], vb[None, None, 0])
                cute.gemm(mma, acc, ra[None, None, 1], rb[None, None, 1], acc)
            cute.arch.cp_async_wait_group(0)
            store(thr, acc, y, i, j, x.shape[0], tid)

    @cute.jit
    def launch(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, stream):
        copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                dt,
                num_bits_per_copy=128,
            ),
            cute.make_layout((32, 4), stride=(4, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(dt, acc_type, (16, 8, 16)),
            (2, 2, 1),
            permutation_mnk=(32, cute.make_layout((8, 2, 2), stride=(1, 16, 8)), 16),
        )
        kernel(x, w, y, mma, copy).launch(
            grid=[cute.ceil_div(x.shape[0], bm) * group, cute.ceil_div(7360, bn * group), 1],
            block=[128, 1, 1],
            stream=stream,
        )

    def fake(rows):
        return cute.runtime.make_fake_compact_tensor(
            dt, (rows, 1280), stride_order=(1, 0), assumed_align=16
        )

    return cute.compile(
        launch,
        fake(cute.sym_int()),
        fake(7360),
        cute.runtime.make_fake_compact_tensor(dt, (cute.sym_int(),), assumed_align=16),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def swiglu(x, weight, tile, *, fp16_accum):
    y = x.new_empty(*x.shape[:-1], 3680)
    _compile(x.dtype, fp16_accum, tile)(x.view(-1, 1280), weight, y.view(-1))
    return y
