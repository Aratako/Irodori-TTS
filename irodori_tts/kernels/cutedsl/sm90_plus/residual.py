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


"""Fuse the 96-channel DACVAE residual convolutions and intermediate Snake activation.

The cp.async pipeline is adapted from CUTLASS CuTe DSL tensorop_gemm.py.
"""

from functools import cache

import cutlass as c
from cutlass import cute
from cutlass.cute.nvgpu import cpasync, warp

from .. import element_type
from ..shared.fusions import read, reciprocal, write


@cache
def _compile(device, dtype, wide):
    dt = element_type(dtype)
    acc_type = c.Float32 if wide else dt
    bm, bn, bk, stages = 64, 96, 32, 3
    k_tiles = 7 * (bn // bk)

    @cute.jit
    def fetch(x, gb, da, db, copy, tid, batch, row, length, dilation, step, stage):
        # Each tap contributes three 32-channel K tiles. Zero-fill samples
        # beyond this clip even when the adjacent batch row is in bounds.
        index = row + (step // 3 - 3) * dilation
        # A row index fits in int32, but the flattened element index can exceed it.
        offset = (c.Int64(batch) * length + index) * bn + (step % 3) * bk
        a = cute.make_tensor(
            (x.iterator + offset).align(16), cute.make_layout((bm, bk), stride=(bn, 1))
        )
        ga = copy.get_slice(tid).partition_S(a)
        pred = cute.make_rmem_tensor((1, bm // 32, 1), c.Boolean)
        for r in c.range_constexpr(bm // 32):
            pos = index + tid // 4 + r * 32
            pred[0, r, 0] = (pos >= 0) & (pos < length)
        cute.copy(copy, ga, da[None, None, None, stage], pred=pred)
        cute.copy(copy, gb[None, None, None, step], db[None, None, None, stage])
        cute.arch.cp_async_commit_group()

    @cute.jit
    def epilogue(mma, acc, ptr, y, bias, extra, tid, batch, row, length, last: c.Constexpr):
        # Exchange MMA fragments through shared memory so each thread can
        # apply the bias and activation to eight adjacent channels.
        layout = cute.make_layout((bm, (32, bn // 32)), stride=(32, (1, bm * 32)))
        swizzle = cute.make_swizzle(2, 3, 3)
        s = cute.make_tensor(ptr, cute.make_composed_layout(swizzle, 0, layout))
        op = cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 4), dt)
        st = cute.make_tiled_copy_C(op, mma)
        part = st.get_slice(tid)
        frag = cute.make_rmem_tensor_like(acc, dt)
        frag.store(acc.load().to(dt))
        cute.copy(st, part.retile(frag), part.partition_D(s))
        cute.arch.sync_threads()
        for i in c.range_constexpr(bm * bn // 1024):
            p = tid + i * 128
            r = row + (p // 4) % bm
            j = (p // (bm * 4)) * 4 + p % 4
            dst = (c.Int64(batch) * length + r) * (bn // 8) + j
            # Apply the same XOR as the store layout, in units of eight elements.
            src = p ^ ((p // 8) % 4)
            shared_vec = cute.make_tensor((ptr + src * 8).align(16), cute.make_layout((8,)))
            h = cute.make_rmem_tensor((8,), dt)
            cute.autovec_copy(shared_vec, h)
            z = h.load() + read(bias, j)
            if r < length:
                if c.const_expr(last):
                    write(y, dst, z + read(extra, dst))
                else:
                    a = read(extra, j).to(c.Float32)
                    v = z.to(c.Float32)
                    wave = cute.math.sin(a * v, fastmath=True)
                    h.store((v + wave * wave * reciprocal(a + 1.0e-9)).to(dt))
                    cute.autovec_copy(h, shared_vec)

    @cute.kernel
    def kernel(
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        extra: cute.Tensor,
        y: cute.Tensor,
        w2: cute.Tensor,
        b2: cute.Tensor,
        skip: cute.Tensor,
        length: c.Int32,
        dilation: c.Int32,
        mma: cute.TiledMma,
        mma2: cute.TiledMma,
        copy: cute.TiledCopy,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, batch, _ = cute.arch.block_idx()
        row = bid * bm
        b = cute.make_tensor(
            w.iterator, cute.make_layout((bn, bk, k_tiles), stride=(k_tiles * bk, 1, bk))
        )
        smem = c.memory.SmemAllocator()
        swizzle = cute.make_swizzle(2, 4, 3)
        scratch = smem.allocate_tensor(
            dt, cute.make_layout(((bm + bn) * bk * stages,)), byte_alignment=128
        )
        a_layout = cute.make_layout((bm, bk, stages), stride=(bk, 1, bm * bk))
        b_layout = cute.make_layout((bn, bk, stages), stride=(bk, 1, bn * bk))
        sa = cute.make_tensor(scratch.iterator, cute.make_composed_layout(swizzle, 0, a_layout))
        sb = cute.make_tensor(
            (scratch.iterator + bm * bk * stages).align(128),
            cute.make_composed_layout(swizzle, 0, b_layout),
        )
        thread = copy.get_slice(tid)
        da, db = thread.partition_D(sa), thread.partition_D(sb)
        gb = thread.partition_S(b)
        for t in c.range_constexpr(stages - 1):
            fetch(x, gb, da, db, copy, tid, batch, row, length, dilation, t, t)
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
        rd, wr = c.Int32(0), c.Int32(stages - 1)
        for t in c.range(k_tiles, unroll=3):
            cute.copy(ca, la[None, None, 1, rd], va[None, None, 1])
            cute.copy(cb, lb[None, None, 1, rd], vb[None, None, 1])
            nxt = t + stages - 1
            if nxt < k_tiles:
                fetch(x, gb, da, db, copy, tid, batch, row, length, dilation, nxt, wr)
            else:
                cute.arch.cp_async_commit_group()
            wr = rd
            rd += 1
            if rd == stages:
                rd = 0
            cute.gemm(mma, acc, ra[None, None, 0], rb[None, None, 0], acc)
            cute.arch.cp_async_wait_group(stages - 2)
            cute.arch.sync_threads()
            cute.copy(ca, la[None, None, 0, rd], va[None, None, 0])
            cute.copy(cb, lb[None, None, 0, rd], vb[None, None, 0])
            cute.gemm(mma, acc, ra[None, None, 1], rb[None, None, 1], acc)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # All 96 output channels belong to this block. Reuse the three
        # pipeline stages for the activated tile and the pointwise weights.
        w_src = cute.make_tensor(w2.iterator, cute.make_layout((bn, bk, 3), stride=(bn, 1, bk)))
        gw = thread.partition_S(w_src)
        for k in c.range_constexpr(3):
            cute.copy(copy, gw[None, None, None, k], db[None, None, None, k])
        cute.arch.cp_async_commit_group()
        epilogue(mma, acc, scratch.iterator, y, bias, extra, tid, batch, row, length, False)
        x_layout = cute.make_layout((bm, 32, 3), stride=(32, 1, bm * 32))
        s_x = cute.make_tensor(
            scratch.iterator, cute.make_composed_layout(cute.make_swizzle(2, 3, 3), 0, x_layout)
        )
        t2 = mma2.get_slice(tid)
        out = cute.make_rmem_tensor(t2.partition_shape_C((bm, bn)), c.Float32)
        out.fill(0.0)
        ax = mma2.make_fragment_A(t2.partition_A(s_x)[None, None, None, 0])
        bw = mma2.make_fragment_B(t2.partition_B(sb)[None, None, None, 0])
        tx = ta.partition_S(s_x)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        for k in c.range_constexpr(3):
            cute.copy(ca, tx[None, None, None, k], ta.retile(ax))
            cute.copy(cb, lb[None, None, None, k], tb.retile(bw))
            cute.gemm(mma2, out, ax, bw, out)
        cute.arch.sync_threads()
        epilogue(mma2, out, scratch.iterator, y, b2, skip, tid, batch, row, length, True)

    @cute.jit
    def launch(
        x: cute.Tensor,
        w: cute.Tensor,
        bias: cute.Tensor,
        extra: cute.Tensor,
        y: cute.Tensor,
        w2: cute.Tensor,
        b2: cute.Tensor,
        skip: cute.Tensor,
        batch: c.Int32,
        length: c.Int32,
        dilation: c.Int32,
        stream,
    ):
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
        )
        mma2 = cute.make_tiled_mma(warp.MmaF16BF16Op(dt, c.Float32, (16, 8, 16)), (2, 2, 1))
        kernel(x, w, bias, extra, y, w2, b2, skip, length, dilation, mma, mma2, copy).launch(
            grid=[cute.ceil_div(length, bm), batch, 1], block=[128, 1, 1], stream=stream
        )

    def fake():
        return cute.runtime.make_fake_compact_tensor(dt, (cute.sym_int64(),), assumed_align=16)

    return cute.compile(
        launch,
        *[fake() for _ in range(8)],
        c.Int32(1),
        c.Int32(1),
        c.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def residual(x, weight, bias, alpha, proj_weight, proj_bias, skip, y, dilation, wide):
    b, t, _ = x.shape
    _compile(x.device, x.dtype, wide)(
        x.view(-1),
        weight.view(-1),
        bias.view(-1),
        alpha.view(-1),
        y.view(-1),
        proj_weight.view(-1),
        proj_bias.view(-1),
        skip.view(-1),
        b,
        t,
        dilation,
    )
