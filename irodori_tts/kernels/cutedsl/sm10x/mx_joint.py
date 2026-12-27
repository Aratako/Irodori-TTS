"""Cluster-local block-scaled QKVG projection for short MX velocity graphs."""

from functools import cache

import cutlass as c
import torch
from cutlass import cute
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warpgroup
from cutlass.utils import blockscaled_layout as sf

from ...mx_layout import mx_buffers
from ..shared.attention import _SCALE, _softmax_bias
from ..shared.fusions import fake, read, reciprocal, write
from .attention import _Attention, _commit, _issue, _prefix, _raw, _row_sum, _wait
from .joint import _Joint
from .mx import scale_copy
from .mx_norm import pack8, scale_index


class _MXOutput(_Attention):
    @cute.jit
    def epilogue(self, out, total, sq, sg, y, row, stop, head, tid, done=None):
        dest, scales, smooth = y
        col = head * 8 + tid % 8
        coeff = reciprocal(read(smooth, col).to(c.Float32))
        # With two concurrent score tiles the output gate can overlap PV.
        gate_sig = cute.make_rmem_tensor((8, 8), self.dtype)
        for j in c.range_constexpr(8):
            r = tid // 32 * 32 + tid % 32 // 8 + j * 4
            idx = r * 8 + ((tid % 8) ^ (r % 8))
            gate = read(sg, idx).to(c.Float32)
            for d in c.range_constexpr(8):
                gate_sig[d, j] = self.dtype(
                    cute.arch.rcp_approx(1.0 + cute.math.exp(-gate[d], fastmath=True))
                )
        if c.const_expr(done is not None):
            _wait(done, 0)
        ld, _ = self.output_copies(out, tid)
        acc = cute.make_rmem_tensor(ld.partition_D(out).shape, c.Float32)
        cute.copy(ld, ld.partition_S(out), acc)
        cute.arch.fence_view_async_tmem_op("load")
        vec = cute.composition(acc, cute.make_layout((64,)))
        scratch = cute.make_tensor(_raw(sq), cute.make_layout(8192))
        inv = cute.arch.rcp_approx(total)
        for j in c.range_constexpr(8):
            part = cute.local_tile(vec, (8,), (j,)).load() * inv
            write(scratch, tid * 8 + (j ^ (tid % 8)), part)
        cute.arch.sync_warp()
        for j in c.range_constexpr(8):
            r = tid // 32 * 32 + tid % 32 // 8 + j * 4
            idx = r * 8 + ((tid % 8) ^ (r % 8))
            value = read(scratch, idx)
            value = value * gate_sig[None, j].load()
            pack8(dest, scales, row + r, col, value.to(c.Float32) * coeff, row + r < stop)


class _MXJoint(_Joint):
    def __init__(self, tiles, panels, ldred, context):
        super().__init__(c.Float16, tiles, panels, ldred)
        self.stages = {1: 4, 2: 6, 4: 8}[panels]
        self.attention = _MXOutput(c.Float16, 1, ldred, True, 32, 20, None, stages=self.kv_tiles)
        self.input_type = c.Float8E4M3FN
        self.dual = tiles == 1
        self.parallel = panels == 2
        self.context = context
        self.tmem = 512 if self.dual or self.n == 256 else 256

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, sx, sw, dest, stream):
        mma = cute.make_tiled_mma(
            tcgen05.MmaMXF8F6F4Op(
                c.Float8E4M3FN,
                c.Float8E4M3FN,
                (128, self.n),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, c.Float8E4M3FN)
        la = cute.tile_to_shape(atom, (128, 128, self.stages), order=(0, 1, 2))
        lb = cute.tile_to_shape(atom, (self.n, 128, self.stages), order=(0, 1, 2))
        op = cpasync.CopyBulkTensorTileG2SOp()
        a, ga = cpasync.make_tiled_tma_atom(op, x, cute.slice_(la, (None, None, 0)), (128, 128))
        b, gb = cpasync.make_tiled_tma_atom(
            op, w, cute.tile_to_shape(atom, (64, 128), order=(0, 1)), (64, 128)
        )
        qk, pv, lq, lk, lv = self.attention.operands()
        sequences = dest[7].shape[0] - 1
        self.kernel(a, b, ga, gb, la, lb, mma, qk, pv, lq, lk, lv, dest, x.shape[0], sx, sw).launch(
            grid=(sequences * 20 * self.ranks, 1, 1),
            cluster=(self.ranks, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def prepare(self, sx, sw, xsa, xsb, tid, rows, begin, weights):
        # Packed sequences can start in the middle of a scale tile.
        a = cute.make_tensor(
            cute.recast_ptr(xsa.iterator, dtype=c.Uint32), cute.make_layout((128, 10))
        )
        b = cute.make_tensor(
            cute.recast_ptr(xsb.iterator, dtype=c.Uint32), cute.make_layout((max(128, self.n), 10))
        )
        lane = tid % 128
        r = c.min(begin + lane, rows - 1)
        index = r // 128 * 1280 + r % 32 * 4 + r % 128 // 32
        for t in c.range_constexpr(10):
            a[lane % 32 * 4 + lane // 32, t] = sx[index + t * 128]
        for t in c.range_constexpr(10 * self.n // 128):
            idx = tid + t * 128
            step = idx // self.n
            col = idx % self.n
            head = weights[0]
            for u in c.range_constexpr(1, self.n // 64):
                if col // 64 == u:
                    head = weights[u]
            src = head * 64 + col % 64
            off = src // 128 * 1280 + src % 32 * 4 + src % 128 // 32 + step * 128
            b[col // 128 * 128 + col % 32 * 4 + col % 128 // 32, step] = sw[off]

    @cute.jit
    def load(self, a, b, ga, gb, xa, xb, full, empty, weights):
        src = cute.local_tile(ga, (128, 128), (0, None))
        wt = cute.local_tile(gb, (64, 128), (None, None))
        dst = cute.flat_divide(xb, (64, 128))
        da, aa = cpasync.tma_partition(
            a, 0, cute.make_layout(1), cute.group_modes(xa, 0, 2), cute.group_modes(src, 0, 2)
        )
        db, bb = cpasync.tma_partition(
            b, 0, cute.make_layout(1), cute.group_modes(dst, 0, 2), cute.group_modes(wt, 0, 2)
        )
        for t in c.range_constexpr(10):
            p = t % self.stages
            if c.const_expr(t >= self.stages):
                cute.arch.mbarrier_wait(empty + p, (t // self.stages + 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + p, (128 + self.n) * 128)
            cute.copy(a, aa[None, t], da[None, p], tma_bar_ptr=full + p)
            for i in c.range_constexpr(self.n // 64):
                cute.copy(b, bb[None, weights[i], t], db[None, i, 0, p], tma_bar_ptr=full + p)

    @cute.jit
    def compute(self, mma, xa, xb, xsa, xsb, acc, full, empty, ready):
        ra = mma.make_fragment_A(mma.get_slice(0).partition_A(xa))
        rb = mma.make_fragment_B(mma.get_slice(0).partition_B(xb))
        tile = (128, self.n, 128)
        la = sf.make_tmem_layout_sfa(mma, tile, 32, xsa[None, None, None, 0].layout)
        lb = sf.make_tmem_layout_sfb(mma, tile, 32, xsb[None, None, None, 0].layout)
        ptr = acc.iterator + self.n
        sa = cute.make_tensor(cute.recast_ptr(ptr, dtype=c.Float8E8M0FNU), la)
        ptr = ptr + tcgen05.find_tmem_tensor_col_offset(sa)
        sb = cute.make_tensor(cute.recast_ptr(ptr, dtype=c.Float8E8M0FNU), lb)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for t in c.range_constexpr(10):
            p = t % self.stages
            scale_copy(xsa, sa, t)
            scale_copy(xsb, sb, t)
            cute.arch.mbarrier_wait(full + p, t // self.stages % 2)
            for k in c.range_constexpr(4):
                mma.set(tcgen05.Field.SFA, sa[None, None, k].iterator)
                mma.set(tcgen05.Field.SFB, sb[None, None, k].iterator)
                cute.gemm(mma, acc, ra[None, None, k, p], rb[None, None, k, p], acc)
                mma.set(tcgen05.Field.ACCUMULATE, True)
            if c.const_expr(t + self.stages < 10):
                with cute.arch.elect_one():
                    tcgen05.commit(empty + p)
        with cute.arch.elect_one():
            tcgen05.commit(ready)

    @cute.jit
    def mx_mainloop(
        self,
        smem,
        tid,
        wid,
        a,
        b,
        ga,
        gb,
        sa,
        sb,
        mma,
        acc,
        full,
        empty,
        ready,
        weights,
        sx,
        sw,
        rows,
        start,
    ):
        shape = (128, self.n, 128)
        xsa = smem.allocate_tensor(
            c.Float8E8M0FNU, sf.make_smem_layout_sfa(mma, shape, 32, 10), byte_alignment=128
        )
        xsb = smem.allocate_tensor(
            c.Float8E8M0FNU, sf.make_smem_layout_sfb(mma, shape, 32, 10), byte_alignment=128
        )
        if wid < 4:
            self.prepare(sx, sw, xsa, xsb, tid, rows, start, weights)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(ready + 5)
        if wid == 5:
            self.load(a, b, cute.domain_offset((start, 0), ga), gb, sa, sb, full, empty, weights)
        if wid == 4:
            cute.arch.mbarrier_wait(ready + 5, 0)
            self.compute(mma, sa, sb, xsa, xsb, acc, full, empty, ready)

    @cute.jit
    def pad(self, y, row, col, zero):
        write(y[0], row * 160 + col, zero)
        if col % 4 == 0:
            y[1][scale_index(row, col)] = c.Uint8(127)

    @cute.jit
    def dual_attention(
        self, qk, pv, sq, sk, sv, sg, scratch, base, bars, length, begin, live, head, tid, wid, y
    ):
        # Both 128-key score tiles stay in TMEM. One warpgroup per tile
        # lets the two softmax reductions run concurrently with no PV rescaling.
        score_ready, _, _, done = bars
        lane = tid % 128
        part = tid // 128
        # The transpose is finished, so its two FP32 rows are free for
        # exchanging row maxima and denominators between warpgroups.
        shared = cute.make_tensor(
            cute.recast_ptr(scratch.iterator + 6 * 8192, dtype=c.Float32), cute.make_layout(512)
        )
        qa = qk.make_fragment_A(sq)
        kb = qk.make_fragment_B(sk)
        vb = pv.make_fragment_B(sv)
        qlayout = qk.make_fragment_C(qk.partition_shape_C((128, 128))).layout
        playout = pv.make_fragment_A(pv.partition_shape_A((128, 128))).layout
        score = cute.make_tensor(base + part * 128, qlayout)
        prob = cute.make_tensor(cute.recast_ptr(base + 256 + 64 * part, dtype=self.dtype), playout)
        out = cute.make_tensor(
            base + 384, pv.make_fragment_C(pv.partition_shape_C((128, 64))).layout
        )
        if wid == 4:
            for j in c.range_constexpr(2):
                sc = cute.make_tensor(base + 128 * j, qlayout)
                _issue(qk, qa[None, None, None, 0], kb[None, None, None, j], sc, False)
            _commit(score_ready)
        scores = score[(None, None), 0, 0]
        atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), c.Float32)
        ld = tcgen05.make_tmem_copy(atom, scores).get_slice(lane)
        r = cute.make_rmem_tensor(
            ld.partition_D(cute.make_identity_tensor((128, 128))).shape, c.Float32
        )
        _wait(score_ready, 0)
        cute.copy(ld, ld.partition_S(scores), r)
        cute.arch.fence_view_async_tmem_op("load")
        x = cute.composition(r, cute.make_layout((128,)))
        x.store(
            cute.where(_prefix(c.max(0, c.min(128, length - 128 * part))), x.load(), -c.Float32.inf)
        )
        top = x.load().reduce(cute.ReductionOp.MAX, -c.Float32.inf, 0)
        shared[tid] = top
        cute.arch.barrier()
        best = cute.arch.fmax(top, shared[tid ^ 128])
        bias = _softmax_bias(x, best)
        for j in c.range_constexpr(0, 128, 2):
            u, v = cute.arch.fma_packed_f32x2((x[j], x[j + 1]), (_SCALE, _SCALE), (bias, bias))
            x[j] = cute.math.exp2(u, fastmath=True)
            x[j + 1] = cute.math.exp2(v, fastmath=True)
        atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(64)), self.dtype)
        st = tcgen05.make_tmem_copy(atom, prob).get_slice(lane)
        p = cute.make_rmem_tensor(st.partition_S(prob).shape, self.dtype)
        cute.composition(p, cute.make_layout((128,))).store(x.load().to(self.dtype))
        cute.copy(st, p, st.partition_D(prob))
        cute.arch.fence_view_async_tmem_op("store")
        total = _row_sum(x, c.Float32(0.0))
        if wid >= 4:
            shared[tid + 128] = total
        # Publish every lane's denominator as well as the two TMEM probability tiles.
        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        cute.arch.barrier()
        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        if wid == 4:
            for j in c.range_constexpr(2):
                pt = cute.make_tensor(
                    cute.recast_ptr(base + 256 + 64 * j, dtype=self.dtype), playout
                )
                _issue(pv, pt, vb[None, None, None, j], out, j == 1)
            _commit(done)
        if wid < 4:
            total += shared[tid + 256]
            self.attention.epilogue(
                out, total, sq[None, None, None, 0], sg, y, begin, begin + live, head, tid, done
            )


@cache
def _compile(device, tiles, panels, context):
    ldred = torch.cuda.get_device_capability(device) == (10, 3)

    def matrix(rows):
        return cute.runtime.make_fake_compact_tensor(
            c.Float8E4M3FN, (rows, 1280), stride_order=(1, 0), assumed_align=16
        )

    pages = cute.runtime.make_fake_compact_tensor(
        c.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4
    )
    dest = (
        fake(c.Float16),
        fake(c.Float16),
        fake(c.Float32),
        fake(c.Float32),
        fake(c.Float16),
        fake(c.Float16),
        pages,
        fake(c.Int32, 4),
        fake(c.Int32, 4),
        (fake(c.Float8E4M3FN), fake(c.Uint8), fake(c.Float16)),
        c.Float32(0),
    )
    with torch.cuda.device(device):
        return cute.compile(
            _MXJoint(tiles, panels, ldred, context),
            matrix(cute.sym_int()),
            matrix(5120),
            fake(c.Uint32),
            fake(c.Uint32),
            dest,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def projected_attention(x, weight, attn, cos, sin, layout, layer, output_weight):
    a, sx, shape = x
    w, sw = weight[:2]
    out, scales = mx_buffers(a, 1280)
    tensors = (attn.q_norm.weight, attn.k_norm.weight, cos, sin, layout.keys, layout.values)
    dest = (
        *(t.view(-1) for t in tensors),
        layout.pages[layer],
        layout.counts,
        layout.cu_q,
        (out.view(-1), scales, output_weight[2]),
        attn.q_norm.eps,
    )
    tiles = (layout.max_q + 127) // 128
    # Split projection panels only when the extra CTAs fit in one wave.
    sets = tiles * (len(layout.counts) - 1)
    panels = 4 if sets == 1 else 2 if sets <= 3 else 1
    context = 64 if tiles == 1 and layout.pages.size(-1) - layout.restore.size(1) <= 64 else 128
    _compile(a.device, tiles, panels, context)(
        a, w, sx.view(torch.uint32), sw.view(torch.uint32), dest
    )
    return out, scales.view(torch.float8_e8m0fnu), shape
