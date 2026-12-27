"""SM10x paged and packed attention with a fixed-order FP32 reduction per query.

One or two 128-row softmax warpgroups share the same K/V ring. Each owns 256
TMEM columns: 128 for QK, 64 for half-precision probabilities, 64 for FP32 PV.
The MMA warp issues the next QK as soon as the previous scores are in registers,
then consumes P from TMEM. SM103 computes unmasked row maxima in the TMEM load.
"""

from functools import cache

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.utils import blackwell_helpers as bw

from .. import element_type
from ..shared.attention import _SCALE, _softmax_bias, _zero_head
from ..shared.fusions import fake, read, write


@cute.jit
def _arrive(bar):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive(bar)


@cute.jit
def _wait(bar, phase):
    cute.arch.mbarrier_wait(bar, phase)
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)


@cute.jit
def _commit(bar):
    with cute.arch.elect_one():
        tcgen05.commit(bar)


@cute.jit
def _raw(s):
    return cute.recast_ptr(s.iterator, cute.make_swizzle(0, 4, 3), dtype=s.element_type)


@cute.jit
def _issue(mma, a, b, acc, add):
    # ACCUMULATE is mutable DSL state; keep the atom local to this loop region.
    mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
    for d in c.range_constexpr(cute.size(a, mode=[2])):
        mma.set(tcgen05.Field.ACCUMULATE, add if d == 0 else True)
        cute.gemm(mma, acc, a[None, None, d], b[None, None, d], acc)


@cute.jit
def _prefix(length):
    mask = c.vector.create_mask((128,), [length])
    return cute.TensorSSA(mask.ir_value(), (128,), c.Boolean)


@cute.jit
def _row_sum(p, previous):
    # Keep eight independent sums, including the previous tile in the first.
    a = (previous, c.Float32(0.0))
    b = d = e = (c.Float32(0.0), c.Float32(0.0))
    for j in c.range_constexpr(0, 128, 8):
        a = cute.arch.add_packed_f32x2(a, (p[j], p[j + 1]))
        b = cute.arch.add_packed_f32x2(b, (p[j + 2], p[j + 3]))
        d = cute.arch.add_packed_f32x2(d, (p[j + 4], p[j + 5]))
        e = cute.arch.add_packed_f32x2(e, (p[j + 6], p[j + 7]))
    even, odd = cute.arch.add_packed_f32x2(
        cute.arch.add_packed_f32x2(a, b), cute.arch.add_packed_f32x2(d, e)
    )
    return even + odd


class _Attention:
    def __init__(self, dtype, groups, ldred, gated, kv_bits, heads, window, *, stages=None):
        self.heads = heads
        self.paged = window is None
        self.local = window is not None and window >= 0
        self.window = window
        self.dtype = dtype
        self.groups = groups
        self.stages = stages if stages is not None else 2 * groups
        self.dual_resident = groups == 1 and self.stages == 2
        # Per-warpgroup budgets: two resident CTAs share 512 registers per
        # lane. A deep K/V ring leaves just one CTA, so give its producer
        # enough registers to keep all page indices out of local memory.
        if self.dual_resident:
            self.producer_regs, self.consumer_regs = 48, 208
        elif groups == 1:
            self.producer_regs, self.consumer_regs = 96, 232
        else:
            self.producer_regs, self.consumer_regs = 64, 216
        self.ldred = ldred
        self.gated = gated
        self.kv_index = c.Int64 if kv_bits == 64 else c.Int32

    @cute.jit
    def operands(self):
        dt = self.dtype
        major = OperandMajorMode.K
        one = tcgen05.CtaGroup.ONE
        qk = bw.make_trivial_tiled_mma(dt, dt, major, major, c.Float32, one, (128, 128))
        pv = bw.make_trivial_tiled_mma(
            dt,
            dt,
            major,
            OperandMajorMode.MN,
            c.Float32,
            one,
            (128, 64),
            tcgen05.OperandSource.TMEM,
        )
        lq = bw.make_smem_layout_a(qk, (128, 128, 64), dt, self.groups)
        lk = bw.make_smem_layout_b(qk, (128, 128, 64), dt, self.stages)
        lv = bw.make_smem_layout_b(pv, (128, 64, 128), dt, self.stages)
        return qk, pv, lq, lk, lv

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        gate,
        pages,
        counts,
        cu: cute.Tensor,
        out: cute.Tensor,
        width: c.Int32,
        max_q: c.Int32,
        stream,
    ):
        dt = self.dtype
        one = tcgen05.CtaGroup.ONE
        qk, pv, lq, lk, lv = self.operands()
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, dt)
        sw = cute.tile_to_shape(atom, (128, 64), order=(0, 1))
        op = cpasync.CopyBulkTensorTileG2SOp(one)
        tq = cpasync.make_tiled_tma_atom(op, q, sw, (128, 64))
        tk = cpasync.make_tiled_tma_atom(op, k, sw, (128, 64))
        tv = cpasync.make_tiled_tma_atom(op, v, sw, (128, 64))
        tg = (
            cpasync.make_tiled_tma_atom(op, gate, sw, (128, 64))
            if c.const_expr(self.gated)
            else None
        )
        # Keep all query tiles for one head adjacent for K/V reuse, without
        # putting the sequence count on a 16-bit grid axis.
        tiles = cute.ceil_div(max_q, 128 * self.groups)
        self.kernel(
            qk,
            pv,
            lq,
            lk,
            lv,
            tq,
            tk,
            tv,
            tg,
            k,
            v,
            pages,
            counts,
            cu,
            out,
            width,
            cute.fast_divmod_create_divisor(tiles),
        ).launch(
            grid=(tiles * self.heads * (cu.shape[0] - 1), 1, 1),
            block=(128 * (self.groups + 1), 1, 1),
            min_blocks_per_mp=2 if self.dual_resident else 1,
            stream=stream,
        )

    @cute.jit
    def upload(self, tma, smem, slot, row, head, bar):
        atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, self.dtype)
        sw = cute.tile_to_shape(atom, (128, 64), order=(0, 1))
        ptr = cute.recast_ptr((_raw(smem) + slot * 8192).align(1024), sw.inner)
        dst = cute.make_tensor(ptr, sw.outer)
        src = cute.local_tile(cute.domain_offset((row, 0), tma[1]), (128, 64), (0, head))
        s, g = cpasync.tma_partition(
            tma[0], 0, cute.make_layout(1), cute.group_modes(dst, 0, 2), cute.group_modes(src, 0, 2)
        )
        cute.copy(tma[0], g, s, tma_bar_ptr=bar)

    @cute.jit
    def gather(self, k, v, sk, sv, pages, page_idx, length, start, head, tid, slot, bar):
        # Two warps issue 16 vector loads each per operand. Use the same SW128
        # permutation as TMA, clamping only masked positions to a valid page.
        op = cute.make_copy_atom(cpasync.CopyG2SOp(), self.dtype, num_bits_per_copy=128)
        # Each producer lane contributes one completion for all 32 copies.
        for i in c.range_constexpr(16):
            r = tid // 8 + i * 8
            page = pages[page_idx + c.min(start + r, length - 1)]
            col = head * 8 + tid % 8
            vec = slot * 1024 + r * 8 + ((tid % 8) ^ (tid // 8))
            for operand in c.range_constexpr(2):
                x, s = (k, sk) if c.const_expr(operand == 0) else (v, sv)
                dst = cute.make_tensor((_raw(s) + vec * 8).align(16), cute.make_layout((8,)))
                src = cute.local_tile(x, (1, 8), (self.kv_index(page), col))
                cute.copy(op, src[0, None], dst)
        cute.arch.cp_async_mbarrier_arrive_noinc(bar)

    @cute.jit
    def pipeline(
        self,
        qk,
        pv,
        sq,
        sk,
        sv,
        scores,
        probs,
        outputs,
        blocks,
        qr,
        full,
        empty,
        ready,
        free,
        p_ready,
        done,
    ):
        a, b, v = qk.make_fragment_A(sq), qk.make_fragment_B(sk), pv.make_fragment_B(sv)
        cute.arch.mbarrier_wait(qr, 0)
        for i in c.range(blocks + 1, unroll=1):
            if i < blocks:
                slot = i % self.stages
                _wait(full + slot, (i // self.stages) & 1)
                for j in c.range_constexpr(self.groups):
                    if i > 0:
                        _wait(free + j, (i - 1) & 1)
                    _issue(qk, a[None, None, None, j], b[None, None, None, slot], scores[j], False)
                    _commit(ready + j)
            if i > 0:
                slot = (i - 1) % self.stages
                for j in c.range_constexpr(self.groups):
                    _wait(p_ready + j, (i - 1) & 1)
                    _issue(pv, probs[j], v[None, None, None, slot], outputs[j], i > 1)
                    _commit(done + j)
                _commit(empty + slot)

    @cute.jit
    def update(
        self,
        step,
        tail: c.Constexpr,
        last,
        diagonal,
        scores,
        probs,
        out,
        top,
        total,
        ready,
        free,
        p_ready,
        done,
        tid,
    ):
        red = self.ldred and not tail and not self.local
        op = tcgen05.copy.LdRed32x32bOp if c.const_expr(red) else tcgen05.Ld32x32bOp
        atom = cute.make_copy_atom(op(tcgen05.Repetition(32)), c.Float32)
        load = tcgen05.make_tmem_copy(atom, scores).get_slice(tid)
        src = load.partition_S(scores)
        shape = load.partition_D(cute.make_identity_tensor((128, 128))).shape
        regs = cute.make_rmem_tensor(shape, c.Float32)
        _wait(ready, step & 1)
        if c.const_expr(red):
            peaks = cute.make_rmem_tensor(((1, 1), *shape[1:]), c.Float32)
            cute.copy(load, src, (regs, peaks))
        else:
            cute.copy(load, src, regs)
        cute.arch.fence_view_async_tmem_op("load")
        _arrive(free)
        x = cute.composition(regs, cute.make_layout((128,)))
        if c.const_expr(self.local):
            # A row may miss the first tile entirely. Keep its maximum at
            # -inf until a later tile intersects the sliding window.
            pos = diagonal + tid
            right = c.min(last, pos + self.window + 1)
            bounded = cute.where(_prefix(right), x.load(), -c.Float32.inf)
            x.store(cute.where(_prefix(pos - self.window), -c.Float32.inf, bounded))
        elif c.const_expr(tail):
            x.store(cute.where(_prefix(last), x.load(), -c.Float32.inf))
        if c.const_expr(red):
            best = cute.arch.fmax(cute.arch.fmax(peaks[0], peaks[1]), peaks[2], peaks[3])
        else:
            best = x.load().reduce(cute.ReductionOp.MAX, -c.Float32.inf, 0)
        if c.const_expr(tail):
            scale = c.Float32(0.0)
        else:
            gap = (top - best) * _SCALE
            best = best if gap < -8.0 else top
            scale = cute.math.exp2(gap, fastmath=True) if gap < -8.0 else c.Float32(1.0)
        if c.const_expr(self.local):
            # A fully masked tile must stay at -inf, not -inf - (-inf).
            bias = _softmax_bias(x, c.Float32(0.0) if best == -c.Float32.inf else best)
        else:
            bias = _softmax_bias(x, best)
        for j in c.range_constexpr(0, 128, 2):
            u, w = cute.arch.fma_packed_f32x2((x[j], x[j + 1]), (_SCALE, _SCALE), (bias, bias))
            x[j] = cute.math.exp2(u, fastmath=True)
            x[j + 1] = cute.math.exp2(w, fastmath=True)
        st = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(64)), self.dtype)
        store = tcgen05.make_tmem_copy(st, probs).get_slice(tid)
        dst = store.partition_D(probs)
        p = cute.make_rmem_tensor(store.partition_S(probs).shape, self.dtype)
        cute.composition(p, cute.make_layout((128,))).store(x.load().to(self.dtype))
        # Overlap the independent row sum with the previous PV.
        subtotal = _row_sum(x, total * scale)
        if c.const_expr(not tail):
            _wait(done, (step - 1) & 1)
        cute.copy(store, p, dst)
        if c.const_expr(not tail):
            # Most rows retain their old scale. Only touch the live PV accumulator
            # when the new tile exceeds the eight-bit softmax headroom.
            if cute.arch.vote_any_sync(scale != 1.0):
                ld, wr = self.output_copies(out, tid)
                o = cute.make_rmem_tensor(ld.partition_D(out).shape, c.Float32)
                cute.copy(ld, ld.partition_S(out), o)
                cute.arch.fence_view_async_tmem_op("load")
                o.store(o.load() * scale)
                cute.copy(wr, o, wr.partition_D(out))
        cute.arch.fence_view_async_tmem_op("store")
        _arrive(p_ready)
        return best, subtotal

    @cute.jit
    def output_copies(self, out, tid):
        ld = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(64)), c.Float32)
        wr = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(64)), c.Float32)
        return tcgen05.make_tmem_copy(ld, out).get_slice(tid), tcgen05.make_tmem_copy(
            wr, out
        ).get_slice(tid)

    @cute.jit
    def epilogue(self, out, total, sq, sg, y, row, stop, head, tid):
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
            if c.const_expr(self.gated):
                gate = read(sg, idx).to(c.Float32)
                sig = cute.make_rmem_tensor((8,), self.dtype)
                for d in c.range_constexpr(8):
                    sig[d] = self.dtype(
                        cute.arch.rcp_approx(1.0 + cute.math.exp(-gate[d], fastmath=True))
                    )
                value = value * sig.load()
            if row + r < stop:
                write(y, (self.kv_index(row + r) * self.heads + head) * 8 + tid % 8, value)

    @cute.kernel
    def kernel(
        self,
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        lq: cute.ComposedLayout,
        lk: cute.ComposedLayout,
        lv: cute.ComposedLayout,
        tq,
        tk,
        tv,
        tg,
        k: cute.Tensor,
        v: cute.Tensor,
        pages,
        counts,
        cu: cute.Tensor,
        y: cute.Tensor,
        width: c.Int32,
        tiles: cute.FastDivmodDivisor,
    ):
        idx, _, _ = cute.arch.block_idx()
        batch_head, tile = divmod(idx, tiles)
        seq, head = batch_head // self.heads, batch_head % self.heads
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        group = warp // 4
        base = cu[seq]
        stop = cu[seq + 1]
        row = base + tile * (128 * self.groups)
        length = counts[seq] if c.const_expr(self.paged) else stop - base
        if (row < stop) & (length == 0):
            # With no keys the producer cannot signal even the first score tile.
            _zero_head(
                y,
                row,
                c.min(stop, row + 128 * self.groups),
                head,
                tid,
                128 * (self.groups + 1),
                self.heads,
            )
        elif row < stop:
            prefix = stop - base
            if c.const_expr(self.paged):
                if length < prefix or stop > k.shape[0]:
                    prefix = 0
            end_block = cute.ceil_div(length, 128)
            first_block = c.Int32(0)
            if c.const_expr(self.local):
                radius = (self.window + 127) // 128
                first_block = c.max(tile - radius, 0)
                end_block = c.min(tile + radius + 1, end_block)
            blocks = end_block - first_block
            arena = SmemAllocator()
            ptr = arena.allocate_tensor(c.Int32, 1, byte_alignment=4).iterator
            qr = arena.allocate_tensor(
                c.Int64, 1 + 2 * self.stages + 4 * self.groups, byte_alignment=8
            ).iterator
            full = qr + 1
            empty = full + self.stages
            ready = empty + self.stages
            free = ready + self.groups
            p_ready = free + self.groups
            done = p_ready + self.groups
            if warp == 0:
                cpasync.prefetch_descriptor(tq[0])
                cpasync.prefetch_descriptor(tk[0])
                cpasync.prefetch_descriptor(tv[0])
                if c.const_expr(self.gated):
                    cpasync.prefetch_descriptor(tg[0])
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(qr, 1)
                    for j in c.range_constexpr(self.stages):
                        cute.arch.mbarrier_init(full + j, 64)
                        cute.arch.mbarrier_init(empty + j, 1)
                    for j in c.range_constexpr(self.groups):
                        cute.arch.mbarrier_init(ready + j, 1)
                        cute.arch.mbarrier_init(free + j, 4)
                        cute.arch.mbarrier_init(p_ready + j, 4)
                        cute.arch.mbarrier_init(done + j, 1)
                cute.arch.mbarrier_init_fence()
            if warp == self.groups * 4:
                cute.arch.alloc_tmem(256 * self.groups, ptr, False)
                cute.arch.relinquish_tmem_alloc_permit(False)
            cute.arch.barrier()
            sq = arena.allocate_tensor(self.dtype, lq.outer, byte_alignment=1024, swizzle=lq.inner)
            sk = arena.allocate_tensor(self.dtype, lk.outer, byte_alignment=1024, swizzle=lk.inner)
            sv = arena.allocate_tensor(self.dtype, lv.outer, byte_alignment=1024, swizzle=lv.inner)
            sg = None
            if c.const_expr(self.gated):
                sg = arena.allocate_tensor(self.dtype, 8192 * self.groups, byte_alignment=1024)
            tmem = cute.arch.retrieve_tmem_ptr(c.Float32, 16, ptr)
            ls = qk.make_fragment_C(qk.partition_shape_C((128, 128))).layout
            lp = pv.make_fragment_A(pv.partition_shape_A((128, 128))).layout
            lo = pv.make_fragment_C(pv.partition_shape_C((128, 64))).layout
            if group == self.groups:
                cute.arch.setmaxregister_decrease(self.producer_regs)
                if warp % 4 == 0:
                    scores = [
                        cute.make_tensor(tmem + j * 256, ls) for j in c.range_constexpr(self.groups)
                    ]
                    probs = [
                        cute.make_tensor(
                            cute.recast_ptr(tmem + j * 256 + 128, dtype=self.dtype), lp
                        )
                        for j in c.range_constexpr(self.groups)
                    ]
                    outputs = [
                        cute.make_tensor(tmem + j * 256 + 192, lo)
                        for j in c.range_constexpr(self.groups)
                    ]
                    self.pipeline(
                        qk,
                        pv,
                        sq,
                        sk,
                        sv,
                        scores,
                        probs,
                        outputs,
                        blocks,
                        qr,
                        full,
                        empty,
                        ready,
                        free,
                        p_ready,
                        done,
                    )
                elif warp % 4 == 1:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            qr, 16384 * self.groups * (2 if self.gated else 1)
                        )
                    for j in c.range_constexpr(self.groups):
                        self.upload(tq, sq, j, row + j * 128, head, qr)
                        if c.const_expr(self.gated):
                            self.upload(tg, sg, j, row + j * 128, head, qr)
                else:
                    # Both producers advance on every tile, so neither can lap
                    # the other when a long context wraps the ring.
                    for i in c.range(blocks, unroll=1):
                        slot = i % self.stages
                        if i >= self.stages:
                            cute.arch.mbarrier_wait(empty + slot, ((i // self.stages) - 1) & 1)
                        start = (end_block - i - 1) * 128
                        if not self.paged or start + 128 <= prefix:
                            # Match the gather's 64 arrivals with one 16 KiB
                            # transaction and 31 credits per producer warp.
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + slot, 16384)
                                cute.arch.mbarrier_arrive(full + slot, arrive_count=31)
                            if warp % 4 == 2:
                                self.upload(tk, sk, slot, base + start, head, full + slot)
                            else:
                                self.upload(tv, sv, slot, base + start, head, full + slot)
                        elif c.const_expr(self.paged):
                            self.gather(
                                k,
                                v,
                                sk,
                                sv,
                                pages,
                                seq * width,
                                length,
                                start,
                                head,
                                tid % 64,
                                slot,
                                full + slot,
                            )
            else:
                cute.arch.setmaxregister_increase(self.consumer_regs)
                score = cute.make_tensor(tmem + group * 256, ls)[(None, None), 0, 0]
                prob = cute.make_tensor(
                    cute.recast_ptr(tmem + group * 256 + 128, dtype=self.dtype), lp
                )
                out = cute.make_tensor(tmem + group * 256 + 192, lo)
                top, total = c.Float32(-c.Float32.inf), c.Float32(0.0)
                for part in c.range_constexpr(2):
                    end = 1 if c.const_expr(part == 0) else blocks
                    for i in c.range(part, end, unroll=1):
                        top, total = self.update(
                            i,
                            part == 0,
                            length - (end_block - 1 - i) * 128,
                            row - base - (end_block - 1 - i) * 128,
                            score,
                            prob,
                            out,
                            top,
                            total,
                            ready + group,
                            free + group,
                            p_ready + group,
                            done + group,
                            tid % 128,
                        )
                _wait(done + group, (blocks - 1) & 1)
                g = None
                if c.const_expr(self.gated):
                    g = cute.make_tensor(
                        (sg.iterator + group * 8192).align(1024), cute.make_layout(8192)
                    )
                self.epilogue(
                    out,
                    total,
                    sq[None, None, None, group],
                    g,
                    y,
                    row + group * 128,
                    stop,
                    head,
                    tid % 128,
                )
            cute.arch.barrier()
            if warp == self.groups * 4:
                cute.arch.dealloc_tmem(tmem, 256 * self.groups, False)


@cache
def _compile(device, dtype, groups, ldred, gated, kv_bits, heads=20, window=None, *, stages=None):
    dt = element_type(dtype)
    hidden = heads * 64
    paged = window is None
    kv_stride = hidden if paged else 3 * hidden

    def matrix(stride, bits=32):
        return cute.runtime.make_fake_tensor(
            dt, (cute.sym_int(bits), hidden), stride=(stride, 1), assumed_align=16
        )

    with torch.cuda.device(device):
        return cute.compile(
            _Attention(dt, groups, ldred, gated, kv_bits, heads, window, stages=stages),
            matrix(cute.sym_int(divisibility=8) if paged else kv_stride),
            matrix(kv_stride, kv_bits),
            matrix(kv_stride, kv_bits),
            matrix(cute.sym_int(divisibility=8)) if gated else None,
            fake(c.Int32, 4) if paged else None,
            fake(c.Int32, 4) if paged else None,
            fake(c.Int32, 4),
            fake(dt, bits=kv_bits),
            c.Int32(0),
            c.Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --divmod-semantics=legacy",
        )


def modernbert(q, k, v, cu_q, cu_k, max_q, max_k, *, window_size=(-1, -1)):
    """Full or symmetric local self-attention over a joined QKV projection."""
    assert cu_q is cu_k and max_q == max_k and window_size[0] == window_size[1]
    heads = q.size(1)
    red = torch.cuda.get_device_capability(q.device) == (10, 3)
    kernel = _compile(q.device, q.dtype, 1, red, False, 32, heads, window_size[0])
    out = q.new_empty(q.shape)
    kernel(q.flatten(1), k.flatten(1), v.flatten(1), None, None, None, cu_q, out.view(-1), 0, max_q)
    return out


@cute.jit
def _sum128(probs, previous, pair):
    # Each lane in a quad owns two of the eight running sums. Combine adjacent
    # lanes first to preserve the SM10x FlashAttention reduction order.
    partial = (previous if pair == 0 else c.Float32(0.0), c.Float32(0.0))
    for j in c.range_constexpr(16):
        partial = cute.arch.add_packed_f32x2(partial, (probs[2 * j], probs[2 * j + 1]))
    for d in c.range_constexpr(2):
        other = (
            cute.arch.shuffle_sync_bfly(partial[0], offset=1 << d),
            cute.arch.shuffle_sync_bfly(partial[1], offset=1 << d),
        )
        partial = cute.arch.add_packed_f32x2(partial, other)
    return partial[0] + partial[1]


def paged(q, layout, layer, gate):
    # Warp MMA avoids TMEM setup on very short, underfilled grids.
    if (
        gate is not None
        and layout.max_q <= 128
        and layout.pages.size(-1) <= 512
        and len(layout.counts) <= 4
    ):
        from ..shared import attention

        out = q.new_empty(q.shape)
        return attention.paged(q, layout, layer, gate, out, n=128, fp16_accum=False, sum128=_sum128)

    # Sharing K/V across query tiles saves bandwidth on large grids. For
    # smaller grids prefer two independent CTAs per SM to avoid partial waves.
    paired = gate is not None and (
        layout.max_q >= 1280
        or (512 <= layout.max_q <= 768 and len(layout.counts) == 3)
        or (layout.max_q >= 512 and (len(q) >= 4096 or layout.pages.size(-1) >= 1536))
    )
    groups = 2 if paired else 1
    red = torch.cuda.get_device_capability(q.device) == (10, 3)
    out = q.new_empty(q.shape)
    kv_bits = 64 if layout.keys.numel() >= 2**31 else 32
    # At most 120 active tiles fit on a single wave of a full B300. Use
    # spare shared memory to stage four K/V blocks instead of a second CTA.
    deep = red and gate is not None and len(layout.counts) == 2 and 256 <= layout.max_q <= 768
    kernel = _compile(
        q.device, q.dtype, groups, red, gate is not None, kv_bits, stages=4 if deep else None
    )
    kernel(
        q.view(-1, 1280),
        layout.keys.view(-1, 1280),
        layout.values.view(-1, 1280),
        gate.view(-1, 1280) if gate is not None else None,
        layout.pages[layer].view(-1),
        layout.counts,
        layout.cu_q,
        out.view(-1),
        layout.pages.size(-1),
        layout.max_q,
    )
    return out
