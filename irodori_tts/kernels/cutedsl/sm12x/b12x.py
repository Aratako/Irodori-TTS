# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""SM12x MXFP8 and MXFP4 specialization of FlashInfer 0.7.7's BSD-licensed
gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py.

A CTA pipelines TMA loads of both operands and their E8M0 scales. The
consumer warps accumulate scaled warp MMAs. The pointwise decoder epilogue
adds the projected mean, bias and shortcut in FP16. The paired gate/up epilogue
writes MXFP8 activations and E8M0 scales. Linear outputs use TMA stores.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import Int32
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warp.mma import Field as WarpField
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum

from .swiglu import rotated_epilogue, smoothed_epilogue


def _scale_layout(stages):
    # One 128-row x four-scale atom per stage, including for partial tiles.
    return cute.make_layout(
        (((32, 4), 1), ((32, 1), 4, 1), stages),
        stride=(((16, 4), 512), ((0, 1), 1, 512), 512),
    )


def _collapse_to_vmk(partitioned_sf: cute.Tensor):
    """Fold nested K modes into a single fragment index."""
    rank = cute.rank(partitioned_sf)
    if rank > 3:
        partitioned_sf = cute.group_modes(partitioned_sf, 2, rank)
    return partitioned_sf


class DenseGemmKernel:
    def __init__(self, tile_n, mx4=False, sliding=False, restore=None, glu=False):
        self.glu = glu
        self.channels, self.window, self.phases = restore or (0, 1, 1)
        self.mx4 = mx4
        self.sliding = sliding
        self.parts = 1
        if isinstance(tile_n, tuple):
            tile_m, tile_n, wm, wn, stages, unroll, schedule, self.parts = tile_n
            warps = wm, wn
        else:
            tile_m, schedule = 128, 0
            if tile_n == 64:
                warps, stages, unroll = (2, 2), 3, 2
            elif tile_n == 128:
                warps, stages, unroll = (4, 2), 2, 4
            else:
                raise ValueError("Unsupported MX tile")
        tile = tile_m, tile_n
        if restore and (tile_n not in (96, 128) if self.channels == 96 else self.channels % tile_n):
            raise ValueError("Incompatible tile width for fused channel restoration")
        self.n_major = bool(schedule)
        self.sfa_tiles_per_block = 128 // tile_m
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = 32
        self.tile_shape_mnk = (*tile, 128)
        self.mma_tile_shape_mnk = self.tile_shape_mnk
        self.sfa_tile_shape_mk = self.sfb_tile_shape_nk = (128, 128)
        self.sfb_tiles_per_block = 128 // tile[1]
        self.cluster_shape_mnk = (1, 1, 1)
        self.epi_tile = tile
        self.tile_rows = tile_m
        self.atom_shape = (*warps, 1)
        self.num_mma_warps = warps[0] * warps[1]
        self.ab_stage = stages
        self.epi_stage = 1
        self.unroll = unroll
        self.tma_load_warp_id = self.num_mma_warps
        self.num_threads_per_warp = 32
        self.threads_per_cta = (
            self.num_mma_warps + 1  # 1 warp for DMA
        ) * self.num_threads_per_warp
        self.buffer_align_bytes = 1024

        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )
        self.load_register_requirement = 40
        self.mma_register_requirement = 232

    @cute.jit
    def _restore_output(self, sC, out, residual, minor, major, tidx):
        # Vectorize across eight channels. In the 96-channel stage the last
        # 32 columns of the MMA tile are padding and have no shortcut input.
        c = self.channels
        width = 96 if cutlass.const_expr(self.channels == 96) else self.epi_tile[1]
        ph = self.phases
        length = self.window
        threads = self.num_mma_warps * 32
        layout = cute.make_layout((8, c // 8, out.shape[0]), stride=(1, 8, c))
        mean = cute.make_tensor(residual[0], layout)
        bias = cute.make_tensor(residual[1], cute.make_layout((8, c // 8), stride=(1, 8)))
        skip = cute.make_tensor(residual[2], layout)
        dest = cute.make_tensor(out.iterator, layout)
        for i in cutlass.range_constexpr(self.tile_rows * width // (8 * threads)):
            vec = tidx + i * threads
            r = vec // (width // 8)
            col = vec % (width // 8)
            row = minor * self.tile_rows + r
            n = major * (width // 8) + col
            if row < out.shape[0]:
                win = row // length * ph + row % ph
                a = cute.make_rmem_tensor((8,), cutlass.Float16)
                b = cute.make_rmem_tensor((8,), cutlass.Float16)
                v = cute.make_rmem_tensor((8,), cutlass.Float16)
                d = cute.make_rmem_tensor((8,), cutlass.Float16)
                cute.autovec_copy(mean[None, n, win], a)
                cute.autovec_copy(bias[None, n], b)
                cute.autovec_copy(skip[None, n, row], v)
                tile = cute.local_tile(sC[None, None, 0], (1, 8), (r, col))
                cute.autovec_copy(tile[0, None], d)
                d.store(((d.load() + a.load()) + b.load()) + v.load())
                cute.autovec_copy(d, dest[None, n, row])

    def _setup_attributes(self):
        if self.mx4:
            mma_op = cute.nvgpu.warp.MmaMXF8F6F4Op(
                self.a_dtype, self.b_dtype, self.acc_dtype, self.sf_dtype
            )
        else:
            mma_op = cute.nvgpu.warp.MmaMXF8Op(self.a_dtype, self.acc_dtype, self.sf_dtype)
        atom_shape = self.atom_shape
        atom_layout = cute.make_layout(atom_shape)
        permutation_mnk = sm120_utils.get_permutation_mnk(
            self.mma_tile_shape_mnk,
            self.sf_vec_size,
            self.is_mxfp8,
        )
        self.tiled_mma = cute.make_tiled_mma(
            mma_op,
            atom_layout,
            permutation_mnk=permutation_mnk,
        )
        # A separate atom carries the scale factors for each 32-element K block.
        self.mma_atom = cute.make_mma_atom(mma_op)
        # Compute atom loop bounds from tile shape and atom/layout shape.
        mma_m, mma_n = 16, 8
        self.num_m_tiles = self.mma_tile_shape_mnk[0] // (mma_m * atom_shape[0])
        self.num_n_tiles = self.mma_tile_shape_mnk[1] // (mma_n * atom_shape[1])

        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        # Both operands share a 128x4 scale layout.
        (
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
        ) = self._make_smem_layouts(
            self.tile_shape_mnk,
            self.epi_tile,
            self.a_dtype,
            self.a_layout,
            self.b_smem_dtype,
            self.b_layout,
            self.ab_stage,
            self.c_dtype,
            self.c_layout,
            self.epi_stage,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        sfa: cute.Pointer,
        sfb: cute.Pointer,
        residual,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        m, width = x.shape
        n = weight.shape[0]
        k = width
        if cutlass.const_expr(self.sliding):
            # Consecutive decoder rows share all but one tap of their input window.
            k = weight.shape[1] * 2
        a = cute.make_tensor(x.iterator, cute.make_layout((m, k, 1), stride=(width, 1, m * width)))
        bk = k
        if cutlass.const_expr(self.mx4):
            weight = cute.recast_tensor(weight, cutlass.Float4E2M1FN)
            # The packed TMA descriptor requires an aligned byte stride.
            bk = cute.ceil_div(k, 128) * 128
        b = cute.make_tensor(weight.iterator, cute.make_ordered_layout((n, bk, 1), order=(1, 0, 2)))
        c = cute.make_tensor(
            out.iterator, cute.make_ordered_layout((m, n, self.parts), order=(1, 0, 2))
        )
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.b_smem_dtype = cutlass.Int8 if cutlass.const_expr(self.mx4) else self.b_dtype
        self.c_dtype = c.element_type
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.is_mxfp8 = self.a_dtype == cutlass.Float8E4M3FN

        self.a_layout = LayoutEnum.from_tensor(a)
        self.b_layout = LayoutEnum.from_tensor(b)
        self.c_layout = LayoutEnum.from_tensor(c)
        self._setup_attributes()

        # Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
        self.sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa_tensor = cute.make_tensor(sfa, self.sfa_layout)

        self.sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb_tensor = cute.make_tensor(sfb, self.sfb_layout)

        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a,
            self.a_smem_layout_staged,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[2]),
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b,
            self.b_smem_layout_staged,
            (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
            internal_type=cutlass.Int8 if cutlass.const_expr(self.mx4) else None,
        )
        tma_atom_sfa, tma_tensor_sfa = self._make_tma_atoms_and_tensors(
            sfa_tensor,
            self.sfa_smem_layout_staged,
            self.sfa_tile_shape_mk,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = self._make_tma_atoms_and_tensors(
            sfb_tensor,
            self.sfb_smem_layout_staged,
            self.sfb_tile_shape_nk,
            internal_type=cutlass.Int16,
        )
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(
            c,
            self.epi_smem_layout_staged,
            self.epi_tile,
        )

        tiles_m = cute.ceil_div(c.shape[0], self.tile_shape_mnk[0])
        tiles_n = cute.ceil_div(c.shape[1], self.tile_shape_mnk[1])
        grid = (cutlass.min(tiles_m * tiles_n, max_active_clusters), self.parts, 1)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_smem_dtype, cute.cosize(self.b_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.epi_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            residual,
            out,
            tiles_m * tiles_n,
            cute.fast_divmod_create_divisor(
                tiles_n if cutlass.const_expr(self.n_major) else tiles_m
            ),
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
        )
        return

    @staticmethod
    def _copy_scale_block(copy, src, dst, block):
        # A scale repeats across 32 channels. Slice K before removing
        # broadcast dimensions so only this MMA's E8M0 bytes stay live.
        cute.copy(
            copy,
            cute.filter_zeros(src[None, None, block]),
            cute.filter_zeros(dst[None, None, block]),
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged: cute.ComposedLayout,
        residual,
        out: cute.Tensor,
        total: Int32,
        divisor: cute.FastDivmodDivisor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        # Prefetch TMA descriptors
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
        ab_copy_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        ab_copy_bytes += cute.size_in_bytes(self.a_dtype, a_smem_layout)
        scale_copy_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        scale_copy_bytes += cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        tma_copy_bytes = ab_copy_bytes + scale_copy_bytes
        # Allocate shared memory
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # Pipeline setup
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_mma_warps
        )

        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=mainloop_pipeline_producer_group,
            consumer_group=mainloop_pipeline_consumer_group,
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
        )

        # Generate smem tensors
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC = storage.sC.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        # Local_tile partition global tensors
        gA_mkl = cute.local_tile(
            mA_mkl,
            cute.slice_(self.tile_shape_mnk, (None, 0, None)),
            (None, None, None),
        )
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.tile_shape_mnk, (0, None, None)),
            (None, None, None),
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl,
            self.sfa_tile_shape_mk,
            (None, None, None),
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            self.sfb_tile_shape_nk,
            (None, None, None),
        )
        gC_mnl = cute.local_tile(
            mC_mnl,
            cute.slice_(self.tile_shape_mnk, (None, None, 0)),
            (None, None, None),
        )

        # Partition for TiledMMA
        thr_mma = tiled_mma.get_slice(tidx)

        # TMA partitions for A
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            a_cta_crd,
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )

        # TMA partitions for B
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        # TMA partitions for SFA
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            a_cta_crd,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 2),
            cute.group_modes(gSFA_mkl, 0, 2),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA partitions for SFB
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sSFB, 0, 2),
            cute.group_modes(gSFB_nkl, 0, 2),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)

        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrSFA_full = _collapse_to_vmk(
            sm120_utils.partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
        )
        tCrSFB_full = _collapse_to_vmk(
            sm120_utils.partition_fragment_SFB(sSFB[None, None, 0], thr_mma, tidx)
        )
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        # Cluster/thread sync
        cute.arch.sync_threads()

        # Each CTA in grid.y owns a disjoint interleaved subset of K tiles.
        part = cute.arch.block_idx()[1] if cutlass.const_expr(self.parts > 1) else Int32(0)
        k_tile_iter_cnt = (cute.size(gA_mkl, mode=[3]) + self.parts - 1 - part) // self.parts
        start = cute.arch.block_idx()[0]
        step = cute.arch.grid_dim()[0]

        # Pipeline states
        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        # MMA warp group
        if warp_idx < self.num_mma_warps:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

            num_k_blocks = cute.size(tCrA, mode=[2])

            # Copy atoms for SMEM->RMEM
            atom_copy_ldmatrix_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4),
                self.a_dtype,
            )
            if cutlass.const_expr(self.mx4):
                atom_copy_ldmatrix_B = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4, unpack_bits=4), cutlass.Int8
                )
            else:
                atom_copy_ldmatrix_B = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                    self.b_dtype,
                )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_ldmatrix_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)

            atom_copy_ldmatrix_SF = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.sf_dtype,
            )
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_ldmatrix_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_ldmatrix_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[1]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )

            thr_copy_ldmatrix_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

            thr_copy_ldmatrix_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_ldmatrix_SFB = smem_tiled_copy_SFB.get_slice(tidx)
            tCsSFA_copy_view_full = thr_copy_ldmatrix_SFA.partition_S(sSFA)
            tCrSFA_copy_view_full = thr_copy_ldmatrix_SFA.retile(tCrSFA_full)
            tCsSFB_copy_view_full = thr_copy_ldmatrix_SFB.partition_S(sSFB)
            tCrSFB_copy_view_full = thr_copy_ldmatrix_SFB.retile(tCrSFB_full)

            tma_store_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.num_mma_warps * self.num_threads_per_warp,
            )
            tma_store_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=tma_store_producer_group,
            )

            for idx in range(start, total, step):
                if cutlass.const_expr(self.n_major):
                    minor, major = divmod(idx, divisor)
                else:
                    major, minor = divmod(idx, divisor)
                tile_coord_mnl = (minor, major, Int32(0))
                gC_mnl_slice = gC_mnl[(None, None, minor, major, part)]
                sfa_tile_offset = tile_coord_mnl[0] % self.sfa_tiles_per_block
                if cutlass.const_expr(self.sfa_tiles_per_block > 1):
                    sSFA_tile = cute.local_tile(
                        sSFA,
                        cute.slice_(self.tile_shape_mnk, (None, 0, None)),
                        (sfa_tile_offset, 0, None),
                    )
                    tCsSFA_tile_copy_view = thr_copy_ldmatrix_SFA.partition_S(sSFA_tile)
                    tCrSFA_tile = _collapse_to_vmk(
                        sm120_utils.partition_fragment_SFA(sSFA_tile[None, None, 0], thr_mma, tidx)
                    )
                    tCrSFA_tile_copy_view = thr_copy_ldmatrix_SFA.retile(tCrSFA_tile)
                else:
                    tCsSFA_tile_copy_view = tCsSFA_copy_view_full
                    tCrSFA_tile = tCrSFA_full
                    tCrSFA_tile_copy_view = tCrSFA_copy_view_full
                sfb_tile_offset = tile_coord_mnl[1] % self.sfb_tiles_per_block
                if cutlass.const_expr(self.sfb_tiles_per_block > 1):
                    sSFB_tile = cute.local_tile(
                        sSFB,
                        cute.slice_(self.tile_shape_mnk, (0, None, None)),
                        (sfb_tile_offset, 0, None),
                    )
                    tCsSFB_tile_copy_view = thr_copy_ldmatrix_SFB.partition_S(sSFB_tile)
                    tCrSFB_tile = _collapse_to_vmk(
                        sm120_utils.partition_fragment_SFB(sSFB_tile[None, None, 0], thr_mma, tidx)
                    )
                    tCrSFB_tile_copy_view = thr_copy_ldmatrix_SFB.retile(tCrSFB_tile)
                else:
                    tCsSFB_tile_copy_view = tCsSFB_copy_view_full
                    tCrSFB_tile = tCrSFB_full
                    tCrSFB_tile_copy_view = tCrSFB_copy_view_full
                accumulators.fill(0.0)

                # Pipelined MAINLOOP
                mainloop_consumer_state.reset_count()

                peek_ab_full_status = cutlass.Boolean(1)
                if mainloop_consumer_state.count < k_tile_iter_cnt:
                    peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                        mainloop_consumer_state
                    )

                mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)
                tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                tCsSFA_p = tCsSFA_tile_copy_view[None, None, None, mainloop_consumer_state.index]
                tCsSFB_p = tCsSFB_tile_copy_view[None, None, None, mainloop_consumer_state.index]
                cute.copy(
                    smem_tiled_copy_A,
                    tCsA_p[None, None, 0],
                    tCrA_copy_view[None, None, 0],
                )
                cute.copy(
                    smem_tiled_copy_B,
                    tCsB_p[None, None, 0],
                    tCrB_copy_view[None, None, 0],
                )

                self._copy_scale_block(smem_tiled_copy_SFA, tCsSFA_p, tCrSFA_tile_copy_view, 0)
                self._copy_scale_block(smem_tiled_copy_SFB, tCsSFB_p, tCrSFB_tile_copy_view, 0)

                for _k_tile in range(0, k_tile_iter_cnt - 1, 1, unroll=self.unroll):
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1

                        if k_block_idx == num_k_blocks - 1:
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()

                            peek_ab_full_status = cutlass.Boolean(1)
                            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(
                                mainloop_consumer_state
                            )

                            tCsA_p = tCsA_copy_view[None, None, None, mainloop_consumer_state.index]
                            tCsB_p = tCsB_copy_view[None, None, None, mainloop_consumer_state.index]
                            tCsSFA_p = tCsSFA_tile_copy_view[
                                None, None, None, mainloop_consumer_state.index
                            ]
                            tCsSFB_p = tCsSFB_tile_copy_view[
                                None, None, None, mainloop_consumer_state.index
                            ]
                            mainloop_pipeline.consumer_wait(
                                mainloop_consumer_state, peek_ab_full_status
                            )

                        if cutlass.const_expr(self.mx4):
                            # LDMATRIX unpacks a nibble to bits 0..3. Mixed MMA reads bits 2..5.
                            words = cute.recast_tensor(
                                tCrB[None, None, k_block_idx], cutlass.Uint32
                            )
                            words.store(words.load() * cutlass.Uint32(4))
                        # Associate the 32-element K block with its E8M0 scale factors.
                        for _mt in range(self.num_m_tiles):
                            for _nt in range(self.num_n_tiles):
                                mma_atom.set(
                                    WarpField.SFA,
                                    tCrSFA_tile[None, _mt, k_block_idx].iterator,
                                )
                                mma_atom.set(
                                    WarpField.SFB,
                                    tCrSFB_tile[None, _nt, k_block_idx].iterator,
                                )
                                cute.gemm(
                                    mma_atom,
                                    accumulators[None, _mt, _nt],
                                    tCrA[None, _mt, k_block_idx],
                                    tCrB[None, _nt, k_block_idx],
                                    accumulators[None, _mt, _nt],
                                )
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
                            tCrA_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, None, k_block_next],
                            tCrB_copy_view[None, None, k_block_next],
                        )

                        self._copy_scale_block(
                            smem_tiled_copy_SFA, tCsSFA_p, tCrSFA_tile_copy_view, k_block_next
                        )
                        self._copy_scale_block(
                            smem_tiled_copy_SFB, tCsSFB_p, tCrSFB_tile_copy_view, k_block_next
                        )

                # Hoist out last k_tile
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1

                    if k_block_idx == num_k_blocks - 1:
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()

                    if k_block_next > 0:
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
                            tCrA_copy_view[None, None, k_block_next],
                        )
                        cute.copy(
                            smem_tiled_copy_B,
                            tCsB_p[None, None, k_block_next],
                            tCrB_copy_view[None, None, k_block_next],
                        )
                        self._copy_scale_block(
                            smem_tiled_copy_SFA, tCsSFA_p, tCrSFA_tile_copy_view, k_block_next
                        )
                        self._copy_scale_block(
                            smem_tiled_copy_SFB, tCsSFB_p, tCrSFB_tile_copy_view, k_block_next
                        )
                    if cutlass.const_expr(self.mx4):
                        words = cute.recast_tensor(tCrB[None, None, k_block_idx], cutlass.Uint32)
                        words.store(words.load() * cutlass.Uint32(4))
                    # Associate the 32-element K block with its E8M0 scale factors.
                    for _mt in range(self.num_m_tiles):
                        for _nt in range(self.num_n_tiles):
                            mma_atom.set(
                                WarpField.SFA,
                                tCrSFA_tile[None, _mt, k_block_idx].iterator,
                            )
                            mma_atom.set(
                                WarpField.SFB,
                                tCrSFB_tile[None, _nt, k_block_idx].iterator,
                            )
                            cute.gemm(
                                mma_atom,
                                accumulators[None, _mt, _nt],
                                tCrA[None, _mt, k_block_idx],
                                tCrB[None, _nt, k_block_idx],
                                accumulators[None, _mt, _nt],
                            )
                # EPILOGUE
                _is_m_major = self.c_layout.is_m_major_c()
                copy_atom_r2s = cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(_is_m_major, 2),
                    self.c_dtype,
                )
                tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_r2s, tiled_mma)
                tiled_copy_r2s = cute.make_tiled_copy_S(
                    copy_atom_r2s,
                    tiled_copy_C_Atom,
                )

                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD = thr_copy_r2s.partition_D(sC)
                tRS_rAcc = tiled_copy_r2s.retile(accumulators)

                tRS_rD_out = cute.make_rmem_tensor(tRS_rAcc.shape, self.c_dtype)
                tRS_rD_out.store(tRS_rAcc.load().to(self.c_dtype))

                if cutlass.const_expr(self.channels != 0 or self.glu):
                    self.epilog_sync_barrier.arrive_and_wait()
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, 0])
                    self.epilog_sync_barrier.arrive_and_wait()
                    if cutlass.const_expr(self.glu):
                        if cutlass.const_expr(self.mx4):
                            rotated_epilogue(sC, out, residual, minor, major, tidx)
                        else:
                            smoothed_epilogue(sC, out, residual, minor, major, tidx)
                    else:
                        self._restore_output(sC, out, residual, minor, major, tidx)
                else:
                    sepi_for_tma_partition = cute.group_modes(sC, 0, 2)
                    tcgc_for_tma_partition = cute.zipped_divide(gC_mnl_slice, self.epi_tile)

                    bSG_sD, bSG_gD = cpasync.tma_partition(
                        tma_atom_c,
                        0,
                        cute.make_layout(1),
                        sepi_for_tma_partition,
                        tcgc_for_tma_partition,
                    )
                    # One TMA store per output tile. The previous store must finish
                    # before consumers reuse its shared-memory buffer.
                    if warp_idx == 0:
                        tma_store_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, 0])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self.epilog_sync_barrier.arrive_and_wait()
                    if warp_idx == 0:
                        cute.copy(tma_atom_c, bSG_sD[None, 0], bSG_gD[None, (0, 0)])
                        tma_store_pipeline.producer_commit()

            if cutlass.const_expr(self.channels == 0 and not self.glu):
                if warp_idx == 0:
                    tma_store_pipeline.producer_tail()
        elif warp_idx == self.tma_load_warp_id:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            for idx in range(start, total, step):
                if cutlass.const_expr(self.n_major):
                    minor, major = divmod(idx, divisor)
                else:
                    major, minor = divmod(idx, divisor)
                tile_coord_mnl = (minor, major, Int32(0))
                tAgA_mkl = tAgA[(None, tile_coord_mnl[0], None, tile_coord_mnl[2])]
                tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, tile_coord_mnl[2])]
                sfa_tile_coord_m = tile_coord_mnl[0] // self.sfa_tiles_per_block
                tAgSFA_mkl = tAgSFA[(None, sfa_tile_coord_m, None, tile_coord_mnl[2])]
                sfb_tile_coord_n = tile_coord_mnl[1] // self.sfb_tiles_per_block
                tBgSFB_nkl = tBgSFB[(None, sfb_tile_coord_n, None, tile_coord_mnl[2])]
                mainloop_producer_state.reset_count()

                for _k_tile in range(0, k_tile_iter_cnt, 1, unroll=self.unroll):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    k_tile_global = mainloop_producer_state.count * self.parts + part
                    sf_producer_barrier = mainloop_pipeline.producer_get_barrier(
                        mainloop_producer_state
                    )
                    tBgB_k = tBgB_nkl[(None, k_tile_global)]
                    tBsB_pipe = tBsB[(None, mainloop_producer_state.index)]
                    tAgA_k = tAgA_mkl[(None, k_tile_global)]
                    tAsA_pipe = tAsA[(None, mainloop_producer_state.index)]

                    tAgSFA_k = tAgSFA_mkl[(None, k_tile_global)]
                    tAsSFA_pipe = tAsSFA[(None, mainloop_producer_state.index)]

                    tBgSFB_k = tBgSFB_nkl[(None, k_tile_global)]
                    tBsSFB_pipe = tBsSFB[(None, mainloop_producer_state.index)]

                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state),
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_k,
                        tAsSFA_pipe,
                        tma_bar_ptr=sf_producer_barrier,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_k,
                        tBsB_pipe,
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state),
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_k,
                        tBsSFB_pipe,
                        tma_bar_ptr=sf_producer_barrier,
                    )
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()

            mainloop_pipeline.producer_tail(mainloop_producer_state)

    @staticmethod
    def _make_smem_layouts(
        tile_shape_mnk: tuple,
        epi_tile: tuple,
        a_dtype,
        a_layout,
        b_dtype,
        b_layout,
        ab_stage: int,
        c_dtype,
        c_layout,
        epi_stage: int,
    ) -> tuple:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))

        a_is_k_major = a_layout.is_k_major_a()
        b_is_k_major = b_layout.is_k_major_b()
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]

        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                a_layout,
                a_dtype,
                a_major_mode_size,
            ),
            a_dtype,
        )
        a_smem_layout_staged = cute.tile_to_shape(
            a_smem_layout_atom,
            cute.append(a_smem_shape, ab_stage),
            order=(0, 1, 2) if a_is_k_major else (1, 0, 2),
        )

        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                b_layout,
                b_dtype,
                b_major_mode_size,
            ),
            b_dtype,
        )
        b_smem_layout_staged = cute.tile_to_shape(
            b_smem_layout_atom,
            cute.append(b_smem_shape, ab_stage),
            order=(0, 1, 2) if b_is_k_major else (1, 0, 2),
        )

        sfa_smem_layout_staged = sfb_smem_layout_staged = _scale_layout(ab_stage)
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(
                c_layout,
                c_dtype,
                c_major_mode_size,
            ),
            c_dtype,
        )
        epi_smem_layout_staged = cute.tile_to_shape(
            c_smem_layout_atom,
            cute.append(c_smem_shape, epi_stage),
            order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2),
        )

        return (
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            epi_smem_layout_staged,
        )

    @staticmethod
    def _make_tma_store_atoms_and_tensors(
        tensor_c,
        epi_smem_layout_staged,
        epi_tile: tuple,
    ) -> tuple:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            tensor_c,
            epi_smem_layout,
            epi_tile,
        )
        return tma_atom_c, tma_tensor_c

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor,
        smem_layout_staged,
        smem_tile: tuple,
        internal_type=None,
    ) -> tuple:
        op = cpasync.CopyBulkTensorTileG2SOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            op,
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=1,
            internal_type=internal_type,
        )
        return tma_atom, tma_tensor


@cache
def _compile_gemm(device, tile_n, mx4=False, sliding=False, restore=None, *, glu=False):
    kernel = DenseGemmKernel(tile_n, mx4, sliding, restore, glu)
    clusters = torch.cuda.get_device_properties(device).multi_processor_count
    # Two 64x64 CTAs with two stages fit alongside each other. Give both
    # independent work so one can issue TMA loads while the other computes.
    if kernel.tile_shape_mnk == (64, 64, 128) and kernel.ab_stage == 2:
        clusters *= 2
    m, n, k = cute.sym_int(), cute.sym_int(), cute.sym_int()

    def tensor(dtype, shape):
        return cute.runtime.make_fake_compact_tensor(
            dtype, shape, stride_order=(1, 0), assumed_align=16
        )

    scale = cute.runtime.make_ptr(cutlass.Float8E8M0FNU, 16, cutlass.AddressSpace.gmem, 16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    aux = None
    fp16_ptr = cute.runtime.make_ptr(cutlass.Float16, 16, cutlass.AddressSpace.gmem, 16)
    if glu:
        aux = (fp16_ptr, cute.runtime.make_ptr(cutlass.Uint8, 16, cutlass.AddressSpace.gmem, 16))
    elif restore:
        aux = (fp16_ptr,) * 3
    return cute.compile(
        kernel,
        tensor(cutlass.Float8E4M3FN, (m, k)),
        tensor(cutlass.Uint8, (n, cute.sym_int())) if mx4 else tensor(cutlass.Float8E4M3FN, (n, k)),
        tensor(
            cutlass.Float16,
            (cute.sym_int() if kernel.parts > 1 else m, cute.sym_int() if glu else n),
        ),
        scale,
        scale,
        aux,
        clusters,
        stream,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def gemm(a, w, sa, sw, tile_n):
    """Multiply two packed Irodori matrices using the current CUDA stream."""
    m, k = a.shape
    n, wk = w.shape
    mx4 = w.dtype == torch.uint8
    scale_stride = ((k + 127) // 128) * 512
    if not (
        a.is_cuda
        and a.device == w.device == sa.device == sw.device
        and a.dtype == torch.float8_e4m3fn
        and (mx4 or w.dtype == a.dtype)
        and sa.dtype == sw.dtype == torch.float8_e8m0fnu
        and wk == (((k + 127) // 128) * 64 if mx4 else k)
        and k > 0
        and (k % 128 == 0 or k == 3680)
        and m > 0
        and n > 0
        and n % 64 == 0
        and sa.numel() == ((m + 127) // 128) * scale_stride
        and sw.numel() == ((n + 127) // 128) * scale_stride
        and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (a, w, sa, sw))
    ):
        raise ValueError("Expected aligned E4M3 matrices and packed 128x4 E8M0 scales")
    with torch.cuda.device(a.device):
        fn = _compile_gemm(a.device, tile_n, mx4)
        parts = tile_n[-1] if isinstance(tile_n, tuple) else 1
        y = a.new_empty((parts * m, n), dtype=torch.half)
        fn(a, w, y, sa.data_ptr(), sw.data_ptr(), None)
    return y if parts == 1 else y.view(parts, m, n)


def swiglu(a, w, sa, sw, basis):
    """Write the packed down-projection input and its swizzled block scales."""
    m = a.size(0)
    y = a.new_empty((m, 3680))
    scales = sa.new_empty(((m + 127) // 128 * 29 * 512,))
    fn = _compile_gemm(a.device, 128, w.dtype == torch.uint8, glu=True)
    fn(
        a,
        w,
        y.view(torch.half),
        sa.data_ptr(),
        sw.data_ptr(),
        (basis.data_ptr(), scales.data_ptr()),
    )
    return y, scales
