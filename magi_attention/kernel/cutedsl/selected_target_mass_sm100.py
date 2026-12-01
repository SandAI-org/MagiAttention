# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Selected-key target mass on Blackwell (CuTe-DSL, tcgen05).

Same contract as the Triton selected_target_mass: for tile c and KV group
g, the sum over the tile's valid queries and the group's query heads of the
softmax over the selected keys idx[c, g, :] of q . k_j / sqrt(D) (logits
rounded to bf16, then scaled in fp32) -> the unnormalized mass [C, G, K] fp32.

One persistent CTA walks (tile, group) items; the M * hpg query rows of an
item form one 128-row MMA tile (rows past M * hpg are zero), the selected keys
stream through 128-key tiles:

* warps 8..11 gather the item's Q rows and the selected K rows (cp.async,
  SW128 layout, ``kv_stage``-deep ring);
* warp 12 issues the UMMAs: pass 1 S = Q K^T, pass 2 S^T = K Q^T (the same
  K tiles in reverse pair order, still in L2), into two TMEM accumulators;
* warps 0..3 / 4..7 take the even / odd key tiles: pass 1 the online row max
  and row sum, pass 2 the per-key column sums of exp(s - lse) of the valid
  rows, written to the output.

Requirements (selected_target_mass_sm100_supported): bf16 q / k, D = 128, one
key head per group (k [S, G, D]), M * hpg <= 128, real key ids in idx.  With K
a multiple of 256 the gather and both passes run unpredicated.
"""

import math
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32, const_expr, pipeline
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from magi_attention.kernel.cutedsl import cutedsl_utils
from magi_attention.kernel.cutedsl import pipeline as ffa_pipeline
from magi_attention.kernel.cutedsl import sm100_utils
from magi_attention.kernel.cutedsl.cutedsl_utils import (
    ThreadCooperativeGroup,
    cp_async_16_zfill,
    to_cute_tensor,
)
from magi_attention.kernel.cutedsl.dsl_compat import (
    SmemAllocator,
    Tcgen05OperandMajorMode,
    TmemAllocator,
)
from magi_attention.utils.arch import get_dev_cap_num, get_num_sms, is_blackwell

LOG2_E = math.log2(math.e)


@dsl_user_op
def _opaque_u32(
    value: cutlass.Uint32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _round_bf16x2_f32(
    a: Float32, b: Float32, *, loc=None, ip=None
) -> Tuple[Float32, Float32]:
    """2x fp32 -> bf16 (round to nearest even) -> 2x fp32."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .b32 pk, r0, r1;\n\t"
        "cvt.rn.bf16x2.f32 pk, $3, $2;\n\t"
        "shl.b32 r0, pk, 16;\n\t"
        "and.b32 r1, pk, 0xffff0000;\n\t"
        "mov.b32 $0, r0;\n\t"
        "mov.b32 $1, r1;\n\t"
        "}",
        "=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cp_async_16_pred(
    dst_smem: Int32,
    src_gmem: Int64,
    valid: Boolean,
    imm_off: int = 0,
    *,
    loc=None,
    ip=None,
) -> None:
    """16-byte cp.async; zero-fills the destination when ``valid`` is false."""
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.eq.b32 p, $2, 0;\n\t"
        f"cp.async.cg.shared.global [$0 + {imm_off}], [$1], 16, p;\n\t"
        "}",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16_unpred(
    dst_smem: Int32, src_gmem: Int64, imm_off: int = 0, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global [$0 + {imm_off}], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _SubsetBarrier(ffa_pipeline.NamedBarrier):
    """Named barrier over a subset of the CTA's warps (non-aligned)."""

    @dsl_user_op
    def arrive(self, *, loc=None, ip=None):
        nvvm.barrier_cta_arrive(
            Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            aligned=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        nvvm.barrier_cta_sync(
            Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
            thread_count=Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            aligned=False,
            loc=loc,
            ip=ip,
        )


class SelectedTargetMassSm100:
    tile_m = 128
    tile_n = 128
    head_dim = 128
    kv_stage = 5
    s_stage = 2
    gather_warps = 4
    gather_chunk_elems = 64
    cp_async_depth = 2
    buffer_align_bytes = 1024

    def __init__(
        self,
        m_queries: int,
        hpg: int,
        arch_sm103: bool = False,
        ids_all_valid: bool = False,
    ):
        assert 1 <= m_queries <= 128
        assert 1 <= hpg <= 128 and m_queries * hpg <= 128
        self.m_queries = m_queries
        self.hpg = hpg
        self.active_rows = m_queries * hpg
        self.arch_sm103 = arch_sm103
        self.ids_all_valid = ids_all_valid

        self.wg0_warp_ids = (0, 1, 2, 3)
        self.wg1_warp_ids = (4, 5, 6, 7)
        self.load_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        # setmaxregister applies per warpgroup: warps 13..15 only complete the
        # last one.
        self.threads_per_cta = 512
        # SM103 has a faster native exp2: the compute warps need fewer registers
        # (no ex2 emulation), the gather warps get more.
        self.num_regs_compute = 160 if arch_sm103 else 168
        self.num_regs_other = 96 if arch_sm103 else 80
        self.tmem_alloc_cols = 256
        self.mma_tiler = (self.tile_m, self.tile_n, self.head_dim)

    @cute.jit
    def __call__(
        self,
        mQC: cute.Tensor,  # [C, M, H, D] (byte strides below)
        mValid: cute.Tensor,  # [C, M] uint8
        mK: cute.Tensor,  # [S * G, D]
        mIdx: cute.Tensor,  # [C, G, K] int32
        mOutMass: cute.Tensor,  # [C, G, K] fp32
        sq_c_bytes: Int64,
        sq_m_bytes: Int64,
        sq_h_bytes: Int64,
        scale: Float32,
        num_clusters: Int32,
        num_groups: Int32,
        seqlen_k: Int32,
        k_width: Int32,
        num_ctas: Int32,
        row_offsets,
        key_bases,
        stream: cuda.CUstream,
    ):
        q_dtype = mQC.element_type

        tiled_mma = sm100_utils_basic.make_trivial_tiled_mma(
            q_dtype,
            Tcgen05OperandMajorMode.K,
            Tcgen05OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        sQ_layout = sm100_utils_basic.make_smem_layout_a(
            tiled_mma, self.mma_tiler, q_dtype, 1
        )
        sK_layout = sm100_utils_basic.make_smem_layout_b(
            tiled_mma, self.mma_tiler, q_dtype, self.kv_stage
        )
        sK_as_A_layout = sm100_utils_basic.make_smem_layout_a(
            tiled_mma, self.mma_tiler, q_dtype, self.kv_stage
        )
        sQ_as_B_layout = sm100_utils_basic.make_smem_layout_b(
            tiled_mma, self.mma_tiler, q_dtype, 1
        )

        self.kv_stage_elems = cute.cosize(sK_layout) // self.kv_stage
        self.chunk_stride_elems = self.tile_n * self.gather_chunk_elems

        @cute.struct
        class SharedStorage:
            mbar_load_Q: cute.struct.MemRange[Int64, 2]
            mbar_load_K: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mbar_S: cute.struct.MemRange[Int64, self.s_stage * 2]
            tmem_holding_buf: Int32
            sPartM: cute.struct.Align[
                cute.struct.MemRange[Float32, 2 * self.tile_m], 128
            ]
            sPartL: cute.struct.Align[
                cute.struct.MemRange[Float32, 2 * self.tile_m], 128
            ]
            sNegLse: cute.struct.Align[cute.struct.MemRange[Float32, self.tile_m], 128]
            sQOk: cute.struct.MemRange[Float32, 4]
            sQ: cute.struct.Align[
                cute.struct.MemRange[q_dtype, cute.cosize(sQ_layout)],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[q_dtype, cute.cosize(sK_layout)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage
        scale_log2 = Float32(scale * Float32(LOG2_E))

        self.kernel(
            mQC,
            mValid,
            mK,
            mIdx,
            mOutMass,
            sq_c_bytes,
            sq_m_bytes,
            sq_h_bytes,
            scale_log2,
            num_clusters,
            num_groups,
            seqlen_k,
            k_width,
            num_ctas,
            row_offsets,
            key_bases,
            sQ_layout,
            sK_layout,
            sK_as_A_layout,
            sQ_as_B_layout,
            tiled_mma,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mQC: cute.Tensor,
        mValid: cute.Tensor,
        mK: cute.Tensor,
        mIdx: cute.Tensor,
        mOutMass: cute.Tensor,
        sq_c_bytes: Int64,
        sq_m_bytes: Int64,
        sq_h_bytes: Int64,
        scale_log2: Float32,
        num_clusters: Int32,
        num_groups: Int32,
        seqlen_k: Int32,
        k_width: Int32,
        num_ctas: Int32,
        row_offsets,
        key_bases,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sK_as_A_layout: cute.ComposedLayout,
        sQ_as_B_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_idx = cute.arch.block_idx()[0]

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_barrier = _SubsetBarrier(
            barrier_id=1,
            num_threads=cute.arch.WARP_SIZE * 9,
        )
        compute_barrier = _SubsetBarrier(
            barrier_id=2,
            num_threads=cute.arch.WARP_SIZE * 8,
        )

        tmem = TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_barrier,
            allocator_warp_id=self.mma_warp_id,
        )

        mma_warp = ThreadCooperativeGroup(1)
        gather_threads = ThreadCooperativeGroup(
            cute.arch.WARP_SIZE * len(self.load_warp_ids)
        )
        compute_wg_warps = ThreadCooperativeGroup(4)

        pipeline_q = ffa_pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.mbar_load_Q.data_ptr(),
            num_stages=1,
            producer_group=ThreadCooperativeGroup(len(self.load_warp_ids)),
            consumer_group=mma_warp,
            defer_sync=True,
        )
        pipeline_k = ffa_pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.mbar_load_K.data_ptr(),
            num_stages=self.kv_stage,
            producer_group=gather_threads,
            consumer_group=mma_warp,
            defer_sync=True,
        )
        pipeline_s = ffa_pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_S.data_ptr(),
            num_stages=self.s_stage,
            producer_group=mma_warp,
            consumer_group=compute_wg_warps,
            defer_sync=True,
        )

        pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sK_as_A = cute.make_tensor(
            cute.recast_ptr(sK.iterator, sK_as_A_layout.inner), sK_as_A_layout.outer
        )
        sQ_as_B = cute.make_tensor(
            cute.recast_ptr(sQ.iterator, sQ_as_B_layout.inner), sQ_as_B_layout.outer
        )
        sQ_base_ptr = storage.sQ.data_ptr()
        sK_base_ptr = storage.sK.data_ptr()
        sPartM = storage.sPartM.get_tensor(cute.make_layout((2, self.tile_m)))
        sPartL = storage.sPartL.get_tensor(cute.make_layout((2, self.tile_m)))
        sNegLse = storage.sNegLse.get_tensor(cute.make_layout(self.tile_m))
        sQOk = storage.sQOk.get_tensor(cute.make_layout(4))

        thr_mma = tiled_mma.get_slice(0)
        acc_shape = thr_mma.partition_shape_C(self.mma_tiler[:2])
        tStS = thr_mma.make_fragment_C(cute.append(acc_shape, self.s_stage))

        pipeline_init_wait()

        total_items = num_clusters * num_groups
        raw_tiles = (k_width + Int32(self.tile_n - 1)) // Int32(self.tile_n)
        # the two compute warpgroups take the even / odd key tiles
        n_tiles = (raw_tiles + Int32(1)) & ~Int32(1)
        has_work = raw_tiles > Int32(0)

        if warp_idx >= self.load_warp_ids[0]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            self.load_loop(
                cta_idx,
                num_ctas,
                total_items,
                row_offsets,
                key_bases,
                num_groups,
                n_tiles,
                seqlen_k,
                k_width,
                has_work,
                mQC,
                mK,
                mIdx,
                sq_c_bytes,
                sq_m_bytes,
                sq_h_bytes,
                sQ_base_ptr,
                sK_base_ptr,
                pipeline_q,
                pipeline_k,
            )

        if warp_idx == self.mma_warp_id:
            tmem.allocate(self.tmem_alloc_cols)
            tmem_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            self.mma_loop(
                cta_idx,
                num_ctas,
                total_items,
                row_offsets,
                n_tiles,
                has_work,
                tiled_mma,
                sQ,
                sK,
                sK_as_A,
                sQ_as_B,
                tStS,
                pipeline_q,
                pipeline_k,
                pipeline_s,
            )
            tmem.relinquish_alloc_permit()
            tmem_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        if warp_idx <= self.wg1_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            tmem_barrier.arrive_and_wait()
            stage = Int32(0 if warp_idx < self.wg1_warp_ids[0] else 1)
            self.compute_loop(
                stage,
                cta_idx,
                num_ctas,
                total_items,
                row_offsets,
                num_groups,
                n_tiles,
                has_work,
                seqlen_k,
                k_width,
                scale_log2,
                thr_mma,
                tStS,
                mValid,
                mIdx,
                mOutMass,
                sPartM,
                sPartL,
                sNegLse,
                sQOk,
                compute_barrier,
                pipeline_s,
            )
            tmem_barrier.arrive()

    @cute.jit
    def _sw128_constants(self, lane_idx: Int32, warp_rank: Int32, n_warps: int):
        elem_bytes = 2
        rows_per_iter = 2 * n_warps
        seg = lane_idx % 16
        half = lane_idx // 16
        two_w = 2 * warp_rank
        lane_base = two_w + half
        base = (seg // 8) * Int32(self.chunk_stride_elems * elem_bytes) + (
            two_w + half
        ) * 128
        period = 8 // math.gcd(rows_per_iter, 8)
        swz_half = (seg % 8) ^ half
        dst_rel = tuple(
            base + (swz_half ^ ((Int32(rows_per_iter * j) + two_w) % 8)) * 16
            for j in range(period)
        )
        return seg, half, two_w, lane_base, dst_rel

    @cute.jit
    def load_loop(
        self,
        cta_idx: Int32,
        num_ctas: Int32,
        total_items: Int32,
        row_offsets,
        key_bases,
        num_groups: Int32,
        n_tiles: Int32,
        seqlen_k: Int32,
        k_width: Int32,
        has_work: Boolean,
        mQC: cute.Tensor,
        mK: cute.Tensor,
        mIdx: cute.Tensor,
        sq_c_bytes: Int64,
        sq_m_bytes: Int64,
        sq_h_bytes: Int64,
        sQ_base_ptr: cute.Pointer,
        sK_base_ptr: cute.Pointer,
        pipeline_q: pipeline.PipelineAsync,
        pipeline_k: pipeline.PipelineAsync,
    ):
        lane_idx = cute.arch.lane_idx()
        warp_rank = (
            cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.load_warp_ids[0]
        )
        seg, half, two_w, lane_base, dst_rel = self._sw128_constants(
            lane_idx, warp_rank, self.gather_warps
        )
        elem_bytes = 2
        rows_per_iter = 2 * self.gather_warps
        n_iters = (self.tile_n + rows_per_iter - 1) // rows_per_iter
        period = len(dst_rel)
        depth = self.cp_async_depth

        sQ_addr = Int32(sQ_base_ptr.toint())
        sK_addr = Int32(sK_base_ptr.toint())
        src_base_Q = Int64(mQC.iterator.toint()) + Int64(seg * 16)
        src_base_K = Int64(mK.iterator.toint()) + Int64(seg * 16)
        k_row_bytes = _opaque_u32(cutlass.Uint32(mK.stride[0] * elem_bytes))

        q_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        k_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.kv_stage
        )

        work_idx = cta_idx
        while work_idx < total_items:
            c_idx = work_idx // num_groups
            g_idx = work_idx - c_idx * num_groups

            if const_expr(row_offsets is not None):
                first = row_offsets[work_idx]
                k_width = row_offsets[work_idx + 1] - first
                n_tiles = (
                    (k_width + Int32(self.tile_n - 1)) // Int32(self.tile_n) + Int32(1)
                ) & ~Int32(1)
                indices = cute.make_tensor(
                    mIdx.iterator + first, cute.make_layout((1, 1, k_width))
                )
                ic, ig = Int32(0), Int32(0)
            else:
                indices = mIdx
                ic, ig = c_idx, g_idx
            key_base = Int32(0)
            if const_expr(key_bases is not None):
                key_base = key_bases[work_idx]
            if has_work:
                k_item_issued = Int32(0)

                # Q rows: row r = (head hl within the group) * M + query mm
                pipeline_q.producer_acquire(q_state)
                q_c_base = (
                    src_base_Q
                    + Int64(c_idx) * sq_c_bytes
                    + Int64(g_idx * self.hpg) * sq_h_bytes
                )
                q_dsts = [sQ_addr + dst_rel[j] for j in range(period)]
                for i in cutlass.range_constexpr(n_iters):
                    row_even_lo = rows_per_iter * i
                    my_row = Int32(row_even_lo) + two_w + half
                    if const_expr(
                        self.active_rows == self.tile_m
                        and rows_per_iter * n_iters == self.tile_m
                    ):
                        hl = my_row // Int32(self.m_queries)
                        mm = my_row - hl * Int32(self.m_queries)
                        src_q = (
                            q_c_base + Int64(mm) * sq_m_bytes + Int64(hl) * sq_h_bytes
                        )
                        _cp_async_16_unpred(
                            q_dsts[i % period], src_q, row_even_lo * 128
                        )
                    else:
                        valid_q = my_row < Int32(self.active_rows)
                        hl = my_row // Int32(self.m_queries)
                        mm = my_row - hl * Int32(self.m_queries)
                        src_q = (
                            q_c_base + Int64(mm) * sq_m_bytes + Int64(hl) * sq_h_bytes
                        )
                        if Int32(row_even_lo) + two_w < Int32(self.tile_m):
                            _cp_async_16_pred(
                                q_dsts[i % period], src_q, valid_q, row_even_lo * 128
                            )
                cute.arch.cp_async_commit_group()
                # the first key tile's ids load while the Q copy is in flight
                cur_t = Int32(0)
                cur_toks = []
                for r0 in cutlass.range_constexpr(4):
                    s0 = Int32(r0 * 32) + lane_idx
                    if const_expr(self.ids_all_valid):
                        cur_toks.append(indices[ic, ig, s0])
                    else:
                        cur_toks.append(
                            indices[ic, ig, cutlass.min(s0, k_width - Int32(1))]
                        )
                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    pipeline_q.producer_commit(q_state)
                q_state.advance()

                # pass 1 walks the tiles forward, pass 2 the pairs backward
                n_pairs = n_tiles >> 1
                total_steps = n_tiles << 1
                for step in cutlass.range(total_steps, unroll=1):
                    slot_base = cur_t * Int32(self.tile_n)
                    row_ids = []
                    for r in cutlass.range_constexpr(4):
                        tok = cur_toks[r]
                        if const_expr(self.ids_all_valid):
                            row_ids.append((tok + key_base) * num_groups + g_idx)
                        else:
                            slot = slot_base + Int32(r * 32) + lane_idx
                            valid_k = (
                                slot < k_width and tok >= Int32(0) and tok < seqlen_k
                            )
                            row_ids.append(
                                (tok + key_base) * num_groups + g_idx
                                if valid_k
                                else Int32(-1)
                            )

                    # the next tile's ids load before waiting for a free stage
                    next_step = step + Int32(1)
                    next_t = Int32(0)
                    if next_step < n_tiles:
                        next_t = next_step
                    elif next_step < total_steps:
                        s2 = next_step - n_tiles
                        pair_rev = (n_pairs - Int32(1)) - (s2 >> 1)
                        next_t = (pair_rev << 1) + (s2 & Int32(1))
                    next_slot_base = next_t * Int32(self.tile_n)
                    next_toks = []
                    for r in cutlass.range_constexpr(4):
                        nslot = next_slot_base + Int32(r * 32) + lane_idx
                        if const_expr(self.ids_all_valid):
                            next_toks.append(indices[ic, ig, nslot])
                        else:
                            next_toks.append(
                                indices[
                                    ic,
                                    ig,
                                    cutlass.min(nslot, k_width - Int32(1)),
                                ]
                            )

                    pipeline_k.producer_acquire(k_state)
                    stage_base = sK_addr + k_state.index * Int32(
                        self.kv_stage_elems * elem_bytes
                    )
                    k_dsts = [stage_base + dst_rel[j] for j in range(period)]
                    for i in cutlass.range_constexpr(n_iters):
                        row_even_lo = rows_per_iter * i
                        row_even_hi = row_even_lo + rows_per_iter - 2
                        w_lo = row_even_lo // 32
                        w_hi = min(row_even_hi // 32, 3)
                        v = row_ids[w_lo]
                        if const_expr(w_hi != w_lo):
                            v = (
                                row_ids[w_hi]
                                if two_w >= Int32((w_lo + 1) * 32 - row_even_lo)
                                else row_ids[w_lo]
                            )
                        if const_expr(row_even_hi < self.tile_n):
                            rid = cute.arch.shuffle_sync(
                                v, offset=lane_base + Int32(row_even_lo % 32)
                            )
                            src_k = src_base_K + Int64(cutlass.Uint32(rid)) * Int64(
                                k_row_bytes
                            )
                            if const_expr(self.ids_all_valid):
                                _cp_async_16_unpred(
                                    k_dsts[i % period], src_k, row_even_lo * 128
                                )
                            else:
                                cp_async_16_zfill(
                                    k_dsts[i % period], src_k, rid, row_even_lo * 128
                                )
                        else:
                            if Int32(row_even_lo) + two_w < Int32(self.tile_n):
                                rid = cute.arch.shuffle_sync(
                                    v, offset=lane_base + Int32(row_even_lo % 32)
                                )
                                src_k = src_base_K + Int64(cutlass.Uint32(rid)) * Int64(
                                    k_row_bytes
                                )
                                cp_async_16_zfill(
                                    k_dsts[i % period],
                                    src_k,
                                    rid,
                                    row_even_lo * 128,
                                )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(depth)
                    cute.arch.fence_view_async_shared()
                    if k_item_issued >= Int32(depth):
                        prev = k_state.index - Int32(depth)
                        pipeline_k.producer_commit_w_index(
                            prev + Int32(self.kv_stage) if prev < Int32(0) else prev
                        )
                    k_state.advance()
                    k_item_issued = k_item_issued + Int32(1)
                    cur_t = next_t
                    cur_toks = next_toks

                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_view_async_shared()
                for d_i in cutlass.range_constexpr(depth):
                    if k_item_issued > Int32(d_i):
                        pipeline_k.producer_commit_w_index(
                            (k_state.index + Int32(self.kv_stage - 1 - d_i))
                            % self.kv_stage
                        )

            work_idx = work_idx + num_ctas

        pipeline_q.producer_tail(q_state)
        pipeline_k.producer_tail(k_state)

    @cute.jit
    def mma_loop(
        self,
        cta_idx: Int32,
        num_ctas: Int32,
        total_items: Int32,
        row_offsets,
        n_tiles: Int32,
        has_work: Boolean,
        tiled_mma: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sK_as_A: cute.Tensor,
        sQ_as_B: cute.Tensor,
        tStS: cute.Tensor,
        pipeline_q: pipeline.PipelineAsync,
        pipeline_k: pipeline.PipelineAsync,
        pipeline_s: pipeline.PipelineAsync,
    ):
        tSrQ = tiled_mma.make_fragment_A(sQ)
        tSrK = tiled_mma.make_fragment_B(sK)
        tSrK_A = tiled_mma.make_fragment_A(sK_as_A)
        tSrQ_B = tiled_mma.make_fragment_B(sQ_as_B)

        q_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        k_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.kv_stage
        )
        s_phase0 = Int32(1)
        s_phase1 = Int32(1)
        n_pairs = n_tiles // Int32(2)

        tS0 = tStS[None, None, None, 0]
        tS1 = cute.make_tensor(tStS.iterator + self.tile_n, tS0.layout)

        work_idx = cta_idx
        while work_idx < total_items:
            if const_expr(row_offsets is not None):
                first = row_offsets[work_idx]
                k_width = row_offsets[work_idx + 1] - first
                n_tiles = (
                    (k_width + Int32(self.tile_n - 1)) // Int32(self.tile_n) + Int32(1)
                ) & ~Int32(1)
                n_pairs = n_tiles // Int32(2)
            if has_work:
                pipeline_q.consumer_wait(q_state)

                # pass 1: S = Q K^T
                for p in cutlass.range(n_pairs, unroll=1):
                    pipeline_k.consumer_wait(k_state)
                    pipeline_s.producer_acquire_w_index_phase(Int32(0), s_phase0)
                    s_phase0 ^= Int32(1)
                    sm100_utils.gemm_w_idx(
                        tiled_mma,
                        tS0,
                        tSrQ,
                        tSrK,
                        A_idx=Int32(0),
                        B_idx=k_state.index,
                        zero_init=True,
                    )
                    pipeline_s.producer_commit_w_index(Int32(0))
                    pipeline_k.consumer_release(k_state)
                    k_state.advance()

                    pipeline_k.consumer_wait(k_state)
                    pipeline_s.producer_acquire_w_index_phase(Int32(1), s_phase1)
                    s_phase1 ^= Int32(1)
                    sm100_utils.gemm_w_idx(
                        tiled_mma,
                        tS1,
                        tSrQ,
                        tSrK,
                        A_idx=Int32(0),
                        B_idx=k_state.index,
                        zero_init=True,
                    )
                    pipeline_s.producer_commit_w_index(Int32(1))
                    pipeline_k.consumer_release(k_state)
                    k_state.advance()

                # pass 2: S^T = K Q^T (one key per TMEM lane)
                for p2 in cutlass.range(n_pairs, unroll=1):
                    pipeline_k.consumer_wait(k_state)
                    pipeline_s.producer_acquire_w_index_phase(Int32(0), s_phase0)
                    s_phase0 ^= Int32(1)
                    sm100_utils.gemm_w_idx(
                        tiled_mma,
                        tS0,
                        tSrK_A,
                        tSrQ_B,
                        A_idx=k_state.index,
                        B_idx=Int32(0),
                        zero_init=True,
                    )
                    pipeline_s.producer_commit_w_index(Int32(0))
                    pipeline_k.consumer_release(k_state)
                    k_state.advance()

                    pipeline_k.consumer_wait(k_state)
                    pipeline_s.producer_acquire_w_index_phase(Int32(1), s_phase1)
                    s_phase1 ^= Int32(1)
                    sm100_utils.gemm_w_idx(
                        tiled_mma,
                        tS1,
                        tSrK_A,
                        tSrQ_B,
                        A_idx=k_state.index,
                        B_idx=Int32(0),
                        zero_init=True,
                    )
                    pipeline_s.producer_commit_w_index(Int32(1))
                    pipeline_k.consumer_release(k_state)
                    k_state.advance()

                pipeline_q.consumer_release(q_state)
                q_state.advance()

            work_idx = work_idx + num_ctas

    @cute.jit
    def compute_loop(
        self,
        stage: Int32,
        cta_idx: Int32,
        num_ctas: Int32,
        total_items: Int32,
        row_offsets,
        num_groups: Int32,
        n_tiles: Int32,
        has_work: Boolean,
        seqlen_k: Int32,
        k_width: Int32,
        scale_log2: Float32,
        thr_mma: cute.ThrMma,
        tStS: cute.Tensor,
        mValid: cute.Tensor,
        mIdx: cute.Tensor,
        mOutMass: cute.Tensor,
        sPartM: cute.Tensor,
        sPartL: cute.Tensor,
        sNegLse: cute.Tensor,
        sQOk: cute.Tensor,
        compute_barrier: _SubsetBarrier,
        pipeline_s: pipeline.PipelineAsync,
    ):
        tidx_all = cute.arch.thread_idx()[0]  # 0..255
        tidx = tidx_all % 128
        lane_idx = tidx % 32
        warp_all = tidx_all // 32  # 0..7

        # TMEM is read in 64-column halves to bound the live registers
        tS_stage = cute.make_tensor(
            tStS.iterator + stage * self.tile_n, tStS[(None, None), 0, 0, 0].layout
        )
        half_layout = cute.make_layout((self.tile_m, 64))
        tS_halves = cute.logical_divide(tS_stage, half_layout)
        tScS = thr_mma.partition_C(cute.make_identity_tensor(self.mma_tiler[:2]))
        cS_halves = cute.logical_divide(tScS[(None, None), 0, 0], half_layout)

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
        )
        tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tS_halves[(None, None), 0])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tStS_t2r = thr_t2r.partition_S(tS_halves[(None, None), None])
        cS_t2r = thr_t2r.partition_D(cS_halves[(None, None), None])

        row_lane = cS_t2r[0, 0, 0, 0][0]
        mm = row_lane - (row_lane // Int32(self.m_queries)) * Int32(self.m_queries)
        in_active_q = row_lane < Int32(self.active_rows)

        s_cons_phase = Int32(0)
        n_pairs = n_tiles // Int32(2)

        work_idx = cta_idx
        while work_idx < total_items:
            c_idx = work_idx // num_groups
            g_idx = work_idx - c_idx * num_groups

            if const_expr(row_offsets is not None):
                first = row_offsets[work_idx]
                k_width = row_offsets[work_idx + 1] - first
                n_tiles = (
                    (k_width + Int32(self.tile_n - 1)) // Int32(self.tile_n) + Int32(1)
                ) & ~Int32(1)
                n_pairs = n_tiles // Int32(2)
                indices = cute.make_tensor(
                    mIdx.iterator + first, cute.make_layout((1, 1, k_width))
                )
                ic, ig = Int32(0), Int32(0)
                mass = cute.make_tensor(
                    mOutMass.iterator + first, cute.make_layout((1, 1, k_width))
                )
            else:
                indices = mIdx
                ic, ig = c_idx, g_idx
                mass = mOutMass
            if has_work:
                q_valid = Boolean(False)
                if in_active_q:
                    q_valid = mValid[c_idx, mm] != 0

                # tiles below t_mask hold only valid ids (unmasked fast path)
                t_mask = k_width // Int32(self.tile_n)
                if const_expr(not self.ids_all_valid):
                    first_bad = k_width
                    j_scan = tidx_all
                    while j_scan < k_width:
                        tok_sc = indices[ic, ig, j_scan]
                        if not (tok_sc >= Int32(0) and tok_sc < seqlen_k):
                            first_bad = cutlass.min(first_bad, j_scan)
                        j_scan = j_scan + Int32(256)
                    w_bad = first_bad
                    for off in cutlass.range_constexpr(5):
                        w_bad = cutlass.min(
                            w_bad, cute.arch.shuffle_sync_bfly(w_bad, 1 << off)
                        )
                    if lane_idx == Int32(0):
                        sPartM[0, warp_all] = Float32(w_bad)
                    compute_barrier.arrive_and_wait()
                    min_bad = k_width
                    for w_i in cutlass.range_constexpr(8):
                        min_bad = cutlass.min(min_bad, Int32(sPartM[0, w_i]))
                    t_mask = min_bad // Int32(self.tile_n)
                    compute_barrier.arrive_and_wait()

                # --- pass 1: online row max (unscaled) and row sum ---
                m_i = -Float32.inf
                l_i = Float32(0.0)

                for p in cutlass.range(n_pairs, unroll=1):
                    t = p * Int32(2) + stage

                    if const_expr(self.ids_all_valid) or t < t_mask:
                        pipeline_s.consumer_wait_w_index_phase(stage, s_cons_phase)
                        s_cons_phase ^= Int32(1)
                        for h_chk in cutlass.range_constexpr(2):
                            rH = cute.make_rmem_tensor(
                                cS_t2r[None, 0, 0, h_chk].shape, Float32
                            )
                            cute.copy(tiled_t2r, tStS_t2r[None, 0, 0, h_chk], rH)
                            if const_expr(h_chk == 1):
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    pipeline_s.consumer_release_w_index(stage)

                            for kp in cutlass.range_constexpr(0, 64, 2):
                                rH[kp], rH[kp + 1] = _round_bf16x2_f32(
                                    rH[kp], rH[kp + 1]
                                )
                            h_max = cutedsl_utils.fmax_reduce(
                                rH.load(), init_val=m_i, arch=100
                            )
                            prev_sc = (
                                Float32(0.0)
                                if m_i == -Float32.inf
                                else cute.math.exp2(
                                    (m_i - h_max) * scale_log2, fastmath=True
                                )
                            )
                            neg_m_scaled = -h_max * scale_log2
                            for kp in cutlass.range_constexpr(0, 64, 2):
                                rH[kp], rH[kp + 1] = cute.arch.fma_packed_f32x2(
                                    (rH[kp], rH[kp + 1]),
                                    (scale_log2, scale_log2),
                                    (neg_m_scaled, neg_m_scaled),
                                )
                            for kp in cutlass.range_constexpr(0, 64, 2):
                                if const_expr(
                                    not self.arch_sm103 and (kp // 2) % 3 == 2
                                ):
                                    rH[kp], rH[kp + 1] = cutedsl_utils.ex2_emulation_2(
                                        rH[kp], rH[kp + 1]
                                    )
                                else:
                                    rH[kp] = cute.math.exp2(rH[kp], fastmath=True)
                                    rH[kp + 1] = cute.math.exp2(
                                        rH[kp + 1], fastmath=True
                                    )
                            l_i = cutedsl_utils.fadd_reduce(
                                rH.load(), init_val=l_i * prev_sc, arch=100
                            )
                            m_i = h_max
                    else:
                        slot_base = t * Int32(self.tile_n)
                        vwords = []
                        for s in cutlass.range_constexpr(4):
                            slot = slot_base + Int32(s * 32) + lane_idx
                            tok = Int32(-1)
                            if slot < k_width:
                                tok = indices[ic, ig, slot]
                            vbit = tok >= Int32(0) and tok < seqlen_k
                            vwords.append(Uint32(cute.arch.vote_ballot_sync(vbit)))

                        pipeline_s.consumer_wait_w_index_phase(stage, s_cons_phase)
                        s_cons_phase ^= Int32(1)
                        for h_chk in cutlass.range_constexpr(2):
                            rH = cute.make_rmem_tensor(
                                cS_t2r[None, 0, 0, h_chk].shape, Float32
                            )
                            cute.copy(tiled_t2r, tStS_t2r[None, 0, 0, h_chk], rH)
                            if const_expr(h_chk == 1):
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    pipeline_s.consumer_release_w_index(stage)

                            w_lo = vwords[2 * h_chk]
                            w_hi = vwords[2 * h_chk + 1]
                            if (w_lo | w_hi) != Uint32(0):
                                for sub in cutlass.range_constexpr(2):
                                    word = w_lo if const_expr(sub == 0) else w_hi
                                    base_k = sub * 32
                                    for kp in cutlass.range_constexpr(0, 32, 2):
                                        idx0 = base_k + kp
                                        v0, v1 = _round_bf16x2_f32(
                                            rH[idx0], rH[idx0 + 1]
                                        )
                                        ok0 = (
                                            (word >> Uint32(kp)) & Uint32(1)
                                        ) != Uint32(0)
                                        ok1 = (
                                            (word >> Uint32(kp + 1)) & Uint32(1)
                                        ) != Uint32(0)
                                        rH[idx0] = v0 if ok0 else -Float32.inf
                                        rH[idx0 + 1] = v1 if ok1 else -Float32.inf
                                h_max = cutedsl_utils.fmax_reduce(
                                    rH.load(), init_val=m_i, arch=100
                                )
                                safe_tm = (
                                    Float32(0.0) if h_max == -Float32.inf else h_max
                                )
                                prev_sc = (
                                    Float32(0.0)
                                    if m_i == -Float32.inf
                                    else cute.math.exp2(
                                        (m_i - safe_tm) * scale_log2, fastmath=True
                                    )
                                )
                                neg_m_scaled = -safe_tm * scale_log2
                                c_sum = Float32(0.0)
                                for kp in cutlass.range_constexpr(64):
                                    sc = rH[kp]
                                    c_sum = c_sum + (
                                        cute.math.exp2(
                                            sc * scale_log2 + neg_m_scaled,
                                            fastmath=True,
                                        )
                                        if sc != -Float32.inf
                                        else Float32(0.0)
                                    )
                                l_i = l_i * prev_sc + c_sum
                                m_i = h_max

                sPartM[stage, row_lane] = m_i
                sPartL[stage, row_lane] = l_i
                compute_barrier.arrive_and_wait()

                # warpgroup 0 combines both halves into the row lse (log2 units)
                if stage == Int32(0):
                    m0 = sPartM[0, row_lane]
                    m1 = sPartM[1, row_lane]
                    l0 = sPartL[0, row_lane]
                    l1 = sPartL[1, row_lane]
                    mc = cutlass.max(m0, m1)
                    safe_mc = Float32(0.0) if mc == -Float32.inf else mc
                    lc = (
                        l0 * cute.math.exp2((m0 - safe_mc) * scale_log2, fastmath=True)
                        if m0 != -Float32.inf
                        else Float32(0.0)
                    ) + (
                        l1 * cute.math.exp2((m1 - safe_mc) * scale_log2, fastmath=True)
                        if m1 != -Float32.inf
                        else Float32(0.0)
                    )
                    q_ok = q_valid and lc > Float32(0.0)
                    sNegLse[row_lane] = (
                        -(safe_mc * scale_log2 + cute.math.log2(lc, fastmath=True))
                        if q_ok
                        else -Float32.inf
                    )
                    ok_vote = cute.arch.vote_ballot_sync(
                        q_ok or not in_active_q
                    ) == Uint32(0xFFFFFFFF)
                    if lane_idx == Int32(0):
                        sQOk[warp_all] = Float32(1.0 if ok_vote else 0.0)

                compute_barrier.arrive_and_wait()
                all_q_ok = (
                    sQOk[0] > Float32(0.5)
                    and sQOk[1] > Float32(0.5)
                    and sQOk[2] > Float32(0.5)
                    and sQOk[3] > Float32(0.5)
                )

                # --- pass 2: per-key column sums of S^T = K Q^T ---
                for p2 in cutlass.range(n_pairs, unroll=1):
                    t2 = ((n_pairs - Int32(1) - p2) * Int32(2)) + stage
                    col_idx = t2 * Int32(self.tile_n) + row_lane
                    col_mass = Float32(0.0)

                    if (
                        (const_expr(self.ids_all_valid) or t2 < t_mask)
                        and all_q_ok
                        and const_expr(self.active_rows == 128)
                    ):
                        pipeline_s.consumer_wait_w_index_phase(stage, s_cons_phase)
                        s_cons_phase ^= Int32(1)
                        for h_chk2 in cutlass.range_constexpr(2):
                            rST_h = cute.make_rmem_tensor(
                                cS_t2r[None, 0, 0, h_chk2].shape, Float32
                            )
                            cute.copy(tiled_t2r, tStS_t2r[None, 0, 0, h_chk2], rST_h)
                            if const_expr(h_chk2 == 1):
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    pipeline_s.consumer_release_w_index(stage)

                            q_off = h_chk2 * 64
                            for qp in cutlass.range_constexpr(0, 64, 2):
                                rST_h[qp], rST_h[qp + 1] = _round_bf16x2_f32(
                                    rST_h[qp], rST_h[qp + 1]
                                )
                            for qp in cutlass.range_constexpr(0, 64, 2):
                                nl0 = sNegLse[q_off + qp]
                                nl1 = sNegLse[q_off + qp + 1]
                                rST_h[qp], rST_h[qp + 1] = cute.arch.fma_packed_f32x2(
                                    (rST_h[qp], rST_h[qp + 1]),
                                    (scale_log2, scale_log2),
                                    (nl0, nl1),
                                )
                            for qp in cutlass.range_constexpr(0, 64, 2):
                                if const_expr(
                                    not self.arch_sm103 and (qp // 2) % 3 == 2
                                ):
                                    (
                                        rST_h[qp],
                                        rST_h[qp + 1],
                                    ) = cutedsl_utils.ex2_emulation_2(
                                        rST_h[qp], rST_h[qp + 1]
                                    )
                                else:
                                    rST_h[qp] = cute.math.exp2(rST_h[qp], fastmath=True)
                                    rST_h[qp + 1] = cute.math.exp2(
                                        rST_h[qp + 1], fastmath=True
                                    )
                            col_mass = cutedsl_utils.fadd_reduce(
                                rST_h.load(),
                                init_val=None if const_expr(h_chk2 == 0) else col_mass,
                                arch=100,
                            )
                    else:
                        col_valid = Boolean(True)
                        if const_expr(not self.ids_all_valid):
                            col_valid = Boolean(False)
                            if col_idx < k_width:
                                tok2 = indices[ic, ig, col_idx]
                                col_valid = tok2 >= Int32(0) and tok2 < seqlen_k

                        pipeline_s.consumer_wait_w_index_phase(stage, s_cons_phase)
                        s_cons_phase ^= Int32(1)
                        for h_chk2 in cutlass.range_constexpr(2):
                            rST_h = cute.make_rmem_tensor(
                                cS_t2r[None, 0, 0, h_chk2].shape, Float32
                            )
                            cute.copy(tiled_t2r, tStS_t2r[None, 0, 0, h_chk2], rST_h)
                            if const_expr(h_chk2 == 1):
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    pipeline_s.consumer_release_w_index(stage)

                            q_off = h_chk2 * 64
                            if col_valid and const_expr(q_off < self.active_rows):
                                lim_even = min(
                                    64, ((self.active_rows - q_off) // 2) * 2
                                )
                                for qp in cutlass.range_constexpr(0, lim_even, 2):
                                    u0, u1 = _round_bf16x2_f32(rST_h[qp], rST_h[qp + 1])
                                    nl0 = sNegLse[q_off + qp]
                                    nl1 = sNegLse[q_off + qp + 1]
                                    e0 = (
                                        cute.math.exp2(
                                            u0 * scale_log2 + nl0, fastmath=True
                                        )
                                        if nl0 != -Float32.inf
                                        else Float32(0.0)
                                    )
                                    e1 = (
                                        cute.math.exp2(
                                            u1 * scale_log2 + nl1, fastmath=True
                                        )
                                        if nl1 != -Float32.inf
                                        else Float32(0.0)
                                    )
                                    col_mass = col_mass + e0 + e1
                                if const_expr(
                                    (self.active_rows - q_off) > 0
                                    and (self.active_rows - q_off) <= 64
                                    and (self.active_rows % 2 == 1)
                                ):
                                    u_last, _ = _round_bf16x2_f32(
                                        rST_h[self.active_rows - 1 - q_off],
                                        Float32(0.0),
                                    )
                                    nl_last = sNegLse[self.active_rows - 1]
                                    if nl_last != -Float32.inf:
                                        col_mass = col_mass + cute.math.exp2(
                                            u_last * scale_log2 + nl_last,
                                            fastmath=True,
                                        )

                    if const_expr(self.ids_all_valid) or col_idx < k_width:
                        mass[ic, ig, col_idx] = col_mass

            work_idx = work_idx + num_ctas


_COMPILED: dict = {}


def selected_target_mass_sm100_supported(
    q_cluster: torch.Tensor, k: torch.Tensor, idx: torch.Tensor
) -> bool:
    """The kernel's requirements (see the module docstring)."""
    if not (q_cluster.is_cuda and k.is_cuda and idx.is_cuda) or not is_blackwell():
        return False
    if q_cluster.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        return False
    if q_cluster.dim() != 4 or k.dim() != 3 or idx.dim() != 3:
        return False
    C, M, H, D = q_cluster.shape
    G = idx.shape[1]
    if D != 128 or k.shape[2] != 128 or q_cluster.stride(-1) != 1:
        return False
    if G <= 0 or H % G or k.shape[1] != G:
        return False
    return 1 <= M * (H // G) <= 128


@torch.no_grad
def selected_target_mass_sm100(
    q_cluster: torch.Tensor,  # [C, M, H, 128] bf16
    valid: torch.Tensor,  # [C, M] bool
    k: torch.Tensor,  # [S, G, 128] bf16
    idx: torch.Tensor,  # [C, G, K] int, real key ids
    *,
    row_offsets=None,
    max_width=None,
    key_bases=None,
    aligned_widths=False,
) -> torch.Tensor:
    """Unnormalized selected-key attention mass [C, G, K] fp32."""
    C, M, H, D = q_cluster.shape
    S, G, _ = k.shape
    K = idx.shape[2] if row_offsets is None else max_width
    out = torch.empty_like(idx, dtype=torch.float32)
    if C == 0 or K == 0 or S == 0:
        return out.zero_()
    hpg = H // G
    k2 = k.contiguous().view(S * G, D)
    idx = idx.to(torch.int32).contiguous()
    valid_u8 = valid.contiguous().view(torch.uint8)
    dev = q_cluster.device
    num_ctas = min(get_num_sms(), C * G)
    cap = get_dev_cap_num()
    ids_all_valid = K % 256 == 0 if row_offsets is None else aligned_widths
    ckey = (cap, M, hpg, ids_all_valid, row_offsets is not None, key_bases is not None)
    if ckey not in _COMPILED:
        kern = SelectedTargetMassSm100(
            m_queries=M,
            hpg=hpg,
            arch_sm103=cap == 103,
            ids_all_valid=ids_all_valid,
        )
        cf, gf, kf = 2, 2, 256
        _COMPILED[ckey] = cute.compile(
            kern,
            to_cute_tensor(
                torch.empty(
                    cf, max(2, M), gf * hpg, D, dtype=q_cluster.dtype, device=dev
                )
            ),
            to_cute_tensor(
                torch.empty(cf, max(2, M), dtype=torch.uint8, device=dev),
                assumed_align=1,
                fully_dynamic=True,
            ),
            to_cute_tensor(torch.empty(2 * gf, D, dtype=k.dtype, device=dev)),
            to_cute_tensor(
                torch.empty(cf, gf, kf, dtype=torch.int32, device=dev), assumed_align=4
            ),
            to_cute_tensor(
                torch.empty(cf, gf, kf, dtype=torch.float32, device=dev),
                assumed_align=4,
            ),
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(1.0),
            Int32(cf),
            Int32(gf),
            Int32(2),
            Int32(kf),
            Int32(1),
            to_cute_tensor(
                torch.empty(3, dtype=torch.int32, device=dev), assumed_align=4
            )
            if row_offsets is not None
            else None,
            to_cute_tensor(
                torch.empty(3, dtype=torch.int32, device=dev), assumed_align=4
            )
            if key_bases is not None
            else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --ptxas-options=--opt-level=2",
        )
    elem = q_cluster.element_size()
    _COMPILED[ckey](
        q_cluster.detach(),
        valid_u8,
        k2.detach(),
        idx,
        out,
        q_cluster.stride(0) * elem,
        q_cluster.stride(1) * elem,
        q_cluster.stride(2) * elem,
        D**-0.5,
        C,
        G,
        S,
        K,
        num_ctas,
        row_offsets,
        key_bases,
    )
    return out
