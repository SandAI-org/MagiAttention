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

# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.

# mypy: disable-error-code="attr-defined"

# A reimplementation of https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_bwd_postprocess_kernel.h
# from Cutlass C++ to Cute-DSL.

import math
from typing import Callable, Optional, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import Float32, const_expr
from cutlass.cute.nvgpu import cpasync, warp

# isort: split
from quack import copy_utils, layout_utils, sm90_utils
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import ParamsBase

from . import cutedsl_utils, sm80_utils
from .cache_utils import get_jit_cache
from .dsl_compat import (
    LayoutEnum,
    LoadCacheMode,
    SmemAllocator,
    Tcgen05OperandMajorMode,
    WarpgroupOperandMajorMode,
    make_trivial_tiled_mma,
)
from .ffa_utils import make_fake_bwd_tensors
from .seqlen_info import SeqlenInfoQK
from .tile_scheduler import (
    SingleTileScheduler,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)


class FFABwdPostProcess:
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        arch: int,
        tile_m: int = 128,
        num_threads: int = 256,
        AtomLayoutMdQ: int = 1,
        dQ_swapAB: bool = False,
        use_2cta_instrs: bool = False,
        cluster_size: int = 1,  # for varlen offsets
        use_dense_dqacc_for_ranges: bool = False,
        accumulate: bool = False,
    ):
        """
        :param head_dim: head dimension
        :type head_dim: int
        :param tile_m: m block size
        :type tile_m: int
        :param accumulate: add the scaled accumulator onto the output instead of
            overwriting it.
        :type accumulate: bool
        """
        self.dtype = dtype
        self.accumulate = accumulate
        # Accumulate stages in fp32 so each update rounds once; SM80/SM90/SM120
        # stage in dtype and round twice.
        self.stage_dtype = Float32 if accumulate and arch // 10 in [10, 11] else dtype
        self.tile_m = tile_m
        assert arch // 10 in [
            8,
            9,
            10,
            11,
            12,
        ], "Only Ampere (8.x), Hopper (9.x), and Blackwell (10.x, 11.x, 12.x) are supported"
        self.arch = arch
        # padding head_dim to a multiple of 32 as k_block_size
        hdim_multiple_of = 32
        self.head_dim = head_dim
        self.tile_hdim = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        self.check_hdim_oob = head_dim != self.tile_hdim
        self.num_threads = num_threads
        self.AtomLayoutMdQ = AtomLayoutMdQ
        self.dQ_swapAB = dQ_swapAB
        self.use_2cta_instrs = use_2cta_instrs and arch // 10 == 10 and head_dim != 64
        self.cluster_size = cluster_size
        self.use_dense_dqacc_for_ranges = use_dense_dqacc_for_ranges

    def _check_tile(self) -> None:
        """Validate the kernel config (dtype, head dim, threads)."""
        if self.dtype not in [cutlass.Float16, cutlass.BFloat16, cutlass.Float32]:
            raise ValueError(
                f"Only Float16/BFloat16/Float32 is supported, got {self.dtype}"
            )
        if self.head_dim % 8 != 0:
            raise ValueError(f"head_dim must be a multiple of 8, got {self.head_dim}")
        if self.num_threads % 32 != 0:
            raise ValueError(
                f"num_threads must be a multiple of 32, got {self.num_threads}"
            )

    def _get_tiled_mma(self):
        if const_expr(self.arch // 10 in [8, 12]):
            num_mma_warps = self.num_threads // 32
            atom_layout_dQ = (
                (self.AtomLayoutMdQ, num_mma_warps // self.AtomLayoutMdQ, 1)
                if const_expr(not self.dQ_swapAB)
                else (num_mma_warps // self.AtomLayoutMdQ, self.AtomLayoutMdQ, 1)
            )
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(self.dtype, Float32, (16, 8, 16)),
                atom_layout_dQ,
                permutation_mnk=(atom_layout_dQ[0] * 16, atom_layout_dQ[1] * 16, 16),
            )
        elif const_expr(self.arch // 10 == 9):
            num_wg_mma = self.num_threads // 128
            atom_layout_dQ = (self.AtomLayoutMdQ, num_wg_mma // self.AtomLayoutMdQ)
            tiler_mn_dQ = (
                self.tile_m // atom_layout_dQ[0],
                self.tile_hdim // atom_layout_dQ[1],
            )
            tiled_mma = sm90_utils_basic.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                WarpgroupOperandMajorMode.K,  # These don't matter, we only care about the accum
                WarpgroupOperandMajorMode.K,
                Float32,
                atom_layout_mnk=(
                    atom_layout_dQ if not self.dQ_swapAB else atom_layout_dQ[::-1]
                )
                + (1,),
                tiler_mn=tiler_mn_dQ if not self.dQ_swapAB else tiler_mn_dQ[::-1],
            )
        else:
            cta_group = tcgen05.CtaGroup.ONE
            tiled_mma = make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                Tcgen05OperandMajorMode.MN,  # dS_major_mode
                Tcgen05OperandMajorMode.MN,  # Kt_major_mode
                Float32,
                cta_group,
                (self.tile_m, self.tile_hdim),
            )
        if const_expr(self.arch // 10 in [8, 9, 12]):
            assert self.num_threads == tiled_mma.size
        return tiled_mma

    def _setup_attributes(self):
        # ///////////////////////////////////////////////////////////////////////////////
        # GMEM Tiled copy:
        # ///////////////////////////////////////////////////////////////////////////////
        # Thread layouts for copies
        universal_copy_bits = 128
        async_copy_elems_accum = universal_copy_bits // Float32.width
        atom_async_copy_accum = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL),
            Float32,
            num_bits_per_copy=universal_copy_bits,
        )
        # We don't do bound checking for the gmem -> smem load so we just assert here.
        assert (
            self.tile_m * self.tile_hdim // async_copy_elems_accum
        ) % self.num_threads == 0
        self.g2s_tiled_copy_dQaccum = cute.make_tiled_copy_tv(
            atom_async_copy_accum,
            cute.make_layout(self.num_threads),
            cute.make_layout(async_copy_elems_accum),
        )
        num_s2r_copy_elems = 1 if const_expr(self.arch // 10 in [8, 12]) else 4
        if const_expr(self.arch // 10 in [8, 12]):
            self.s2r_tiled_copy_dQaccum = copy_utils.tiled_copy_1d(
                Float32, self.num_threads, num_s2r_copy_elems
            )
            self.sdQaccum_layout = cute.make_layout(self.tile_m * self.tile_hdim)
        elif const_expr(self.arch // 10 == 9):
            num_threads_per_warp_group = 128
            num_wg_mma = self.num_threads // 128
            self.s2r_tiled_copy_dQaccum = cute.make_tiled_copy_tv(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                ),
                cute.make_layout(
                    (num_threads_per_warp_group, num_wg_mma)
                ),  # thr_layout
                cute.make_layout(128 // Float32.width),  # val_layout
            )
            self.sdQaccum_layout = cute.make_layout(
                (self.tile_m * self.tile_hdim // num_wg_mma, num_wg_mma)
            )
        else:
            self.dQ_reduce_ncol = 32
            dQaccum_reduce_stage = self.tile_hdim // self.dQ_reduce_ncol
            assert self.num_threads == 128  # TODO: currently hard-coded
            self.s2r_tiled_copy_dQaccum = copy_utils.tiled_copy_1d(
                Float32, self.num_threads, num_s2r_copy_elems
            )
            self.sdQaccum_layout = cute.make_layout(
                (
                    self.tile_m * self.tile_hdim // dQaccum_reduce_stage,
                    dQaccum_reduce_stage,
                )
            )

        # s2r (stage dtype) and gmem (output dtype) copies share one thread-value
        # layout so each register keeps its coordinate.
        num_copy_elems = 128 // self.stage_dtype.width
        threads_per_row = math.gcd(128, self.tile_hdim) // num_copy_elems
        self.s2r_tiled_copy_dQ = copy_utils.tiled_copy_2d(
            self.stage_dtype, threads_per_row, self.num_threads, num_copy_elems
        )
        self.gmem_tiled_copy_dQ = copy_utils.tiled_copy_2d(
            self.dtype, threads_per_row, self.num_threads, num_copy_elems
        )
        # ///////////////////////////////////////////////////////////////////////////////
        # Shared memory layout: dQ
        # ///////////////////////////////////////////////////////////////////////////////
        # We can't just use kHeadDim here. E.g. if MMA shape is 64 x 96 but split across 2 WGs,
        # then setting kBlockKSmem to 32 will cause "Static shape_div failure".
        # We want to treat it as 64 x 48, so kBlockKSmem should be 16.
        mma_shape_n = self.tiled_mma.get_tile_size(1)
        if const_expr(self.arch // 10 in [8, 12]):
            sdQ_layout_atom = sm80_utils.get_smem_layout_atom(
                self.stage_dtype, mma_shape_n
            )
            self.sdQ_layout = cute.tile_to_shape(
                sdQ_layout_atom, (self.tile_m, self.tile_hdim), (0, 1)
            )
        elif const_expr(self.arch // 10 == 9):
            wg_d_dQ = num_wg_mma // self.AtomLayoutMdQ
            self.sdQ_layout = sm90_utils.make_smem_layout(
                self.stage_dtype,
                LayoutEnum.ROW_MAJOR,
                (self.tile_m, self.tile_hdim),
                major_mode_size=self.tile_hdim // wg_d_dQ,
            )
        else:
            # TODO: this is hard-coded for hdim 128
            self.sdQ_layout = sm100_utils_basic.make_smem_layout_epi(
                self.stage_dtype, LayoutEnum.ROW_MAJOR, (self.tile_m, self.tile_hdim), 1
            )

    @cute.jit
    def __call__(
        self,
        mdQaccum: cute.Tensor,
        mdQ: cute.Tensor,
        scale: cutlass.Float32,
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mQRanges: Optional[cute.Tensor],
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        if const_expr(
            mdQ.element_type not in [cutlass.Float16, cutlass.BFloat16, cutlass.Float32]
        ):
            raise TypeError("Only Float16, BFloat16 or Float32 is supported")
        if const_expr(mdQaccum is not None):
            if const_expr(mdQaccum.element_type not in [cutlass.Float32]):
                raise TypeError("dQaccum tensor must be Float32")

        self._check_tile()
        mdQaccum, mdQ = [
            cutedsl_utils.assume_tensor_aligned(t) for t in (mdQaccum, mdQ)
        ]

        self.tiled_mma = self._get_tiled_mma()
        self._setup_attributes()

        smem_size = max(
            cute.size_in_bytes(cutlass.Float32, self.sdQaccum_layout),
            cute.size_in_bytes(self.stage_dtype, self.sdQ_layout),
        )

        if const_expr(mQRanges is not None):
            assert mQRanges is not None  # mypy
            TileScheduler = SingleTileVarlenScheduler
            num_head = mdQ.shape[1]
            num_batch = mQRanges.shape[0]
            num_block = cute.ceil_div(mdQ.shape[0], self.tile_m)
        elif const_expr(mCuSeqlensQ is not None):
            assert mCuSeqlensQ is not None  # mypy
            TileScheduler = SingleTileVarlenScheduler
            num_head = mdQ.shape[1]
            num_batch = mCuSeqlensQ.shape[0] - 1
            num_block = cute.ceil_div(mdQ.shape[0], self.tile_m)
        else:
            TileScheduler = SingleTileScheduler  # type: ignore[assignment]
            num_head = mdQ.shape[2]
            num_batch = mdQ.shape[0]
            num_block = cute.ceil_div(mdQ.shape[1], self.tile_m)

        tile_sched_args = TileSchedulerArguments(
            num_block=num_block,
            num_head=num_head,
            num_batch=num_batch,
            num_splits=1,
            seqlen_k=0,
            headdim=mdQ.shape[2],
            headdim_v=0,
            total_q=mdQ.shape[0],
            tile_shape_mn=(self.tile_m, 1),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            mQRanges=mQRanges,
        )

        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        # grid_dim: (m_block, num_head, batch_size)
        self.kernel(
            mdQaccum,
            mdQ,
            mCuSeqlensQ,
            mSeqUsedQ,
            mQRanges,
            scale,
            self.tiled_mma,
            self.dQ_swapAB,
            self.sdQaccum_layout,
            self.sdQ_layout,
            self.g2s_tiled_copy_dQaccum,
            self.s2r_tiled_copy_dQaccum,
            self.s2r_tiled_copy_dQ,
            self.gmem_tiled_copy_dQ,
            tile_sched_params,
            TileScheduler,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            smem=smem_size,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mdQaccum: cute.Tensor,
        mdQ: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mQRanges: Optional[cute.Tensor],
        scale: cutlass.Float32,
        tiled_mma: cute.TiledMma,
        dQ_swapAB: cutlass.Constexpr,
        sdQaccum_layout: cute.Layout,
        sdQ_layout: cute.ComposedLayout,
        g2s_tiled_copy_dQaccum: cute.TiledCopy,
        s2r_tiled_copy_dQaccum: cute.TiledCopy,
        s2r_tiled_copy_dQ: cute.TiledCopy,
        gmem_tiled_copy_dQ: cute.TiledCopy,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
    ):
        # ///////////////////////////////////////////////////////////////////////////////
        # Get shared memory buffer
        # ///////////////////////////////////////////////////////////////////////////////
        smem = SmemAllocator()
        sdQaccum = smem.allocate_tensor(
            cutlass.Float32, sdQaccum_layout, byte_alignment=1024
        )
        sdQaccum_flat = cute.make_tensor(
            sdQaccum.iterator, cute.make_layout(cute.size(sdQaccum))
        )
        if const_expr(self.arch // 10 in [8, 9, 12]):
            sdQ = cute.make_tensor(
                cute.recast_ptr(sdQaccum.iterator, dtype=self.stage_dtype),
                sdQ_layout,
            )
        else:
            # extra stage dimension
            sdQ = cute.make_tensor(
                cute.recast_ptr(
                    sdQaccum.iterator, sdQ_layout.inner, dtype=self.stage_dtype
                ),
                sdQ_layout.outer,
            )[None, None, 0]
        sdQt = layout_utils.transpose_view(sdQ)

        # Thread index, block index
        tidx, _, _ = cute.arch.thread_idx()

        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()

        m_block, head_idx, batch_idx, _ = work_tile.tile_idx

        if work_tile.is_valid_tile:
            # ///////////////////////////////////////////////////////////////////////////////
            # Get the appropriate tiles for this thread block.
            # ///////////////////////////////////////////////////////////////////////////////

            seqlen = SeqlenInfoQK.create(
                batch_idx,
                mdQ.shape[1],
                0,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=None,
                mSeqUsedQ=mSeqUsedQ,
                mSeqUsedK=None,
                mQRanges=mQRanges,
                tile_m=self.tile_m * self.cluster_size,
                use_dense_dqacc_for_ranges=self.use_dense_dqacc_for_ranges,
            )
            if const_expr(not seqlen.has_cu_seqlens_q):
                mdQ_cur = mdQ[batch_idx, None, head_idx, None]
                mdQaccum_cur = mdQaccum[batch_idx, head_idx, None]
                head_dim = mdQ.shape[3]
            else:
                padded_offset_q = seqlen.padded_offset_q
                mdQ_cur = cute.domain_offset(
                    (seqlen.offset_q, 0), mdQ[None, head_idx, None]
                )
                mdQaccum_cur = cute.domain_offset(
                    (padded_offset_q * self.tile_hdim,), mdQaccum[head_idx, None]
                )
                head_dim = mdQ.shape[2]

                # HACK: Compiler doesn't seem to recognize that padding
                # by padded_offset_q * self.tile_hdim keeps alignment
                # since statically divisible by 4

                mdQaccum_cur_ptr = cute.make_ptr(
                    dtype=mdQaccum_cur.element_type,
                    value=mdQaccum_cur.iterator.toint(),
                    mem_space=mdQaccum_cur.iterator.memspace,
                    assumed_align=mdQaccum.iterator.alignment,
                )
                mdQaccum_cur = cute.make_tensor(mdQaccum_cur_ptr, mdQaccum_cur.layout)

            gdQaccum = cute.local_tile(
                mdQaccum_cur, (self.tile_m * self.tile_hdim,), (m_block,)
            )
            gdQ = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))

            seqlen_q = seqlen.seqlen_q

            if const_expr(self.arch // 10 == 10 and self.use_2cta_instrs):
                # 2-CTA: remap dQaccum layout into TMEM view before writing sdQ
                num_reduce_threads = self.num_threads
                thr_mma_dsk = tiled_mma.get_slice(tidx)
                dQacc_shape = thr_mma_dsk.partition_shape_C(
                    (self.tile_m, self.tile_hdim)
                )
                tdQtdQ = thr_mma_dsk.make_fragment_C(dQacc_shape)
                tdQtdQ = cute.make_tensor(tdQtdQ.iterator, tdQtdQ.layout)

                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(
                        tcgen05.copy.Repetition(self.dQ_reduce_ncol)
                    ),
                    Float32,
                )
                tiled_tmem_ld = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ)
                thr_tmem_ld = tiled_tmem_ld.get_slice(tidx)

                cdQ = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
                tdQcdQ = thr_mma_dsk.partition_C(cdQ)
                tdQcdQ_tensor = cute.make_tensor(tdQcdQ.iterator, tdQcdQ.layout)
                tdQrdQ = thr_tmem_ld.partition_D(tdQcdQ_tensor)

                tiled_copy_accum = s2r_tiled_copy_dQaccum
                g2s_thr_copy = tiled_copy_accum.get_slice(tidx)

                # S -> R
                tdQrdQ_fp32 = cute.make_rmem_tensor(tdQrdQ.shape, cutlass.Float32)
                tdQrdQ_s2r = cute.make_tensor(tdQrdQ_fp32.iterator, tdQrdQ_fp32.shape)

                smem_copy_atom = sm100_utils_basic.get_smem_store_op(
                    LayoutEnum.ROW_MAJOR,
                    self.stage_dtype,
                    cutlass.Float32,
                    tiled_tmem_ld,
                )
                r2s_tiled_copy = cute.make_tiled_copy(
                    smem_copy_atom,
                    layout_tv=tiled_tmem_ld.layout_dst_tv_tiled,
                    tiler_mn=tiled_tmem_ld.tiler_mn,
                )
                tdQsdQ_r2s = thr_tmem_ld.partition_D(thr_mma_dsk.partition_C(sdQ))
                tdQrdQ_r2s = cute.make_rmem_tensor(tdQsdQ_r2s.shape, self.stage_dtype)

                num_stages = cute.size(tdQrdQ_fp32, mode=[1])
                row_groups = 2
                assert num_stages % row_groups == 0
                assert num_reduce_threads % row_groups == 0
                stage_groups = num_stages // row_groups
                threads_per_row_group = num_reduce_threads // row_groups
                stage_loads = tuple(
                    (row_group, row_group) for row_group in range(row_groups)
                )
                stage_iters = tuple(
                    (row_group, row_group * threads_per_row_group)
                    for row_group in range(row_groups)
                )
                s2r_lane = tidx % threads_per_row_group
                s2r_buf = tidx // threads_per_row_group

                gdQaccum_layout_g2s = cute.make_layout(
                    shape=(self.tile_m * self.dQ_reduce_ncol, 1), stride=(1, 0)
                )
                sdQaccum_g2s = g2s_thr_copy.partition_D(sdQaccum)

                # G -> S
                for stage_group in cutlass.range_constexpr(stage_groups):
                    for stage_offset, smem_buf in stage_loads:
                        stage_idx = stage_group + stage_offset * stage_groups
                        gdQaccum_stage = cute.local_tile(
                            gdQaccum,
                            (self.tile_m * self.dQ_reduce_ncol,),
                            (stage_idx,),
                        )
                        gdQaccum_stage_g2s = cute.make_tensor(
                            gdQaccum_stage.iterator,
                            gdQaccum_layout_g2s,
                        )
                        tdQgdQ = g2s_thr_copy.partition_S(gdQaccum_stage_g2s)
                        cute.copy(
                            g2s_thr_copy,
                            tdQgdQ[None, None, 0],
                            sdQaccum_g2s[None, None, smem_buf],
                        )

                    cute.arch.fence_view_async_shared()
                    cute.arch.barrier(
                        barrier_id=6, number_of_threads=num_reduce_threads
                    )

                    # S -> R
                    for stage_offset, lane_offset in stage_iters:
                        stage_idx = stage_group + stage_offset * stage_groups
                        s2r_src_tidx = s2r_lane + lane_offset
                        s2r_thr_copy = tiled_copy_accum.get_slice(s2r_src_tidx)
                        sdQaccum_src = s2r_thr_copy.partition_S(sdQaccum)[
                            None, None, s2r_buf
                        ]

                        tdQrdQ_s2r_cpy = tdQrdQ_s2r[None, stage_idx, None, None]
                        tdQrdQ_r2s_cpy = cute.make_tensor(
                            tdQrdQ_s2r_cpy.iterator,
                            cute.make_layout(sdQaccum_src.shape),
                        )
                        cute.copy(s2r_thr_copy, sdQaccum_src, tdQrdQ_r2s_cpy)
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier(
                            barrier_id=7, number_of_threads=num_reduce_threads
                        )

                        # R -> S. Mode 1 of the r2s fragment enumerates the
                        # reduce stages; its nesting depends on the stage
                        # dtype's store op, so index it with the flat stage id.
                        tdQrdQ_r2s_stage = tdQrdQ_r2s[((None, 0), stage_idx, 0, 0)]
                        tdQrdQ_r2s_cpy = cute.make_tensor(
                            cute.recast_ptr(tdQrdQ_r2s_cpy.iterator),
                            tdQrdQ_r2s_stage.shape,
                        )
                        dQ_vec = tdQrdQ_r2s_cpy.load() * scale
                        tdQrdQ_r2s_stage.store(dQ_vec.to(self.stage_dtype))

                # R -> S
                cute.copy(
                    r2s_tiled_copy,
                    tdQrdQ_r2s[None, None, None, 0],
                    tdQsdQ_r2s[None, None, None, 0],
                )
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=8, number_of_threads=num_reduce_threads)
            else:
                # Step 1: load dQaccum from gmem to smem
                g2s_thr_copy_dQaccum = g2s_tiled_copy_dQaccum.get_slice(tidx)
                tdQgdQaccum = g2s_thr_copy_dQaccum.partition_S(gdQaccum)
                tdQsdQaccumg2s = g2s_thr_copy_dQaccum.partition_D(sdQaccum_flat)
                cute.copy(g2s_tiled_copy_dQaccum, tdQgdQaccum, tdQsdQaccumg2s)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()

                # Step 2: load dQ from smem to rmem
                s2r_thr_copy_dQaccum = s2r_tiled_copy_dQaccum.get_slice(tidx)
                tdQsdQaccum = s2r_thr_copy_dQaccum.partition_S(sdQaccum)
                tile_shape = (self.tile_m, self.tile_hdim)
                acc = None
                tiled_copy_t2r = None
                if const_expr(self.arch // 10 in [8, 9, 12]):
                    acc_shape = tiled_mma.partition_shape_C(
                        tile_shape if const_expr(not dQ_swapAB) else tile_shape[::-1]
                    )
                    acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
                    assert cute.size(acc) == cute.size(tdQsdQaccum)
                else:
                    thr_mma = tiled_mma.get_slice(0)  # 1-CTA
                    dQacc_shape = tiled_mma.partition_shape_C(
                        (self.tile_m, self.tile_hdim)
                    )
                    tdQtdQ = tiled_mma.make_fragment_C(dQacc_shape)
                    tdQcdQ = thr_mma.partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_hdim))
                    )
                    tmem_load_atom = cute.make_copy_atom(
                        tcgen05.copy.Ld32x32bOp(
                            tcgen05.copy.Repetition(self.dQ_reduce_ncol)
                        ),
                        Float32,
                    )
                    tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ)
                    thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                    tdQrdQ_t2r_shape = thr_copy_t2r.partition_D(tdQcdQ).shape
                    acc = cute.make_rmem_tensor(tdQrdQ_t2r_shape, Float32)
                tdQrdQaccum = cute.make_tensor(
                    acc.iterator, cute.make_layout(tdQsdQaccum.shape)
                )
                cute.autovec_copy(tdQsdQaccum, tdQrdQaccum)
                rdQ = cute.make_fragment_like(acc, self.stage_dtype)
                rdQ.store((acc.load() * scale).to(self.stage_dtype))

                # Step 3: Copy dQ from register to smem
                cute.arch.barrier()  # make sure all threads have finished loading dQaccum
                if const_expr(self.arch // 10 in [8, 9, 12]):
                    copy_atom_r2s_dQ = cutedsl_utils.get_smem_store_atom(
                        self.arch, self.stage_dtype, transpose=self.dQ_swapAB
                    )
                    tiled_copy_r2s_dQ = cute.make_tiled_copy_C(
                        copy_atom_r2s_dQ, tiled_mma
                    )
                else:
                    # copy_atom_r2s_dQ = sm100_utils_basic.get_smem_store_op(
                    #     LayoutEnum.ROW_MAJOR, self.dtype, Float32, tiled_copy_t2r,
                    # )
                    # tiled_copy_r2s_dQ = cute.make_tiled_copy_D(copy_atom_r2s_dQ, tiled_copy_t2r)
                    thr_layout_r2s_dQ = cute.make_layout(
                        (self.num_threads, 1)
                    )  # 128 threads
                    val_layout_r2s_dQ = cute.make_layout(
                        (1, 128 // self.stage_dtype.width)
                    )
                    copy_atom_r2s_dQ = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        self.stage_dtype,
                        num_bits_per_copy=128,
                    )
                    tiled_copy_r2s_dQ = cute.make_tiled_copy_tv(
                        copy_atom_r2s_dQ, thr_layout_r2s_dQ, val_layout_r2s_dQ
                    )
                thr_copy_r2s_dQ = tiled_copy_r2s_dQ.get_slice(tidx)
                cdQ = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
                if const_expr(self.arch // 10 in [8, 9, 12]):
                    taccdQrdQ = thr_copy_r2s_dQ.retile(rdQ)
                else:
                    taccdQcdQ_shape = thr_copy_r2s_dQ.partition_S(cdQ).shape
                    taccdQrdQ = cute.make_tensor(rdQ.iterator, taccdQcdQ_shape)
                taccdQsdQ = thr_copy_r2s_dQ.partition_D(
                    sdQ if const_expr(not self.dQ_swapAB) else sdQt
                )
                cute.copy(thr_copy_r2s_dQ, taccdQrdQ, taccdQsdQ)

            # Step 4: Copy dQ from smem to register to prepare for coalesced write to gmem
            cute.arch.barrier()  # make sure all smem stores are done
            gmem_thr_copy_dQ = gmem_tiled_copy_dQ.get_slice(tidx)
            s2r_thr_copy_dQ = s2r_tiled_copy_dQ.get_slice(tidx)
            tdQgdQ = gmem_thr_copy_dQ.partition_S(gdQ)
            tdQsdQ = s2r_thr_copy_dQ.partition_D(sdQ)
            tdQrdQ = cute.make_fragment_like(tdQsdQ, self.stage_dtype)
            # TODO: check OOB when reading from smem if kBlockM isn't evenly tiled
            cute.autovec_copy(tdQsdQ, tdQrdQ)

            # Step 5: Copy dQ from register to gmem
            tdQcdQ = gmem_thr_copy_dQ.partition_S(cdQ)
            tdQpdQ = cutedsl_utils.predicate_k(tdQcdQ, limit=head_dim)
            for rest_m in cutlass.range(cute.size(tdQrdQ.shape[1]), unroll_full=True):
                if tdQcdQ[0, rest_m, 0][0] < seqlen_q - m_block * self.tile_m:
                    if const_expr(self.accumulate):
                        tdQrdQ_old = cute.make_fragment_like(
                            tdQrdQ[None, rest_m, None], self.dtype
                        )
                        cute.copy(
                            gmem_tiled_copy_dQ,
                            tdQgdQ[None, rest_m, None],
                            tdQrdQ_old,
                            pred=tdQpdQ[None, rest_m, None],
                        )
                        tdQrdQ_out = cute.make_fragment_like(tdQrdQ_old, self.dtype)
                        tdQrdQ_out.store(
                            (
                                tdQrdQ[None, rest_m, None].load().to(Float32)
                                + tdQrdQ_old.load().to(Float32)
                            ).to(self.dtype)
                        )
                        cute.copy(
                            gmem_tiled_copy_dQ,
                            tdQrdQ_out,
                            tdQgdQ[None, rest_m, None],
                            pred=tdQpdQ[None, rest_m, None],
                        )
                    else:
                        cute.copy(
                            gmem_tiled_copy_dQ,
                            tdQrdQ[None, rest_m, None],
                            tdQgdQ[None, rest_m, None],
                            pred=tdQpdQ[None, rest_m, None],
                        )


def _compile_bwd_postprocess(
    dtype,
    hdim,
    block_size,
    num_threads,
    atom_layout,
    swap_ab,
    has_cuseqlens_q,
    has_ranges,
    has_seqused_q,
    use_2cta_instrs,
    cluster_size,
    arch,
    use_dense_dqacc_for_ranges,
    accumulate,
):
    """Compile bwd postprocess kernel using cute fake tensors."""
    is_varlen_q = has_cuseqlens_q or has_ranges
    (
        mQ,
        mK,
        mV,
        mO,
        mdO,
        mdQ,
        mdK,
        mdV,
        mLSE,
        mLSElog2,
        mPdPsum,
        mdQaccum,
        mdKaccum,
        mdVaccum,
    ) = make_fake_bwd_tensors(
        dtype, has_gqa=True, is_varlen_q=is_varlen_q, is_varlen_k=False
    )
    batch = mQ.shape[0] if not is_varlen_q else cute.sym_int()
    batchp1 = cute.sym_int()
    mCuSeqlensQ = (
        fake_tensor(cutlass.Int32, (batchp1,), divisibility=1)
        if has_cuseqlens_q
        else None
    )
    mQRanges = (
        fake_tensor(cutlass.Int32, (cute.sym_int(), 2), divisibility=1)
        if has_ranges
        else None
    )
    mSeqUsedQ = (
        fake_tensor(cutlass.Int32, (batch,), divisibility=1) if has_seqused_q else None
    )
    fa_bwd_post = FFABwdPostProcess(
        dtype,
        hdim,
        arch,
        block_size,
        num_threads,
        atom_layout,
        swap_ab,
        use_2cta_instrs=use_2cta_instrs,
        cluster_size=cluster_size,
        use_dense_dqacc_for_ranges=use_dense_dqacc_for_ranges,
        accumulate=accumulate,
    )
    return cute.compile(
        fa_bwd_post,
        mdQaccum,
        mdQ,
        cutlass.Float32(0.0),
        mCuSeqlensQ,
        mSeqUsedQ,
        mQRanges,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def bwd_postprocess(
    accum,
    output,
    scale,
    cu_seqlens,
    seqused,
    arch,
    dtype,
    hdim,
    block_size,
    num_threads,
    atom_layout,
    swap_ab,
    use_2cta_instrs=False,
    cluster_size=1,
    ranges=None,
    use_dense_dqacc_for_ranges=False,
    accumulate=False,
):
    """Backward postprocess: scale the fp32 accumulator and store it in the output dtype.

    With ``accumulate`` the scaled accumulator is added onto ``output`` in place.
    """
    compile_key = (
        dtype,
        hdim,
        block_size,
        num_threads,
        atom_layout,
        swap_ab,
        cu_seqlens is not None,
        ranges is not None,
        seqused is not None,
        use_2cta_instrs,
        cluster_size,
        arch,
        use_dense_dqacc_for_ranges,
        accumulate,
    )
    if compile_key not in bwd_postprocess.compile_cache:
        bwd_postprocess.compile_cache[compile_key] = _compile_bwd_postprocess(
            *compile_key
        )
    bwd_postprocess.compile_cache[compile_key](
        accum,
        output,
        scale,
        cu_seqlens,
        seqused,
        ranges,
    )


bwd_postprocess.compile_cache = get_jit_cache("bwd_post")


class FFABwdPostProcessRowMajor:
    """Cast a row-major fp32 accumulator to output dtype with 2D thread mapping."""

    def __init__(self, out_dtype, head_dim: int, accumulate: bool = False):
        self.out_dtype = out_dtype
        self.head_dim = head_dim
        self.accumulate = accumulate
        self.accum_stride = (head_dim + 15) // 16 * 16
        self.vec_elems = 128 // cutlass.Float32.width  # 16B fp32 vectors
        assert self.head_dim % self.vec_elems == 0
        self.vectors_per_row = self.head_dim // self.vec_elems

        self.threads_per_row = min(8, 1 << (self.vectors_per_row - 1).bit_length())
        self.num_threads = 256
        assert self.num_threads % self.threads_per_row == 0
        self.rows_per_cta = self.num_threads // self.threads_per_row
        self.vector_groups = (
            self.vectors_per_row + self.threads_per_row - 1
        ) // self.threads_per_row

    @cute.jit
    def __call__(
        self,
        mAccum: cute.Tensor,  # (num_head, total_padded * head_dim) fp32
        mOut: cute.Tensor,  # (total, num_head, head_dim) out dtype
        mRanges: cute.Tensor,  # (num_ranges, 2) int32
        max_seqlen: cutlass.Int32,  # upper bound on any range length
        scale: cutlass.Float32,
        stream: cuda.CUstream = None,
    ):
        num_head = mOut.shape[1]
        if const_expr(self.accumulate):
            grid = (cute.ceil_div(mOut.shape[0], self.rows_per_cta), 1, num_head)
        else:
            grid = (
                cute.ceil_div(max_seqlen, self.rows_per_cta) * mRanges.shape[0],
                1,
                num_head,
            )
        self.kernel(mAccum, mOut, mRanges, max_seqlen, scale).launch(
            grid=grid, block=[self.num_threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mAccum: cute.Tensor,
        mOut: cute.Tensor,
        mRanges: cute.Tensor,
        max_seqlen: cutlass.Int32,
        scale: cutlass.Float32,
    ):
        tidx = cute.arch.thread_idx()[0]
        block, range_idx, head_idx = (
            cute.arch.block_idx()[0],
            cute.arch.block_idx()[1],
            cute.arch.block_idx()[2],
        )
        if const_expr(not self.accumulate):
            # Range counts may exceed CUDA grid.y's 65,535 limit.
            blocks_per_range = cute.ceil_div(max_seqlen, self.rows_per_cta)
            range_idx = block // blocks_per_range
            block = block % blocks_per_range
        lane_in_row = tidx % self.threads_per_row
        row_in_cta = tidx // self.threads_per_row
        row_offset = block * self.rows_per_cta + row_in_cta
        row_start = cutlass.Int32(0)
        row_count = cutlass.Int32(mOut.shape[0])
        if const_expr(not self.accumulate):
            row_start = cutlass.Int32(mRanges[range_idx, 0])
            row_count = cutlass.Int32(mRanges[range_idx, 1]) - row_start
        if row_offset < row_count:
            row = row_start + row_offset
            gAcc_row = cute.local_tile(
                mAccum[head_idx, None], (self.accum_stride,), (row,)
            )
            gOut_row = mOut[row, head_idx, None]
            for group in cutlass.range_constexpr(self.vector_groups):
                vector = group * self.threads_per_row + lane_in_row
                if vector < self.vectors_per_row:
                    gAcc = cute.local_tile(gAcc_row, (self.vec_elems,), (vector,))
                    rAcc = cute.make_rmem_tensor((self.vec_elems,), cutlass.Float32)
                    cute.autovec_copy(gAcc, rAcc)

                    rOut = cute.make_rmem_tensor((self.vec_elems,), self.out_dtype)
                    gOut = cute.local_tile(gOut_row, (self.vec_elems,), (vector,))
                    acc_vec = rAcc.load() * scale
                    if const_expr(self.accumulate):
                        # Sum in fp32 so a bf16/fp16 output does not round twice.
                        cute.autovec_copy(gOut, rOut)
                        acc_vec = acc_vec + rOut.load().to(cutlass.Float32)
                    rOut.store(acc_vec.to(self.out_dtype))
                    cute.autovec_copy(rOut, gOut)


def _compile_bwd_postprocess_rowmajor(out_torch_dtype, head_dim: int, accumulate: bool):
    from magi_attention.utils.dtype import to_cute_dtype

    cache_key = (out_torch_dtype, head_dim, accumulate)
    # Module-level cache instance: the factory returns a fresh object per call,
    # so a local one only survives through the persistent disk layer.
    cache = bwd_postprocess_rowmajor.compile_cache
    if cache_key not in cache:
        out_dtype = to_cute_dtype(out_torch_dtype)
        obj = FFABwdPostProcessRowMajor(out_dtype, head_dim, accumulate)
        sym = cute.sym_int
        div = 128 // cutlass.Float32.width
        mAccum = fake_tensor(cutlass.Float32, (sym(), sym()), divisibility=div)
        mOut = fake_tensor(out_dtype, (sym(), sym(), head_dim), divisibility=div)
        mRanges = fake_tensor(cutlass.Int32, (sym(), 2), divisibility=1)
        cache[cache_key] = cute.compile(
            obj,
            mAccum,
            mOut,
            mRanges,
            cutlass.Int32(0),
            cutlass.Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return cache[cache_key]


def bwd_postprocess_rowmajor(
    accum: torch.Tensor,
    output: torch.Tensor,
    ranges: torch.Tensor,
    max_seqlen: int,
    scale: float,
    accumulate: bool = False,
) -> None:
    """Row-major accumulator -> output dtype (non-deterministic range path).

    With ``accumulate`` the scaled accumulator is added onto ``output`` in place
    for every row in ``[0, total)``; ``accum`` must be zero outside ``ranges``.
    """
    compiled = _compile_bwd_postprocess_rowmajor(
        output.dtype, output.shape[-1], accumulate
    )
    compiled(accum, output, ranges, max_seqlen, scale)


bwd_postprocess_rowmajor.compile_cache = get_jit_cache("bwd_post_rowmajor")


class FFABwdGradHoleCleanup:
    """Zero gradient rows not covered by any range."""

    def __init__(self, dtype, row_elems: int, ranges_sorted: bool):
        self.dtype = dtype
        self.row_elems = row_elems
        self.ranges_sorted = ranges_sorted
        self.vec_elems = 128 // dtype.width
        assert (
            row_elems % self.vec_elems == 0
        ), "flattened (heads * head_dim) row must be 16B-divisible"
        self.vectors_per_row = row_elems // self.vec_elems
        self.num_threads = 128

    @cute.jit
    def __call__(
        self,
        mGrad: cute.Tensor,  # (total_rows, row_elems) grad dtype, row-major
        mRanges: cute.Tensor,  # (num_ranges, 2) int32, sorted + disjoint
        stream: cuda.CUstream = None,
    ):
        self.kernel(mGrad, mRanges).launch(
            grid=(cute.ceil_div(mGrad.shape[0], self.num_threads), 1, 1),
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mGrad: cute.Tensor, mRanges: cute.Tensor):
        tidx = cute.arch.thread_idx()[0]
        row = cutlass.Int32(cute.arch.block_idx()[0]) * self.num_threads + tidx
        num_ranges = cutlass.Int32(mRanges.shape[0])
        in_bounds = row < cutlass.Int32(mGrad.shape[0])

        if const_expr(self.ranges_sorted):
            # Fixed 32-step binary search over range starts
            lo = cutlass.Int32(0)
            hi = num_ranges if in_bounds else cutlass.Int32(0)
            for _ in cutlass.range_constexpr(32):
                active = lo < hi
                mid = (lo + hi) >> 1
                start_mid = cutlass.Int32(0)
                if active:
                    start_mid = cutlass.Int32(mRanges[mid, 0])
                go_right = start_mid <= row
                lo_next = mid + 1 if go_right else lo
                hi_next = hi if go_right else mid
                lo = lo_next if active else lo
                hi = hi_next if active else hi

            prev_end = cutlass.Int32(mRanges[cutlass.max(lo - 1, 0), 1])
            outside_prev = row >= prev_end
            is_hole = cutlass.Boolean(True) if lo == 0 else outside_prev
            is_hole = is_hole if in_bounds else cutlass.Boolean(False)
        else:
            # Linear scan for unsorted disjoint ranges
            covered = cutlass.Boolean(False)
            for range_idx in cutlass.range(num_ranges, unroll=1):
                start = cutlass.Int32(mRanges[range_idx, 0])
                end = cutlass.Int32(mRanges[range_idx, 1])
                in_range = row >= start and row < end
                covered = cutlass.Boolean(True) if in_range else covered
            is_hole = cutlass.Boolean(False) if covered else in_bounds

        if is_hole:
            zero_vec = cute.make_rmem_tensor((self.vec_elems,), self.dtype)
            zero_vec.fill(0.0)
            gRow = mGrad[row, None]
            for vector in cutlass.range_constexpr(self.vectors_per_row):
                gVec = cute.local_tile(gRow, (self.vec_elems,), (vector,))
                cute.autovec_copy(zero_vec, gVec)


def _compile_grad_hole_cleanup(torch_dtype, row_elems: int, ranges_sorted: bool):
    from magi_attention.utils.dtype import to_cute_dtype

    cache_key = (torch_dtype, row_elems, ranges_sorted)
    cache = bwd_grad_zero_holes.compile_cache
    if cache_key not in cache:
        dtype = to_cute_dtype(torch_dtype)
        obj = FFABwdGradHoleCleanup(dtype, row_elems, ranges_sorted)
        sym = cute.sym_int
        div = 128 // dtype.width
        mGrad = fake_tensor(dtype, (sym(), row_elems), divisibility=div)
        mRanges = fake_tensor(cutlass.Int32, (sym(), 2), divisibility=1)
        cache[cache_key] = cute.compile(
            obj,
            mGrad,
            mRanges,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return cache[cache_key]


def bwd_grad_zero_holes(
    grad: torch.Tensor, ranges: torch.Tensor, *, ranges_sorted: bool = True
) -> None:
    """Zero rows of a packed (total, heads, head_dim) grad outside all ranges."""
    g2d = grad.view(grad.shape[0], -1)
    compiled = _compile_grad_hole_cleanup(grad.dtype, g2d.shape[1], ranges_sorted)
    compiled(g2d, ranges)


bwd_grad_zero_holes.compile_cache = get_jit_cache("bwd_hole_cleanup")
