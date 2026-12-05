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

"""Emit thresholded top-k candidates from a tiled score GEMM on SM90."""

import inspect
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import quack.utils as quack_utils
import torch
from cutlass import Boolean, Float32, Int32, TFloat32, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute.atom import make_atom
from cutlass.cute.core import _pack_shape
from cutlass.cute.nvgpu.warpgroup.mma import (
    MmaOp,
    MmaTraits,
    OperandMajorMode,
    OperandSource,
)
from cutlass.cutlass_dsl import JitCompiledFunction
from cutlass.utils import LayoutEnum
from quack import layout_utils
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import (
    ParamsBase,
    get_device_capacity,
    get_max_active_clusters,
    mlir_namedtuple,
)
from quack.gemm_sm90 import GemmSm90
from quack.gemm_tvm_ffi_utils import make_fake_scheduler_args, make_scheduler_args
from quack.tile_scheduler import TileSchedulerOptions
from quack.varlen_utils import VarlenArguments, VarlenManager

from .cutedsl_utils import (
    count_trailing_zeros,
    f32_to_bits,
    or_if_less,
    or_if_less_s32,
    st_global_b64_if_nonzero,
)


class MmaTF32Trait(MmaTraits):
    """Warpgroup MMA traits for the TF32 atom."""


@dataclass(frozen=True)
class MmaTF32Op(MmaOp):
    """wgmma.m64nNk8 .tf32: fp32 operands in smem, truncated to TF32 by the hardware."""

    descriptive_name = "warpgroup TF32 MMA Operation"

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        instruction_shape: tuple[int, int] | tuple[int, int, int],
        a_src: OperandSource,
        a_major_mode: OperandMajorMode,
        b_major_mode: OperandMajorMode,
    ) -> None:
        """Configure the warpgroup instruction, with an eight-element K tile."""
        shape = tuple(instruction_shape)
        if len(shape) == 2:
            shape = (*shape, 8)
        super().__init__(
            TFloat32, TFloat32, acc_dtype, shape, a_src, a_major_mode, b_major_mode
        )
        assert self.shape_mnk[2] == 8, "tf32 wgmma has K = 8"

    def _make_trait(
        self,
        *,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
        **kwargs: object,
    ) -> MmaTF32Trait:
        """Build the SM90 MMA atom from the configured types and layouts."""
        shape_mnk = _pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM90Type.get(
            shape_mnk.type.attribute,
            self.a_major_mode._to_ir(),
            self.b_major_mode._to_ir(),
            self.a_dtype.mlir_type,
            self.b_dtype.mlir_type,
            self.acc_dtype.mlir_type,
            self.a_src._to_ir(),
        )
        return MmaTF32Trait(
            make_atom(ty, (Boolean(False).ir_value(loc=loc, ip=ip),), loc=loc, ip=ip)
        )


# Newer QuACK takes scale-factor and auxiliary-A operands in the kernel ABI.
_QUACK_HAS_SCALED_KERNEL = (
    "tma_atom_sfa" in inspect.signature(GemmSm90.kernel).parameters
)


class _ScoreGemmSm90(GemmSm90):
    """QuACK mainloop with the selector's unsigned byte or TF32 operands."""

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        operand_dtype: type[cutlass.Numeric],
        tile_shape_mnk: tuple[int, int] | tuple[int, int, int],
        cluster_shape_mnk: tuple[int, int, int],
        **kwargs,
    ) -> None:
        super().__init__(
            acc_dtype, operand_dtype, tile_shape_mnk, cluster_shape_mnk, **kwargs
        )
        self.operand_dtype = operand_dtype

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mD: Optional[cute.Tensor],
        mC: Optional[cute.Tensor],
        epilogue_args: tuple,
        scheduler_args: TileSchedulerOptions,
        varlen_args: Optional[VarlenArguments],
        stream: cuda.CUstream,
    ) -> None:
        """Launch on batch-last feature views using the selector MMA dtype."""

        # Older CuTe versions reconstruct uint8 tensors as signless bytes
        # through TVM FFI. TMA copies the same bytes, and MMA uses the
        # configured unsigned operand type.
        self.a_dtype = mA.element_type
        self.b_dtype = mB.element_type
        if const_expr(self.operand_dtype == cutlass.Uint8):
            if const_expr(self.a_dtype.width != 8 or self.b_dtype.width != 8):
                raise TypeError("The unsigned selector requires byte tensors")
            self.a_dtype = cutlass.Uint8
            self.b_dtype = cutlass.Uint8

        # Concat layout: interleave the non-contiguous dim (detected via leading_dim).
        mA, mB, mD, mC = [
            layout_utils.concat_to_interleave(mT, 1 - mT.leading_dim)
            if const_expr(name in self.concat_layout and mT is not None)
            else mT
            for name, mT in [("A", mA), ("B", mB), ("out", mD), ("C", mC)]
        ]

        # setup static attributes before smem/grid/tma computation
        self.d_dtype = mD.element_type if mD is not None else None
        self.c_dtype = mC.element_type if mC is not None else None
        self.a_smem_dtype = self.a_dtype
        self.b_smem_dtype = self.b_dtype
        self.a_tma_internal_dtype = None
        self.b_tma_internal_dtype = None
        self.sf_dtype = None
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_layout = LayoutEnum.from_tensor(mD) if mD is not None else None
        self.c_layout = LayoutEnum.from_tensor(mC) if mC is not None else None

        if const_expr(
            self.a_dtype != self.operand_dtype or self.a_dtype != self.b_dtype
        ):
            raise TypeError(
                f"Unexpected selector GEMM dtypes {self.a_dtype}, {self.b_dtype}"
            )

        if const_expr(varlen_args is None):
            varlen_args = VarlenArguments()
        assert (varlen_args.mAIdx is not None) == self.gather_A  # type: ignore[union-attr]
        varlen_m = varlen_args.mCuSeqlensM is not None  # type: ignore[union-attr]
        varlen_k = varlen_args.mCuSeqlensK is not None  # type: ignore[union-attr]

        self.varlen_m = varlen_m
        self.varlen_k = varlen_k
        self._setup_attributes(epilogue_args)

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, 0))
        (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
        ) = self.make_tma_load_atoms_and_tensors(
            mA, mB, a_smem_layout, b_smem_layout, varlen_k
        )

        self.num_tma_load_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        if const_expr(not self.gather_A):
            self.num_tma_load_bytes += cute.size_in_bytes(self.a_dtype, a_smem_layout)

        (
            tma_atom_d,
            tma_tensor_d,
            tma_atom_c,
            tma_tensor_c,
        ) = self.make_tma_epilogue_atoms_and_tensors(mD, mC, epilogue_args, varlen_m)

        epilogue_params = self.epi_to_underlying_arguments(epilogue_args)
        varlen_params = VarlenManager.to_underlying_arguments(varlen_args)

        self.epi_load_bytes_per_stage = self.epi_smem_bytes(
            epilogue_args,
            self.cta_tile_shape_mnk,
            self.epi_tile,
            self.epi_smem_warp_shape_mnk(),
        ).c_stage
        if const_expr(mC is not None):
            c_smem_layout = cute.slice_(self.epi_c_smem_layout_staged, (None, None, 0))
            self.epi_load_bytes_per_stage += cute.size_in_bytes(
                self.c_dtype, c_smem_layout
            )

        TileSchedulerCls = self.get_scheduler_class(varlen_m=varlen_m)
        tile_sched_args = self.get_scheduler_arguments(
            mA, mB, mD, scheduler_args, varlen_args, epilogue_args
        )
        tile_sched_params = TileSchedulerCls.to_underlying_arguments(tile_sched_args)
        grid = TileSchedulerCls.get_grid_shape(
            tile_sched_params, scheduler_args.max_active_clusters
        )

        epi_smem_size = (
            cute.cosize(self.epi_smem_layout_staged) if mD is not None else 0
        )
        epi_c_smem_size = (
            cute.cosize(self.epi_c_smem_layout_staged) if mC is not None else 0
        )

        @cute.struct
        class SharedStorage:
            ab_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            epi_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.epi_c_stage * 2
            ]
            sched_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.sched_stage * 2
            ]
            sched_data: cute.struct.MemRange[Int32, self.sched_stage * 4]
            sD: cute.struct.Align[
                cute.struct.MemRange[
                    self.d_dtype if self.d_dtype is not None else Int32, epi_smem_size
                ],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype if self.c_dtype is not None else Int32, epi_c_smem_size
                ],
                self.buffer_align_bytes,
            ]
            epi: self.epi_get_smem_struct(epilogue_params)  # type: ignore[valid-type]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        scale_operands = (
            (None, None, None, None) if const_expr(_QUACK_HAS_SCALED_KERNEL) else ()
        )
        scale_layouts = (None, None) if const_expr(_QUACK_HAS_SCALED_KERNEL) else ()
        auxiliary_a = (None, None, None) if const_expr(_QUACK_HAS_SCALED_KERNEL) else ()
        self.kernel(
            self.tiled_mma,
            tma_atom_a,
            tma_tensor_a if const_expr(not self.gather_A) else mA,
            tma_atom_b,
            tma_tensor_b,
            *scale_operands,
            tma_atom_d,
            tma_tensor_d,
            tma_atom_c,
            tma_tensor_c,
            epilogue_params,
            varlen_params,
            self.cluster_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            *scale_layouts,
            self.epi_smem_layout_staged,
            self.epi_c_smem_layout_staged,
            *auxiliary_a,
            tile_sched_params,
            TileSchedulerCls,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )
        return


class GemmU8Sm90(_ScoreGemmSm90):
    """QuACK's Hopper GEMM on uint8 x uint8 -> int32 (wgmma .u8, K = 32 per
    instruction; the default tile K of 128 bytes gives the 128B swizzle).
    QuACK accepts 8-bit operands as is; fp8_fast_accum=True disables its fp8
    slow-accumulation path (int32 accumulation is exact)."""

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        a_dtype: type[cutlass.Numeric],
        tile_shape_mnk: tuple[int, int] | tuple[int, int, int],
        cluster_shape_mnk: tuple[int, int, int],
        **kw,
    ) -> None:
        """Configure the parent GEMM for exact integer accumulation."""
        kw.setdefault("fp8_fast_accum", True)
        super().__init__(acc_dtype, a_dtype, tile_shape_mnk, cluster_shape_mnk, **kw)

    @cute.jit
    def mma(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_read_state: cutlass.pipeline.PipelineState,
        mma_fn: partial,
        acc: cute.Tensor,
        acc_slow: cute.Tensor | None,
        k_tile_cnt: Int32,
        warp_group_idx: Int32,
    ) -> cutlass.pipeline.PipelineState:
        """Run the WGMMA pipeline with integer accumulator registers."""
        # QuACK allocates 32-bit floating-point registers for its SM90 mainloop.
        # Integer WGMMA and the score epilogue use an integer view of the same registers.
        int_acc = cute.recast_tensor(acc, Int32)
        tiled_mma, _, fragment_a, fragment_b = mma_fn.args
        int_mma = partial(mma_fn.func, tiled_mma, int_acc, fragment_a, fragment_b)
        return GemmSm90.mma(
            self,
            ab_pipeline,
            ab_read_state,
            int_mma,
            int_acc,
            acc_slow,
            k_tile_cnt,
            warp_group_idx,
        )


class GemmTF32Sm90(_ScoreGemmSm90):
    """QuACK's Hopper GEMM with the TF32 atom (fp32 A/B in gmem; one MMA atom per warpgroup)."""

    cta_tile_shape_mnk: tuple[int, int, int]

    def _setup_tiled_mma(self) -> None:
        """Install the TF32 warpgroup atom and its compatible tile shape."""
        atom_m, atom_n, _ = self.atom_layout_mnk
        assert atom_n == 1, "the filter epilogue assumes one MMA atom along N"
        mma_op = MmaTF32Op(
            self.acc_dtype,
            (64, self.cta_tile_shape_mnk[1], 8),
            OperandSource.SMEM,
            self.a_layout.sm90_mma_major_mode(),
            self.b_layout.sm90_mma_major_mode(),
        )
        self.tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(mma_op), self.atom_layout_mnk
        )
        tile_k = self.cta_tile_shape_mnk[2] if self.cta_tile_shape_mnk[2] > 0 else 32
        assert tile_k % 8 == 0 and tile_k * 4 % 128 == 0
        self.cta_tile_shape_mnk = (
            self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[1],
            tile_k,
        )


@mlir_namedtuple
class TopKCandidateArgs(NamedTuple):
    """Launch buffers and dimensions for the candidate epilogue."""

    """Epilogue arguments (fake tensors at compile time, torch tensors at call time)."""

    mT: cute.Tensor  # [R] fp32 thresholds
    mCand: cute.Tensor  # [R * (cap + BN)] int64 candidates: key index << 32 | fp32 value bits
    mCount: cute.Tensor  # [R] int32, zero on entry: candidates per row (unclamped)
    mTileBase: cute.Tensor  # [num_n * R] int32: start of the (tile, row) run in the buffer
    mTileCnt: cute.Tensor  # [num_n * R] int32: its length
    cap: Int32  # candidate buffer width (the row stride is cap + BN)
    S: Int32  # number of keys (columns >= S of the last tile are not candidates)
    mSa: Optional[
        cute.Tensor
    ] = None  # [R] fp32 per-row (tile) scales of the u8 operands
    mSk: Optional[cute.Tensor] = None  # [S] fp32 per-key scales
    # [R * NWR] int32 excluded-key bitmap: bit j of word w of row r = key 32 w + j is never a
    # candidate.  NWR (words per row) = num_n * BN / 32.
    mWin: Optional[cute.Tensor] = None
    nwr: Int32 = Int32(0)


@dataclass
class TopKCandidateParams(ParamsBase):
    """Lowered candidate epilogue parameters."""

    mT: cute.Tensor
    mCand: cute.Tensor
    mCount: cute.Tensor
    mTileBase: cute.Tensor
    mTileCnt: cute.Tensor
    cap: Int32
    S: Int32
    mSa: Optional[cute.Tensor] = None
    mSk: Optional[cute.Tensor] = None
    mWin: Optional[cute.Tensor] = None
    nwr: Int32 = Int32(0)


@cute.jit
def _int_threshold(t: Float32, c: Float32) -> Int32:
    """The smallest integer n >= 0 with fl(float32(n) * c) >= t, c > 0 (the u8
    score of an accumulator n in a row / key block with scale product c): the
    score is monotone non-decreasing in n, so {acc : score >= t} = {acc >= n}.
    t <= 0 or NaN: 0 (every accumulator; a NaN threshold means a fallback
    row); t = +inf: INT_MAX (none).  Otherwise n starts at t / c (fp32) and
    moves down while its predecessor still reaches t, then up until it does."""
    n = Int32(0)
    if t == t:
        if t > 0:
            if t == Float32(float("inf")):
                n = Int32(2147483647)
            else:
                est = cutlass.min(t / c, Float32(2.0e9))
                n = est.to(Int32)
                if n < 0:
                    n = Int32(0)
                it = Int32(0)
                while (n > 0) & (it < 64):
                    if ((n - 1).to(Float32) * c) >= t:
                        n = n - 1
                        it = it + 1
                    else:
                        it = Int32(64)
                it = Int32(0)
                while ((n.to(Float32) * c) < t) & (it < 64):
                    n = n + 1
                    it = it + 1
    return n


class _TopKCandidateEpilogue:
    """Threshold score tiles and record the candidate runs for each row."""

    acc_dtype: type[cutlass.Numeric]
    cta_tile_shape_mnk: tuple[int, int, int]
    EpilogueArguments = TopKCandidateArgs
    EpilogueParams = TopKCandidateParams
    epi_mode = "wordasm"  # "none" / "pass1" / "wordnostore": measurement modes; "word": without inline asm
    records = True
    lowprec = False  # u8 operands: the accumulator is int32, the score is float(acc) * (sk[key block] * sa[row])

    def epi_to_underlying_arguments(
        self,
        args: TopKCandidateArgs,
        *,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> TopKCandidateParams:
        """Lower the launch arguments to the epilogue parameter bundle."""
        return TopKCandidateParams(
            args.mT,
            args.mCand,
            args.mCount,
            args.mTileBase,
            args.mTileCnt,
            args.cap,
            args.S,
            args.mSa,
            args.mSk,
            args.mWin,
            args.nwr,
        )

    @cute.jit
    def epilogue(
        self,
        params: TopKCandidateParams,
        epi_smem_tensors: dict[str, cute.Tensor],
        epi_pipeline: cutlass.pipeline.PipelineAsync | None,
        epi_store_pipeline: cutlass.pipeline.PipelineAsync | None,
        epi_read_state: cutlass.pipeline.PipelineState | None,
        epi_producer_state: cutlass.pipeline.PipelineState | None,
        *args: object,
        **kwargs: object,
    ) -> tuple[
        cutlass.pipeline.PipelineState | None, cutlass.pipeline.PipelineState | None
    ]:
        """Pass pipeline states through since candidate records are stored directly."""
        return epi_read_state, epi_producer_state

    @cute.jit
    def epi_visit_acc(
        self,
        params: TopKCandidateParams,
        acc: cute.Tensor,
        tiled_mma: cute.TiledMma,
        tile_coord_mnkl: cute.Coord,
        tidx: Int32,
    ) -> None:
        """Filter one accumulator tile against the row thresholds."""
        if const_expr(self.acc_dtype == Int32):
            acc = cute.recast_tensor(acc, Int32)
        if const_expr(self.epi_mode == "none"):
            return
        BM, BN = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
        NG = BN // 8  # 8-column groups of the wgmma accumulator
        NW = BN // 32  # 32-column words of the row mask
        MMA_M = cute.size(acc, mode=[1])
        if const_expr(
            cute.size(acc) != 4 * NG * MMA_M
            or cute.size(acc, mode=[2]) != 1
            or BN % 32 != 0
        ):
            raise ValueError(
                f"unexpected accumulator fragment {acc.layout} for a {BM}x{BN} tile"
            )
        # (row, col) of every accumulator element of this thread within the CTA tile
        tCcC = tiled_mma.get_slice(tidx).partition_C(
            cute.make_identity_tensor((BM, BN))
        )
        M = Int32(cute.size(params.mCount))
        S = params.S
        cap = params.cap
        row_stride = cap + BN
        m0 = tile_coord_mnkl[0] * BM
        n0 = tile_coord_mnkl[1] * BN
        tn = tile_coord_mnkl[1]
        lane = tidx % 32
        qi = lane % 4
        sh = 2 * qi  # this lane's columns within an 8-column group: 2*qi, 2*qi + 1
        # bit (8*g + 2*qi + b) of a mask word holds column 32*w + 8*g + 2*qi + b of the quad's row
        # columns >= S of the last tile are never candidates
        valid = []
        for w in cutlass.range_constexpr(NW):
            nv = cutlass.max(cutlass.min(S - n0 - 32 * w, Int32(32)), Int32(0))
            valid.append(cutlass.select_(nv >= 32, Int32(-1), (Int32(1) << nv) - 1))
        inf = Float32(float("inf"))
        rows = [(mi, h) for mi in range(MMA_M) for h in range(2)]
        asm_build = const_expr(
            self.epi_mode in ("wordasm", "wordasm2", "wordnorest", "wordnostore")
        )
        # pass 1 (all rows): the lane's candidate bits per 32-column word (built
        # at static bit positions 8*g + b, then shifted by 2*qi once per word),
        # the quad's row mask / count, one atomic per row (their latencies overlap)
        row_g, row_t, row_sa, row_valid = [], [], [], []
        row_c, row_m0 = (
            [],
            [],
        )  # lowprec: the scale product and the integer threshold of the row in this tile
        sk_t = Float32(1.0)
        if const_expr(self.lowprec):
            assert params.mSk is not None
            # the key scale is one value per key block = this tile's columns
            sk_t = params.mSk[cutlass.min(n0, S - 1)]
        row_win = []  # excluded-key words of the row in this tile
        for mi, h in rows:
            row = m0 + tCcC[((0, h, 0), mi, 0)][0]
            rvalid = row < M
            t = inf
            sa_r = Float32(1.0)
            wwords = []
            if const_expr(params.mWin is not None):
                assert params.mWin is not None
                wbase = row * params.nwr + (n0 >> 5)
                for w in cutlass.range_constexpr(NW):
                    wv = Int32(0)
                    if rvalid:
                        wv = params.mWin[wbase + w]
                    wwords.append(wv)
            if rvalid:
                t = params.mT[row]
                if const_expr(self.lowprec):
                    assert params.mSa is not None
                    sa_r = params.mSa[row]
            row_win.append(wwords)
            row_g.append(row)
            row_t.append(t)
            row_sa.append(sa_r)
            row_valid.append(rvalid)
            if const_expr(self.lowprec):
                c_r = sk_t * sa_r
                row_c.append(c_r)
                if const_expr(_INT_THRESHOLD):
                    row_m0.append(_int_threshold(t, c_r))
        lt_words: list[list[Int32]] = [[] for _ in rows]
        for w in cutlass.range_constexpr(NW):
            for r in cutlass.range_constexpr(len(rows)):
                mi, h = rows[r]
                t = row_t[r]
                lt = Int32(0)
                for g in cutlass.range_constexpr(4):
                    j = 4 * w + g
                    for b in cutlass.range_constexpr(2):
                        a = acc[((b, h, j), mi, 0)]
                        if const_expr(self.lowprec and _INT_THRESHOLD):
                            # score >= t  <=>  acc >= m0 (exact: the score is monotone in acc)
                            lt = or_if_less_s32(lt, a, row_m0[r], 1 << (8 * g + b))
                        elif const_expr(self.lowprec):
                            lt = or_if_less(
                                lt, a.to(Float32) * row_c[r], t, 1 << (8 * g + b)
                            )
                        elif asm_build:
                            lt = or_if_less(lt, a, t, 1 << (8 * g + b))
                        else:
                            lt = lt | ((a < t).to(Int32) << (8 * g + b))
                lt_words[r].append(lt)
        lane_words, row_masks, rbase = [], [], []
        for r in cutlass.range_constexpr(len(rows)):
            words, rowm = [], []
            for w in cutlass.range_constexpr(NW):
                x = (((~lt_words[r][w]) & 0x03030303) << sh) & valid[w]
                if const_expr(params.mWin is not None):
                    x = x & ~row_win[r][w]
                words.append(x)
                x = x | cute.arch.shuffle_sync_bfly(x, offset=1)
                x = x | cute.arch.shuffle_sync_bfly(x, offset=2)
                rowm.append(x)
            cnt = Int32(0)
            for w in cutlass.range_constexpr(NW):
                cnt = cnt + cute.arch.popc(rowm[w])
            base = Int32(0)
            row = row_g[r]
            if qi == 0:
                if row_valid[r]:
                    base = cute.arch.atomic_add(
                        quack_utils.elem_pointer(params.mCount, (row,)), cnt
                    )
                    if const_expr(self.records):
                        params.mTileBase[tn * M + row] = base
                        params.mTileCnt[tn * M + row] = cnt
            lane_words.append(words)
            row_masks.append(rowm)
            rbase.append(base)
        if const_expr(self.epi_mode == "pass1"):
            return
        # pass 2 (all rows): per 8-column group the lane's two accumulators are
        # static registers; their positions come from the quad's row mask
        # (popcount of the bits below the group).  Branch-free except for the
        # predicated store of each candidate (index << 32 | value bits).
        if const_expr(
            self.epi_mode
            in ("word", "wordnostore", "wordjunk", "wordasm", "wordasm2", "wordnorest")
        ):
            self._pass2_word(
                params,
                acc,
                rows,
                lane_words,
                row_masks,
                row_g,
                rbase,
                NW,
                n0,
                lane,
                cap,
                row_stride,
                row_c,
                S,
            )
            return
        lowm = [
            (Int32(1) << (8 * g + sh)) - 1 for g in range(4)
        ]  # row-mask bits below group g's lane columns
        for r in cutlass.range_constexpr(len(rows)):
            mi, h = rows[r]
            words = lane_words[r]
            rowm = row_masks[r]
            base = cute.arch.shuffle_sync(rbase[r], offset=lane & 28)
            # overflowing rows write into the BN-wide guard at the end of the row
            rb = row_g[r] * row_stride + cutlass.min(base, cap)
            pre = [Int32(0)]
            for w in cutlass.range_constexpr(NW):
                pre.append(pre[w] + cute.arch.popc(rowm[w]))
            for w in cutlass.range_constexpr(NW):
                mine = (
                    words[w] >> sh
                ) & 0x03030303  # this lane's bits: group g at bits 8*g, 8*g + 1
                for g in cutlass.range_constexpr(4):
                    j = 4 * w + g
                    bits = (mine >> (8 * g)) & 3
                    pa = rb + pre[w] + cute.arch.popc(rowm[w] & lowm[g])
                    pb = pa + (bits & 1)
                    col = (n0 + 32 * w + 8 * g + sh).to(cutlass.Int64) << 32
                    packed_a = col | (
                        f32_to_bits(Float32(acc[((0, h, j), mi, 0)])).to(cutlass.Int64)
                        & 0xFFFFFFFF
                    )
                    packed_b = (col + (Int32(1).to(cutlass.Int64) << 32)) | (
                        f32_to_bits(Float32(acc[((1, h, j), mi, 0)])).to(cutlass.Int64)
                        & 0xFFFFFFFF
                    )
                    if (bits & 1) != 0:
                        params.mCand[pa] = packed_a
                    if (bits & 2) != 0:
                        params.mCand[pb] = packed_b

    @cute.jit
    def _pass2_word(
        self,
        params: TopKCandidateParams,
        acc: cute.Tensor,
        rows: list[tuple[int, int]],
        lane_words: list[list[Int32]],
        row_masks: list[list[Int32]],
        row_g: list[Int32],
        rbase: list[Int32],
        NW: int,
        n0: Int32,
        lane: Int32,
        cap: Int32,
        row_stride: Int32,
        row_c: list[Float32],
        S: Int32,
    ) -> None:
        """Per 32-column word: the lane's lowest candidate bit, its position and
        its value (select tree over the word's 8 accumulators), straight-line
        for all words of the row (independent chains); the stores are
        predicated.  Further candidates of the same lane and word (rare per
        lane) are handled afterwards in one region per row."""
        nostore = const_expr(self.epi_mode == "wordnostore")
        sink = Int32(0)
        # per-thread junk slot past the rows' buffers (grid x threads entries)
        junk = (
            Int32(cute.size(params.mCount)) * row_stride
            + cute.arch.block_idx()[0] * 384
            + cute.arch.thread_idx()[0]
        )
        for r in cutlass.range_constexpr(len(rows)):
            mi, h = rows[r]
            words = lane_words[r]
            rowm = row_masks[r]
            base = cute.arch.shuffle_sync(rbase[r], offset=lane & 28)
            rb = row_g[r] * row_stride + cutlass.min(base, cap)
            pre = [Int32(0)]
            for w in cutlass.range_constexpr(NW):
                pre.append(pre[w] + cute.arch.popc(rowm[w]))
            rest = Int32(0)
            for w in cutlass.range_constexpr(NW):
                vals = [
                    acc[((b, h, 4 * w + g), mi, 0)] for g in range(4) for b in range(2)
                ]
                m = words[w]
                c = count_trailing_zeros(m) & 31
                pos = rb + pre[w] + cute.arch.popc(rowm[w] & ((Int32(1) << c) - 1))
                v = self._select8(vals, 2 * (c >> 3) + (c & 1))
                if const_expr(self.lowprec):
                    v = v.to(Float32) * row_c[r]
                packed = ((n0 + 32 * w + c).to(cutlass.Int64) << 32) | (
                    f32_to_bits(v).to(cutlass.Int64) & 0xFFFFFFFF
                )
                if nostore:
                    sink = sink + pos + f32_to_bits(v)
                elif const_expr(self.epi_mode == "wordjunk"):
                    # unconditional store: lanes without a candidate write their own junk slot
                    q = cutlass.select_(m != 0, pos, junk)
                    params.mCand[q] = packed
                elif const_expr(self.epi_mode == "wordasm2"):
                    st_global_b64_if_nonzero(
                        quack_utils.elem_pointer(params.mCand, (pos,)), packed, m
                    )
                else:
                    ptr = quack_utils.elem_pointer(params.mCand, (pos,))
                    if m != 0:
                        cute.arch.store(ptr, packed)
                rest = rest | (m & (m - 1))
            if const_expr(self.epi_mode == "wordnorest"):
                rest = Int32(0)
            if rest != 0:
                for w in cutlass.range_constexpr(NW):
                    vals = [
                        acc[((b, h, 4 * w + g), mi, 0)]
                        for g in range(4)
                        for b in range(2)
                    ]
                    m2 = words[w] & (words[w] - 1)
                    if m2 != 0:
                        # the second candidate of this lane and word (no loop)
                        c2 = count_trailing_zeros(m2)
                        pos2 = (
                            rb
                            + pre[w]
                            + cute.arch.popc(rowm[w] & ((Int32(1) << c2) - 1))
                        )
                        v2 = self._select8(vals, 2 * (c2 >> 3) + (c2 & 1))
                        if const_expr(self.lowprec):
                            v2 = v2.to(Float32) * row_c[r]
                        packed2 = ((n0 + 32 * w + c2).to(cutlass.Int64) << 32) | (
                            f32_to_bits(v2).to(cutlass.Int64) & 0xFFFFFFFF
                        )
                        if nostore:
                            sink = sink + pos2 + f32_to_bits(v2)
                        else:
                            params.mCand[pos2] = packed2
                        m3 = m2 & (m2 - 1)
                        if m3 != 0:
                            for _ in cutlass.range(cute.arch.popc(m3)):
                                c3 = count_trailing_zeros(m3)
                                m3 = m3 & (m3 - 1)
                                pos3 = (
                                    rb
                                    + pre[w]
                                    + cute.arch.popc(rowm[w] & ((Int32(1) << c3) - 1))
                                )
                                v3 = self._select8(vals, 2 * (c3 >> 3) + (c3 & 1))
                                if const_expr(self.lowprec):
                                    v3 = v3.to(Float32) * row_c[r]
                                packed3 = (
                                    (n0 + 32 * w + c3).to(cutlass.Int64) << 32
                                ) | (f32_to_bits(v3).to(cutlass.Int64) & 0xFFFFFFFF)
                                if nostore:
                                    sink = sink + pos3 + f32_to_bits(v3)
                                else:
                                    params.mCand[pos3] = packed3
        if nostore:
            if sink == 12345:
                params.mTileCnt[0] = sink

    @cute.jit
    def _select8(self, vals: list[Int32] | list[Float32], i: Int32) -> Int32 | Float32:
        """Select one of eight lane accumulator values."""
        b0 = (i & 1) != 0
        b1 = (i & 2) != 0
        b2 = (i & 4) != 0
        v0 = cutlass.select_(b0, vals[1], vals[0])
        v1 = cutlass.select_(b0, vals[3], vals[2])
        v2 = cutlass.select_(b0, vals[5], vals[4])
        v3 = cutlass.select_(b0, vals[7], vals[6])
        u0 = cutlass.select_(b1, v1, v0)
        u1 = cutlass.select_(b1, v3, v2)
        out = cutlass.select_(b2, u1, u0)
        # select_ returns a raw MLIR value: give it back its numeric type
        return Int32(out) if const_expr(self.lowprec) else Float32(out)


class FusedScoreTopKSm90(_TopKCandidateEpilogue, GemmTF32Sm90):
    """TF32 score GEMM with thresholded candidate output."""


class FusedScoreTopKU8Sm90(_TopKCandidateEpilogue, GemmU8Sm90):
    """Quantized score GEMM with scaled candidate output."""

    lowprec = True


# ---------------------------------------------------------------------------
# Compilation and host entry point
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _compile_fused_score_topk(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    pingpong: bool,
    epi_mode: str = "wordasm",
    cluster: Tuple[int, int, int] = (1, 1, 1),
    lowprec: bool = False,
    records: bool = True,
    dynamic: bool = False,
    window: bool = False,
) -> JitCompiledFunction:
    """Compile the candidate GEMM for the requested tile and score layout."""
    if lowprec:
        mA = fake_tensor(
            cutlass.Uint8,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            leading_dim=1,
            divisibility=16,
        )
        mB = fake_tensor(
            cutlass.Uint8,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            leading_dim=1,
            divisibility=16,
        )
    else:
        mA = fake_tensor(
            Float32,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            leading_dim=1,
            divisibility=4,
        )
        mB = fake_tensor(
            Float32,
            (cute.sym_int(), cute.sym_int(), cute.sym_int()),
            leading_dim=1,
            divisibility=4,
        )
    n_r, n_c, n_t = cute.sym_int(), cute.sym_int(), cute.sym_int()
    epi_args = TopKCandidateArgs(
        mT=fake_tensor(Float32, (n_r,), leading_dim=0, divisibility=4),
        mCand=fake_tensor(cutlass.Int64, (n_c,), leading_dim=0, divisibility=2),
        mCount=fake_tensor(Int32, (n_r,), leading_dim=0, divisibility=4),
        mTileBase=fake_tensor(Int32, (n_t,), leading_dim=0, divisibility=4),
        mTileCnt=fake_tensor(Int32, (n_t,), leading_dim=0, divisibility=4),
        cap=Int32(8192),
        S=Int32(1),
        mSa=fake_tensor(Float32, (n_r,), leading_dim=0, divisibility=4)
        if lowprec
        else None,
        mSk=fake_tensor(Float32, (cute.sym_int(),), leading_dim=0, divisibility=4)
        if lowprec
        else None,
        mWin=fake_tensor(Int32, (cute.sym_int(),), leading_dim=0, divisibility=1)
        if window
        else None,
        nwr=Int32(0),
    )
    sched = make_fake_scheduler_args(dynamic, False, cute.sym_int())
    if lowprec:
        gemm = FusedScoreTopKU8Sm90(
            Int32,
            cutlass.Uint8,
            (tile_m, tile_n, tile_k),
            cluster,
            pingpong=pingpong,
            is_persistent=True,
        )
    else:
        gemm = FusedScoreTopKSm90(
            Float32,
            Float32,
            (tile_m, tile_n, tile_k),
            cluster,
            pingpong=pingpong,
            is_persistent=True,
        )
    gemm.epi_mode = epi_mode
    gemm.records = records
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    fn = cute.compile(
        gemm,
        mA,
        mB,
        None,
        None,
        epi_args,
        sched,
        None,
        stream,
        options="--enable-tvm-ffi",
    )
    return fn


_INT_THRESHOLD = True
_DEFAULT_TILE = (128, 256, 32, False)
_DEFAULT_TILE_U8 = (
    192,
    128,
    128,
    False,
)
_DEFAULT_CLUSTER_U8 = (
    1,
    1,
    1,
)


_SWIZZLE = 8
_DYNAMIC = True
_SEMAPHORES: dict[tuple[torch.device, int], torch.Tensor] = {}


def _semaphore(dev: torch.device) -> torch.Tensor:
    """The dynamic scheduler's tile counter, one per (device, stream) so that
    launches on different streams never share it (atomicInc wraps it back to
    0 at the end of every launch; allocated by the first, eager call, so a
    captured CUDA graph reuses it)."""
    key = (dev, torch.cuda.current_stream(dev).cuda_stream)
    sem = _SEMAPHORES.get(key)
    if sem is None:
        sem = torch.zeros(1, dtype=torch.int32, device=dev)
        _SEMAPHORES[key] = sem
    return sem


def fused_score_topk_sm90(
    A: torch.Tensor,  # [R, K] fp32, already rounded to TF32, or uint8
    kf: torch.Tensor,  # [S, K] fp32, TF32-representable
    t: torch.Tensor,  # [R] fp32 thresholds
    cand: torch.Tensor,  # [R, cap + BN] int64: key index << 32 | fp32 value bits
    count: torch.Tensor,  # [R] int32, zeroed
    tile_base: torch.Tensor,  # [num_n, R] int32
    tile_cnt: torch.Tensor,  # [num_n, R] int32
    cap: int,
    tile: Tuple[int, int, int, bool] = _DEFAULT_TILE,
    epi_mode: str = "wordasm",
    cluster: Tuple[int, int, int] = (1, 1, 1),
    scales: Optional[
        Tuple[torch.Tensor, torch.Tensor]
    ] = None,  # (sa [R], sk [S]) fp32: u8 operands
    records: bool = True,  # False: tile_base / tile_cnt are not written (the CuTe selection does not read them)
    win: Optional[
        torch.Tensor
    ] = None,  # [R, num_n * BN / 32] int32 excluded-key bitmap
) -> None:
    """Compute score tiles and store candidates above each row's threshold.

    Args:
        A: Query features of shape `[queries, dim]`, rounded to TF32 or uint8.
        kf: Key features of shape `[keys, dim]`, in the same format as A.
        t: FP32 score threshold per query row.
        cand: Int64 output records containing key indices and score bits.
        count: Zero-initialized candidate counter per query row.
        tile_base: Output candidate offsets per key tile and query row.
        tile_cnt: Output candidate counts per key tile and query row.
        cap: Maximum number of candidate records retained per row.
        tile: GEMM tile as (M, N, K, pingpong).
        epi_mode: Candidate-filter epilogue variant.
        cluster: Thread-block cluster shape.
        scales: Optional per-query and per-key scales for uint8 operands.
        records: Write candidate offsets and counts for every tile.
        win: Optional bitmap of excluded keys.
    """
    R, K = A.shape
    S = kf.shape[0]
    tile_m, tile_n, tile_k, pingpong = tile
    lowprec = scales is not None
    if lowprec:
        assert A.dtype == torch.uint8 and kf.dtype == torch.uint8 and K % 128 == 0
    # Keep each cluster on distinct candidate rows.
    assert (
        cluster[1] == 1
    ), f"fused_score_topk_sm90: cluster {cluster!r} along N is not supported by the filter epilogue"
    assert A.stride(1) == 1 and kf.stride(1) == 1 and K % 32 == 0
    assert cand.dtype == torch.int64 and S < 2**31
    assert cand.numel() >= R * (cap + tile_n) + (
        132 * 384 if epi_mode == "wordjunk" else 0
    )
    assert tile_base.shape == (-(-S // tile_n), R) and tile_cnt.shape == tile_base.shape
    if win is not None:
        assert (
            epi_mode in ("wordasm", "word") and not lowprec
        ), "fused_score_topk_sm90: the excluded-key bitmap needs the fp32 word epilogue"
        assert (
            win.dtype == torch.int32
            and win.is_contiguous()
            and win.shape == (R, tile_base.shape[0] * tile_n // 32)
        ), f"fused_score_topk_sm90: win must be a contiguous int32 [{R}, {tile_base.shape[0] * tile_n // 32}]"
    fn = _compile_fused_score_topk(
        tile_m,
        tile_n,
        tile_k,
        pingpong,
        epi_mode,
        cluster,
        lowprec,
        records,
        _DYNAMIC,
        win is not None,
    )
    cap_dev = get_device_capacity(A.device)
    csize = cluster[0] * cluster[1] * cluster[2]
    sem = _semaphore(A.device) if _DYNAMIC else None
    sched = make_scheduler_args(
        get_max_active_clusters(csize, device_capacity=cap_dev), _SWIZZLE, sem, None
    )
    args = TopKCandidateArgs(
        t,
        cand.view(-1),
        count,
        tile_base.view(-1),
        tile_cnt.view(-1),
        Int32(cap),
        Int32(S),
        scales[0] if scales is not None else None,
        scales[1] if scales is not None else None,
        win.view(-1) if win is not None else None,
        Int32(win.shape[1] if win is not None else 0),
    )
    fn(
        A[None].permute(1, 2, 0),
        kf[None].permute(1, 2, 0),
        None,
        None,
        args,
        sched,
        None,
    )
