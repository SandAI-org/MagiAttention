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

"""Emit thresholded top-k candidates from a tiled score GEMM on SM100."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float16, Float32, Int32, Int64
from cutlass._mlir import ir as mlir
from quack import layout_utils
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import (
    ParamsBase,
    get_device_capacity,
    get_max_active_clusters,
    mlir_namedtuple,
)
from quack.gemm_base import EpiSmemBytes
from quack.gemm_sm100 import GemmSm100
from quack.gemm_tvm_ffi_utils import (
    make_fake_scheduler_args,
    make_fake_varlen_args,
    make_scheduler_args,
)
from quack.rounding import RoundingMode
from quack.varlen_utils import VarlenArguments, VarlenManager

from .cutedsl_utils import (
    count_trailing_zeros,
    f32_to_bits,
    or_if_less,
    tensor_atomic_add,
)


@mlir_namedtuple
class TopKCandidateArgs(NamedTuple):
    """Buffers and dimensions passed to the candidate epilogue."""

    threshold: cute.Tensor
    cand: cute.Tensor
    count: cute.Tensor
    window: Optional[cute.Tensor]
    m: Int32
    n: Int32
    cap: Int32
    panels: Optional[cute.Tensor] = None

    @property
    def mAuxOut(self) -> None:
        # QuACK 0.4 checks this field when scheduling a varlen custom epilogue.
        return None


@dataclass
class TopKCandidateParams(ParamsBase):
    """Lowered tensor views and scalars for the candidate epilogue."""

    threshold: cute.Tensor
    cand: cute.Tensor
    count: cute.Tensor
    window: Optional[cute.Tensor]
    m: Int32
    n: Int32
    cap: Int32
    panels: Optional[cute.Tensor] = None


@cute.struct
class TopKCandidateStorage:
    """One score tile and its candidate bitmasks."""

    scores: cute.struct.MemRange[Float32, 128 * 132]
    masks: cute.struct.MemRange[Int32, 128 * 4]


class FusedScoreTopKSm100(GemmSm100):
    """GEMM with an epilogue that writes thresholded index and score records."""

    EpilogueArguments = TopKCandidateArgs
    EpilogueParams = TopKCandidateParams
    rounding_mode = RoundingMode.RN

    def _setup_attributes(
        self, epi_args: TopKCandidateArgs, varlen: VarlenArguments | None
    ) -> None:
        """Use a 128-column epilogue tile for the candidate layout."""
        super()._setup_attributes(epi_args, varlen)
        self.epi_tile = (
            cute.make_layout(self.cta_tile_shape_mnk[0]),
            cute.make_layout(128),
        )

    def epi_to_underlying_arguments(
        self,
        args: TopKCandidateArgs,
        *,
        loc: mlir.Location | None = None,
        ip: mlir.InsertionPoint | None = None,
    ) -> TopKCandidateParams:
        """Lower the launch arguments to the epilogue parameter bundle."""
        return TopKCandidateParams(*args)

    @staticmethod
    def epi_smem_bytes(
        args: TopKCandidateArgs,
        cta_tile_shape_mnk: tuple[int, ...],
        epi_tile: cute.Tile,
        warp_shape_mnk: tuple[int, ...] | None = None,
    ) -> EpiSmemBytes:
        """Reserve shared memory for scores and candidate masks."""
        return EpiSmemBytes(unstaged=128 * 132 * 4 + 128 * 4 * 4)

    def epi_get_smem_struct(self, p: TopKCandidateParams) -> cute.struct:
        return TopKCandidateStorage

    def epi_get_smem_tensors(
        self, p: TopKCandidateParams, storage
    ) -> dict[str, cute.Tensor]:
        """View the generated storage as strided score and mask tiles."""
        return {
            "scores": storage.epi.scores.get_tensor(
                cute.make_layout((128, 128), stride=(132, 1))
            ),
            "masks": storage.epi.masks.get_tensor(
                cute.make_layout((4, 128), stride=(128, 1))
            ),
        }

    @cute.jit
    def epi_begin(
        self,
        p: TopKCandidateParams,
        smem: dict[str, cute.Tensor],
        epi_tile: cute.Tile,
        t2r: cute.TiledCopy | None,
        r2s: cute.TiledCopy,
        tile_coord: cute.Coord,
        varlen: VarlenManager,
        barrier: cutlass.pipeline.NamedBarrier,
        tidx: Int32,
        layout: cute.Layout | None = None,
    ) -> tuple:
        """Pass the shared tiles and copy layout to each epilogue iteration."""
        return smem["scores"], smem["masks"], epi_tile, t2r, r2s, tile_coord, tidx

    def epi_begin_loop(
        self,
        p: TopKCandidateParams,
        tensors: tuple,
        epi_coord: cute.Coord,
    ) -> tuple:
        sm, masksm, epi_tile, t2r, r2s, tile_coord, tidx = tensors
        bm, bn = self.cta_tile_shape_mnk[:2]
        coords = t2r.get_slice(tidx).partition_D(
            cute.flat_divide(cute.make_identity_tensor((bm, bn)), epi_tile)
        )
        coords = r2s.retile(coords[None, None, None, epi_coord[0], epi_coord[1]])
        row0 = coords[0][0]
        col0 = tile_coord[1] * bn + coords[0][1]
        return sm, masksm, row0, col0, tile_coord, tidx

    @cute.jit
    def epi_visit_subtile(
        self,
        p: TopKCandidateParams,
        tensors: tuple,
        acc: cute.Tensor,
        c: cute.Tensor | None,
    ) -> tuple:
        """Emit the tile's qualifying scores in column order within each row."""
        bm = self.cta_tile_shape_mnk[0]
        assert bm == 128 and cute.size(acc) == 128
        sm, masksm, row0, col0, tile_coord, tidx = tensors
        col_base = Int32(0)
        m, n = p.m, p.n
        bitmap_base, bitmap_width = Int32(0), Int32(0)
        if cutlass.const_expr(p.panels is not None):
            assert p.panels is not None
            panel = tile_coord[3]
            batch_base = p.panels[panel, 0]
            m = p.panels[panel, 1]
            col_base = p.panels[panel, 2]
            n = p.panels[panel, 3]
            bitmap_base = p.panels[panel, 4]
            bitmap_width = p.panels[panel, 5]
        else:
            batch_base = tile_coord[3] * m
        batch_row = tile_coord[0] * bm
        gr = batch_base + batch_row + row0
        valid = batch_row + row0 < m
        threshold = Float32(float("inf"))
        if valid:
            threshold = p.threshold[gr]
        # Copy acc to shared memory and extract the 4 threshold bitmask words
        # FIRST so all 128 FP32 accumulator registers die before window bounds
        # are loaded or evaluated (preventing register spills on SM100).
        dest = cute.make_tensor(
            sm.iterator + row0 * 132, cute.make_layout(cute.size(acc))
        )
        cute.autovec_copy(cute.coalesce(acc), dest)
        twords = []
        for w in cutlass.range_constexpr(4):
            word = Int32(0)
            for i in cutlass.range_constexpr(32):
                word = or_if_less(word, acc[w * 32 + i], threshold, 1 << i)
            twords.append(word)

        # Invert the less-than bitmap so NaNs remain candidates as well. A NaN
        # threshold can keep excess candidates; the exact overflow path handles it.
        for w in cutlass.range_constexpr(4):
            word = twords[w]
            length = cutlass.max(cutlass.min(n - col0 - 32 * w, Int32(32)), Int32(0))
            validword = Int32(
                cutlass.select_(length >= 32, Int32(-1), (Int32(1) << length) - 1)
            )
            if cutlass.const_expr(p.window is not None):
                assert p.window is not None
                if valid and col0 < n:
                    if cutlass.const_expr(p.panels is not None):
                        word_index = (
                            bitmap_base
                            + (batch_row + row0) * bitmap_width
                            + (col_base + col0) // 32
                            + w
                        )
                        validword = validword & (~p.window[word_index])
                    else:
                        validword = validword & (~p.window[gr, col0 // 32 + w])
            masksm[w, row0] = Int32(
                cutlass.select_(valid, (~word) & validword, Int32(0))
            )
        self.epilogue_barrier.arrive_and_wait()
        qi = tidx % 4
        rowm = []
        bases = []
        # Four lanes compact each row. Issue all row reservations before using
        # their results to overlap atomic latency with independent rows.
        for ir in cutlass.range_constexpr(4):
            row = tidx // 4 + ir * 32
            global_row = batch_base + batch_row + row
            words = []
            cnt = Int32(0)
            for w in cutlass.range_constexpr(4):
                word = masksm[w, row]
                words.append(word)
                cnt += cute.arch.popc(word)
            rowm.append(words)
            base = Int32(0)
            if qi == 0:
                if (batch_row + row < m) & (cnt > 0):
                    base = tensor_atomic_add(p.count, global_row, cnt)
            bases.append(base)
        for ir in cutlass.range_constexpr(4):
            row = tidx // 4 + ir * 32
            global_row = batch_base + batch_row + row
            base = cute.arch.shuffle_sync(bases[ir], offset=(tidx & 31) & 28)
            pre = Int32(0)
            for w in cutlass.range_constexpr(4):
                word = rowm[ir][w]
                mask = word & (Int32(0x03030303) << (2 * qi))
                while mask != 0:
                    bit = count_trailing_zeros(mask)
                    pos = base + pre + cute.arch.popc(word & ((Int32(1) << bit) - 1))
                    if pos < p.cap:
                        score = sm[row, w * 32 + bit]
                        p.cand[global_row, pos] = (
                            (col_base + col0 + w * 32 + bit).to(Int64) << 32
                        ) | (f32_to_bits(score).to(Int64) & Int64(0xFFFFFFFF))
                    mask &= mask - 1
                pre += cute.arch.popc(word)
        self.epilogue_barrier.arrive_and_wait()
        return ()


def _compile_score_gemm(
    kernel: FusedScoreTopKSm100,
    *compile_args: object,
    batched: bool,
    ragged: bool,
) -> Callable[..., None]:
    """Compile a launcher across the QuACK layout and TVM-FFI stream ABIs."""
    legacy_quack = not hasattr(GemmSm100, "rotate_batch_last")
    gemm = kernel
    if legacy_quack:
        # QuACK 0.4.1 reads batch-last operands. Keep packed ragged A rank 2.
        @cute.jit
        def legacy_gemm(a, b, d, c, epilogue, scheduler, varlen, stream):
            if cutlass.const_expr(batched):
                b = layout_utils.select(b, [1, 2, 0])
                if cutlass.const_expr(not ragged):
                    a = layout_utils.select(a, [1, 2, 0])
            elif cutlass.const_expr(not ragged):
                a = layout_utils.expand(a, 2, 1)
                b = layout_utils.expand(b, 2, 1)
            kernel(a, b, d, c, epilogue, scheduler, varlen, stream)

        gemm = legacy_gemm

    compiled = cute.compile(
        gemm,
        *compile_args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    if legacy_quack:
        # CuTeDSL 4.4.2 omits the wrapper's environment stream from the ABI.
        return compiled

    def launch(*args: object) -> None:
        # The direct QuACK 0.6.5 entry point retains the stream placeholder.
        compiled(*args, None)

    return launch


@lru_cache(None)
def _compile_fused_score_topk(
    has_window: bool, batched: bool, ragged: bool, fp16: bool
) -> Callable[..., None]:
    """Compile the candidate GEMM for the requested score layout."""
    s = cute.sym_int
    ab_dtype = Float16 if fp16 else Float32

    def matrix(has_batch: bool) -> cute.Tensor | None:
        shape = (s(), s(), s()) if has_batch else (s(), s())
        return make_fake_tensor(
            ab_dtype, shape, leading_dim=len(shape) - 1, divisibility=8 if fp16 else 4
        )

    w = (
        make_fake_tensor(Int32, (s(), s()), leading_dim=1, divisibility=1)
        if has_window
        else None
    )
    if ragged:
        w = make_fake_tensor(Int32, (s(),), leading_dim=0, divisibility=1)
    args = TopKCandidateArgs(
        make_fake_tensor(Float32, (s(),), leading_dim=0, divisibility=1),
        make_fake_tensor(Int64, (s(), s()), leading_dim=1, divisibility=2),
        make_fake_tensor(Int32, (s(),), leading_dim=0, divisibility=1),
        w,
        Int32(0),
        Int32(0),
        Int32(0),
        make_fake_tensor(Int32, (s(), 6), leading_dim=1, divisibility=1)
        if ragged
        else None,
    )
    kernel = FusedScoreTopKSm100(
        Float32,
        ab_dtype,
        (256, 256, 64 if fp16 else 32),
        (2, 1, 1),
        use_clc_persistence=True,
        use_pdl=False,
    )
    return _compile_score_gemm(
        kernel,
        matrix(batched and not ragged),
        matrix(batched),
        None,
        None,
        args,
        make_fake_scheduler_args(False, False, s()),
        make_fake_varlen_args(True, False, False, s()) if ragged else None,
        batched=batched,
        ragged=ragged,
    )


def fused_score_topk_sm100(
    a: torch.Tensor,
    b: torch.Tensor,
    threshold: torch.Tensor,
    candidates: torch.Tensor,
    count: torch.Tensor,
    cap: int,
    window: torch.Tensor | None,
    *,
    panels: torch.Tensor | None = None,
    cu_rows: torch.Tensor | None = None,
) -> None:
    """Compute score tiles and store candidates above each row's threshold.

    Args:
        a: Query features, as one matrix, a batch, or packed ragged rows.
        b: Key features with the same feature dimension as a.
        threshold: FP32 score threshold per query row.
        candidates: Int64 output records containing key indices and score bits.
        count: Zero-initialized candidate counter per query row.
        cap: Maximum number of candidate records retained per row.
        window: Optional bitmap of excluded keys.
        panels: Optional ragged panel metadata describing row and mask offsets.
        cu_rows: Cumulative query-row counts for the ragged panels.
    """
    fn = _compile_fused_score_topk(
        window is not None, b.ndim == 3, panels is not None, a.dtype == torch.float16
    )
    sched = make_scheduler_args(
        get_max_active_clusters(2, device_capacity=get_device_capacity(a.device)),
        8,
        None,
        None,
    )
    fn(
        a,
        b,
        None,
        None,
        TopKCandidateArgs(
            threshold,
            candidates,
            count,
            window,
            Int32(a.shape[-2]),
            Int32(b.shape[-2]),
            Int32(cap),
            panels,
        ),
        sched,
        VarlenArguments(mCuSeqlensM=cu_rows) if panels is not None else None,
    )
