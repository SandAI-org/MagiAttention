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

"""Filter SM100 score GEMM output into ordered candidate runs."""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float16, Float32, Int32, Int64
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import (
    ParamsBase,
    get_device_capacity,
    get_max_active_clusters,
    mlir_namedtuple,
)
from quack.epilogue.ops import EpiSmemBytes
from quack.gemm_sm100 import GemmSm100
from quack.gemm_tvm_ffi_utils import (
    make_fake_scheduler_args,
    make_fake_varlen_args,
    make_scheduler_args,
)
from quack.utils import elem_pointer
from quack.varlen_utils import VarlenArguments

from magi_attention.kernel.selection.row_select import _f32_to_bits


@mlir_namedtuple
class Args(NamedTuple):
    threshold: cute.Tensor
    cand: cute.Tensor
    count: cute.Tensor
    window: Optional[cute.Tensor]
    m: Int32
    n: Int32
    cap: Int32
    panels: Optional[cute.Tensor] = None


@dataclass
class Params(ParamsBase):
    threshold: cute.Tensor
    cand: cute.Tensor
    count: cute.Tensor
    window: Optional[cute.Tensor]
    m: Int32
    n: Int32
    cap: Int32
    panels: Optional[cute.Tensor] = None


@cutlass.cutlass_dsl.dsl_user_op
def _cttz(value: Int32, *, loc=None, ip=None) -> Int32:
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "{.reg .b32 r; brev.b32 r, $1; clz.b32 $0, r;}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.cutlass_dsl.dsl_user_op
def _or_lt(w: Int32, a: Float32, t: Float32, imm: int, *, loc=None, ip=None) -> Int32:
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(w).ir_value(loc=loc, ip=ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(t).ir_value(loc=loc, ip=ip),
            ],
            "{.reg .pred p; mov.b32 $0, $1; setp.lt.f32 p, $2, $3; @p or.b32 $0, $0, %d;}"
            % imm,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.struct
class Storage:
    scores: cute.struct.MemRange[Float32, 128 * 132]
    masks: cute.struct.MemRange[Int32, 128 * 4]


class MaskSmemFilter(GemmSm100):
    EpilogueArguments = Args
    EpilogueParams = Params

    def _setup_attributes(self, epi_args, varlen):
        super()._setup_attributes(epi_args, varlen)
        self.epi_tile = (
            cute.make_layout(self.cta_tile_shape_mnk[0]),
            cute.make_layout(128),
        )

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        return Params(*args)

    @staticmethod
    def epi_smem_bytes(args, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        return EpiSmemBytes(unstaged=128 * 132 * 4 + 128 * 4 * 4)

    def epi_get_smem_struct(self, p):
        return Storage

    def epi_get_smem_tensors(self, p, storage):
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
        p,
        smem,
        epi_tile,
        t2r,
        r2s,
        tile_coord,
        varlen,
        barrier,
        tidx,
        layout=None,
    ):
        return smem["scores"], smem["masks"]

    @cute.jit
    def epi_end_loop(
        self, p, tensors, epi_coord, acc, epi_tile, t2r, r2s, tile_coord, varlen, tidx
    ):
        bm, bn = self.cta_tile_shape_mnk[:2]
        assert bm == 128 and cute.size(acc) == 128
        coords = t2r.get_slice(tidx).partition_D(
            cute.flat_divide(cute.make_identity_tensor((bm, bn)), epi_tile)
        )
        coords = r2s.retile(coords[None, None, None, epi_coord[0], epi_coord[1]])
        sm, masksm = tensors
        row0 = coords[0][0]
        col0 = tile_coord[1] * bn + coords[0][1]
        col_base = Int32(0)
        m, n = p.m, p.n
        bitmap_base, bitmap_width = Int32(0), Int32(0)
        if cutlass.const_expr(p.panels is not None):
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
                word = _or_lt(word, acc[w * 32 + i], threshold, 1 << i)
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
                    base = cute.arch.atomic_add(elem_pointer(p.count, global_row), cnt)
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
                    bit = _cttz(mask)
                    pos = base + pre + cute.arch.popc(word & ((Int32(1) << bit) - 1))
                    if pos < p.cap:
                        score = sm[row, w * 32 + bit]
                        p.cand[global_row, pos] = (
                            (col_base + col0 + w * 32 + bit).to(Int64) << 32
                        ) | (_f32_to_bits(score).to(Int64) & Int64(0xFFFFFFFF))
                    mask &= mask - 1
                pre += cute.arch.popc(word)
        self.epilogue_barrier.arrive_and_wait()


@lru_cache(None)
def _compile_score_filter(has_window: bool, batched: bool, ragged: bool, fp16: bool):
    s = cute.sym_int
    ab_dtype = Float16 if fp16 else Float32

    def matrix(has_batch):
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
    args = Args(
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
    kernel = MaskSmemFilter(
        Float32,
        ab_dtype,
        (256, 256, 64 if fp16 else 32),
        (2, 1, 1),
        use_clc_persistence=True,
        use_pdl=False,
    )
    return cute.compile(
        kernel,
        matrix(batched and not ragged),
        matrix(batched),
        None,
        None,
        args,
        make_fake_scheduler_args(False, False, s()),
        make_fake_varlen_args(True, False, False, s()) if ragged else None,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def score_filter_gemm_sm100(
    a, b, threshold, candidates, count, cap, window, *, panels=None, cu_rows=None
):
    """Apply score filtering, optionally over equal-size pool batches.

    A batched call takes A [B, Q, F] and B [B, KV, F]; thresholds, candidate
    rows, and window bitmaps are flattened in [batch, Q] order.
    """
    fn = _compile_score_filter(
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
        Args(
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
        None,
    )
