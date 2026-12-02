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

"""Differentiate sparse attention with an explicit backward layout or LSE gradient."""

import torch

from magi_attention.common.enum import AttnSinkLayout
from magi_attention.functional.flex_flash_attn import (
    _flex_flash_attn_backward,
    _flex_flash_attn_forward,
    _out_for_bwd_with_lse_grad,
    merge_ranges,
)

# IndexSparse always runs on the (128, 128) tile; see flex_flash_attn_func.
INDEX_SPARSE_TILE_SIZE = 128


class RangeAttentionWithBackwardLayout(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor | None,
        sink_layout: AttnSinkLayout,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
        attn_type_map: torch.Tensor | None,
        softmax_scale: float | None,
        softcap: float,
        deterministic: bool,
        sm_margin: int,
        disable_fwd_atomic_reduction: bool,
        disable_bwd_dkv_atomic_reduction: bool,
        disable_bwd_dq_atomic_reduction: bool,
        ref_block_size: tuple[int, int] | None,
        max_seqlen_q: int | None,
        range_merge: bool,
        swap_ab: bool,
        pack_gqa: bool,
        cat_gqa: bool,
        sparse_load: bool,
        sparse_k_block_size: int,
        swap_bwd_qk_loop: bool,
        bwd_q_ranges: torch.Tensor,
        bwd_k_ranges: torch.Tensor,
        bwd_attn_type_map: torch.Tensor | None,
    ):
        softmax_scale = (
            q.shape[-1] ** (-0.5) if softmax_scale is None else softmax_scale
        )
        if sparse_load:
            if not range_merge:
                raise RuntimeError(
                    "When using sparse load, range merge must be enabled."
                )
            # Mirror magi_attention's block_sparse auto-flags: sparse paths run
            # on the (128, 128) tile, merged q_ranges never overlap, and the
            # tile -> range lookup assumes PackGQA. kbs stays at the host-side
            # value (default 1 = CpAsync); never read it back from k_ranges.
            disable_fwd_atomic_reduction = True
            ref_block_size = (128, 128)
            if not pack_gqa and not cat_gqa and k.size(1) == 1:
                pack_gqa = True

        if range_merge:
            (
                merge_q_ranges,
                fwd_q_ranges,
                fwd_k_ranges,
                fwd_attn_type_map,
                fwd_qk_map,
                fwd_unique_count,
            ) = merge_ranges(q_ranges, k_ranges, attn_type_map=attn_type_map)
        else:
            fwd_q_ranges = q_ranges
            fwd_k_ranges = k_ranges
            fwd_attn_type_map = attn_type_map
            merge_q_ranges = None
            fwd_qk_map = None
            fwd_unique_count = None

        out, meta = _flex_flash_attn_forward(
            q=q,
            k=k,
            v=v,
            sink=sink,
            sink_layout=sink_layout,
            out=None,
            lse=None,
            q_ranges=fwd_q_ranges,
            k_ranges=fwd_k_ranges,
            attn_type_map=fwd_attn_type_map,
            softmax_scale=softmax_scale,
            softcap=softcap,
            out_type=q.dtype if disable_fwd_atomic_reduction else torch.float32,
            disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
            deterministic=deterministic,
            sm_margin=sm_margin,
            ref_block_size=ref_block_size,
            max_outer_range_width=max_seqlen_q,
            range_merge=range_merge,
            merge_q_ranges=merge_q_ranges,
            fwd_qk_map=fwd_qk_map,
            fwd_unique_count=fwd_unique_count,
            swap_ab=swap_ab,
            pack_gqa=pack_gqa,
            block_sparse=sparse_load,
            sparse_k_block_size=sparse_k_block_size,
            return_max_logits=False,
            max_logits=None,
        )
        out = out.to(q.dtype)
        ctx.save_for_backward(
            q, k, v, sink, out, meta.lse, bwd_q_ranges, bwd_k_ranges, bwd_attn_type_map
        )
        ctx.sink_layout = sink_layout
        ctx.softmax_scale = softmax_scale
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        ctx.range_merge = range_merge
        ctx.swap_bwd_qk_loop = swap_bwd_qk_loop
        ctx.pack_gqa = pack_gqa
        ctx.cat_gqa = cat_gqa
        ctx.sparse_load = sparse_load
        ctx.sparse_k_block_size = sparse_k_block_size

        # Mirror magi_attention's backward atomic-reduction choices for sparse
        # masks: InnerLoopQ accumulates dKV on the outside (safe once GQA heads
        # share a tile), InnerLoopK accumulates dQ on the outside.
        if sparse_load:
            _gqa_safe = q.size(1) == k.size(1) or pack_gqa or cat_gqa
            if swap_bwd_qk_loop is not True and _gqa_safe:
                disable_bwd_dkv_atomic_reduction = True
        ctx.disable_bwd_dkv_atomic_reduction = disable_bwd_dkv_atomic_reduction
        ctx.disable_bwd_dq_atomic_reduction = (
            disable_bwd_dq_atomic_reduction or swap_bwd_qk_loop is True
        )
        return out, meta.lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse: torch.Tensor):
        (
            q,
            k,
            v,
            sink,
            out,
            lse,
            bwd_q_ranges,
            bwd_k_ranges,
            bwd_attn_type_map,
        ) = ctx.saved_tensors
        out = _out_for_bwd_with_lse_grad(out, dout, dlse)
        if ctx.range_merge:
            (
                merge_k_ranges,
                bwd_k_ranges,
                bwd_q_ranges,
                bwd_attn_type_map,
                bwd_kq_map,
                bwd_unique_count,
            ) = merge_ranges(
                bwd_k_ranges, bwd_q_ranges, attn_type_map=bwd_attn_type_map
            )
        else:
            merge_k_ranges = None
            bwd_kq_map = None
            bwd_unique_count = None
        dq, dk, dv, dsink = _flex_flash_attn_backward(
            dout=dout,
            q=q,
            k=k,
            v=v,
            sink=sink,
            sink_layout=ctx.sink_layout,
            out=out,
            lse=lse,
            dq=None,
            dk=None,
            dv=None,
            dsink=None,
            q_ranges=bwd_q_ranges,
            k_ranges=bwd_k_ranges,
            attn_type_map=bwd_attn_type_map,
            softmax_scale=ctx.softmax_scale,
            softcap=ctx.softcap,
            dq_type=q.dtype if ctx.disable_bwd_dq_atomic_reduction else torch.float32,
            dk_type=k.dtype if ctx.disable_bwd_dkv_atomic_reduction else torch.float32,
            dv_type=v.dtype if ctx.disable_bwd_dkv_atomic_reduction else torch.float32,
            disable_bwd_dkv_atomic_reduction=ctx.disable_bwd_dkv_atomic_reduction,
            disable_bwd_dq_atomic_reduction=ctx.disable_bwd_dq_atomic_reduction,
            deterministic=ctx.deterministic,
            sm_margin=ctx.sm_margin,
            range_merge=ctx.range_merge,
            merge_k_ranges=merge_k_ranges,
            bwd_kq_map=bwd_kq_map,
            bwd_unique_count=bwd_unique_count,
            bwd_inner_loop_k=bool(ctx.swap_bwd_qk_loop),
            pack_gqa=ctx.pack_gqa,
            cat_gqa=ctx.cat_gqa,
            block_sparse=ctx.sparse_load,
            sparse_k_block_size=ctx.sparse_k_block_size,
        )
        dq = dq.to(q.dtype)
        dk = dk.to(k.dtype)
        dv = dv.to(v.dtype)
        if sink is not None:
            assert dsink is not None
            dsink = dsink.to(sink.dtype)
        return (dq, dk, dv, dsink) + (None,) * (len(ctx.needs_input_grad) - 4)
