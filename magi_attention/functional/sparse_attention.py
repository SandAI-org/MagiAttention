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

from magi_attention.common import AttnForwardMeta
from magi_attention.common.enum import AttnSinkLayout
from magi_attention.functional.flex_flash_attn import (
    _flex_flash_attn_backward,
    _flex_flash_attn_forward,
    merge_ranges,
)
from magi_attention.utils.sparse_utils import invert_index_sparse_indices

# IndexSparse always runs on the (128, 128) tile; see flex_flash_attn_func.
INDEX_SPARSE_TILE_SIZE = 128


def _out_for_bwd_with_lse_grad(
    out: torch.Tensor,
    dout: torch.Tensor,
    dlse: torch.Tensor | None,
) -> torch.Tensor:
    if dlse is None:
        return out

    # Existing FFA backward does not take dlse explicitly; it only uses `out`
    # to form delta = sum(dout * out). Shift that saved out so the kernel sees
    # delta - dlse, which is equivalent to adding dlse to the score gradient.
    dout_f = dout.to(torch.float32)
    denom = (dout_f * dout_f).sum(dim=-1, keepdim=True)
    dlse_f = dlse.to(torch.float32).unsqueeze(-1)
    correction = torch.where(
        denom > 0,
        dlse_f / denom.clamp_min(torch.finfo(torch.float32).tiny),
        torch.zeros_like(dlse_f),
    )
    return (out.to(torch.float32) - correction * dout_f).to(out.dtype)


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


class _FlexFlashAttnIndexSparse(torch.autograd.Function):
    """FFA IndexSparse forward/backward that also propagates the lse gradient.

    Mirrors the IndexSparse branch of magi_attention's FlexFlashAttnFunc, with
    two deviations: dlse is folded into the saved `out` so the backward kernel
    sees `delta - dlse`, and the backward loop order is fixed at forward time.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_sparse_indices: torch.Tensor,
        softmax_scale: float | None,
        sparse_k_block_size: int,
        pack_gqa: bool,
        bwd_inner_loop_k: bool,
    ):
        softmax_scale = (
            q.shape[-1] ** (-0.5) if softmax_scale is None else softmax_scale
        )
        index_sparse_indices = index_sparse_indices.contiguous()

        out, meta = _flex_flash_attn_forward(
            q=q,
            k=k,
            v=v,
            sink=None,
            sink_layout="sh",
            out=None,
            lse=None,
            q_ranges=None,
            k_ranges=None,
            attn_type_map=None,
            softmax_scale=softmax_scale,
            softcap=0.0,
            out_type=q.dtype,
            disable_fwd_atomic_reduction=True,
            deterministic=False,
            sm_margin=0,
            ref_block_size=(INDEX_SPARSE_TILE_SIZE, INDEX_SPARSE_TILE_SIZE),
            max_outer_range_width=1,  # q_block_size
            range_merge=False,
            pack_gqa=pack_gqa,
            index_sparse=True,
            index_sparse_indices=index_sparse_indices,
            inner_indices_cnt=index_sparse_indices.shape[2],
            sparse_k_block_size=sparse_k_block_size,
        )
        out = out.to(q.dtype)

        ctx.save_for_backward(q, k, v, out, meta.lse, index_sparse_indices)
        ctx.softmax_scale = softmax_scale
        ctx.sparse_k_block_size = sparse_k_block_size
        ctx.pack_gqa = pack_gqa
        ctx.bwd_inner_loop_k = bwd_inner_loop_k
        return out, meta.lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse: torch.Tensor):
        q, k, v, out, lse, index_sparse_indices = ctx.saved_tensors
        out = _out_for_bwd_with_lse_grad(out, dout, dlse)

        bwd_inner_loop_k = ctx.bwd_inner_loop_k
        inner_indices_cnt = index_sparse_indices.shape[2]
        if not bwd_inner_loop_k:
            # InnerLoopQ walks K blocks on the outside, so it needs the K -> Q
            # inverse of the forward indices.  NOTE: this inversion contains a
            # GPU -> CPU sync and is O(nnz); InnerLoopK avoids it entirely.
            index_sparse_indices, inner_indices_cnt = invert_index_sparse_indices(
                index_sparse_indices,
                seqlen_k=v.size(0),
                sparse_k_block_size=ctx.sparse_k_block_size,
                pad_multiple=64,
            )
            index_sparse_indices = index_sparse_indices.contiguous()

        # InnerLoopK: each CTA owns one Q block, so dQ needs no atomic reduction.
        # InnerLoopQ: dKV is the outer accumulation, safe once every GQA head
        # sharing a KV head lands in the same tile.
        gqa_safe = ctx.pack_gqa or q.size(1) == k.size(1)
        disable_dq_atomic = bwd_inner_loop_k
        disable_dkv_atomic = not bwd_inner_loop_k and gqa_safe

        dq, dk, dv, _ = _flex_flash_attn_backward(
            dout=dout,
            q=q,
            k=k,
            v=v,
            sink=None,
            sink_layout="sh",
            out=out,
            lse=lse,
            dq=None,
            dk=None,
            dv=None,
            dsink=None,
            q_ranges=None,
            k_ranges=None,
            attn_type_map=None,
            softmax_scale=ctx.softmax_scale,
            softcap=0.0,
            dq_type=q.dtype if disable_dq_atomic else torch.float32,
            dk_type=k.dtype if disable_dkv_atomic else torch.float32,
            dv_type=v.dtype if disable_dkv_atomic else torch.float32,
            disable_bwd_dkv_atomic_reduction=disable_dkv_atomic,
            disable_bwd_dq_atomic_reduction=disable_dq_atomic,
            deterministic=False,
            sm_margin=0,
            range_merge=False,
            bwd_inner_loop_k=bwd_inner_loop_k,
            pack_gqa=ctx.pack_gqa,
            cat_gqa=False,
            block_sparse=False,
            index_sparse=True,
            index_sparse_indices=index_sparse_indices,
            inner_indices_cnt=inner_indices_cnt,
            sparse_k_block_size=ctx.sparse_k_block_size,
        )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def flex_flash_attn_index_sparse_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_sparse_indices: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    sparse_k_block_size: int = 1,
    pack_gqa: bool = True,
    swap_bwd_qk_loop: bool | None = None,
) -> tuple[torch.Tensor, AttnForwardMeta]:
    """Run FFA on ``index_sparse_indices`` directly, with an lse-aware backward.

    Shapes follow magi_attention's IndexSparse contract:
        q: (total_q, num_heads_q, head_dim)
        k/v: (total_kv, num_heads_kv, head_dim)
        index_sparse_indices: (total_q, num_heads_kv, max_topk), int32,
            ``-1`` padded at the tail of each row.

    ``swap_bwd_qk_loop`` selects the backward loop order; ``None`` auto-picks
    InnerLoopK whenever the kernel supports it (pack_gqa_factor >= 128), which
    keeps the inner K loop bounded by topk and skips the index inversion.
    """
    if index_sparse_indices.dim() != 3:
        raise ValueError(
            "index_sparse_indices must be 3D (total_q, num_kv_heads, max_topk), "
            f"got shape {tuple(index_sparse_indices.shape)}"
        )
    if index_sparse_indices.shape[0] != q.shape[0]:
        raise ValueError(
            "index_sparse_indices must have one row per q token, got "
            f"{index_sparse_indices.shape[0]} rows for {q.shape[0]} q tokens"
        )
    if index_sparse_indices.shape[1] != k.shape[1]:
        raise ValueError(
            "index_sparse_indices dim 1 must match num_heads_kv, got "
            f"{index_sparse_indices.shape[1]} vs {k.shape[1]}"
        )
    if sparse_k_block_size < 1 or (sparse_k_block_size & (sparse_k_block_size - 1)):
        raise ValueError(
            f"sparse_k_block_size must be a positive power of 2, got {sparse_k_block_size}"
        )
    effective_topk = index_sparse_indices.shape[2] * sparse_k_block_size
    if effective_topk % INDEX_SPARSE_TILE_SIZE:
        raise ValueError(
            f"max_topk * sparse_k_block_size ({effective_topk}) must be a multiple of "
            f"{INDEX_SPARSE_TILE_SIZE}; pad index_sparse_indices with -1"
        )

    pack_gqa_factor = q.shape[1] // k.shape[1]
    if swap_bwd_qk_loop is None:
        # InnerLoopK requires one Q tile to cover exactly one row's packed heads.
        swap_bwd_qk_loop = (
            sparse_k_block_size < INDEX_SPARSE_TILE_SIZE
            and pack_gqa
            and pack_gqa_factor >= INDEX_SPARSE_TILE_SIZE
        )
    elif swap_bwd_qk_loop and pack_gqa and pack_gqa_factor < INDEX_SPARSE_TILE_SIZE:
        raise ValueError(
            "IndexSparse backward InnerLoopK requires pack_gqa_factor >= "
            f"{INDEX_SPARSE_TILE_SIZE}, got {pack_gqa_factor}"
        )

    out, lse = _FlexFlashAttnIndexSparse.apply(
        q,
        k,
        v,
        index_sparse_indices,
        softmax_scale,
        sparse_k_block_size,
        pack_gqa,
        swap_bwd_qk_loop,
    )
    return out, AttnForwardMeta(lse=lse, max_logits=None)
