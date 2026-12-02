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

"""Prepare packed query tiles and launch native indexed attention."""
import functools
import math

import torch
import torch.nn.functional as F

from magi_attention.common.packed_index import PackedIndexMask
from magi_attention.kernel.cutedsl.ffa_bwd_sm100_index import (
    ffa_bwd_sm100_index,
    num_k_passes_default,
)
from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import (
    FFAFwdSm100Index,
    ffa_fwd_sm100_index,
)
from magi_attention.kernel.triton import sparse_gqa_packed_attn
from magi_attention.utils import nvtx

from ._index_sparse_triton import _ffa_with_triton_backward
from .flex_flash_attn import _flex_flash_attn_forward, flex_flash_attn_func
from .ref_attention import packed_index_attention as reference_index_attention
from .sparse_attention import INDEX_SPARSE_TILE_SIZE


def index_map_to_index_sparse_indices(index_map: torch.Tensor) -> torch.Tensor:
    """Convert the packed DSA index_map into FFA IndexSparse indices.

    index_map is [1, q_rows, topk] holding flat row offsets into the packed
    k/v ([nh_kv * skv, 1, hd]).  The kernel sees a single KV head, so those
    offsets are already the physical rows it needs; only the layout differs:
    IndexSparse wants [total_q, num_kv_heads, max_topk] with ``-1`` padding
    contiguous at the tail of each row.
    """
    idx = index_map.permute(1, 0, 2)  # [q_rows, 1, topk], kernel-side nhk == 1
    pad = (-idx.shape[-1]) % INDEX_SPARSE_TILE_SIZE
    if pad:
        idx = F.pad(idx, (0, pad), value=-1)
    return idx.to(torch.int32).contiguous()


def cutedsl_index_sparse_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_sparse_indices: torch.Tensor,
    softmax_scale: float,
    index_sparse_lengths: torch.Tensor | None = None,
    *,
    assume_valid_prefix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IndexSparse forward on [q_rows, tile_m, hd] q, one index row per q row.

    The 128 packed rows act as q heads (q_block_size=1).  Returns
    (out [q_rows, tile_m, hd], lse fp32 [q_rows, tile_m]).
    """
    kwargs = (
        {}
        if index_sparse_lengths is None
        else {"index_sparse_lengths": index_sparse_lengths}
    )
    if assume_valid_prefix:
        kwargs["assume_valid_prefix"] = True
    return ffa_fwd_sm100_index(
        q,
        k,
        v,
        index_sparse_indices,
        softmax_scale=softmax_scale,
        q_block_size=1,
        **kwargs,
    )


def cutedsl_index_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    index_sparse_indices: torch.Tensor,
    softmax_scale: float,
    rows_sorted: bool,
    dlse: torch.Tensor | None = None,
    index_sparse_lengths: torch.Tensor | None = None,
    *,
    num_k_passes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IndexSparse backward matching `cutedsl_index_sparse_fwd`.

    Folds the 128 packed heads into consecutive q rows and runs with
    q_block_size=128.  ``out`` / ``lse`` may be those of a larger attention
    this one is part of (disjoint KV); the gradients are then this part's
    share.  dlse reaches the preprocess as dPsum = sum(out * dout) - dlse.
    """
    q_rows, q_tile, head_dim = q.shape
    rows = q_rows * q_tile
    kwargs = (
        {}
        if index_sparse_lengths is None
        else {"index_sparse_lengths": index_sparse_lengths}
    )
    dq, dk, dv = ffa_bwd_sm100_index(
        q.reshape(rows, 1, head_dim),
        k,
        v,
        out.reshape(rows, 1, head_dim),
        dout.to(out.dtype).reshape(rows, 1, head_dim),
        lse.reshape(rows, 1),
        index_sparse_indices,
        softmax_scale=softmax_scale,
        q_block_size=q_tile,
        dlse=None if dlse is None else dlse.float().reshape(rows, 1),
        index_sparse_rows_sorted=rows_sorted,
        num_k_passes=num_k_passes if rows_sorted else 1,
        **kwargs,
    )
    return dq.view(q_rows, q_tile, head_dim), dk, dv


def cutedsl_index_sparse_inputs(
    q: torch.Tensor, index_map: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed q / index_map -> the CuteDSL IndexSparse kernel inputs.

    q          [q_rows, q_tile_padded, hd] -> [q_rows, tile_m, hd]
    index_map  [1, q_rows, topk]           -> int32 [q_rows, 1, topk_aligned]
    """
    if torch.cuda.get_device_capability(q.device)[0] != 10:
        raise RuntimeError(
            "CuTeDSL indexed attention needs an SM100 GPU (B200/B300), got "
            f"compute capability {torch.cuda.get_device_capability(q.device)}"
        )
    head_dim = FFAFwdSm100Index.head_dim
    if q.shape[-1] != head_dim:
        raise ValueError(
            f"CuTeDSL indexed attention needs head_dim == head_dim_v == {head_dim}; "
            f"got {q.shape[-1]}"
        )
    # One index row has to fill a whole 128-row Q tile.
    return pad_rows_to_tile(q), cutedsl_index_sparse_indices(index_map)


def cutedsl_index_sparse_indices(index_map: torch.Tensor) -> torch.Tensor:
    """index_map [1, q_rows, topk] -> int32 [q_rows, 1, topk_aligned]."""
    topk = index_map.shape[-1]
    idx = index_map.permute(1, 0, 2)  # [q_rows, 1, topk], kernel-side nhk == 1
    pad = (-topk) % FFAFwdSm100Index.topk_align
    if pad:
        idx = F.pad(idx, (0, pad), value=-1)
    return idx.to(torch.int32).contiguous()


def pad_rows_to_tile(x: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Pad dim 1 of a packed [q_rows, q_tile_padded, ...] tensor to tile_m."""
    tile_m = FFAFwdSm100Index.tile_m
    pad = tile_m - x.shape[1]
    if pad <= 0:
        return x
    return F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad), value=value)


def choose_index_sparse_passes(
    k: torch.Tensor, padded_topk: int, max_kv_span: int | None
) -> int | None:
    if max_kv_span is None:
        return None
    total_k, kv_heads, head_dim = k.shape
    default_passes = num_k_passes_default(
        total_k,
        kv_heads,
        head_dim,
        k.element_size(),
        padded_topk,
        torch.cuda.get_device_properties(k.device).L2_cache_size,
        rows_sorted=True,
    )
    # TODO: Improve the backward K-pass heuristic.
    # - Default multi-pass: budget about half of L2 per sorted K/V chunk,
    #   including FP32 dK/dV. Skip splitting when top-k per pass is too small.
    #   Extra passes add launches, Q/dO reloads, and partial dQ accumulation.
    # - Single-pass override: use one pass if every sample's KV span is at
    #   most one chunk wide. Actual index locality and L2 contention between
    #   concurrently processed samples can differ from that estimate.
    # - Follow-up: estimate the active KV working set from both factors and
    #   weigh the expected cache reuse against the cost of splitting.
    chunk_size = (total_k + default_passes - 1) // default_passes
    return 1 if default_passes > 1 and max_kv_span <= chunk_size else None


def packed_ffa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
    *,
    use_index_sparse: bool,
    triton_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FFA to packed query tiles and flattened KV rows selected by index_map."""
    topk = index_map.shape[-1]
    q_rows = q.shape[0]
    q_tile_padded = q.shape[1]
    if topk == 0:
        out = q.new_zeros(q_rows, q_tile_padded, v.shape[-1])
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    pack_gqa = q_tile_padded > 1

    if use_index_sparse:
        with nvtx.record("DSA/index_sparse_convert"):
            index_sparse_indices = index_map_to_index_sparse_indices(index_map)

        if triton_backward:
            return _ffa_with_triton_backward(
                q,
                k,
                v,
                index_map,
                softmax_scale=softmax_scale,
                pack_gqa=pack_gqa,
                index_sparse_indices=index_sparse_indices,
            )

        with nvtx.record("DSA/ffa_index_sparse_forward"):
            out, meta = flex_flash_attn_func(
                q,
                k,
                v,
                index_sparse_indices=index_sparse_indices,
                merge_lse_grad=True,
                swap_bwd_qk_loop=None if pack_gqa else False,
                softmax_scale=softmax_scale,
                pack_gqa=pack_gqa,
            )
        assert meta.lse is not None
        return out, meta.lse

    ref_block_size = (64, 128) if q_tile_padded <= 64 else (128, 128)

    if triton_backward:
        return _ffa_with_triton_backward(
            q,
            k,
            v,
            index_map,
            softmax_scale=softmax_scale,
            pack_gqa=pack_gqa,
            ref_block_size=ref_block_size,
        )

    with nvtx.record("DSA/range_build"):
        k_idx = index_map.reshape(-1)
        q_idx = (
            torch.arange(q_rows, device=q.device, dtype=torch.int32)
            .view(-1, 1)
            .expand(q_rows, topk)
            .reshape(-1)
        )

        valid_k = (k_idx >= 0) & (k_idx < k.shape[0])
        q_idx = q_idx[valid_k]
        k_idx = k_idx[valid_k]
    if q_idx.numel() == 0:
        out = q.new_zeros(q_rows, q_tile_padded, v.shape[-1])
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    with nvtx.record("DSA/ffa_bwd_ranges_forward"):
        q_ranges = torch.stack((q_idx, q_idx + 1), dim=-1).contiguous()
        k_ranges = torch.stack((k_idx, k_idx + 1), dim=-1).contiguous()
        out, meta = flex_flash_attn_func(
            q,
            k,
            v,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            softmax_scale=softmax_scale,
            range_merge=True,
            block_sparse=True,
            sparse_k_block_size=1,
            pack_gqa=pack_gqa,
            ref_block_size=ref_block_size,
            bwd_q_ranges=q_ranges,
            bwd_k_ranges=k_ranges,
        )
    assert meta.lse is not None
    return out, meta.lse


class _CuteDSLSm100IndexSparseAttn(torch.autograd.Function):
    """Indexed attention with optional rematerialization of packed operands.

    Forward treats each packed tile as query heads. Backward folds the heads
    into consecutive Q rows. A merge can supply the final (out, lse, dout)
    for this partial through its backward token.
    """

    @staticmethod
    @nvtx.instrument(label_fn=lambda *_a, **_kw: "index_sparse_fwd")
    def forward(
        ctx,
        q,
        k,
        v,
        index_sparse_indices,
        softmax_scale,
        rows_sorted,
        index_sparse_lengths,
        assume_valid_prefix,
        final,
        rebuild_q,
        q_source,
        rebuild_kv,
        k_source,
        v_source,
        rebuild_index,
        num_k_passes,
        *index_sources,
    ):
        out, lse = cutedsl_index_sparse_fwd(
            q,
            k,
            v,
            index_sparse_indices,
            softmax_scale,
            index_sparse_lengths,
            assume_valid_prefix=assume_valid_prefix,
        )
        ctx.num_index_sources = len(index_sources)
        if rebuild_q is None:
            q_source = q
        if rebuild_kv is None:
            k_source, v_source = k, v
        if rebuild_index is None:
            index_sources = (index_sparse_indices, index_sparse_lengths)
        ctx.num_saved_index = len(index_sources)
        own_out = ()
        if final is None:
            own_out = (out, lse)
        else:
            ctx.mark_non_differentiable(out, lse)
        ctx.save_for_backward(q_source, k_source, v_source, *index_sources, *own_out)
        ctx.final = final
        ctx.rebuild_q = rebuild_q
        ctx.rebuild_kv = rebuild_kv
        ctx.rebuild_index = rebuild_index
        ctx.softmax_scale = softmax_scale
        ctx.rows_sorted = rows_sorted
        ctx.num_k_passes = num_k_passes
        ctx.assume_valid_prefix = assume_valid_prefix
        ctx.set_materialize_grads(False)
        return out, lse, q.new_empty(0)

    @staticmethod
    @nvtx.instrument(label_fn=lambda *_a, **_kw: "index_sparse_bwd")
    def backward(ctx, dout, dlse, _dtoken):
        q, k, v, *rest = ctx.saved_tensors
        index_sources = rest[: ctx.num_saved_index]
        if ctx.final is None:
            out, lse = rest[ctx.num_saved_index :]
        else:
            out, lse, dout = ctx.final.take()
            out, dout = pad_rows_to_tile(out), pad_rows_to_tile(dout)
            lse = pad_rows_to_tile(lse, float("inf"))
            dlse = None
        del rest
        if ctx.rebuild_q is not None:
            with nvtx.record("index_sparse_rebuild_q"):
                q = ctx.rebuild_q(q)
        if ctx.rebuild_kv is not None:
            with nvtx.record("index_sparse_rebuild_kv"):
                k, v = ctx.rebuild_kv(k, v)
        if ctx.rebuild_index is None:
            index_sparse_indices, lengths = index_sources
        else:
            with nvtx.record("index_sparse_rebuild_index"):
                index_sparse_indices, lengths = ctx.rebuild_index(*index_sources)
        del index_sources
        if dout is None:
            dout = torch.zeros_like(out)
        dq, dk, dv = cutedsl_index_sparse_bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            index_sparse_indices,
            ctx.softmax_scale,
            ctx.rows_sorted,
            dlse=dlse,
            index_sparse_lengths=lengths if ctx.assume_valid_prefix else None,
            num_k_passes=ctx.num_k_passes,
        )
        return (dq, dk, dv) + (None,) * (13 + ctx.num_index_sources)


def _rebuild_cutedsl_q(build_q, q_source):
    return pad_rows_to_tile(build_q(q_source))


def _rebuild_cutedsl_index(build_index_map, *index_sources):
    index_map, lengths = build_index_map(*index_sources)
    return cutedsl_index_sparse_indices(index_map), lengths


def _attend_index_tiles(q, k, v, mask: PackedIndexMask, softmax_scale):
    index_map = mask.indices
    index_rows_sorted = mask.rows_sorted
    index_sparse_lengths = mask.lengths
    assume_valid_prefix = mask.valid_prefix
    final = mask.merged
    max_kv_span = mask.max_kv_span
    head_dim = FFAFwdSm100Index.head_dim
    if v.shape[-1] != head_dim:
        raise ValueError(
            f"DSA sparse backend 'cutedsl' needs head_dim == head_dim_v == {head_dim}; "
            f"got {q.shape[-1]} / {v.shape[-1]}"
        )

    q_rows, q_tile_padded, _ = q.shape
    topk = index_map.shape[-1]
    if topk == 0:
        out = q.new_zeros(q_rows, q_tile_padded, head_dim)
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    tile_m = FFAFwdSm100Index.tile_m
    q, idx = cutedsl_index_sparse_inputs(q, index_map)
    del index_map
    policy = mask.recompute
    rebuild_q = rebuild_kv = rebuild_index = None
    q_source = k_source = v_source = None
    index_sources = ()
    if policy is not None:
        if policy.build_q is not None:
            rebuild_q = functools.partial(_rebuild_cutedsl_q, policy.build_q)
            q_source = policy.q_source
        if policy.build_kv is not None:
            if policy.kv_source is None:
                raise ValueError("Recomputing K and V requires their source tensors")
            rebuild_kv = policy.build_kv
            k_source, v_source = policy.kv_source
        if policy.build_index is not None:
            rebuild_index = functools.partial(
                _rebuild_cutedsl_index, policy.build_index
            )
            index_sources = policy.index_sources

    num_k_passes = (
        choose_index_sparse_passes(k, idx.shape[-1], max_kv_span)
        if index_rows_sorted
        else None
    )
    out, lse, token = _CuteDSLSm100IndexSparseAttn.apply(
        q,
        k,
        v,
        idx,
        softmax_scale,
        index_rows_sorted,
        index_sparse_lengths,
        assume_valid_prefix or (index_rows_sorted and index_sparse_lengths is not None),
        final,
        rebuild_q,
        q_source,
        rebuild_kv,
        k_source,
        v_source,
        rebuild_index,
        num_k_passes,
        *index_sources,
    )
    if final is not None:
        final.join(token)
    if q_tile_padded < tile_m:
        out = out[:, :q_tile_padded]
        lse = lse[:, :q_tile_padded]
    return out, lse


def _attend_into(q, k, v, mask, softmax_scale):
    out, lse = mask.output_buffers
    if (
        out.shape != (*q.shape[:2], v.shape[-1])
        or lse.shape != q.shape[:2]
        or out.dtype != torch.bfloat16
        or lse.dtype != torch.float32
        or out.device != q.device
        or lse.device != q.device
        or not out.is_contiguous()
        or not lse.is_contiguous()
        or mask.indices.dtype != torch.int32
        or not mask.indices.is_contiguous()
        or mask.indices.shape[-1] % INDEX_SPARSE_TILE_SIZE
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError(
            "Preallocated indexed FFA needs aligned int32 indices, BF16 output and FP32 LSE in the packed query layout"
        )
    _flex_flash_attn_forward(
        q=q,
        k=k,
        v=v,
        sink=None,
        sink_layout="sh",
        out=out,
        lse=lse,
        q_ranges=None,
        k_ranges=None,
        attn_type_map=None,
        softmax_scale=softmax_scale,
        softcap=0.0,
        out_type=torch.bfloat16,
        disable_fwd_atomic_reduction=True,
        deterministic=False,
        sm_margin=0,
        ref_block_size=(INDEX_SPARSE_TILE_SIZE, INDEX_SPARSE_TILE_SIZE),
        max_outer_range_width=1,
        range_merge=False,
        pack_gqa=q.shape[1] > 1,
        index_sparse=True,
        index_sparse_indices=mask.indices.transpose(0, 1),
        inner_indices_cnt=mask.indices.shape[-1],
        sparse_k_block_size=1,
    )

    return out, lse


def attend_packed_indices(q, k, v, mask: PackedIndexMask, softmax_scale):
    """Dispatch a packed mask without exposing kernel entry points to model code."""
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or k.shape[:2] != v.shape[:2]
        or k.shape[1] != 1
        or mask.indices.ndim != 3
        or mask.indices.shape[:2] != (1, q.shape[0])
    ):
        raise ValueError(
            "Packed indexed attention expects Q [rows, heads, D], flat single-head KV and indices [1, rows, width]"
        )
    backend = mask.resolve_backend(q.device)
    if mask.output_buffers is not None:
        if (
            torch.is_grad_enabled()
            or backend not in ("ffa", "ffa_triton_bwd")
            or mask.recompute is not None
            or mask.merged is not None
            or mask.lengths is not None
        ):
            raise ValueError("Preallocated outputs require no-grad native indexed FFA")
        return _attend_into(q, k, v, mask, softmax_scale)
    if backend == "cutedsl":
        return _attend_index_tiles(q, k, v, mask, softmax_scale)
    if (
        mask.recompute is not None
        or mask.merged is not None
        or mask.lengths is not None
    ):
        raise ValueError(
            f"{backend} does not support packed backward policies or row lengths"
        )
    if backend == "torch":
        return reference_index_attention(q, k, v, mask.indices, softmax_scale)
    if backend == "triton":
        if v.shape[-1] != q.shape[-1]:
            raise ValueError(
                "Triton packed attention requires matching Q and V head dimensions"
            )
        out, lse_log2 = sparse_gqa_packed_attn(
            q,
            k,
            v,
            mask.indices,
            softmax_scale,
            *mask.triton_blocks,
            mask.triton_autotune,
        )
        return out, lse_log2 * math.log(2)
    return packed_ffa_attention(
        q,
        k,
        v,
        mask.indices,
        softmax_scale,
        use_index_sparse=backend in ("ffa", "ffa_triton_bwd"),
        triton_backward=backend in ("ffa_triton_bwd", "ffa_triton_bwd_ranges"),
    )


def packed_index_backward(
    q, k, v, out, lse, dout, mask: PackedIndexMask, softmax_scale
):
    """Backward of an indexed partial with the output statistics of a global merge."""
    if mask.resolve_backend(q.device) != "cutedsl":
        raise ValueError(
            "External merged statistics require the CuTeDSL indexed backward"
        )
    tile_width = q.shape[1]
    padded_q, indices = cutedsl_index_sparse_inputs(q, mask.indices)
    passes = (
        choose_index_sparse_passes(k, indices.shape[-1], mask.max_kv_span)
        if mask.rows_sorted
        else None
    )
    dq, dk, dv = cutedsl_index_sparse_bwd(
        padded_q,
        k,
        v,
        pad_rows_to_tile(out),
        pad_rows_to_tile(dout),
        pad_rows_to_tile(lse, float("inf")),
        indices,
        softmax_scale,
        mask.rows_sorted,
        index_sparse_lengths=mask.lengths,
        num_k_passes=passes,
    )
    return dq[:, :tile_width], dk, dv
