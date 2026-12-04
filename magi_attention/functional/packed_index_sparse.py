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

"""Packed indexed FFA over flat KV rows."""

import functools
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.autograd.function import FunctionCtx

from magi_attention.common.enum import FFABackend
from magi_attention.utils import nvtx
from magi_attention.utils.sparse_utils import invert_index_sparse_indices

from .flex_flash_attn import (
    _flex_flash_attn_backward,
    _flex_flash_attn_forward,
    flex_flash_attn_func,
)
from .packed_index_plan import (
    CUTLASS_INDEX_TILE_SIZE,
    MergedAttnBackward,
    PackedIndexPlan,
    pack_ffa_index_rows,
)

# ---------------------------------------------------------------------------
# Backend dispatch
# ---------------------------------------------------------------------------


def _validate_packed_index_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: PackedIndexPlan,
    backend: FFABackend,
) -> None:
    """Validate packed tensor layouts and the selected backend's options."""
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
    if mask.output_buffers is not None:
        if (
            torch.is_grad_enabled()
            or backend != FFABackend.CUTLASS
            or mask.recompute is not None
            or mask.merged is not None
            or mask.lengths is not None
        ):
            raise ValueError("Preallocated outputs require no-grad native indexed FFA")
    if backend == FFABackend.TRITON and (
        mask.lengths is not None
        or mask.recompute is not None
        or mask.merged is not None
    ):
        raise ValueError(
            "Triton indexed FFA requires padded indices and its own backward"
        )
    if backend == FFABackend.TRITON and v.shape[-1] != q.shape[-1]:
        raise ValueError(
            "Triton packed attention requires matching Q and V head dimensions"
        )


def packed_index_sparse_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute packed DSA with the selected backend and its saved-tensor policy."""
    backend = mask.resolve_backend(q.device)
    _validate_packed_index_inputs(q, k, v, mask, backend)
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    if mask.output_buffers is not None:
        return _indexed_into_cutlass(q, k, v, mask, softmax_scale)

    match backend:
        case FFABackend.CUTLASS:
            if mask.indices.shape[-1] != 0 and (
                mask.merged is not None or mask.recompute is not None
            ):
                return _indexed_attn_with_storage_policy(
                    q,
                    k,
                    v,
                    mask.indices,
                    mask,
                    softmax_scale,
                    backend=FFABackend.CUTLASS,
                )
            return _indexed_func_cutlass(q, k, v, mask.indices, softmax_scale)
        case FFABackend.CUTEDSL:
            return _indexed_func_cutedsl(q, k, v, mask, softmax_scale)
        case FFABackend.TRITON:
            from magi_attention.kernel.triton import sparse_gqa_packed_attn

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


@torch.no_grad
def packed_index_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of an indexed partial with the output statistics of a global merge."""
    if mask.indices.shape[-1] == 0:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    match mask.resolve_backend(q.device):
        case FFABackend.CUTLASS:
            return _indexed_bwd_cutlass(
                q, k, v, out, lse, dout, mask.indices, softmax_scale
            )
        case FFABackend.TRITON:
            from magi_attention.kernel.triton.dsa_sparse_attn import (
                _sparse_gqa_packed_bwd,
            )

            delta = (out.float() * dout.float()).sum(dim=-1)
            return _sparse_gqa_packed_bwd(
                q=q,
                k=k,
                v=v,
                index_map=mask.indices,
                do=dout.contiguous(),
                delta=delta.contiguous(),
                lse=(lse * math.log2(math.e)).contiguous(),
                sm_scale=softmax_scale,
                BK=mask.triton_blocks[1],
                autotune=mask.triton_autotune,
                use_bf16_atomic=True,
            )
        case FFABackend.CUTEDSL:
            return _indexed_bwd_cutedsl(q, k, v, out, lse, dout, mask, softmax_scale)


# ---------------------------------------------------------------------------
# CUTLASS packed FFA
# ---------------------------------------------------------------------------


def _indexed_func_cutlass(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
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

    with nvtx.record("index_sparse_prepare_rows"):
        index_sparse_indices = pack_ffa_index_rows(
            index_map, alignment=CUTLASS_INDEX_TILE_SIZE
        )

    with nvtx.record("index_sparse_forward"):
        out, meta = flex_flash_attn_func(
            q,
            k,
            v,
            index_sparse_indices=index_sparse_indices,
            ffa_backend=FFABackend.CUTLASS,
            lse_requires_grad=True,
            swap_bwd_qk_loop=None if pack_gqa else False,
            softmax_scale=softmax_scale,
            pack_gqa=pack_gqa,
        )
    assert meta.lse is not None
    return out, meta.lse


def _indexed_into_cutlass(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write indexed attention directly into the caller's output buffers."""
    assert mask.output_buffers is not None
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
        or mask.indices.shape[-1] % CUTLASS_INDEX_TILE_SIZE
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
        ref_block_size=(CUTLASS_INDEX_TILE_SIZE, CUTLASS_INDEX_TILE_SIZE),
        max_outer_range_width=1,
        range_merge=False,
        pack_gqa=q.shape[1] > 1,
        index_sparse=True,
        ffa_backend=FFABackend.CUTLASS,
        index_sparse_indices=mask.indices.transpose(0, 1),
        inner_indices_cnt=mask.indices.shape[-1],
        sparse_k_block_size=1,
    )

    return out, lse


def _indexed_bwd_cutlass(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    *,
    dlse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the SM90 IndexSparse backward with final attention statistics."""
    index_rows = pack_ffa_index_rows(indices, alignment=CUTLASS_INDEX_TILE_SIZE)
    width = index_rows.shape[-1]
    pack_gqa = q.shape[1] > 1
    # LoopK uses the forward lists and needs one packed query row per tile.
    # Narrower packed rows use the same inverted lists as native FFA autograd.
    loop_k = q.shape[1] == CUTLASS_INDEX_TILE_SIZE
    if not loop_k:
        index_rows, width = invert_index_sparse_indices(
            index_rows, seqlen_k=k.shape[0], sparse_k_block_size=1, pad_multiple=64
        )
    dq, dk, dv, _ = _flex_flash_attn_backward(
        q=q,
        k=k,
        v=v,
        out=out,
        lse=lse,
        dout=dout,
        sink=None,
        sink_layout="sh",
        dq=None,
        dk=None,
        dv=None,
        dsink=None,
        q_ranges=None,
        k_ranges=None,
        attn_type_map=None,
        softmax_scale=softmax_scale,
        softcap=0.0,
        dq_type=q.dtype if loop_k else torch.float32,
        dk_type=torch.float32 if loop_k else k.dtype,
        dv_type=torch.float32 if loop_k else v.dtype,
        disable_bwd_dkv_atomic_reduction=not loop_k,
        disable_bwd_dq_atomic_reduction=loop_k,
        deterministic=False,
        bwd_inner_loop_k=loop_k,
        pack_gqa=pack_gqa,
        index_sparse=True,
        ffa_backend=FFABackend.CUTLASS,
        index_sparse_indices=index_rows.contiguous(),
        inner_indices_cnt=width,
        dlse=dlse,
    )
    return dq, dk, dv


# ---------------------------------------------------------------------------
# CuTeDSL kernel adapters
# ---------------------------------------------------------------------------


def _launch_indexed_fwd(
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
    from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import ffa_fwd_sm100_index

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


def _launch_indexed_bwd(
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
    """IndexSparse backward matching `_launch_indexed_fwd`.

    Folds the 128 packed heads into consecutive q rows and runs with
    q_block_size=128.  ``out`` / ``lse`` may be those of a larger attention
    this one is part of (disjoint KV); the gradients are then this part's
    share.  dlse reaches the preprocess as dPsum = sum(out * dout) - dlse.
    """
    from magi_attention.kernel.cutedsl.ffa_bwd_sm100_index import ffa_bwd_sm100_index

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


def _prepare_packed_inputs(
    q: torch.Tensor, index_map: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed q / index_map -> the CuteDSL IndexSparse kernel inputs.

    q          [q_rows, q_tile_padded, hd] -> [q_rows, tile_m, hd]
    index_map  [1, q_rows, topk]           -> int32 [q_rows, 1, topk_aligned]
    """
    from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import FFAFwdSm100Index

    head_dim = FFAFwdSm100Index.head_dim
    if q.shape[-1] != head_dim:
        raise ValueError(
            f"CuTeDSL indexed attention needs head_dim == head_dim_v == {head_dim}; "
            f"got {q.shape[-1]}"
        )
    # One index row has to fill a whole 128-row Q tile.
    return _pad_query_rows(q), pack_ffa_index_rows(
        index_map, alignment=FFAFwdSm100Index.topk_align
    )


def _pad_query_rows(x: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Pad dim 1 of a packed [q_rows, q_tile_padded, ...] tensor to tile_m."""
    from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import FFAFwdSm100Index

    tile_m = FFAFwdSm100Index.tile_m
    pad = tile_m - x.shape[1]
    if pad <= 0:
        return x
    return F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad), value=value)


def choose_index_sparse_passes(
    k: torch.Tensor, padded_topk: int, max_kv_span: int | None
) -> int | None:
    from magi_attention.kernel.cutedsl.ffa_bwd_sm100_index import num_k_passes_default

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


# ---------------------------------------------------------------------------
# Native autograd and operand reconstruction
# ---------------------------------------------------------------------------


class _IndexSparseAttnFunc(torch.autograd.Function):
    """Indexed attention with optional rematerialization of packed operands.

    A merge can supply the final (out, lse, dout) for this partial through
    its backward token.
    """

    @staticmethod
    @nvtx.instrument(label_fn=lambda *_a, **_kw: "index_sparse_fwd")
    def forward(
        ctx: FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_sparse_indices: torch.Tensor,
        softmax_scale: float,
        backend: FFABackend,
        rows_sorted: bool,
        index_sparse_lengths: torch.Tensor | None,
        assume_valid_prefix: bool,
        final: MergedAttnBackward | None,
        rebuild_q: Callable[[torch.Tensor], torch.Tensor] | None,
        q_source: torch.Tensor | None,
        rebuild_kv: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
        k_source: torch.Tensor | None,
        v_source: torch.Tensor | None,
        rebuild_index: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None,
        num_k_passes: int | None,
        *index_sources: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if backend == FFABackend.CUTEDSL:
            out, lse = _launch_indexed_fwd(
                q,
                k,
                v,
                index_sparse_indices,
                softmax_scale,
                index_sparse_lengths,
                assume_valid_prefix=assume_valid_prefix,
            )
        else:
            out, lse = _indexed_func_cutlass(
                q, k, v, index_sparse_indices, softmax_scale
            )
        if rebuild_q is None:
            q_source = q
        if rebuild_kv is None:
            k_source, v_source = k, v
        if rebuild_index is None:
            index_sources = (index_sparse_indices, index_sparse_lengths)
        ctx.num_saved_index = len(index_sources)
        own_out: tuple[torch.Tensor, ...] = ()
        if final is None:
            own_out = (out, lse)
        else:
            ctx.mark_non_differentiable(out, lse)
        ctx.save_for_backward(q_source, k_source, v_source, *index_sources, *own_out)
        ctx.final = final
        ctx.backend = backend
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
    def backward(
        ctx: FunctionCtx,
        dout: torch.Tensor | None,
        dlse: torch.Tensor | None,
        _dtoken: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        q, k, v, *rest = ctx.saved_tensors
        index_sources = rest[: ctx.num_saved_index]
        if ctx.final is None:
            out, lse = rest[ctx.num_saved_index :]
        else:
            out, lse, dout = ctx.final.take()
            if ctx.backend == FFABackend.CUTEDSL:
                out, dout = _pad_query_rows(out), _pad_query_rows(dout)
                lse = _pad_query_rows(lse, float("inf"))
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
        if ctx.backend == FFABackend.CUTEDSL:
            dq, dk, dv = _launch_indexed_bwd(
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
        else:
            dq, dk, dv = _indexed_bwd_cutlass(
                q,
                k,
                v,
                out,
                lse,
                dout,
                index_sparse_indices,
                ctx.softmax_scale,
                dlse=dlse,
            )

        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)) + (None,) * (
            len(ctx.needs_input_grad) - 3
        )


def _rebuild_query(
    build_q: Callable[[torch.Tensor], torch.Tensor], source: torch.Tensor
) -> torch.Tensor:
    """Recompute and pad the saved query layout for backward."""
    return _pad_query_rows(build_q(source))


def _rebuild_indices(
    build_index_map: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    *index_sources: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rebuild aligned index rows and recover their optional prefix lengths."""
    from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import FFAFwdSm100Index

    index_map, lengths = build_index_map(*index_sources)
    return (
        pack_ffa_index_rows(index_map, alignment=FFAFwdSm100Index.topk_align),
        lengths,
    )


def _indexed_attn_with_storage_policy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float,
    *,
    backend: FFABackend,
    num_k_passes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same activation storage policy to either native kernel."""
    final = mask.merged
    policy = mask.recompute
    rebuild_q = rebuild_kv = rebuild_index = None
    q_source = k_source = v_source = None
    index_sources = ()
    if policy is not None:
        if policy.build_q is not None:
            rebuild_q = (
                functools.partial(_rebuild_query, policy.build_q)
                if backend == FFABackend.CUTEDSL
                else policy.build_q
            )
            q_source = policy.q_source
        if policy.build_kv is not None:
            if policy.kv_source is None:
                raise ValueError("Recomputing K and V requires their source tensors")
            rebuild_kv = policy.build_kv
            k_source, v_source = policy.kv_source
        if policy.build_index is not None:
            rebuild_index = (
                functools.partial(_rebuild_indices, policy.build_index)
                if backend == FFABackend.CUTEDSL
                else policy.build_index
            )
            index_sources = policy.index_sources

    out, lse, token = _IndexSparseAttnFunc.apply(
        q,
        k,
        v,
        indices,
        softmax_scale,
        backend,
        mask.rows_sorted,
        mask.lengths,
        mask.valid_prefix or (mask.rows_sorted and mask.lengths is not None),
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

    return out, lse


# ---------------------------------------------------------------------------
# CuTeDSL packed FFA entry points
# ---------------------------------------------------------------------------


def _indexed_func_cutedsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run indexed FFA with the mask's requested activation storage policy."""
    from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import FFAFwdSm100Index

    head_dim = FFAFwdSm100Index.head_dim
    if v.shape[-1] != head_dim:
        raise ValueError(
            f"CuTeDSL indexed FFA requires head_dim == head_dim_v == {head_dim}; "
            f"got {q.shape[-1]} / {v.shape[-1]}"
        )

    q_rows, q_tile_padded, _ = q.shape
    if mask.indices.shape[-1] == 0:
        out = q.new_zeros(q_rows, q_tile_padded, head_dim)
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    q, indices = _prepare_packed_inputs(q, mask.indices)
    num_k_passes = (
        choose_index_sparse_passes(k, indices.shape[-1], mask.max_kv_span)
        if mask.rows_sorted
        else None
    )
    out, lse = _indexed_attn_with_storage_policy(
        q,
        k,
        v,
        indices,
        mask,
        softmax_scale,
        backend=FFABackend.CUTEDSL,
        num_k_passes=num_k_passes,
    )
    if q_tile_padded < FFAFwdSm100Index.tile_m:
        out = out[:, :q_tile_padded]
        lse = lse[:, :q_tile_padded]
    return out, lse


def _indexed_bwd_cutedsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    mask: PackedIndexPlan,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiate one packed partial using the final output and LSE."""
    tile_width = q.shape[1]
    padded_q, indices = _prepare_packed_inputs(q, mask.indices)
    passes = (
        choose_index_sparse_passes(k, indices.shape[-1], mask.max_kv_span)
        if mask.rows_sorted
        else None
    )
    dq, dk, dv = _launch_indexed_bwd(
        padded_q,
        k,
        v,
        _pad_query_rows(out),
        _pad_query_rows(dout),
        _pad_query_rows(lse, float("inf")),
        indices,
        softmax_scale,
        mask.rows_sorted,
        index_sparse_lengths=mask.lengths,
        num_k_passes=passes,
    )
    return dq[:, :tile_width], dk, dv
