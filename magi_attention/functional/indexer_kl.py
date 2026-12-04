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

"""Targets, KL losses, and feature projection gradients for key indexers."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Optional, TypeAlias

import torch
import triton
from quack.gemm_interface import gemm, gemm_add_inplace

from magi_attention.kernel.cutedsl.selected_key_kl_target_sm100 import (
    selected_key_kl_target_sm100,
    supports_selected_key_kl_target_sm100,
)
from magi_attention.kernel.triton.headwise_projection import (
    project_and_mean_kernel,
    project_and_mean_weight_grad_kernel,
    project_tokens_kernel,
    project_tokens_weight_grad_kernel,
    reduce_weight_grad_partials_kernel,
)
from magi_attention.kernel.triton.indexed_dot_product import (
    indexed_query_grad_kernel,
    scatter_panel_score_grad_kernel,
    sum_panel_query_grad_kernel,
)
from magi_attention.kernel.triton.indexer_kl import (
    fixed_width_kl,
    normalize_probability_rows_,
    selected_key_softmax_sums,
    varlen_kl,
)
from magi_attention.utils.arch import get_dev_cap_num, is_blackwell

# ---------------------------------------------------------------------------
# Selected-key targets and KL loss
# ---------------------------------------------------------------------------


KLTargetBackend: TypeAlias = Literal["auto", "cutedsl", "triton", "torch"]


@torch.no_grad
def build_selected_key_kl_target(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    *,
    backend: KLTargetBackend = "auto",
    normalize: bool = True,
    clusters_per_batch: int = 64,
    row_offsets: torch.Tensor | None = None,
    max_width: int | None = None,
    key_offsets: torch.Tensor | None = None,
    aligned_widths: bool = False,
) -> torch.Tensor:
    """Gather reference keys, apply softmax per query, and sum within each group.

    Args:
        queries: Query features of shape [clusters, query_tokens, query_heads, dim].
        valid_queries: Boolean query token mask of shape [clusters, query_tokens].
        keys: Key features of shape [keys, key_heads, dim].
        indices: Fixed-width [clusters, groups, selected_keys] key indices,
            or a flat array of indices when row_offsets is supplied.
        backend: Auto chooses a kernel by device and input layout.
        normalize: Divide each fixed-width row by its summed probability mass.
            Varlen targets return raw sums for normalization in the KL calculation.
        clusters_per_batch: Number of query clusters per batch in the Torch implementation.
        row_offsets: Cumulative offsets for the flat index rows, in cluster/group order.
        max_width: Maximum selected length across variable-length rows.
        key_offsets: Optional int32 base indices on the query device, one per flat row.
        aligned_widths: Promise that every variable-length row is a multiple of
            256 and every index is valid, allowing the kernel to skip bounds masks.

    Returns:
        FP32 targets in the same layout as indices. Rows with no valid queries
        have zero mass.
    """
    if (
        queries.ndim != 4
        or keys.ndim != 3
        or queries.shape[-1] != keys.shape[-1]
        or valid_queries.shape != queries.shape[:2]
        or valid_queries.dtype != torch.bool
    ):
        raise ValueError(
            "Mismatched query, key, or valid-query shapes for the KL target"
        )
    if indices.dtype not in (torch.int32, torch.int64) or any(
        t.device != queries.device for t in (keys, valid_queries, indices)
    ):
        raise ValueError("Expected integer key indices and inputs on the same device")

    if row_offsets is not None:
        if normalize:
            raise ValueError("Varlen KL targets require normalize=False")
        if max_width is None or max_width <= 0:
            raise ValueError("Expected a positive max_width for varlen KL targets")
        if key_offsets is not None and (
            key_offsets.shape != (row_offsets.numel() - 1,)
            or key_offsets.device != queries.device
            or key_offsets.dtype != torch.int32
            or not key_offsets.is_contiguous()
        ):
            raise ValueError("Expected one contiguous int32 key offset per KL row")
        if backend not in (
            "auto",
            "cutedsl",
        ) or not supports_selected_key_kl_target_sm100(
            queries, keys, indices, row_offsets=row_offsets
        ):
            raise ValueError(
                "Varlen KL targets require a supported Blackwell BF16 layout"
            )

        return selected_key_kl_target_sm100(
            queries,
            valid_queries,
            keys,
            indices.view(1, 1, -1),
            row_offsets=row_offsets,
            max_width=max_width,
            key_bases=key_offsets,
            aligned_widths=aligned_widths,
        ).view_as(indices)

    if max_width is not None or key_offsets is not None or aligned_widths:
        raise ValueError("Varlen target metadata requires row_offsets")
    if indices.ndim != 3 or indices.shape[0] != queries.shape[0]:
        raise ValueError(
            "Expected key indices of shape [clusters, groups, selected_keys]"
        )
    num_groups = indices.shape[1]
    if (
        not num_groups
        or queries.shape[2] % num_groups
        or keys.shape[1] not in (num_groups, queries.shape[2])
    ):
        raise ValueError("Expected one key head per group or per query head")

    if backend == "auto" and not queries.is_cuda:
        backend = "torch"
    match backend:
        case "torch":
            target = _reference_selected_key_softmax_sums(
                queries, valid_queries, keys, indices, clusters_per_batch
            )
        case "auto" | "cutedsl" | "triton":
            if not queries.is_cuda:
                raise ValueError(f"KL target backend {backend!r} needs CUDA tensors")
            if backend != "triton" and supports_selected_key_kl_target_sm100(
                queries, keys, indices
            ):
                target = selected_key_kl_target_sm100(
                    queries, valid_queries, keys, indices
                )
            elif backend == "cutedsl":
                raise ValueError(
                    "CuTeDSL KL target does not support this device or input layout"
                )
            else:
                target = selected_key_softmax_sums(
                    queries, valid_queries, keys, indices
                )
        case _:
            raise ValueError(f"Unsupported KL target backend {backend!r}")

    if normalize:
        target.div_(target.sum(dim=-1, keepdim=True).clamp_min_(1e-30))

    return target


def normalize_kl_target_(target: torch.Tensor) -> None:
    """Normalize each fixed-width target row in place. Zero rows stay zero."""
    if target.numel() == 0:
        return
    if (
        target.is_cuda
        and target.is_contiguous()
        and target.dtype == torch.float32
        and target.shape[-1] <= 65536
    ):
        normalize_probability_rows_(target)
    else:
        target.div_(target.sum(dim=-1, keepdim=True).clamp_min_(1e-30))


@torch.no_grad
def selected_kl_loss_and_score_grad(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
    max_width: int | None = None,
    normalize_target: bool = False,
    out_score_grad: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute KL(target || softmax(logits)) and its derivative for each row.

    Args:
        logits: Selected logits, with keys in the last dimension or in flat
            storage for variable-length rows. Valid entries must be finite.
        target: Nonnegative probabilities or raw probability sums in the same layout.
        row_offsets: Cumulative boundaries of nonempty rows in flat CUDA storage.
        max_width: Maximum row width when row_offsets is given.
        normalize_target: Divide raw target values by their row sums.
        out_score_grad: Optional FP32 output matching logits. It may be the
            target tensor when the caller no longer needs the target values.

    Returns:
        Row losses and derivatives with respect to logits, before weighting
        the loss across rows. An all-zero target gives zero loss and gradient.
    """
    if logits.shape != target.shape or logits.device != target.device:
        raise ValueError("KL logits and target must have the same shape and device")
    if out_score_grad is not None and (
        out_score_grad.shape != logits.shape
        or out_score_grad.device != logits.device
        or out_score_grad.dtype != torch.float32
    ):
        raise ValueError("Expected a float32 score gradient output matching logits")

    contiguous_cuda = (
        logits.is_cuda
        and logits.is_contiguous()
        and target.is_contiguous()
        and target.dtype == torch.float32
        and (out_score_grad is None or out_score_grad.is_contiguous())
    )
    if row_offsets is not None:
        if (
            not contiguous_cuda
            or logits.ndim != 1
            or row_offsets.ndim != 1
            or row_offsets.numel() == 0
            or row_offsets.device != logits.device
            or row_offsets.dtype not in (torch.int32, torch.int64)
            or not row_offsets.is_contiguous()
            or max_width is None
            or max_width <= 0
        ):
            raise ValueError(
                "Expected contiguous varlen KL rows on CUDA and a positive max_width"
            )
        losses = logits.new_empty(row_offsets.numel() - 1, dtype=torch.float32)
        score_grad = (
            logits.new_empty(logits.shape, dtype=torch.float32)
            if out_score_grad is None
            else out_score_grad
        )
        if losses.numel():
            varlen_kl(
                logits,
                target,
                row_offsets,
                max_width,
                losses,
                score_grad,
                normalize_target=normalize_target,
            )

        return losses, score_grad

    if max_width is not None:
        raise ValueError("max_width requires row_offsets")
    if contiguous_cuda and logits.numel() > 0 and logits.shape[-1] <= 16384:
        losses = logits.new_empty(logits.shape[:-1], dtype=torch.float32)
        score_grad = (
            logits.new_empty(logits.shape, dtype=torch.float32)
            if out_score_grad is None
            else out_score_grad
        )
        fixed_width_kl(
            logits, target, losses, score_grad, normalize_target=normalize_target
        )

        return losses, score_grad

    p = (
        target / target.sum(dim=-1, keepdim=True).clamp_min_(1e-30)
        if normalize_target
        else target
    )
    logq = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    losses = (p * (torch.log(p.clamp_min(1e-30)) - logq)).sum(dim=-1)
    score_grad = logq.exp_().mul_(p.sum(dim=-1, keepdim=True)).sub_(p)
    if out_score_grad is not None:
        score_grad = out_score_grad.copy_(score_grad)

    return losses, score_grad


@torch.no_grad
def _reference_selected_key_softmax_sums(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    clusters_per_batch: int = 64,
) -> torch.Tensor:
    """Reference probability sum over valid query tokens and grouped heads."""
    C, M, H, D = queries.shape
    S, Hk = keys.shape[0], keys.shape[1]
    G, K = indices.shape[1], indices.shape[2]
    hpg = H // G
    hk = Hk // G  # key heads per group: hpg (per-head keys) or 1 (shared)
    scale = D**-0.5
    kg = keys.reshape(S, G, hk * D).transpose(0, 1).reshape(G * S, hk * D)
    qh = queries.transpose(1, 2).reshape(C, G, hk, hpg // hk * M, D)
    offs = (torch.arange(G, device=keys.device) * S).view(1, G, 1)
    vf = valid_queries.to(torch.float32)
    out = torch.empty(C, G, K, dtype=torch.float32, device=queries.device)
    for c0 in range(0, C, clusters_per_batch):
        c1 = min(c0 + clusters_per_batch, C)
        c = c1 - c0
        kc = kg.index_select(0, (indices[c0:c1] + offs).view(-1)).view(c * G, K, hk, D)
        per_head = [
            torch.bmm(
                qh[c0:c1, :, j].reshape(c * G, -1, D), kc[:, :, j].transpose(1, 2)
            )
            for j in range(hk)
        ]
        logits = per_head[0] if hk == 1 else torch.stack(per_head, dim=1)
        p = logits.float().mul_(scale).softmax(dim=-1).view(c, G, hpg, M, K)
        p *= vf[c0:c1, None, None, :, None]
        out[c0:c1] = p.sum(dim=(2, 3))

    return out


# ---------------------------------------------------------------------------
# Selected dot-product derivatives
# ---------------------------------------------------------------------------


def _query_grad_feature_block(feature_width: int) -> int:
    """Find a supported power-of-two feature tile that divides the width."""
    block = min(256, feature_width)
    while block >= 16 and (feature_width % block or block & (block - 1)):
        block //= 2
    return block if block >= 16 else 0


def supports_indexed_query_grad(feature_width: int) -> bool:
    """Check whether the direct gather reduction supports a feature width."""
    return _query_grad_feature_block(feature_width) != 0


@torch.no_grad
def indexed_dot_product_query_grad(
    score_grad: torch.Tensor,
    indices: torch.Tensor,
    key_features: torch.Tensor,
) -> torch.Tensor:
    """Compute the query feature derivative by gathering selected key features.

    Args:
        score_grad: Score derivatives with shape [query_rows, groups, selected_keys].
        indices: Indices with the same shape as score_grad, relative to each group's keys.
        key_features: Features of shape [key_rows, groups, feature_width].

    Returns:
        FP32 query derivatives of shape [query_rows, groups, feature_width].
    """
    rows, groups, num_selected = indices.shape
    feature_width = key_features.shape[-1]
    feature_block = _query_grad_feature_block(feature_width)
    if not feature_block:
        raise ValueError(
            f"Unsupported indexed query gradient feature width {feature_width}"
        )
    output = torch.empty(
        rows, groups, feature_width, dtype=torch.float32, device=indices.device
    )
    if not rows:
        return output
    score_grad = score_grad.float()
    key_block = 16
    indexed_query_grad_kernel[(rows, groups, feature_width // feature_block)](
        indices,
        score_grad,
        key_features,
        output,
        *indices.stride(),
        *score_grad.stride(),
        *key_features.stride(),
        *output.stride(),
        num_selected,
        FEATURE_BLOCK=feature_block,
        KEY_BLOCK=key_block,
        FULL_KEY_BLOCKS=num_selected % key_block == 0,
        num_warps=1,
        num_stages=3,
    )

    return output


@torch.no_grad
def indexed_dot_product_backward(
    score_grad: torch.Tensor,
    indices: torch.Tensor,
    query_features: torch.Tensor,
    key_features: torch.Tensor | None,
    *,
    rows_per_chunk: int,
    num_keys: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Compute feature derivatives for equal-width index rows.

    Args:
        score_grad: FP32 derivatives with shape [query_rows, groups, selected_keys].
        indices: Key indices in the same layout as score_grad. Repeats are summed.
        query_features: FP32 features of shape [query_rows, groups, feature_width].
        key_features: FP32 features of shape [key_rows, groups, feature_width].
            Pass None to compute only key derivatives.
        rows_per_chunk: Maximum query rows in the dense score workspace.
        num_keys: Key count when key_features is None.

    Returns:
        Query derivatives in query_features layout, or None when skipped,
        and key derivatives in [groups, key_rows, feature_width] layout.
    """
    rows, groups, _ = score_grad.shape
    width = query_features.shape[-1]
    key_rows = key_features.shape[0] if key_features is not None else num_keys
    if key_rows is None:
        raise ValueError("num_keys is required when key_features is None")
    if rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")
    query_grad = None if key_features is None else torch.empty_like(query_features)
    key_grad = score_grad.new_zeros(groups, key_rows, width)
    if not rows:
        return query_grad, key_grad

    chunk = min(rows_per_chunk, rows)
    workspace = score_grad.new_zeros(chunk, groups, key_rows)
    keys_by_group = None if key_features is None else key_features.transpose(0, 1)
    zeros = None
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        count = end - start
        chunk_indices = indices[start:end]
        chunk_grad = score_grad[start:end]
        scores = workspace[:count]
        scores.scatter_add_(-1, chunk_indices, chunk_grad)
        scores_by_group = scores.transpose(0, 1)
        if query_grad is not None and keys_by_group is not None:
            query_grad[start:end] = torch.bmm(scores_by_group, keys_by_group).transpose(
                0, 1
            )
        key_grad.baddbmm_(
            scores_by_group.transpose(1, 2), query_features[start:end].transpose(0, 1)
        )
        if end < rows:
            if zeros is None:
                zeros = torch.zeros_like(chunk_grad)
            scores.scatter_(-1, chunk_indices, zeros[:count])

    return query_grad, key_grad


@dataclass(frozen=True)
class IndexedDotProductPanels:
    """Index metadata for a sequence of key panels.

    Attributes:
        query_rows: Query row indices repeated once for each participating panel.
        panel_indices: Panel index for each entry in query_rows.
        key_offsets: First key position of each panel in its local key sequence.
        query_indptr: Prefix sums of query counts across panels.
        row_groups: Group index of each original query row.
        row_group_starts: First original query row in each row's group.
        group_panel_ranges: Per-group (first repeated row, panel count, query count).
    """

    query_rows: torch.Tensor
    panel_indices: torch.Tensor
    key_offsets: torch.Tensor
    query_indptr: torch.Tensor
    row_groups: torch.Tensor
    row_group_starts: torch.Tensor
    group_panel_ranges: torch.Tensor


@torch.no_grad
def varlen_indexed_dot_product_backward(
    score_grad: torch.Tensor,
    indices: torch.Tensor,
    query_features: torch.Tensor,
    key_features: torch.Tensor | Callable[[int, int], torch.Tensor],
    *,
    row_offsets: torch.Tensor,
    panels: IndexedDotProductPanels,
    max_selected_keys: int,
    columns_per_chunk: int,
    out_key_grad: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute feature gradients from varlen index rows and fixed-width key panels.

    Args:
        score_grad: Contiguous flat FP32 score derivatives, one value per selected pair.
        indices: Contiguous flat group-local key indices, unique within each row.
        query_features: FP32 features of shape [query_rows, feature_width].
        key_features: Tensor of shape [panels, panel_width, feature_width], or a
            loader called with (start_column, end_column) that returns that stripe.
        row_offsets: Start offsets of the selected pairs, plus the final end offset.
        panels: Mapping from each panel to the queries that can select its keys.
        max_selected_keys: Longest index row.
        columns_per_chunk: Maximum columns of each panel used in one score workspace.
        out_key_grad: Optional output shaped like the panel tensor. Required with
            a loader. May alias key_features because each stripe is overwritten
            after the query-gradient matmul reads it.

    Returns:
        Query feature derivatives and key derivatives in the padded panel layout.
    """
    if columns_per_chunk <= 0 or max_selected_keys <= 0:
        raise ValueError("Expected positive column chunk and index row widths")
    if (
        score_grad.ndim != 1
        or score_grad.shape != indices.shape
        or not score_grad.is_contiguous()
        or not indices.is_contiguous()
        or row_offsets.shape != (len(query_features) + 1,)
        or not row_offsets.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous flat scores and indices with a boundary per query row"
        )
    if out_key_grad is None:
        if not isinstance(key_features, torch.Tensor):
            raise ValueError(
                "A key feature loader requires an explicit key gradient output"
            )
        out_key_grad = torch.empty_like(key_features)
    _, panel_width, feature_width = out_key_grad.shape
    if feature_width != query_features.shape[-1]:
        raise ValueError("Expected matching query and key feature widths")
    if (
        isinstance(key_features, torch.Tensor)
        and key_features.shape != out_key_grad.shape
    ):
        raise ValueError("Key features and key gradients must share a panel layout")

    num_rows = panels.query_rows.numel()
    query_partials = query_features.new_empty(num_rows, feature_width)
    panel_queries = query_features.index_select(0, panels.query_rows)
    for first in range(0, panel_width, columns_per_chunk):
        end = min(first + columns_per_chunk, panel_width)
        width = end - first
        workspace = query_features.new_zeros(num_rows, width)
        scatter_panel_score_grad_kernel[
            (num_rows, triton.cdiv(max_selected_keys, 512))
        ](
            score_grad,
            indices,
            panels.query_rows,
            panels.panel_indices,
            row_offsets,
            panels.key_offsets,
            panels.key_offsets.stride(0),
            workspace,
            first,
            width,
            512,
        )
        keys = (
            key_features[:, first:end]
            if isinstance(key_features, torch.Tensor)
            else key_features(first, end)
        ).float()
        if first == 0:
            gemm(
                workspace,
                keys,
                out=query_partials,
                cu_seqlens_m=panels.query_indptr,
                tuned=False,
            )
        else:
            gemm_add_inplace(
                workspace,
                keys,
                query_partials,
                cu_seqlens_m=panels.query_indptr,
                tuned=False,
            )
        # The query-gradient matmul is the last read of this key stripe.
        gemm(
            workspace.T,
            panel_queries,
            out=out_key_grad[:, first:end],
            cu_seqlens_k=panels.query_indptr,
            tuned=False,
        )
        del workspace, keys

    query_grad = torch.empty_like(query_features, memory_format=torch.contiguous_format)
    sum_panel_query_grad_kernel[(len(query_grad), triton.cdiv(feature_width, 256))](
        query_partials,
        panels.row_groups,
        panels.row_groups.stride(0),
        panels.row_group_starts,
        panels.row_group_starts.stride(0),
        panels.group_panel_ranges,
        query_grad,
        feature_width,
        256,
    )

    return query_grad, out_key_grad


# ---------------------------------------------------------------------------
# Headwise feature projections and weight gradients
# ---------------------------------------------------------------------------


ProjectionGradLayout: TypeAlias = tuple[torch.Tensor, int]

_TILES_PER_PROGRAM = 16
_TOKEN_BLOCKS_PER_PROGRAM = 8
_TOKEN_GRAD_CONFIG = dict(block=32, num_progs=66, num_warps=4, num_stages=2)
_MEAN_GRAD_CONFIG = dict(num_progs=66, num_warps=4, num_stages=2)


def build_projection_grad_layout(
    lengths: Sequence[int],
    starts: Sequence[int],
    device: torch.device,
    *,
    reduce_tokens: bool,
) -> ProjectionGradLayout:
    """Build partial-reduction metadata for independent projection gradients.

    Args:
        lengths: Number of input rows in each reduction group.
        starts: Start row of each group in the packed input.
        device: Device on which to store the metadata.
        reduce_tokens: Whether the forward reduced tokens with a masked mean.

    Returns:
        A device table and the maximum number of active partials per group.
    """
    if not lengths or len(lengths) != len(starts):
        raise ValueError("Expected one start per group length")
    config = _MEAN_GRAD_CONFIG if reduce_tokens else _TOKEN_GRAD_CONFIG
    return _build_weight_grad_layout(
        lengths,
        starts,
        config.get("block", 1),
        triton.cdiv(config["num_progs"], len(lengths)),
        device,
    )


def _check_pow2(name: str, n: int) -> None:
    if n < 16 or n & (n - 1):
        raise ValueError(f"projection {name} must be a power of two >= 16, got {n}")


def supports_inline_weight_scaling(w: torch.Tensor) -> bool:
    """Check whether weights support FP32 scaling during the kernel load."""
    return (
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.dtype == torch.float32
        and w.is_cuda
    )


def _prepare_weight(
    w: torch.Tensor, scale: float, name: str
) -> tuple[torch.Tensor, float, bool]:
    """(tensor, scale, fp32) for a weight handed to the kernels: a bf16 weight
    as is (scale already applied), or a plain contiguous fp32 parameter with
    ``scale`` applied in-kernel."""
    if w.dtype == torch.bfloat16:
        return w, 1.0, False
    if supports_inline_weight_scaling(w):
        return w, float(scale), True
    raise ValueError(
        f"{name}: expected a bf16 weight or a plain fp32 CUDA parameter, got {type(w).__name__} {w.dtype}"
    )


@torch.no_grad
def project_headwise_mean(
    input_blocks: torch.Tensor,
    valid_rows: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    scale: float,
    output_dtype: torch.dtype = torch.float32,
    weight_scale: float = 1.0,
    tiles_per_program: int = _TILES_PER_PROGRAM,
    gather: tuple[torch.Tensor, torch.Tensor] | None = None,
    round_to_tf32: bool = False,
) -> torch.Tensor:
    """Apply two per-head ReLU projections and average the valid tokens.

    Args:
        input_blocks: BF16 tokens with shape [blocks, tokens, heads, input_dim].
        valid_rows: Boolean token mask with shape [blocks, tokens].
        input_weight: First weight with shape [heads, input_dim, hidden_dim].
        output_weight: Second weight with shape [heads, hidden_dim, output_dim].
        scale: Scale of the second projection before ReLU.
        output_dtype: Storage dtype of the projected means.
        weight_scale: Scale of FP32 weights before conversion to BF16.
            BF16 weights are used as supplied.
        tiles_per_program: Number of input blocks assigned to one program.
        gather: Optional (tokens, indices) of shape [sequence, heads, input_dim]
            and [blocks * tokens] int64. Writes the gathered tokens to input_blocks.
        round_to_tf32: Round FP32 means to TF32 before storing them.

    Returns:
        Means of shape [blocks, heads, output_dim].
    """
    C, M, H, D = input_blocks.shape
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if input_blocks.dtype != torch.bfloat16:
        raise ValueError("project_headwise_mean expects bf16 q")
    if round_to_tf32 and output_dtype != torch.float32:
        raise ValueError("project_headwise_mean: round_to_tf32 needs fp32 output")
    if M > 128:
        raise ValueError(f"project_headwise_mean: tile of {M} rows exceeds 128")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    input_weight, s1, f1 = _prepare_weight(
        input_weight, weight_scale, "project_headwise_mean input_weight"
    )
    output_weight, s2, f2 = _prepare_weight(
        output_weight, weight_scale, "project_headwise_mean output_weight"
    )
    if f1 != f2:
        raise ValueError(
            "project_headwise_mean: input_weight and output_weight must both be bf16 or both fp32"
        )
    MB = max(16, triton.next_power_of_2(M))
    out = torch.empty(C, H, R, dtype=output_dtype, device=input_blocks.device)
    if C == 0:
        return out
    TPB = max(1, int(tiles_per_program))
    g_kw = {}
    q_in = input_blocks
    q_strides = input_blocks.stride()
    if gather is not None:
        q_seq, tok = gather
        if (
            q_seq.dtype != torch.bfloat16
            or q_seq.shape[1:] != (H, D)
            or q_seq.stride(-1) != 1
        ):
            raise ValueError(
                "project_headwise_mean gather: q must be [sq, H, D] bf16 with unit last stride"
            )
        if (
            tok.dtype != torch.int64
            or tok.numel() != C * M
            or not input_blocks.is_contiguous()
        ):
            raise ValueError(
                "project_headwise_mean gather: token_idx [C * M] int64, contiguous input_blocks output"
            )
        q_in = q_seq
        q_strides = (0, q_seq.stride(0), q_seq.stride(1), q_seq.stride(2))
        g_kw = dict(
            GATHER=True,
            gather_indices=tok,
            gathered_tokens=input_blocks,
            gathered_block_stride=input_blocks.stride(0),
            gathered_token_stride=input_blocks.stride(1),
            gathered_head_stride=input_blocks.stride(2),
        )
    project_and_mean_kernel[(triton.cdiv(C, TPB), H)](
        q_in,
        valid_rows,
        input_weight,
        output_weight,
        out,
        *q_strides,
        *valid_rows.stride(),
        *input_weight.stride(),
        *output_weight.stride(),
        *out.stride(),
        C,
        M,
        scale,
        s1,
        MB=MB,
        D=D,
        HID=HID,
        R=R,
        TPB=TPB,
        W_FP32=f1,
        TF32_OUT=round_to_tf32,
        num_warps=4,
        num_stages=2,
        **g_kw,
    )
    return out


@torch.no_grad
def project_headwise(
    inputs: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
    block: int = 64,
    weight_scale: float = 1.0,
    blocks_per_program: int = _TOKEN_BLOCKS_PER_PROGRAM,
    return_row_max: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply two per-head projections with ReLU after each matmul.

    Args:
        inputs: BF16 tokens of shape [tokens, heads, input_dim].
        input_weight: First weight of shape [heads, input_dim, hidden_dim].
        output_weight: Second weight of shape [heads, hidden_dim, output_dim].
        output_dtype: Storage dtype of the projected features.
        block: Number of tokens in each matrix tile.
        weight_scale: Scale of FP32 weights before conversion to BF16.
            BF16 weights are used as supplied.
        blocks_per_program: Number of token tiles assigned to one program.
        return_row_max: Also return the FP32 maximum per token and head.

    Returns:
        Features of shape [tokens, heads, output_dim] and optional maxima
        of shape [tokens, heads].
    """
    S, H, D = inputs.shape
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if inputs.dtype != torch.bfloat16:
        raise ValueError("project_headwise expects bf16 inputs")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    input_weight, s1, f1 = _prepare_weight(
        input_weight, weight_scale, "project_headwise input_weight"
    )
    output_weight, s2, f2 = _prepare_weight(
        output_weight, weight_scale, "project_headwise output_weight"
    )
    if f1 != f2:
        raise ValueError(
            "project_headwise: input_weight and output_weight must both be bf16 or both fp32"
        )
    out = torch.empty(S, H, R, dtype=output_dtype, device=inputs.device)
    amax = (
        torch.empty(S, H, dtype=torch.float32, device=inputs.device)
        if return_row_max
        else out
    )
    if S == 0:
        return (out, amax) if return_row_max else out
    NBLK = max(1, int(blocks_per_program))
    project_tokens_kernel[(triton.cdiv(S, block * NBLK), H)](
        inputs,
        input_weight,
        output_weight,
        out,
        amax,
        *inputs.stride(),
        *input_weight.stride(),
        *output_weight.stride(),
        *out.stride(),
        S,
        s1,
        BS=block,
        D=D,
        HID=HID,
        R=R,
        NBLK=NBLK,
        W_FP32=f1,
        AMAX=return_row_max,
        num_warps=4,
        num_stages=2,
    )
    return (out, amax) if return_row_max else out


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 -> fp32: the eager graph's bf16 weight-gradient rounding."""
    return x.to(torch.bfloat16).to(torch.float32)


def _reduce_weight_grad_partials(
    first: torch.Tensor, second: torch.Tensor, layout: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum active partials and round the resulting weight gradients to BF16."""
    num_groups, num_partials = first.shape[:2]
    outputs = tuple(
        v.new_empty((num_groups, *v.shape[2:]), dtype=dtype) for v in (first, second)
    )
    width1, width2 = (v.numel() // num_groups for v in outputs)
    cols = 64
    grid = (triton.cdiv(width1, cols) + triton.cdiv(width2, cols), num_groups)
    reduce_weight_grad_partials_kernel[grid](
        first,
        second,
        *outputs,
        layout,
        width1,
        width2,
        num_partials,
        REDUCE=triton.next_power_of_2(num_partials),
        COLS=cols,
    )
    return outputs


def _build_weight_grad_layout(
    lengths: Sequence[int],
    starts: Sequence[int],
    row_block: int,
    max_programs: int,
    device: torch.device,
) -> ProjectionGradLayout:
    """Pack valid row counts, partial sizes, first rows, and active partial counts."""
    blocks = [triton.cdiv(n, row_block) for n in lengths]
    spans = [triton.cdiv(n, min(n, max_programs)) for n in blocks]
    counts = [triton.cdiv(n, span) for n, span in zip(blocks, spans, strict=True)]
    # Row count, blocks per partial, first row, and active partial count.
    table = torch.tensor(
        list(zip(lengths, spans, starts, counts, strict=True)),
        dtype=torch.int32,
        pin_memory=True,
    ).to(device, non_blocking=True)
    return table, max(counts)


@torch.no_grad
def project_headwise_weight_grad(
    inputs: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    feature_grad: torch.Tensor,
    block: Optional[int] = None,
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    num_groups: int = 1,
    group_lengths: tuple[int, ...] | None = None,
    grad_layout: ProjectionGradLayout | None = None,
    grad_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate the two weights of the per-token projection.

    Args:
        inputs: BF16 tokens of shape [tokens, heads, input_dim].
        input_weight: First BF16 projection weight.
        output_weight: Second BF16 projection weight.
        feature_grad: Output derivatives with shape [tokens, heads, output_dim]
            or [tokens, groups, heads_per_group, output_dim].
        block: Number of tokens in each matrix tile.
        num_progs: Maximum program partials per group.
        num_warps: Warps per program.
        num_stages: Pipeline stages.
        num_groups: Number of independent reductions over tokens.
        group_lengths: Optional valid lengths within equally padded groups.
        grad_layout: Precomputed layout for variable-length groups.
        grad_dtype: Storage dtype for variable-length group gradients.

    Returns:
        The two weight gradients, rounded to BF16 before storage. Grouped
        reductions retain a leading group dimension.
    """
    total, H, D = inputs.shape
    S = total // num_groups
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if inputs.dtype != torch.bfloat16 or input_weight.dtype != torch.bfloat16:
        raise ValueError("project_headwise_weight_grad expects bf16 inputs and weights")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if feature_grad.dim() == 3:
        feature_grad = feature_grad.unsqueeze(1)  # [S, 1, H, R]
    if (
        feature_grad.shape[0] != total
        or feature_grad.shape[1] * feature_grad.shape[2] != H
        or feature_grad.shape[3] != R
    ):
        raise ValueError(
            f"feature_grad shape {tuple(feature_grad.shape)} does not match [S={total}, H={H}, R={R}]"
        )
    hpg = feature_grad.shape[2]
    if feature_grad.dtype != torch.bfloat16:
        feature_grad = feature_grad.float()
    cfg = _TOKEN_GRAD_CONFIG
    block = block or cfg["block"]
    # Each group already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], num_groups)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    nblk = triton.cdiv(S, block)
    nprog = max(1, min(num_progs, nblk))
    bpp = triton.cdiv(nblk, nprog)
    nprog = triton.cdiv(nblk, bpp)
    group_layout = None
    if grad_layout is not None:
        group_layout, nprog = grad_layout
    elif group_lengths is not None:
        group_layout, nprog = _build_weight_grad_layout(
            group_lengths, range(0, num_groups * S, S), block, num_progs, inputs.device
        )
    p1 = torch.empty(
        num_groups, nprog, H, D, HID, dtype=torch.float32, device=inputs.device
    )
    p2 = torch.empty(
        num_groups, nprog, H, HID, R, dtype=torch.float32, device=inputs.device
    )
    if S == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 can reuse the key projection intermediates for both weight gradients.
    fused_weights = (
        D == HID == R == 128
        and block == 32
        and num_warps == 4
        and is_blackwell(inputs.device)
    )
    for which in (0,) if fused_weights else (1, 2):
        project_tokens_weight_grad_kernel[(nprog, H, num_groups)](
            inputs,
            input_weight,
            output_weight,
            feature_grad,
            p1,
            p2,
            *inputs.stride(),
            *input_weight.stride(),
            *output_weight.stride(),
            feature_grad.stride(0),
            *feature_grad.stride()[1:],
            S,
            bpp,
            group_layout,
            HPG=hpg,
            WHICH=which,
            BS=block,
            D=D,
            HID=HID,
            R=R,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if num_groups == 1 and group_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if group_layout is not None:
        return _reduce_weight_grad_partials(p1, p2, group_layout, grad_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))


@torch.no_grad
def project_headwise_mean_weight_grad(
    input_blocks: torch.Tensor,
    valid_rows: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    scale: float,
    feature_grad: torch.Tensor,
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    num_groups: int = 1,
    group_lengths: tuple[int, ...] | None = None,
    grad_layout: ProjectionGradLayout | None = None,
    grad_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate the two weights of the masked mean projection.

    Args:
        input_blocks: BF16 tokens of shape [blocks, tokens, heads, input_dim].
        valid_rows: Boolean token mask of shape [blocks, tokens].
        input_weight: First BF16 projection weight.
        output_weight: Second BF16 projection weight.
        scale: Scale of the second projection before ReLU.
        feature_grad: Derivatives of the means, shape [blocks, heads, output_dim].
        num_progs: Maximum program partials per group.
        num_warps: Warps per program.
        num_stages: Pipeline stages.
        num_groups: Number of independent reductions over blocks.
        group_lengths: Optional valid lengths within equally padded groups.
        grad_layout: Precomputed layout for variable-length groups.
        grad_dtype: Storage dtype for variable-length group gradients.

    Returns:
        The two weight gradients, rounded to BF16 before storage. Grouped
        reductions retain a leading group dimension.
    """
    total, M, H, D = input_blocks.shape
    C = total // num_groups
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if input_blocks.dtype != torch.bfloat16 or input_weight.dtype != torch.bfloat16:
        raise ValueError("project_headwise_mean_weight_grad expects bf16 q and weights")
    if M > 128:
        raise ValueError(
            f"project_headwise_mean_weight_grad: tile of {M} rows exceeds 128"
        )
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if feature_grad.shape != (total, H, R):
        raise ValueError(
            f"feature_grad shape {tuple(feature_grad.shape)} != {(total, H, R)}"
        )
    feature_grad = feature_grad.float()
    cfg = _MEAN_GRAD_CONFIG
    # Each group already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], num_groups)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    MB = max(16, triton.next_power_of_2(M))
    nprog = max(1, min(num_progs, C))
    tpp = triton.cdiv(C, nprog)
    nprog = triton.cdiv(C, tpp) if C else 1
    group_layout = None
    if grad_layout is not None:
        group_layout, nprog = grad_layout
    elif group_lengths is not None:
        group_layout, nprog = _build_weight_grad_layout(
            group_lengths,
            range(0, num_groups * C, C),
            1,
            num_progs,
            input_blocks.device,
        )
    p1 = torch.empty(
        num_groups, nprog, H, D, HID, dtype=torch.float32, device=input_blocks.device
    )
    p2 = torch.empty(
        num_groups, nprog, H, HID, R, dtype=torch.float32, device=input_blocks.device
    )
    if C == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 accumulates tcgen05 MMAs in 512 TMEM columns per CTA.
    tmem_limited = get_dev_cap_num(input_blocks.device) // 10 == 10
    for which in (1, 2):
        hb = min(HID, 64) if which == 1 and tmem_limited else HID
        project_and_mean_weight_grad_kernel[(nprog, H, num_groups * (HID // hb))](
            input_blocks,
            valid_rows,
            input_weight,
            output_weight,
            feature_grad,
            p1,
            p2,
            *input_blocks.stride(),
            *valid_rows.stride(),
            *input_weight.stride(),
            *output_weight.stride(),
            *feature_grad.stride(),
            C,
            M,
            scale,
            tpp,
            group_layout,
            WHICH=which,
            MB=MB,
            D=D,
            HID=HID,
            R=R,
            HB=hb,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if num_groups == 1 and group_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if group_layout is not None:
        return _reduce_weight_grad_partials(p1, p2, group_layout, grad_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))
