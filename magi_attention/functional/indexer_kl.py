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

"""Selected-key KL and indexed dot-product derivatives."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
import triton
from quack.gemm_interface import gemm, gemm_add_inplace

from magi_attention.common.enum import IndexerKernelBackend
from magi_attention.kernel.cutedsl.selected_key_kl_target_sm100 import (
    selected_key_kl_target_sm100,
    supports_selected_key_kl_target_sm100,
)
from magi_attention.kernel.triton.indexed_dot_product import (
    indexed_query_grad_kernel,
    panel_feature_gradients,
    scatter_panel_score_grad_kernel,
    sum_panel_query_grad_kernel,
)
from magi_attention.kernel.triton.indexer_kl import (
    fixed_width_kl,
    normalize_probability_rows_,
    selected_key_softmax_sums,
    varlen_kl,
)
from magi_attention.utils.arch import is_hopper

# ---------------------------------------------------------------------------
# Selected-key targets and KL loss
# ---------------------------------------------------------------------------


KLTargetBackend: TypeAlias = Literal[IndexerKernelBackend, "torch"]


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
    _validate_kl_target_inputs(queries, valid_queries, keys, indices)

    if row_offsets is not None:
        max_width = _validate_varlen_kl_target_layout(
            queries,
            keys,
            indices,
            row_offsets=row_offsets,
            max_width=max_width,
            key_offsets=key_offsets,
            normalize=normalize,
        )
        match backend:
            case "auto" | "cutedsl" if supports_selected_key_kl_target_sm100(
                queries, keys, indices, row_offsets=row_offsets
            ):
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
            case "auto" | "triton":
                return selected_key_softmax_sums(
                    queries,
                    valid_queries,
                    keys,
                    indices,
                    row_offsets=row_offsets,
                    key_offsets=key_offsets,
                    aligned_widths=aligned_widths,
                )
            case _:
                raise ValueError(
                    f"Unsupported varlen KL target backend or layout: {backend!r}"
                )

    _validate_fixed_kl_target_layout(
        queries,
        keys,
        indices,
        max_width=max_width,
        key_offsets=key_offsets,
        aligned_widths=aligned_widths,
    )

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
    _validate_kl_loss_inputs(logits, target, out_score_grad)

    contiguous_cuda = (
        logits.is_cuda
        and logits.is_contiguous()
        and target.is_contiguous()
        and target.dtype == torch.float32
        and (out_score_grad is None or out_score_grad.is_contiguous())
    )
    if row_offsets is not None:
        max_width = _validate_varlen_kl_loss_layout(
            logits, row_offsets, max_width, contiguous_cuda=contiguous_cuda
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


# ---------------------------------------------------------------------------
# KL input validation
# ---------------------------------------------------------------------------


def _validate_kl_target_inputs(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """Check the feature, mask and index tensors shared by both target layouts."""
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


def _validate_kl_target_heads(
    queries: torch.Tensor, keys: torch.Tensor, num_groups: int
) -> None:
    """Check that key heads can be grouped with the query heads."""
    if (
        not num_groups
        or queries.shape[2] % num_groups
        or keys.shape[1] not in (num_groups, queries.shape[2])
    ):
        raise ValueError("Expected one key head per group or per query head")


def _validate_fixed_kl_target_layout(
    queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    *,
    max_width: int | None,
    key_offsets: torch.Tensor | None,
    aligned_widths: bool,
) -> None:
    """Check that the fixed-width indices match the query clusters."""
    if max_width is not None or key_offsets is not None or aligned_widths:
        raise ValueError("Varlen target metadata requires row_offsets")
    if indices.ndim != 3 or indices.shape[0] != queries.shape[0]:
        raise ValueError(
            "Expected key indices of shape [clusters, groups, selected_keys]"
        )
    _validate_kl_target_heads(queries, keys, indices.shape[1])


def _validate_varlen_kl_target_layout(
    queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    *,
    row_offsets: torch.Tensor,
    max_width: int | None,
    key_offsets: torch.Tensor | None,
    normalize: bool,
) -> int:
    """Check packed target metadata and return the validated maximum width."""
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
    clusters = queries.shape[0]
    rows = row_offsets.numel() - 1
    if (
        not queries.is_cuda
        or row_offsets.ndim != 1
        or row_offsets.device != queries.device
        or row_offsets.dtype not in (torch.int32, torch.int64)
        or not row_offsets.is_contiguous()
        or indices.ndim != 1
        or not indices.is_contiguous()
        or clusters == 0
        or rows <= 0
        or rows % clusters
    ):
        raise ValueError(
            "Expected flat CUDA indices and one offset per cluster/group row"
        )
    _validate_kl_target_heads(queries, keys, rows // clusters)

    return max_width


def _validate_kl_loss_inputs(
    logits: torch.Tensor,
    target: torch.Tensor,
    out_score_grad: torch.Tensor | None,
) -> None:
    """Check the logits, target and optional output buffer for KL."""
    if logits.shape != target.shape or logits.device != target.device:
        raise ValueError("KL logits and target must have the same shape and device")
    if out_score_grad is not None and (
        out_score_grad.shape != logits.shape
        or out_score_grad.device != logits.device
        or out_score_grad.dtype != torch.float32
    ):
        raise ValueError("Expected a float32 score gradient output matching logits")


def _validate_varlen_kl_loss_layout(
    logits: torch.Tensor,
    row_offsets: torch.Tensor,
    max_width: int | None,
    *,
    contiguous_cuda: bool,
) -> int:
    """Check packed KL loss metadata and return the validated maximum width."""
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

    return max_width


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
    max_query_rows: int | None = None,
    backend: IndexerKernelBackend = "auto",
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
        max_query_rows: Host upper bound on queries in one panel. Used by the
            Triton launch grid. Defaults to the total query rows.
        backend: Auto uses grouped CuTeDSL GEMMs on Blackwell and Triton on Hopper.

    Returns:
        Query feature derivatives and key derivatives in the padded panel layout.
    """
    _validate_varlen_feature_grad_inputs(
        score_grad,
        indices,
        query_features,
        row_offsets=row_offsets,
        columns_per_chunk=columns_per_chunk,
        max_selected_keys=max_selected_keys,
    )
    out_key_grad = _prepare_key_grad_output(query_features, key_features, out_key_grad)
    use_triton = _use_triton_feature_grad(query_features.device, backend)
    _, panel_width, feature_width = out_key_grad.shape
    num_rows = panels.query_rows.numel()
    query_partials = (
        query_features.new_zeros(num_rows, feature_width)
        if use_triton
        else query_features.new_empty(num_rows, feature_width)
    )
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
        if use_triton:
            panel_feature_gradients(
                workspace,
                panel_queries,
                keys,
                panels.query_indptr,
                query_partials,
                out_key_grad[:, first:end],
                max_query_rows=num_rows if max_query_rows is None else max_query_rows,
            )
            del workspace, keys
            continue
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


def _validate_varlen_feature_grad_inputs(
    score_grad: torch.Tensor,
    indices: torch.Tensor,
    query_features: torch.Tensor,
    *,
    row_offsets: torch.Tensor,
    columns_per_chunk: int,
    max_selected_keys: int,
) -> None:
    """Check the flat indices and score gradients used in the panel workspace."""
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


def _prepare_key_grad_output(
    query_features: torch.Tensor,
    key_features: torch.Tensor | Callable[[int, int], torch.Tensor],
    out_key_grad: torch.Tensor | None,
) -> torch.Tensor:
    """Allocate or validate the output for key feature gradients."""
    if out_key_grad is None:
        if not isinstance(key_features, torch.Tensor):
            raise ValueError(
                "A key feature loader requires an explicit key gradient output"
            )
        out_key_grad = torch.empty_like(key_features)
    _, _, feature_width = out_key_grad.shape
    if feature_width != query_features.shape[-1]:
        raise ValueError("Expected matching query and key feature widths")
    if (
        isinstance(key_features, torch.Tensor)
        and key_features.shape != out_key_grad.shape
    ):
        raise ValueError("Key features and key gradients must share a panel layout")

    return out_key_grad


def _use_triton_feature_grad(
    device: torch.device, backend: IndexerKernelBackend
) -> bool:
    """Check the requested backend and select the panel gradient implementation."""
    match backend:
        case "auto":
            return is_hopper(device)
        case "triton":
            return True
        case "cutedsl" if not is_hopper(device):
            return False
        case _:
            raise ValueError(f"Unsupported packed feature gradient backend {backend!r}")
