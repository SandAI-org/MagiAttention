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

"""Feature gradients for dot products evaluated at selected key indices."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
from quack.gemm_interface import gemm, gemm_add_inplace

from magi_attention.kernel.triton.indexed_dot_product import (
    indexed_query_grad_kernel,
    scatter_panel_score_grad_kernel,
    sum_panel_query_grad_kernel,
)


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
