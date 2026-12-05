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

"""Index operations for derivatives of selected dot products."""

import torch
import triton
import triton.language as tl


@triton.jit
def indexed_query_grad_kernel(
    indices: tl.tensor,
    score_grad: tl.tensor,
    key_features: tl.tensor,
    query_grad: tl.tensor,
    index_row_stride: tl.tensor,
    index_group_stride: tl.tensor,
    index_key_stride: tl.tensor,
    grad_row_stride: tl.tensor,
    grad_group_stride: tl.tensor,
    grad_key_stride: tl.tensor,
    feature_key_stride: tl.tensor,
    feature_group_stride: tl.tensor,
    feature_column_stride: tl.tensor,
    output_row_stride: tl.tensor,
    output_group_stride: tl.tensor,
    output_column_stride: tl.tensor,
    num_selected: tl.tensor,
    FEATURE_BLOCK: tl.constexpr,
    KEY_BLOCK: tl.constexpr,
    FULL_KEY_BLOCKS: tl.constexpr,
) -> None:
    """Sum selected key features weighted by the derivative of their scores."""
    c = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    f = tl.program_id(2) * FEATURE_BLOCK + tl.arange(0, FEATURE_BLOCK)
    jj = tl.arange(0, KEY_BLOCK)
    acc = tl.zeros([FEATURE_BLOCK], tl.float32)
    for j0 in range(0, num_selected, KEY_BLOCK):
        jcol = j0 + jj
        if FULL_KEY_BLOCKS:
            sel = tl.load(
                indices
                + c * index_row_stride
                + g * index_group_stride
                + jcol * index_key_stride
            )
            gv = tl.load(
                score_grad
                + c * grad_row_stride
                + g * grad_group_stride
                + jcol * grad_key_stride
            )
            rows = tl.load(
                key_features
                + sel[:, None] * feature_key_stride
                + g * feature_group_stride
                + f[None, :] * feature_column_stride
            )
        else:
            jm = jcol < num_selected
            sel = tl.load(
                indices
                + c * index_row_stride
                + g * index_group_stride
                + jcol * index_key_stride,
                mask=jm,
                other=0,
            )
            gv = tl.load(
                score_grad
                + c * grad_row_stride
                + g * grad_group_stride
                + jcol * grad_key_stride,
                mask=jm,
                other=0.0,
            )
            rows = tl.load(
                key_features
                + sel[:, None] * feature_key_stride
                + g * feature_group_stride
                + f[None, :] * feature_column_stride,
                mask=jm[:, None],
                other=0.0,
            )
        acc += tl.sum(rows.to(tl.float32) * gv[:, None], 0)
    tl.store(
        query_grad
        + c * output_row_stride
        + g * output_group_stride
        + f * output_column_stride,
        acc,
    )


@triton.jit(do_not_specialize=["first_column", "num_columns"])
def scatter_panel_score_grad_kernel(
    score_grad: tl.tensor,
    indices: tl.tensor,
    query_rows: tl.tensor,
    panel_indices: tl.tensor,
    row_offsets: tl.tensor,
    key_offsets: tl.tensor,
    key_offset_stride: tl.tensor,
    output: tl.tensor,
    first_column: tl.tensor,
    num_columns: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    """Scatter selected derivatives into the current column stripe of each key panel."""
    task = tl.program_id(0)
    row = tl.load(query_rows + task)
    panel = tl.load(panel_indices + task)
    column_base = tl.load(key_offsets + panel * key_offset_stride) + first_column
    start = tl.load(row_offsets + row).to(tl.int64)
    end = tl.load(row_offsets + row + 1).to(tl.int64)
    position = start + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column = tl.load(indices + position, position < end, other=-1) - column_base
    valid = (position < end) & (column >= 0) & (column < num_columns)
    tl.store(
        output + task.to(tl.int64) * num_columns + column,
        tl.load(score_grad + position, valid, other=0.0),
        valid,
    )


@triton.jit
def sum_panel_query_grad_kernel(
    partials: tl.tensor,
    row_groups: tl.tensor,
    row_group_stride: tl.tensor,
    row_group_starts: tl.tensor,
    row_start_stride: tl.tensor,
    group_panel_ranges: tl.tensor,
    output: tl.tensor,
    FEATURE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    """Sum each query row's feature gradients across its key panels."""
    row = tl.program_id(0)
    group = tl.load(row_groups + row * row_group_stride)
    first = tl.load(group_panel_ranges + group * 3)
    num_panels = tl.load(group_panel_ranges + group * 3 + 1)
    num_rows = tl.load(group_panel_ranges + group * 3 + 2)
    local_row = row - tl.load(row_group_starts + row * row_start_stride)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for panel in range(num_panels):
        position = (first + local_row + panel * num_rows).to(tl.int64)
        total += tl.load(
            partials + position * FEATURE_WIDTH + column,
            column < FEATURE_WIDTH,
            other=0.0,
        )
    tl.store(
        output + row.to(tl.int64) * FEATURE_WIDTH + column,
        total,
        column < FEATURE_WIDTH,
    )


@triton.jit
def _panel_feature_grad(
    score_grad: tl.tensor,
    features: tl.tensor,
    query_indptr: tl.tensor,
    output: tl.tensor,
    feature_panel_stride: tl.tensor,
    feature_row_stride: tl.tensor,
    feature_col_stride: tl.tensor,
    output_panel_stride: tl.tensor,
    output_row_stride: tl.tensor,
    output_col_stride: tl.tensor,
    num_columns: tl.tensor,
    FEATURE_WIDTH: tl.constexpr,
    KEY_GRAD: tl.constexpr,
    SPLIT_COLUMNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Multiply a panel's score derivatives by its query or key features."""
    panel = tl.program_id(0)
    q_start = tl.load(query_indptr + panel)
    q_end = tl.load(query_indptr + panel + 1)
    row = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = (tl.program_id(2) % tl.cdiv(FEATURE_WIDTH, BLOCK_N)) * BLOCK_N + tl.arange(
        0, BLOCK_N
    )
    red = tl.arange(0, BLOCK_K)
    if KEY_GRAD:
        start, stop = 0, q_end - q_start
        row_is_valid = row < num_columns
        output_base = panel.to(tl.int64) * output_panel_stride
        features = features + q_start.to(tl.int64) * feature_row_stride
    else:
        start = tl.program_id(2) // tl.cdiv(FEATURE_WIDTH, BLOCK_N) * SPLIT_COLUMNS
        stop = tl.minimum(start + SPLIT_COLUMNS, num_columns)
        row_is_valid = row + q_start < q_end
        output_base = q_start.to(tl.int64) * output_row_stride
        features = features + panel.to(tl.int64) * feature_panel_stride
    if tl.sum(row_is_valid.to(tl.int32), 0) > 0:
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for k0 in range(start, stop, BLOCK_K):
            k = k0 + red
            if KEY_GRAD:
                scores = (
                    score_grad
                    + (q_start + k[None, :]).to(tl.int64) * num_columns
                    + row[:, None]
                )
            else:
                scores = (
                    score_grad
                    + (q_start + row[:, None]).to(tl.int64) * num_columns
                    + k[None, :]
                )
            a = tl.load(scores, row_is_valid[:, None] & (k[None, :] < stop), other=0.0)
            b = tl.load(
                features
                + k[:, None].to(tl.int64) * feature_row_stride
                + col[None, :] * feature_col_stride,
                (k[:, None] < stop) & (col[None, :] < FEATURE_WIDTH),
                other=0.0,
            )
            acc = tl.dot(a, b.to(tl.float32), acc, input_precision="tf32x3")
        out = (
            output
            + output_base
            + row[:, None].to(tl.int64) * output_row_stride
            + col[None, :] * output_col_stride
        )
        valid = row_is_valid[:, None] & (col[None, :] < FEATURE_WIDTH)
        if KEY_GRAD:
            tl.store(out, acc, valid)
        else:
            tl.atomic_add(out, acc, valid, sem="relaxed")


def panel_feature_gradients(
    score_grad: torch.Tensor,
    query_features: torch.Tensor,
    key_features: torch.Tensor,
    query_indptr: torch.Tensor,
    out_query_grad: torch.Tensor,
    out_key_grad: torch.Tensor,
    *,
    max_query_rows: int,
) -> None:
    """Accumulate dQ and write dK for a stripe of independent key panels.

    Args:
        score_grad: Dense score derivatives for this stripe, [query_rows, stripe_width].
        query_features: Concatenated panel query features, [query_rows, features].
        key_features: Key features for the stripe, [panels, stripe_width, features].
        query_indptr: Prefix offsets of each panel's query features.
        out_query_grad: FP32 query gradients to accumulate into, initially zero.
        out_key_grad: Destination for this stripe's key gradients.
        max_query_rows: Host upper bound on the query row count in any panel.
    """
    num_panels, width, features = key_features.shape
    block_m, block_n, block_k = 16, 64, 32
    split_columns = max(1024, triton.cdiv(width, 16 * block_k) * block_k)
    feature_tiles = triton.cdiv(features, block_n)
    _panel_feature_grad[
        (
            num_panels,
            triton.cdiv(max_query_rows, block_m),
            feature_tiles * triton.cdiv(width, split_columns),
        )
    ](
        score_grad,
        key_features,
        query_indptr,
        out_query_grad,
        *key_features.stride(),
        0,
        *out_query_grad.stride(),
        width,
        features,
        False,
        split_columns,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=2,
    )
    _panel_feature_grad[(num_panels, triton.cdiv(width, block_m), feature_tiles)](
        score_grad,
        query_features,
        query_indptr,
        out_key_grad,
        0,
        *query_features.stride(),
        *out_key_grad.stride(),
        width,
        features,
        True,
        split_columns,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=2,
    )
