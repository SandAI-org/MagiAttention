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
