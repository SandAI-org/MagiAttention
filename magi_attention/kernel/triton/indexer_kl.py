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

"""Triton kernels for selected-key probabilities and row-wise KL."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_selected_key_softmax(
    queries: tl.tensor,
    keys: tl.tensor,
    indices: tl.tensor,
    valid_queries: tl.tensor,
    output: tl.tensor,
    row_offsets: tl.tensor,
    key_offsets: tl.tensor,
    NUM_GROUPS: tl.constexpr,
    query_cluster_stride: tl.tensor,
    query_token_stride: tl.tensor,
    query_head_stride: tl.tensor,
    query_feature_stride: tl.tensor,
    key_token_stride: tl.tensor,
    key_head_stride: tl.tensor,
    key_feature_stride: tl.tensor,
    index_cluster_stride: tl.tensor,
    index_group_stride: tl.tensor,
    index_key_stride: tl.tensor,
    mask_cluster_stride: tl.tensor,
    mask_token_stride: tl.tensor,
    output_cluster_stride: tl.tensor,
    output_group_stride: tl.tensor,
    output_key_stride: tl.tensor,
    num_query_tokens: tl.tensor,
    num_selected_keys: tl.tensor,
    scale: tl.tensor,
    QUERY_HEADS_PER_GROUP: tl.constexpr,
    KEY_HEADS_PER_GROUP: tl.constexpr,
    QUERY_HEADS_PER_KEY_HEAD: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    PADDED_QUERY_TOKENS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KEY_BLOCK: tl.constexpr,
    ROUND_LOGITS: tl.constexpr,
    FULL_KEY_BLOCKS: tl.constexpr,
) -> None:
    """Sum selected-key softmax probabilities over valid query tokens and heads."""
    c = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    QUERY_BLOCK_ROWS: tl.constexpr = PADDED_HEADS * PADDED_QUERY_TOKENS
    rows = tl.arange(0, QUERY_BLOCK_ROWS)
    hl = rows // PADDED_QUERY_TOKENS  # head within the block
    mm = rows % PADDED_QUERY_TOKENS  # query within the tile
    rmask = (hl < QUERY_HEADS_PER_KEY_HEAD) & (mm < num_query_tokens)
    dcol = tl.arange(0, HEAD_DIM)
    jj = tl.arange(0, KEY_BLOCK)
    vrow = tl.load(
        valid_queries + c * mask_cluster_stride + mm * mask_token_stride,
        mask=rmask,
        other=0,
    )
    vf = vrow.to(tl.float32)
    if row_offsets is None:
        idx_base = indices + c * index_cluster_stride + g * index_group_stride
        out_base = output + c * output_cluster_stride + g * output_group_stride
        key_base = 0
    else:
        row = c * NUM_GROUPS + g
        offset = tl.load(row_offsets + row).to(tl.int64)
        num_selected_keys = tl.load(row_offsets + row + 1) - offset
        idx_base = indices + offset
        out_base = output + offset
        key_base = tl.load(key_offsets + row) if key_offsets is not None else 0
    for hb in tl.static_range(KEY_HEADS_PER_GROUP):
        kh = g * KEY_HEADS_PER_GROUP + hb
        qh = g * QUERY_HEADS_PER_GROUP + hb * QUERY_HEADS_PER_KEY_HEAD + hl
        q_blk = tl.load(
            queries
            + c * query_cluster_stride
            + mm[:, None] * query_token_stride
            + qh[:, None] * query_head_stride
            + dcol[None, :] * query_feature_stride,
            mask=rmask[:, None],
            other=0,
        )  # [QUERY_BLOCK_ROWS, HEAD_DIM]
        # Compute the softmax normalizers across all selected keys.
        m_i = tl.full([QUERY_BLOCK_ROWS], float("-inf"), tl.float32)
        l_i = tl.zeros([QUERY_BLOCK_ROWS], tl.float32)
        for j0 in range(0, num_selected_keys, KEY_BLOCK):
            jcol = j0 + jj
            jmask = jcol < num_selected_keys
            if FULL_KEY_BLOCKS:
                sel = tl.load(idx_base + jcol * index_key_stride)
                k_blk = tl.load(
                    keys
                    + (key_base + sel[:, None]).to(tl.int64) * key_token_stride
                    + kh * key_head_stride
                    + dcol[None, :] * key_feature_stride
                )  # [KEY_BLOCK, HEAD_DIM]
            else:
                sel = tl.load(idx_base + jcol * index_key_stride, mask=jmask, other=0)
                k_blk = tl.load(
                    keys
                    + (key_base + sel[:, None]).to(tl.int64) * key_token_stride
                    + kh * key_head_stride
                    + dcol[None, :] * key_feature_stride,
                    mask=jmask[:, None],
                    other=0,
                )  # [KEY_BLOCK, HEAD_DIM]
            if ROUND_LOGITS:
                s = tl.dot(q_blk, tl.trans(k_blk)).to(q_blk.dtype).to(tl.float32)
            else:
                s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
            # the where also pins the op order (mul, then sub below: no FMA)
            s = tl.where(jmask[None, :], s * scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(p, 1)
            m_i = m_new
        w = tl.where(rmask, vf / l_i, 0.0)
        # Recompute logits and sum probabilities across valid queries.
        for j0 in range(0, num_selected_keys, KEY_BLOCK):
            jcol = j0 + jj
            jmask = jcol < num_selected_keys
            if FULL_KEY_BLOCKS:
                sel = tl.load(idx_base + jcol * index_key_stride)
                k_blk = tl.load(
                    keys
                    + (key_base + sel[:, None]).to(tl.int64) * key_token_stride
                    + kh * key_head_stride
                    + dcol[None, :] * key_feature_stride
                )
            else:
                sel = tl.load(idx_base + jcol * index_key_stride, mask=jmask, other=0)
                k_blk = tl.load(
                    keys
                    + (key_base + sel[:, None]).to(tl.int64) * key_token_stride
                    + kh * key_head_stride
                    + dcol[None, :] * key_feature_stride,
                    mask=jmask[:, None],
                    other=0,
                )
            if ROUND_LOGITS:
                s = tl.dot(q_blk, tl.trans(k_blk)).to(q_blk.dtype).to(tl.float32)
            else:
                s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
            s = tl.where(jmask[None, :], s * scale, float("-inf"))
            p = tl.exp(s - m_i[:, None]) * w[:, None]
            col = tl.sum(p, 0)  # [KEY_BLOCK]
            optr = out_base + jcol * output_key_stride
            if FULL_KEY_BLOCKS:
                if hb > 0:
                    col += tl.load(optr)
                tl.store(optr, col)
            else:
                if hb > 0:
                    col += tl.load(optr, mask=jmask, other=0.0)
                tl.store(optr, col, mask=jmask)


@triton.jit
def _normalize_probability_rows(
    values_ptr: tl.tensor, row_width: tl.tensor, BLOCK: tl.constexpr
) -> None:
    """Normalize each row by its probability sum."""
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    location = values_ptr + row.to(tl.int64) * row_width + col
    value = tl.load(location, mask=col < row_width, other=0.0)
    total = tl.maximum(tl.sum(value, axis=0), 1e-30)
    tl.store(location, value / total, mask=col < row_width)


@triton.jit
def _fixed_width_kl_rows(
    logits: tl.tensor,
    target_probs: tl.tensor,
    row_losses: tl.tensor,
    score_grad: tl.tensor,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    NORMALIZE_TARGET: tl.constexpr,
) -> None:
    """Compute one fixed-width KL row and its derivative with respect to logits."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offset = row * ROW_WIDTH + col
    valid = col < ROW_WIDTH
    score = tl.load(logits + offset, valid, float("-inf")).to(tl.float32)
    p = tl.load(target_probs + offset, valid, 0.0)
    if NORMALIZE_TARGET:
        p /= tl.maximum(tl.sum(p, axis=0), 1e-30)
    shifted = score - tl.max(score, axis=0)
    exp = tl.exp(shifted)
    normalizer = tl.sum(exp, axis=0)
    log_q = tl.where(valid, shifted - tl.log(normalizer), 0.0)
    row_kl = tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - log_q), axis=0)
    grad = exp / normalizer * tl.sum(p, axis=0) - p
    tl.store(row_losses + row, row_kl)
    tl.store(score_grad + offset, grad, valid)


@triton.jit
def _varlen_kl_rows(
    logits: tl.tensor,
    target_probs: tl.tensor,
    row_offsets: tl.tensor,
    row_losses: tl.tensor,
    score_grad: tl.tensor,
    BLOCK: tl.constexpr,
    NORMALIZE_TARGET: tl.constexpr,
) -> None:
    """Compute one variable-length KL row and its derivative with respect to logits."""
    row = tl.program_id(0)
    lo = tl.load(row_offsets + row).to(tl.int64)
    hi = tl.load(row_offsets + row + 1).to(tl.int64)
    x = lo + tl.arange(0, BLOCK)
    mask = x < hi
    p = tl.load(target_probs + x, mask, other=0.0)
    if NORMALIZE_TARGET:
        p /= tl.maximum(tl.sum(p, 0), 1e-30)
    v = tl.load(logits + x, mask, other=-float("inf"))
    v -= tl.max(v, 0)
    exp = tl.exp(v)
    z = tl.sum(exp, 0)
    logq = tl.where(mask, v - tl.log(z), 0.0)
    tl.store(row_losses + row, tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - logq), 0))
    tl.store(score_grad + x, exp / z * tl.sum(p, 0) - p, mask)


@triton.jit(do_not_specialize=["num_tiles"])
def _varlen_kl_tile_stats(
    logits: tl.tensor,
    target_probs: tl.tensor,
    row_offsets: tl.tensor,
    tile_stats: tl.tensor,
    num_tiles: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    """Compute partial target sums and softmax statistics for long rows."""
    row, tile = tl.program_id(0), tl.program_id(1)
    lo = tl.load(row_offsets + row).to(tl.int64)
    hi = tl.load(row_offsets + row + 1).to(tl.int64)
    x = lo + tile * BLOCK + tl.arange(0, BLOCK)
    valid = x < hi
    p = tl.load(target_probs + x, valid, other=0.0)
    v = tl.load(logits + x, valid, other=-float("inf"))
    vmax = tl.max(v, 0)
    z = tl.sum(tl.where(valid, tl.exp(v - vmax), 0.0), 0)
    dst = tile_stats + row.to(tl.int64) * 3 * num_tiles + tile
    tl.store(dst, tl.sum(p, 0))
    tl.store(dst + num_tiles, vmax)
    tl.store(dst + 2 * num_tiles, z)


@triton.jit(do_not_specialize=["num_tiles"])
def _varlen_kl_row_normalizers(
    tile_stats: tl.tensor,
    normalizers: tl.tensor,
    num_tiles: tl.tensor,
    BLOCK: tl.constexpr,
    NORMALIZE_TARGET: tl.constexpr,
) -> None:
    """Compute row normalizers for target weights and the softmax logits."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    src = tile_stats + row.to(tl.int64) * 3 * num_tiles + i
    target_mass = tl.sum(tl.load(src, i < num_tiles, other=0.0), 0)
    values = tl.load(src + num_tiles, i < num_tiles, other=-float("inf"))
    vmax = tl.max(values, 0)
    z = tl.sum(
        tl.load(src + 2 * num_tiles, i < num_tiles, other=0.0) * tl.exp(values - vmax),
        0,
    )
    inv_mass = 1.0 / tl.maximum(target_mass, 1e-30) if NORMALIZE_TARGET else 1.0
    tl.store(normalizers + row * 4, inv_mass)
    tl.store(normalizers + row * 4 + 1, target_mass * inv_mass)
    tl.store(normalizers + row * 4 + 2, vmax)
    tl.store(normalizers + row * 4 + 3, z)


@triton.jit(do_not_specialize=["num_tiles"])
def _varlen_kl_tile_outputs(
    logits: tl.tensor,
    target_probs: tl.tensor,
    row_offsets: tl.tensor,
    normalizers: tl.tensor,
    partial_losses: tl.tensor,
    score_grad: tl.tensor,
    num_tiles: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    """Write each tile's score derivatives and partial KL loss."""
    row, tile = tl.program_id(0), tl.program_id(1)
    lo = tl.load(row_offsets + row).to(tl.int64)
    hi = tl.load(row_offsets + row + 1).to(tl.int64)
    x = lo + tile * BLOCK + tl.arange(0, BLOCK)
    valid = x < hi
    inv_mass = tl.load(normalizers + row * 4)
    p = tl.load(target_probs + x, valid, other=0.0) * inv_mass
    p_sum = tl.load(normalizers + row * 4 + 1)
    vmax = tl.load(normalizers + row * 4 + 2)
    z = tl.load(normalizers + row * 4 + 3)
    v = tl.load(logits + x, valid, other=-float("inf")) - vmax
    logq = tl.where(valid, v - tl.log(z), 0.0)
    row_losses = tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - logq), 0)
    tl.store(partial_losses + row.to(tl.int64) * num_tiles + tile, row_losses)
    tl.store(score_grad + x, tl.exp(v) / z * p_sum - p, valid)


@triton.jit(do_not_specialize=["num_tiles"])
def _varlen_kl_sum_losses(
    partial_losses: tl.tensor,
    losses: tl.tensor,
    num_tiles: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    """Sum the KL contributions across tiles of each row."""
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    values = tl.load(
        partial_losses + row.to(tl.int64) * num_tiles + i, i < num_tiles, other=0.0
    )
    tl.store(losses + row, tl.sum(values, 0))


@torch.no_grad
def selected_key_softmax_sums(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
    key_offsets: torch.Tensor | None = None,
    aligned_widths: bool = False,
) -> torch.Tensor:
    """Sum per-query softmax probabilities over the selected keys.

    Args:
        queries: Query tensor of shape [clusters, query_tokens, query_heads, dim].
        valid_queries: Boolean token mask of shape [clusters, query_tokens].
        keys: Key tensor of shape [key_tokens, key_heads, dim], with one head
            per group or one head per query head.
        indices: Rectangular key indices or flat varlen key indices.
        row_offsets: Cumulative flat offsets in cluster/group order.
        key_offsets: Optional base key index for every varlen row.
        aligned_widths: Every varlen row contains a multiple of 256 keys.

    Returns:
        FP32 probability sums in the index layout.
    """
    key_block = 64
    num_clusters, num_query_tokens, num_query_heads, head_dim = queries.shape
    num_key_heads = keys.shape[1]
    if row_offsets is None:
        num_groups, num_selected_keys = indices.shape[1:]
        index_strides = indices.stride()
    else:
        num_groups = (row_offsets.numel() - 1) // num_clusters
        num_selected_keys = 0
        index_strides = (0, 0, 1)
    query_heads_per_group = num_query_heads // num_groups
    key_heads_per_group = num_key_heads // num_groups
    if key_heads_per_group not in (1, query_heads_per_group):
        raise ValueError("Expected one key head per query head or group")
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(
            f"Expected a power-of-two head dimension >= 16, got {head_dim}"
        )
    query_heads_per_key_head = query_heads_per_group // key_heads_per_group
    output = torch.empty_like(
        indices, dtype=torch.float32, memory_format=torch.contiguous_format
    )
    if not output.numel():
        return output
    mask = valid_queries.view(torch.uint8)
    _sum_selected_key_softmax[(num_clusters, num_groups)](
        queries,
        keys,
        indices,
        mask,
        output,
        row_offsets,
        key_offsets,
        num_groups,
        *queries.stride(),
        *keys.stride(),
        *index_strides,
        *mask.stride(),
        *(output.stride() if row_offsets is None else (0, 0, 1)),
        num_query_tokens,
        num_selected_keys,
        head_dim**-0.5,
        QUERY_HEADS_PER_GROUP=query_heads_per_group,
        KEY_HEADS_PER_GROUP=key_heads_per_group,
        QUERY_HEADS_PER_KEY_HEAD=query_heads_per_key_head,
        PADDED_HEADS=triton.next_power_of_2(query_heads_per_key_head),
        PADDED_QUERY_TOKENS=max(16, triton.next_power_of_2(num_query_tokens)),
        HEAD_DIM=head_dim,
        KEY_BLOCK=key_block,
        ROUND_LOGITS=queries.dtype != torch.float32,
        FULL_KEY_BLOCKS=(
            num_selected_keys % key_block == 0
            if row_offsets is None
            else aligned_widths
        ),
        num_warps=4,
        num_stages=3,
    )

    return output


def normalize_probability_rows_(values: torch.Tensor) -> None:
    """Normalize contiguous probability rows in place along the last dimension."""
    width = values.shape[-1]
    rows = values.numel() // width
    _normalize_probability_rows[(rows,)](
        values, width, BLOCK=triton.next_power_of_2(width), num_warps=8
    )


def fixed_width_kl(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    row_losses: torch.Tensor,
    score_grad: torch.Tensor,
    *,
    normalize_target: bool,
) -> None:
    """Write KL values and score derivatives for equal-length rows.

    Args:
        logits: Contiguous score tensor with keys on the last axis.
        target_probs: FP32 probabilities or probability sums matching logits.
        row_losses: FP32 output with one value per row of logits.
        score_grad: FP32 output matching logits. May reuse target_probs.
        normalize_target: Divide target values in each row by their sum.
    """
    width = logits.shape[-1]
    block = triton.next_power_of_2(width)
    _fixed_width_kl_rows[(row_losses.numel(),)](
        logits,
        target_probs,
        row_losses,
        score_grad,
        width,
        block,
        NORMALIZE_TARGET=normalize_target,
        num_warps=8 if block >= 2048 else 4,
    )


def varlen_kl(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    row_offsets: torch.Tensor,
    max_width: int,
    row_losses: torch.Tensor,
    score_grad: torch.Tensor,
    *,
    normalize_target: bool,
) -> None:
    """Write KL values and score derivatives for rows delimited by offsets.

    Args:
        logits: Flat contiguous score tensor containing all rows in order.
        target_probs: Flat FP32 probabilities or probability sums.
        row_offsets: One start offset per row followed by the final end offset.
        max_width: Maximum row length. Long rows use tiled reductions.
        row_losses: FP32 output with one value per row.
        score_grad: FP32 output matching logits. May reuse target_probs.
        normalize_target: Divide target values in each row by their sum.
    """
    num_rows = row_losses.numel()
    if max_width <= 65536:
        _varlen_kl_rows[(num_rows,)](
            logits,
            target_probs,
            row_offsets,
            row_losses,
            score_grad,
            triton.next_power_of_2(max_width),
            normalize_target,
        )
        return

    tile = 1024
    num_tiles = triton.cdiv(max_width, tile)
    tile_block = triton.next_power_of_2(num_tiles)
    stats = target_probs.new_empty(num_rows, 3, num_tiles)
    normalizers = target_probs.new_empty(num_rows, 4)
    partial_losses = target_probs.new_empty(num_rows, num_tiles)
    _varlen_kl_tile_stats[(num_rows, num_tiles)](
        logits, target_probs, row_offsets, stats, num_tiles, tile
    )
    _varlen_kl_row_normalizers[(num_rows,)](
        stats, normalizers, num_tiles, tile_block, normalize_target
    )
    _varlen_kl_tile_outputs[(num_rows, num_tiles)](
        logits,
        target_probs,
        row_offsets,
        normalizers,
        partial_losses,
        score_grad,
        num_tiles,
        tile,
    )
    _varlen_kl_sum_losses[(num_rows,)](
        partial_losses, row_losses, num_tiles, tile_block
    )
