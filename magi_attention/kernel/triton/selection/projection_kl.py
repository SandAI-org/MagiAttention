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

"""Compute selected KL and projection gradients over ragged query and key rows."""

from typing import TypeAlias

import torch
import triton
import triton.language as tl
from quack.gemm_interface import gemm, gemm_add_inplace

from magi_attention.kernel.cutedsl.selection.target_mass_sm100 import (
    selected_target_mass_sm100,
)
from magi_attention.kernel.triton.selection.indexer_projection import (
    key_features,
    key_features_backward,
    packed_projection_layouts,
    tile_features_backward,
)
from magi_attention.kernel.triton.selection.varlen_topk import RaggedPools, device_table


@triton.jit(do_not_specialize=["first_col", "panel_width"])
def _panel_scatter(
    grad,
    ids,
    query_ids,
    panel_ids,
    offsets,
    table,
    scratch,
    first_col,
    panel_width,
    BLOCK: tl.constexpr,
):
    task = tl.program_id(0)
    row = tl.load(query_ids + task)
    panel = tl.load(panel_ids + task)
    col0 = tl.load(table + panel * 6 + 2) + first_col
    lo = tl.load(offsets + row).to(tl.int64)
    hi = tl.load(offsets + row + 1).to(tl.int64)
    c = lo + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(ids + c, c < hi, other=-1) - col0
    mask = (c < hi) & (key >= 0) & (key < panel_width)
    tl.store(
        scratch + task.to(tl.int64) * panel_width + key,
        tl.load(grad + c, mask, other=0.0),
        mask,
    )


@triton.jit
def _sum_panel_dq(partials, info, panels, out, F: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pool = tl.load(info + row * 6 + 4)
    first = tl.load(panels + pool * 3)
    n = tl.load(panels + pool * 3 + 1)
    rows = tl.load(panels + pool * 3 + 2)
    local = row - tl.load(info + row * 6 + 5)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for p in range(n):
        total += tl.load(
            partials + ((first + local + p * rows).to(tl.int64) * F) + col,
            col < F,
            other=0.0,
        )
    tl.store(out + row.to(tl.int64) * F + col, total, col < F)


@triton.jit
def _flat_kl(scores, mass, offsets, loss, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lo = tl.load(offsets + row).to(tl.int64)
    hi = tl.load(offsets + row + 1).to(tl.int64)
    x = lo + tl.arange(0, BLOCK)
    mask = x < hi
    p = tl.load(mass + x, mask, other=0.0)
    p /= tl.maximum(tl.sum(p, 0), 1e-30)
    v = tl.load(scores + x, mask, other=-float("inf"))
    v -= tl.max(v, 0)
    exp = tl.exp(v)
    z = tl.sum(exp, 0)
    logq = tl.where(mask, v - tl.log(z), 0.0)
    tl.store(loss + row, tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - logq), 0))
    tl.store(mass + x, exp / z * tl.sum(p, 0) - p, mask)


@triton.jit(do_not_specialize=["tiles"])
def _kl_tile_stats(scores, mass, offsets, stats, tiles, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    lo = tl.load(offsets + row).to(tl.int64)
    hi = tl.load(offsets + row + 1).to(tl.int64)
    x = lo + tile * BLOCK + tl.arange(0, BLOCK)
    valid = x < hi
    p = tl.load(mass + x, valid, other=0.0)
    v = tl.load(scores + x, valid, other=-float("inf"))
    vmax = tl.max(v, 0)
    z = tl.sum(tl.where(valid, tl.exp(v - vmax), 0.0), 0)
    dst = stats + row.to(tl.int64) * 3 * tiles + tile
    tl.store(dst, tl.sum(p, 0))
    tl.store(dst + tiles, vmax)
    tl.store(dst + 2 * tiles, z)


@triton.jit(do_not_specialize=["tiles"])
def _kl_row_norm(stats, norm, tiles, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    src = stats + row.to(tl.int64) * 3 * tiles + i
    mass = tl.sum(tl.load(src, i < tiles, other=0.0), 0)
    values = tl.load(src + tiles, i < tiles, other=-float("inf"))
    vmax = tl.max(values, 0)
    z = tl.sum(
        tl.load(src + 2 * tiles, i < tiles, other=0.0) * tl.exp(values - vmax), 0
    )
    inv_mass = 1.0 / tl.maximum(mass, 1e-30)
    tl.store(norm + row * 4, inv_mass)
    tl.store(norm + row * 4 + 1, mass * inv_mass)
    tl.store(norm + row * 4 + 2, vmax)
    tl.store(norm + row * 4 + 3, z)


@triton.jit(do_not_specialize=["tiles"])
def _kl_tile_grad(scores, mass, offsets, norm, partial, tiles, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    lo = tl.load(offsets + row).to(tl.int64)
    hi = tl.load(offsets + row + 1).to(tl.int64)
    x = lo + tile * BLOCK + tl.arange(0, BLOCK)
    valid = x < hi
    inv_mass = tl.load(norm + row * 4)
    p = tl.load(mass + x, valid, other=0.0) * inv_mass
    p_sum = tl.load(norm + row * 4 + 1)
    vmax = tl.load(norm + row * 4 + 2)
    z = tl.load(norm + row * 4 + 3)
    v = tl.load(scores + x, valid, other=-float("inf")) - vmax
    logq = tl.where(valid, v - tl.log(z), 0.0)
    loss = tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - logq), 0)
    tl.store(partial + row.to(tl.int64) * tiles + tile, loss)
    tl.store(mass + x, tl.exp(v) / z * p_sum - p, valid)


@triton.jit(do_not_specialize=["tiles"])
def _kl_row_loss(partial, losses, tiles, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    values = tl.load(partial + row.to(tl.int64) * tiles + i, i < tiles, other=0.0)
    tl.store(losses + row, tl.sum(values, 0))


def _wide_kl(scores, mass, offsets, losses, width):
    rows = losses.numel()
    tile = 1024
    tiles = triton.cdiv(width, tile)
    stats = mass.new_empty(rows, 3, tiles)
    norm = mass.new_empty(rows, 4)
    partial = mass.new_empty(rows, tiles)
    _kl_tile_stats[(rows, tiles)](scores, mass, offsets, stats, tiles, tile)
    _kl_row_norm[(rows,)](stats, norm, tiles, triton.next_power_of_2(tiles))
    _kl_tile_grad[(rows, tiles)](scores, mass, offsets, norm, partial, tiles, tile)
    _kl_row_loss[(rows,)](partial, losses, tiles, triton.next_power_of_2(tiles))


def feature_grads(plan, grad, ids, qf, kf, key, wk, wk2, panel_ids, panel_reduction):
    # Every stripe has work from ALL pools. Limit the dense scatter scratch
    # by the largest pool already handled by the serial implementation.
    panel = plan.panel_width
    f = qf.shape[-1]
    r = len(plan.panel_queries)
    largest = max(n * rows for n, rows in zip(plan.keys, plan.rows, strict=True))
    budget = min(2 << 30, max(64 << 20, largest, plan.uniform_workspace * 3 // 4))
    width = min(panel, max(128, (budget // (4 * r * 128)) * 128))
    if plan.small_scores is not None:
        # Convert only a stripe of losslessly compressed key features for TF32 GEMM.
        width = min(
            width,
            max(128, (8 * 1024**2 // (4 * f * (len(key) // panel) * 128)) * 128),
        )
    dq_parts = qf.new_empty(r, f)
    queries = qf.index_select(0, plan.panel_queries)
    stream_features = kf is None
    feature_storage = (
        qf.new_empty(len(key), f, dtype=torch.bfloat16) if stream_features else kf
    )
    panels = feature_storage.view(-1, panel, f)
    raw = key.view(-1, panel, *key.shape[1:])
    for first in range(0, panel, width):
        n = min(width, panel - first)
        scratch = qf.new_zeros(r, n)
        # The number of panel/query tasks can exceed CUDA's grid.y limit.
        _panel_scatter[(r, triton.cdiv(max(plan.widths), 512))](
            grad,
            ids,
            plan.panel_queries,
            panel_ids,
            plan.offsets,
            plan.panels,
            scratch,
            first,
            n,
            512,
        )
        dst = panels[:, first : first + n]
        if stream_features:
            source = (
                raw[:, first : first + n]
                .reshape(-1, *key.shape[1:])
                .expand(-1, wk.size(0), -1)
            )
            keys = key_features(source, wk, wk2).view(-1, n, f)
        else:
            keys = dst.float()
        if first == 0:
            gemm(
                scratch,
                keys,
                out=dq_parts,
                cu_seqlens_m=plan.cu_panel_rows,
                tuned=False,
            )
        else:
            gemm_add_inplace(
                scratch, keys, dq_parts, cu_seqlens_m=plan.cu_panel_rows, tuned=False
            )
        # dQ is the last reader of these private features. dK reuses exactly
        # this stripe, and its consumer rounds to BF16 in the projection.
        gemm(scratch.T, queries, out=dst, cu_seqlens_k=plan.cu_panel_rows, tuned=False)
        del scratch, keys
    dq = torch.empty_like(qf)
    _sum_panel_dq[(len(qf), triton.cdiv(f, 256))](
        dq_parts, plan.row_info, panel_reduction, dq, f, 256
    )
    return dq, feature_storage


def score_grad(
    plan: RaggedPools,
    query: torch.Tensor,
    valid: torch.Tensor,
    key: torch.Tensor,
    ids: torch.Tensor,
    selected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return selected_score_grad(
        query,
        valid,
        key,
        ids,
        selected,
        plan.offsets,
        plan.key_bases,
        max(plan.widths),
        all(k % 256 == 0 for k in plan.widths),
    )


def selected_score_grad(
    query: torch.Tensor,
    valid: torch.Tensor,
    key: torch.Tensor,
    ids: torch.Tensor,
    selected: torch.Tensor,
    offsets: torch.Tensor,
    bases: torch.Tensor,
    width: int,
    aligned: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute row losses and overwrite target mass with the selected-score gradient."""
    losses = selected.new_empty(len(query))
    mass = selected_target_mass_sm100(
        query,
        valid,
        key,
        ids.view(1, 1, -1),
        row_offsets=offsets,
        max_width=width,
        key_bases=bases,
        aligned_widths=aligned,
    ).flatten()
    if width > 65536:
        _wide_kl(selected, mass, offsets, losses, width)
    else:
        _flat_kl[(len(query),)](
            selected, mass, offsets, losses, triton.next_power_of_2(width)
        )
    return losses, mass


@triton.jit
def _cast_projections(q, k, q2, k2, out, scale, N: tl.constexpr, BLOCK: tl.constexpr):
    weight = tl.program_id(1)
    if weight == 0:
        src = q
    elif weight == 1:
        src = k
    elif weight == 2:
        src = q2
    else:
        src = k2
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + col, col < N, other=0)
    tl.store(out + weight * N + col, x.to(tl.float32) * scale, col < N)


def _projection_weights(weights, lr_mult, dtype):
    # SM100 packed training uses four same-shape projections. Respect tensor
    # dispatch for sharded subclasses and strided user-supplied parameters.
    if all(
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.is_contiguous()
        and w.dtype in (torch.float32, torch.bfloat16)
        and w.shape == weights[0].shape
        for w in weights
    ):
        base = weights[0]
        out = torch.empty((4, *base.shape), device=base.device, dtype=dtype)
        n = base.numel()
        _cast_projections[(triton.cdiv(n, 256), 4)](*weights, out, lr_mult, n, 256)
        return out.unbind()
    return tuple((w * lr_mult).to(dtype).contiguous() for w in weights)


def packed_weight_gradients(
    weights, lr_mult, plan, grad_layout, query, valid, key, qf, kf, ids, mass
):
    heads = query.shape[-2]
    rank = weights[-1].shape[-1]
    wq, wk, wq2, wk2 = _projection_weights(weights, lr_mult, query.dtype)
    panel_ids, panel_reduction, (query_layout, key_layout) = grad_layout
    dq, dk = feature_grads(
        plan, mass, ids, qf, kf, key, wk, wk2, panel_ids, panel_reduction
    )
    dwq, dwq2 = tile_features_backward(
        query,
        valid,
        wq,
        wq2,
        query.shape[-1] ** -0.5,
        dq.view(-1, heads, rank),
        pools=len(plan.rows),
        projection_layout=query_layout,
        projection_dtype=torch.bfloat16,
    )
    dwk, dwk2 = key_features_backward(
        key.expand(-1, heads, -1),
        wk,
        wk2,
        dk.view(-1, heads, rank),
        pools=len(plan.rows),
        projection_layout=key_layout,
        projection_dtype=torch.bfloat16,
    )
    return dwq, dwk, dwq2, dwk2


PackedProjectionGradLayout: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    tuple[tuple[torch.Tensor, int], tuple[torch.Tensor, int]],
]


def make_grad_layout(
    plan: RaggedPools, device: torch.device
) -> PackedProjectionGradLayout:
    """Build panel indices and packed Q/K projection reduction tables."""
    cumulative = 0
    pids: list[torch.Tensor] = []
    parts: list[tuple[int, int, int]] = []
    for r, n in zip(plan.rows, plan.keys, strict=True):
        count = triton.cdiv(n, plan.panel_width)
        parts.append((cumulative, count, r))
        for _ in range(count):
            pids.append(torch.full((r,), len(pids), dtype=torch.int32))
        cumulative += r * count
    return (
        device_table(torch.cat(pids), device),
        device_table(parts, device),
        packed_projection_layouts(plan.rows, plan.keys, plan.key_starts[:-1], device),
    )


@triton.jit(do_not_specialize=["num_pools"])
def _projection_sum(
    a,
    b,
    c,
    d,
    da,
    db,
    dc,
    dd,
    grad,
    scales,
    N: tl.constexpr,
    num_pools,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    which = tl.program_id(1)
    if which == 0:
        src, dst = a, da
    elif which == 1:
        src, dst = b, db
    elif which == 2:
        src, dst = c, dc
    else:
        src, dst = d, dd
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for pool in range(num_pools):
        weight = tl.load(grad + pool) * tl.load(scales + pool)
        total += weight * tl.load(src + pool * N + col, col < N, other=0.0).to(
            tl.float32
        )
    tl.store(dst + col, total, col < N)


def sum_partials(partials, weights, scales):
    shape = partials[0].shape[1:]
    out = partials[0].new_empty((4, *shape), dtype=torch.float32)
    views = out.unbind()
    n = views[0].numel()
    _projection_sum[(triton.cdiv(n, 256), 4)](
        *partials, *views, weights.contiguous(), scales, n, len(weights), 256
    )
    return out


@triton.jit
def _pool_means(
    rows, cu, split_positions, output, suffix_mean, coefs, weighted, BLOCK: tl.constexpr
):
    pool = tl.program_id(0)
    start = tl.load(cu + pool)
    n = tl.load(cu + pool + 1) - start
    ref = tl.load(split_positions + pool)
    col = tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    suffix_total = tl.full((BLOCK,), 0.0, tl.float32)
    for offset in range(0, n, BLOCK):
        positions = offset + col
        values = tl.load(rows + start + positions, positions < n, other=0.0)
        total += values
        suffix_total += tl.where(positions >= ref, values, 0.0)
    mean = tl.sum(total, 0) / n
    tl.store(output + pool, mean)
    tl.store(suffix_mean + pool, tl.sum(suffix_total, 0) / tl.maximum(1, n - ref))
    tl.store(weighted + pool, mean * tl.load(coefs + pool))


def segment_means(
    rows: torch.Tensor,
    offsets: torch.Tensor,
    splits: torch.Tensor,
    coefficients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full and suffix means per segment, and the scaled full means."""
    count = len(coefficients)
    raw = rows.new_empty(2, count)
    weighted = rows.new_empty(count)
    _pool_means[(count,)](
        rows, offsets, splits, raw[0], raw[1], coefficients, weighted, 1024
    )
    return raw, weighted
