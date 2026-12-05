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

"""Construct sparse index rows from selected keys and interval lists."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class RaggedIndexUnionLayout(NamedTuple):
    """Device metadata for rows backed by a shared selected-index buffer.

    Attributes:
        runs: Flat table of (key start, run length, output column) triples.
        samples: Rows of (first output row, base key, run-table offset,
            runs per row, total selected width).
        pool_indptr: Prefix counts into pool_specs for each sample.
        pool_specs: Rows of (selected width, offset into shared storage,
            key offset within the sample).
        block_width: Power-of-two tile covering the largest selected width.
    """

    runs: torch.Tensor
    samples: torch.Tensor
    pool_indptr: torch.Tensor
    pool_specs: torch.Tensor
    block_width: int


@triton.jit
def _compact_union_kernel(
    selected,
    runs,
    result,
    lengths,
    base,
    nr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_RUN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    out = result + row * WIDTH
    col = tl.arange(0, BLOCK_K)
    ids = tl.load(selected + row * K + col, col < K, other=-1)
    valid = (ids >= 0).to(tl.int32)
    pos = tl.cumsum(valid)
    count = tl.sum(valid, 0)
    tl.store(out + pos - 1, ids + base, valid != 0)

    # Write disjoint runs directly into the output. The run's column already
    # accounts for preceding intervals, so several runs can be written together.
    table = runs + row * nr * 3
    window_end = 0
    run_lanes = tl.arange(0, 8)
    offsets = tl.arange(0, BLOCK_RUN)
    for r in range(0, nr, 8):
        run = r + run_lanes
        n = tl.load(table + run * 3 + 1, run < nr, other=0)
        key = tl.load(table + run * 3, n > 0, other=0)
        dst = tl.load(table + run * 3 + 2, n > 0, other=K) - K
        window_end = tl.maximum(window_end, tl.max(dst + n, 0))
        for first in range(0, tl.max(n, 0), BLOCK_RUN):
            x = first + offsets[None, :]
            tl.store(
                out + count + dst[:, None] + x,
                key[:, None] + x,
                x < n[:, None],
            )
    end = count + window_end
    for first in range(end, WIDTH, BLOCK_K):
        tl.store(out + first + col, -1, first + col < WIDTH)
    tl.store(lengths + row, end)


@triton.jit
def _prefix_max(x, y):
    return tl.maximum(x, y)


@triton.jit
def _grouped_union_kernel(
    sources,
    tables,
    bases,
    rows,
    nruns,
    src_offsets,
    widths,
    strides,
    result,
    lengths,
    head_count,
    sk,
    stride,
    POOL_STARTS: tl.constexpr,
    BLOCKS: tl.constexpr,
    MAX_BLOCK: tl.constexpr,
    MAX_WINDOW: tl.constexpr,
    SORT: tl.constexpr,
):
    row = tl.program_id(0)
    first = rows[0]
    base = bases[0]
    runs = tables[0]
    nr = nruns[0]
    block = BLOCKS[0]
    for s in tl.static_range(1, len(BLOCKS)):
        which = row >= rows[s]
        first = tl.where(which, rows[s], first)
        base = tl.where(which, bases[s], base)
        runs = tl.where(which, tables[s], runs)
        nr = tl.where(which, nruns[s], nr)
        block = tl.where(which, BLOCKS[s], block)
    c = (row - first) // head_count
    h = (row - first) % head_count
    if MAX_BLOCK > 4096 and block <= 4096:
        _direct_write(
            row,
            first,
            rows,
            base,
            runs,
            nr,
            c,
            h,
            sources,
            src_offsets,
            widths,
            strides,
            result,
            lengths,
            sk,
            stride,
            POOL_STARTS,
            4096,
            MAX_WINDOW,
            SORT,
        )
    else:
        _direct_write(
            row,
            first,
            rows,
            base,
            runs,
            nr,
            c,
            h,
            sources,
            src_offsets,
            widths,
            strides,
            result,
            lengths,
            sk,
            stride,
            POOL_STARTS,
            MAX_BLOCK,
            MAX_WINDOW,
            SORT,
        )


@triton.jit
def _direct_write(
    row,
    first,
    rows,
    base,
    runs,
    nr,
    c,
    h,
    sources,
    src_offsets,
    widths,
    strides,
    result,
    lengths,
    sk,
    stride,
    POOL_STARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    SORT: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    ids = tl.full((BLOCK,), -1, tl.int32)
    for s in tl.static_range(len(POOL_STARTS) - 1):
        if first == rows[s]:
            start = 0
            for p in tl.static_range(len(sources)):
                if p >= POOL_STARTS[s] and p < POOL_STARTS[s + 1]:
                    width = widths[p]
                    off = col - start
                    mask = (off >= 0) & (off < width)
                    v = tl.load(
                        sources[p]
                        + c.to(tl.int64) * strides[p * 3]
                        + h * strides[p * 3 + 1]
                        + off * strides[p * 3 + 2],
                        mask,
                        other=-1,
                    )
                    ids = tl.where(
                        mask & (v >= 0), v + src_offsets[p] + base + h * sk, ids
                    ).to(tl.int32)
                    start += width
    runs += c * nr * 3
    _write_union_row(
        row,
        runs,
        nr,
        h,
        ids,
        col,
        result,
        lengths,
        sk,
        stride,
        WINDOW,
        SORT,
        BLOCK,
        first,
        rows,
        widths,
        POOL_STARTS,
    )


@triton.jit
def _repair_pool(ids, col, desc, compact, fast, begin, width):
    end = begin + width
    inside = (col >= begin) & (col < end)
    split_at = desc & inside & (col + 1 < end)
    split = tl.min(tl.where(split_at, col + 1, end), 0)
    fast = fast & (tl.sum(split_at.to(tl.int32), 0) <= 1) & (end - split <= 8)
    if begin > 0:
        previous_max = tl.max(tl.where(col < begin, ids, -1), 0)
        this_min = tl.min(tl.where(inside, ids, 2147483647), 0)
        fast = fast & (previous_max <= this_min)
    if end - split <= 8:
        for j in range(split, end):
            tail_key = tl.sum(tl.where(col == j, ids, 0), 0)
            prefix = inside & (col < split)
            compact += (prefix & (tail_key < ids)).to(tl.int32)
            before = tl.sum((prefix & (ids <= tail_key)).to(tl.int32), 0)
            compact = tl.where(col == j, begin + j - split + before, compact)
    return compact, fast


@triton.jit
def _write_union_row(
    row,
    runs,
    nr,
    h,
    ids,
    col,
    result,
    lengths,
    sk,
    stride,
    WINDOW: tl.constexpr,
    SORT: tl.constexpr,
    BLOCK: tl.constexpr,
    first,
    rows,
    widths,
    POOL_STARTS: tl.constexpr,
):
    valid = ids >= 0
    count = tl.sum(valid.to(tl.int32), 0)
    out = result + row.to(tl.int64) * stride
    compact = tl.cumsum(valid.to(tl.int32)) - 1
    if SORT:
        # A monotone valid subsequence needs only compaction, including
        # internal holes. Test order on-device to avoid a host sync.
        peak = tl.associative_scan(ids, 0, _prefix_max)
        unsorted = tl.max((valid & (peak > ids)).to(tl.int32), 0) > 0
        if unsorted:
            # Each ascending pool is two ordered runs: keys above the cutoff,
            # followed by ties. Insert a short tie run locally to avoid a
            # full-width bitonic sort when several pools share the index row.
            next_id = tl.gather(ids, tl.minimum(col + 1, BLOCK - 1), 0)
            desc = (col + 1 < count) & (ids > next_id)
            fast = tl.max((valid != (col < count)).to(tl.int32), 0) == 0
            begin = 0
            if POOL_STARTS is None:
                lo = tl.load(rows + first)
                hi = tl.load(rows + first + 1)
                for p in range(lo, hi):
                    width = tl.load(widths + p * 3)
                    compact, fast = _repair_pool(
                        ids, col, desc, compact, fast, begin, width
                    )
                    begin += width
            else:
                for s in tl.static_range(len(POOL_STARTS) - 1):
                    if first == rows[s]:
                        for p in tl.static_range(len(widths)):
                            if p >= POOL_STARTS[s] and p < POOL_STARTS[s + 1]:
                                width = widths[p]
                                compact, fast = _repair_pool(
                                    ids, col, desc, compact, fast, begin, width
                                )
                                begin += width
            if not fast:
                ids = tl.sort(tl.where(valid, ids, 2147483647), descending=False)
                valid = col < count
                compact = col
    dest = compact
    ri = 0
    occupied = count
    wcol = tl.arange(0, WINDOW)
    while ri < nr:
        n = tl.load(runs + ri * 3 + 1)
        first_key = (tl.load(runs + ri * 3) + h * sk).to(tl.int32)
        shift = 0
        if SORT:
            shift = tl.sum((valid & (ids < first_key)).to(tl.int32), 0) - count
            dest += tl.where(ids >= first_key, n, 0)
        for window_start in range(0, n, WINDOW):
            offset = window_start + wcol
            tl.store(out + occupied + shift + offset, first_key + offset, offset < n)
        occupied += n
        ri += 1
    tl.store(out + dest, ids, valid)
    # Pad only the stored output, in strips so a full second index row
    # is never allocated, including rows with a narrower selection.
    start = occupied
    while start < stride:
        tl.store(out + start + col, -1, start + col < stride)
        start += BLOCK
    tl.store(lengths + row, occupied)


@triton.jit(do_not_specialize=["num_samples", "sk", "stride"])
def _ragged_union_kernel(
    selected,
    tables,
    samples,
    pool_indptr,
    pools,
    result,
    lengths,
    num_samples,
    sk,
    stride,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    SORT: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = num_samples
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if tl.load(samples + mid * 5) <= row:
            lo = mid
        else:
            hi = mid
    first = tl.load(samples + lo * 5)
    base = tl.load(samples + lo * 5 + 1)
    run_start = tl.load(samples + lo * 5 + 2)
    num_runs = tl.load(samples + lo * 5 + 3)
    width = tl.load(samples + lo * 5 + 4)
    # Launch a single grid, but use fewer lanes for narrower samples.
    if BLOCK > 4096 and width <= 4096:
        _write_varlen_row(
            row,
            lo,
            row - first,
            base,
            tables + run_start,
            num_runs,
            selected,
            pool_indptr,
            pools,
            result,
            lengths,
            sk,
            stride,
            4096,
            WINDOW,
            SORT,
        )
    elif BLOCK > 8192 and width <= 8192:
        _write_varlen_row(
            row,
            lo,
            row - first,
            base,
            tables + run_start,
            num_runs,
            selected,
            pool_indptr,
            pools,
            result,
            lengths,
            sk,
            stride,
            8192,
            WINDOW,
            SORT,
        )
    else:
        _write_varlen_row(
            row,
            lo,
            row - first,
            base,
            tables + run_start,
            num_runs,
            selected,
            pool_indptr,
            pools,
            result,
            lengths,
            sk,
            stride,
            BLOCK,
            WINDOW,
            SORT,
        )


@triton.jit
def _write_varlen_row(
    row,
    sample,
    cluster,
    base,
    runs,
    num_runs,
    selected,
    pool_indptr,
    pools,
    result,
    lengths,
    sk,
    stride,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    SORT: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    ids = tl.full((BLOCK,), -1, tl.int32)
    first = tl.load(pool_indptr + sample)
    last = tl.load(pool_indptr + sample + 1)
    start = 0
    for p in range(first, last):
        width = tl.load(pools + p * 3)
        offset = tl.load(pools + p * 3 + 1)
        key_offset = tl.load(pools + p * 3 + 2)
        column = col - start
        mask = (column >= 0) & (column < width)
        key = tl.load(
            selected + offset.to(tl.int64) + cluster * width + column, mask, other=-1
        )
        ids = tl.where(mask & (key >= 0), base + key_offset + key, ids).to(tl.int32)
        start += width
    runs += cluster * num_runs * 3
    _write_union_row(
        row,
        runs,
        num_runs,
        0,
        ids,
        col,
        result,
        lengths,
        sk,
        stride,
        WINDOW,
        SORT,
        BLOCK,
        sample,
        pool_indptr,
        pools,
        None,
    )


@triton.jit(do_not_specialize=["num_samples", "words"])
def _mark_union(
    selected,
    tables,
    samples,
    pool_indptr,
    pools,
    bitmap,
    num_samples,
    words,
    STRIPE: tl.constexpr,
):
    row = tl.program_id(0)
    stripe = tl.program_id(1)
    lo = 0
    hi = num_samples
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if tl.load(samples + mid * 5) <= row:
            lo = mid
        else:
            hi = mid
    cluster = row - tl.load(samples + lo * 5)
    base = tl.load(samples + lo * 5 + 1)
    ind0 = tl.load(pool_indptr + lo)
    ind1 = tl.load(pool_indptr + lo + 1)
    lane = tl.arange(0, STRIPE)
    pos = stripe * STRIPE + lane
    dest = bitmap + row.to(tl.int64) * words
    for pool in range(ind0, ind1):
        width = tl.load(pools + pool * 3)
        source = tl.load(pools + pool * 3 + 1)
        key_offset = tl.load(pools + pool * 3 + 2)
        ids = tl.load(
            selected + source.to(tl.int64) + cluster * width + pos,
            pos < width,
            other=-1,
        )
        key = base + key_offset + ids
        tl.atomic_or(
            dest + key // 32,
            1 << (key % 32),
            (pos < width) & (ids >= 0),
            sem="relaxed",
        )
    if stripe == 0:
        run_start = tl.load(samples + lo * 5 + 2)
        nr = tl.load(samples + lo * 5 + 3)
        runs = tables + run_start + cluster * nr * 3
        for r in range(nr):
            start = tl.load(runs + r * 3)
            size = tl.load(runs + r * 3 + 1)
            for offset in range(0, size, STRIPE):
                key = start + offset + lane
                tl.atomic_or(
                    dest + key // 32,
                    1 << (key % 32),
                    offset + lane < size,
                    sem="relaxed",
                )


@triton.jit(do_not_specialize=["words", "num_tiles"])
def _count_tiles(bitmap, counts, words, num_tiles, WORD_TILE: tl.constexpr):
    row = tl.program_id(0)
    stripe = tl.program_id(1)
    col = stripe * WORD_TILE + tl.arange(0, WORD_TILE)
    bits = tl.load(bitmap + row.to(tl.int64) * words + col, col < words, other=0)
    pop = tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        args=(bits,),
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    tl.store(counts + row * num_tiles + stripe, tl.sum(pop, 0))


@triton.jit(do_not_specialize=["num_tiles"])
def _prefix_tile_counts(counts, offsets, lengths, num_tiles, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    count = tl.load(counts + row * num_tiles + col, col < num_tiles, other=0)
    prefix = tl.cumsum(count) - count
    tl.store(offsets + row * num_tiles + col, prefix, col < num_tiles)
    tl.store(lengths + row, tl.sum(count))


@triton.jit(do_not_specialize=["words", "num_tiles", "stride"])
def _write_sorted(
    bitmap, offsets, out, words, num_tiles, stride, KEY_TILE: tl.constexpr
):
    row = tl.program_id(0)
    stripe = tl.program_id(1)
    col = stripe * KEY_TILE + tl.arange(0, KEY_TILE)
    word = col // 32
    bits = tl.load(bitmap + row.to(tl.int64) * words + word, word < words, other=0)
    valid = ((bits >> (col % 32)) & 1) != 0
    offset = tl.load(offsets + row * num_tiles + stripe)
    dest = offset + tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(out + row.to(tl.int64) * stride + dest, col, valid)


def _bitmap_sorted_union(
    selected: torch.Tensor,
    layout: RaggedIndexUnionLayout,
    out: torch.Tensor,
    lengths: torch.Tensor,
    max_pool_width: int,
    seqlen_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sorted rows by marking keys in a bitmap and scanning it in tiles."""
    tables, samples, pool_indptr, pools, _ = layout
    rows, stride = out.shape
    words = triton.cdiv(seqlen_k, 32)
    word_tile = 64
    num_tiles = triton.cdiv(words, word_tile)
    bitmap = out.new_zeros((rows, words))
    counts = torch.empty((rows, num_tiles), dtype=torch.int32, device=out.device)
    offsets = torch.empty_like(counts)
    stripe = 1024
    _mark_union[(rows, triton.cdiv(max_pool_width, stripe))](
        selected,
        tables,
        samples,
        pool_indptr,
        pools,
        bitmap,
        len(samples),
        words,
        stripe,
    )
    _count_tiles[(rows, num_tiles)](bitmap, counts, words, num_tiles, word_tile)
    _prefix_tile_counts[(rows,)](
        counts, offsets, lengths, num_tiles, triton.next_power_of_2(num_tiles)
    )
    out.fill_(-1)
    _write_sorted[(rows, num_tiles)](
        bitmap, offsets, out, words, num_tiles, stride, word_tile * 32
    )

    return out.unsqueeze(0), lengths


def compact_index_union(
    selected: torch.Tensor,
    runs: torch.Tensor,
    offset: int,
    max_run_length: int,
    out: torch.Tensor,
    lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact selected keys and append disjoint key intervals.

    Args:
        selected: Contiguous index rows. Negative entries are padding.
        runs: Int32 table `[rows, runs_per_row, 3]` of (absolute key start,
            run length, output column before compaction).
        offset: Base key added to every valid selected index.
        max_run_length: Largest interval length, used to size the launch tile.
        out: Caller-owned int32 buffer `[rows, width]` with room for the union.
        lens: Caller-owned int32 buffer for valid lengths, one value per row.

    Returns:
        The output view `[1, rows, width]` and lens. Unused entries are -1.
    """
    rows, width = out.shape
    k = selected.shape[-1]
    _compact_union_kernel[(rows,)](
        selected,
        runs,
        out,
        lens,
        offset,
        runs.shape[1],
        k,
        width,
        triton.next_power_of_2(k),
        min(256, triton.next_power_of_2(max(1, max_run_length))),
        num_warps=8,
    )

    return out.unsqueeze(0), lens


def ragged_index_union(
    selected: torch.Tensor,
    layout: RaggedIndexUnionLayout,
    pools: tuple[torch.Tensor, ...],
    seqlen_k: int,
    sort_indices: bool,
    out: torch.Tensor,
    lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge selected keys in shared storage with disjoint key intervals.

    Args:
        selected: Tensor starting at the base of the shared index storage.
        layout: Ragged per-sample and per-pool layout on the same device.
        pools: Pool views in that storage, used to size the wide-row path.
        seqlen_k: Total number of key rows.
        sort_indices: Emit ascending key indices. Otherwise keep the valid
            selections in pool order and append the intervals.
        out: Caller-owned int32 buffer `[rows, width]` with room for the union.
        lens: Caller-owned int32 buffer for valid lengths, one value per row.

    Returns:
        The output view `[1, rows, width]` and lens. Unused entries are -1.
    """
    rows, width = out.shape
    tables, samples, pool_indptr, pool_specs, block = layout
    if block > 16384 and sort_indices:
        return _bitmap_sorted_union(
            selected,
            layout,
            out,
            lens,
            max(p.shape[-1] for p in pools),
            seqlen_k,
        )
    _ragged_union_kernel[(rows,)](
        selected,
        tables,
        samples,
        pool_indptr,
        pool_specs,
        out,
        lens,
        len(samples),
        seqlen_k,
        width,
        block,
        256,
        sort_indices,
        num_warps=8 if block >= 16384 else 4,
    )

    return out.unsqueeze(0), lens


def grouped_index_union(
    pools: Sequence[torch.Tensor],
    tables: tuple[torch.Tensor, ...],
    kv_starts: tuple[int, ...],
    row_starts: tuple[int, ...],
    pool_starts: tuple[tuple[int, ...], ...],
    kv_heads: int,
    seqlen_k: int,
    max_run_length: int,
    sort_indices: bool,
    out: torch.Tensor,
    lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge independent selected-index lists with disjoint key intervals.

    Args:
        pools: Selected indices per pool, shaped `[clusters, kv_heads, topk]`.
            Negative entries are padding.
        tables: Interval table per sample with (absolute key start, run
            length, output column) triples in cluster order.
        kv_starts: Base key offset of each sample.
        row_starts: First output row of each sample, plus the total row count.
        pool_starts: Key offsets of each pool within its sample.
        kv_heads: Number of KV heads per cluster.
        seqlen_k: Number of key rows per head.
        max_run_length: Largest interval length, used to size the launch tile.
        sort_indices: Emit ascending key indices. Otherwise append intervals
            after the valid selections.
        out: Caller-owned int32 buffer `[rows, width]` with room for the union.
        lens: Caller-owned int32 buffer for valid lengths, one value per row.

    Returns:
        The output view `[1, rows, width]` and lens. Unused entries are -1.
    """
    num_rows, width = out.shape
    ends = [0]
    blocks = []
    for starts in pool_starts:
        ends.append(ends[-1] + len(starts))
        blocks.append(
            triton.next_power_of_2(sum(x.shape[-1] for x in pools[ends[-2] : ends[-1]]))
        )
    _grouped_union_kernel[(num_rows,)](
        tuple(pools),
        tables,
        kv_starts,
        row_starts,
        tuple(t.shape[1] for t in tables),
        tuple(o for starts in pool_starts for o in starts),
        tuple(x.shape[-1] for x in pools),
        tuple(v for x in pools for v in x.stride()),
        out,
        lens,
        kv_heads,
        seqlen_k,
        width,
        tuple(ends),
        tuple(blocks),
        max(blocks),
        min(
            1024,
            triton.next_power_of_2(max(1, max_run_length)),
        ),
        sort_indices,
        num_warps=8 if max(blocks) >= 16384 else 4,
    )

    return out.unsqueeze(0), lens
