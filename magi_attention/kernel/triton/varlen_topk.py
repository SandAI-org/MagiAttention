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

"""Triton kernels for scoring and selecting rows of different lengths."""

import triton
import triton.language as tl

from .fused_score_topk import score_histogram, score_row_tile
from .radix_topk import ordered_fp32_bits as _ordered

_SAMPLE_SIGMAS = 5
_MIN_SAMPLE_MARGIN = 24


@triton.jit
def estimate_threshold_kernel(
    scores,
    bitmap,
    row_info,
    sample_columns,
    result,
    NS: tl.constexpr,
    capacity,
    ONE_PERCENT: tl.constexpr,
    SAMPLE_SIGMAS: tl.constexpr = _SAMPLE_SIGMAS,
    MIN_MARGIN: tl.constexpr = _MIN_SAMPLE_MARGIN,
):
    row = tl.program_id(0)
    meta = row_info + row * 6
    n = tl.load(meta + 1)
    bitmap_start = tl.load(meta + 2)
    k = tl.load(meta + 3)
    pool = tl.load(meta + 4)
    pos = tl.arange(0, NS)
    col = tl.load(sample_columns + pool * NS + pos)
    word = tl.load(bitmap + bitmap_start + (col // 32))
    v = tl.load(scores + row * NS + pos)
    v = tl.where(((word >> (col % 32)) & 1) == 0, v, -float("inf"))
    mu_ceil = tl.cdiv(k * NS, n)
    base = tl.cdiv(3 * k * NS, 2 * n)
    if ONE_PERCENT:
        # At small expected counts, a fixed percentage margin can be narrower
        # than sampling noise. Use a square-root margin for the lower cutoff.
        margin = tl.ceil(SAMPLE_SIGMAS * tl.sqrt(mu_ceil.to(tl.float32))).to(tl.int32)
        # Balance the underfill and overflow margins when the wave budget
        # leaves less room than the requested sampling margin.
        midpoint = tl.cdiv((k + capacity) * NS, 2 * n)
        rank = tl.minimum(
            midpoint, tl.maximum(base, mu_ceil + tl.maximum(MIN_MARGIN, margin))
        )
    else:
        rank = tl.where(mu_ceil <= 32, tl.maximum(base, mu_ceil + MIN_MARGIN), base)
    rank = tl.minimum(NS, tl.maximum(1, rank))
    if NS >= 4096:
        # Select the exact sampled order statistic. A lower bound can admit
        # enough extra candidates to overflow the buffer and rescore the row.
        sign: tl.constexpr = 0x80000000
        bits = v.to(tl.uint32, bitcast=True)
        keys = tl.where((bits & sign) != 0, ~bits, bits ^ sign)
        prefix = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        active = tl.full((NS,), True, tl.int1)
        for shift in tl.static_range(24, -1, -8):
            digit = 255 - ((keys >> shift) & 255).to(tl.int32)
            counts = tl.cumsum(tl.histogram(digit, 256, mask=active))
            target = tl.sum((counts < rank).to(tl.int32), 0)
            rank -= tl.sum(tl.where(bins == target - 1, counts, 0), 0)
            active = active & (digit == target)
            prefix |= (255 - target).to(tl.uint32) << shift
        bits = tl.where((prefix & sign) != 0, prefix ^ sign, ~prefix)
        threshold = bits.to(tl.float32, bitcast=True)
    else:
        ordered = tl.sort(v, descending=True)
        threshold = tl.sum(tl.where(pos == rank - 1, ordered, 0.0), 0)
    tl.store(result + row, threshold)


@triton.jit
def check_zero_queries_kernel(query, slot_rows, state, zero, F: tl.constexpr):
    i = tl.program_id(0)
    if i < tl.load(state):
        row = tl.load(slot_rows + i)
        vals = tl.load(query + row.to(tl.int64) * F + tl.arange(0, F))
        empty = tl.max((vals != 0.0).to(tl.int32), 0) == 0
        tl.store(zero + i, empty)
        if empty:
            tl.atomic_or(state + 1, 1, sem="relaxed")


@triton.jit
def check_finite_keys_kernel(key, n, state, BLOCK: tl.constexpr):
    # A zero query has zero scores exactly when its key features are finite.
    # Only scan keys when a zero query actually overflowed the candidate list.
    if tl.load(state + 1) != 0:
        for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
            col = tl.cast(tile, tl.int64) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(key + col, col < n, other=0.0)
            if tl.max((~(tl.abs(x) <= 3.4028234663852886e38)).to(tl.int32), 0):
                tl.atomic_or(state + 2, 1, sem="relaxed")


@triton.jit
def finish_zero_queries_kernel(
    slot_rows,
    zero,
    state,
    pending,
    bitmap,
    info,
    offsets,
    ids,
    scores,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    if i < tl.load(state):
        row = tl.load(slot_rows + i)
        if (tl.load(zero + i) != 0) & (tl.load(state + 2) == 0):
            meta = info + row * 6
            n = tl.load(meta + 1)
            word0 = tl.load(meta + 2)
            k = tl.load(meta + 3)
            out = tl.load(offsets + row).to(tl.int64)
            found = 0
            first = 0
            while (found < k) & (first < n):
                col = first + tl.arange(0, BLOCK)
                word = tl.load(bitmap + word0 + col // 32, col < n, other=-1)
                valid = ((word >> (col % 32)) & 1) == 0
                pos = found + tl.cumsum(valid.to(tl.int32), 0) - 1
                take = valid & (pos < k)
                tl.store(ids + out + pos, col, take)
                if scores is not None:
                    tl.store(scores + out + pos, 0.0, take)
                found += tl.sum(valid.to(tl.int32), 0)
                first += BLOCK
        else:
            dest = tl.atomic_add(state + 3, 1, sem="relaxed")
            tl.store(pending + dest, row)


@triton.jit(do_not_specialize=["N", "SLOTS", "first_slot"])
def rescore_rows_kernel(
    query,
    key,
    slot_rows,
    count,
    bitmap,
    info,
    scratch,
    first_slot,
    SLOTS,
    N,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Failed rows share a key matrix within a pool. Score up to 16 of them
    # together, using only slots already reserved for exact correction.
    active = tl.maximum(0, tl.minimum(tl.load(count) - first_slot, SLOTS))
    ntiles = tl.cdiv(N, BLOCK)
    feature_tile: tl.constexpr = min(64, F)
    for task in range(
        tl.program_id(0), tl.cdiv(active, 16) * ntiles, tl.num_programs(0)
    ):
        slots = task // ntiles * 16 + tl.arange(0, 16)
        rows = tl.load(slot_rows + first_slot + slots, slots < active, other=0)
        meta = info + rows * 6
        bases = tl.load(meta)
        lengths = tl.load(meta + 1)
        words = tl.load(meta + 2)
        col_start = task % ntiles * BLOCK
        col = col_start + tl.arange(0, BLOCK)
        pending = slots < active
        while tl.sum(pending.to(tl.int32), 0) > 0:
            base = tl.min(tl.where(pending, bases, 2147483647), 0)
            selected = pending & (bases == base)
            n = tl.max(tl.where(selected, lengths, 0), 0)
            acc = tl.full((16, BLOCK), 0, tl.float32)
            if col_start < n:
                for tile in tl.static_range(F // feature_tile):
                    feat = tile * feature_tile + tl.arange(0, feature_tile)
                    q = tl.load(query + rows[:, None].to(tl.int64) * F + feat[None, :])
                    k = tl.load(
                        key + (base.to(tl.int64) + col[:, None]) * F + feat[None, :],
                        col[:, None] < n,
                        other=0,
                    )
                    acc = tl.dot(q, tl.trans(k), acc, input_precision="tf32")
            mask = selected[:, None] & (col[None, :] < n)
            word = tl.load(bitmap + words[:, None] + col[None, :] // 32, mask, other=-1)
            scores = tl.where(
                ((word >> (col[None, :] % 32)) & 1) == 0, acc, -float("inf")
            )
            tl.store(
                scratch + slots[:, None].to(tl.int64) * N + col[None, :],
                scores,
                selected[:, None] & (col[None, :] < N),
            )
            pending = pending & ~selected


@triton.jit
def _write_exact_row(src, ids, scores, n, k, BLOCK: tl.constexpr):
    # The same score ordering and lowest-column cutoff ties as RowSelect.
    bins = tl.arange(0, 512)
    prefix = 0
    remaining = k
    for step in tl.static_range(4):
        shift = 24 - step * 8
        hist = score_histogram(
            src,
            src,
            src,
            n,
            prefix,
            shift,
            step == 0,
            1,
            BLOCK,
            True,
            False,
            None,
            None,
            None,
            None,
            False,
        )
        suffix = tl.cumsum(tl.where(bins < 256, hist, 0), 0, reverse=True)
        digit = tl.max(tl.where((bins < 256) & (suffix >= remaining), bins, -1), 0)
        remaining -= tl.sum(tl.where((bins > digit) & (bins < 256), hist, 0), 0)
        prefix |= digit << shift
    cutoff = prefix ^ (-2147483648)
    above = 0
    equal = k - remaining
    for tile in range(tl.cdiv(n, BLOCK)):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(src + col, col < n, other=0.0)
        order = _ordered(x, x.to(tl.int32, bitcast=True))
        gt = ((order > cutoff) & (col < n)).to(tl.int32)
        eq = ((order == cutoff) & (col < n)).to(tl.int32)
        pos = tl.where(
            gt != 0, above + tl.cumsum(gt, 0) - 1, equal + tl.cumsum(eq, 0) - 1
        )
        keep = ((gt | eq) != 0) & (pos < k)
        tl.store(ids + pos, col, keep)
        if scores is not None:
            tl.store(scores + pos, x, keep)
        above += tl.sum(gt, 0)
        equal += tl.sum(eq, 0)


@triton.jit(do_not_specialize=["slots", "nkeys"])
def correct_spill_kernel(
    query,
    key,
    bitmap,
    info,
    offsets,
    slot_rows,
    count,
    scratch,
    ids,
    scores,
    slots,
    nkeys,
    F: tl.constexpr,
):
    # The common correction wave uses the entire GPU. Beyond that wave each
    # CTA owns a scratch row until it has written the exact result, so any
    # number of remaining rows needs only one additional launch.
    slot = tl.program_id(0)
    src = scratch + slot.to(tl.int64) * nkeys
    stop = tl.load(count)
    for item in range(slots + slot, stop, slots):
        row = tl.load(slot_rows + item)
        meta = info + 6 * row
        n = tl.load(meta + 1)
        k = tl.load(meta + 3)
        base = tl.load(meta).to(tl.int64)
        word0 = tl.load(meta + 2)
        out = tl.load(offsets + row).to(tl.int64)
        q = tl.load(query + row.to(tl.int64) * F + tl.arange(0, F))
        q16 = tl.broadcast_to(q[None, :], (16, F))
        for tile in range(tl.cdiv(n, 32)):
            col = tile * 32 + tl.arange(0, 32)
            x = score_row_tile(q16, key + base * F, col, col < n, F, 32)
            word = tl.load(bitmap + word0 + col // 32, col < n, other=0)
            tl.store(
                src + col,
                tl.where(((word >> (col % 32)) & 1) == 0, x, -float("inf")),
                col < n,
            )
        # All warps must finish writing this row before selecting from the shared scratch.
        tl.debug_barrier()
        row_scores = scores + out if scores is not None else None
        _write_exact_row(src, ids + out, row_scores, n, k, 512)
        # The next row reuses the same scratch after every warp has finished reading.
        tl.debug_barrier()


@triton.jit
def store_score_stripe_kernel(
    x,
    bitmap,
    info,
    panels,
    panel_ids,
    queries,
    offsets,
    scratch,
    first_col,
    width,
    BLOCK: tl.constexpr,
):
    task = tl.program_id(0)
    panel = tl.load(panel_ids + task)
    row = tl.load(queries + task)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(panels + panel * 6 + 2) + first_col + col
    valid = (col < width) & (key < tl.load(info + row * 6 + 1))
    value = tl.load(x + task * width + col, valid, other=0.0)
    word = tl.load(bitmap + tl.load(info + row * 6 + 2) + key // 32, valid, other=0)
    tl.store(
        scratch + tl.load(offsets + row) + key,
        tl.where(((word >> (key % 32)) & 1) == 0, value, -float("inf")),
        valid,
    )


@triton.jit
def select_short_rows_kernel(scratch, info, offsets, out_offsets, ids, scores):
    row = tl.program_id(0)
    n = tl.load(info + row * 6 + 1)
    k = tl.load(info + row * 6 + 3)
    out = tl.load(out_offsets + row)
    row_scores = scores + out if scores is not None else None
    _write_exact_row(scratch + tl.load(offsets + row), ids + out, row_scores, n, k, 512)


@triton.jit(do_not_specialize=["first", "rows", "width"])
def score_varlen_rows_kernel(
    query: tl.tensor,
    key: tl.tensor,
    bitmap: tl.tensor,
    row_info: tl.tensor,
    pool_rows: tl.tensor,
    output: tl.tensor,
    first: tl.tensor,
    rows: tl.tensor,
    width: tl.tensor,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    offsets: tl.tensor = None,
    thresholds: tl.tensor = None,
    counts: tl.tensor = None,
    CAPACITY: tl.constexpr = 0,
    SAMPLE_KEYS: tl.constexpr = False,
) -> None:
    """Score ragged row tiles, optionally filtering scores into candidate records."""
    row_start = first + tl.program_id(0) * BLOCK_M
    row_stop = tl.minimum(row_start + BLOCK_M, first + rows)
    col_start = tl.program_id(1) * BLOCK_N
    row = row_start + tl.arange(0, BLOCK_M)
    col = col_start + tl.arange(0, BLOCK_N)
    feat = tl.arange(0, BLOCK_F)
    # Use a common K base for all active Q rows of a dot product.
    start = row_start
    while start < row_stop:
        pool = tl.load(row_info + start * 6 + 4)
        stop = tl.minimum(tl.load(pool_rows + pool + 1), row_stop)
        mask = (row >= start) & (row < stop)
        if SAMPLE_KEYS:
            nkeys = width
            base = pool.to(tl.int64) * width
        else:
            nkeys = tl.load(row_info + start * 6 + 1)
            base = tl.load(row_info + start * 6).to(tl.int64)
        score = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
        if col_start < nkeys:
            for f0 in range(triton.cdiv(F, BLOCK_F)):
                f = f0 * BLOCK_F + feat
                q = tl.load(
                    query + row[:, None].to(tl.int64) * F + f[None, :],
                    mask[:, None] & (f[None, :] < F),
                    other=0.0,
                )
                k = tl.load(
                    key + (base + col[None, :]) * F + f[:, None],
                    (col[None, :] < nkeys) & (f[:, None] < F),
                    other=0.0,
                )
                if q.dtype != k.dtype:
                    q, k = q.to(tl.float32), k.to(tl.float32)
                score = tl.dot(q, k, score, input_precision="tf32")
            if not SAMPLE_KEYS:
                bitmap_offset = tl.load(row_info + row * 6 + 2, mask, other=0)
                bit = tl.load(
                    bitmap + bitmap_offset[:, None] + col[None, :] // 32,
                    mask[:, None] & (col[None, :] < nkeys),
                    other=-1,
                )
                score = tl.where(
                    ((bit >> (col[None, :] % 32)) & 1) == 0, score, -float("inf")
                )
            if CAPACITY:
                threshold = tl.load(thresholds + row, mask, other=float("inf"))
                keep = (
                    mask[:, None]
                    & (col[None, :] < nkeys)
                    & (score >= threshold[:, None])
                )
                keep = keep & (score > -float("inf"))
                increments = keep.to(tl.int32)
                total = tl.sum(increments, 1)
                begin = tl.atomic_add(
                    counts + row - first, total, mask & (total > 0), sem="relaxed"
                )
                pos = begin[:, None] + tl.cumsum(increments, 1) - 1
                record = (col[None, :].to(tl.uint64) << 32) | score.to(
                    tl.uint32, bitcast=True
                ).to(tl.uint64)
                dst = (row - first).to(tl.int64) * width
                tl.store(output + dst[:, None] + pos, record, keep & (pos < CAPACITY))
        if not CAPACITY:
            if offsets is None:
                dst = (row - first).to(tl.int64) * width
                score = tl.where(col[None, :] < nkeys, score, -float("inf"))
                valid = col[None, :] < width
            else:
                dst = tl.load(offsets + row, mask, other=0).to(tl.int64)
                valid = col[None, :] < nkeys
            tl.store(output + dst[:, None] + col[None, :], score, mask[:, None] & valid)
        start = stop


@triton.jit
def ranges_to_bitmap_kernel(runs, table, info, words, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    meta = info + row * 6
    n = tl.load(meta + 1)
    width = tl.cdiv(n, 128) * 4
    first = tl.program_id(1) * BLOCK
    if first < width:
        col = first + tl.arange(0, BLOCK)
        pool = tl.load(meta + 4)
        nr = tl.load(table + pool * 2 + 1)
        start = tl.load(table + pool * 2) + (row - tl.load(meta + 5)) * nr
        bits = tl.full((BLOCK,), 0, tl.int64)
        for run in range(nr):
            left = tl.load(runs + (start + run) * 2)
            right = tl.load(runs + (start + run) * 2 + 1)
            lo = tl.minimum(32, tl.maximum(0, left - col * 32))
            hi = tl.maximum(lo, tl.minimum(32, tl.maximum(0, right - col * 32)))
            bits |= ((tl.full((), 1, tl.int64) << hi) - 1) ^ (
                (tl.full((), 1, tl.int64) << lo) - 1
            )
        offset = tl.load(meta + 2)
        tl.store(
            words + offset + col,
            bits.to(tl.uint32).to(tl.int32, bitcast=True),
            col < width,
        )
