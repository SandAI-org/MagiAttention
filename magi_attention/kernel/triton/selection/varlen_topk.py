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

"""Exact top-k selection over ragged groups of queries and keys."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import triton
import triton.language as tl
from quack.gemm_interface import gemm

from magi_attention.kernel.cutedsl.selection.row_select import (
    select_candidates,
    select_spilled_rows,
)
from magi_attention.kernel.cutedsl.selection.score_filter_sm100 import (
    score_filter_gemm_sm100,
)
from magi_attention.kernel.triton.selection.fused_score_topk import (
    _fb_histogram,
    _row_scores,
    tf32_round,
)
from magi_attention.kernel.triton.selection.row_topk import (
    ordered_fp32_bits as _ordered,
)


def device_table(values, device):
    return (
        torch.as_tensor(values, dtype=torch.int32)
        .pin_memory()
        .to(device, non_blocking=True)
    )


_SAMPLE_SIGMAS = 5
_MIN_SAMPLE_MARGIN = 24


def _candidate_capacity(topk: int) -> int:
    return max(4096, 2 * triton.next_power_of_2(topk))


@dataclass
class RaggedPools:
    """Packed row counts, key counts, and selected widths for each group."""

    rows: tuple[int, ...]
    keys: tuple[int, ...]
    widths: tuple[int, ...]
    panel_width: int
    key_starts: tuple[int, ...]
    cu_rows: torch.Tensor
    cu_panel_rows: torch.Tensor
    panels: torch.Tensor
    row_info: torch.Tensor
    offsets: torch.Tensor
    panel_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sample_columns: torch.Tensor
    score_waves: tuple
    sample_count: int
    key_bases: torch.Tensor
    small_scores: tuple | None
    uniform_workspace: int
    candidate_capacity: int
    one_percent_sampling: bool

    @classmethod
    def build(
        cls,
        rows: tuple[int, ...],
        keys: tuple[int, ...],
        widths: tuple[int, ...],
        device: torch.device,
    ) -> "RaggedPools":
        # A key panel is the N dimension of a grouped GEMM. Balance the
        # unused last panel against repeated Q features at panel boundaries.
        panel_sizes = sorted(
            {triton.cdiv(n, 128 * k) * 128 for n in keys for k in range(1, 17)}
        )
        panel = min(
            panel_sizes,
            key=lambda size: sum(
                triton.cdiv(n, size) * (size + r)
                for r, n in zip(rows, keys, strict=True)
            ),
        )
        cu = list(accumulate(rows, initial=0))
        n_panels = [triton.cdiv(n, panel) for n in keys]
        starts = list(accumulate((p * panel for p in n_panels), initial=0))
        panels, counts, q_indices, records, out_offsets, sampled, sample_cols = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        bit_offset = out = 0
        ns = 4096 if max(keys) > 65536 else 1024
        cap = _candidate_capacity(max(widths))
        # Pool budgets are integral. Match 1% rounded up or down, and keep
        # mixed-budget packs on the ordinary midpoint sampler.
        one_percent_sampling = (
            ns == 4096
            and cap <= 32768
            and all(
                n // 100 <= k <= triton.cdiv(n, 100)
                for n, k in zip(keys, widths, strict=True)
            )
        )
        strata = torch.arange(ns, dtype=torch.int64)
        if one_percent_sampling:
            # Midpoints can repeatedly hit the same phase of a structured KV
            # layout. Jitter within each stratum without consuming training RNG.
            generator = torch.Generator(device="cpu").manual_seed(0)
            scale = 1 << 16
            sample_positions = strata * scale + torch.randint(
                scale, (ns,), generator=generator
            )
        else:
            scale = 2
            sample_positions = strata * scale + 1
        for i, (r, n, k) in enumerate(zip(rows, keys, widths, strict=True)):
            words = triton.cdiv(n, 128) * 4
            # Deterministic stratified samples only estimate a threshold.
            # Both overfull and underfull candidate sets are corrected on device.
            col = sample_positions * n // (scale * ns)
            sampled.append(col + starts[i])
            sample_cols.append(col)
            for offset in range(0, n, panel):
                panels.append(
                    (cu[i], r, offset, min(n - offset, panel), bit_offset, words)
                )
                counts.append(r)
                q_indices.append(torch.arange(cu[i], cu[i + 1], dtype=torch.int32))
            # Per-row fields: key base, key count, bitmap offset, top-k,
            # pool index, and first query row of this pool.
            rec = torch.empty((r, 6), dtype=torch.int32)
            rec[:, 0] = starts[i]
            rec[:, 1] = n
            rec[:, 2] = bit_offset + torch.arange(r, dtype=torch.int32) * words
            rec[:, 3] = k
            rec[:, 4] = i
            rec[:, 5] = cu[i]
            records.append(rec)
            out_offsets.append(out + torch.arange(r, dtype=torch.int32) * k)
            out += r * k
            bit_offset += r * words

        def put(v):
            return device_table(v, device)

        # Reuse candidate scratch across contiguous row bands. The cap is on
        # live candidates, independent of pool boundaries and sample count.
        largest = max(r * n for r, n in zip(rows, keys, strict=True))
        # With equal pools the target's compact mass tensor sets the phase
        # peak. Spend up to its size in the disjoint selector/gradient phases.
        uniform_workspace = (
            min(256 << 20, 4 * out) if len(set(zip(rows, keys, widths))) == 1 else 0
        )
        scratch_bytes = min(512 << 20, max(80 << 20, largest // 2, uniform_workspace))

        def wave_count(capacity: int) -> int:
            band = max(128, (scratch_bytes // ((capacity + 128) * 8 * 128)) * 128)
            return triton.cdiv(cu[-1], band)

        num_waves = wave_count(cap)
        if one_percent_sampling:
            # Widen only within the original wave count and scratch budget.
            wider = min(32768, triton.cdiv(3 * max(widths), 1024) * 1024)
            if wider > cap and wave_count(wider) == num_waves:
                cap = wider
        waves = []
        for i in range(num_waves):
            output = []
            tiles = []
            qids = []
            lens = []
            for pool, r in enumerate(rows):
                lo = i * r // num_waves
                hi = (i + 1) * r // num_waves
                output.append(
                    torch.arange(cu[pool] + lo, cu[pool] + hi, dtype=torch.int32)
                )
            out_base = 0
            for pool, (r, n) in enumerate(zip(rows, keys, strict=True)):
                lo = i * r // num_waves
                hi = (i + 1) * r // num_waves
                nf = triton.cdiv(n, panel)
                for params in panels[
                    starts[pool] // panel : starts[pool] // panel + nf
                ]:
                    base, _, col, valid, bit, words = params
                    tiles.append(
                        (out_base, hi - lo, col, valid, bit + lo * words, words)
                    )
                    qids.append(torch.arange(base + lo, base + hi, dtype=torch.int32))
                    lens.append(hi - lo)
                out_base += hi - lo
            waves.append(
                (
                    put(torch.cat(output)),
                    put(tiles),
                    put(torch.cat(qids)),
                    put(list(accumulate(lens, initial=0))),
                )
            )
        # For a short local query shard, the entire compact score array can
        # cost less than expanding losslessly BF16-valued key features to FP32.
        # Bound this alternative by both the saved bytes and a fixed 32 MiB.
        score_count = sum(r * n for r, n in zip(rows, keys, strict=True))
        small_scores = None
        if 4 * score_count <= min(32 << 20, 2 * 1024 * sum(keys)):
            panel_ids = torch.repeat_interleave(
                torch.arange(len(counts)), torch.tensor(counts)
            )
            row_offsets: list[int] = []
            offset = 0
            for r, n in zip(rows, keys, strict=True):
                row_offsets.extend(offset + j * n for j in range(r))
                offset += r * n
            small_scores = put(panel_ids), put(row_offsets), score_count
        return cls(
            tuple(rows),
            tuple(keys),
            tuple(widths),
            panel,
            tuple(starts),
            put(cu),
            put(list(accumulate(counts, initial=0))),
            put(panels),
            put(torch.cat(records)),
            put(torch.cat((*out_offsets, torch.tensor([out])))),
            put(torch.cat(q_indices)),
            put(torch.cat(sampled)),
            put(torch.cat(sample_cols)),
            tuple(waves),
            ns,
            put(torch.cat(records)[:, 0].contiguous()),
            small_scores,
            uniform_workspace,
            cap,
            one_percent_sampling,
        )


@triton.jit
def _estimate_threshold(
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
def _check_zero_queries(query, slot_rows, state, zero, F: tl.constexpr):
    i = tl.program_id(0)
    if i < tl.load(state):
        row = tl.load(slot_rows + i)
        vals = tl.load(query + row.to(tl.int64) * F + tl.arange(0, F))
        empty = tl.max((vals != 0.0).to(tl.int32), 0) == 0
        tl.store(zero + i, empty)
        if empty:
            tl.atomic_or(state + 1, 1, sem="relaxed")


@triton.jit
def _check_finite_keys(key, n, state, BLOCK: tl.constexpr):
    # A zero query has zero scores exactly when its key features are finite.
    # Only scan keys when a zero query actually overflowed the candidate list.
    if tl.load(state + 1) != 0:
        for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
            col = tl.cast(tile, tl.int64) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(key + col, col < n, other=0.0)
            if tl.max((~(tl.abs(x) <= 3.4028234663852886e38)).to(tl.int32), 0):
                tl.atomic_or(state + 2, 1, sem="relaxed")


@triton.jit
def _finish_zero_queries(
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
def _correction_scores(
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
        hist = _fb_histogram(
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
def _correct_spill(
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
            x = _row_scores(q16, key + base * F, col, col < n, F, 32)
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
def _store_score_stripe(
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
def _short_select(scratch, info, offsets, out_offsets, ids, scores):
    row = tl.program_id(0)
    n = tl.load(info + row * 6 + 1)
    k = tl.load(info + row * 6 + 3)
    out = tl.load(out_offsets + row)
    row_scores = scores + out if scores is not None else None
    _write_exact_row(scratch + tl.load(offsets + row), ids + out, row_scores, n, k, 512)


@triton.jit(do_not_specialize=["first", "rows", "width"])
def _wide_score_tiles(
    query,
    key,
    bitmap,
    row_info,
    pool_rows,
    scratch,
    first,
    rows,
    width,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_start = first + tl.program_id(0) * BLOCK_M
    row_stop = tl.minimum(row_start + BLOCK_M, first + rows)
    col_start = tl.program_id(1) * BLOCK_N
    row = row_start + tl.arange(0, BLOCK_M)
    col = col_start + tl.arange(0, BLOCK_N)
    feat = tl.arange(0, BLOCK_F)
    # Rows are contiguous by pool. A CTA that crosses a pool boundary uses
    # a separate dot for each segment and keeps the same output row stride.
    start = row_start
    while start < row_stop:
        pool = tl.load(row_info + start * 6 + 4)
        stop = tl.minimum(tl.load(pool_rows + pool + 1), row_stop)
        mask = (row >= start) & (row < stop)
        nkeys = tl.load(row_info + start * 6 + 1)
        output = tl.full((BLOCK_M, BLOCK_N), -float("inf"), tl.float32)
        if col_start < nkeys:
            base = tl.load(row_info + start * 6).to(tl.int64)
            score = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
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
                score = tl.dot(q, k, score, input_precision="tf32")
            bitmap_offset = tl.load(row_info + row * 6 + 2, mask, other=0)
            bit = tl.load(
                bitmap + bitmap_offset[:, None] + col[None, :] // 32,
                mask[:, None] & (col[None, :] < nkeys),
                other=0,
            )
            keep = (col[None, :] < nkeys) & (((bit >> (col[None, :] % 32)) & 1) == 0)
            output = tl.where(keep, score, output)
        dst = (row - first).to(tl.int64) * width
        tl.store(
            scratch + dst[:, None] + col[None, :],
            output,
            mask[:, None] & (col[None, :] < width),
        )
        start = stop


def _select_wide_pools(query, key, bitmap, plan, ids, scores):
    """Exact radix selection when the candidate CTAs exceed shared memory."""
    rows, features = query.shape
    topk = max(plan.widths)
    max_keys = max(plan.keys)
    # The ordered candidate CTA keeps one int32 key per lane in shared
    # memory; the 65536-lane variant cannot launch on SM100/SM103.
    slots = min(rows, max(1, (512 << 20) // (4 * max_keys)))
    scratch = query.new_empty((slots, max_keys), dtype=torch.float32)
    slot_rows = torch.arange(rows, dtype=torch.int32, device=query.device)
    count = torch.full((1,), rows, dtype=torch.int32, device=query.device)
    block_m, block_n = 16, 128
    for first in range(0, rows, slots):
        wave = min(slots, rows - first)
        _wide_score_tiles[(triton.cdiv(wave, block_m), triton.cdiv(max_keys, block_n))](
            query,
            key,
            bitmap,
            plan.row_info,
            plan.cu_rows,
            scratch,
            first,
            wave,
            max_keys,
            features,
            64,
            block_m,
            block_n,
            num_warps=4,
            num_stages=1,
        )
        select_spilled_rows(
            scratch,
            count,
            slot_rows,
            ids,
            scores,
            topk,
            slots,
            slot_base=first,
            row_offsets=plan.offsets,
        )


def select_varlen_pools(
    query: torch.Tensor,
    key: torch.Tensor,
    bitmap: torch.Tensor,
    plan: RaggedPools,
    *,
    return_scores: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return flat selected indices/scores with offsets for each real Q row."""
    fp16 = query.dtype == torch.float16
    q = query if fp16 else tf32_round(query)
    f = q.shape[-1]
    r = len(q)
    total = sum(n * k for n, k in zip(plan.rows, plan.widths, strict=True))
    ids = torch.empty(total, dtype=torch.int32, device=q.device)
    scores = q.new_empty(total, dtype=torch.float32) if return_scores else None
    if plan.small_scores is not None:
        panel_ids, offsets, size = plan.small_scores
        scratch = q.new_empty(size)
        a = q.index_select(0, plan.panel_queries)
        b = key.view(-1, plan.panel_width, f)
        stripe = max(128, (16 * 1024**2 // (4 * f * len(b) * 128)) * 128)
        for first in range(0, plan.panel_width, stripe):
            width = min(stripe, plan.panel_width - first)
            # Keep the exact SM100 tensor-core score accumulation at close cutoffs.
            vals = gemm(
                a,
                b[:, first : first + width].float().mT,
                cu_seqlens_m=plan.cu_panel_rows,
                tuned=False,
            )
            _store_score_stripe[(len(a), triton.cdiv(width, 256))](
                vals,
                bitmap,
                plan.row_info,
                plan.panels,
                panel_ids,
                plan.panel_queries,
                offsets,
                scratch,
                first,
                width,
                256,
            )
        _short_select[(r,)](
            scratch, plan.row_info, offsets, plan.offsets, ids, scores, num_warps=8
        )
        return ids, scores
    if plan.candidate_capacity > 32768:
        _select_wide_pools(q, key, bitmap, plan, ids, scores)
        return ids, scores
    rectangular = not return_scores and len(plan.keys) == 1
    sampled = key.index_select(0, plan.sampled_keys)
    if rectangular:
        sample_mm_kwargs = {"out_dtype": torch.float32} if fp16 else {}
        sample_scores = torch.mm(q, sampled.T, **sample_mm_kwargs)
    else:
        sampled = sampled.view(len(plan.keys), plan.sample_count, f)
        sample_scores = gemm(q, sampled.mT, cu_seqlens_m=plan.cu_rows, tuned=False)
    thresholds = q.new_empty(r, dtype=torch.float32)
    _estimate_threshold[(r,)](
        sample_scores,
        bitmap,
        plan.row_info,
        plan.sample_columns,
        thresholds,
        plan.sample_count,
        plan.candidate_capacity,
        plan.one_percent_sampling,
    )
    del sampled, sample_scores
    topk = max(plan.widths)
    cap = plan.candidate_capacity
    counts = torch.zeros(r, dtype=torch.int32, device=q.device)
    flags = torch.empty_like(counts)
    row_slot = torch.empty_like(counts)
    state = counts.new_zeros(4)
    counter = state[:1]
    slot_row = torch.empty_like(counts)
    max_keys = max(plan.keys)
    buf = torch.empty(
        max(len(output) for output, *_ in plan.score_waves),
        cap + 128,
        dtype=torch.int64,
        device=q.device,
    )
    for wave, (output, tiles, qids, cu) in enumerate(plan.score_waves):
        n = len(output)
        candidates = buf[:n]
        counts[:n].zero_()
        if rectangular:
            # A single pool has contiguous Q rows per wave and a contiguous
            # valid K prefix. Reuse the bounded candidate buffer across waves.
            first = wave * r // len(plan.score_waves)
            rows = slice(first, first + n)
            score_filter_gemm_sm100(
                q[rows],
                key[:max_keys],
                thresholds[rows],
                candidates,
                counts[:n],
                cap,
                bitmap.view(r, -1)[rows],
            )
        else:
            score_filter_gemm_sm100(
                q.index_select(0, qids),
                key.view(-1, plan.panel_width, f),
                thresholds.index_select(0, output),
                candidates,
                counts[:n],
                cap,
                bitmap,
                panels=tiles,
                cu_rows=cu,
            )
        select_candidates(
            candidates,
            counts[:n],
            counter,
            counter,
            topk,
            cap,
            0,
            128,
            ids,
            scores,
            flags,
            counter,
            row_slot,
            slot_row,
            r,
            output_rows=output,
            row_offsets=plan.offsets,
            key_tiles=triton.cdiv(max(plan.keys), 128),
        )
    # Valid zero-query rows tie at every non-window key, a common stress
    # case for a newly initialized or fully masked query. Reuse the retired
    # flag/slot arrays for exact tie completion and remaining correction work.
    _check_zero_queries[(r,)](q, slot_row, state, flags, f)
    grid = (2 * torch.cuda.get_device_properties(q.device).multi_processor_count,)
    _check_finite_keys[grid](key, key.numel(), state, 2048)
    _finish_zero_queries[(r,)](
        slot_row,
        flags,
        state,
        row_slot,
        bitmap,
        plan.row_info,
        plan.offsets,
        ids,
        scores,
        512,
    )
    slot_row = row_slot
    counter = state[3:]
    # All filtering has finished. Reuse the candidate allocation for the
    # exact correction. The device count gates every round without a host read.
    slots = min(r, buf.numel() * 2 // max_keys)
    if slots:
        scratch = (
            buf.view(torch.float32).flatten()[: slots * max_keys].view(slots, max_keys)
        )
    else:
        slots = 1
        scratch = q.new_empty(1, max_keys, dtype=torch.float32)
    _correction_scores[grid](
        q,
        key,
        slot_row,
        counter,
        bitmap,
        plan.row_info,
        scratch,
        0,
        slots,
        max_keys,
        f,
        128,
        num_warps=4,
        num_stages=1,
    )
    select_spilled_rows(
        scratch,
        counter,
        slot_row,
        ids,
        scores,
        topk,
        slots,
        slot_base=0,
        row_offsets=plan.offsets,
    )
    if slots < r:
        _correct_spill[(slots,)](
            q,
            key,
            bitmap,
            plan.row_info,
            plan.offsets,
            slot_row,
            counter,
            scratch,
            ids,
            scores,
            slots,
            max_keys,
            f,
            num_warps=4,
            num_stages=1,
        )
    return ids, scores


@triton.jit
def _materialize_masks(runs, table, info, words, BLOCK: tl.constexpr):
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


def window_bitmap(plan, layout):
    runs, table, num_words = layout
    words = runs.new_empty(num_words, dtype=torch.int32)
    _materialize_masks[(sum(plan.rows), triton.cdiv(max(plan.keys), 8192))](
        runs, table, plan.row_info, words, 256
    )
    return words
