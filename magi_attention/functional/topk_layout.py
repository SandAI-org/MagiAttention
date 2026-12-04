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

"""Query and key layouts for fused top-k selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import torch
import triton

from magi_attention.kernel.triton.fused_score_topk import (
    ranges_to_bitmap_kernel as ranges_to_bitmap,
)
from magi_attention.kernel.triton.varlen_topk import (
    ranges_to_bitmap_kernel as varlen_ranges_to_bitmap,
)
from magi_attention.utils.arch import is_blackwell


def upload_int32_table(
    values: torch.Tensor | Sequence[int | Sequence[int]],
    device: torch.device,
) -> torch.Tensor:
    """Copy an integer metadata table to the target device from pinned memory."""
    return (
        torch.as_tensor(values, dtype=torch.int32)
        .pin_memory()
        .to(device, non_blocking=True)
    )


def _candidate_capacity(topk: int) -> int:
    return max(4096, 2 * triton.next_power_of_2(topk))


@dataclass
class VarlenTopkLayout:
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
    bitmap_words: int
    offsets: torch.Tensor
    panel_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sample_columns: torch.Tensor
    score_waves: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
    ]
    sample_count: int
    key_bases: torch.Tensor
    small_scores: tuple[torch.Tensor, torch.Tensor, int] | None
    uniform_workspace: int
    candidate_capacity: int
    one_percent_sampling: bool

    @classmethod
    def build(
        cls,
        rows: Sequence[int],
        keys: Sequence[int],
        widths: Sequence[int],
        device: torch.device,
    ) -> VarlenTopkLayout:
        """Plan a padded key panel layout and packed selection offsets.

        Args:
            rows: Query row count per group.
            keys: Number of valid keys per group.
            widths: Number of selected keys per query in each group.
            device: CUDA device for the metadata tables.
        """
        if not rows or len(rows) != len(keys) or len(rows) != len(widths):
            raise ValueError("Expected one row count, key count and top-k per group")
        if any(
            r < 0 or not 0 < k <= n for r, n, k in zip(rows, keys, widths, strict=True)
        ) or not sum(rows):
            raise ValueError(
                "Expected at least one query row and 0 < top-k <= keys for each group"
            )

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

        def put(v: torch.Tensor | Sequence[int | Sequence[int]]) -> torch.Tensor:
            return upload_int32_table(v, device)

        # Reuse candidate scratch across contiguous row bands. The cap is on
        # live candidates, independent of pool boundaries and sample count.
        largest = max(r * n for r, n in zip(rows, keys, strict=True))
        # Uniform groups can reuse a larger candidate workspace across row bands.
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
            rows=tuple(rows),
            keys=tuple(keys),
            widths=tuple(widths),
            panel_width=panel,
            key_starts=tuple(starts),
            cu_rows=put(cu),
            cu_panel_rows=put(list(accumulate(counts, initial=0))),
            panels=put(panels),
            row_info=put(torch.cat(records)),
            bitmap_words=bit_offset,
            offsets=put(torch.cat((*out_offsets, torch.tensor([out])))),
            panel_queries=put(torch.cat(q_indices)),
            sampled_keys=put(torch.cat(sampled)),
            sample_columns=put(torch.cat(sample_cols)),
            score_waves=tuple(waves),
            sample_count=ns,
            key_bases=put(torch.cat(records)[:, 0].contiguous()),
            small_scores=small_scores,
            uniform_workspace=uniform_workspace,
            candidate_capacity=cap,
            one_percent_sampling=one_percent_sampling,
        )


def varlen_exclusion_bitmap(
    plan: VarlenTopkLayout,
    runs: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    """Pack per-row key intervals into one bitmap across all groups."""
    words = runs.new_empty(plan.bitmap_words, dtype=torch.int32)
    varlen_ranges_to_bitmap[(sum(plan.rows), triton.cdiv(max(plan.keys), 8192))](
        runs, table, plan.row_info, words, 256
    )
    return words


class ExcludedKeys:
    """Per-row excluded key intervals and their packed bitmap.

    Args:
        runs: Group-local half-open intervals with shape [rows, runs, 2].
        num_keys: Number of keys available per row.
        tile_width: Key tile width used to pad each bitmap row. Defaults to the device's fused score tile width.
    """

    def __init__(
        self,
        runs: torch.Tensor,
        num_keys: int,
        tile_width: int | None = None,
    ) -> None:
        if tile_width is None:
            tile_width = 128 if is_blackwell(runs.device) else 160
        R, NR, _ = runs.shape
        self.num_keys = num_keys
        self.runs = runs.contiguous().to(torch.int32)
        nwr = triton.cdiv(num_keys, tile_width) * tile_width // 32
        self.words = torch.empty(R, nwr, dtype=torch.int32, device=runs.device)
        if R:
            ranges_to_bitmap[(R, triton.cdiv(nwr, 256))](
                self.runs, self.words, nwr, NR=NR, BLOCK=256, num_warps=4
            )
        self._sample_cols: dict[tuple, torch.Tensor] = {}

    def sample_cols(self, sidx: torch.Tensor, sub: int) -> torch.Tensor:
        """[R, L] int32 sample columns j (sidx[j] in a run of the row), -1-padded."""
        key = (sidx.data_ptr(), sidx.numel(), sub)
        c = self._sample_cols.get(key)
        if c is None:
            R = self.runs.shape[0]
            s = self.runs[..., 0].long()
            e = self.runs[..., 1].long()
            lo = torch.searchsorted(sidx, s.reshape(-1)).view_as(s)  # first sample >= s
            hi = torch.searchsorted(sidx, e.reshape(-1)).view_as(e)  # first sample >= e
            n = (hi - lo).clamp(min=0)
            L = int(n.sum(-1).max().item()) if R else 0
            c = torch.full((R, max(L, 0)), -1, dtype=torch.int32, device=sidx.device)
            if L:
                off = torch.cumsum(n, -1) - n  # [R, NR] start of each run's columns
                lmax = int(n.max().item())
                ar = torch.arange(lmax, device=sidx.device)
                pos = off[..., None] + ar  # [R, NR, lmax]
                val = lo[..., None] + ar
                ok = ar < n[..., None]
                rows = torch.arange(R, device=sidx.device)[:, None, None].expand_as(pos)
                c[rows[ok], pos[ok]] = val[ok].to(torch.int32)
            self._sample_cols[key] = c
        return c
