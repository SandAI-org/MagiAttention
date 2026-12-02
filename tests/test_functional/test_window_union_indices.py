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

import unittest
from unittest import TestCase

import torch

from magi_attention.testing import parameterize

# isort: split
from magi_attention.functional.index_partitions import (
    WindowUnionSample,
    finish_window_union_indices,
    write_pack_sample_indices,
)
from magi_attention.kernel.triton.packed_indices import (
    _RUN_MERGE_TAIL,
    merge_window_indices,
)
from magi_attention.kernel.triton.selection.row_topk import select_topk_indices

KV_START = 16


def _torch_topk(x, k):
    return x.topk(k, dim=-1, sorted=False).indices


class _Case:
    """One sample's index map rows: pool lists written by write_pack_sample_indices
    after the selected window keys of pool 0 (two runs per tile) were excluded."""

    def __init__(
        self,
        seed,
        tiles,
        heads,
        pool_sizes,
        ks,
        *,
        topk=_torch_topk,
        levels=None,
        windows=True,
    ):
        gen = torch.Generator().manual_seed(seed)
        self.heads = heads
        self.widths = tuple(ks)
        self.width = sum(ks)
        self.seqlen_k = KV_START + sum(pool_sizes) + 32
        starts = [0]
        for size in pool_sizes[:-1]:
            starts.append(starts[-1] + size)
        runs = torch.zeros(tiles, 2, 3, dtype=torch.int32)
        if windows:
            size0 = pool_sizes[0]
            lo = torch.randint(0, size0 // 2 - 64, (tiles,), generator=gen)
            n0 = torch.randint(1, 48, (tiles,), generator=gen)
            gap = torch.randint(0, 16, (tiles,), generator=gen)
            n1 = torch.randint(0, 48, (tiles,), generator=gen)
            lo1 = lo + n0 + gap
            runs[:, 0, 0], runs[:, 0, 1] = lo + KV_START, n0
            runs[:, 1, 0], runs[:, 1, 1] = lo1 + KV_START, n1
            runs[:, 0, 2] = self.width
            runs[:, 1, 2] = self.width + n0
        self.max_run_length = int(runs[:, :, 1].max())
        lists = []
        for p, (p0, size, k) in enumerate(zip(starts, pool_sizes, ks)):
            sc = torch.rand(tiles, heads, size, generator=gen)
            if levels is not None:
                sc = (sc * levels).floor()
            if p == 0 and windows:
                for c in range(tiles):
                    for r in range(2):
                        s, n = int(runs[c, r, 0]) - KV_START, int(runs[c, r, 1])
                        sc[c, :, s : s + n] = float("-inf")
            idx = topk(sc.view(-1, size).cuda(), k).view(tiles, heads, k)
            lists.append(idx.to(torch.int32) + p0)
        self.runs = runs.cuda()
        index_width = (self.width + int(runs[:, :, 1].sum(1).max()) + 3) // 4 * 4 + 4
        self.index = torch.full(
            (tiles * heads, index_width), -5, dtype=torch.int32, device="cuda"
        )
        write_pack_sample_indices(lists, self.index, KV_START, self.seqlen_k)
        self.lists = lists

    def merge(self, pool_widths, index=None):
        index = (self.index if index is None else index).clone()
        lengths = torch.empty(index.shape[0], dtype=torch.int32, device="cuda")
        merge_window_indices(
            index,
            lengths,
            self.runs,
            self.heads,
            self.seqlen_k,
            self.width,
            self.max_run_length,
            pool_widths=pool_widths,
        )
        return index, lengths


def _row_classes(index, widths):
    """Per row: (merged, max tail length) as the run merge decides them."""
    merged = torch.ones(index.shape[0], dtype=torch.bool, device=index.device)
    tail = torch.zeros(index.shape[0], dtype=torch.int64, device=index.device)
    c0 = 0
    for w in widths:
        seg = index[:, c0 : c0 + w].long()
        desc = seg[:, :-1] > seg[:, 1:]
        cols = torch.arange(1, w, device=index.device).expand_as(desc)
        b = torch.where(desc, cols, w).amin(1)
        t = w - b
        merged &= (desc.sum(1) <= 1) & (t <= _RUN_MERGE_TAIL) & (seg >= 0).all(1)
        tail = torch.maximum(tail, t)
        c0 += w
    return merged, tail


class TestWindowUnionIndices(TestCase):
    def _assert_matches_sort(self, case, index=None):
        src = case.index if index is None else index
        ref, ref_len = case.merge(None, src)
        out, out_len = case.merge(case.widths, src)
        self.assertTrue(torch.equal(out_len, ref_len))
        self.assertTrue(torch.equal(out, ref))
        # the reference itself: the valid selected keys plus the window keys, sorted
        rows = src.shape[0]
        heads = case.heads
        for r in range(0, rows, max(1, rows // 16)):
            keys = src[r, : case.width]
            keys = keys[keys >= 0].long()
            for start, n, _ in case.runs[r // heads].tolist():
                base = start + (r % heads) * case.seqlen_k
                keys = torch.cat([keys, torch.arange(base, base + n, device="cuda")])
            n = int(ref_len[r])
            self.assertEqual(n, keys.numel())
            self.assertTrue(torch.equal(ref[r, :n].long(), keys.sort().values))
        return _row_classes(src, case.widths)

    @parameterize("topk", ["torch", "exact"])
    @parameterize("pools", [1, 2, 3])
    @parameterize("heads", [1, 2])
    def test_topk_lists(self, topk, pools, heads):
        sizes, ks = (3000, 1500, 700)[:pools], (1000, 333, 97)[:pools]
        fn = _torch_topk if topk == "torch" else select_topk_indices
        case = _Case(pools * 10 + heads, 48, heads, sizes, ks, topk=fn)
        merged, tail = self._assert_matches_sort(case)
        self.assertTrue(bool(merged.all()))
        self.assertTrue(bool((tail > 0).any()))

    def test_tied_kth_value(self):
        # few score levels: the k-th value's ties make tails of every length
        merged_tails = taken_sort = 0
        for levels, k in ((64, 1000), (4000, 1000), (20, 180)):
            case = _Case(levels, 96, 2, (3000, 1200), (k, 300), levels=levels)
            merged, tail = self._assert_matches_sort(case)
            merged_tails += int((merged & (tail > 1)).sum())
            taken_sort += int((~merged).sum())
        self.assertGreater(merged_tails, 0)
        self.assertGreater(taken_sort, 0)

    def test_rows_that_take_the_sort(self):
        """One batch, the row kind by row % 7: 0 torch's order; 1 random -1
        slots; 2 a permuted pool; 3 already sorted; 4 -1 at the end of pool 0
        (one descent, an ascending tail); 5 -1 at the start of pool 1 (no
        descent); 6 a two-key descending tail (two descents)."""
        case = _Case(7, 112, 2, (3000, 1500), (1000, 333))
        index = case.index.clone()
        rows = torch.arange(index.shape[0], device="cuda")
        kind = rows % 7
        gen = torch.Generator(device="cuda").manual_seed(3)
        pads = rows[kind == 1]
        slots = torch.randint(
            0, case.width, (pads.numel(), 5), device="cuda", generator=gen
        )
        index[pads[:, None], slots] = -1
        perm = rows[kind == 2]
        order = torch.rand(perm.numel(), 1000, device="cuda", generator=gen).argsort(1)
        index[perm, :1000] = index[perm, :1000].gather(1, order)
        done = rows[kind == 3]
        index[done, : case.width] = index[done, : case.width].sort(1).values
        sorted0 = index[:, :1000].sort(1).values
        tail_pad = rows[kind == 4]
        index[tail_pad, :1000] = sorted0[tail_pad]
        index[tail_pad, 998:1000] = -1
        head_pad = rows[kind == 5]
        index[head_pad, 1000:1002] = -1
        index[head_pad, 1002 : case.width] = (
            index[head_pad, 1002 : case.width].sort(1).values
        )
        two = rows[kind == 6]
        index[two, :1000] = torch.cat(
            [sorted0[two, :998], sorted0[two, 997:998] - 1, sorted0[two, :1]], 1
        )
        merged, tail = self._assert_matches_sort(case, index)
        for k, expect in enumerate((True, False, False, True, False, False, False)):
            self.assertEqual(bool(merged[kind == k].all()), expect, k)
            self.assertEqual(bool(merged[kind == k].any()), expect, k)
        self.assertTrue(bool((tail[kind == 3] == 0).all()))

    def test_duplicate_keys(self):
        # tails holding keys equal to main-run keys (and to each other)
        case = _Case(11, 32, 1, (3000, 1500), (1000, 333), windows=False)
        index = case.index.clone()
        main = index[:, :1000].sort(1).values
        gen = torch.Generator(device="cuda").manual_seed(5)
        pick = torch.randint(0, 996, (index.shape[0], 1), device="cuda", generator=gen)
        dup = main.gather(1, pick)
        index[:, :1000] = torch.cat([main[:, :997], dup, dup, dup + 1], 1)
        merged, tail = self._assert_matches_sort(case, index)
        self.assertTrue(bool(merged.all()))
        self.assertTrue(bool((tail == 3).all()))

    def test_finish_window_union_indices(self):
        case = _Case(13, 40, 2, (3000, 1500), (1000, 333))
        for ascending in (True, False):
            union = WindowUnionSample(case.runs, case.max_run_length, ascending)
            index = case.index.clone()
            lengths = torch.empty(index.shape[0], dtype=torch.int32, device="cuda")
            finish_window_union_indices(
                index, lengths, union, case.lists, case.seqlen_k, True
            )
            ref, ref_len = case.merge(None)
            self.assertTrue(torch.equal(index, ref))
            self.assertTrue(torch.equal(lengths, ref_len))


if __name__ == "__main__":
    unittest.main()
