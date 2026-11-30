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

import heapq
import math
import random
import unittest
from dataclasses import dataclass
from unittest import TestCase

import torch

from magi_attention.meta.solver.various_chunk_solver import (
    VariousChunkRange,
    VariousChunkRanges,
    VariousChunkSolution,
    _make_slices,
    _pack_big_chunks,
    solve_various_chunk_dispatch,
)
from magi_attention.testing import parameterize

R = VariousChunkRange


# --------------      reference: the per-slice object solver      -------------- #
# The original list-of-objects implementation, kept verbatim so that the array
# solver can be checked against it bitwise.


@dataclass(frozen=True)
class _RefSlice:
    range_idx: int
    start: int
    end: int
    sample_id: int
    workload: float

    @property
    def seqlen(self) -> int:
        return self.end - self.start


@dataclass
class _RefBigChunk:
    chunk_id: int
    sample_id: int
    slices: list[_RefSlice]
    oversized: bool = False

    @property
    def seqlen(self) -> int:
        return sum(s.seqlen for s in self.slices)

    @property
    def workload(self) -> float:
        return sum(s.workload for s in self.slices)

    @property
    def density(self) -> float:
        return self.workload / self.seqlen


@dataclass
class _RefSolution:
    group_q_ranges: list[list[tuple[int, int]]]
    group_sample_ids: list[list[int]]
    group_slices: list[list[_RefSlice]]
    group_seqlens: list[int]
    group_pad_sizes: list[int]
    padded_seqlen: int
    group_workloads: list[float]
    capacity: int
    num_overflow_slices: int


def _ref_round_up(x: int, align: int) -> int:
    return -(-x // align) * align


def _ref_make_slices(ranges, workloads):
    slices = []
    for range_idx, (r, workload) in enumerate(zip(ranges, workloads)):
        for start in range(r.start, r.end, r.chunk_size):
            end = min(start + r.chunk_size, r.end)
            slices.append(
                _RefSlice(
                    range_idx=range_idx,
                    start=start,
                    end=end,
                    sample_id=r.sample_id,
                    workload=workload * (end - start) / r.seqlen,
                )
            )
    return slices


def _ref_pack_big_chunks(slices, big_chunk_size):
    big_chunks = []
    cur = None

    def _flush():
        nonlocal cur
        if cur is not None:
            big_chunks.append(cur)
            cur = None

    for s in slices:
        if s.seqlen > big_chunk_size:
            _flush()
            big_chunks.append(
                _RefBigChunk(
                    chunk_id=len(big_chunks),
                    sample_id=s.sample_id,
                    slices=[s],
                    oversized=True,
                )
            )
            continue

        if (
            cur is None
            or cur.sample_id != s.sample_id
            or cur.seqlen + s.seqlen > big_chunk_size
        ):
            _flush()
            cur = _RefBigChunk(
                chunk_id=len(big_chunks), sample_id=s.sample_id, slices=[]
            )
        cur.slices.append(s)

    _flush()

    return big_chunks


class _RefGroupState:
    def __init__(self, num_groups, capacity):
        self.capacity = capacity
        self.seqlens = [0] * num_groups
        self.workloads = [0.0] * num_groups
        self.slices = [[] for _ in range(num_groups)]
        self.heap = [(0.0, g) for g in range(num_groups)]
        heapq.heapify(self.heap)
        self.num_overflow_slices = 0

    def remaining(self, group_idx):
        return self.capacity - self.seqlens[group_idx]

    def place(self, group_idx, s):
        self.slices[group_idx].append(s)
        self.seqlens[group_idx] += s.seqlen
        self.workloads[group_idx] += s.workload

    def pop_min_fit(self, seqlen):
        skipped = []
        while self.heap:
            entry = heapq.heappop(self.heap)
            if self.remaining(entry[1]) >= seqlen:
                return entry[1], skipped
            skipped.append(entry)
        return None, skipped

    def push(self, group_idx):
        heapq.heappush(self.heap, (self.workloads[group_idx], group_idx))

    def push_back(self, entries):
        for entry in entries:
            heapq.heappush(self.heap, entry)

    def place_overflow(self, s):
        num_groups = len(self.seqlens)
        group_idx = min(
            range(num_groups), key=lambda g: (self.seqlens[g], self.workloads[g], g)
        )
        self.heap.remove((self.workloads[group_idx], group_idx))
        heapq.heapify(self.heap)
        self.place(group_idx, s)
        self.push(group_idx)
        self.num_overflow_slices += 1


def _ref_assign_whole(state, big_chunk):
    group_idx, skipped = state.pop_min_fit(big_chunk.seqlen)
    state.push_back(skipped)
    if group_idx is None:
        for s in big_chunk.slices:
            state.place_overflow(s)
        return

    for s in big_chunk.slices:
        state.place(group_idx, s)
    state.push(group_idx)


def _ref_assign_by_slices(state, big_chunk):
    slices = big_chunk.slices
    i = 0
    while i < len(slices):
        group_idx, skipped = state.pop_min_fit(slices[i].seqlen)
        state.push_back(skipped)
        if group_idx is None:
            state.place_overflow(slices[i])
            i += 1
            continue

        while i < len(slices) and state.remaining(group_idx) >= slices[i].seqlen:
            state.place(group_idx, slices[i])
            i += 1
        state.push(group_idx)


def _ref_merge_group_slices(slices):
    q_ranges = []
    sample_ids = []
    for s in slices:
        if q_ranges and sample_ids[-1] == s.sample_id and q_ranges[-1][1] == s.start:
            q_ranges[-1] = (q_ranges[-1][0], s.end)
        else:
            q_ranges.append((s.start, s.end))
            sample_ids.append(s.sample_id)
    return q_ranges, sample_ids


def _reference_solve(
    ranges: list[VariousChunkRange],
    num_groups: int,
    big_chunk_size: int = 512,
    workload_fn=None,
    align: int | None = None,
    pad_align: int = 1,
) -> _RefSolution:
    """solve_various_chunk_dispatch before the array rewrite (no input checks)."""
    workloads = [
        float(workload_fn(r)) if workload_fn is not None else float(r.weight)
        for r in ranges
    ]
    slices = _ref_make_slices(ranges, workloads)
    big_chunks = _ref_pack_big_chunks(slices, big_chunk_size)
    oversized_chunks = [c for c in big_chunks if c.oversized]
    normal_chunks = [c for c in big_chunks if not c.oversized]

    if align is None:
        align = min(max(r.chunk_size for r in ranges), big_chunk_size)
    total_seqlen = sum(r.seqlen for r in ranges)
    capacity = _ref_round_up(-(-total_seqlen // num_groups), align)
    if oversized_chunks:
        capacity = max(capacity, max(c.seqlen for c in oversized_chunks))

    state = _RefGroupState(num_groups, capacity)

    oversized_chunks.sort(key=lambda c: (-c.seqlen, c.chunk_id))
    for c in oversized_chunks:
        _ref_assign_whole(state, c)

    normal_chunks.sort(key=lambda c: (-c.density, c.chunk_id))
    for c in normal_chunks:
        _ref_assign_by_slices(state, c)

    group_slices = [sorted(s, key=lambda x: x.start) for s in state.slices]
    group_q_ranges, group_sample_ids = [], []
    for s in group_slices:
        q_ranges, sample_ids = _ref_merge_group_slices(s)
        group_q_ranges.append(q_ranges)
        group_sample_ids.append(sample_ids)

    padded_seqlen = _ref_round_up(max(state.seqlens), pad_align)

    return _RefSolution(
        group_q_ranges=group_q_ranges,
        group_sample_ids=group_sample_ids,
        group_slices=group_slices,
        group_seqlens=list(state.seqlens),
        group_pad_sizes=[padded_seqlen - seqlen for seqlen in state.seqlens],
        padded_seqlen=padded_seqlen,
        group_workloads=list(state.workloads),
        capacity=capacity,
        num_overflow_slices=state.num_overflow_slices,
    )


def solution_fields(sol) -> dict:
    """Every field of a solution, slices as plain tuples, for exact comparison."""
    return dict(
        group_q_ranges=sol.group_q_ranges,
        group_sample_ids=sol.group_sample_ids,
        group_slices=[
            [(s.range_idx, s.start, s.end, s.sample_id, s.workload) for s in g]
            for g in sol.group_slices
        ],
        group_seqlens=sol.group_seqlens,
        group_pad_sizes=sol.group_pad_sizes,
        padded_seqlen=sol.padded_seqlen,
        group_workloads=sol.group_workloads,
        capacity=sol.capacity,
        num_overflow_slices=sol.num_overflow_slices,
    )


def make_pnp_ranges(
    seed: int,
    num_samples: int,
    topk: int,
    video_chunk_size: int,
    tail_chunk_size: int,
):
    """Make packed samples, each with a DSA video range followed by a dense tail range,
    and the workload fn to estimate them:
        video q: attends topk video tokens + all tail tokens
        tail q: attends all video tokens + all tail tokens
    """
    rng = random.Random(seed)
    ranges: list[VariousChunkRange] = []
    video_starts: dict[int, int] = {}
    sample_lens: dict[int, tuple[int, int]] = {}
    offset = 0
    for sample_id in range(num_samples):
        video = rng.randint(16, 128) * video_chunk_size
        tail = rng.randint(256, 4096)
        video_starts[sample_id] = offset
        sample_lens[sample_id] = (video, tail)
        ranges.append(R((offset, offset + video), 0.0, video_chunk_size, sample_id))
        ranges.append(
            R((offset + video, offset + video + tail), 0.0, tail_chunk_size, sample_id)
        )
        offset += video + tail

    def workload_fn(r: VariousChunkRange) -> float:
        video, tail = sample_lens[r.sample_id]
        if r.start == video_starts[r.sample_id]:
            return r.seqlen * (min(topk, video) + tail)
        return r.seqlen * (video + tail)

    return ranges, workload_fn


def sequential_split_workloads(
    ranges: list[VariousChunkRange],
    workloads: list[float],
    num_groups: int,
) -> list[float]:
    """The baseline of the current nhk_ulysses: split the sequence into equal contiguous segments"""
    total_seqlen = ranges[-1].end
    seg_len = math.ceil(total_seqlen / num_groups)
    group_workloads = [0.0] * num_groups
    for r, workload in zip(ranges, workloads):
        for g in range(num_groups):
            lo, hi = max(r.start, g * seg_len), min(r.end, (g + 1) * seg_len)
            if lo < hi:
                group_workloads[g] += workload * (hi - lo) / r.seqlen
    return group_workloads


def imbalance_ratio(workloads: list[float]) -> float:
    return max(workloads) / (sum(workloads) / len(workloads))


def make_random_ranges(seed: int) -> list[VariousChunkRange]:
    """Sorted ranges with gaps, zero and tiny weights, and chunk sizes
    below, around and above the range lengths."""
    rng = random.Random(seed)
    ranges: list[VariousChunkRange] = []
    pos = 0
    for sample_id in range(rng.randint(1, 5)):
        for _ in range(rng.randint(1, 6)):
            pos += rng.choice([0, 0, 3])
            seqlen = rng.randint(1, 80)
            weight = rng.choice(
                [0.0, rng.random() * 100, float(seqlen), rng.random() * 1e-3]
            )
            chunk_size = rng.choice([1, 2, 3, 8, 16, 40, 70, 100])
            ranges.append(R((pos, pos + seqlen), weight, chunk_size, sample_id))
            pos += seqlen
    return ranges


class TestVariousChunkSolver(TestCase):
    def solve(self, ranges: list[VariousChunkRange], **kwargs) -> VariousChunkSolution:
        """Solve from both input forms, which must equal the reference bitwise"""
        sol = solve_various_chunk_dispatch(ranges, **kwargs)
        expected = solution_fields(_reference_solve(ranges, **kwargs))
        self.assertEqual(solution_fields(sol), expected)
        workload_fn = kwargs.pop("workload_fn", None)
        weights = None if workload_fn is None else [workload_fn(r) for r in ranges]
        batch = VariousChunkRanges.from_ranges(ranges, weights=weights)
        self.assertEqual(
            solution_fields(solve_various_chunk_dispatch(batch, **kwargs)), expected
        )
        return sol

    def check_solution(
        self,
        ranges: list[VariousChunkRange],
        sol: VariousChunkSolution,
        num_groups: int,
        workloads: list[float] | None = None,
    ) -> None:
        if workloads is None:
            workloads = [r.weight for r in ranges]

        for group_list in (
            sol.group_q_ranges,
            sol.group_sample_ids,
            sol.group_slices,
            sol.group_seqlens,
            sol.group_pad_sizes,
            sol.group_workloads,
        ):
            self.assertEqual(len(group_list), num_groups)

        # coverage and atomicity: all slices of all groups are exactly the slices of the input
        all_slices = sorted(
            (s for g in sol.group_slices for s in g), key=lambda s: s.start
        )
        self.assertEqual(
            [
                (s.range_idx, s.start, s.end, s.sample_id, s.workload)
                for s in all_slices
            ],
            [
                (s.range_idx, s.start, s.end, s.sample_id, s.workload)
                for s in _ref_make_slices(ranges, workloads)
            ],
        )
        for s in all_slices:
            r = ranges[s.range_idx]
            self.assertEqual((s.start - r.start) % r.chunk_size, 0)
            self.assertEqual(s.end, min(s.start + r.chunk_size, r.end))

        # merged q_ranges are sorted, of a single sample each, and cover the group slices
        for g in range(num_groups):
            q_ranges = sol.group_q_ranges[g]
            self.assertEqual(len(q_ranges), len(sol.group_sample_ids[g]))
            self.assertEqual(sum(e - s for s, e in q_ranges), sol.group_seqlens[g])
            for (_, prev_end), (start, _) in zip(q_ranges, q_ranges[1:]):
                self.assertLessEqual(prev_end, start)
            for (start, end), sample_id in zip(q_ranges, sol.group_sample_ids[g]):
                for r in ranges:
                    if r.start < end and start < r.end:
                        self.assertEqual(r.sample_id, sample_id)
            self.assertEqual(
                sol.group_seqlens[g], sum(s.seqlen for s in sol.group_slices[g])
            )

        # capacity and padding
        if sol.num_overflow_slices == 0:
            for seqlen in sol.group_seqlens:
                self.assertLessEqual(seqlen, sol.capacity)
        self.assertEqual(sol.padded_seqlen, max(sol.group_seqlens))
        for seqlen, pad in zip(sol.group_seqlens, sol.group_pad_sizes):
            self.assertGreaterEqual(pad, 0)
            self.assertEqual(seqlen + pad, sol.padded_seqlen)

        self.assertAlmostEqual(sum(sol.group_workloads), sum(workloads), delta=1e-6)

    def test_make_slices(self):
        ranges = [R((0, 10), 10.0, 4, 0), R((10, 13), 6.0, 2, 0)]
        slices = _make_slices(VariousChunkRanges.from_ranges(ranges))
        self.assertEqual(
            list(zip(slices.starts.tolist(), slices.ends.tolist())),
            [(0, 4), (4, 8), (8, 10), (10, 12), (12, 13)],
        )
        self.assertEqual(slices.workloads.tolist(), [4.0, 4.0, 2.0, 4.0, 2.0])
        self.assertEqual(slices.range_ids.tolist(), [0, 0, 0, 1, 1])

    def test_pack_big_chunks(self):
        big_chunk_size = 8
        ranges = [
            R((0, 10), 1.0, 3, 0),  # slices: 3, 3, 3, 1
            R((10, 12), 1.0, 2, 0),  # slices: 2, same sample as above
            R((12, 14), 1.0, 2, 1),  # new sample
            R((14, 24), 1.0, 10, 1),  # oversized slice
            R((24, 28), 1.0, 4, 1),
        ]
        slices = _make_slices(VariousChunkRanges.from_ranges(ranges))
        big_chunks = _pack_big_chunks(slices, big_chunk_size)
        bounds = list(zip(slices.starts.tolist(), slices.ends.tolist()))
        sample_ids = slices.sample_ids.tolist()

        self.assertEqual(
            [bounds[lo:hi] for lo, hi, _ in big_chunks],
            [
                [(0, 3), (3, 6)],
                [(6, 9), (9, 10), (10, 12)],
                [(12, 14)],
                [(14, 24)],
                [(24, 28)],
            ],
        )
        self.assertEqual([sample_ids[lo] for lo, _, _ in big_chunks], [0, 0, 1, 1, 1])
        self.assertEqual(
            [oversized for _, _, oversized in big_chunks],
            [False, False, False, True, False],
        )
        for lo, hi, oversized in big_chunks:
            self.assertEqual(len(set(sample_ids[lo:hi])), 1)
            if not oversized:
                self.assertLessEqual(bounds[hi - 1][1] - bounds[lo][0], big_chunk_size)
        # the run-based packing equals the per-slice greedy
        ref = _ref_pack_big_chunks(
            _ref_make_slices(ranges, [r.weight for r in ranges]), big_chunk_size
        )
        self.assertEqual(
            [(lo, hi, oversized) for lo, hi, oversized in big_chunks],
            [
                (
                    bounds.index((c.slices[0].start, c.slices[0].end)),
                    bounds.index((c.slices[-1].start, c.slices[-1].end)) + 1,
                    c.oversized,
                )
                for c in ref
            ],
        )

    def test_wave2_switch_group_in_middle(self):
        # slices: [0,2) [2,4) [4,6) [6,8) with workload 2 each (sample 0),
        #         [8,10) [10,12) with workload 20 each (sample 1)
        # big chunks: B0=[0,4), B1=[4,8), B2=[8,12), capacity = 6
        # wave 2 order: B2 -> g0, B0 -> g1, B1: [4,6) -> g1 (full), [6,8) -> g0
        ranges = [R((0, 8), 8.0, 2, 0), R((8, 12), 40.0, 2, 1)]
        sol = self.solve(ranges, num_groups=2, big_chunk_size=4)

        self.check_solution(ranges, sol, num_groups=2)
        self.assertEqual(sol.capacity, 6)
        self.assertEqual(sol.group_q_ranges, [[(6, 8), (8, 12)], [(0, 6)]])
        self.assertEqual(sol.group_sample_ids, [[0, 1], [0]])
        self.assertEqual(sol.group_seqlens, [6, 6])
        self.assertEqual(sol.group_pad_sizes, [0, 0])
        self.assertEqual(sol.group_workloads, [42.0, 6.0])
        self.assertEqual(sol.num_overflow_slices, 0)

    def test_wave1_and_overflow(self):
        # big chunks: B0=[0,6) oversized, B1=[6,12) oversized, B2=[12,15)
        # align = min(6, 4) = 4, capacity = round_up(ceil(15 / 2), 4) = 8
        # wave 1: B0 -> g0, B1 -> g1; wave 2: B2 fits nowhere -> overflow to g0
        ranges = [
            R((0, 6), 6.0, 6, 0),
            R((6, 12), 60.0, 6, 1),
            R((12, 15), 3.0, 3, 2),
        ]
        sol = self.solve(ranges, num_groups=2, big_chunk_size=4)

        self.check_solution(ranges, sol, num_groups=2)
        self.assertEqual(sol.capacity, 8)
        self.assertEqual(sol.group_q_ranges, [[(0, 6), (12, 15)], [(6, 12)]])
        self.assertEqual(sol.group_seqlens, [9, 6])
        self.assertEqual(sol.padded_seqlen, 9)
        self.assertEqual(sol.group_pad_sizes, [0, 3])
        self.assertEqual(sol.group_workloads, [9.0, 60.0])
        self.assertEqual(sol.num_overflow_slices, 1)

    def test_density_uses_builtin_sum(self):
        # big chunk A holds slices whose builtin sum (compensated since
        # Python 3.12) exceeds both math.fsum and the left-to-right sum, B the
        # builtin sum in one slice: their densities tie only with builtin sum,
        # so A goes first by chunk id
        a = [1.0, 3.000000000000001, 1.0000000000000002e16, 0.5]
        a += [6.999999999999999, 0.5, 0.5, 0.49999999999999994]
        b = [sum(a)] + [0.0] * 7
        ranges = [R((i, i + 1), w, 1, 0) for i, w in enumerate(a)]
        ranges += [R((8 + i, 9 + i), w, 1, 1) for i, w in enumerate(b)]
        sol = self.solve(ranges, num_groups=2, big_chunk_size=8, align=1)
        self.assertEqual(sol.group_q_ranges, [[(0, 8)], [(8, 16)]])

    def test_pad_align(self):
        ranges = [R((0, 8), 8.0, 2, 0), R((8, 12), 40.0, 2, 1)]
        sol = self.solve(ranges, num_groups=2, big_chunk_size=4, pad_align=4)
        self.assertEqual(sol.padded_seqlen, 8)
        self.assertEqual(sol.group_pad_sizes, [2, 2])

    def test_workload_fn(self):
        ranges = [R((0, 8), 8.0, 2, 0), R((8, 12), 40.0, 2, 1)]
        default_sol = self.solve(ranges, num_groups=2, big_chunk_size=4)

        # reverse the density: sample 0 becomes the expensive one
        def workload_fn(r: VariousChunkRange) -> float:
            return r.seqlen * (10.0 if r.sample_id == 0 else 1.0)

        sol = self.solve(
            ranges, num_groups=2, big_chunk_size=4, workload_fn=workload_fn
        )
        self.check_solution(
            ranges, sol, num_groups=2, workloads=[workload_fn(r) for r in ranges]
        )
        self.assertNotEqual(sol.group_q_ranges, default_sol.group_q_ranges)
        # B0 -> g0, B1 -> g1, B2: [8,10) -> g0 (full), [10,12) -> g1
        self.assertEqual(sol.group_q_ranges, [[(0, 4), (8, 10)], [(4, 8), (10, 12)]])
        self.assertEqual(sol.group_sample_ids, [[0, 1], [0, 1]])
        self.assertEqual(sol.group_workloads, [42.0, 42.0])

    @parameterize("seed", [0, 1, 2, 3])
    @parameterize("num_groups", [2, 4, 8])
    @parameterize("video_chunk_size", [64, 128])
    def test_pnp_load_balance(self, seed: int, num_groups: int, video_chunk_size: int):
        ranges, workload_fn = make_pnp_ranges(
            seed=seed,
            num_samples=6,
            topk=2048,
            video_chunk_size=video_chunk_size,
            tail_chunk_size=64,
        )
        workloads = [workload_fn(r) for r in ranges]

        sol = self.solve(
            ranges,
            num_groups=num_groups,
            workload_fn=workload_fn,
        )
        self.check_solution(ranges, sol, num_groups=num_groups, workloads=workloads)

        baseline_ratio = imbalance_ratio(
            sequential_split_workloads(ranges, workloads, num_groups)
        )
        solver_ratio = sol.imbalance_ratio
        self.assertLess(solver_ratio, baseline_ratio)
        self.assertLessEqual(solver_ratio, 1.1, f"{baseline_ratio=}, {solver_ratio=}")
        # the padding introduced by the capacity alignment is bounded
        self.assertLessEqual(max(sol.group_pad_sizes), sol.capacity // 4)

    def test_invalid_inputs(self):
        good = [R((0, 8), 8.0, 2, 0)]
        invalid_cases = [
            dict(ranges=[], num_groups=2),
            dict(ranges=good, num_groups=0),
            dict(ranges=good, num_groups=2, big_chunk_size=0),
            dict(ranges=good, num_groups=2, align=0),
            dict(ranges=good, num_groups=2, pad_align=0),
            dict(ranges=[R((4, 4), 1.0, 2, 0)], num_groups=2),
            dict(ranges=[R((0, 8), 1.0, 0, 0)], num_groups=2),
            dict(ranges=[R((0, 8), -1.0, 2, 0)], num_groups=2),
            dict(ranges=[R((0, 8), 1.0, 2, 0), R((6, 10), 1.0, 2, 0)], num_groups=2),
            dict(ranges=good, num_groups=2, workload_fn=lambda r: -1.0),
        ]
        for kwargs in invalid_cases:
            with self.assertRaises(ValueError, msg=f"{kwargs=}"):
                solve_various_chunk_dispatch(**kwargs)
            if kwargs["ranges"] and "workload_fn" not in kwargs:
                kwargs["ranges"] = VariousChunkRanges.from_ranges(kwargs["ranges"])
                with self.assertRaises(ValueError, msg=f"{kwargs=}"):
                    solve_various_chunk_dispatch(**kwargs)

        batch = VariousChunkRanges.from_ranges(good)
        array_cases = [
            dict(ranges=VariousChunkRanges.from_ranges([]), num_groups=2),
            dict(ranges=batch, num_groups=2, workload_fn=lambda r: r.weight),
            dict(
                ranges=VariousChunkRanges.from_ranges(good, weights=[float("nan")]),
                num_groups=2,
            ),
        ]
        for kwargs in array_cases:
            with self.assertRaises(ValueError, msg=f"{kwargs=}"):
                solve_various_chunk_dispatch(**kwargs)
        with self.assertRaises(ValueError):
            VariousChunkRanges(
                starts=[0, 8], ends=[8], weights=[1.0], chunk_sizes=[2], sample_ids=[0]
            )

    def test_ranges_round_trip(self):
        ranges = make_random_ranges(7)
        batch = VariousChunkRanges.from_ranges(ranges)
        self.assertEqual(batch.to_ranges(), ranges)
        self.assertEqual(batch.weights.dtype, torch.float64)
        self.assertEqual(batch.starts.dtype, torch.int64)
        self.assertEqual(
            VariousChunkRanges.cat([batch, batch]).to_ranges(), ranges + ranges
        )
        sol = solve_various_chunk_dispatch(batch, num_groups=3, big_chunk_size=16)
        self.assertEqual(
            [[s.start for s in g] for g in sol.group_slices],
            [
                sol.slice_starts[sol.slice_groups == g].tolist()
                for g in range(len(sol.group_seqlens))
            ],
        )

    def test_bubble_metrics(self):
        # slices of 4 tokens with workloads [1, 1] (sample 0) and [15, 15] (sample 1):
        # the solver pairs a light and a heavy slice per group, while the contiguous
        # split puts both light slices into group 0
        ranges = [R((0, 8), 2.0, 4, 0), R((8, 16), 30.0, 4, 1)]
        sol = solve_various_chunk_dispatch(
            ranges, num_groups=2, big_chunk_size=4, pad_align=3
        )
        self.assertEqual(sol.group_workloads, [16.0, 16.0])
        self.assertEqual(sol.workload_bubble_ratio, 0.0)
        self.assertEqual(sol.contiguous_workloads, [2.0, 30.0])
        self.assertAlmostEqual(1.0 - sum(sol.contiguous_workloads) / 2 / 30.0, 7 / 15)
        self.assertEqual(sol.padded_seqlen, 9)
        self.assertAlmostEqual(sol.pad_ratio, 2 / 18)

        summary = sol.summary(solve_ms=1.0)
        self.assertIn("workload bubble=0.00%", summary)
        self.assertIn("contiguous bubble=46.67%", summary)
        self.assertIn("pad bubble=11.11%", summary)
        self.assertIn("solve_ms=1.00", summary)

        for seed in range(20):
            ranges = make_random_ranges(seed)
            sol = solve_various_chunk_dispatch(ranges, num_groups=3, big_chunk_size=7)
            self.assertAlmostEqual(
                sum(sol.contiguous_workloads), sum(sol.group_workloads)
            )
            self.assertGreaterEqual(sol.workload_bubble_ratio, 0.0)
            self.assertLess(sol.workload_bubble_ratio, 1.0)

    def test_info_log(self):
        ranges = [R((0, 8), 2.0, 4, 0), R((8, 16), 30.0, 4, 1)]
        with self.assertLogs(
            "magi_attention.meta.solver.various_chunk_solver", "INFO"
        ) as logs:
            solve_various_chunk_dispatch(ranges, num_groups=2, big_chunk_size=4)
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertTrue(message.startswith("[various-chunk-solver] groups=2"))
        self.assertIn("workload bubble=0.00%", message)
        self.assertIn("solve_ms=", message)

    @parameterize("num_groups", [1, 2, 3, 8])
    @parameterize("big_chunk_size", [4, 7, 64])
    def test_matches_reference(self, num_groups: int, big_chunk_size: int):
        """Random inputs, every option: bitwise the solver before the array rewrite"""
        for seed in range(60):
            rng = random.Random(seed * 31 + num_groups)
            ranges = make_random_ranges(seed)
            self.solve(
                ranges,
                num_groups=num_groups,
                big_chunk_size=big_chunk_size,
                align=rng.choice([None, 1, 3]),
                pad_align=rng.choice([1, 4]),
            )


if __name__ == "__main__":
    unittest.main()
