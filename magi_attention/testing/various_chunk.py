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

"""Scalar reference for testing variable-chunk attention placement."""

import heapq
from dataclasses import dataclass

from magi_attention.meta.solver.various_chunk_solver import VariousChunkRange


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


def reference_make_slices(ranges, workloads):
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


def reference_pack_big_chunks(slices, big_chunk_size):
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


def reference_solve_various_chunks(
    ranges: list[VariousChunkRange],
    num_groups: int,
    big_chunk_size: int = 512,
    workload_fn=None,
    align: int | None = None,
    pad_align: int = 1,
) -> _RefSolution:
    """Place query chunks with a scalar heap-based reference solver."""
    workloads = [
        float(workload_fn(r)) if workload_fn is not None else float(r.weight)
        for r in ranges
    ]
    slices = reference_make_slices(ranges, workloads)
    big_chunks = reference_pack_big_chunks(slices, big_chunk_size)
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
