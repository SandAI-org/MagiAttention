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

"""Load-balanced dispatching of q_ranges with various chunk sizes.

Each input q_range carries its own attn workload, atomic chunk size and sample id.
The ranges are cut into atomic slices, packed into big chunks (one sample each),
and then dispatched to ``num_groups`` groups under a token capacity constraint
so that the attn workload of each group is as balanced as possible.

The solver works on arrays (``VariousChunkRanges``): slices are never built as
Python objects, and the greedy steps loop over runs of equal slices, big chunks
and heap operations only.  A list of ``VariousChunkRange`` is still accepted.
"""

import dataclasses
import heapq
import logging
import operator
import time
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property, reduce
from itertools import accumulate
from typing import Callable, Sequence

import torch

from magi_attention.utils import ceil_div

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VariousChunkRange:
    """One input q_range to be dispatched

    Args:
        q_range (tuple[int, int]): the token range [start, end)
        weight (float): the attn workload of the whole range,
            assumed to be uniformly distributed over its tokens
        chunk_size (int): the atomic slice size, e.g. the q_cluster size of DSA,
            the last slice of the range might be shorter
        sample_id (int): the id of the sample this range belongs to
    """

    q_range: tuple[int, int]
    weight: float
    chunk_size: int
    sample_id: int

    @property
    def start(self) -> int:
        return self.q_range[0]

    @property
    def end(self) -> int:
        return self.q_range[1]

    @property
    def seqlen(self) -> int:
        return self.q_range[1] - self.q_range[0]


@dataclass(frozen=True)
class VariousChunkRanges:
    """A batch of input q_ranges as 1-D CPU tensors of the same length,
    the field-wise form of a list of ``VariousChunkRange``

    Args:
        starts (torch.Tensor): int64, the start of each token range
        ends (torch.Tensor): int64, the end of each token range
        weights (torch.Tensor): float64, the attn workload of each whole range
        chunk_sizes (torch.Tensor): int64, the atomic slice size of each range
        sample_ids (torch.Tensor): int64, the sample id of each range
    """

    starts: torch.Tensor
    ends: torch.Tensor
    weights: torch.Tensor
    chunk_sizes: torch.Tensor
    sample_ids: torch.Tensor

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            dtype = torch.float64 if f.name == "weights" else torch.int64
            value = torch.as_tensor(getattr(self, f.name), dtype=dtype, device="cpu")
            object.__setattr__(self, f.name, value.reshape(-1))
        n = self.starts.numel()
        if any(getattr(self, f.name).numel() != n for f in dataclasses.fields(self)):
            raise ValueError(
                "the fields of VariousChunkRanges should have the same length, got "
                + str(
                    {
                        f.name: getattr(self, f.name).numel()
                        for f in dataclasses.fields(self)
                    }
                )
            )

    def __len__(self) -> int:
        return self.starts.numel()

    @property
    def seqlens(self) -> torch.Tensor:
        return self.ends - self.starts

    @classmethod
    def from_ranges(
        cls,
        ranges: Sequence[VariousChunkRange],
        weights: Sequence[float] | None = None,
    ) -> "VariousChunkRanges":
        """``weights`` replaces the weights of the ranges if given"""
        ints = torch.tensor(
            [(r.start, r.end, r.chunk_size, r.sample_id) for r in ranges],
            dtype=torch.int64,
        ).reshape(-1, 4)
        if weights is None:
            weights = [float(r.weight) for r in ranges]
        return cls(
            starts=ints[:, 0],
            ends=ints[:, 1],
            weights=torch.tensor(weights, dtype=torch.float64),
            chunk_sizes=ints[:, 2],
            sample_ids=ints[:, 3],
        )

    def to_ranges(self) -> list[VariousChunkRange]:
        return [
            VariousChunkRange((start, end), weight, chunk_size, sample_id)
            for start, end, weight, chunk_size, sample_id in zip(
                self.starts.tolist(),
                self.ends.tolist(),
                self.weights.tolist(),
                self.chunk_sizes.tolist(),
                self.sample_ids.tolist(),
            )
        ]

    @classmethod
    def cat(cls, parts: Sequence["VariousChunkRanges"]) -> "VariousChunkRanges":
        return cls(
            **{
                f.name: torch.cat([getattr(p, f.name) for p in parts])
                for f in dataclasses.fields(cls)
            }
        )


@dataclass(frozen=True)
class VariousChunkSlice:
    """An atomic slice cut from one input range, which can not be split any more"""

    range_idx: int
    start: int
    end: int
    sample_id: int
    workload: float

    @property
    def seqlen(self) -> int:
        return self.end - self.start


@dataclass
class VariousChunkSolution:
    """The dispatch solution, where each list has length ``num_groups``

    Args:
        group_q_ranges (list[list[tuple[int, int]]]): the q_ranges of each group,
            sorted by start, with contiguous slices of the same sample merged
        group_sample_ids (list[list[int]]): the sample id of each range in ``group_q_ranges``
        group_seqlens (list[int]): the number of valid tokens of each group
        group_pad_sizes (list[int]): the number of padding tokens of each group
        padded_seqlen (int): the seqlen of every group after padding
        group_workloads (list[float]): the attn workload of each group
        capacity (int): the token capacity of each group
        num_overflow_slices (int): the number of slices placed beyond the capacity by fallback
        slice_starts, slice_ends, slice_sample_ids, slice_range_ids (torch.Tensor):
            int64, every atomic slice of the input, sorted by start
        slice_workloads (torch.Tensor): float64, the workload of every slice
        slice_groups (torch.Tensor): int64, the group every slice is assigned to
    """

    group_q_ranges: list[list[tuple[int, int]]]
    group_sample_ids: list[list[int]]
    group_seqlens: list[int]
    group_pad_sizes: list[int]
    padded_seqlen: int
    group_workloads: list[float]
    capacity: int
    num_overflow_slices: int
    slice_starts: torch.Tensor
    slice_ends: torch.Tensor
    slice_sample_ids: torch.Tensor
    slice_range_ids: torch.Tensor
    slice_workloads: torch.Tensor
    slice_groups: torch.Tensor

    @cached_property
    def group_slices(self) -> list[list[VariousChunkSlice]]:
        """The atomic slices of each group, sorted by start"""
        groups: list[list[VariousChunkSlice]] = [[] for _ in self.group_seqlens]
        for group, range_idx, start, end, sample_id, workload in zip(
            self.slice_groups.tolist(),
            self.slice_range_ids.tolist(),
            self.slice_starts.tolist(),
            self.slice_ends.tolist(),
            self.slice_sample_ids.tolist(),
            self.slice_workloads.tolist(),
        ):
            groups[group].append(
                VariousChunkSlice(range_idx, start, end, sample_id, workload)
            )
        return groups

    @property
    def max_workload(self) -> float:
        return max(self.group_workloads)

    @property
    def mean_workload(self) -> float:
        return sum(self.group_workloads) / len(self.group_workloads)

    @property
    def imbalance_ratio(self) -> float:
        """max / mean of the group workloads, 1.0 means perfectly balanced"""
        mean = self.mean_workload
        return self.max_workload / mean if mean > 0 else 1.0

    @property
    def workload_bubble_ratio(self) -> float:
        """1 - mean / max of the group workloads: the idle fraction of all groups
        while they wait for the busiest one, 0.0 means no bubble"""
        return _bubble_ratio(self.group_workloads)

    @property
    def pad_ratio(self) -> float:
        """The fraction of padding tokens in all padded groups"""
        total = self.padded_seqlen * len(self.group_seqlens)
        return sum(self.group_pad_sizes) / total if total > 0 else 0.0

    @cached_property
    def contiguous_workloads(self) -> list[float]:
        """The group workloads of the baseline that splits the valid tokens
        in order into ``num_groups`` contiguous parts of ``ceil(total / num_groups)``
        tokens, each slice going to the part of its first token"""
        num_groups = len(self.group_seqlens)
        seqlens = self.slice_ends - self.slice_starts
        total = int(seqlens.sum())
        positions = torch.cumsum(seqlens, 0) - seqlens
        groups = torch.clamp(
            positions // max(ceil_div(total, num_groups), 1), max=num_groups - 1
        )
        workloads = torch.zeros(num_groups, dtype=torch.float64)
        workloads.index_add_(0, groups, self.slice_workloads)
        return workloads.tolist()

    def summary(self, solve_ms: float | None = None) -> str:
        """One line of the balance of the solution, for logs"""
        mean = self.mean_workload
        scale = mean if mean > 0 else 1.0
        contiguous = self.contiguous_workloads

        def normed(workloads: list[float]) -> str:
            return "[" + ",".join(f"{w / scale:.3f}" for w in workloads) + "]"

        time_str = f" solve_ms={solve_ms:.2f}" if solve_ms is not None else ""
        return (
            f"[various-chunk-solver] groups={len(self.group_seqlens)} "
            f"tokens={sum(self.group_seqlens)} capacity={self.capacity} "
            f"padded_seqlen={self.padded_seqlen} "
            f"overflow_slices={self.num_overflow_slices}{time_str} | "
            f"workload bubble={self.workload_bubble_ratio:.2%} "
            f"imbalance={self.imbalance_ratio:.3f} "
            f"(contiguous bubble={_bubble_ratio(contiguous):.2%} "
            f"imbalance={max(contiguous) / mean if mean > 0 else 1.0:.3f}) | "
            f"pad bubble={self.pad_ratio:.2%} | "
            f"workload/mean={normed(self.group_workloads)} "
            f"contiguous/mean={normed(contiguous)} "
            f"seqlens={self.group_seqlens} pads={self.group_pad_sizes}"
        )


def _bubble_ratio(workloads: list[float]) -> float:
    peak = max(workloads)
    return 1.0 - sum(workloads) / (len(workloads) * peak) if peak > 0 else 0.0


def _round_up(x: int, align: int) -> int:
    return ceil_div(x, align) * align


def _validate_ranges(ranges: VariousChunkRanges) -> None:
    if len(ranges) == 0:
        raise ValueError("ranges should not be empty")

    def first(mask: torch.Tensor) -> int | None:
        idx = mask.nonzero()
        return int(idx[0]) if idx.numel() else None

    starts, ends = ranges.starts, ranges.ends
    if (i := first(ends <= starts)) is not None:
        raise ValueError(
            f"ranges[{i}] should be non-empty, got q_range=({int(starts[i])}, {int(ends[i])})"
        )
    if (i := first(ranges.chunk_sizes <= 0)) is not None:
        raise ValueError(
            f"ranges[{i}] should have positive chunk_size={int(ranges.chunk_sizes[i])}"
        )
    if (i := first(starts[1:] < ends[:-1])) is not None:
        raise ValueError(
            f"ranges should be sorted and non-overlapping, but ranges[{i + 1}] "
            f"starts at {int(starts[i + 1])} before the previous end {int(ends[i])}"
        )


def _validate_workloads(weights: torch.Tensor) -> None:
    bad = ((weights < 0) | weights.isnan()).nonzero()
    if bad.numel():
        i = int(bad[0])
        raise ValueError(
            f"the workload of ranges[{i}] should be >= 0, got {float(weights[i])}"
        )


@dataclass(frozen=True)
class _Slices:
    """Every atomic slice, sorted by start (1-D tensors)"""

    starts: torch.Tensor
    ends: torch.Tensor
    sample_ids: torch.Tensor
    range_ids: torch.Tensor
    workloads: torch.Tensor


def _make_slices(ranges: VariousChunkRanges) -> _Slices:
    """Cut each range into atomic slices by its own chunk_size,
    and distribute its workload to the slices proportionally to their seqlens
    """
    seqlens = ranges.seqlens
    counts = (seqlens + ranges.chunk_sizes - 1) // ranges.chunk_sizes
    range_ids = torch.arange(len(ranges)).repeat_interleave(counts)
    first = torch.cumsum(counts, 0) - counts
    offsets = torch.arange(range_ids.numel()) - first[range_ids]
    chunk_sizes = ranges.chunk_sizes[range_ids]
    starts = ranges.starts[range_ids] + offsets * chunk_sizes
    ends = torch.minimum(starts + chunk_sizes, ranges.ends[range_ids])
    # (workload * seqlen) / range seqlen, the rounding of the scalar expression
    workloads = (
        ranges.weights[range_ids]
        * (ends - starts).double()
        / seqlens[range_ids].double()
    )
    return _Slices(
        starts=starts,
        ends=ends,
        sample_ids=ranges.sample_ids[range_ids],
        range_ids=range_ids,
        workloads=workloads,
    )


def _pack_big_chunks(
    slices: _Slices, big_chunk_size: int
) -> list[tuple[int, int, bool]]:
    """Pack adjacent slices in order into big chunks ``(first, last + 1, oversized)``
    of slice indices, where a new big chunk is opened when the sample changes or
    the next slice does not fit into ``big_chunk_size``.
    A slice longer than ``big_chunk_size`` becomes an oversized big chunk on its own.

    Greedy over runs of slices with the same sample and seqlen: inside a run
    the chunk boundaries follow from the free room of the open chunk.
    """
    seqlens = slices.ends - slices.starts
    sample_ids = slices.sample_ids
    change = (seqlens[1:] != seqlens[:-1]) | (sample_ids[1:] != sample_ids[:-1])
    run_starts = [0, *(change.nonzero().flatten() + 1).tolist()]
    run_ends = [*run_starts[1:], seqlens.numel()]
    run_seqlens = seqlens[run_starts].tolist()
    run_samples = sample_ids[run_starts].tolist()

    big_chunks: list[tuple[int, int, bool]] = []
    open_start: int | None = None  # first slice of the open big chunk
    open_seqlen = 0
    open_sample = None
    for lo, hi, seqlen, sample_id in zip(
        run_starts, run_ends, run_seqlens, run_samples
    ):
        if open_start is not None and (
            seqlen > big_chunk_size or open_sample != sample_id
        ):
            big_chunks.append((open_start, lo, False))
            open_start = None
        if seqlen > big_chunk_size:
            big_chunks.extend((i, i + 1, True) for i in range(lo, hi))
            continue
        i = lo
        while i < hi:
            if open_start is None:
                open_start, open_seqlen, open_sample = i, 0, sample_id
            take = min((big_chunk_size - open_seqlen) // seqlen, hi - i)
            i += take
            open_seqlen += take * seqlen
            if i < hi:  # the next slice does not fit
                big_chunks.append((open_start, i, False))
                open_start = None
    if open_start is not None:
        big_chunks.append((open_start, seqlens.numel(), False))
    return big_chunks


class _GroupState:
    """The mutable state of all groups with a min-heap keyed by (workload, group_idx).

    Slices are placed as index ranges [lo, hi); a group's workload adds the
    slice workloads one by one, in slice order.
    """

    def __init__(
        self,
        num_groups: int,
        capacity: int,
        seqlen_cumsum: list[int],
        workloads: list[float],
    ):
        self.capacity = capacity
        self.seqlens = [0] * num_groups
        self.workloads = [0.0] * num_groups
        self.placed: list[tuple[int, int, int]] = []  # (group_idx, lo, hi)
        self.heap = [(0.0, g) for g in range(num_groups)]
        heapq.heapify(self.heap)
        self.num_overflow_slices = 0
        self._cumsum = seqlen_cumsum
        self._workloads = workloads

    def remaining(self, group_idx: int) -> int:
        return self.capacity - self.seqlens[group_idx]

    def place(self, group_idx: int, lo: int, hi: int) -> None:
        self.placed.append((group_idx, lo, hi))
        self.seqlens[group_idx] += self._cumsum[hi] - self._cumsum[lo]
        self.workloads[group_idx] = reduce(
            operator.add, self._workloads[lo:hi], self.workloads[group_idx]
        )

    def fit_end(self, group_idx: int, lo: int, hi: int) -> int:
        """End of the longest slice run from ``lo`` (up to ``hi``) the group fits"""
        limit = self._cumsum[lo] + self.remaining(group_idx)
        return bisect_right(self._cumsum, limit, lo, hi + 1) - 1

    def pop_min_fit(self, seqlen: int) -> tuple[int | None, list[tuple[float, int]]]:
        """Pop the group with the minimum workload whose remaining capacity fits ``seqlen``,
        returning it with the popped but unfit heap entries, which should be pushed back later
        """
        skipped: list[tuple[float, int]] = []
        while self.heap:
            entry = heapq.heappop(self.heap)
            if self.remaining(entry[1]) >= seqlen:
                return entry[1], skipped
            skipped.append(entry)
        return None, skipped

    def push(self, group_idx: int) -> None:
        heapq.heappush(self.heap, (self.workloads[group_idx], group_idx))

    def push_back(self, entries: list[tuple[float, int]]) -> None:
        for entry in entries:
            heapq.heappush(self.heap, entry)

    def place_overflow(self, i: int) -> None:
        """Place slice ``i`` to the group with the minimum seqlen beyond the capacity"""
        num_groups = len(self.seqlens)
        group_idx = min(
            range(num_groups), key=lambda g: (self.seqlens[g], self.workloads[g], g)
        )
        self.heap.remove((self.workloads[group_idx], group_idx))
        heapq.heapify(self.heap)
        self.place(group_idx, i, i + 1)
        self.push(group_idx)
        self.num_overflow_slices += 1


def _assign_whole(state: _GroupState, lo: int, hi: int, seqlen: int) -> None:
    """Assign the big chunk as a whole to the min-workload group that fits it"""
    group_idx, skipped = state.pop_min_fit(seqlen)
    state.push_back(skipped)
    if group_idx is None:
        for i in range(lo, hi):
            state.place_overflow(i)
        return

    state.place(group_idx, lo, hi)
    state.push(group_idx)


def _assign_by_slices(
    state: _GroupState, lo: int, hi: int, slice_seqlens: list[int]
) -> None:
    """Assign the slices of the big chunk in order to the min-workload group,
    until the group is full or the next slice does not fit,
    then continue with the remaining slices to the next min-workload group
    """
    i = lo
    while i < hi:
        group_idx, skipped = state.pop_min_fit(slice_seqlens[i])
        state.push_back(skipped)
        if group_idx is None:
            state.place_overflow(i)
            i += 1
            continue

        end = state.fit_end(group_idx, i, hi)
        state.place(group_idx, i, end)
        i = end
        state.push(group_idx)


def _group_ranges(
    slices: _Slices, slice_groups: torch.Tensor, num_groups: int
) -> tuple[list[list[tuple[int, int]]], list[list[int]]]:
    """The q_ranges of each group: its slices in start order, contiguous slices
    of the same sample merged"""
    order = torch.argsort(slice_groups, stable=True)
    groups = slice_groups[order]
    starts, ends = slices.starts[order], slices.ends[order]
    sample_ids = slices.sample_ids[order]
    new = torch.ones_like(groups, dtype=torch.bool)
    new[1:] = (
        (groups[1:] != groups[:-1])
        | (sample_ids[1:] != sample_ids[:-1])
        | (starts[1:] != ends[:-1])
    )
    firsts = new.nonzero().flatten()
    lasts = torch.cat((firsts[1:] - 1, torch.tensor([groups.numel() - 1])))
    group_q_ranges: list[list[tuple[int, int]]] = [[] for _ in range(num_groups)]
    group_sample_ids: list[list[int]] = [[] for _ in range(num_groups)]
    for group, start, end, sample_id in zip(
        groups[firsts].tolist(),
        starts[firsts].tolist(),
        ends[lasts].tolist(),
        sample_ids[firsts].tolist(),
    ):
        group_q_ranges[group].append((start, end))
        group_sample_ids[group].append(sample_id)
    return group_q_ranges, group_sample_ids


def solve_various_chunk_dispatch(
    ranges: list[VariousChunkRange] | VariousChunkRanges,
    num_groups: int,
    big_chunk_size: int = 512,
    workload_fn: Callable[[VariousChunkRange], float] | None = None,
    align: int | None = None,
    pad_align: int = 1,
) -> VariousChunkSolution:
    """Dispatch the q_ranges with various chunk sizes to ``num_groups`` groups,
    to balance the attn workload of each group under a token capacity constraint.

    Steps:
        1. cut each range into atomic slices by its chunk_size.
        2. pack adjacent slices of the same sample into big chunks of at most ``big_chunk_size``,
            where a slice longer than ``big_chunk_size`` becomes an oversized big chunk on its own.
        3. the token capacity of each group is
            ``round_up(ceil(total_seqlen / num_groups), align)``,
            and at least the seqlen of the longest oversized big chunk.
        4. the 1st wave assigns the oversized big chunks in descending order of seqlen,
            each as a whole to the min-workload group that fits it.
        5. the 2nd wave assigns the other big chunks in descending order of density (workload / seqlen),
            slice by slice to the min-workload group until it is full or the next slice does not fit,
            and the remaining slices go on to the next min-workload group.
        6. if no group fits a slice, it is placed to the group with the minimum seqlen beyond the capacity.

    Args:
        ranges (list[VariousChunkRange] | VariousChunkRanges): the sorted and non-overlapping
            q_ranges to dispatch
        num_groups (int): the number of groups, e.g. the inter cp size
        big_chunk_size (int): the maximum seqlen of a non-oversized big chunk
        workload_fn (Callable[[VariousChunkRange], float] | None): the attn cost function
            to estimate the workload of each range, if None, use ``range.weight`` instead;
            only for a list of ``VariousChunkRange``
        align (int | None): the alignment of the capacity,
            if None, use the maximum chunk_size capped by ``big_chunk_size``
        pad_align (int): the alignment of the padded seqlen of all groups

    Returns:
        VariousChunkSolution: the dispatch solution

    NOTE: with ``MAGI_ATTENTION_LOG_LEVEL=INFO`` every call logs a one-line balance
    summary of the solution (``VariousChunkSolution.summary``)
    """
    log_start = time.perf_counter() if logger.isEnabledFor(logging.INFO) else None
    if num_groups <= 0:
        raise ValueError(f"num_groups should be positive, got {num_groups=}")
    if big_chunk_size <= 0:
        raise ValueError(f"big_chunk_size should be positive, got {big_chunk_size=}")
    if align is not None and align <= 0:
        raise ValueError(f"align should be positive, got {align=}")
    if pad_align <= 0:
        raise ValueError(f"pad_align should be positive, got {pad_align=}")

    if isinstance(ranges, VariousChunkRanges):
        if workload_fn is not None:
            raise ValueError(
                "workload_fn applies to a list of VariousChunkRange, "
                "VariousChunkRanges carry their weights"
            )
        batch = ranges
        _validate_ranges(batch)
    else:
        batch = VariousChunkRanges.from_ranges(
            ranges, weights=[0.0] * len(ranges) if workload_fn is not None else None
        )
        _validate_ranges(batch)
        if workload_fn is not None:
            batch = dataclasses.replace(
                batch,
                weights=torch.tensor(
                    [float(workload_fn(r)) for r in ranges], dtype=torch.float64
                ),
            )
    _validate_workloads(batch.weights)

    # --------------      make big chunks      -------------- #

    slices = _make_slices(batch)
    slice_seqlens = (slices.ends - slices.starts).tolist()
    seqlen_cumsum = [0, *accumulate(slice_seqlens)]
    slice_workloads = slices.workloads.tolist()
    big_chunks = _pack_big_chunks(slices, big_chunk_size)
    oversized_chunks = []  # (-seqlen, chunk_id, lo, hi)
    normal_chunks = []  # (-density, chunk_id, lo, hi)
    for chunk_id, (lo, hi, oversized) in enumerate(big_chunks):
        seqlen = seqlen_cumsum[hi] - seqlen_cumsum[lo]
        if oversized:
            oversized_chunks.append((-seqlen, chunk_id, lo, hi))
        else:
            # builtin sum: the density must round as BigChunk.workload did
            density = sum(slice_workloads[lo:hi]) / seqlen
            normal_chunks.append((-density, chunk_id, lo, hi))

    # --------------      compute capacity      -------------- #

    if align is None:
        align = min(int(batch.chunk_sizes.max()), big_chunk_size)
    total_seqlen = int(batch.seqlens.sum())
    capacity = _round_up(ceil_div(total_seqlen, num_groups), align)
    if oversized_chunks:
        capacity = max(capacity, max(-c[0] for c in oversized_chunks))

    # --------------      assign in two waves      -------------- #

    state = _GroupState(num_groups, capacity, seqlen_cumsum, slice_workloads)

    oversized_chunks.sort(key=lambda c: (c[0], c[1]))
    for neg_seqlen, _, lo, hi in oversized_chunks:
        _assign_whole(state, lo, hi, -neg_seqlen)

    normal_chunks.sort(key=lambda c: (c[0], c[1]))
    for _, _, lo, hi in normal_chunks:
        _assign_by_slices(state, lo, hi, slice_seqlens)

    # --------------      make solution      -------------- #

    placed = torch.tensor(state.placed, dtype=torch.int64).reshape(-1, 3)
    counts = placed[:, 2] - placed[:, 1]
    first = torch.cumsum(counts, 0) - counts
    slice_idx = placed[:, 1].repeat_interleave(counts) + (
        torch.arange(int(counts.sum())) - first.repeat_interleave(counts)
    )
    slice_groups = torch.empty(len(slice_seqlens), dtype=torch.int64)
    slice_groups[slice_idx] = placed[:, 0].repeat_interleave(counts)
    group_q_ranges, group_sample_ids = _group_ranges(slices, slice_groups, num_groups)

    padded_seqlen = _round_up(max(state.seqlens), pad_align)

    solution = VariousChunkSolution(
        group_q_ranges=group_q_ranges,
        group_sample_ids=group_sample_ids,
        group_seqlens=list(state.seqlens),
        group_pad_sizes=[padded_seqlen - seqlen for seqlen in state.seqlens],
        padded_seqlen=padded_seqlen,
        group_workloads=list(state.workloads),
        capacity=capacity,
        num_overflow_slices=state.num_overflow_slices,
        slice_starts=slices.starts,
        slice_ends=slices.ends,
        slice_sample_ids=slices.sample_ids,
        slice_range_ids=slices.range_ids,
        slice_workloads=slices.workloads,
        slice_groups=slice_groups,
    )
    if log_start is not None:
        solve_ms = (time.perf_counter() - log_start) * 1e3
        logger.info(solution.summary(solve_ms=solve_ms))
    return solution
