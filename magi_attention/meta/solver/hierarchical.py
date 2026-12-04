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

"""Input validation and affinity preparation for the C hierarchical solver.

C validates builtin workloads and prepares affinity groups when sums remain exact.
Other numeric workloads retain Python's grouping arithmetic and ordering.
All placement, scoring and repair run in C with native balanced chunk counts
(differing by at most 1 across ranks and domains).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, cast

from magi_attention.common import AttnRange

from .dispatch_solver import (
    DispatchData,
    DispatchSolution,
    HierarchicalDispatchAlg,
    SampleIDAffinity,
)
from .hierarchical_native import dependency_buffer, solve_prepared

if TYPE_CHECKING:
    from magi_attention.meta.container import AttnBucket


def _is_finite_nonnegative(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value) and cast(float, value) >= 0
    except (OverflowError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class JobAttentionSpec:
    """Actual Q/K/V ownership and required KV intervals, in global token coordinates."""

    token_ranges: tuple[AttnRange, ...]
    required_kv_ranges: tuple[AttnRange, ...]

    def __post_init__(self) -> None:
        if (
            not self.token_ranges
            or sum(r.end - r.start for r in self.token_ranges) <= 0
        ):
            raise ValueError("each real job must own a positive number of tokens")
        for ranges in (self.token_ranges, self.required_kv_ranges):
            previous_end = 0
            for r in ranges:
                if r.start < previous_end or r.end < r.start:
                    raise ValueError(
                        "attention ranges must be nonnegative, sorted and non-overlapping"
                    )
                previous_end = r.end


@dataclass(kw_only=True)
class HierarchicalDispatchData(DispatchData):
    job_attention_specs: tuple[JobAttentionSpec, ...]

    def __post_init__(self) -> None:
        if len(self.job_attention_specs) != len(self.jobs):
            raise ValueError("job_attention_specs must contain one entry per real job")


def with_attention_geometry(
    data: DispatchData,
    bucket: AttnBucket,
    chunk_size: int,
    chunk_actual_sizes: list[int] | None = None,
) -> HierarchicalDispatchData:
    """Keep Magi's exact attention areas; merge KV dependencies without double counting."""
    specs: list[JobAttentionSpec] = []
    for j, chunk in enumerate(bucket.q_chunks):
        begin = j * chunk_size
        size = chunk_size if chunk_actual_sizes is None else chunk_actual_sizes[j]
        merged: list[tuple[int, int]] = []
        intervals = sorted((r.start, r.end) for r in chunk.k_ranges if r.start < r.end)
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        specs.append(
            JobAttentionSpec(
                (AttnRange(begin, begin + size),),
                tuple(AttnRange(start, end) for start, end in merged),
            )
        )
    return HierarchicalDispatchData(
        jobs=data.jobs,
        num_buckets=data.num_buckets,
        sample_areas=data.sample_areas,
        job_attention_specs=tuple(specs),
    )


def _resolve_alg_for_cp_size(
    alg: HierarchicalDispatchAlg, num_buckets: int
) -> HierarchicalDispatchAlg:
    resolver = getattr(alg, "for_cp_size", None)
    if callable(resolver):
        return cast(HierarchicalDispatchAlg, resolver(num_buckets))
    return alg


def solve_hierarchical(
    data: DispatchData, alg: HierarchicalDispatchAlg
) -> DispatchSolution:
    """Place capacity-limited shards using Magi workloads and actual token ranges."""
    if not isinstance(data, HierarchicalDispatchData):
        raise TypeError(
            "HierarchicalDispatchAlg requires HierarchicalDispatchData with attention ranges"
        )
    n, ranks = len(data.jobs), data.num_buckets
    if type(ranks) is not int or ranks < 1:
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    alg = _resolve_alg_for_cp_size(alg, ranks)
    if (
        type(alg.domain_size) is not int
        or alg.domain_size < 1
        or ranks % alg.domain_size
    ):
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    if n < ranks:
        raise ValueError("job count must be at least num_buckets")
    from .hierarchical_native import load_native

    load_native()
    from . import _hierarchical

    workloads = _hierarchical.prepare_workloads(data.jobs)
    if workloads is None:
        workloads = []
        for index, job in enumerate(data.jobs):
            work: Any = job.workload
            if not _is_finite_nonnegative(work):
                raise ValueError("workloads must be finite and non-negative")
            if job.job_id != index:
                raise ValueError("job_id must match the global job index")
            workloads.append(int(work) if isinstance(work, Integral) else work)
    if not math.isfinite(sum(workloads)):
        raise ValueError("total workload must be finite")
    prepared = _hierarchical.prepare_groups(
        data.jobs, workloads, SampleIDAffinity, defaultdict
    )
    ordered_groups: list[list[int]] | tuple[bytes, bytes]
    group_supply_order: list[int] | bytes
    if prepared is not None:
        ordered_groups, group_supply_order = prepared
    else:
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        supply_groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for index, job in enumerate(data.jobs):
            if job.affinity is not None and not isinstance(
                job.affinity, SampleIDAffinity
            ):
                raise TypeError("hierarchical groups require SampleIDAffinity or None")
            labels = job.affinity.sample_id_cnt_dict if job.affinity is not None else {}
            if len(labels) == 1:
                key = ("sample", next(iter(labels)))
                groups[key].append(index)
                supply_groups[key].append(index)
            elif labels:
                for label in labels:
                    groups[("sample", label)].append(index)
                primary = max(labels, key=labels.__getitem__)
                supply_groups[("sample", primary)].append(index)
            else:
                key = ("job", index)
                groups[key].append(index)
                supply_groups[key].append(index)
        # Stable sorts preserve the group-key tie-break without temporary key tuples.
        placement_keys = sorted(groups)
        placement_keys.sort(key=lambda key: -sum(workloads[j] for j in groups[key]))
        ordered_groups = [groups[key] for key in placement_keys]
        # Supply is ordered by mean workload per slot; capacity counts slots, not tokens.
        # A shared chunk has one primary supply group, but retains all placement labels.
        supply_keys = sorted(supply_groups)
        supply_keys.sort(
            key=lambda key: (
                sum(workloads[j] for j in supply_groups[key]) / len(supply_groups[key])
            )
        )
        group_supply_order = [
            job
            for key in supply_keys
            for job in sorted(supply_groups[key], key=workloads.__getitem__)
        ]
    pieces = dependency_buffer(data, equal_tokens=False)
    try:
        partitions, _ = solve_prepared(
            workloads, pieces, ordered_groups, group_supply_order, ranks, alg
        )
    finally:
        pieces.close()
    bucket_workloads = [sum(map(workloads.__getitem__, part)) for part in partitions]
    return DispatchSolution(
        minimax_workload=max(bucket_workloads),
        bucket_partitions=partitions,
    )


def solve_from_cu_seqlens(
    cu_seqlens: Sequence[int],
    chunk_size: int,
    num_buckets: int,
    alg: HierarchicalDispatchAlg,
    *,
    total_tokens: int | None = None,
) -> DispatchSolution:
    """Direct C11 packed-causal entry point avoiding per-chunk Python object creation."""
    if type(num_buckets) is not int or num_buckets < 1:
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    alg = _resolve_alg_for_cp_size(alg, num_buckets)
    if (
        type(alg.domain_size) is not int
        or alg.domain_size < 1
        or num_buckets % alg.domain_size
    ):
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if total_tokens is not None and (type(total_tokens) is not int or total_tokens < 1):
        raise ValueError("total_tokens must be a positive integer")

    from .hierarchical_native import load_native

    load_native()
    from . import _hierarchical

    intra = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.intra_domain_bandwidth_gbps * 1e9
    )
    cross = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.cross_domain_bandwidth_gbps * 1e9
    )
    if total_tokens is None:
        minimax, partitions, _ = _hierarchical.solve_causal_from_boundaries(
            cu_seqlens,
            chunk_size,
            num_buckets,
            alg.domain_size,
            alg.max_refinement_steps,
            alg.repair_threshold,
            intra,
            cross,
        )
    else:
        minimax, partitions, _ = _hierarchical.solve_causal_from_boundaries(
            cu_seqlens,
            chunk_size,
            num_buckets,
            alg.domain_size,
            alg.max_refinement_steps,
            alg.repair_threshold,
            intra,
            cross,
            total_tokens,
        )
    return DispatchSolution(
        minimax_workload=minimax,
        bucket_partitions=partitions,
    )


def solve_from_qk_ranges(
    q_ranges: Sequence[tuple[int, int]],
    k_ranges: Sequence[tuple[int, int]],
    chunk_size: int,
    num_buckets: int,
    alg: HierarchicalDispatchAlg,
    *,
    mask_types: Sequence[int] | None = None,
    total_tokens: int | None = None,
) -> DispatchSolution:
    """Direct C11 general self-attention entry point from (q_ranges, k_ranges, mask_types)."""
    if type(num_buckets) is not int or num_buckets < 1:
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    alg = _resolve_alg_for_cp_size(alg, num_buckets)
    if (
        type(alg.domain_size) is not int
        or alg.domain_size < 1
        or num_buckets % alg.domain_size
    ):
        raise ValueError("num_buckets must be a positive multiple of domain_size")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if total_tokens is not None and (type(total_tokens) is not int or total_tokens < 1):
        raise ValueError("total_tokens must be a positive integer")

    from .hierarchical_native import load_native

    load_native()
    from . import _hierarchical

    intra = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.intra_domain_bandwidth_gbps * 1e9
    )
    cross = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.cross_domain_bandwidth_gbps * 1e9
    )
    if total_tokens is None:
        minimax, partitions, _ = _hierarchical.solve_self_attn_from_qk_ranges(
            q_ranges,
            k_ranges,
            chunk_size,
            num_buckets,
            alg.domain_size,
            alg.max_refinement_steps,
            alg.repair_threshold,
            intra,
            cross,
            mask_types,
        )
    else:
        minimax, partitions, _ = _hierarchical.solve_self_attn_from_qk_ranges(
            q_ranges,
            k_ranges,
            chunk_size,
            num_buckets,
            alg.domain_size,
            alg.max_refinement_steps,
            alg.repair_threshold,
            intra,
            cross,
            mask_types,
            total_tokens,
        )
    return DispatchSolution(
        minimax_workload=minimax,
        bucket_partitions=partitions,
    )
