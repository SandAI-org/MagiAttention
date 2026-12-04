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

"""CPU unit tests for the native hierarchical dispatch solver."""

from __future__ import annotations

from dataclasses import replace

import pytest

from magi_attention.common import AttnRange
from magi_attention.meta.solver.dispatch_solver import (
    DispatchData,
    DispatchJob,
    DispatchSolver,
    HierarchicalCostConfig,
    HierarchicalDispatchAlg,
    SampleIDAffinity,
)
from magi_attention.meta.solver.hierarchical import (
    HierarchicalDispatchData,
    JobAttentionSpec,
    solve_from_cu_seqlens,
    solve_from_qk_ranges,
    solve_hierarchical,
)
from magi_attention.meta.solver.hierarchical_native import (
    dependency_pieces,
    load_native,
)


def _packed_causal_data(
    lengths: tuple[int, ...] = (8, 8, 8, 8),
    chunk: int = 4,
    ranks: int = 4,
) -> HierarchicalDispatchData:
    sequence: list[int] = []
    for sample, length in enumerate(lengths):
        sequence.extend([sample] * length)
    jobs: list[DispatchJob] = []
    specs: list[JobAttentionSpec] = []
    for start in range(0, len(sequence), chunk):
        end = min(start + chunk, len(sequence))
        pairs = [
            (q, k)
            for q in range(start, end)
            for k in range(q + 1)
            if sequence[q] == sequence[k]
        ]
        required = sorted({k for _, k in pairs})
        ranges: list[AttnRange] = []
        for token in required:
            if ranges and ranges[-1].end == token:
                ranges[-1] = AttnRange(ranges[-1].start, token + 1)
            else:
                ranges.append(AttnRange(token, token + 1))
        jobs.append(
            DispatchJob(
                len(jobs),
                len(pairs),
                SampleIDAffinity.from_list(sequence[start:end]),
            )
        )
        specs.append(JobAttentionSpec((AttnRange(start, end),), tuple(ranges)))
    return HierarchicalDispatchData(
        jobs=jobs,
        num_buckets=ranks,
        job_attention_specs=tuple(specs),
    )


def _eval_rail_comm_tokens(
    data: HierarchicalDispatchData,
    partitions: list[list[int]],
    domain_size: int,
) -> tuple[int, int]:
    """Return (max_rail_tx, max_rail_rx) across nodes in tokens."""
    ranks = len(partitions)
    num_nodes = ranks // domain_size
    if num_nodes <= 1:
        return 0, 0
    owner_rank = {}
    for r, part in enumerate(partitions):
        for j in part:
            owner_rank[j] = r

    # Track per-(node, lane) remote tx/rx deduplicated by remote node.
    rail_tx = [[0] * domain_size for _ in range(num_nodes)]
    rail_rx = [[0] * domain_size for _ in range(num_nodes)]
    for owner, consumers_mask, length in dependency_pieces(data):
        src_rank = owner_rank[owner]
        src_node, src_lane = divmod(src_rank, domain_size)
        dst_nodes = set()
        mask = consumers_mask
        while mask:
            lsb = mask & -mask
            consumer = lsb.bit_length() - 1
            dst_node = owner_rank[consumer] // domain_size
            if dst_node != src_node:
                dst_nodes.add(dst_node)
            mask ^= lsb
        for dst_node in dst_nodes:
            rail_tx[src_node][src_lane] += length
            rail_rx[dst_node][src_lane] += length

    max_tx = max(val for row in rail_tx for val in row)
    max_rx = max(val for row in rail_rx for val in row)
    return max_tx, max_rx


def test_native_abi_is_v3():
    lib = load_native()
    assert lib.ma_hierarchical_abi() == 3


@pytest.mark.parametrize(
    "n,ranks,domain",
    [
        (4, 4, 2),
        (5, 4, 2),
        (7, 4, 2),
        (9, 8, 4),
        (15, 8, 4),
        (17, 8, 2),
        (65, 64, 8),
        (127, 64, 8),
        (131, 64, 8),
    ],
)
@pytest.mark.parametrize("with_affinity", [False, True])
@pytest.mark.parametrize("repair_steps", [0, 16])
def test_non_divisible_job_counts_balanced_within_one(
    n: int,
    ranks: int,
    domain: int,
    with_affinity: bool,
    repair_steps: int,
):
    chunk = 4
    jobs: list[DispatchJob] = []
    specs: list[JobAttentionSpec] = []
    for j in range(n):
        aff = SampleIDAffinity.from_list([j // 5]) if with_affinity else None
        jobs.append(DispatchJob(j, (j * 7 + 3) % 29 + 1, aff))
        req = (AttnRange(max(0, (j - 3) * chunk), (j + 1) * chunk),)
        specs.append(JobAttentionSpec((AttnRange(j * chunk, (j + 1) * chunk),), req))
    data = HierarchicalDispatchData(
        jobs=jobs,
        num_buckets=ranks,
        job_attention_specs=tuple(specs),
    )
    alg = HierarchicalDispatchAlg(
        domain_size=domain,
        repair_threshold=1.0,
        max_refinement_steps=repair_steps,
    )
    sol = DispatchSolver(alg).solve(data)
    parts = sol.bucket_partitions
    assert len(parts) == ranks
    assert sorted(j for part in parts for j in part) == list(range(n))
    assert all(part == sorted(part) for part in parts)
    lengths = [len(part) for part in parts]
    assert min(lengths) >= 1
    assert max(lengths) - min(lengths) <= 1
    assert sum(length == n // ranks + 1 for length in lengths) == n % ranks
    assert sum(length == n // ranks for length in lengths) == ranks - (n % ranks)
    num_domains = ranks // domain
    domain_counts = [
        sum(lengths[d * domain : (d + 1) * domain]) for d in range(num_domains)
    ]
    assert max(domain_counts) - min(domain_counts) <= 1
    expected_loads = [sum(jobs[j].workload for j in part) for part in parts]
    assert sol.minimax_workload == max(expected_loads)
    assert DispatchSolver(alg).solve(data) == sol


def test_uneven_token_sizes_supported():
    # Last chunk has fewer actual tokens (equal_tokens=False compatibility).
    data = _packed_causal_data((10, 17), chunk=4, ranks=4)
    alg = HierarchicalDispatchAlg(domain_size=2)
    sol = solve_hierarchical(data, alg)
    parts = sol.bucket_partitions
    assert sorted(j for part in parts for j in part) == list(range(len(data.jobs)))
    lengths = [len(part) for part in parts]
    assert min(lengths) >= 1
    assert max(lengths) - min(lengths) <= 1


def test_rejects_fewer_jobs_than_ranks_or_missing_geometry():
    data = _packed_causal_data((8, 8), chunk=4, ranks=4)
    alg = HierarchicalDispatchAlg(domain_size=2)
    with pytest.raises(TypeError, match="HierarchicalDispatchData"):
        solve_hierarchical(DispatchData(data.jobs, 4), alg)
    with pytest.raises(ValueError, match="at least num_buckets"):
        solve_hierarchical(
            replace(
                data,
                jobs=data.jobs[:3],
                job_attention_specs=data.job_attention_specs[:3],
            ),
            alg,
        )


def test_online_peeling_compute_refine_and_a3_guard():
    # Rank with workload=1000 is unbreakable; online peeling freezes it and
    # balances the remaining ranks (splitting the two 100-weight jobs).
    workloads = [1000, 10, 100, 100, 10, 10, 10, 10]
    affinities = [SampleIDAffinity.from_list([i // 2]) for i in range(len(workloads))]
    jobs = [DispatchJob(i, w, a) for i, (w, a) in enumerate(zip(workloads, affinities))]
    specs = tuple(
        JobAttentionSpec(
            (AttnRange(i * 4, (i + 1) * 4),),
            (AttnRange(i * 4, (i + 1) * 4),),
        )
        for i in range(8)
    )
    data = HierarchicalDispatchData(
        jobs=jobs,
        num_buckets=4,
        job_attention_specs=specs,
    )
    sol_base = solve_hierarchical(
        data, HierarchicalDispatchAlg(domain_size=2, max_refinement_steps=0)
    )
    sol_rep = solve_hierarchical(
        data,
        HierarchicalDispatchAlg(
            domain_size=2, repair_threshold=1.04, max_refinement_steps=32
        ),
    )
    base_loads = sorted(
        sum(workloads[j] for j in part) for part in sol_base.bucket_partitions
    )
    rep_loads = sorted(
        sum(workloads[j] for j in part) for part in sol_rep.bucket_partitions
    )
    assert rep_loads[-1] == 1010
    assert max(rep_loads[:-1]) <= 110
    assert max(rep_loads[:-1]) <= max(base_loads[:-1])


def test_rail_repair_reduces_or_preserves_cross_node_rail_peak():
    # Multi-node packed causal workload where cross-node KV sharing triggers
    # same-rail congestion repair (OPT-S1) independently of compute repair.
    data = _packed_causal_data((64, 64), chunk=4, ranks=8)
    alg_no_repair = HierarchicalDispatchAlg(
        domain_size=4,
        cost_model=HierarchicalCostConfig(),
        max_refinement_steps=0,
    )
    alg_repair = HierarchicalDispatchAlg(
        domain_size=4,
        cost_model=HierarchicalCostConfig(),
        max_refinement_steps=32,
        repair_threshold=1.04,
    )
    sol_no = solve_hierarchical(data, alg_no_repair)
    sol_rep = solve_hierarchical(data, alg_repair)
    tx_no, rx_no = _eval_rail_comm_tokens(data, sol_no.bucket_partitions, 4)
    tx_rep, rx_rep = _eval_rail_comm_tokens(data, sol_rep.bucket_partitions, 4)
    assert max(tx_rep, rx_rep) <= max(tx_no, rx_no)


def test_direct_c11_entrypoints_match_python_pipeline():
    lengths = (12, 20, 32)
    chunk = 4
    ranks = 4
    domain = 2
    alg = HierarchicalDispatchAlg(
        domain_size=domain,
        repair_threshold=1.04,
        max_refinement_steps=32,
    )
    cu_seqlens = [0, 12, 32, 64]
    q_ranges = [(0, 12), (12, 32), (32, 64)]
    k_ranges = [(0, 12), (12, 32), (32, 64)]
    mask_types = [1, 1, 1]

    sol_ref = solve_hierarchical(
        _packed_causal_data(lengths, chunk=chunk, ranks=ranks), alg
    )
    sol_cu = solve_from_cu_seqlens(cu_seqlens, chunk, ranks, alg)
    sol_qk = solve_from_qk_ranges(
        q_ranges, k_ranges, chunk, ranks, alg, mask_types=mask_types
    )
    assert sol_cu == sol_ref
    assert sol_qk == sol_ref

    # Non-divisible chunk count via direct C11 entrypoints (n=15, ranks=4).
    cu_nondiv = [0, 16, 40, 60]
    sol_nondiv = solve_from_cu_seqlens(cu_nondiv, chunk, ranks, alg)
    lengths_nondiv = [len(p) for p in sol_nondiv.bucket_partitions]
    assert sorted(j for p in sol_nondiv.bucket_partitions for j in p) == list(range(15))
    assert max(lengths_nondiv) - min(lengths_nondiv) <= 1

    # Explicit total_tokens padding (trailing zero-workload chunks).
    sol_pad = solve_from_cu_seqlens(cu_seqlens, chunk, ranks, alg, total_tokens=72)
    assert sorted(j for p in sol_pad.bucket_partitions for j in p) == list(range(18))
    assert (
        max(len(p) for p in sol_pad.bucket_partitions)
        - min(len(p) for p in sol_pad.bucket_partitions)
        <= 1
    )

    # Full-attention mask_type=0 through solve_from_qk_ranges.
    sol_full = solve_from_qk_ranges(
        q_ranges, k_ranges, chunk, ranks, alg, mask_types=[0, 0, 0]
    )
    assert sorted(j for p in sol_full.bucket_partitions for j in p) == list(range(16))
    assert sol_full.minimax_workload > sol_qk.minimax_workload


def test_solve_from_qk_ranges_bottom_right_causal_alignment_and_for_cp_size():
    # MagiAttention uses bottom-right alignment for CAUSAL:
    # Q=[2, 4), K=[0, 4) -> q=2 sees [0, 3) (3 elems), q=3 sees [0, 4) (4 elems) => total 7.
    alg_single = HierarchicalDispatchAlg(domain_size=1, max_refinement_steps=0)
    sol_br = solve_from_qk_ranges(
        [(2, 4)], [(0, 4)], chunk_size=2, num_buckets=1, alg=alg_single, mask_types=[1]
    )
    assert sol_br.minimax_workload == 7

    # Also verify qlen > klen bottom-right alignment:
    # Q=[0, 4), K=[0, 2) -> q=0,1 see 0 elems; q=2 sees 1; q=3 sees 2 => total 3.
    sol_short_k = solve_from_qk_ranges(
        [(0, 4)], [(0, 2)], chunk_size=2, num_buckets=1, alg=alg_single, mask_types=[1]
    )
    assert sol_short_k.minimax_workload == 3

    # Verify alg.for_cp_size(num_buckets) is respected when domain_size is None.
    class _DeferredDomainAlg:
        domain_size = None
        cost_model = alg_single.cost_model
        max_refinement_steps = 0
        repair_threshold = 1.04

        def for_cp_size(self, cp_size: int) -> HierarchicalDispatchAlg:
            return HierarchicalDispatchAlg(
                domain_size=min(2, cp_size),
                max_refinement_steps=0,
            )

    deferred = _DeferredDomainAlg()
    sol_cu = solve_from_cu_seqlens([0, 8, 16], 4, 4, deferred)  # type: ignore[arg-type]
    sol_qk = solve_from_qk_ranges(
        [(0, 8), (8, 16)], [(0, 8), (8, 16)], 4, 4, deferred  # type: ignore[arg-type]
    )
    assert sol_cu == sol_qk
    assert sorted(j for p in sol_cu.bucket_partitions for j in p) == list(range(4))
