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

"""Stress zero-CTA with deterministic synthetic two-rank routes.

Run with an NCCL RMA build and the ProcessGroupNCCL backend::

    TORCH_DIST_USE_NCCL2=0 torchrun --standalone --nproc_per_node=2 \
        extensions/tests/test_msa_zero_cta_route_stress.py
"""

from __future__ import annotations

import os
from random import Random
from types import SimpleNamespace

import torch
import torch.distributed as dist
from magi_attn_extensions.MSA.comm import (
    init_msa_index_k_group_collective_arg,
    init_msa_kv_group_collective_arg,
    launch_group_cast_required_k,
    launch_group_reduce_required_dk,
    wait_group_cast_required_k,
    wait_group_reduce_required_dk,
)
from magi_attn_extensions.MSA.types import MsaCommMeta, MsaKernelBackend

from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
    clear_zero_cta_cpp_state,
)
from magi_attention.meta.collection.comm_meta import GroupCollectiveArg

def make_synthetic_routes():
    rng = Random(2026)
    routes = {0: [], 1: []}
    for rows, segments in ((3072, 7), (4096, 11), (5120, 13)):
        inputs = []
        destinations = []
        for rank in range(2):
            cuts = [0, *sorted(rng.sample(range(1, rows), segments - 1)), rows]
            inputs.append([b - a for a, b in zip(cuts, cuts[1:])])
            patterns = ([rank], [1 - rank], [rank, 1 - rank], [1 - rank, rank])
            destinations.append([patterns[i % 4] for i in range(segments)])

        for rank in range(2):
            # Repartition each incoming peer stream independently of its send
            # boundaries. Shuffling source order exercises interleaved reads.
            received = []
            for source in range(2):
                count = sum(
                    size
                    for size, peers in zip(inputs[source], destinations[source])
                    if rank in peers
                )
                cuts = [0, *sorted(rng.sample(range(1, count), segments - 1)), count]
                received.extend((b - a, source) for a, b in zip(cuts, cuts[1:]))
            rng.shuffle(received)
            sizes, sources = zip(*received)
            routes[rank].append(
                (inputs[rank], list(sizes), destinations[rank], list(sources))
            )
    return routes


ROUTES = make_synthetic_routes()

MAX_TOKENS_PER_PEER = max(
    sum(
        split_size
        for split_size, destinations in zip(input_splits, destination_lists)
        if peer in destinations
    )
    for routes_this_rank in ROUTES.values()
    for input_splits, _, destination_lists, _ in routes_this_rank
    for peer in range(2)
)


def make_runtime(
    rank: int,
    route_spec: tuple,
    group: dist.ProcessGroup,
    kernel_backend: MsaKernelBackend,
):
    input_splits, output_splits, destinations, sources = route_spec
    route = GroupCollectiveArg(
        input_split_size_list=input_splits,
        output_split_size_list=output_splits,
        dst_indices_list=destinations,
        src_index_list=sources,
        rank=rank,
        world_size=2,
        group=group,
    )
    comm_meta = MsaCommMeta(
        cp_size=2,
        local_q_tokens=sum(input_splits),
        calc_kv_tokens=sum(output_splits),
        max_total_seq_len=MAX_TOKENS_PER_PEER * 2,
        group_collective_arg=route,
    )
    calc_meta = SimpleNamespace(
        kernel_backend=kernel_backend,
        high_precision_reduce=False,
    )
    index_k_collective_arg = init_msa_index_k_group_collective_arg(
        comm_meta,
        calc_meta,
        runtime_slot=0,
    )
    kv_collective_arg = init_msa_kv_group_collective_arg(
        comm_meta,
        calc_meta,
        index_k_collective_arg,
        runtime_slot=0,
    )
    assert index_k_collective_arg is not None
    assert kv_collective_arg is not None
    return comm_meta, index_k_collective_arg, kv_collective_arg


def launch_cast(
    rank: int,
    route_index: int,
    cols: int,
    runtime,
    group: dist.ProcessGroup,
):
    comm_meta, index_k_collective_arg, kv_collective_arg = runtime
    collective_arg = index_k_collective_arg if cols == 128 else kv_collective_arg
    packed_times = 2 if cols == 512 else 1
    rows = comm_meta.local_q_tokens
    payload_shape = (4, 128) if cols == 512 else (1, cols)
    local = torch.empty((rows, *payload_shape), dtype=torch.bfloat16, device="cuda")
    row_offset = 0
    for split_index, split_size in enumerate(ROUTES[rank][route_index][0]):
        value = float(rank * 32 + route_index * 16 + split_index)
        local[row_offset : row_offset + split_size].fill_(value)
        row_offset += split_size
    if packed_times == 2:
        local = torch.cat((local, local + 8), dim=0)
    work = launch_group_cast_required_k(
        local,
        comm_meta,
        collective_arg,
        group,
        packed_times=packed_times,
    )
    return work


def expected_cast(rank: int, route_index: int, cols: int) -> torch.Tensor:
    """Construct the exact packed result from both ranks' routes."""
    output_splits = ROUTES[rank][route_index][1]
    sources = ROUTES[rank][route_index][3]
    packed_by_source: dict[int, list[tuple[int, float]]] = {}
    for source in (0, 1):
        input_splits, _, destinations, _ = ROUTES[source][route_index]
        packed_by_source[source] = [
            (
                split_size,
                float(source * 32 + route_index * 16 + split_index),
            )
            for split_index, (split_size, split_destinations) in enumerate(
                zip(input_splits, destinations)
            )
            if rank in split_destinations
        ]

    payload_shape = (4, 128) if cols == 512 else (1, cols)
    expected = torch.empty(
        (sum(output_splits), *payload_shape), dtype=torch.bfloat16, device="cuda"
    )
    packed_position: dict[int, list[int]] = {0: [0, 0], 1: [0, 0]}
    output_offset = 0
    for output_size, source in zip(output_splits, sources):
        remaining = output_size
        while remaining:
            segment_index, segment_offset = packed_position[source]
            segment_size, value = packed_by_source[source][segment_index]
            take = min(remaining, segment_size - segment_offset)
            expected[output_offset : output_offset + take].fill_(value)
            output_offset += take
            remaining -= take
            segment_offset += take
            if segment_offset == segment_size:
                segment_index += 1
                segment_offset = 0
            packed_position[source] = [segment_index, segment_offset]
    return torch.cat((expected, expected + 8), dim=0) if cols == 512 else expected


def launch_reduce(
    rank: int,
    cols: int,
    runtime,
    group: dist.ProcessGroup,
):
    comm_meta, index_k_collective_arg, kv_collective_arg = runtime
    collective_arg = index_k_collective_arg if cols == 128 else kv_collective_arg
    packed_times = 2 if cols == 512 else 1
    payload_shape = (4, 128) if cols == 512 else (1, cols)
    required_dk = torch.full(
        (comm_meta.calc_kv_tokens, *payload_shape),
        float(rank + 1),
        dtype=torch.bfloat16,
        device="cuda",
    )
    if packed_times == 2:
        required_dk = torch.cat((required_dk, required_dk * 2), dim=0)
    return launch_group_reduce_required_dk(
        required_dk,
        comm_meta,
        collective_arg,
        group,
        packed_times=packed_times,
    )


def expected_reduce(rank: int, route_index: int, cols: int) -> torch.Tensor:
    input_splits, _, destinations, _ = ROUTES[rank][route_index]
    payload_shape = (4, 128) if cols == 512 else (1, cols)
    expected = torch.empty(
        (sum(input_splits), *payload_shape), dtype=torch.bfloat16, device="cuda"
    )
    output_offset = 0
    for output_size, consumers in zip(input_splits, destinations):
        value = float(sum(consumer + 1 for consumer in consumers))
        expected[output_offset : output_offset + output_size].fill_(value)
        output_offset += output_size
    return torch.cat((expected, expected * 2), dim=0) if cols == 512 else expected


def main() -> None:
    os.environ["MAGI_ATTENTION_ZERO_CTA_COMM"] = "1"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size not in (2, 8):
        raise ValueError("synthetic-route stress requires 2 or 8 ranks")
    if world_size == 2:
        options = dist.ProcessGroupNCCL.Options()
        options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        dist.init_process_group("nccl", pg_options=options)
        group = dist.group.WORLD
    else:
        dist.init_process_group("nccl")
        groups = []
        for first_rank in range(0, world_size, 2):
            options = dist.ProcessGroupNCCL.Options()
            options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
            groups.append(
                dist.new_group(
                    ranks=[first_rank, first_rank + 1],
                    backend="nccl",
                    pg_options=options,
                )
            )
        group = groups[dist.get_rank() // 2]
    rank = dist.get_rank(group)
    kernel_backend = MsaKernelBackend(
        os.environ.get("MSA_ZERO_CTA_STRESS_BACKEND", MsaKernelBackend.MSAV2.value)
    )
    kv_cols = 512 if kernel_backend is MsaKernelBackend.MSAV1 else 256

    runtimes = [
        make_runtime(rank, route, group, kernel_backend) for route in ROUTES[rank]
    ]
    index_runtime_ids = {index_arg.runtime.runtime_id() for _, index_arg, _ in runtimes}
    kv_runtime_ids = {kv_arg.runtime.runtime_id() for _, _, kv_arg in runtimes}
    assert len(index_runtime_ids) == 1
    assert len(kv_runtime_ids) == 1
    assert index_runtime_ids == kv_runtime_ids
    # Both semantic channels and all routes share one send/receive workspace
    # pair, reused from one non-default process stream.
    process_stream = torch.cuda.Stream(device=local_rank)
    route_order = [0, 1, 0, 1, 2]
    sequence = 0
    mismatches = []
    for iteration in range(20):
        for route_index in route_order:
            with torch.cuda.stream(process_stream):
                index_work = launch_cast(
                    rank, route_index, 128, runtimes[route_index], group
                )
                sequence += 1
                index_out = wait_group_cast_required_k(index_work)
                kv_work = launch_cast(
                    rank, route_index, kv_cols, runtimes[route_index], group
                )
                sequence += 1
                kv_out = wait_group_cast_required_k(kv_work)
                expected_index = expected_cast(rank, route_index, 128)
                expected_kv = expected_cast(rank, route_index, kv_cols)
                mismatches.append(torch.count_nonzero(index_out != expected_index))
                mismatches.append(torch.count_nonzero(kv_out != expected_kv))
                index_reduce_work = launch_reduce(
                    rank, 128, runtimes[route_index], group
                )
                sequence += 1
                index_reduced = wait_group_reduce_required_dk(index_reduce_work)
                kv_reduce_work = launch_reduce(
                    rank, kv_cols, runtimes[route_index], group
                )
                sequence += 1
                kv_reduced = wait_group_reduce_required_dk(kv_reduce_work)
                expected_index_reduce = expected_reduce(rank, route_index, 128)
                expected_kv_reduce = expected_reduce(rank, route_index, kv_cols)
                mismatches.append(
                    torch.count_nonzero(index_reduced != expected_index_reduce)
                )
                mismatches.append(torch.count_nonzero(kv_reduced != expected_kv_reduce))

    process_stream.synchronize()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    dist.barrier()
    mismatch_count = sum(value.item() for value in mismatches)
    assert mismatch_count == 0, f"zero-CTA produced {mismatch_count} mismatched values"
    if rank == 0:
        print(
            f"synthetic-route zero-CTA {kernel_backend.value} stress: PASS "
            f"({sequence} collectives per rank)",
            flush=True,
        )
    clear_zero_cta_cpp_state(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
