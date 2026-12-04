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

"""Two-node smoke for hierarchical zero-CTA cast and reduce.

Run with:

  NVL_DOMAIN_SIZE=4 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      torchrun --standalone --nproc_per_node=8 \
      extensions/tests/test_msa_zero_cta_hierarchical.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from magi_attention.comm import WorkWithPostProcessFn
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
    clear_zero_cta_cpp_state,
)
from magi_attention.meta.collection.comm_meta import (
    GroupCollectiveArg,
    GroupCollectiveEntry,
    ZeroCTACollectiveArg,
)


def make_zero_cta_arg(
    route: GroupCollectiveArg,
    hierarchy_meta: tuple[GroupCollectiveEntry, ...],
    tokens_per_peer: int,
    runtime_slot: int = 0,
) -> ZeroCTACollectiveArg:
    return ZeroCTACollectiveArg(
        input_split_size_list=route.input_split_size_list,
        output_split_size_list=route.output_split_size_list,
        dst_indices_list=route.dst_indices_list,
        src_index_list=route.src_index_list,
        rank=route.rank,
        world_size=route.world_size,
        group=route.group,
        hierarchy_meta=hierarchy_meta,
        max_per_peer_slot=tokens_per_peer,
        max_per_token_bytes=512,
        runtime_slot=runtime_slot,
    )


def launch_group_cast(
    input: torch.Tensor,
    collective_arg: ZeroCTACollectiveArg,
    group: dist.ProcessGroup,
) -> WorkWithPostProcessFn:
    return group_cast(
        input=input,
        output=None,
        group=group,
        async_op=True,
        **collective_arg.to_group_cast_args(),
    )


def launch_group_reduce(
    input: torch.Tensor,
    collective_arg: ZeroCTACollectiveArg,
    group: dist.ProcessGroup,
) -> WorkWithPostProcessFn:
    output = torch.zeros(
        (sum(collective_arg.input_split_size_list), *input.shape[1:]),
        dtype=input.dtype,
        device=input.device,
    )
    return group_reduce(
        input=input,
        output=output,
        group=group,
        async_op=True,
        acc_reduce=True,
        **collective_arg.to_group_reduce_args(),
    )


def main() -> None:
    os.environ["MAGI_ATTENTION_ZERO_CTA_COMM"] = "1"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    options = dist.ProcessGroupNCCL.Options()
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    dist.init_process_group("nccl", pg_options=options)
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    nvl_domain_size = int(os.environ["NVL_DOMAIN_SIZE"])
    assert world_size == 2 * nvl_domain_size

    tokens = int(os.environ.get("ZERO_CTA_HIER_TOKENS", "17"))
    routes = tuple(
        GroupCollectiveArg(
            input_split_size_list=[tokens],
            output_split_size_list=[tokens] * world_size,
            dst_indices_list=[list(range(world_size))],
            src_index_list=list(range(world_size)),
            rank=owner,
            world_size=world_size,
            group=group,
        )
        for owner in range(world_size)
    )
    hierarchy_meta = tuple(
        GroupCollectiveEntry(
            owner=owner,
            input_start=0,
            n_tokens=tokens,
            output_rank_starts=tuple(
                (consumer, owner * tokens) for consumer in range(world_size)
            ),
        )
        for owner in range(world_size)
    )
    collective_arg = make_zero_cta_arg(routes[rank], hierarchy_meta, tokens)
    overlap_arg = make_zero_cta_arg(
        routes[rank],
        hierarchy_meta,
        tokens,
        runtime_slot=1,
    )
    assert collective_arg.runtime.runtime_id() != overlap_arg.runtime.runtime_id()
    assert collective_arg.runtime.node_slot_capacity() == tokens

    sparse_routes = tuple(
        GroupCollectiveArg(
            input_split_size_list=[tokens],
            output_split_size_list=[tokens] * (2 if owner % 2 == 0 else 1),
            dst_indices_list=[
                (
                    [owner, (owner + nvl_domain_size) % world_size]
                    if owner % 2 == 0
                    else [owner]
                )
            ],
            src_index_list=(
                [owner, (owner + nvl_domain_size) % world_size]
                if owner % 2 == 0
                else [owner]
            ),
            rank=owner,
            world_size=world_size,
            group=group,
        )
        for owner in range(world_size)
    )
    sparse_hierarchy_meta = tuple(
        GroupCollectiveEntry(
            owner=owner,
            input_start=0,
            n_tokens=tokens,
            output_rank_starts=(
                (
                    (owner, 0),
                    ((owner + nvl_domain_size) % world_size, tokens),
                )
                if owner % 2 == 0
                else ((owner, 0),)
            ),
        )
        for owner in range(world_size)
    )
    sparse_arg = make_zero_cta_arg(sparse_routes[rank], sparse_hierarchy_meta, tokens)

    process_stream = torch.cuda.Stream(device=local_rank)
    with torch.cuda.stream(process_stream):
        for dtype, width in ((torch.float32, 128), (torch.bfloat16, 256)):
            local = (
                (rank * 20 + torch.arange(tokens, dtype=dtype, device="cuda"))
                .unsqueeze(1)
                .expand(-1, width)
                .contiguous()
            )
            expected_cast = torch.cat(
                [
                    (owner * 20 + torch.arange(tokens, dtype=dtype, device="cuda"))
                    .unsqueeze(1)
                    .expand(-1, width)
                    for owner in range(world_size)
                ]
            )
            for first_arg, second_arg in (
                (collective_arg, overlap_arg),
                (overlap_arg, collective_arg),
            ):
                first_cast = launch_group_cast(
                    local, first_arg, group
                ).wait_post_process()
                second_cast = launch_group_cast(
                    local, second_arg, group
                ).wait_post_process()
                torch.testing.assert_close(first_cast, expected_cast, rtol=0, atol=0)
                torch.testing.assert_close(second_cast, expected_cast, rtol=0, atol=0)

                reduce_input = torch.full_like(first_cast, rank + 1)
                first_reduced = launch_group_reduce(
                    reduce_input, first_arg, group
                ).wait_post_process()
                second_reduced = launch_group_reduce(
                    reduce_input, second_arg, group
                ).wait_post_process()
                expected_reduce = torch.full_like(
                    local, world_size * (world_size + 1) // 2
                )
                torch.testing.assert_close(
                    first_reduced, expected_reduce, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    second_reduced, expected_reduce, rtol=0, atol=0
                )

            sparse_owners = (
                [rank, (rank + nvl_domain_size) % world_size]
                if rank % 2 == 0
                else [rank]
            )
            expected_sparse_cast = torch.cat(
                [
                    (owner * 20 + torch.arange(tokens, dtype=dtype, device="cuda"))
                    .unsqueeze(1)
                    .expand(-1, width)
                    for owner in sparse_owners
                ]
            )
            for _ in range(2):
                sparse_cast = launch_group_cast(
                    local,
                    sparse_arg,
                    group,
                ).wait_post_process()
                torch.testing.assert_close(
                    sparse_cast, expected_sparse_cast, rtol=0, atol=0
                )

                sparse_reduced = launch_group_reduce(
                    torch.full_like(sparse_cast, rank + 1),
                    sparse_arg,
                    group,
                ).wait_post_process()
                expected_sparse_reduce = (
                    rank + 1 + (rank + nvl_domain_size) % world_size + 1
                    if rank % 2 == 0
                    else rank + 1
                )
                torch.testing.assert_close(
                    sparse_reduced,
                    torch.full_like(local, expected_sparse_reduce),
                    rtol=0,
                    atol=0,
                )

        # QAT payloads are transported as bytes.  Exercise both overlapping
        # runtimes through the hierarchical, vectorized cast path.
        byte_width = 256

        def byte_payload(owner: int) -> torch.Tensor:
            return (
                torch.arange(tokens * byte_width, device="cuda")
                .add_(owner * 17)
                .remainder_(251)
                .to(torch.uint8)
                .view(tokens, byte_width)
            )

        local_bytes = byte_payload(rank)
        expected_bytes = torch.cat([byte_payload(owner) for owner in range(world_size)])
        for first_arg, second_arg in (
            (collective_arg, overlap_arg),
            (overlap_arg, collective_arg),
        ):
            first_bytes = launch_group_cast(
                local_bytes, first_arg, group
            ).wait_post_process()
            second_bytes = launch_group_cast(
                local_bytes, second_arg, group
            ).wait_post_process()
            assert torch.equal(first_bytes, expected_bytes)
            assert torch.equal(second_bytes, expected_bytes)

        profile_iterations = int(
            os.environ.get("ZERO_CTA_HIER_REDUCE_PROFILE_ITERS", "0")
        )
        if profile_iterations:
            profile_input = torch.full(
                (tokens * world_size, 128),
                rank + 1,
                dtype=torch.bfloat16,
                device="cuda",
            )
            torch.cuda.nvtx.range_push("zero_cta_test.reduce_only")
            try:
                for _ in range(profile_iterations):
                    launch_group_reduce(
                        profile_input,
                        collective_arg,
                        group,
                    ).wait_post_process()
                process_stream.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
    process_stream.synchronize()
    dist.barrier(group=group)
    if rank == 0:
        print(
            f"hierarchical zero-CTA CP{world_size}/NVL{nvl_domain_size}: PASS",
            flush=True,
        )
    clear_zero_cta_cpp_state(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
