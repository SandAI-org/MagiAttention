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

"""Exercise vectorized per-range gather on production MSA tail shapes."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
    clear_zero_cta_cpp_state,
)
from magi_attention.meta.collection.comm_meta import ZeroCTACollectiveArg


def _test_vector_shape(
    rank: int,
    group: dist.ProcessGroup,
    collective_arg,
    dtype: torch.dtype,
    tail: int,
    singleton_head: bool = False,
) -> None:
    # Deliberately not divisible by the 32-row CUDA tile so the final partial
    # tile is covered in every dtype/tail specialization.
    rows = 517
    base = torch.arange(rows * tail, dtype=torch.int64, device="cuda")
    local = (base.remainder(97).to(torch.float32) + rank * 100).to(dtype)
    tail_shape = (1, tail) if singleton_head else (tail,)
    local = local.reshape(rows, *tail_shape)
    output = torch.empty((2 * rows, *tail_shape), dtype=dtype, device="cuda")
    cast = group_cast(
        local,
        output,
        **collective_arg.to_group_cast_args(),
        group=group,
        async_op=False,
    )
    cast.wait_post_process(output)
    expected_base = base.remainder(97).to(torch.float32).reshape(rows, *tail_shape)
    expected = torch.cat([expected_base.to(dtype), (expected_base + 100).to(dtype)])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    reduce_input = torch.full_like(output, rank + 1)
    reduce_output = torch.zeros((rows, *tail_shape), dtype=dtype, device="cuda")
    reduce = group_reduce(
        reduce_input,
        reduce_output,
        **collective_arg.to_group_reduce_args(),
        group=group,
        async_op=False,
        acc_reduce=True,
    )
    reduce.wait_post_process(reduce_output)
    torch.testing.assert_close(
        reduce_output,
        torch.full_like(reduce_output, 3),
        rtol=0,
        atol=0,
    )


def main() -> None:
    os.environ["MAGI_ATTENTION_ZERO_CTA_COMM"] = "1"
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    options = dist.ProcessGroupNCCL.Options()
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    dist.init_process_group("nccl", pg_options=options)
    group = dist.group.WORLD

    input_splits = [517]
    output_splits = [517, 517]
    destinations = [[0, 1]]
    sources = [0, 1]
    collective_arg = ZeroCTACollectiveArg(
        input_split_size_list=input_splits,
        output_split_size_list=output_splits,
        dst_indices_list=destinations,
        src_index_list=sources,
        rank=rank,
        world_size=2,
        group=group,
        max_per_peer_slot=517,
        max_per_token_bytes=1024,
    )
    for dtype in (torch.bfloat16, torch.float32):
        for tail in (128, 256):
            _test_vector_shape(rank, group, collective_arg, dtype, tail)
            # Production GQA MSA tensors carry a singleton head dimension.
            # The shared byte workspace must not key allocation on rank-3 vs
            # rank-2 logical layout.
            _test_vector_shape(
                rank,
                group,
                collective_arg,
                dtype,
                tail,
                singleton_head=True,
            )
    dist.barrier(group=group)
    if rank == 0:
        print("zero-CTA vector gather/reduce BF16/FP32 tail128/256: PASS", flush=True)
    clear_zero_cta_cpp_state(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
