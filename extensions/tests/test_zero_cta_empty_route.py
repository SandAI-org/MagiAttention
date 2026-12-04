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

"""Distributed zero-CTA smoke for an all-empty route (C == 0).

This specifically exercises the zero-sized metadata tensors uploaded by the
C++ planner and verifies that the collective returns without touching output.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from magi_attn_extensions.MSA.comm import init_msa_index_k_group_collective_arg
from magi_attn_extensions.MSA.types import MsaCommMeta

from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
    clear_zero_cta_cpp_state,
)
from magi_attention.meta.collection.comm_meta import GroupCollectiveArg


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
    nvl_domain_size = int(os.environ.get("NVL_DOMAIN_SIZE", "8"))

    splits = [0]
    destinations: list[list[int]] = [[]]
    sources = [rank]
    # Exercise device metadata upload as well as the no-op collective fast path.
    route = GroupCollectiveArg(
        input_split_size_list=splits,
        output_split_size_list=splits,
        dst_indices_list=destinations,
        src_index_list=sources,
        rank=rank,
        world_size=world_size,
        group=group,
        hierarchy_meta=() if world_size > nvl_domain_size else None,
    )
    comm_meta = MsaCommMeta(
        cp_size=world_size,
        local_q_tokens=0,
        calc_kv_tokens=0,
        max_total_seq_len=0,
        group_collective_arg=route,
    )
    collective_arg = init_msa_index_k_group_collective_arg(
        comm_meta,
        SimpleNamespace(high_precision_reduce=False),
        runtime_slot=0,
    )
    assert collective_arg is not None
    inp = torch.empty((0, 4), dtype=torch.bfloat16, device="cuda")
    out = torch.full((0, 4), 17, dtype=torch.bfloat16, device="cuda")
    cast = group_cast(
        inp,
        out,
        **collective_arg.to_group_cast_args(),
        group=group,
        async_op=False,
    )
    assert cast.wait_post_process(out).numel() == 0

    reduce_out = torch.full((0, 4), 23, dtype=torch.bfloat16, device="cuda")
    reduce = group_reduce(
        inp,
        reduce_out,
        **collective_arg.to_group_reduce_args(),
        group=group,
        async_op=False,
        acc_reduce=True,
    )
    assert reduce.wait_post_process(reduce_out).numel() == 0
    dist.barrier(group=group)
    if rank == 0:
        print("zero-CTA empty route C==0: PASS", flush=True)
    clear_zero_cta_cpp_state(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
