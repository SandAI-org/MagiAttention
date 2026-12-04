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

"""CP2 smoke for the explicit MSA zero-CTA backend.

Run inside the PyTorch 2.12/NCCL 2.30.7 container with:

  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
      test_msa_zero_cta_cpp_backend.py
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from magi_attn_extensions.MSA.comm import (
    init_msa_index_k_group_collective_arg,
    launch_group_cast_required_k,
    launch_group_reduce_required_dk,
    wait_group_cast_required_k,
    wait_group_reduce_required_dk,
)
from magi_attn_extensions.MSA.types import MsaCommMeta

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

    input_splits = [2, 1] if rank == 0 else [1, 3]
    output_splits = [2, 1, 3]
    destinations = [[0, 1], [1]] if rank == 0 else [[0], [0, 1]]
    sources = [0, 1, 1] if rank == 0 else [0, 0, 1]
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
        max_total_seq_len=8,
        group_collective_arg=route,
    )
    collective_arg = init_msa_index_k_group_collective_arg(
        comm_meta,
        SimpleNamespace(high_precision_reduce=False),
        runtime_slot=0,
    )
    assert collective_arg is not None
    # Exercise the backend from a non-default caller stream.  The zero-CTA
    # pack/unpack/reduce process kernels must stay on this stream; only NCCL
    # RMA/signal work is allowed on ProcessGroupNCCL's communication stream.
    process_stream = torch.cuda.Stream(device=local_rank)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(process_stream):
        start.record()
        local = torch.arange(
            sum(input_splits) * 2,
            dtype=torch.bfloat16,
            device="cuda",
        ).reshape(sum(input_splits), 2)
        cast_work = launch_group_cast_required_k(
            local,
            comm_meta,
            collective_arg,
            group,
        )
        cast = wait_group_cast_required_k(cast_work)
        assert cast.shape == (sum(output_splits), 2)
        expected_cast = torch.cat(
            [
                torch.arange(4, dtype=torch.bfloat16, device="cuda").reshape(2, 2),
                (
                    torch.arange(2, dtype=torch.bfloat16, device="cuda").reshape(1, 2)
                    if rank == 0
                    else torch.arange(
                        4, 6, dtype=torch.bfloat16, device="cuda"
                    ).reshape(1, 2)
                ),
                (
                    torch.arange(2, 8, dtype=torch.bfloat16, device="cuda").reshape(
                        3, 2
                    )
                    if rank == 0
                    else torch.arange(
                        2, 8, dtype=torch.bfloat16, device="cuda"
                    ).reshape(3, 2)
                ),
            ]
        )
        torch.testing.assert_close(cast, expected_cast, rtol=0, atol=0)

        # Native FP8 payloads take the same byte-transport path and must be
        # restored bit-for-bit after zero-CTA group-cast.
        # Width 16 exercises the uint4-vectorized byte-copy path.
        local_fp8 = local[:, :1].repeat(1, 16).to(torch.float8_e4m3fn)
        cast_fp8 = wait_group_cast_required_k(
            launch_group_cast_required_k(
                local_fp8,
                comm_meta,
                collective_arg,
                group,
            )
        )
        expected_fp8 = expected_cast[:, :1].repeat(1, 16).to(torch.float8_e4m3fn)
        assert cast_fp8.dtype == torch.float8_e4m3fn
        assert torch.equal(cast_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))

        # Byte transport is valid for cast only.  Reduction must retain its
        # numerical BF16/FP32 semantics instead of summing encoded bytes.
        try:
            launch_group_reduce_required_dk(
                cast.view(torch.uint8),
                comm_meta,
                collective_arg,
                group,
            )
        except RuntimeError as error:
            assert "zero-CTA reduce does not support uint8" in str(error)
        else:
            raise AssertionError("zero-CTA unexpectedly accepted uint8 reduce")

        reduce_input = torch.full_like(cast, rank + 1)
        reduce_work = launch_group_reduce_required_dk(
            reduce_input,
            comm_meta,
            collective_arg,
            group,
        )
        reduced = wait_group_reduce_required_dk(reduce_work)
        expected_reduce = (
            torch.tensor([[3, 3], [3, 3], [2, 2]], dtype=torch.bfloat16, device="cuda")
            if rank == 0
            else torch.tensor(
                [[1, 1], [3, 3], [3, 3], [3, 3]],
                dtype=torch.bfloat16,
                device="cuda",
            )
        )
        torch.testing.assert_close(reduced, expected_reduce, rtol=0, atol=0)
        end.record()
    process_stream.synchronize()
    elapsed_ms = start.elapsed_time(end)
    assert elapsed_ms > 0
    dist.barrier(group=group)
    if rank == 0:
        print(
            f"explicit MSA zero-CTA C++ backend: PASS ({elapsed_ms:.3f} ms)",
            flush=True,
        )
    clear_zero_cta_cpp_state()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
