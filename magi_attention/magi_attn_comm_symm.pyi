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

from __future__ import annotations

import collections.abc
import typing

import torch

from magi_attention.magi_attn_ext import KernelBarrier

__all__: list[str] = [
    "PooledCudaEvent",
    "PreStagedDescriptors",
    "SymmBuffer",
    "SymmContext",
    "TransferPlan",
    "compile_group_cast_plan",
    "compile_group_reduce_plan",
    "kDataUnitBytes",
    "kMaxDebugWaitTimeoutMs",
    "kMaxSlots",
    "kNumBuffers",
]

kDataUnitBytes: int
kMaxDebugWaitTimeoutMs: int
kMaxSlots: int
kNumBuffers: int

class TransferPlan:
    def __init__(self, _non_constructible: typing.NoReturn, /) -> None: ...
    @property
    def max_slot_bytes(self) -> int: ...
    @property
    def requires_dtype_cast(self) -> bool: ...
    @property
    def can_use_multimem(self) -> bool: ...
    @property
    def mm_can_use_ce(self) -> bool: ...
    @property
    def mm_defer_prefer_unicast_ce(self) -> bool: ...
    @property
    def mm_prefer_direct_symm_out(self) -> bool: ...
    @property
    def mm_prefer_two_hop_pt2pt(self) -> bool: ...
    @property
    def total_mm_tokens(self) -> int: ...
    @property
    def num_chunk_tasks(self) -> int: ...
    @property
    def num_direct_chunk_tasks(self) -> int: ...

class PreStagedDescriptors:
    def __init__(self, _non_constructible: typing.NoReturn, /) -> None: ...

class PooledCudaEvent:
    def __init__(self, _non_constructible: typing.NoReturn, /) -> None: ...
    def wait(self, stream: int = 0) -> None: ...
    def release(self) -> None: ...

class SymmContext:
    def __init__(
        self,
        comm_ptr: int,
        group_rank: int,
        group_size: int,
        group_ranks: collections.abc.Sequence[int],
        device_id: int = -1,
    ) -> None: ...
    def close(self) -> None: ...
    @property
    def is_closed(self) -> bool: ...
    @property
    def device_id(self) -> int: ...
    @property
    def group_rank(self) -> int: ...
    @property
    def group_size(self) -> int: ...
    @property
    def supports_multimem(self) -> bool: ...
    def allocate_symm_tensor(
        self,
        sizes: collections.abc.Sequence[int],
        dtype: torch.dtype,
    ) -> torch.Tensor: ...
    def clear_symm_tensors(self) -> None: ...

class SymmBuffer:
    def __init__(
        self,
        ctx: SymmContext,
        buf_idx: int,
        num_slots: int,
    ) -> None: ...
    def destroy(self) -> None: ...
    @property
    def epoch(self) -> int: ...
    @property
    def slot_stride_bytes(self) -> int: ...
    def is_slot_in_use(self, slot_idx: int) -> bool: ...
    def ensure_capacity(self, min_slot_bytes: int) -> int: ...
    def ensure_direct_output_pool(self, min_bytes: int) -> torch.Tensor: ...
    def mark_direct_output_pool_consumed(self, stream: int | None = None) -> None: ...
    def upload_plan_descriptors(self, plan: TransferPlan) -> PreStagedDescriptors: ...
    def group_cast(
        self,
        inputs: collections.abc.Sequence[torch.Tensor],
        plan: TransferPlan,
        outputs: collections.abc.Sequence[torch.Tensor] | None = None,
        input_lse: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
        zero_copy: bool = False,
        async_op: bool = False,
        force_sm_send: bool = False,
        kernel_barrier: KernelBarrier | None = None,
        debug_wait_timeout_ms: int = 0,
        pre_staged_descriptors: PreStagedDescriptors | None = None,
        input_ready_event: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, int, int, PooledCudaEvent]: ...
    def group_reduce(
        self,
        inputs: collections.abc.Sequence[torch.Tensor],
        plan: TransferPlan,
        outputs: collections.abc.Sequence[torch.Tensor] | None = None,
        reduce_op: str = "sum",
        acc_reduce: bool = True,
        comm_dtype: torch.dtype | None = None,
        input_lse: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
        async_op: bool = False,
        force_sm_send: bool = False,
        kernel_barrier: KernelBarrier | None = None,
        debug_wait_timeout_ms: int = 0,
        pre_staged_descriptors: PreStagedDescriptors | None = None,
        deterministic: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, PooledCudaEvent]: ...
    def release_slot(
        self,
        slot_idx: int,
        expected_epoch: int,
        release_stream: int = 0,
    ) -> None: ...

def compile_group_cast_plan(
    rank: int,
    world_size: int,
    input_split_sizes_per_rank: collections.abc.Sequence[collections.abc.Sequence[int]],
    output_split_sizes_per_rank: collections.abc.Sequence[
        collections.abc.Sequence[int]
    ],
    dst_indices_per_rank: collections.abc.Sequence[
        collections.abc.Sequence[collections.abc.Sequence[int]]
    ],
    src_index_per_rank: collections.abc.Sequence[collections.abc.Sequence[int]],
    input_tb: collections.abc.Sequence[int],
    comm_tb: collections.abc.Sequence[int] | None = None,
    output_tb: collections.abc.Sequence[int] | None = None,
    num_heads: int = 0,
    lse_elem_bytes: int = 0,
) -> TransferPlan: ...
def compile_group_reduce_plan(
    rank: int,
    world_size: int,
    input_split_sizes_per_rank: collections.abc.Sequence[collections.abc.Sequence[int]],
    output_split_sizes_per_rank: collections.abc.Sequence[
        collections.abc.Sequence[int]
    ],
    dst_index_per_rank: collections.abc.Sequence[collections.abc.Sequence[int]],
    src_indices_per_rank: collections.abc.Sequence[
        collections.abc.Sequence[collections.abc.Sequence[int]]
    ],
    input_tb: collections.abc.Sequence[int],
    comm_tb: collections.abc.Sequence[int] | None = None,
    output_tb: collections.abc.Sequence[int] | None = None,
    num_heads: int = 0,
    lse_elem_bytes: int = 0,
    requires_dtype_cast: bool = False,
) -> TransferPlan: ...
