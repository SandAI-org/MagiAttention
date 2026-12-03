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

from typing import Any, overload

import torch
import torch.distributed as dist

from magi_attention.comm.work import WorkWithPostProcessFn
from magi_attention.common.enum import GroupReduceOp
from magi_attention.utils import nvtx, wrap_to_list

from ._handle import GrpCollHandle, GrpCollSymmHandle
from ._mgr import grpcoll_buffer_mgr
from ._symm_buffer import GrpCollSymmCastResult, SymmGrpCollBuffer

__all__ = [
    "symm_group_cast_impl",
    "symm_group_reduce_impl",
]


@overload
def symm_group_cast_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_indices: list[list[int]],
    src_index: list[int],
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs: Any,
) -> GrpCollSymmCastResult:
    ...


@overload
def symm_group_cast_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: torch.Tensor,
    output_split_sizes: torch.Tensor,
    dst_indices: torch.Tensor,
    src_index: torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs: Any,
) -> GrpCollSymmCastResult:
    ...


@nvtx.instrument
def symm_group_cast_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: list[int] | torch.Tensor,
    output_split_sizes: list[int] | torch.Tensor,
    dst_indices: list[list[int]] | torch.Tensor,
    src_index: list[int] | torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs: Any,
) -> GrpCollSymmCastResult:
    """Intra-node NCCL symmetric-memory ``group_cast`` implementation."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "grpcoll_symm group_cast does not support CUDA Graph stream capture"
        )

    t2r_idx = kwargs.pop("t2r_idx", None)
    meta_dict = kwargs.pop("native_group_cast_meta_dict", None)
    if (
        isinstance(input_split_sizes, torch.Tensor)
        or isinstance(output_split_sizes, torch.Tensor)
        or isinstance(dst_indices, torch.Tensor)
        or isinstance(src_index, torch.Tensor)
        or t2r_idx is not None
        or bool(meta_dict)
    ):
        raise NotImplementedError(
            "symm_group_cast_impl only supports host list routing metadata; "
            "Tensor routing metadata and t2r_idx are not supported"
        )

    buffer_name = kwargs.pop("buffer_name", "default")
    kernel_barrier = kwargs.pop("kernel_barrier", None)
    zero_copy = bool(kwargs.pop("zero_copy", False))
    force_sm_send = bool(kwargs.pop("force_sm_send", False))
    output_seqlen_arg: int | None = kwargs.pop("output_seqlen", None)
    split_alignment: int = int(kwargs.pop("split_alignment", 1))
    kwargs.pop("internode_output_seqlen", None)
    kwargs.pop("intra_group", None)
    kwargs.pop("inter_group", None)
    handle_dict: dict[str, GrpCollHandle | None] | None = kwargs.pop(
        "native_grpcoll_handle_dict", None
    )

    if split_alignment < 1:
        raise ValueError(f"split_alignment must be >= 1, got {split_alignment}")

    input_list: list[torch.Tensor] = wrap_to_list(input)
    if not (1 <= len(input_list) <= 3):
        raise RuntimeError(
            f"symm_group_cast_impl requires 1..3 input tensor groups, got {len(input_list)}"
        )

    output_list: list[torch.Tensor] | None = (
        wrap_to_list(output) if output is not None else None
    )
    if zero_copy and (output_list is not None or output_lse is not None):
        raise RuntimeError("zero_copy=True requires output=None and output_lse=None")
    if cast_lse and input_lse is None:
        raise RuntimeError("cast_lse=True requires non-None input_lse")

    # Recover token-granularity split sizes when CommMeta scaled splits by split_alignment.
    in_splits = [int(v) * split_alignment for v in input_split_sizes]
    out_splits = [int(v) * split_alignment for v in output_split_sizes]
    dst_idx_list = [[int(r) for r in dsts] for dsts in dst_indices]
    src_idx_list = [int(r) for r in src_index]

    if len(in_splits) != len(dst_idx_list):
        raise RuntimeError(
            f"len(input_split_sizes) ({len(in_splits)}) != len(dst_indices) ({len(dst_idx_list)})"
        )
    if len(out_splits) != len(src_idx_list):
        raise RuntimeError(
            f"len(output_split_sizes) ({len(out_splits)}) != len(src_index) ({len(src_idx_list)})"
        )
    if any(s < 0 for s in in_splits) or any(s < 0 for s in out_splits):
        raise RuntimeError("Split sizes must be non-negative")

    in_tokens = int(input_list[0].size(0))
    if sum(in_splits) != in_tokens:
        raise RuntimeError(
            f"sum(input_split_sizes) ({sum(in_splits)}) does not match input token count ({in_tokens})"
        )

    actual_output_seqlen = sum(out_splits)
    eff_output_lse = output_lse if cast_lse else None

    if output_list is not None:
        num_recv_tokens = int(output_list[0].size(0))
        if num_recv_tokens < actual_output_seqlen:
            raise RuntimeError(
                f"output[0].size(0) ({num_recv_tokens}) must be >= sum(output_split_sizes) ({actual_output_seqlen})"
            )
    elif output_seqlen_arg is not None:
        num_recv_tokens = int(output_seqlen_arg)
        if num_recv_tokens < actual_output_seqlen:
            raise RuntimeError(
                f"output_seqlen ({num_recv_tokens}) must be >= sum(output_split_sizes) ({actual_output_seqlen})"
            )
        if zero_copy and num_recv_tokens != actual_output_seqlen:
            raise RuntimeError(
                "zero_copy=True requires output_seqlen == sum(output_split_sizes)"
            )
        if not zero_copy and num_recv_tokens > actual_output_seqlen:
            output_list = [
                torch.empty(
                    (num_recv_tokens, *x.shape[1:]),
                    dtype=x.dtype,
                    device=x.device,
                )
                for x in input_list
            ]
    else:
        num_recv_tokens = actual_output_seqlen

    if (
        not zero_copy
        and cast_lse
        and eff_output_lse is None
        and num_recv_tokens > actual_output_seqlen
    ):
        assert input_lse is not None
        if input_lse.ndim != 2:
            raise RuntimeError(
                f"input_lse must be 2D [tokens, num_heads], got shape {tuple(input_lse.shape)}"
            )
        eff_output_lse = torch.empty(
            (num_recv_tokens, int(input_lse.size(1))),
            dtype=input_lse.dtype,
            device=input_lse.device,
        )

    symm_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(group, buffer_name)

    cached_handle = (
        handle_dict.get("group_cast", None) if handle_dict is not None else None
    )
    if isinstance(cached_handle, GrpCollSymmHandle):
        rank = symm_buf.context.group_rank
        ws = symm_buf.context.group_size
        if cached_handle.world_size != ws:
            raise ValueError(
                f"Cached GrpCollSymmHandle world_size ({cached_handle.world_size}) "
                f"does not match group world_size ({ws})"
            )
        if not cached_handle.matches_local_cast_route(
            rank=rank,
            world_size=ws,
            num_tokens=in_tokens,
            in_splits=in_splits,
            out_splits=out_splits,
            dst_indices=dst_idx_list,
            src_index=src_idx_list,
        ):
            raise ValueError(
                "Cached GrpCollSymmHandle in native_grpcoll_handle_dict['group_cast'] "
                "does not match the supplied local routing arguments; pass a fresh "
                "handle_dict when routing metadata changes"
            )
        symm_handle = cached_handle
    elif cached_handle is not None:
        raise TypeError(
            f"Expected GrpCollSymmHandle or None in native_grpcoll_handle_dict['group_cast'], "
            f"got {type(cached_handle)}"
        )
    else:
        ws = dist.get_world_size(group)
        local_meta = (in_splits, out_splits, dst_idx_list, src_idx_list)
        if ws == 1:
            gathered: list[Any] = [local_meta]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_meta, group=group)

        symm_handle = GrpCollSymmHandle(
            num_tokens=in_tokens,
            num_recv_tokens=num_recv_tokens,
            input_split_sizes_per_rank=[item[0] for item in gathered],
            output_split_sizes_per_rank=[item[1] for item in gathered],
            dst_indices_per_rank=[item[2] for item in gathered],
            src_index_per_rank=[item[3] for item in gathered],
        )

    result = symm_buf.group_cast(
        inputs=input_list,
        handle=symm_handle,
        outputs=output_list,
        cast_lse=cast_lse,
        input_lse=input_lse if cast_lse else None,
        output_lse=eff_output_lse,
        zero_copy=zero_copy,
        async_op=async_op,
        force_sm_send=force_sm_send,
        kernel_barrier=kernel_barrier,
    )

    if symm_handle.num_recv_tokens != num_recv_tokens:
        symm_handle.num_recv_tokens = num_recv_tokens
    if handle_dict is not None:
        handle_dict["group_cast"] = symm_handle
        handle_dict["group_reduce"] = symm_handle

    return result


@nvtx.instrument
def symm_group_reduce_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: list[int] | torch.Tensor,
    output_split_sizes: list[int] | torch.Tensor,
    dst_index: list[int] | torch.Tensor,
    src_indices: list[list[int]] | torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    """Symmetric-memory ``group_reduce`` entry point; raises ``NotImplementedError``
    because ``group_reduce`` is unsupported by the symmetric backend.
    """
    del (
        input,
        output,
        input_split_sizes,
        output_split_sizes,
        dst_index,
        src_indices,
        group,
        async_op,
        reduce_op,
        acc_reduce,
        comm_dtype,
        input_lse,
        output_lse,
        kwargs,
    )
    raise NotImplementedError(
        "group_reduce is not supported by the symmetric-memory grpcoll backend"
    )
