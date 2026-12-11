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

from typing import TYPE_CHECKING, Any, overload

import torch
import torch.distributed as dist

from magi_attention.comm.work import WorkWithPostProcessFn
from magi_attention.common.enum import GroupReduceOp, GrpCollBufferName
from magi_attention.utils import nvtx, wrap_to_list

from ._handle import GrpCollHandle, GrpCollSymmHandle
from ._mgr import grpcoll_buffer_mgr
from ._symm_buffer import GrpCollSymmCastResult, SymmGrpCollBuffer

if TYPE_CHECKING:
    from magi_attention.magi_attn_ext import KernelBarrier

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
    *,
    input_ready_event: torch.cuda.Event | None = None,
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
    *,
    input_ready_event: torch.cuda.Event | None = None,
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
    *,
    input_ready_event: torch.cuda.Event | None = None,
    **kwargs: Any,
) -> GrpCollSymmCastResult:
    """Intra-node NCCL symmetric-memory ``group_cast`` implementation."""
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

    if len(input_split_sizes) != len(dst_indices):
        raise RuntimeError(
            f"len(input_split_sizes) ({len(input_split_sizes)}) != len(dst_indices) ({len(dst_indices)})"
        )
    if len(output_split_sizes) != len(src_index):
        raise RuntimeError(
            f"len(output_split_sizes) ({len(output_split_sizes)}) != len(src_index) ({len(src_index)})"
        )

    in_tokens = int(input_list[0].size(0))
    cached_handle = (
        handle_dict.get("group_cast", None) if handle_dict is not None else None
    )

    if isinstance(cached_handle, GrpCollSymmHandle):
        symm_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
            group, buffer_name
        )
        actual_output_seqlen = cached_handle.check_cached_cast_contract(
            rank=symm_buf.rank,
            world_size=symm_buf.world_size,
            in_tokens=in_tokens,
            num_in_splits=len(input_split_sizes),
            num_dst_indices=len(dst_indices),
            num_out_splits=len(output_split_sizes),
            num_src_index=len(src_index),
        )
        symm_handle = cached_handle
    elif cached_handle is not None:
        raise TypeError(
            f"Expected GrpCollSymmHandle or None in native_grpcoll_handle_dict['group_cast'], "
            f"got {type(cached_handle)}"
        )
    else:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "grpcoll_symm group_cast does not support CUDA Graph stream capture"
            )

        # Recover token-granularity split sizes when CommMeta scaled splits by split_alignment.
        in_splits = [int(v) * split_alignment for v in input_split_sizes]
        out_splits = [int(v) * split_alignment for v in output_split_sizes]
        dst_idx_list = [[int(r) for r in dsts] for dsts in dst_indices]
        src_idx_list = [int(r) for r in src_index]

        if any(s < 0 for s in in_splits) or any(s < 0 for s in out_splits):
            raise RuntimeError("Split sizes must be non-negative")
        if sum(in_splits) != in_tokens:
            raise RuntimeError(
                f"sum(input_split_sizes) ({sum(in_splits)}) does not match input token count ({in_tokens})"
            )

        actual_output_seqlen = sum(out_splits)
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(group, buffer_name)
        ws = symm_buf.world_size
        local_meta = (in_splits, out_splits, dst_idx_list, src_idx_list)
        if ws == 1:
            gathered: list[Any] = [local_meta]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_meta, group=group)

        symm_handle = GrpCollSymmHandle(
            num_tokens=in_tokens,
            num_recv_tokens=actual_output_seqlen,
            input_split_sizes_per_rank=[item[0] for item in gathered],
            output_split_sizes_per_rank=[item[1] for item in gathered],
            dst_indices_per_rank=[item[2] for item in gathered],
            src_index_per_rank=[item[3] for item in gathered],
        )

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
        input_ready_event=input_ready_event,
    )

    if symm_handle.num_recv_tokens != num_recv_tokens:
        symm_handle.num_recv_tokens = num_recv_tokens
    if handle_dict is not None:
        handle_dict["group_cast"] = symm_handle
        handle_dict["group_reduce"] = symm_handle

    return result


@overload
def symm_group_reduce_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_index: list[int],
    src_indices: list[list[int]],
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    *,
    buffer_name: str | GrpCollBufferName = GrpCollBufferName.GroupReduceDefault,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


@overload
def symm_group_reduce_impl(
    input: torch.Tensor | list[torch.Tensor],
    output: torch.Tensor | list[torch.Tensor] | None,
    input_split_sizes: torch.Tensor,
    output_split_sizes: torch.Tensor,
    dst_index: torch.Tensor,
    src_indices: torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    *,
    buffer_name: str | GrpCollBufferName = GrpCollBufferName.GroupReduceDefault,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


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
    *,
    buffer_name: str | GrpCollBufferName = GrpCollBufferName.GroupReduceDefault,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    """Intra-node NCCL symmetric-memory dual-stream ``group_reduce`` implementation."""
    t2r_idx = kwargs.pop("t2r_idx", None)
    if (
        isinstance(input_split_sizes, torch.Tensor)
        or isinstance(output_split_sizes, torch.Tensor)
        or isinstance(dst_index, torch.Tensor)
        or isinstance(src_indices, torch.Tensor)
        or t2r_idx is not None
    ):
        raise NotImplementedError(
            "symm_group_reduce_impl only supports host list routing metadata; "
            "Tensor routing metadata and t2r_idx are not supported"
        )

    resolved_buffer_name: str | GrpCollBufferName = (
        GrpCollBufferName.GroupReduceDefault
        if buffer_name == "default"
        else buffer_name
    )
    force_sm_send = bool(kwargs.pop("force_sm_send", False))
    output_seqlen_arg: int | None = kwargs.pop("output_seqlen", None)
    split_alignment: int = int(kwargs.pop("split_alignment", 1))
    eff_deterministic = bool(deterministic)
    defer_epilogue_arg: bool | None = kwargs.pop("defer_epilogue", None)
    kwargs.pop("native_group_reduce_meta_dict", None)
    kwargs.pop("internode_output_seqlen", None)
    kwargs.pop("intra_group", None)
    kwargs.pop("inter_group", None)
    handle_dict: dict[str, GrpCollHandle | None] | None = kwargs.pop(
        "native_grpcoll_handle_dict", None
    )
    if kwargs:
        raise TypeError(
            f"Unexpected keyword arguments in symm_group_reduce_impl: {sorted(kwargs.keys())}"
        )

    if split_alignment < 1:
        raise ValueError(f"split_alignment must be >= 1, got {split_alignment}")
    if reduce_op not in ("sum", "avg", "lse"):
        raise ValueError(
            f"Unsupported reduce_op={reduce_op!r}; expected 'sum', 'avg', or 'lse'"
        )

    input_list: list[torch.Tensor] = wrap_to_list(input)
    if not (1 <= len(input_list) <= 3):
        raise RuntimeError(
            f"symm_group_reduce_impl requires 1..3 input tensor groups, got {len(input_list)}"
        )
    is_lse = reduce_op == "lse"
    for g_idx in range(1, len(input_list)):
        if (
            input_list[g_idx].size(0) != input_list[0].size(0)
            or input_list[g_idx].dtype != input_list[0].dtype
        ):
            raise RuntimeError(
                "symm_group_reduce_impl requires identical token dimension size(0) and dtype across all input groups"
            )
        if is_lse and input_list[g_idx].shape[1:] != input_list[0].shape[1:]:
            raise RuntimeError(
                "symm_group_reduce_impl with reduce_op='lse' requires identical shape across all input groups"
            )

    output_list: list[torch.Tensor] | None = (
        wrap_to_list(output) if output is not None else None
    )
    if acc_reduce and output_list is None:
        raise RuntimeError("acc_reduce=True requires non-None output")
    if is_lse:
        if input_lse is None:
            raise RuntimeError("reduce_op='lse' requires non-None input_lse")
        if acc_reduce and output_lse is None:
            raise RuntimeError(
                "acc_reduce=True with reduce_op='lse' requires non-None output_lse"
            )

    if len(input_split_sizes) != len(dst_index):
        raise RuntimeError(
            f"len(input_split_sizes) ({len(input_split_sizes)}) != len(dst_index) ({len(dst_index)})"
        )
    if len(output_split_sizes) != len(src_indices):
        raise RuntimeError(
            f"len(output_split_sizes) ({len(output_split_sizes)}) != len(src_indices) ({len(src_indices)})"
        )

    in_buf_tokens = int(input_list[0].size(0))
    cached_handle = (
        handle_dict.get("group_reduce", None) if handle_dict is not None else None
    )

    if isinstance(cached_handle, GrpCollSymmHandle):
        symm_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
            group, resolved_buffer_name
        )
        (
            actual_input_seqlen,
            actual_output_seqlen,
        ) = cached_handle.check_cached_reduce_contract(
            rank=symm_buf.rank,
            world_size=symm_buf.world_size,
            num_in_splits=len(input_split_sizes),
            num_dst_index=len(dst_index),
            num_out_splits=len(output_split_sizes),
            num_src_indices=len(src_indices),
        )
        if in_buf_tokens < actual_input_seqlen:
            raise RuntimeError(
                f"input[0].size(0) ({in_buf_tokens}) must be >= sum(input_split_sizes) ({actual_input_seqlen})"
            )
        symm_handle = cached_handle
    elif cached_handle is not None:
        raise TypeError(
            f"Expected GrpCollSymmHandle or None in native_grpcoll_handle_dict['group_reduce'], "
            f"got {type(cached_handle)}"
        )
    else:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "grpcoll_symm group_reduce does not support CUDA Graph stream capture"
            )

        # Recover token-granularity split sizes when CommMeta scaled splits by split_alignment.
        in_splits = [int(v) * split_alignment for v in input_split_sizes]
        out_splits = [int(v) * split_alignment for v in output_split_sizes]
        dst_idx_list = [int(r) for r in dst_index]
        src_idx_list = [[int(r) for r in srcs] for srcs in src_indices]

        if any(s < 0 for s in in_splits) or any(s < 0 for s in out_splits):
            raise RuntimeError("Split sizes must be non-negative")

        actual_input_seqlen = sum(in_splits)
        if in_buf_tokens < actual_input_seqlen:
            raise RuntimeError(
                f"input[0].size(0) ({in_buf_tokens}) must be >= sum(input_split_sizes) ({actual_input_seqlen})"
            )

        actual_output_seqlen = sum(out_splits)
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(group, resolved_buffer_name)
        ws = symm_buf.world_size
        local_meta = (out_splits, in_splits, src_idx_list, dst_idx_list)
        if ws == 1:
            gathered: list[Any] = [local_meta]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_meta, group=group)

        symm_handle = GrpCollSymmHandle(
            num_tokens=actual_output_seqlen,
            num_recv_tokens=in_buf_tokens,
            input_split_sizes_per_rank=[item[0] for item in gathered],
            output_split_sizes_per_rank=[item[1] for item in gathered],
            dst_indices_per_rank=[item[2] for item in gathered],
            src_index_per_rank=[item[3] for item in gathered],
        )

    eff_output_lse = output_lse if is_lse else None
    if output_list is not None:
        out_buf_tokens = int(output_list[0].size(0))
        if out_buf_tokens < actual_output_seqlen:
            raise RuntimeError(
                f"output[0].size(0) ({out_buf_tokens}) must be >= sum(output_split_sizes) ({actual_output_seqlen})"
            )
    elif output_seqlen_arg is not None:
        out_buf_tokens = int(output_seqlen_arg)
        if out_buf_tokens < actual_output_seqlen:
            raise RuntimeError(
                f"output_seqlen ({out_buf_tokens}) must be >= sum(output_split_sizes) ({actual_output_seqlen})"
            )
        if out_buf_tokens > actual_output_seqlen:
            output_list = [
                torch.empty(
                    (out_buf_tokens, *x.shape[1:]),
                    dtype=x.dtype,
                    device=x.device,
                )
                for x in input_list
            ]
    else:
        out_buf_tokens = actual_output_seqlen

    if is_lse and eff_output_lse is None and out_buf_tokens > actual_output_seqlen:
        assert input_lse is not None
        if input_lse.ndim != 2:
            raise RuntimeError(
                f"input_lse must be 2D [tokens, num_heads], got shape {tuple(input_lse.shape)}"
            )
        eff_output_lse = torch.empty(
            (out_buf_tokens, int(input_lse.size(1))),
            dtype=input_lse.dtype,
            device=input_lse.device,
        )

    result = symm_buf.group_reduce(
        inputs=input_list,
        handle=symm_handle,
        outputs=output_list,
        reduce_op=reduce_op,
        acc_reduce=acc_reduce,
        comm_dtype=comm_dtype,
        input_lse=input_lse if is_lse else None,
        output_lse=eff_output_lse,
        async_op=async_op,
        force_sm_send=force_sm_send,
        kernel_barrier=kernel_barrier,
        deterministic=eff_deterministic,
        defer_epilogue=defer_epilogue_arg,
    )

    if symm_handle.num_recv_tokens != in_buf_tokens:
        symm_handle.num_recv_tokens = in_buf_tokens
    if handle_dict is not None:
        handle_dict["group_cast"] = symm_handle
        handle_dict["group_reduce"] = symm_handle

    return result
