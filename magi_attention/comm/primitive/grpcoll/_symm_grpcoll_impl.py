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

from typing import TYPE_CHECKING, Any, TypeVar, overload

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

_WorkT = TypeVar("_WorkT", bound=WorkWithPostProcessFn)


def _pop_common_kwargs(
    kwargs: dict[str, Any],
) -> tuple[bool, int | None, int, dict[str, GrpCollHandle | None] | None]:
    force_sm = bool(kwargs.pop("force_sm_send", False))
    out_seqlen: int | None = kwargs.pop("output_seqlen", None)
    align = int(kwargs.pop("split_alignment", 1))
    for unused_key in ("internode_output_seqlen", "intra_group", "inter_group"):
        kwargs.pop(unused_key, None)
    hdict: dict[str, GrpCollHandle | None] | None = kwargs.pop(
        "native_grpcoll_handle_dict", None
    )
    if align < 1:
        raise ValueError(f"split_alignment must be >= 1, got {align}")
    return force_sm, out_seqlen, align, hdict


def _wrap_inputs(
    fn_name: str, x: torch.Tensor | list[torch.Tensor]
) -> list[torch.Tensor]:
    xs: list[torch.Tensor] = wrap_to_list(x)
    if not (1 <= len(xs) <= 3):
        raise RuntimeError(
            f"{fn_name} requires 1..3 input tensor groups, got {len(xs)}"
        )
    return xs


def _get_cached_symm_handle(
    hdict: dict[str, GrpCollHandle | None] | None, slot_key: str
) -> GrpCollSymmHandle | None:
    cached = hdict.get(slot_key, None) if hdict is not None else None
    if cached is not None and not isinstance(cached, GrpCollSymmHandle):
        raise TypeError(
            f"Expected GrpCollSymmHandle or None in native_grpcoll_handle_dict[{slot_key!r}], "
            f"got {type(cached)}"
        )
    return cached


def _scale_splits(
    op_label: str, in_raw: list[int], out_raw: list[int], align: int
) -> tuple[list[int], list[int]]:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"grpcoll_symm {op_label} does not support CUDA Graph stream capture"
        )
    # Recover token-granularity split sizes when CommMeta scaled splits by split_alignment.
    in_splits = [int(v) * align for v in in_raw]
    out_splits = [int(v) * align for v in out_raw]
    if any(s < 0 for s in in_splits) or any(s < 0 for s in out_splits):
        raise RuntimeError("Split sizes must be non-negative")
    return in_splits, out_splits


def _gather_symm_handle(
    group: dist.ProcessGroup,
    ws: int,
    num_tokens: int,
    num_recv_tokens: int,
    local_meta: tuple[list[int], list[int], list[list[int]], list[int]],
) -> GrpCollSymmHandle:
    if ws == 1:
        gathered: list[Any] = [local_meta]
    else:
        gathered = [None] * ws
        dist.all_gather_object(gathered, local_meta, group=group)
    return GrpCollSymmHandle(
        num_tokens=num_tokens,
        num_recv_tokens=num_recv_tokens,
        input_split_sizes_per_rank=[item[0] for item in gathered],
        output_split_sizes_per_rank=[item[1] for item in gathered],
        dst_indices_per_rank=[item[2] for item in gathered],
        src_index_per_rank=[item[3] for item in gathered],
    )


def _resolve_padded_outputs(
    xs: list[torch.Tensor],
    outs: list[torch.Tensor] | None,
    out_seqlen_arg: int | None,
    actual_out: int,
    *,
    zero_copy: bool,
    use_lse: bool,
    in_lse: torch.Tensor | None,
    out_lse: torch.Tensor | None,
) -> tuple[list[torch.Tensor] | None, torch.Tensor | None, int]:
    eff_out_lse = out_lse if use_lse else None
    if outs is not None:
        out_tokens = int(outs[0].size(0))
        if out_tokens < actual_out:
            raise RuntimeError(
                f"output[0].size(0) ({out_tokens}) must be >= sum(output_split_sizes) ({actual_out})"
            )
    elif out_seqlen_arg is not None:
        out_tokens = int(out_seqlen_arg)
        if out_tokens < actual_out:
            raise RuntimeError(
                f"output_seqlen ({out_tokens}) must be >= sum(output_split_sizes) ({actual_out})"
            )
        if zero_copy and out_tokens != actual_out:
            raise RuntimeError(
                "zero_copy=True requires output_seqlen == sum(output_split_sizes)"
            )
        if not zero_copy and out_tokens > actual_out:
            outs = [
                torch.empty((out_tokens, *x.shape[1:]), dtype=x.dtype, device=x.device)
                for x in xs
            ]
    else:
        out_tokens = actual_out

    if not zero_copy and use_lse and eff_out_lse is None and out_tokens > actual_out:
        assert in_lse is not None
        if in_lse.ndim != 2:
            raise RuntimeError(
                f"input_lse must be 2D [tokens, num_heads], got shape {tuple(in_lse.shape)}"
            )
        eff_out_lse = torch.empty(
            (out_tokens, int(in_lse.size(1))), dtype=in_lse.dtype, device=in_lse.device
        )
    return outs, eff_out_lse, out_tokens


def _finalize_symm_call(
    res: _WorkT,
    handle: GrpCollSymmHandle,
    recv_tokens: int,
    hdict: dict[str, GrpCollHandle | None] | None,
) -> _WorkT:
    if handle.num_recv_tokens != recv_tokens:
        handle.num_recv_tokens = recv_tokens
    if hdict is not None:
        hdict["group_cast"] = handle
        hdict["group_reduce"] = handle
    return res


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

    buf_name = kwargs.pop("buffer_name", "default")
    kernel_barrier = kwargs.pop("kernel_barrier", None)
    zero_copy = bool(kwargs.pop("zero_copy", False))
    force_sm, out_seqlen, align, hdict = _pop_common_kwargs(kwargs)
    xs = _wrap_inputs("symm_group_cast_impl", input)
    outs = wrap_to_list(output) if output is not None else None

    if zero_copy and (outs is not None or output_lse is not None):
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

    in_tokens = int(xs[0].size(0))
    cached = _get_cached_symm_handle(hdict, "group_cast")
    if cached is not None:
        symm_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
            group, buf_name
        )
        actual_out = cached.check_cached_cast_contract(
            rank=symm_buf.rank,
            world_size=symm_buf.world_size,
            in_tokens=in_tokens,
            num_in_splits=len(input_split_sizes),
            num_dst_indices=len(dst_indices),
            num_out_splits=len(output_split_sizes),
            num_src_index=len(src_index),
        )
        handle = cached
    else:
        in_splits, out_splits = _scale_splits(
            "group_cast", input_split_sizes, output_split_sizes, align
        )
        if sum(in_splits) != in_tokens:
            raise RuntimeError(
                f"sum(input_split_sizes) ({sum(in_splits)}) does not match input token count ({in_tokens})"
            )
        actual_out = sum(out_splits)
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(group, buf_name)
        local_meta = (
            in_splits,
            out_splits,
            [[int(r) for r in dsts] for dsts in dst_indices],
            [int(r) for r in src_index],
        )
        handle = _gather_symm_handle(
            group, symm_buf.world_size, in_tokens, actual_out, local_meta
        )

    outs, eff_out_lse, recv_tokens = _resolve_padded_outputs(
        xs,
        outs,
        out_seqlen,
        actual_out,
        zero_copy=zero_copy,
        use_lse=cast_lse,
        in_lse=input_lse,
        out_lse=output_lse,
    )
    res = symm_buf.group_cast(
        inputs=xs,
        handle=handle,
        outputs=outs,
        cast_lse=cast_lse,
        input_lse=input_lse if cast_lse else None,
        output_lse=eff_out_lse,
        zero_copy=zero_copy,
        async_op=async_op,
        force_sm_send=force_sm,
        kernel_barrier=kernel_barrier,
        input_ready_event=input_ready_event,
    )
    return _finalize_symm_call(res, handle, recv_tokens, hdict)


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

    buf_name: str | GrpCollBufferName = (
        GrpCollBufferName.GroupReduceDefault
        if buffer_name == "default"
        else buffer_name
    )
    defer_epilogue: bool | None = kwargs.pop("defer_epilogue", None)
    kwargs.pop("native_group_reduce_meta_dict", None)
    force_sm, out_seqlen, align, hdict = _pop_common_kwargs(kwargs)
    if kwargs:
        raise TypeError(
            f"Unexpected keyword arguments in symm_group_reduce_impl: {sorted(kwargs.keys())}"
        )
    if reduce_op not in ("sum", "avg", "lse"):
        raise ValueError(
            f"Unsupported reduce_op={reduce_op!r}; expected 'sum', 'avg', or 'lse'"
        )

    xs = _wrap_inputs("symm_group_reduce_impl", input)
    outs = wrap_to_list(output) if output is not None else None
    is_lse = reduce_op == "lse"
    for g in xs[1:]:
        if g.size(0) != xs[0].size(0) or g.dtype != xs[0].dtype:
            raise RuntimeError(
                "symm_group_reduce_impl requires identical token dimension size(0) and dtype across all input groups"
            )
        if is_lse and g.shape[1:] != xs[0].shape[1:]:
            raise RuntimeError(
                "symm_group_reduce_impl with reduce_op='lse' requires identical shape across all input groups"
            )

    if acc_reduce and outs is None:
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

    in_buf_tokens = int(xs[0].size(0))
    cached = _get_cached_symm_handle(hdict, "group_reduce")
    if cached is not None:
        symm_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
            group, buf_name
        )
        actual_in, actual_out = cached.check_cached_reduce_contract(
            rank=symm_buf.rank,
            world_size=symm_buf.world_size,
            num_in_splits=len(input_split_sizes),
            num_dst_index=len(dst_index),
            num_out_splits=len(output_split_sizes),
            num_src_indices=len(src_indices),
        )
        handle = cached
    else:
        in_splits, out_splits = _scale_splits(
            "group_reduce", input_split_sizes, output_split_sizes, align
        )
        actual_in, actual_out = sum(in_splits), sum(out_splits)
        if in_buf_tokens < actual_in:
            raise RuntimeError(
                f"input[0].size(0) ({in_buf_tokens}) must be >= sum(input_split_sizes) ({actual_in})"
            )
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(group, buf_name)
        local_meta = (
            out_splits,
            in_splits,
            [[int(r) for r in srcs] for srcs in src_indices],
            [int(r) for r in dst_index],
        )
        handle = _gather_symm_handle(
            group, symm_buf.world_size, actual_out, in_buf_tokens, local_meta
        )

    if in_buf_tokens < actual_in:
        raise RuntimeError(
            f"input[0].size(0) ({in_buf_tokens}) must be >= sum(input_split_sizes) ({actual_in})"
        )

    outs, eff_out_lse, _ = _resolve_padded_outputs(
        xs,
        outs,
        out_seqlen,
        actual_out,
        zero_copy=False,
        use_lse=is_lse,
        in_lse=input_lse,
        out_lse=output_lse,
    )
    res = symm_buf.group_reduce(
        inputs=xs,
        handle=handle,
        outputs=outs,
        reduce_op=reduce_op,
        acc_reduce=acc_reduce,
        comm_dtype=comm_dtype,
        input_lse=input_lse if is_lse else None,
        output_lse=eff_out_lse,
        async_op=async_op,
        force_sm_send=force_sm,
        kernel_barrier=kernel_barrier,
        deterministic=bool(deterministic),
        defer_epilogue=defer_epilogue,
    )
    return _finalize_symm_call(res, handle, in_buf_tokens, hdict)
