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

from magi_attention import env
from magi_attention.comm.work import WorkWithPostProcessFn
from magi_attention.common.enum import (
    GroupReduceOp,
    GrpCollBufferName,
    NativeGrpCollImpl,
)
from magi_attention.utils import nvtx

from ._a2av_grpcoll_impl import a2av_group_cast_impl, a2av_group_reduce_impl
from ._group_collective_hier import hier_group_cast_impl, hier_group_reduce_impl
from ._native_grpcoll_impl import native_group_cast_impl, native_group_reduce_impl
from ._symm_grpcoll_impl import symm_group_cast_impl, symm_group_reduce_impl

if TYPE_CHECKING:
    from magi_attention.magi_attn_ext import KernelBarrier

__all__ = [
    "group_cast",
    "group_reduce",
]


# ------------------        group cast       ------------------ #


# Host meta interface
@overload
def group_cast(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    input_ready_event: torch.cuda.Event | None = None,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


# Device meta interface
@overload
def group_cast(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    input_ready_event: torch.cuda.Event | None = None,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


@torch.no_grad
@nvtx.instrument
def group_cast(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    input_ready_event: torch.cuda.Event | None = None,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    """Group cast interface

    Args:
        input (torch.Tensor | list[torch.Tensor]): input tensor (or list of 1..3 tensors
            sharing ``input_seqlen`` on native backends) with shape [input_seqlen, ...]
        output (torch.Tensor | list[torch.Tensor] | None): output tensor buffer (or list of
            matching buffers) with shape [output_seqlen, ...],
            or None to let the function allocate the output buffer itself

        input_split_sizes (list[int] | torch.Tensor):
            the 1D size list / tensor to split the input tensor,
            where sum(input_split_sizes) == input_seqlen

        output_split_sizes (list[int] | torch.Tensor):
            the 1D size list / tensor to split the output tensor,
            where sum(output_split_sizes) == output_seqlen, except that:
            if the seqlen of output buffer is not accurately known but has a maximum value,
            we actually allow sum(output_split_sizes) < output_seqlen,
            where the right-padded entries in the output buffer are ignored,
            which is helpful in some cases to avoid GPU-CPU sync

        dst_indices (list[list[int]] | torch.Tensor):
            the 2D destination rank indices list / tensor for each input split to send to,

            NOTE:
                1. if dst_indices is a 2D list, then len(dst_indices) == len(input_split_sizes),
                and dst_indices[i] is a list of distinct, valid destination ranks for the i-th input split to send to
                2. if dst_indices is a 2D tensor, then dst_indices.shape == [len(input_split_sizes), world_size],
                and dst_indices[i, :] indicates the distinct destination ranks for the i-th input split to send to
                where the right-padded entries should be filled with ``-1``

        src_index (list[int] | torch.Tensor):
            the 1D source rank index list / tensor for each output split to receive from,
            where len(src_index) == len(output_split_sizes)

            NOTE:
                1. the order of the output splits are "stable",
                i.e. the ones from the same source will be in the same order as the input splits
                2. if the length of src_index is not accurately known but has a maximum value,
                we actually allow src_index to be right-padded with invalid ``world_size``,
                where the corr. entries in the output_split_sizes are also supposed to be right-padded with ``0``,
                which is helpful in some cases to avoid GPU-CPU sync

        group (dist.ProcessGroup): the process group to comm
        async_op (bool): whether to use async op. Defaults to ``False``
        cast_lse (bool): whether to cast the log-sum-exp tensor along with the input tensor. Defaults to ``False``.

        input_lse (torch.Tensor | None): the log-sum-exp tensor w.r.t. the input tensor,
            only required and used when ``cast_lse`` is ``True``,
        output_lse (torch.Tensor | None): the log-sum-exp tensor w.r.t. the output tensor,
            only used when ``cast_lse`` is ``True``: required by the ``all2all_v`` backend,
            must be ``None`` in ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` ``zero_copy=True`` mode,
            and is otherwise optional on ``MAGI_ATTENTION_NATIVE_GRPCOLL=1`` and ``symm`` copy mode
            (``zero_copy=False``), where it is allocated automatically when ``None``

            NOTE:
                1. the input/output lse tensors can have different dtypes from the ones of input/output tensors:
                ``float32`` and ``float64`` are supported by the ``all2all_v`` backend and
                ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``, while ``MAGI_ATTENTION_NATIVE_GRPCOLL=1`` supports ``float32``.
                2. the shapes of input/output lse tensors must be 2D ``[seqlen, num_heads]`` under
                ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` (or 3D ``[seqlen, num_heads, head_dim]`` / 2D ``[seqlen, num_heads]``
                depending on backend), aligned with the token dimension of input/output tensors.
                3. when ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` and ``zero_copy=True``, the returned
                ``GrpCollSymmCastResult`` holds a lease on a symmetric receive slot whose tensor views remain valid
                until ``work.release(stream=...)`` is called after all consumer stream reads complete.

        zero_copy (bool): when ``True`` (supported exclusively by ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``),
            returns zero-copy tensor views directly into the symmetric receive slot rather than copying
            into an output buffer. Defaults to ``False``.
        buffer_name (str | GrpCollBufferName | None): named communication buffer selector. Under
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``, ``None`` maps to ``GrpCollBufferName.GroupCastDefault``.
            Defaults to ``None``.
        kernel_barrier (KernelBarrier | None): optional device-side kernel barrier arrived at by the
            communication launch. Defaults to ``None``.
        input_ready_event (torch.cuda.Event | None): optional pre-recorded CUDA event signaling that
            input tensors are ready for consumption (supported exclusively when
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` and hierarchical comm is disabled). When provided,
            ``comm_stream`` waits on this pre-recorded CUDA event instead of recording a fresh
            per-call ``slot_ev_in_`` fence on ``caller_stream`` in ``zero_copy=True`` mode
            (while non-zero-copy calls still fence ``caller_stream`` to protect ``CUDACachingAllocator``
            output buffers). Defaults to ``None``.
        kwargs: additional keyword arguments, varying from different implementations
            (e.g. passing a shared ``native_grpcoll_handle_dict`` caches ``GrpCollSymmHandle`` across calls so
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` avoids repeating ``dist.all_gather_object`` host metadata setup
            on ``async_op=True`` hot paths)

    Returns:
        work_with_post_process_fn (WorkWithPostProcessFn): async work with the post-process function
    """

    if env.comm.is_hierarchical_comm_enable():
        if isinstance(input, list) or isinstance(output, list):
            raise NotImplementedError(
                "Multi-tensor list input/output is not supported with hierarchical group_cast"
            )
        if zero_copy:
            raise ValueError(
                "zero_copy=True is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm and hierarchical comm is disabled"
            )
        if input_ready_event is not None:
            raise ValueError(
                "input_ready_event is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm and hierarchical comm is disabled"
            )
        return hier_group_cast_impl(
            input_tensor=input,
            output_tensor=output,
            input_split_sizes=input_split_sizes,
            output_split_sizes=output_split_sizes,
            dst_indices=dst_indices,
            src_index=src_index,
            group=group,
            async_op=async_op,
            cast_lse=cast_lse,
            input_lse=input_lse,
            output_lse=output_lse,
            buffer_name=buffer_name,
            kernel_barrier=kernel_barrier,
            **kwargs,
        )

    match env.comm.native_grpcoll_impl():
        case NativeGrpCollImpl.SYMM:
            symm_buffer_name: str | GrpCollBufferName = (
                GrpCollBufferName.GroupCastDefault
                if buffer_name is None
                else buffer_name
            )
            return symm_group_cast_impl(
                input=input,
                output=output,
                input_split_sizes=input_split_sizes,
                output_split_sizes=output_split_sizes,
                dst_indices=dst_indices,
                src_index=src_index,
                group=group,
                async_op=async_op,
                cast_lse=cast_lse,
                input_lse=input_lse,
                output_lse=output_lse,
                zero_copy=zero_copy,
                buffer_name=symm_buffer_name,
                kernel_barrier=kernel_barrier,
                input_ready_event=input_ready_event,
                **kwargs,
            )
        case NativeGrpCollImpl.V1:
            if zero_copy:
                raise ValueError(
                    "zero_copy=True is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm"
                )
            if input_ready_event is not None:
                raise ValueError(
                    "input_ready_event is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm"
                )
            v1_buffer_name: str | GrpCollBufferName = (
                "default" if buffer_name is None else buffer_name
            )
            return native_group_cast_impl(
                input=input,
                output=output,
                input_split_sizes=input_split_sizes,
                output_split_sizes=output_split_sizes,
                dst_indices=dst_indices,
                src_index=src_index,
                group=group,
                async_op=async_op,
                cast_lse=cast_lse,
                input_lse=input_lse,
                output_lse=output_lse,
                buffer_name=v1_buffer_name,
                kernel_barrier=kernel_barrier,
                **kwargs,
            )
        case None:
            pass

    if zero_copy:
        raise ValueError(
            "zero_copy=True is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm"
        )
    if input_ready_event is not None:
        raise ValueError(
            "input_ready_event is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm"
        )
    if isinstance(input, list) or isinstance(output, list):
        raise NotImplementedError(
            "Multi-tensor list input/output is not supported by the all2all_v group_cast fallback"
        )

    # fall back to the a2a-v implementation
    return a2av_group_cast_impl(
        input=input,
        output=output,
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
        dst_indices=dst_indices,
        src_index=src_index,
        group=group,
        async_op=async_op,
        cast_lse=cast_lse,
        input_lse=input_lse,
        output_lse=output_lse,
        buffer_name=buffer_name,
        kernel_barrier=kernel_barrier,
        **kwargs,
    )


# ------------------        group reduce       ------------------ #


# Host meta interface
@overload
def group_reduce(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


# Device meta interface
@overload
def group_reduce(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    ...


@torch.no_grad
@nvtx.instrument
def group_reduce(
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
    zero_copy: bool = False,
    buffer_name: str | GrpCollBufferName | None = None,
    kernel_barrier: KernelBarrier | None = None,
    deterministic: bool = False,
    **kwargs: Any,
) -> WorkWithPostProcessFn:
    """Group reduce interface

    Args:
        input (torch.Tensor | list[torch.Tensor]): input tensor (or list of tensors
            sharing ``input_seqlen`` on native backends) with shape [input_seqlen, ...]
        output (torch.Tensor | list[torch.Tensor] | None): output tensor buffer (or list of
            matching buffers) with shape [output_seqlen, ...],
            or None to let the function allocate the output buffer itself

        input_split_sizes (list[int] | torch.Tensor):
            the 1D size list / tensor to split the input tensor,
            where sum(input_split_sizes) == input_seqlen, except that:
            if the seqlen of input buffer is not accurately known but has a maximum value,
            we actually allow sum(input_split_sizes) < input_seqlen,
            where the right-padded entries in the input buffer are ignored,
            which is helpful in some cases to avoid GPU-CPU sync

        output_split_sizes (list[int] | torch.Tensor):
            the 1D size list / tensor to split the output tensor,
            where sum(output_split_sizes) == output_seqlen (or ``sum(output_split_sizes) <= output_seqlen``
            under ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``, where right-padded trailing rows in ``output`` or
            ``output_seqlen`` are left untouched to avoid GPU-CPU sync)

        dst_index (list[int] | torch.Tensor):
            the 1D destination rank index list / tensor for each input split to send to,
            where len(dst_index) == len(input_split_sizes)

            NOTE:
                1. the order of the input splits are "stable",
                i.e. the ones to the same destination will be in the same order as the input splits
                2. if the length of dst_index is not accurately known but has a maximum value,
                we actually allow dst_index to be right-padded with invalid ``world_size``,
                where the corr. entries in the input_split_sizes are also supposed to be right-padded with ``0``,
                which is helpful in some cases to avoid GPU-CPU sync

        src_indices (list[list[int]] | torch.Tensor):
            the 2D source rank indices list / tensor for each output split to reduce from,

            NOTE:
                1. if src_indices is a 2D list, then len(src_indices) == len(output_split_sizes),
                and src_indices[i] is a list of distinct, valid source ranks for the i-th output split to reduce from
                2. if src_indices is a 2D tensor, then src_indices.shape == [len(output_split_sizes), world_size],
                and src_indices[i, :] indicates the distinct source ranks for the i-th output split to reduce from
                where the right-padded entries should be filled with ``-1``
                3. since any reduce operation satisfies the commutative property,
                the order to reduce to the same output split does not matter, except for numerical errors

        group (dist.ProcessGroup): the process group to comm
        async_op (bool): whether to use async op. Defaults to ``False``
        reduce_op (GroupReduceOp): the reduce operation to use. Defaults to "sum"
            - "sum": sum reduction
            - "avg": average reduction
            - "lse": log-sum-exp weighted average reduction, with lse correction

            NOTE:
                if reduce_op is "lse", the user is required to pass ``input_lse`` (and ``output_lse`` when
                ``acc_reduce=True``, which ``all2all_v`` always requires; when ``acc_reduce=False``,
                ``output_lse`` is optional on ``MAGI_ATTENTION_NATIVE_GRPCOLL=1`` and
                ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` and allocated automatically if omitted), with
                input/output shaped ``[seqlen, num_heads, head_dim]`` and input_lse/output_lse shaped
                ``[seqlen, num_heads]``

        acc_reduce (bool): whether to accumulate the reduction to the given output buffer. Defaults to ``True``.

            NOTE:
                if False, the output will be overwritten and the initial value will be ignored.
                Otherwise, the output buffer must be given and the initial value will be accumulated
                w.r.t. the reduction operation according to the ``reduce_op``.

        comm_dtype (torch.dtype | None): the communication dtype. Defaults to `input.dtype` if not given.

        input_lse (torch.Tensor | None): the log-sum-exp tensor for the input tensor,
            only required and used if reduce_op is "lse"
        output_lse (torch.Tensor | None): the log-sum-exp tensor for the output tensor,
            only used when ``reduce_op`` is ``"lse"``: required when ``acc_reduce=True`` (which
            ``all2all_v`` always requires), and optional when ``acc_reduce=False`` on
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=1`` and ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` (allocated
            automatically if omitted)

            NOTE:
                1. the input/output lse tensors can have different dtypes from the ones of input/output tensors:
                ``float32`` and ``float64`` are supported by the ``all2all_v`` backend and
                ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``, while ``MAGI_ATTENTION_NATIVE_GRPCOLL=1`` supports ``float32``.
                2. the shapes of input/output lse tensors must be 2D ``[seqlen, num_heads]`` aligned with the token
                and head dimensions of input/output tensors (with right-padded ``seqlen`` allowed when matching
                right-padded ``input`` / ``output`` buffers under ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``).

        zero_copy (bool): not supported by ``group_reduce``; passing ``True`` raises ``ValueError``.
            Defaults to ``False``.
        buffer_name (str | GrpCollBufferName | None): named communication buffer selector. Under
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm``, ``None`` maps to ``GrpCollBufferName.GroupReduceDefault``.
            Defaults to ``None``.
        kernel_barrier (KernelBarrier | None): optional device-side kernel barrier arrived at by the
            communication launch. Defaults to ``None``.
        input_ready_event (torch.cuda.Event | None): optional pre-recorded CUDA event signaling that
            input tensors are ready for consumption (supported exclusively when
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` and hierarchical comm is disabled). When provided,
            ``comm_stream`` waits on this pre-recorded CUDA event instead of recording a fresh
            per-call ``slot_ev_in_`` fence on ``caller_stream`` in ``zero_copy=True`` mode
            (while non-zero-copy calls still fence ``caller_stream`` to protect ``CUDACachingAllocator``
            output buffers). Defaults to ``None``.
        kwargs: additional keyword arguments, varying from different implementations
            (e.g. passing a shared ``native_grpcoll_handle_dict`` caches ``GrpCollSymmHandle`` across calls so
            ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` avoids repeating ``dist.all_gather_object`` host metadata setup
            on ``async_op=True`` hot paths)

    Returns:
        work_with_post_process_fn (WorkWithPostProcessFn): async work with the post-process function
    """

    if zero_copy:
        raise ValueError("zero_copy=True is not supported by group_reduce")

    if env.comm.is_hierarchical_comm_enable():
        if isinstance(input, list) or isinstance(output, list):
            raise NotImplementedError(
                "Multi-tensor list input/output is not supported with hierarchical group_reduce"
            )
        return hier_group_reduce_impl(
            input_tensor=input,
            output_tensor=output,
            input_split_sizes=input_split_sizes,
            output_split_sizes=output_split_sizes,
            dst_index=dst_index,
            src_indices=src_indices,
            group=group,
            async_op=async_op,
            reduce_op=reduce_op,
            acc_reduce=acc_reduce,
            comm_dtype=comm_dtype,
            input_lse=input_lse,
            output_lse=output_lse,
            buffer_name=buffer_name,
            kernel_barrier=kernel_barrier,
            deterministic=deterministic,
            **kwargs,
        )

    match env.comm.native_grpcoll_impl():
        case NativeGrpCollImpl.SYMM:
            symm_buffer_name: str | GrpCollBufferName = (
                GrpCollBufferName.GroupReduceDefault
                if buffer_name is None
                else buffer_name
            )
            return symm_group_reduce_impl(
                input=input,
                output=output,
                input_split_sizes=input_split_sizes,
                output_split_sizes=output_split_sizes,
                dst_index=dst_index,
                src_indices=src_indices,
                group=group,
                async_op=async_op,
                reduce_op=reduce_op,
                acc_reduce=acc_reduce,
                comm_dtype=comm_dtype,
                input_lse=input_lse,
                output_lse=output_lse,
                buffer_name=symm_buffer_name,
                kernel_barrier=kernel_barrier,
                deterministic=deterministic,
                **kwargs,
            )
        case NativeGrpCollImpl.V1:
            v1_buffer_name: str | GrpCollBufferName = (
                "default" if buffer_name is None else buffer_name
            )
            return native_group_reduce_impl(
                input=input,
                output=output,
                input_split_sizes=input_split_sizes,
                output_split_sizes=output_split_sizes,
                dst_index=dst_index,
                src_indices=src_indices,
                group=group,
                async_op=async_op,
                reduce_op=reduce_op,
                acc_reduce=acc_reduce,
                comm_dtype=comm_dtype,
                input_lse=input_lse,
                output_lse=output_lse,
                buffer_name=v1_buffer_name,
                kernel_barrier=kernel_barrier,
                **kwargs,
            )
        case None:
            pass

    if isinstance(input, list) or isinstance(output, list):
        raise NotImplementedError(
            "Multi-tensor list input/output is not supported by the all2all_v group_reduce fallback"
        )

    # fall back to the original a2a-v implementation
    return a2av_group_reduce_impl(
        input=input,
        output=output,
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
        dst_index=dst_index,
        src_indices=src_indices,
        group=group,
        async_op=async_op,
        reduce_op=reduce_op,
        acc_reduce=acc_reduce,
        comm_dtype=comm_dtype,
        input_lse=input_lse,
        output_lse=output_lse,
        buffer_name=buffer_name,
        kernel_barrier=kernel_barrier,
        deterministic=deterministic,
        **kwargs,
    )
