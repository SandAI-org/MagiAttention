# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import torch
import torch.distributed as dist

from magi_attention import env
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.work import WorkWithPostProcessFn
from magi_attention.common.enum import GrpCollBufferName
from magi_attention.meta.collection.comm_meta import (
    A2AVBasedGroupCollectiveArg,
    GroupCollectiveArg,
    GroupCollectiveEntry,
    ZeroCTACollectiveArg,
)

from .backends import MSAv1Property, MSAv2Property
from .types import MsaCalcMeta, MsaCommMeta, MsaKernelBackend

MsaGroupCollectiveArg: TypeAlias = GroupCollectiveArg


@dataclass(frozen=True)
class MsaGroupCastWork:
    output: torch.Tensor
    work: WorkWithPostProcessFn | None
    dtype: torch.dtype | None = None
    shape: torch.Size | None = None


@dataclass(frozen=True)
class MsaGroupReduceWork:
    output: torch.Tensor
    work: WorkWithPostProcessFn | None


def _base_arg_kwargs(arg: GroupCollectiveArg) -> dict:
    return dict(
        input_split_size_list=list(arg.input_split_size_list),
        output_split_size_list=list(arg.output_split_size_list),
        dst_indices_list=[list(indices) for indices in arg.dst_indices_list],
        src_index_list=list(arg.src_index_list),
        rank=arg.rank,
        world_size=arg.world_size,
        group=arg.group,
        device_mesh=arg.device_mesh,
        deterministic=arg.deterministic,
        split_alignment=arg.split_alignment,
        hierarchy_meta=arg.hierarchy_meta,
    )


def _packed_hierarchy_meta(
    hierarchy_meta: tuple[GroupCollectiveEntry, ...] | None,
    world_size: int,
    packed_times: int,
) -> tuple[GroupCollectiveEntry, ...] | None:
    if hierarchy_meta is None:
        return None

    input_sizes = [0] * world_size
    output_sizes = [0] * world_size
    for entry in hierarchy_meta:
        input_sizes[entry.owner] = max(
            input_sizes[entry.owner], entry.input_start + entry.n_tokens
        )
        for consumer, output_start in entry.output_rank_starts:
            output_sizes[consumer] = max(
                output_sizes[consumer], output_start + entry.n_tokens
            )

    return tuple(
        GroupCollectiveEntry(
            owner=entry.owner,
            input_start=entry.input_start + pack_id * input_sizes[entry.owner],
            n_tokens=entry.n_tokens,
            output_rank_starts=tuple(
                (
                    consumer,
                    output_start + pack_id * output_sizes[consumer],
                )
                for consumer, output_start in entry.output_rank_starts
            ),
        )
        for pack_id in range(packed_times)
        for entry in hierarchy_meta
    )


def _packed_arg_kwargs(arg: GroupCollectiveArg, packed_times: int) -> dict:
    kwargs = _base_arg_kwargs(arg)
    for name in (
        "input_split_size_list",
        "output_split_size_list",
        "dst_indices_list",
        "src_index_list",
    ):
        kwargs[name] *= packed_times
    kwargs["hierarchy_meta"] = _packed_hierarchy_meta(
        arg.hierarchy_meta,
        arg.world_size,
        packed_times,
    )
    return kwargs


def _zero_cta_element_size(calc_meta: MsaCalcMeta) -> int:
    return (
        torch.float32.itemsize
        if calc_meta.high_precision_reduce
        else torch.bfloat16.itemsize
    )


def _init_a2av_arg(
    host_arg: GroupCollectiveArg, *, packed_times: int = 1
) -> A2AVBasedGroupCollectiveArg:
    assert (
        not env.comm.is_native_grpcoll_enable()
    ), "MSA does not support native grpcoll"
    kwargs = _base_arg_kwargs(host_arg)
    if env.comm.is_hierarchical_comm_enable() and host_arg.device_mesh is None:
        raise RuntimeError("hierarchical MSA group collectives require a DeviceMesh")
    return A2AVBasedGroupCollectiveArg(
        **kwargs,
        packed_times=packed_times,
        reduce_op="sum",
        init_group_reduce=True,
    )


def _init_msa_group_collective_arg(
    comm_meta: MsaCommMeta,
    calc_meta: MsaCalcMeta,
    *,
    packed_times: int,
    runtime_slot: int,
) -> MsaGroupCollectiveArg | None:
    if packed_times < 1:
        raise ValueError("packed_times must be positive")
    if runtime_slot < 0:
        raise ValueError("runtime_slot must be non-negative")
    if comm_meta.cp_size == 1:
        return None
    if comm_meta.group_collective_arg is None:
        raise ValueError("distributed MSA metadata has no group collective plan")

    if env.comm.is_zero_cta_comm_enable():
        # Index-K and sparse KV share one runtime. Both plans must use the
        # same slot stride and reserve enough space for the largest payload.
        if (
            getattr(calc_meta, "kernel_backend", MsaKernelBackend.MSAV2)
            is MsaKernelBackend.MSAV1
        ):
            capacity_packed_times = 2
            max_per_token_elements = max(
                MSAv1Property.NUM_INDEX_K_HEADS * MSAv1Property.INDEX_HEAD_DIM,
                MSAv1Property.NUM_KV_HEADS * MSAv1Property.HEAD_DIM,
            )
        else:
            capacity_packed_times = 1
            max_per_token_elements = MSAv2Property.NUM_KV_HEADS * max(
                MSAv2Property.INDEX_HEAD_DIM, MSAv2Property.HEAD_DIM_QK
            )
        max_per_token_bytes = max_per_token_elements * _zero_cta_element_size(calc_meta)
        arg_kwargs = (
            _base_arg_kwargs(comm_meta.group_collective_arg)
            if packed_times == 1
            else _packed_arg_kwargs(comm_meta.group_collective_arg, packed_times)
        )
        return ZeroCTACollectiveArg(
            **arg_kwargs,
            max_per_peer_slot=(
                comm_meta.max_total_seq_len // comm_meta.cp_size * capacity_packed_times
            ),
            max_per_token_bytes=max_per_token_bytes,
            runtime_slot=runtime_slot,
        )
    return _init_a2av_arg(
        comm_meta.group_collective_arg,
        packed_times=packed_times,
    )


def init_msa_index_k_group_collective_arg(
    comm_meta: MsaCommMeta,
    calc_meta: MsaCalcMeta,
    *,
    runtime_slot: int,
) -> MsaGroupCollectiveArg | None:
    return _init_msa_group_collective_arg(
        comm_meta,
        calc_meta,
        packed_times=1,
        runtime_slot=runtime_slot,
    )


def init_msa_kv_group_collective_arg(
    comm_meta: MsaCommMeta,
    calc_meta: MsaCalcMeta,
    index_k_collective_arg: MsaGroupCollectiveArg | None,
    *,
    runtime_slot: int,
) -> MsaGroupCollectiveArg | None:
    if runtime_slot < 0:
        raise ValueError("runtime_slot must be non-negative")
    backend = getattr(calc_meta, "kernel_backend", MsaKernelBackend.MSAV2)
    if backend is MsaKernelBackend.MSAV1:
        packed_times = 2
    else:
        if comm_meta.cp_size == 1:
            return None
        # A2AV uses identical routing metadata for index-K and shared-KV, so it
        # does not need a second prepared collective arg. Runtime slots only
        # apply to the zero-CTA backend.
        if not env.comm.is_zero_cta_comm_enable():
            if index_k_collective_arg is None:
                raise RuntimeError("distributed MSA v2 requires collective metadata")
            return index_k_collective_arg
        packed_times = 1

    return _init_msa_group_collective_arg(
        comm_meta,
        calc_meta,
        packed_times=packed_times,
        runtime_slot=runtime_slot,
    )


def launch_group_cast_required_k(
    local_tensor: torch.Tensor,
    meta: MsaCommMeta,
    collective_arg: MsaGroupCollectiveArg | None,
    group: dist.ProcessGroup,
    *,
    packed_times: int = 1,
) -> MsaGroupCastWork:
    """Launch a required-K group-cast without waiting on the caller stream."""

    if packed_times < 1:
        raise ValueError("packed_times must be positive")
    if group.size() != meta.cp_size:
        raise ValueError("MSA CP group size does not match communication metadata")
    if group.size() == 1:
        if (
            local_tensor.shape[0] != meta.local_q_tokens * packed_times
            or local_tensor.shape[0] != meta.calc_kv_tokens * packed_times
        ):
            raise ValueError("CP1 MSA K layout is inconsistent")
        return MsaGroupCastWork(output=local_tensor, work=None)
    if collective_arg is None:
        raise RuntimeError("distributed MSA K fetch requires collective metadata")

    if not local_tensor.is_contiguous():
        raise ValueError("MSA group-cast input must be contiguous")
    logical_shape = None
    if local_tensor.ndim == 1:
        logical_shape = torch.Size((meta.calc_kv_tokens * packed_times,))
        local_tensor = local_tensor.unsqueeze(-1)
    local_bytes = local_tensor.view(torch.uint8)

    required_k = torch.empty(
        (meta.calc_kv_tokens * packed_times, *local_bytes.shape[1:]),
        dtype=torch.uint8,
        device=local_tensor.device,
    )
    cast_args = collective_arg.to_group_cast_args()
    work = group_cast(
        input=local_bytes,
        output=required_k,
        **cast_args,
        group=group,
        async_op=True,
        buffer_name=GrpCollBufferName.GroupCastDefault,
    )
    return MsaGroupCastWork(
        output=required_k,
        work=work,
        dtype=local_tensor.dtype,
        shape=logical_shape,
    )


def wait_group_cast_required_k(work: MsaGroupCastWork) -> torch.Tensor:
    output = (
        work.output if work.work is None else work.work.wait_post_process(work.output)
    )
    if work.dtype is None:
        return output
    output = output.view(work.dtype)
    return output if work.shape is None else output.view(work.shape)


def group_cast_required_k(
    local_tensor: torch.Tensor,
    meta: MsaCommMeta,
    collective_arg: MsaGroupCollectiveArg | None,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    return wait_group_cast_required_k(
        launch_group_cast_required_k(local_tensor, meta, collective_arg, group)
    )


def launch_group_reduce_required_dk(
    required_dk: torch.Tensor,
    meta: MsaCommMeta,
    collective_arg: MsaGroupCollectiveArg | None,
    group: dist.ProcessGroup,
    *,
    packed_times: int = 1,
) -> MsaGroupReduceWork:
    """Launch an input-dtype required-layout dK group-reduce without waiting."""

    if packed_times < 1:
        raise ValueError("packed_times must be positive")
    if group.size() != meta.cp_size:
        raise ValueError("MSA CP group size does not match communication metadata")
    if group.size() == 1:
        if required_dk.shape[0] != meta.local_q_tokens * packed_times:
            raise ValueError("CP1 MSA dK layout is inconsistent")
        return MsaGroupReduceWork(output=required_dk, work=None)
    if collective_arg is None:
        raise RuntimeError("distributed MSA dK reduction requires collective metadata")

    # ``acc_reduce=True`` adds every received partial to the output buffer.
    local_grad = torch.zeros(
        (meta.local_q_tokens * packed_times, *required_dk.shape[1:]),
        dtype=required_dk.dtype,
        device=required_dk.device,
    )
    reduce_args = collective_arg.to_group_reduce_args()
    work = group_reduce(
        input=required_dk,
        output=local_grad,
        **reduce_args,
        group=group,
        async_op=True,
        acc_reduce=True,
        buffer_name=GrpCollBufferName.GroupCastDefault,
    )
    return MsaGroupReduceWork(output=local_grad, work=work)


def wait_group_reduce_required_dk(work: MsaGroupReduceWork) -> torch.Tensor:
    return (
        work.output if work.work is None else work.work.wait_post_process(work.output)
    )


def group_reduce_required_dk(
    required_dk: torch.Tensor,
    meta: MsaCommMeta,
    collective_arg: MsaGroupCollectiveArg | None,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    return wait_group_reduce_required_dk(
        launch_group_reduce_required_dk(required_dk, meta, collective_arg, group)
    )


__all__ = [
    "MsaGroupCastWork",
    "MsaGroupCollectiveArg",
    "MsaGroupReduceWork",
    "group_cast_required_k",
    "group_reduce_required_dk",
    "init_msa_index_k_group_collective_arg",
    "init_msa_kv_group_collective_arg",
    "launch_group_cast_required_k",
    "launch_group_reduce_required_dk",
    "wait_group_cast_required_k",
    "wait_group_reduce_required_dk",
]
