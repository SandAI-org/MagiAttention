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

import importlib
import importlib.util
import math
import sys
import weakref
from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Protocol, cast

import torch
import torch.distributed as dist

from magi_attention import env
from magi_attention.comm.work import GeneralWork, WorkWithPostProcessFn
from magi_attention.common.enum import GroupReduceOp

from ._config import GrpCollConfig
from ._handle import GrpCollSymmHandle

if TYPE_CHECKING:
    import magi_attention.magi_attn_comm_symm as symm
    from magi_attention.magi_attn_ext import KernelBarrier

_SYMM_EXT_MODULE_NAME = "magi_attention.magi_attn_comm_symm"
_UNSET = object()


class SymmCommExtension(Protocol):
    """Static interface protocol mirroring the optional ``magi_attn_comm_symm`` extension."""

    kNumBuffers: int
    kMaxSlots: int
    kDataUnitBytes: int
    kMaxDebugWaitTimeoutMs: int
    TransferPlan: type[symm.TransferPlan]
    PreStagedDescriptors: type[symm.PreStagedDescriptors]
    PooledCudaEvent: type[symm.PooledCudaEvent]
    SymmContext: type[symm.SymmContext]
    SymmBuffer: type[symm.SymmBuffer]

    def compile_group_cast_plan(
        self,
        rank: int,
        world_size: int,
        input_split_sizes_per_rank: Sequence[Sequence[int]],
        output_split_sizes_per_rank: Sequence[Sequence[int]],
        dst_indices_per_rank: Sequence[Sequence[Sequence[int]]],
        src_index_per_rank: Sequence[Sequence[int]],
        input_tb: Sequence[int],
        comm_tb: Sequence[int] | None = None,
        output_tb: Sequence[int] | None = None,
        num_heads: int = 0,
        lse_elem_bytes: int = 0,
    ) -> symm.TransferPlan:
        ...

    def compile_group_reduce_plan(
        self,
        rank: int,
        world_size: int,
        input_split_sizes_per_rank: Sequence[Sequence[int]],
        output_split_sizes_per_rank: Sequence[Sequence[int]],
        dst_index_per_rank: Sequence[Sequence[int]],
        src_indices_per_rank: Sequence[Sequence[Sequence[int]]],
        input_tb: Sequence[int],
        comm_tb: Sequence[int] | None = None,
        output_tb: Sequence[int] | None = None,
        num_heads: int = 0,
        lse_elem_bytes: int = 0,
        requires_dtype_cast: bool = False,
    ) -> symm.TransferPlan:
        ...


if TYPE_CHECKING:
    _SYMM_EXTENSION_CHECK: SymmCommExtension = symm


def load_symm_comm_extension() -> SymmCommExtension:
    # DEVIATION: dynamic module lookup via importlib for optional compiled extension
    # Reason: setup.py skips building magi_attn_comm_symm when PyTorch NCCL < 2.30.4 or CUDA build is skipped
    # Mitigation: target module is magi_attention.magi_attn_comm_symm (verified against SymmCommExtension above)
    cached = sys.modules.get(_SYMM_EXT_MODULE_NAME, _UNSET)
    if isinstance(cached, ModuleType):
        return cast(SymmCommExtension, cached)
    if cached is None or importlib.util.find_spec(_SYMM_EXT_MODULE_NAME) is None:
        raise RuntimeError(
            "The `magi_attn_comm_symm` extension module is not available."
        ) from ModuleNotFoundError(
            f"No module named {_SYMM_EXT_MODULE_NAME!r}",
            name=_SYMM_EXT_MODULE_NAME,
        )
    return cast(SymmCommExtension, importlib.import_module(_SYMM_EXT_MODULE_NAME))


__all__ = [
    "SymmCommExtension",
    "SymmEventWork",
    "GrpCollSymmCastResult",
    "SymmGrpCollBuffer",
    "load_symm_comm_extension",
]


class SymmEventWork(GeneralWork):
    """Stream-wait adapter wrapping a leased ``PooledCudaEvent`` into ``GeneralWork``."""

    def __init__(self, event: symm.PooledCudaEvent | None = None) -> None:
        self._event: symm.PooledCudaEvent | None = event
        super().__init__(work=None)

    def wait(self) -> None:
        if self._event is not None:
            ev = self._event
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            ev.wait(stream_ptr)
            ev.release()
            self._event = None


class GrpCollSymmCastResult(WorkWithPostProcessFn):
    """Completion handle for symmetric ``group_cast`` supporting explicit zero-copy slot release."""

    def __init__(
        self,
        work: GeneralWork | None,
        post_process_fn: Callable[..., Any],
        async_op: bool,
        symm_buffer: symm.SymmBuffer | None,
        slot_idx: int,
        epoch: int,
        zero_copy: bool,
        device_id: int,
    ) -> None:
        self._symm_buffer: symm.SymmBuffer | None = symm_buffer
        self._slot_idx: int = int(slot_idx)
        self._epoch: int = int(epoch)
        self._zero_copy: bool = bool(zero_copy)
        self._device_id: int = int(device_id)
        self._released: bool = False
        super().__init__(
            work=work,
            post_process_fn=post_process_fn,
            async_op=async_op,
        )

    @property
    def slot_idx(self) -> int:
        return self._slot_idx

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def zero_copy(self) -> bool:
        return self._zero_copy

    @property
    def is_released(self) -> bool:
        return self._released

    def release(self, stream: torch.cuda.Stream | None = None) -> None:
        """Release a zero-copy receive slot on ``stream`` (defaults to ``torch.cuda.current_stream()``).

        Any consumer work reading the returned zero-copy tensor views on streams other than ``stream``
        must be ordered before ``stream`` prior to calling ``release(stream=...)``.
        """
        if not self._zero_copy:
            raise RuntimeError(
                "GrpCollSymmCastResult.release() is only valid when zero_copy=True"
            )
        if self._released or self._symm_buffer is None:
            raise RuntimeError(
                f"Duplicate release() on GrpCollSymmCastResult "
                f"(slot_idx={self._slot_idx}, epoch={self._epoch})"
            )

        target_stream = torch.cuda.current_stream() if stream is None else stream
        expected_dev = self._device_id
        if target_stream.device_index != expected_dev:
            raise RuntimeError(
                f"release stream device_index ({target_stream.device_index}) "
                f"does not match SymmContext device_id ({expected_dev})"
            )
        stream_ptr = int(target_stream.cuda_stream)
        if stream_ptr == 0 and torch.cuda.current_device() != expected_dev:
            with torch.cuda.device(expected_dev):
                self._symm_buffer.release_slot(self._slot_idx, self._epoch, stream_ptr)
        else:
            self._symm_buffer.release_slot(self._slot_idx, self._epoch, stream_ptr)
        self._released = True


class SymmGrpCollBuffer:
    """Multi-slot symmetric-memory buffer wrapper with weakref-guarded ``TransferPlan`` caching."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        ctx: symm.SymmContext,
        buf_idx: int,
        num_slots: int,
        config: GrpCollConfig | None = None,
    ) -> None:
        # DEVIATION: GrpCollConfig V1 ring-channel sizing fields are unused by SymmGrpCollBuffer.
        # Reason: SymmGrpCollBuffer receives GrpCollConfig.symm_num_slots via GrpCollBufferMgr.get_symm_buffer()
        # and sizes symmetric windows via ensure_window_capacity(), while V1 ring fields apply only to GrpCollBuffer.
        # Recovery: grpcoll_buffer_mgr.get_config(group) returns the unmodified GrpCollConfig.
        del config
        self._group: dist.ProcessGroup = group
        self._ctx: symm.SymmContext = ctx
        self._buf_idx: int = int(buf_idx)
        self._num_slots: int = int(num_slots)
        self._rank: int = int(ctx.group_rank)
        self._world_size: int = int(ctx.group_size)
        self._device_id: int = int(ctx.device_id)
        self._symm: SymmCommExtension = load_symm_comm_extension()
        self._data_unit_bytes: int = int(self._symm.kDataUnitBytes)
        self._buffer: symm.SymmBuffer = self._symm.SymmBuffer(
            ctx, self._buf_idx, self._num_slots
        )
        self._plan_cache: dict[
            int,
            tuple[
                weakref.ReferenceType[GrpCollSymmHandle],
                dict[
                    tuple[Any, ...],
                    tuple[symm.TransferPlan, symm.PreStagedDescriptors],
                ],
            ],
        ] = {}

    @property
    def group(self) -> dist.ProcessGroup:
        return self._group

    @property
    def context(self) -> symm.SymmContext:
        return self._ctx

    @property
    def native_buffer(self) -> symm.SymmBuffer:
        return self._buffer

    @property
    def buf_idx(self) -> int:
        return self._buf_idx

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def epoch(self) -> int:
        return int(self._buffer.epoch)

    @property
    def slot_stride_bytes(self) -> int:
        return int(self._buffer.slot_stride_bytes)

    def ensure_window_capacity(self, min_slot_bytes: int) -> int:
        """Ensure each slot in this buffer's symmetric window can hold ``min_slot_bytes`` bytes."""
        if min_slot_bytes < 0:
            raise ValueError(f"min_slot_bytes must be >= 0, got {min_slot_bytes}")
        return int(self._buffer.ensure_capacity(int(min_slot_bytes)))

    def ensure_direct_output_pool(self, min_bytes: int) -> torch.Tensor:
        """Ensure this buffer's direct symmetric output pool holds at least ``min_bytes`` bytes.

        Growing the pool deregisters the previous window and invalidates tensor views returned by
        earlier smaller calls.
        """
        if min_bytes <= 0:
            raise ValueError(f"min_bytes must be > 0, got {min_bytes}")
        return self._buffer.ensure_direct_output_pool(int(min_bytes))

    def mark_direct_output_pool_consumed(
        self, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Record a completion event on ``stream`` after consumers finish reading the direct output pool."""
        target_stream = torch.cuda.current_stream() if stream is None else stream
        expected_dev = self._device_id
        if target_stream.device_index != expected_dev:
            raise RuntimeError(
                f"mark_direct_output_pool_consumed stream device_index ({target_stream.device_index}) "
                f"does not match SymmContext device_id ({expected_dev})"
            )
        stream_ptr = int(target_stream.cuda_stream)
        if stream_ptr == 0 and torch.cuda.current_device() != expected_dev:
            with torch.cuda.device(expected_dev):
                self._buffer.mark_direct_output_pool_consumed(stream_ptr)
        else:
            self._buffer.mark_direct_output_pool_consumed(stream_ptr)

    def allocate_symm_tensor(
        self,
        shape: tuple[int, ...] | list[int],
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Collectively allocate a zero-initialized NCCL symmetric-window tensor across all group ranks."""
        return self._ctx.allocate_symm_tensor([int(d) for d in shape], dtype)

    def clear_symm_tensors(self) -> None:
        """Collectively deregister and free all user symmetric tensors on this buffer's SymmContext."""
        self._ctx.clear_symm_tensors()

    def release_slot(
        self,
        slot_idx: int,
        expected_epoch: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        target_stream = torch.cuda.current_stream() if stream is None else stream
        expected_dev = self._device_id
        if target_stream.device_index != expected_dev:
            raise RuntimeError(
                f"release_slot stream device_index ({target_stream.device_index}) "
                f"does not match SymmContext device_id ({expected_dev})"
            )
        stream_ptr = int(target_stream.cuda_stream)
        if stream_ptr == 0 and torch.cuda.current_device() != expected_dev:
            with torch.cuda.device(expected_dev):
                self._buffer.release_slot(
                    int(slot_idx), int(expected_epoch), stream_ptr
                )
        else:
            self._buffer.release_slot(int(slot_idx), int(expected_epoch), stream_ptr)

    def destroy(self) -> None:
        self._buffer.destroy()
        self._plan_cache.clear()

    def _ensure_handle_subcache(
        self, handle: GrpCollSymmHandle
    ) -> dict[tuple[Any, ...], tuple[symm.TransferPlan, symm.PreStagedDescriptors]]:
        handle_id = id(handle)
        entry = self._plan_cache.get(handle_id)
        if entry is not None and entry[0]() is handle:
            return entry[1]

        sub_cache: dict[
            tuple[Any, ...], tuple[symm.TransferPlan, symm.PreStagedDescriptors]
        ] = {}

        def _evict_dead_handle(
            dead_ref: weakref.ReferenceType[GrpCollSymmHandle],
            hid: int = handle_id,
        ) -> None:
            cur = self._plan_cache.get(hid)
            if cur is not None and cur[0] is dead_ref:
                self._plan_cache.pop(hid, None)

        self._plan_cache[handle_id] = (
            weakref.ref(handle, _evict_dead_handle),
            sub_cache,
        )
        return sub_cache

    def _get_or_compile_cast_plan(
        self,
        handle: GrpCollSymmHandle,
        input_tb: tuple[int, ...],
        num_heads: int,
        lse_elem_bytes: int,
    ) -> tuple[symm.TransferPlan, symm.PreStagedDescriptors]:
        sub_cache = self._ensure_handle_subcache(handle)
        sub_key = ("cast", input_tb, num_heads, lse_elem_bytes)
        cached_entry = sub_cache.get(sub_key)
        if cached_entry is not None:
            return cached_entry

        (
            in_splits_per_rank,
            out_splits_per_rank,
            dst_indices_per_rank,
            src_index_per_rank,
        ) = handle.snapshot_cast_routing_tables()
        plan = self._symm.compile_group_cast_plan(
            rank=self._rank,
            world_size=self._world_size,
            input_split_sizes_per_rank=in_splits_per_rank,
            output_split_sizes_per_rank=out_splits_per_rank,
            dst_indices_per_rank=dst_indices_per_rank,
            src_index_per_rank=src_index_per_rank,
            input_tb=list(input_tb),
            comm_tb=None,
            output_tb=None,
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
        )
        pre_staged = self._buffer.upload_plan_descriptors(plan)
        entry = (plan, pre_staged)
        sub_cache[sub_key] = entry
        return entry

    def _get_or_compile_reduce_plan(
        self,
        handle: GrpCollSymmHandle,
        input_tb: tuple[int, ...],
        comm_tb: tuple[int, ...],
        output_tb: tuple[int, ...],
        num_heads: int,
        lse_elem_bytes: int,
        requires_dtype_cast: bool,
    ) -> tuple[symm.TransferPlan, symm.PreStagedDescriptors]:
        sub_cache = self._ensure_handle_subcache(handle)
        sub_key = (
            "reduce",
            input_tb,
            comm_tb,
            output_tb,
            num_heads,
            lse_elem_bytes,
            requires_dtype_cast,
        )
        cached_entry = sub_cache.get(sub_key)
        if cached_entry is not None:
            return cached_entry

        (
            in_splits_per_rank,
            out_splits_per_rank,
            dst_index_per_rank,
            src_indices_per_rank,
        ) = handle.snapshot_reduce_routing_tables()
        plan = self._symm.compile_group_reduce_plan(
            rank=self._rank,
            world_size=self._world_size,
            input_split_sizes_per_rank=in_splits_per_rank,
            output_split_sizes_per_rank=out_splits_per_rank,
            dst_index_per_rank=dst_index_per_rank,
            src_indices_per_rank=src_indices_per_rank,
            input_tb=list(input_tb),
            comm_tb=list(comm_tb),
            output_tb=list(output_tb),
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
            requires_dtype_cast=requires_dtype_cast,
        )
        pre_staged = self._buffer.upload_plan_descriptors(plan)
        entry = (plan, pre_staged)
        sub_cache[sub_key] = entry
        return entry

    def _compute_input_tb(self, inputs: list[torch.Tensor]) -> tuple[int, ...]:
        num_inputs = len(inputs)
        if not (1 <= num_inputs <= 3):
            raise RuntimeError(
                f"SymmGrpCollBuffer.group_cast requires 1..3 input groups, got {num_inputs}"
            )
        data_unit_bytes = self._data_unit_bytes
        tbs: list[int] = []
        for idx, tensor in enumerate(inputs):
            shape = tensor.shape
            ndim = len(shape)
            if ndim < 2:
                raise RuntimeError(
                    f"input[{idx}] must have at least 2 dimensions [tokens, ...], "
                    f"got shape {tuple(shape)}"
                )
            if ndim == 2:
                trailing_elems = int(shape[1])
            elif ndim == 3:
                trailing_elems = (
                    int(shape[1]) * int(shape[2])
                    if shape[1] > 0 and shape[2] > 0
                    else 0
                )
            else:
                trailing_elems = (
                    math.prod(shape[1:]) if all(d > 0 for d in shape[1:]) else 0
                )
            if trailing_elems <= 0:
                raise RuntimeError(
                    f"input[{idx}] trailing dimensions must be strictly positive, "
                    f"got shape {tuple(shape)}"
                )
            tb = trailing_elems * tensor.element_size()
            if tb % data_unit_bytes != 0:
                raise RuntimeError(
                    f"input[{idx}] per-token byte size ({tb}) must be divisible by 16"
                )
            tbs.append(tb)
        return tuple(tbs)

    def group_cast(
        self,
        inputs: list[torch.Tensor],
        handle: GrpCollSymmHandle,
        outputs: list[torch.Tensor] | None = None,
        cast_lse: bool = False,
        input_lse: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
        zero_copy: bool = False,
        async_op: bool = False,
        force_sm_send: bool = False,
        kernel_barrier: KernelBarrier | None = None,
        input_ready_event: torch.cuda.Event | None = None,
    ) -> GrpCollSymmCastResult:
        """Compile or fetch the cached ``TransferPlan`` and run symmetric ``group_cast``."""
        input_tb = self._compute_input_tb(inputs)

        input_ready_event_ptr = 0
        if input_ready_event is not None:
            if not isinstance(input_ready_event, torch.cuda.Event):
                raise TypeError(
                    f"input_ready_event must be a torch.cuda.Event or None, got {type(input_ready_event)}"
                )
            input_ready_event_ptr = int(input_ready_event.cuda_event)
            if input_ready_event_ptr == 0:
                raise RuntimeError(
                    "input_ready_event must be recorded on a CUDA stream before passing to group_cast"
                )

        if cast_lse:
            if input_lse is None:
                raise RuntimeError("cast_lse=True requires non-None input_lse")
            if input_lse.ndim != 2:
                raise RuntimeError(
                    f"input_lse must be 2D [tokens, num_heads], got shape {tuple(input_lse.shape)}"
                )
            num_heads = int(input_lse.size(1))
            lse_elem_bytes = input_lse.element_size()
            eff_input_lse: torch.Tensor | None = input_lse
            eff_output_lse: torch.Tensor | None = output_lse
        else:
            num_heads = 0
            lse_elem_bytes = 0
            eff_input_lse = None
            eff_output_lse = None

        plan, pre_staged_descs = self._get_or_compile_cast_plan(
            handle=handle,
            input_tb=input_tb,
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
        )
        debug_timeout_ms = env.comm.grpcoll_symm_debug_wait_timeout_ms()

        recv_outputs, recv_lse, slot_idx, epoch_val, done_ev = self._buffer.group_cast(
            inputs=inputs,
            plan=plan,
            outputs=outputs,
            input_lse=eff_input_lse,
            output_lse=eff_output_lse,
            zero_copy=zero_copy,
            async_op=async_op,
            force_sm_send=force_sm_send,
            kernel_barrier=kernel_barrier,
            debug_wait_timeout_ms=debug_timeout_ms,
            pre_staged_descriptors=pre_staged_descs,
            input_ready_event=input_ready_event_ptr,
        )

        recv_x: torch.Tensor | list[torch.Tensor] = (
            recv_outputs[0] if len(recv_outputs) == 1 else recv_outputs
        )

        if async_op:
            work_obj: GeneralWork = SymmEventWork(done_ev)
        else:
            done_ev.release()
            work_obj = GeneralWork(work=None)

        if cast_lse:
            post_fn: Callable[..., Any] = lambda *args, **kwargs: (recv_x, recv_lse)
        else:
            post_fn = lambda *args, **kwargs: recv_x

        return GrpCollSymmCastResult(
            work=work_obj,
            post_process_fn=post_fn,
            async_op=async_op,
            symm_buffer=self._buffer if zero_copy else None,
            slot_idx=slot_idx,
            epoch=epoch_val,
            zero_copy=zero_copy,
            device_id=self._device_id,
        )

    def group_reduce(
        self,
        inputs: list[torch.Tensor],
        handle: GrpCollSymmHandle,
        outputs: list[torch.Tensor] | None = None,
        reduce_op: GroupReduceOp = "sum",
        acc_reduce: bool = True,
        comm_dtype: torch.dtype | None = None,
        input_lse: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
        async_op: bool = False,
        force_sm_send: bool = False,
        kernel_barrier: KernelBarrier | None = None,
        deterministic: bool = False,
        defer_epilogue: bool | None = None,
    ) -> WorkWithPostProcessFn:
        """Compile or fetch the cached ``TransferPlan`` and run symmetric ``group_reduce``."""
        input_tb = self._compute_input_tb(inputs)
        in0 = inputs[0]
        num_inputs = len(inputs)
        is_lse = reduce_op == "lse"
        for idx in range(1, num_inputs):
            if inputs[idx].dtype != in0.dtype or inputs[idx].size(0) != in0.size(0):
                raise RuntimeError(
                    "SymmGrpCollBuffer.group_reduce requires identical dtype and "
                    "token dimension size(0) across all input groups"
                )
            if is_lse and inputs[idx].shape[1:] != in0.shape[1:]:
                raise RuntimeError(
                    "SymmGrpCollBuffer.group_reduce with reduce_op='lse' requires identical shape across all input groups"
                )

        data_unit_bytes = self._data_unit_bytes
        in_elem_size = in0.element_size()
        eff_comm_dtype = in0.dtype if comm_dtype is None else comm_dtype
        comm_elem_size = eff_comm_dtype.itemsize
        trailing_elems_per_group = tuple(tb // in_elem_size for tb in input_tb)
        comm_tb_list: list[int] = []
        for idx, trailing_elems in enumerate(trailing_elems_per_group):
            tb_comm = trailing_elems * comm_elem_size
            if tb_comm <= 0 or tb_comm % data_unit_bytes != 0:
                raise RuntimeError(
                    f"comm_dtype ({eff_comm_dtype}) per-token byte size ({tb_comm}) for input[{idx}] must be divisible by 16"
                )
            comm_tb_list.append(tb_comm)
        comm_tb = tuple(comm_tb_list)

        if outputs is not None and len(outputs) > 0:
            if len(outputs) != num_inputs:
                raise RuntimeError(
                    f"outputs group count ({len(outputs)}) must match inputs group count ({num_inputs})"
                )
            out0 = outputs[0]
            out_elem_size = out0.element_size()
            out_tb_list: list[int] = []
            for idx, (out_g, trailing_elems) in enumerate(
                zip(outputs, trailing_elems_per_group)
            ):
                if out_g.dtype != out0.dtype:
                    raise RuntimeError(
                        "SymmGrpCollBuffer.group_reduce requires identical dtype across all output groups"
                    )
                tb_out = trailing_elems * out_elem_size
                if tb_out <= 0 or tb_out % data_unit_bytes != 0:
                    raise RuntimeError(
                        f"output[{idx}] per-token byte size ({tb_out}) must be divisible by 16"
                    )
                out_tb_list.append(tb_out)
            output_tb = tuple(out_tb_list)
        else:
            output_tb = input_tb

        requires_dtype_cast = eff_comm_dtype != in0.dtype

        if reduce_op == "lse":
            if input_lse is None:
                raise RuntimeError("reduce_op='lse' requires non-None input_lse")
            if input_lse.ndim != 2:
                raise RuntimeError(
                    f"input_lse must be 2D [tokens, num_heads], got shape {tuple(input_lse.shape)}"
                )
            num_heads = int(input_lse.size(1))
            lse_elem_bytes = input_lse.element_size()
            eff_input_lse: torch.Tensor | None = input_lse
            eff_output_lse: torch.Tensor | None = output_lse
        else:
            num_heads = 0
            lse_elem_bytes = 0
            eff_input_lse = None
            eff_output_lse = None

        plan, pre_staged_descs = self._get_or_compile_reduce_plan(
            handle=handle,
            input_tb=input_tb,
            comm_tb=comm_tb,
            output_tb=output_tb,
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
            requires_dtype_cast=requires_dtype_cast,
        )
        debug_timeout_ms = env.comm.grpcoll_symm_debug_wait_timeout_ms()
        eff_defer_epilogue = (
            bool(async_op) if defer_epilogue is None else bool(defer_epilogue)
        )
        eff_deterministic = (
            bool(deterministic)
            or torch.are_deterministic_algorithms_enabled()
            or env.general.is_deterministic_mode_enable()
        )

        reduced_outputs, reduced_lse, done_ev = self._buffer.group_reduce(
            inputs=inputs,
            plan=plan,
            outputs=outputs,
            reduce_op=reduce_op,
            acc_reduce=acc_reduce,
            comm_dtype=eff_comm_dtype,
            input_lse=eff_input_lse,
            output_lse=eff_output_lse,
            async_op=async_op,
            force_sm_send=force_sm_send,
            kernel_barrier=kernel_barrier,
            debug_wait_timeout_ms=debug_timeout_ms,
            pre_staged_descriptors=pre_staged_descs,
            defer_epilogue=eff_defer_epilogue,
            deterministic=eff_deterministic,
        )

        ret_x: torch.Tensor | list[torch.Tensor] = (
            reduced_outputs[0] if len(reduced_outputs) == 1 else reduced_outputs
        )

        if async_op:
            work_obj: GeneralWork = SymmEventWork(done_ev)
        else:
            done_ev.release()
            work_obj = GeneralWork(work=None)

        if reduce_op == "lse":
            post_fn: Callable[..., Any] = lambda *args, **kwargs: (ret_x, reduced_lse)
        else:
            post_fn = lambda *args, **kwargs: ret_x

        return WorkWithPostProcessFn(
            work=work_obj,
            post_process_fn=post_fn,
            async_op=async_op,
        )
