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
from typing import TYPE_CHECKING, Any, Union

import torch
import torch.distributed as dist

from magi_attention import env
from magi_attention.common.enum import GrpCollBufferName, NativeGrpCollImpl
from magi_attention.utils.metaclass import SingletonMeta

from ._buffer import GrpCollBuffer
from ._config import GrpCollConfig
from ._symm_buffer import SymmGrpCollBuffer, load_symm_comm_extension

if TYPE_CHECKING:
    import magi_attention.magi_attn_comm_symm as symm

__all__ = ["grpcoll_buffer_mgr"]

_SYMM_BUFFER_SPECS: dict[str, tuple[str, int, int]] = {
    "default": (GrpCollBufferName.GroupCastDefault.value, 0, 3),
    GrpCollBufferName.GroupCastDefault.value: (
        GrpCollBufferName.GroupCastDefault.value,
        0,
        3,
    ),
    GrpCollBufferName.GroupReduceDefault.value: (
        GrpCollBufferName.GroupReduceDefault.value,
        1,
        2,
    ),
    GrpCollBufferName.GroupCastQO.value: (
        GrpCollBufferName.GroupCastQO.value,
        2,
        3,
    ),
    GrpCollBufferName.GroupReduceQO.value: (
        GrpCollBufferName.GroupReduceQO.value,
        3,
        2,
    ),
}


def _resolve_symm_buffer_spec(
    buffer_name: Union[str, GrpCollBufferName],
) -> tuple[str, int, int]:
    raw_key = (
        buffer_name.value
        if isinstance(buffer_name, GrpCollBufferName)
        else str(buffer_name)
    )
    spec = _SYMM_BUFFER_SPECS.get(raw_key)
    if spec is None:
        raise ValueError(
            f"Unsupported symmetric grpcoll buffer_name={buffer_name!r}; "
            f"expected one of {sorted(_SYMM_BUFFER_SPECS.keys())}"
        )
    return spec


def _ensure_v1_comm_extension_loaded() -> None:
    if importlib.util.find_spec("magi_attention.magi_attn_comm") is None:
        raise RuntimeError("The `magi_attn_comm` extension module is not installed.")
    importlib.import_module("magi_attention.magi_attn_comm.grpcoll")


def _ensure_symm_comm_extension_loaded() -> None:
    symm_ext = load_symm_comm_extension()
    num_buffers = int(symm_ext.kNumBuffers)
    max_slots = int(symm_ext.kMaxSlots)
    for spec_key, (_, buf_idx, num_slots) in _SYMM_BUFFER_SPECS.items():
        if not (0 <= buf_idx < num_buffers):
            raise RuntimeError(
                f"_SYMM_BUFFER_SPECS[{spec_key!r}] buf_idx={buf_idx} "
                f"out of range [0, {num_buffers})"
            )
        if not (1 <= num_slots <= max_slots):
            raise RuntimeError(
                f"_SYMM_BUFFER_SPECS[{spec_key!r}] num_slots={num_slots} "
                f"out of range [1, {max_slots}]"
            )


class GrpCollBufferMgr(metaclass=SingletonMeta):
    """
    A singleton class to manage GrpCollBuffer and SymmGrpCollBuffer instances by
    (ProcessGroup, NativeGrpCollImpl, canonical_name_key).
    """

    def __init__(self) -> None:
        self._buffers: dict[
            tuple[dist.ProcessGroup, NativeGrpCollImpl, str],
            GrpCollBuffer | SymmGrpCollBuffer,
        ] = {}
        self._group_to_symm_ctx: dict[dist.ProcessGroup, symm.SymmContext] = {}
        self._group_to_config: dict[dist.ProcessGroup, GrpCollConfig] = {}
        self._group_to_common_args: dict[dist.ProcessGroup, dict[str, Any]] = {}

    def initialize(
        self,
        group: dist.ProcessGroup,
        config: GrpCollConfig = GrpCollConfig(),
        **kwargs: Any,
    ) -> None:
        """
        Initialize the manager with the ProcessGroup and Configuration
        that will be used for lazily created buffers.
        """
        impl = env.comm.native_grpcoll_impl()
        if impl == NativeGrpCollImpl.V1:
            _ensure_v1_comm_extension_loaded()
        elif impl == NativeGrpCollImpl.SYMM:
            _ensure_symm_comm_extension_loaded()

        buffer_args = config.to_buffer_args()
        buffer_args.update(kwargs)

        self._group_to_config[group] = config
        self._group_to_common_args[group] = buffer_args

    def _get_or_create_symm_context(self, group: dist.ProcessGroup) -> symm.SymmContext:
        ctx = self._group_to_symm_ctx.get(group)
        if ctx is not None and not ctx.is_closed:
            return ctx

        symm_ext = load_symm_comm_extension()
        dev = torch.cuda.current_device()
        dist.barrier(group, device_ids=[dev])
        backend = group._get_backend(torch.device("cuda", dev))
        comm_ptr = int(backend._comm_ptr())
        if comm_ptr == 0:
            raise RuntimeError(
                "ProcessGroupNCCL._comm_ptr() returned 0 after device barrier"
            )
        group_ranks = dist.get_process_group_ranks(group)
        ctx = symm_ext.SymmContext(
            comm_ptr,
            dist.get_rank(group),
            dist.get_world_size(group),
            group_ranks,
            dev,
        )
        self._group_to_symm_ctx[group] = ctx
        return ctx

    def get_symm_buffer(
        self, group: dist.ProcessGroup, buffer_name: Union[str, GrpCollBufferName]
    ) -> SymmGrpCollBuffer:
        """Retrieve or lazily create a ``SymmGrpCollBuffer`` for ``(group, buffer_name)``."""
        self.check_initialized(group=group)
        canonical_key, buf_idx, num_slots = _resolve_symm_buffer_spec(buffer_name)
        key = (group, NativeGrpCollImpl.SYMM, canonical_key)

        existing = self._buffers.get(key)
        if existing is not None:
            assert isinstance(existing, SymmGrpCollBuffer)
            return existing

        ctx = self._get_or_create_symm_context(group)
        new_buf = SymmGrpCollBuffer(
            group=group,
            ctx=ctx,
            buf_idx=buf_idx,
            num_slots=num_slots,
            config=self._group_to_config[group],
        )
        self._buffers[key] = new_buf
        return new_buf

    def get_buffer(
        self, group: dist.ProcessGroup, buffer_name: Union[str, GrpCollBufferName]
    ) -> Any:
        """
        Retrieve a buffer by name (or Enum). Dispatches to ``SymmGrpCollBuffer`` when
        ``MAGI_ATTENTION_NATIVE_GRPCOLL=symm`` and ``GrpCollBuffer`` otherwise.
        """
        self.check_initialized(group=group)
        if env.comm.native_grpcoll_impl() == NativeGrpCollImpl.SYMM:
            return self.get_symm_buffer(group=group, buffer_name=buffer_name)

        _ensure_v1_comm_extension_loaded()
        name_key = (
            buffer_name.value
            if isinstance(buffer_name, GrpCollBufferName)
            else buffer_name
        )
        key = (group, NativeGrpCollImpl.V1, name_key)

        if key not in self._buffers:
            new_buffer = GrpCollBuffer(
                group=group,
                **self._group_to_common_args[group],
            )
            self._buffers[key] = new_buffer
            dist.barrier(group)

        return self._buffers[key]

    def release_buffer(
        self, group: dist.ProcessGroup, buffer_name: Union[str, GrpCollBufferName]
    ) -> None:
        """Release and destroy a specific named buffer for a group."""
        self.check_initialized(group=group)
        if env.comm.native_grpcoll_impl() == NativeGrpCollImpl.SYMM:
            canonical_key, _, _ = _resolve_symm_buffer_spec(buffer_name)
            symm_key = (group, NativeGrpCollImpl.SYMM, canonical_key)
            symm_buf = self._buffers.get(symm_key)
            if symm_buf is None:
                return
            symm_buf.destroy()
            self._buffers.pop(symm_key, None)
            dist.barrier(group, device_ids=[torch.cuda.current_device()])
            return

        name_key = (
            buffer_name.value
            if isinstance(buffer_name, GrpCollBufferName)
            else buffer_name
        )
        v1_key = (group, NativeGrpCollImpl.V1, name_key)
        v1_buf = self._buffers.get(v1_key)
        if v1_buf is None:
            return
        v1_buf.destroy()
        self._buffers.pop(v1_key, None)
        dist.barrier(group)

    def release_group(self, group: dist.ProcessGroup) -> None:
        """
        Release all buffers and any symmetric context belonging to a group.
        Exceptions on SYMM buffer/context teardown are never swallowed.
        """
        symm_keys = [
            k for k in self._buffers if k[0] is group and k[1] == NativeGrpCollImpl.SYMM
        ]
        v1_keys = [
            k for k in self._buffers if k[0] is group and k[1] == NativeGrpCollImpl.V1
        ]

        for key in symm_keys:
            symm_buf = self._buffers[key]
            symm_buf.destroy()
            self._buffers.pop(key, None)

        symm_ctx = self._group_to_symm_ctx.get(group)
        if symm_ctx is not None:
            symm_ctx.close()
            self._group_to_symm_ctx.pop(group, None)

        for key in v1_keys:
            v1_buf = self._buffers[key]
            v1_buf.destroy()
            self._buffers.pop(key, None)

        self._group_to_config.pop(group, None)
        self._group_to_common_args.pop(group, None)

    def _is_initialized(self, group: dist.ProcessGroup) -> bool:
        return group in self._group_to_config

    def check_initialized(self, group: dist.ProcessGroup) -> None:
        if group not in self._group_to_common_args:
            raise RuntimeError(
                f"GrpCollBufferMgr for {group=} is not initialized. "
                f"Please call `grpcoll_buffer_mgr.initialize(group, config)` first."
            )

    def get_config(
        self,
        group: dist.ProcessGroup,
    ) -> GrpCollConfig:
        self.check_initialized(group=group)
        return self._group_to_config[group]

    def __del__(self) -> None:
        non_released_keys = list(self._buffers.keys())
        for key in non_released_keys:
            if key in self._buffers:
                buffer = self._buffers.pop(key)
                try:
                    buffer.destroy()
                except Exception:
                    pass

        for ctx in list(self._group_to_symm_ctx.values()):
            try:
                ctx.close()
            except Exception:
                pass

        try:
            self._group_to_symm_ctx.clear()
            self._group_to_config.clear()
            self._group_to_common_args.clear()
        except Exception:
            pass


grpcoll_buffer_mgr = GrpCollBufferMgr()
