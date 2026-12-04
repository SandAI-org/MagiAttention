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

"""Packed index masks and optional backward storage policies for FFA."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F

from magi_attention.common.enum import FFABackend
from magi_attention.kernel.ffa import resolve_ffa_backend

PackedIndexBackend: TypeAlias = Literal["ffa", "triton", "torch"]
CUTLASS_INDEX_TILE_SIZE = 128


def pack_ffa_index_rows(index_map: torch.Tensor, *, alignment: int) -> torch.Tensor:
    """Convert ``[1, query_rows, topk]`` into aligned int32 FFA index rows."""
    indices = index_map.transpose(0, 1)
    pad = (-indices.shape[-1]) % alignment
    if pad:
        indices = F.pad(indices, (0, pad), value=-1)

    return indices.to(torch.int32).contiguous()


def resolve_index_backend(
    backend: PackedIndexBackend | None, device: torch.device
) -> FFABackend:
    """Select a native implementation for the packed index layout."""
    match backend:
        case None | "ffa":
            return resolve_ffa_backend(device, layout="packed_index")
        case "triton":
            return resolve_ffa_backend(device, FFABackend.TRITON, layout="packed_index")
        case _:
            raise ValueError(f"Unsupported native packed index backend {backend!r}")


def index_sparse_output_alignment(
    backend: PackedIndexBackend | None, device: torch.device
) -> int | None:
    """Index row alignment for implementations with caller-owned outputs."""
    if backend == "torch" or device.type != "cuda":
        return None
    if resolve_index_backend(backend, device) == FFABackend.CUTLASS:
        return CUTLASS_INDEX_TILE_SIZE

    return None


@dataclass(frozen=True)
class PackedIndexRecompute:
    """Recreate temporary packed operands from tensors saved for backward."""

    build_q: Callable | None = None
    q_source: torch.Tensor | None = None
    build_kv: Callable | None = None
    kv_source: tuple[torch.Tensor, torch.Tensor] | None = None
    build_index: Callable | None = None
    index_sources: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class MergedAttnBackward:
    """Connect this partial to the merge and read its final (out, lse, dout)."""

    join: Callable[[torch.Tensor], None]
    take: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class PackedIndexPlan:
    """Flat KV row IDs [1, query_tiles, width] for Q [query_tiles, heads, dim].

    Each query tile shares one index list. A negative index denotes padding.
    Both native backends can rebuild operands and consume merged statistics.
    CuTeDSL can also use explicit row lengths and K-locality partitioning.
    """

    indices: torch.Tensor
    backend: PackedIndexBackend | None = None
    rows_sorted: bool = False
    lengths: torch.Tensor | None = None
    valid_prefix: bool = False
    max_kv_span: int | None = None
    recompute: PackedIndexRecompute | None = None
    merged: MergedAttnBackward | None = None
    triton_blocks: tuple[int, int] = (64, 64)
    triton_autotune: bool = True
    output_buffers: tuple[torch.Tensor, torch.Tensor] | None = None

    def resolve_backend(self, device: torch.device) -> FFABackend:
        """Honor an explicit implementation or use native FFA on the input device."""
        return resolve_index_backend(self.backend, device)
