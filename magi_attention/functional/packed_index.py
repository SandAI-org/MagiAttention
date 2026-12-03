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
from typing import Literal, TypeAlias, cast, get_args

import torch

from magi_attention.utils.arch import is_blackwell

PackedIndexBackend: TypeAlias = Literal[
    "ffa", "ffa_triton_bwd", "cutedsl", "triton", "torch"
]
NATIVE_INDEX_BACKENDS = ("ffa", "ffa_triton_bwd")
_PACKED_INDEX_BACKENDS = get_args(PackedIndexBackend)


def normalize_sparse_backend(backend: str) -> PackedIndexBackend:
    name = backend.lower()
    if name not in _PACKED_INDEX_BACKENDS:
        raise ValueError(
            f"Unsupported packed index backend {backend!r}; "
            f"expected one of {', '.join(_PACKED_INDEX_BACKENDS)}"
        )
    return cast(PackedIndexBackend, name)


def resolve_native_index_backend(backend: str) -> PackedIndexBackend:
    """Select the native packed-index backend for the available architecture."""
    name = normalize_sparse_backend(backend)
    if name in NATIVE_INDEX_BACKENDS and torch.cuda.is_available() and is_blackwell():
        return "cutedsl"
    return name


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
class PackedIndexMask:
    """Flat KV row IDs [1, query_tiles, width] for Q [query_tiles, heads, dim].

    Each query tile shares one index list. A negative index denotes padding.
    Sorted rows can use locality-aware backward partitioning. Recompute and
    merged gradients change the tensors retained for a CuTeDSL backward.
    """

    indices: torch.Tensor
    backend: str | None = None
    rows_sorted: bool = False
    lengths: torch.Tensor | None = None
    valid_prefix: bool = False
    max_kv_span: int | None = None
    recompute: PackedIndexRecompute | None = None
    merged: MergedAttnBackward | None = None
    triton_blocks: tuple[int, int] = (64, 64)
    triton_autotune: bool = True
    output_buffers: tuple[torch.Tensor, torch.Tensor] | None = None

    def resolve_backend(self, device: torch.device) -> PackedIndexBackend:
        """Honor an explicit implementation or use native FFA on the input device."""
        if self.backend is not None:
            return normalize_sparse_backend(self.backend)
        if device.type == "cpu":
            return "torch"
        return "cutedsl" if is_blackwell(device) else "ffa"
