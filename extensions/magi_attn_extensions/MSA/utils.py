# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.utils.cpp_extension import load_inline

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.meta._make_dispatch_meta import make_dispatch_meta_from_qk_ranges
from magi_attention.meta.collection import DispatchMeta
from magi_attention.meta.solver.dispatch_solver import DispatchConfig
from magi_attention.utils.general import ceil_div

from .types import DEFAULT_MSA_CHUNK_SIZE

_SHARE_STORAGE_SRC = r"""
#include <torch/extension.h>

void share_storage(at::Tensor dst, at::Tensor src) {
    auto* dst_impl = dst.storage().unsafeGetStorageImpl();

    auto* src_storage_ref = new c10::Storage(src.storage());
    void* data = src_storage_ref->data_ptr().get();
    size_t nbytes = src_storage_ref->nbytes();
    c10::Device device = src_storage_ref->device();

    c10::DataPtr shared(
        data,
        static_cast<void*>(src_storage_ref),
        [](void* ctx) { delete static_cast<c10::Storage*>(ctx); },
        device);

    dst_impl->set_data_ptr(std::move(shared));
    dst_impl->set_nbytes(nbytes);
}
"""


@lru_cache(maxsize=1)
def _share_storage_op():
    return load_inline(
        name="magi_msa_share_storage_ext",
        cpp_sources=_SHARE_STORAGE_SRC,
        functions=["share_storage"],
        verbose=False,
    ).share_storage


def share_storage(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Point dst's StorageImpl at src without a copy or version bump."""

    _share_storage_op()(dst, src)


@dataclass
class RecomputeState:
    """Keep output metadata while its device storage is discarded."""

    forward_output: torch.Tensor
    recomputed_output: torch.Tensor | None = None

    def discard_output(self) -> RecomputeState:
        self.forward_output.untyped_storage().resize_(0)
        return self

    def bind_recomputed_output(self, recomputed_output: torch.Tensor) -> None:
        # Every view saved by a downstream graph sees the recomputed data
        # without a D2D copy or a tensor version-counter update.
        share_storage(self.forward_output, recomputed_output)
        self.recomputed_output = recomputed_output

    def restore_recomputed_output(self) -> torch.Tensor:
        recomputed_output = self.recomputed_output
        if recomputed_output is None:
            raise RuntimeError("output was not recomputed")
        self.recomputed_output = None
        return recomputed_output

    def release(self) -> None:
        self.recomputed_output = None


def validate_host_cu_seqlens(cu_seqlens: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in cu_seqlens)
    if len(values) < 2 or values[0] != 0:
        raise ValueError(
            "cu_seqlens must start at zero and describe at least one sequence"
        )
    if any(end <= begin for begin, end in zip(values, values[1:])):
        raise ValueError(
            "MSA requires every packed sequence to contain at least one token"
        )
    return values


def resolve_chunk_size(
    total_tokens: int,
    cp_size: int,
    dispatch_config: DispatchConfig,
) -> int:
    """Resolve MSA dispatch granularity without changing explicit values."""

    if total_tokens < cp_size:
        raise ValueError("MSA requires at least one token per CP rank")
    configured = dispatch_config.chunk_size
    if configured is not None and configured <= 0:
        raise ValueError("DispatchConfig.chunk_size must be positive")
    chunk_size = DEFAULT_MSA_CHUNK_SIZE if configured is None else configured
    if ceil_div(total_tokens, chunk_size) < cp_size:
        raise ValueError("MSA dispatch must create at least one chunk per CP rank")
    return chunk_size


def make_causal_self_attn_ranges(
    cu_seqlens: Sequence[int],
) -> tuple[AttnRanges, AttnRanges, list[AttnMaskType]]:
    ranges = AttnRanges.from_cu_seqlens(list(cu_seqlens), cu_seqlens[-1])
    return ranges, ranges, [AttnMaskType.CAUSAL] * len(ranges)


def make_msa_dispatch_meta(
    cu_seqlens: Sequence[int],
    cp_size: int,
    cp_rank: int,
    dispatch_config: DispatchConfig,
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: Sequence[AttnMaskType],
) -> tuple[DispatchMeta, DispatchMeta]:
    """Build native query/key dispatch metadata from the canonical visibility pattern."""

    host = validate_host_cu_seqlens(cu_seqlens)
    if not 0 <= cp_rank < cp_size:
        raise ValueError(f"cp_rank must be in [0, {cp_size})")
    chunk_size = resolve_chunk_size(host[-1], cp_size, dispatch_config)
    dispatch_meta_q, dispatch_meta_k = make_dispatch_meta_from_qk_ranges(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=list(attn_mask_type),
        total_seqlen_q=host[-1],
        total_seqlen_k=host[-1],
        chunk_size=chunk_size,
        cp_size=cp_size,
        cp_rank=cp_rank,
        dispatch_config=dispatch_config,
        is_same_source=True,
        is_q_permutable=True,
        is_k_permutable=True,
        uneven_shard=dispatch_config.uneven_shard,
    )
    return dispatch_meta_q, dispatch_meta_k


__all__ = [
    "RecomputeState",
    "make_causal_self_attn_ranges",
    "make_msa_dispatch_meta",
    "resolve_chunk_size",
    "share_storage",
    "validate_host_cu_seqlens",
]
