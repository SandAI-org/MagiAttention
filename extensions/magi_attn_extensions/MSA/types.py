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

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.env.comm import is_bwd_high_precision_reduce_enable
from magi_attention.meta.collection.comm_meta import GroupCollectiveArg
from magi_attention.meta.solver.dispatch_solver import (
    DEFAULT_DISPATCH_CHUNK_SIZE,
    DispatchConfig,
    HierarchicalDispatchAlg,
)

from .precision import DEFAULT_MSA_PRECISION_ADAPTER, MsaPrecisionAdapter

DEFAULT_MSA_CHUNK_SIZE = DEFAULT_DISPATCH_CHUNK_SIZE


DEFAULT_MSA_DISPATCH_CONFIG = DispatchConfig(
    chunk_size=DEFAULT_MSA_CHUNK_SIZE,
    uneven_shard=False,
    alg=HierarchicalDispatchAlg(domain_size=None),
)


class MsaKernelBackend(Enum):
    """Kernel families supported by the public MSA configuration."""

    MSAV1 = "msav1"
    MSAV2 = "msav2"


@dataclass(frozen=True)
class MsaConfig:
    """Numerical and kernel selection configuration for ``calc_msa``.

    Dispatch granularity is owned by native :class:`DispatchConfig`. Sparse
    block size and tile semantics remain private to the selected backend;
    ``init_blocks`` and ``local_blocks`` are selection counts in that backend's
    sparse-K block units. Both score scales and the KL loss coefficient are
    required so the model explicitly defines all numerical semantics.
    ``high_precision_reduce`` defaults to
    ``MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE`` and changes backward
    required-dK group-reduce payloads and cross-rank accumulation to FP32;
    forward required-K group-cast remains in the model input dtype.
    ``deterministic=True`` enables repeatable indexer selection and ordered
    attention, KL and CP gradient reductions for both MSAV1 and MSAV2.

    ``topk_blocks`` (per-token selected K block count) and ``kl_temperature``
    (KL score temperature) apply only to MSAV1. ``use_fp16_score`` enables the
    FP16 indexer score/TopK path in both backends (default False).
    """

    softmax_scale: float
    indexer_softmax_scale: float
    init_blocks: int
    local_blocks: int
    kl_loss_coeff: float
    kernel_backend: MsaKernelBackend = MsaKernelBackend.MSAV2
    deterministic: bool = False
    high_precision_reduce: bool = field(
        default_factory=is_bwd_high_precision_reduce_enable
    )
    # MSA v1 numeric group (see class docstring).
    topk_blocks: int | None = None
    kl_temperature: float = 1.0
    use_fp16_score: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.kernel_backend, MsaKernelBackend):
            raise TypeError("kernel_backend must be an MsaKernelBackend")
        if type(self.high_precision_reduce) is not bool:
            raise TypeError("high_precision_reduce must be a bool")
        if type(self.init_blocks) is not int or self.init_blocks < 0:
            raise ValueError("init_blocks must be a non-negative integer")
        if type(self.local_blocks) is not int or self.local_blocks < 1:
            raise ValueError("local_blocks must be a positive integer")
        for name, value in (
            ("softmax_scale", self.softmax_scale),
            ("indexer_softmax_scale", self.indexer_softmax_scale),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.kl_loss_coeff < 0:
            raise ValueError("kl_loss_coeff must be non-negative")
        if type(self.use_fp16_score) is not bool:
            raise TypeError("use_fp16_score must be a bool")
        if self.kl_temperature <= 0:
            raise ValueError("kl_temperature must be positive")
        if self.topk_blocks is None:
            # Without the v1 numeric group its temperature must stay inert.
            if self.kl_temperature != 1.0:
                raise ValueError("kl_temperature requires topk_blocks (MSA v1)")
            return
        if self.kernel_backend is not MsaKernelBackend.MSAV1:
            raise ValueError("topk_blocks is only consumed by the MSAV1 backend")
        if type(self.topk_blocks) is not int or self.topk_blocks < 1:
            raise ValueError("topk_blocks must be a positive integer")
        if self.init_blocks + self.local_blocks > self.topk_blocks:
            raise ValueError("init_blocks + local_blocks must not exceed topk_blocks")


def _consumed(*args) -> None:
    raise RuntimeError("MSA backward handle has already been consumed")


@dataclass
class MsaBackwardHandle:
    """Call each stage once, in order, on the forward CUDA stream.

    Recompute runs on the scheduler's current compute stream. Group cast owns
    its ProcessGroup stream. KL runs after the paired MLP; the scheduler owns
    ordering and the runtime owns the data.
    """

    prefetch_stage_recompute: Callable[[], None]
    prefetch_stage_kl_backward: Callable[[], None]

    def _release(self) -> None:
        # Drop closures retaining the invocation's state and reject stale calls.
        self.prefetch_stage_recompute = _consumed
        self.prefetch_stage_kl_backward = _consumed


@dataclass(frozen=True)
class MsaIndexKCompressionContext:
    """Solver-owned compact pooling spans.

    The three cumulative-length vectors in :class:`MsaIndexKLayout` use
    different coordinate spaces:

    * ``layout.cu_seqlens_k`` indexes physical required-K token rows.
    * ``layout.cu_seqlens_ki`` indexes compact indexer-K (``K_i``) rows.
    * ``required_k_doc_cu_seqlens`` indexes document boundaries used to reset
      compression.  It is intentionally separate from both kernel layouts.

    For example, two fragments ``[0, 4)`` and ``[4, 10)`` from one document,
    followed by a second document ``[10, 15)``, can have token boundaries
    ``[0, 4, 10, 15]`` and document boundaries ``[0, 10, 15]``.  With a
    four-token compression window, the compact rows are described by
    ``cu_seqlens_ki == [0, 1, 3, 5]``.  The document boundaries cannot be
    replaced by either kernel vector when building compression spans.

    ``starts`` and ``sizes`` describe one compact row per consecutive
    ``window`` tokens. Arbitrary cluster assignments must use the token layout
    instead.
    """

    # Cumulative required-K boundaries at document granularity, e.g. [0, 10, 15].
    required_k_doc_cu_seqlens: torch.Tensor
    # Number of required-K tokens represented by one compact row.
    window: int
    # Required-K token offset of each compact row, e.g. [0, 4, 8, 10, 14].
    starts: torch.Tensor
    # Number of tokens pooled into each row, including a shorter tail row.
    sizes: torch.Tensor

    @property
    def total_rows(self) -> int:
        return self.starts.numel()

    @property
    def cu_seqlens(self) -> torch.Tensor:
        """Backward-compatible alias for the document-segment boundaries."""
        return self.required_k_doc_cu_seqlens


@dataclass(frozen=True)
class MsaIndexKLayout:
    """All index-K addressing metadata for one solved runtime.

    ``cu_seqlens_k`` is the physical required-K layout shared by the
    ordinary indexer, sparse attention and KL. ``cu_seqlens_ki`` is the
    cumulative-length vector for the indexer's ``K_i`` (indexer K), mapped to
    compact index-K rows. ``compression`` holds the document-aligned spans
    consumed by the optional model callback.

    When index-K compression is disabled, ``cu_seqlens_ki`` is ``None`` and
    ``compression`` is ``None``; consequently there is no
    ``required_k_doc_cu_seqlens`` document-boundary vector for that layout.

    For a token layout ``[0, 4, 10, 15]`` and document boundaries ``[0, 10,
    15]``, a four-token window produces compact boundaries ``[0, 1, 3, 5]``.
    The first two vectors describe kernel addressing; the document vector is
    stored inside ``compression`` for pooling/K-means and is not a third
    spelling of either kernel vector.
    """

    # Cumulative boundaries in physical required-K token-row coordinates.
    cu_seqlens_k: torch.Tensor
    # Cumulative boundaries for the indexer's K_i (indexer K), in compact
    # index-K row coordinates. ``None`` when index-K compression is disabled.
    cu_seqlens_ki: torch.Tensor | None = None
    # Document boundaries and pooling spans for the optional compression
    # callback. ``None`` when index-K compression is disabled.
    compression: MsaIndexKCompressionContext | None = None

    def kernel_cu_seqlens(
        self, compact_index_k: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the token and optional compact boundaries for a kernel call."""
        compact = self.cu_seqlens_ki if compact_index_k else None
        if compact_index_k and compact is None:
            raise NotImplementedError("compact index-K layout is unavailable")
        return self.cu_seqlens_k, compact


@dataclass(frozen=True)
class MsaV2ScheduleOps:
    """Model-side projections scheduled around MSA communication and kernels.

    The Q/K callbacks include their linear projection and joint RMSNorm+RoPE.
    Training builds their retained subgraphs with grad enabled; caller
    ``torch.no_grad()`` uses a direct forward-only path. ``output`` is the
    output projection and must return a single tensor without a separate bias.
    Callback parameters are intentionally accumulated by the retained or
    recomputed inner graphs and are not outer custom-Function inputs. Scheduled
    training supports a complete reverse-mode traversal rooted at the returned
    output, including Megatron's direct C++ autograd-engine entry, but not a
    traversal restricted directly to callback parameters.

    ``recompute_qkv_rope=True`` recomputes both Q/K callbacks (linear
    projection plus joint RMSNorm+RoPE) during backward.
    ``qkv_context_fn``, when provided, is called once for each recomputed Q/K
    callback during its original forward. It returns separate context managers
    for that original forward and its later recomputation, allowing the model
    framework to preserve precision, RNG, and other ambient execution state
    without coupling this runtime to those frameworks.
    ``recompute_sparse_attn=True`` independently recomputes the sparse-attention
    forward. The indexer and its compact top-k/LSE state remain resident in
    either mode.

    ``index_k_compress(keys, context)`` is a deterministic, out-of-place,
    differentiable transform, replayed during KL backward. Compact callbacks
    consume the solver-owned spans and return ``context.total_rows`` rows.
    Set ``index_k_compact=False`` for transforms with arbitrary membership,
    such as K-means, that copy centers back to the original token rows.
    Both layouts exclude the local block from the indexer/KL selected LSEs.
    """

    index_qk: Callable[
        [torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]
    sparse_qk: Callable[
        [torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]
    output: Callable[[torch.Tensor], torch.Tensor]
    recompute_qkv_rope: bool = False
    recompute_sparse_attn: bool = False
    qkv_context_fn: (
        Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None
    ) = None
    precision_adapter: MsaPrecisionAdapter = DEFAULT_MSA_PRECISION_ADAPTER
    backward_handle_callback: Callable[[MsaBackwardHandle], None] | None = None
    index_k_compress: (
        Callable[[torch.Tensor, MsaIndexKCompressionContext], torch.Tensor] | None
    ) = None
    index_k_compact: bool = True
    # With grad enabled, receives a callback returning core O. A discarded O is
    # restored early, reusing backward's operands without advancing KL backward.
    register_core_recompute: Callable[[Callable[[], torch.Tensor]], None] | None = None


@dataclass(frozen=True)
class MsaV1ScheduleOps:
    """Scheduled projection callbacks for separate-K/V MSA v1."""

    index_qk: Callable[
        [torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]
    sparse_qkv: Callable[
        [torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]
    output: Callable[[torch.Tensor], torch.Tensor]
    recompute_qkv_rope: bool = False
    recompute_sparse_attn: bool = False
    qkv_context_fn: (
        Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None
    ) = None
    precision_adapter: MsaPrecisionAdapter = DEFAULT_MSA_PRECISION_ADAPTER
    backward_handle_callback: Callable[[MsaBackwardHandle], None] | None = None
    # With grad enabled, receives a callback returning core O. A discarded O is
    # restored early, reusing backward's operands without advancing KL backward.
    register_core_recompute: Callable[[Callable[[], torch.Tensor]], None] | None = None


@dataclass(frozen=True)
class MsaV1Inputs:
    """Separate-value serial inputs (``MsaKernelBackend.MSAV1``).

    The v1 model has independent K/V projections and a parameter-free indexer
    (block-score max + per-KV-head topk). All tensors carry only this rank's
    dispatched local tokens.
    """

    q: torch.Tensor  # [tokens, 64, 128]
    k: torch.Tensor  # [tokens, 4, 128]
    v: torch.Tensor  # [tokens, 4, 128]
    index_q: torch.Tensor  # [tokens, 4, 128]
    index_k: torch.Tensor  # [tokens, 1, 128]


@dataclass(frozen=True)
class MsaV2Inputs:
    """Shared-KV serial inputs (``MsaKernelBackend.MSAV2``).

    The v2 model shares one K/V projection. All tensors carry only this rank's
    dispatched local tokens.
    """

    q: torch.Tensor  # [tokens, 128, 256]
    shared_kv: torch.Tensor  # [tokens, 1, 256]
    index_q: torch.Tensor  # [tokens, 16, 128]
    index_k: torch.Tensor  # [tokens, 1, 128]


@dataclass(frozen=True)
class MsaResult:
    """MSA calculation output."""

    output: torch.Tensor


@dataclass(frozen=True)
class IndexerResult:
    """Backend-neutral output of an indexer forward."""

    index_map: torch.Tensor
    backend_contexts: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class SparseForwardResult:
    """Backend-neutral output and opaque state of sparse attention forward."""

    output: torch.Tensor
    backend_contexts: tuple[torch.Tensor, ...]


@dataclass(repr=False)
class MsaCommMeta:
    """Host-only metadata for full-layout required-K group collectives."""

    cp_size: int
    local_q_tokens: int
    calc_kv_tokens: int
    max_total_seq_len: int
    group_collective_arg: GroupCollectiveArg | None


@dataclass(frozen=True)
class MsaCalcMeta:
    """Device-resident metadata shared by indexer, sparse attention and KL.

    Index-K layout metadata is grouped under ``index_k_layout`` so callers do
    not have to select among unrelated top-level ``cu_seqlens`` fields.
    """

    kernel_backend: MsaKernelBackend
    cu_seqlens_q: torch.Tensor
    valid_q_mask: torch.Tensor | None
    index_k_layout: MsaIndexKLayout
    fragment_indices: torch.Tensor
    position_ids: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    softmax_scale: float
    indexer_softmax_scale: float
    init_blocks: int
    local_blocks: int
    kl_loss_coeff: float
    deterministic: bool
    high_precision_reduce: bool
    total_k_rows: int
    q_block_bases: torch.Tensor | None = None
    # GCD of document-relative required-K starts over ALL ranks; zero means unrestricted.
    required_k_compression_alignment: int = 0

    @property
    def cu_seqlens_k(self) -> torch.Tensor:
        """Physical required-K boundaries in token coordinates."""
        return self.index_k_layout.cu_seqlens_k

    @property
    def cu_seqlens_ki(self) -> torch.Tensor | None:
        """Compact index-K boundaries, retained as a compatibility alias."""
        return self.index_k_layout.cu_seqlens_ki

    @property
    def index_k_compression(self) -> MsaIndexKCompressionContext | None:
        """Compression spans, retained as a compatibility alias."""
        return self.index_k_layout.compression


@dataclass(frozen=True)
class MsaRuntimeKey:
    """Opaque public key used to find the cached internal MSA runtime.

    ``dispatch_config.chunk_size`` is normalized to the concrete chunk size
    used by this runtime. Q/K ranges and mask types are normalized at the API
    entry, including default segmented causal attention. Ranges follow the
    native Magi mask convention and must not be mutated.
    ``seqused_q`` stores the valid prefix length of each physically padded sequence;
    ``None`` means every Q token is valid.
    ``comm_capacity_tokens`` is the fixed packed-token capacity shared by
    communication plans that reuse the same low-level runtime slot.
    """

    cu_seqlens: tuple[int, ...]
    cp_group: dist.ProcessGroup
    cp_size: int
    config: MsaConfig
    dispatch_config: DispatchConfig
    q_ranges: AttnRanges
    k_ranges: AttnRanges
    attn_mask_type: tuple[AttnMaskType, ...]
    seqused_q: tuple[int, ...] | None = None
    cp_mesh: DeviceMesh | None = None
    comm_capacity_tokens: int | None = None

    @cached_property
    def _cached_hash(self) -> int:
        # Like the native runtime key, avoid rehashing ranges on every attention layer.
        return hash(
            (
                self.cu_seqlens,
                self.cp_group,
                self.cp_size,
                self.config,
                self.dispatch_config,
                self.q_ranges,
                self.k_ranges,
                self.attn_mask_type,
                self.seqused_q,
                self.cp_mesh,
                self.comm_capacity_tokens,
            )
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __post_init__(self) -> None:
        if not isinstance(self.cp_group, dist.ProcessGroup):
            raise TypeError("MsaRuntimeKey.cp_group must be a ProcessGroup")
        if self.cp_group.size() != self.cp_size:
            raise ValueError("MsaRuntimeKey.cp_group size does not match cp_size")
        if (
            self.dispatch_config.chunk_size is None
            or self.dispatch_config.chunk_size <= 0
        ):
            raise ValueError(
                "MsaRuntimeKey.dispatch_config.chunk_size must be resolved "
                "to a positive integer"
            )
        if self.comm_capacity_tokens is not None:
            if type(self.comm_capacity_tokens) is not int:
                raise TypeError("comm_capacity_tokens must be an integer")
            if self.comm_capacity_tokens < self.cu_seqlens[-1]:
                raise ValueError(
                    "comm_capacity_tokens must cover the physical token length"
                )
            if self.comm_capacity_tokens % self.cp_size:
                raise ValueError(
                    "comm_capacity_tokens must be divisible by the CP size"
                )


__all__ = [
    "DEFAULT_MSA_CHUNK_SIZE",
    "DEFAULT_MSA_DISPATCH_CONFIG",
    "IndexerResult",
    "MsaCalcMeta",
    "MsaIndexKCompressionContext",
    "MsaIndexKLayout",
    "MsaCommMeta",
    "MsaConfig",
    "MsaKernelBackend",
    "MsaResult",
    "MsaRuntimeKey",
    "MsaV1Inputs",
    "MsaV1ScheduleOps",
    "MsaV2Inputs",
    "MsaV2ScheduleOps",
    "SparseForwardResult",
]
