# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, ParamSpec, Protocol

import torch

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.utils.general import _make_device_tensor

from ..types import (
    IndexerResult,
    MsaCalcMeta,
    MsaConfig,
    MsaKernelBackend,
    MsaRuntimeKey,
    MsaV1Inputs,
    MsaV2Inputs,
    SparseForwardResult,
)

_IndexerForwardArgs = ParamSpec("_IndexerForwardArgs")
_KlBackwardArgs = ParamSpec("_KlBackwardArgs")


class MsaBackendState:
    """Runtime-owned reusable backend metadata, not invocation-owned workspace.

    Each cache entry owns a separate instance. Concrete backends define its
    fields and lazily prepare read-only metadata for that runtime's fixed key.
    Activations, outputs and writable scratch belong to individual invocations.
    """


class IndexerBackend(Protocol[_IndexerForwardArgs]):
    """Indexer kernels with backend-specific forward/backward arguments."""

    def indexer_forward(
        self,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        meta: MsaCalcMeta,
        config: MsaConfig,
        *args: _IndexerForwardArgs.args,
        **kwargs: _IndexerForwardArgs.kwargs,
    ) -> IndexerResult:
        """Score and select blocks from ``index_k``.

        ``compact_index_k`` states which layout ``index_k`` carries: ``True``
        means one row per compression window plus the compact layout boundaries,
        ``False`` means one row per required-K token. A backend must implement
        both or raise for the one it lacks.
        ``backend_state`` is the opaque runtime-owned instance returned by the
        backend bundle's ``create_state`` factory.
        """


class SparseAttentionBackend(Protocol):
    """Sparse attention kernels of one backend.

    ``MsaV1Inputs`` backends receive a distinct ``v`` and return a separate
    ``dv``; shared-KV (``MsaV2Inputs``) backends receive ``v=None`` and return
    a two-tuple with the combined gradient in ``dk``.
    """

    def prepare_attention(
        self,
        indexer_result: IndexerResult,
        meta: MsaCalcMeta,
        *,
        total_k: int,
        qhead_per_kv: int,
    ) -> object | None:
        pass

    def sparse_forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indexer_result: IndexerResult,
        meta: MsaCalcMeta,
        config: MsaConfig,
        v: torch.Tensor | None = None,
        *,
        attention_metadata: object | None = None,
        ignore_local_block: bool = False,
    ) -> SparseForwardResult:
        """``ignore_local_block`` also returns the LSE without the query's own block."""

    def sparse_backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        output: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        meta: MsaCalcMeta,
        config: MsaConfig,
        v: torch.Tensor | None = None,
        *,
        attention_metadata: object | None = None,
        sparse_attn_p_mode: str = "",
        q_fp8: torch.Tensor | None = None,
        kv_fp8: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        pass


class KlBackend(Protocol[_KlBackwardArgs]):
    def kl_backward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        meta: MsaCalcMeta,
        config: MsaConfig,
        *args: _KlBackwardArgs.args,
        **kwargs: _KlBackwardArgs.kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(dindex_q, dindex_k)`` in the layout ``index_k`` arrived in.

        ``compact_index_k`` follows the same contract as
        :meth:`IndexerBackend.indexer_forward`.
        """


def _is_varlen_causal(key: MsaRuntimeKey) -> bool:
    return (
        len(key.q_ranges) == len(key.cu_seqlens) - 1
        and all(
            q == k and mask == AttnMaskType.CAUSAL
            for q, k, mask in zip(key.q_ranges, key.k_ranges, key.attn_mask_type)
        )
        and {(q.start, q.end) for q in key.q_ranges}
        == set(zip(key.cu_seqlens, key.cu_seqlens[1:]))
    )


def _create_backend_state(key: MsaRuntimeKey, **kwargs) -> MsaBackendState:
    """Validate masks for a backend that consumes varlen metadata directly."""
    if not _is_varlen_causal(key):
        raise NotImplementedError(
            f"{key.config.kernel_backend.value} only supports segmented causal masks"
        )
    return MsaBackendState()


# Rows the plan compiler reads past the query count.
_PLAN_M_TILE = 256


def _build_mask_func(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: tuple[AttnMaskType, ...],
    total_q: int,
    total_k: int,
    n_max_func: int,
) -> torch.Tensor:
    """Convert rank-local native mask regions to the MM-SA Func ABI.

    The native converter supports at most 16 nonempty slices per Q before merging.
    """
    import magi_to_hstu_cuda

    func = magi_to_hstu_cuda.magi_to_hstu(
        q_ranges=_make_device_tensor(q_ranges.to_naive_ranges(), dtype=torch.int32),
        k_ranges=_make_device_tensor(k_ranges.to_naive_ranges(), dtype=torch.int32),
        mask_types=_make_device_tensor(
            [mask.to_int_type() for mask in attn_mask_type], dtype=torch.int32
        ),
        seqlen_q=total_q,
        seqlen_k=total_k,
        n_max_func=n_max_func,
    )
    return torch.nn.functional.pad(func, (0, _PLAN_M_TILE))[None, None]


def _prepare_tree_indexer(
    key: MsaRuntimeKey,
    meta: MsaCalcMeta,
    make_local_mask: Callable,
    total_k: int,
    load_kernel_ops: Callable,
) -> object | None:
    if _is_varlen_causal(key):
        return None

    import tvm_ffi

    q_ranges, k_ranges, attn_mask_type, max_slices = make_local_mask()
    total_q = meta.position_ids.numel()
    # Each Q fragment occupies the suffix of its packed-K interval.
    cu_seqlens_k = meta.index_k_layout.cu_seqlens_k
    q_lengths = meta.cu_seqlens_q[1:] - meta.cu_seqlens_q[:-1]
    local_block_positions = torch.repeat_interleave(
        cu_seqlens_k[1:] - meta.cu_seqlens_q[1:],
        q_lengths,
        output_size=total_q,
    ) + torch.arange(total_q, dtype=torch.int32, device=meta.cu_seqlens_q.device)
    func = _build_mask_func(
        q_ranges, k_ranges, attn_mask_type, total_q, total_k, 2 * max_slices + 1
    )
    with tvm_ffi.use_torch_stream():
        return load_kernel_ops().compile_tree_plan(
            func,
            total_q,
            total_k,
            local_block_positions,
        )


@dataclass(frozen=True)
class MsaBackend:
    """One backend bundle.

    ``input_type`` declares the serial input contract: :class:`MsaV2Inputs`
    backends share KV;
    :class:`MsaV1Inputs` backends take a distinct V.
    ``calc_msa`` validates the input variant against it. Each concrete indexer
    owns its exact call signature; the registry only records its capabilities.
    ``create_state`` returns a fresh backend-specific state for each runtime;
    the shared backend bundle itself must not retain runtime state.
    """

    indexer: IndexerBackend[...]
    sparse_attention: SparseAttentionBackend
    kl: KlBackend[...]
    validate_inputs: Callable[..., None]
    input_type: type[MsaV1Inputs] | type[MsaV2Inputs] = MsaV2Inputs
    create_state: Callable[..., MsaBackendState] = _create_backend_state


def _validate_tensor(
    tensor: torch.Tensor,
    name: str,
    trailing_shape: tuple[int, ...],
    device: torch.device,
    *,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> None:
    if (
        tensor.ndim != len(trailing_shape) + 1
        or tuple(tensor.shape[1:]) != trailing_shape
    ):
        raise ValueError(
            f"{name} must have shape [tokens, {', '.join(map(str, trailing_shape))}]"
        )
    if tensor.dtype not in dtypes:
        names = ", ".join(str(dtype) for dtype in dtypes)
        raise TypeError(f"{name} must use one of: {names}")
    if not tensor.is_cuda or tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous CUDA data on {device}")


_BACKEND_FACTORIES: dict[MsaKernelBackend, Callable[[], MsaBackend]] = {}


def register_msa_backend(
    name: MsaKernelBackend,
    factory: Callable[[], MsaBackend],
    *,
    replace: bool = False,
) -> None:
    if not isinstance(name, MsaKernelBackend):
        raise TypeError("backend name must be an MsaKernelBackend")
    if name in _BACKEND_FACTORIES and not replace:
        raise ValueError(f"MSA backend {name.value!r} is already registered")
    _BACKEND_FACTORIES[name] = factory
    get_msa_backend.cache_clear()


@lru_cache(maxsize=None)
def get_msa_backend(name: MsaKernelBackend) -> MsaBackend:
    if not isinstance(name, MsaKernelBackend):
        raise TypeError("backend name must be an MsaKernelBackend")
    try:
        factory = _BACKEND_FACTORIES[name]
    except KeyError as error:
        available = ", ".join(
            backend.value
            for backend in sorted(_BACKEND_FACTORIES, key=lambda x: x.value)
        )
        raise ValueError(
            f"MSA backend {name.value!r} is not registered; "
            f"available backends: {available}"
        ) from error
    return factory()
