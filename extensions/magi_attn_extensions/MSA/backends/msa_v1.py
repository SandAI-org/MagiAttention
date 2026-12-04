# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Separate-value D=128 (MSAV1) kernel backend."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch

from ..types import (
    IndexerResult,
    MsaCalcMeta,
    MsaConfig,
    MsaKernelBackend,
    MsaRuntimeKey,
    MsaV1Inputs,
    SparseForwardResult,
)
from .base import (
    IndexerBackend,
    KlBackend,
    MsaBackend,
    MsaBackendState,
    SparseAttentionBackend,
    _prepare_tree_indexer,
    _validate_tensor,
    register_msa_backend,
)


class MSAv1Property:
    """Fixed shape and block properties of the MSA v1 backend."""

    HEAD_DIM = 128
    NUM_Q_HEADS = 64
    NUM_KV_HEADS = 4
    INDEX_HEAD_DIM = 128
    NUM_INDEX_HEADS = 4
    NUM_INDEX_K_HEADS = 1
    SPARSE_BLOCK_SIZE = 128
    QHEAD_PER_KV = 16
    TOPK = 16


@dataclass(frozen=True)
class _MsaV1KernelOps:
    indexer_forward: Callable
    indexer_tree_forward: Callable
    compile_tree_plan: Callable
    prepare_attention: Callable
    sparse_forward: Callable
    sparse_backward: Callable
    kl_bwd: Callable


_KERNEL_INIT_BLOCKS = 0
_KERNEL_LOCAL_BLOCKS = 1


@lru_cache(maxsize=1)
def _load_msa_v1_kernel_ops() -> _MsaV1KernelOps:
    try:
        indexer_module = importlib.import_module("msa_v1.indexer")
        indexer_tree_module = importlib.import_module("msa_v1.indexer_tree")
        attention_module = importlib.import_module("msa_v1.attention")
        kl_module = importlib.import_module("msa_v1.kl")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "MSA v1 kernels are unavailable. Install magi_attn_extensions "
            "with its minimax-msa dependency. "
            f"Original error: {error!r}"
        ) from error
    return _MsaV1KernelOps(
        indexer_forward=indexer_module.forward,
        indexer_tree_forward=indexer_tree_module.forward,
        compile_tree_plan=indexer_tree_module.compile_plan,
        prepare_attention=attention_module.prepare,
        sparse_forward=attention_module.forward,
        sparse_backward=attention_module.backward,
        kl_bwd=kl_module.backward,
    )


def _validate_msav1_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    local_token_count: int,
) -> None:
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    device = q.device
    activation_dtypes = (torch.bfloat16, torch.float8_e4m3fn)
    _validate_tensor(
        q,
        "q",
        (MSAv1Property.NUM_Q_HEADS, MSAv1Property.HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        k,
        "k",
        (MSAv1Property.NUM_KV_HEADS, MSAv1Property.HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        v,
        "v",
        (MSAv1Property.NUM_KV_HEADS, MSAv1Property.HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        index_q,
        "index_q",
        (MSAv1Property.NUM_INDEX_HEADS, MSAv1Property.INDEX_HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        index_k,
        "index_k",
        (MSAv1Property.NUM_INDEX_K_HEADS, MSAv1Property.INDEX_HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    if not (
        q.shape[0]
        == k.shape[0]
        == v.shape[0]
        == index_q.shape[0]
        == index_k.shape[0]
        == local_token_count
    ):
        raise ValueError(
            "all calc_msa_v1 inputs must contain the key's local token count"
        )
    if not (q.dtype == k.dtype == v.dtype and index_q.dtype == index_k.dtype):
        raise TypeError(
            "MSA v1 attention and indexer operands must each use a matching dtype"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 10:
        raise RuntimeError(
            f"MSAV1 requires an SM100-family GPU, got sm_{capability[0]}{capability[1]}"
        )


def _validate_indexer_statics(meta: MsaCalcMeta, config: MsaConfig) -> None:
    if config.topk_blocks != MSAv1Property.TOPK:
        raise ValueError(
            f"the CuTe indexer hardcodes topk={MSAv1Property.TOPK}, "
            f"got {config.topk_blocks}"
        )
    if (
        meta.init_blocks != _KERNEL_INIT_BLOCKS
        or meta.local_blocks != _KERNEL_LOCAL_BLOCKS
    ):
        raise ValueError(
            f"the CuTe indexer hardcodes init_blocks={_KERNEL_INIT_BLOCKS} and "
            f"local_blocks={_KERNEL_LOCAL_BLOCKS}, got "
            f"{meta.init_blocks}/{meta.local_blocks}"
        )
    expected_scale = MSAv1Property.INDEX_HEAD_DIM**-0.5
    if abs(meta.indexer_softmax_scale - expected_scale) > 1e-6 * expected_scale:
        raise ValueError(
            f"the CuTe indexer hardcodes sm_scale={expected_scale}, "
            f"got {meta.indexer_softmax_scale}"
        )


@dataclass
class MsaV1BackendState(MsaBackendState):
    tree_indexer_plan: object | None = None


def _create_backend_state(
    key: MsaRuntimeKey,
    meta: MsaCalcMeta,
    make_local_mask: Callable,
    total_k: int,
) -> MsaV1BackendState:
    return MsaV1BackendState(
        tree_indexer_plan=_prepare_tree_indexer(
            key, meta, make_local_mask, total_k, _load_msa_v1_kernel_ops
        )
    )


class _MsaV1Backend(IndexerBackend[...], SparseAttentionBackend, KlBackend[...]):
    @property
    def ops(self) -> _MsaV1KernelOps:
        return _load_msa_v1_kernel_ops()

    def prepare_attention(
        self,
        indexer_result: IndexerResult,
        meta: MsaCalcMeta,
        *,
        total_k: int,
        qhead_per_kv: int,
    ) -> object:
        if qhead_per_kv != MSAv1Property.QHEAD_PER_KV:
            raise ValueError(
                f"MSAV1 requires qhead_per_kv={MSAv1Property.QHEAD_PER_KV}, "
                f"got {qhead_per_kv}"
            )
        cu_seqlens_k = meta.index_k_layout.cu_seqlens_k
        return self.ops.prepare_attention(
            indexer_result.index_map,
            meta.cu_seqlens_q,
            cu_seqlens_k,
            total_k=total_k,
            total_rows=meta.total_k_rows,
            max_seqlen_q=meta.max_seqlen_q,
            max_seqlen_k=meta.max_seqlen_k,
            fragment_indices=meta.fragment_indices,
            prepare_kl_schedule=meta.kl_loss_coeff != 0,
            deterministic=meta.deterministic,
        )

    def indexer_forward(
        self,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        meta: MsaCalcMeta,
        config: MsaConfig,
        *,
        backend_state: MsaV1BackendState,
    ) -> IndexerResult:
        _validate_indexer_statics(meta, config)
        plan = backend_state.tree_indexer_plan
        cu_seqlens_k = meta.index_k_layout.cu_seqlens_k
        if plan is None:
            topk_idx, idx_lse = self.ops.indexer_forward(
                index_q.detach(),
                index_k.detach(),
                cu_seqlens_q=meta.cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_k,
                max_seqlen_q=meta.max_seqlen_q,
                max_seqlen_kv=meta.max_seqlen_k,
                fragment_indices=meta.fragment_indices,
                lse_temperature=config.kl_temperature,
                deterministic=meta.deterministic,
                use_fp16_score=config.use_fp16_score,
            )
        else:
            topk_idx, idx_lse = self.ops.indexer_tree_forward(
                index_q.detach(),
                index_k.detach(),
                plan,
                block_bases=meta.q_block_bases,
                lse_temperature=config.kl_temperature,
                deterministic=meta.deterministic,
                use_fp16_score=config.use_fp16_score,
            )
        if meta.valid_q_mask is not None:
            topk_idx.masked_fill_(~meta.valid_q_mask.view(1, -1, 1), -1)
        return IndexerResult(
            index_map=topk_idx,
            backend_contexts=(idx_lse.contiguous(),),
        )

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
        del ignore_local_block
        if v is None or attention_metadata is None:
            raise ValueError("MSA v1 sparse forward requires v and attention_metadata")
        need_kl = meta.kl_loss_coeff != 0
        with torch.no_grad():
            result = self.ops.sparse_forward(
                q.detach(),
                kv.detach(),
                v.detach(),
                attention_metadata,
                softmax_scale=meta.softmax_scale,
                return_softmax_lse=True,
                lse_temperature_scale=config.kl_temperature,
                return_temperature_lse=need_kl,
                partial_dtype=torch.bfloat16,
                deterministic=meta.deterministic,
            )
        backend_contexts: tuple[torch.Tensor, ...]
        if need_kl:
            output, sparse_lse, temperature_lse = result
            backend_contexts = (sparse_lse, temperature_lse)
        else:
            output, sparse_lse = result
            backend_contexts = (sparse_lse,)
        return SparseForwardResult(output=output, backend_contexts=backend_contexts)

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
        *,
        attention_metadata: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MSA v1 CuTe KL backward on the unique required-K layout.

        ``kl_temperature`` folds into both score scales. The temperature LSEs
        come from the sparse forward in ``[Q, 64]`` layout and the v1 indexer
        in ``[4, Q]`` layout, matching the kernel's precomputed-LSE contract.
        """
        if meta.kl_loss_coeff == 0:
            return torch.zeros_like(index_q), torch.zeros_like(index_k)
        idx_lse = indexer_backend_contexts[0]
        sparse_temperature_lse = sparse_backend_contexts[1]
        dindex_q, dindex_k = self.ops.kl_bwd(
            q.detach().contiguous(),
            kv.detach().contiguous(),
            sparse_temperature_lse.contiguous(),
            index_q.detach().contiguous(),
            index_k.detach().contiguous(),
            idx_lse.contiguous(),
            attention_metadata,
            softmax_scale=float(meta.softmax_scale / config.kl_temperature),
            indexer_softmax_scale=float(
                meta.indexer_softmax_scale / config.kl_temperature
            ),
            loss_coeff=float(meta.kl_loss_coeff),
            deterministic=meta.deterministic,
        )
        return dindex_q, dindex_k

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if v is None or attention_metadata is None:
            raise ValueError("MSA v1 sparse backward requires v and attention_metadata")
        sparse_lse = sparse_backend_contexts[0]
        dq, dk, dv = self.ops.sparse_backward(
            q.detach(),
            kv.detach(),
            v.detach(),
            dout.contiguous(),
            output,
            sparse_lse,
            attention_metadata,
            softmax_scale=meta.softmax_scale,
            sparse_attn_p_mode=sparse_attn_p_mode,
            q_fp8=q_fp8,
            k_fp8=kv_fp8,
            deterministic=meta.deterministic,
        )
        return dq, dk, dv


def _make_msav1_backend() -> MsaBackend:
    backend = _MsaV1Backend()
    return MsaBackend(
        indexer=backend,
        sparse_attention=backend,
        kl=backend,
        validate_inputs=_validate_msav1_inputs,
        input_type=MsaV1Inputs,
        create_state=_create_backend_state,
    )


register_msa_backend(MsaKernelBackend.MSAV1, _make_msav1_backend)
