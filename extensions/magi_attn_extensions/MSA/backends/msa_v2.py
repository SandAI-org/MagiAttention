# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Shared-KV M3-Pro (MSAV2) kernel backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import torch
from msa_v2.attention.interface import (
    sparse_attn_fp8_varlen_func,
    sparse_attn_varlen_bwd_func,
    sparse_attn_varlen_func,
)
from msa_v2.indexer.interface import (
    IndexerSchedule,
    indexer_gemm_topk,
    prepare_indexer_schedule,
)
from msa_v2.indexer_tree import compile_plan
from msa_v2.indexer_tree import forward as indexer_tree_forward
from msa_v2.kl.interface import sparse_kl_bwd_cute

from ..types import (
    IndexerResult,
    MsaCalcMeta,
    MsaConfig,
    MsaKernelBackend,
    MsaRuntimeKey,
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


class MSAv2Property:
    """Shape and block properties of the concrete M3-Pro backend."""

    NUM_Q_HEADS = 128
    NUM_KV_HEADS = 1
    HEAD_DIM_QK = 256
    HEAD_DIM_V = 192
    NUM_INDEX_HEADS = 16
    INDEX_HEAD_DIM = 128
    SPARSE_BLOCK_SIZE = 16
    # Compact index-K rows per sparse block; the kernel contract is fixed.
    INDEX_K_ROWS_PER_BLOCK = 4


@dataclass(frozen=True)
class _MsaKernelOps:
    indexer_forward: Callable
    prepare_indexer_schedule: Callable
    indexer_tree_forward: Callable
    compile_tree_plan: Callable
    sparse_forward: Callable
    sparse_forward_fp8: Callable
    sparse_backward: Callable
    kl_backward_cute: Callable


@lru_cache(maxsize=1)
def _load_msa_kernel_ops() -> _MsaKernelOps:
    return _MsaKernelOps(
        indexer_forward=indexer_gemm_topk,
        prepare_indexer_schedule=prepare_indexer_schedule,
        indexer_tree_forward=indexer_tree_forward,
        compile_tree_plan=compile_plan,
        sparse_forward=sparse_attn_varlen_func,
        sparse_forward_fp8=sparse_attn_fp8_varlen_func,
        sparse_backward=sparse_attn_varlen_bwd_func,
        kl_backward_cute=sparse_kl_bwd_cute,
    )


def _validate_msa_inputs(
    q: torch.Tensor,
    shared_kv: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    local_token_count: int,
    *,
    deferred_index_k_quant: bool = False,
) -> None:
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    device = q.device
    activation_dtypes = (torch.bfloat16, torch.float8_e4m3fn)
    _validate_tensor(
        q,
        "q",
        (MSAv2Property.NUM_Q_HEADS, MSAv2Property.HEAD_DIM_QK),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        shared_kv,
        "shared_kv",
        (MSAv2Property.NUM_KV_HEADS, MSAv2Property.HEAD_DIM_QK),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        index_q,
        "index_q",
        (MSAv2Property.NUM_INDEX_HEADS, MSAv2Property.INDEX_HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    _validate_tensor(
        index_k,
        "index_k",
        (MSAv2Property.NUM_KV_HEADS, MSAv2Property.INDEX_HEAD_DIM),
        device,
        dtypes=activation_dtypes,
    )
    if not (
        q.shape[0]
        == shared_kv.shape[0]
        == index_q.shape[0]
        == index_k.shape[0]
        == local_token_count
    ):
        raise ValueError("all calc_msa inputs must contain the key's local token count")
    # Index-K compression defers the QAT payload until after communication and
    # compression; the runtime checks the deferred payload against index Q.
    if not (
        q.dtype == shared_kv.dtype
        and (deferred_index_k_quant or index_q.dtype == index_k.dtype)
    ):
        raise TypeError(
            "MSA v2 attention and indexer operands must each use a matching dtype"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 10:
        raise RuntimeError(
            f"MSAV2 requires an SM100-family GPU, got sm_{capability[0]}{capability[1]}"
        )


@dataclass
class MsaV2BackendState(MsaBackendState):
    """Plans and length-derived schedules shared only within one runtime."""

    tree_indexer_plan: object | None = None
    indexer_schedules: dict[bool, IndexerSchedule] = field(default_factory=dict)


def _create_backend_state(
    key: MsaRuntimeKey,
    meta: MsaCalcMeta,
    make_local_mask: Callable,
    total_k: int,
) -> MsaV2BackendState:
    return MsaV2BackendState(
        tree_indexer_plan=_prepare_tree_indexer(
            key, meta, make_local_mask, total_k, _load_msa_kernel_ops
        )
    )


def _expand_index_k(index_k: torch.Tensor, meta: MsaCalcMeta) -> torch.Tensor:
    """Expand compact index-K rows back to one row per required-K token."""

    compression = meta.index_k_layout.compression
    if compression is None:
        raise ValueError("compact index K requires a compression context")
    sizes = compression.sizes.to(device=index_k.device)
    return index_k.repeat_interleave(sizes, dim=0)


class _MsaV2Backend(
    IndexerBackend[...],
    SparseAttentionBackend,
    KlBackend[[]],
):
    @property
    def ops(self) -> _MsaKernelOps:
        return _load_msa_kernel_ops()

    def indexer_forward(
        self,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        meta: MsaCalcMeta,
        config: MsaConfig,
        *,
        backend_state: MsaV2BackendState,
        compact_index_k: bool = False,
        ignore_local_block: bool = False,
    ) -> IndexerResult:
        """Run the indexer with a reusable schedule and invocation-owned outputs.

        ``indexer_gemm_topk`` allocates a workspace when none is passed;
        that workspace owns the returned outputs, so each invocation remains
        valid through backward while the length-derived schedule is reused.
        """
        layout = meta.index_k_layout
        cu_seqlens_k, cu_seqlens_ki = layout.kernel_cu_seqlens(compact_index_k)
        plan = backend_state.tree_indexer_plan
        if plan is None:
            schedules = backend_state.indexer_schedules
            if compact_index_k not in schedules:
                schedules[compact_index_k] = self.ops.prepare_indexer_schedule(
                    meta.cu_seqlens_q,
                    cu_seqlens_k,
                    cu_seqlens_ki=cu_seqlens_ki,
                    total_q=index_q.shape[0],
                    fragment_indices=meta.fragment_indices,
                    use_fp16_score=config.use_fp16_score,
                )
            topk_idx, topk_length, topk_lse, _ = self.ops.indexer_forward(
                qi=index_q.detach(),
                ki=index_k.detach(),
                cu_seqlens_q=meta.cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                cu_seqlens_ki=cu_seqlens_ki,
                schedule=schedules[compact_index_k],
                fragment_indices=meta.fragment_indices,
                max_seqlen_q=meta.max_seqlen_q,
                max_seqlen_k=meta.max_seqlen_k,
                sm_scale=meta.indexer_softmax_scale,
                init_blocks=meta.init_blocks,
                local_blocks=meta.local_blocks,
                causal=True,
                deterministic=meta.deterministic,
                use_fp16_score=config.use_fp16_score,
                ignore_local_block=ignore_local_block,
            )
        else:
            # Omit workspace: backward retains this invocation's indexer outputs.
            # The tree indexer still addresses index K by token, so a compact
            # layout is expanded back through the same window decomposition.
            topk_idx, topk_length, topk_lse, _ = self.ops.indexer_tree_forward(
                index_q.detach(),
                (
                    _expand_index_k(index_k.detach(), meta)
                    if compact_index_k
                    else index_k.detach()
                ),
                plan,
                sm_scale=meta.indexer_softmax_scale,
                block_bases=meta.q_block_bases,
                deterministic=meta.deterministic,
                use_fp16_score=config.use_fp16_score,
                init_blocks=meta.init_blocks,
                local_blocks=meta.local_blocks,
                ignore_local_block=ignore_local_block,
            )
        if meta.valid_q_mask is not None:
            topk_length.masked_fill_(~meta.valid_q_mask.unsqueeze(0), 0)
        expected = (index_q.shape[0], index_q.shape[1])
        if (
            topk_lse.shape != expected
            or topk_lse.dtype != torch.float32
            or not topk_lse.is_contiguous()
        ):
            raise ValueError("topk_lse must be contiguous FP32 [Tq, Hi]")
        # The MSA indexer already merges partition functions across heads
        # and broadcasts their log-mean. Keep this normalization unchanged for KL.
        return IndexerResult(
            index_map=topk_idx,
            backend_contexts=(topk_length, topk_lse),
        )

    def prepare_attention(
        self,
        indexer_result: IndexerResult,
        meta: MsaCalcMeta,
        *,
        total_k: int,
        qhead_per_kv: int,
    ) -> None:
        return None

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
        assert v is None, "MSAV2 shares K=V; v must be None"
        assert attention_metadata is None, "MSAV2 has no attention metadata"
        cu_seqlens_k = meta.index_k_layout.cu_seqlens_k
        topk_length = indexer_result.backend_contexts[0]
        sparse_forward = (
            self.ops.sparse_forward_fp8
            if q.dtype == torch.float8_e4m3fn
            else self.ops.sparse_forward
        )
        sparse_forward_kwargs = dict(
            cu_seqlens_q=meta.cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            fragment_indices=meta.fragment_indices,
            topK_length=topk_length,
            sparse_block_size=MSAv2Property.SPARSE_BLOCK_SIZE,
            softmax_scale=meta.softmax_scale,
            return_lse=True,
            head_dim_v=MSAv2Property.HEAD_DIM_V,
            ignore_local_block=ignore_local_block,
        )
        if q.dtype != torch.float8_e4m3fn:
            sparse_forward_kwargs.update(
                max_seqlen_k=meta.max_seqlen_k,
                deterministic=meta.deterministic,
            )
        output, *sparse_lses = sparse_forward(
            q.detach(),
            kv.detach(),
            indexer_result.index_map,
            **sparse_forward_kwargs,
        )
        # Full LSE remains first for attention backward; KL uses the last entry.
        return SparseForwardResult(output=output, backend_contexts=tuple(sparse_lses))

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
        compact_index_k: bool = False,
        ignore_local_block: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if meta.kl_loss_coeff == 0:
            return torch.zeros_like(index_q), torch.zeros_like(index_k)
        cu_seqlens_k, cu_seqlens_ki = meta.index_k_layout.kernel_cu_seqlens(
            compact_index_k
        )

        # The kernel drops each query's own block from the unchanged top-k
        # metadata; the indexer and sparse LSEs then come from nonlocal sets.
        topk_length = indexer_backend_contexts[0]
        topk_lse = indexer_backend_contexts[1]
        sparse_lse = sparse_backend_contexts[-1]
        # Compact KI reaches this call unchanged; the returned dKI matches the
        # layout this call consumed.
        return self.ops.kl_backward_cute(
            q=q.detach(),
            k=kv.detach(),
            lse=sparse_lse,
            qi=index_q.detach(),
            ki=index_k.detach(),
            lsei=topk_lse,
            topk_idx=index_map,
            topk_length=topk_length,
            cu_seqlens_q=meta.cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            sm_scale=meta.softmax_scale,
            sm_scale_i=meta.indexer_softmax_scale,
            loss_coeff=meta.kl_loss_coeff,
            # Use the fused 1-k kernel for both compact and expanded KI.
            # It writes dKI directly to the layout consumed by the call.
            method="1-k",
            deterministic=meta.deterministic,
            fragment_indices=meta.fragment_indices,
            ignore_local_block=ignore_local_block,
            cu_seqlens_ki=cu_seqlens_ki,
        )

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert v is None, "MSAV2 shares K=V; v must be None"
        assert attention_metadata is None, "MSAV2 has no attention metadata"
        topk_length = indexer_backend_contexts[0]
        sparse_lse = sparse_backend_contexts[0]

        return self.ops.sparse_backward(
            q.detach(),
            kv.detach(),
            dout.contiguous(),
            output,
            sparse_lse,
            index_map,
            cu_seqlens_q=meta.cu_seqlens_q,
            cu_seqlens_k=meta.index_k_layout.cu_seqlens_k,
            fragment_indices=meta.fragment_indices,
            topK_length=topk_length,
            sparse_block_size=MSAv2Property.SPARSE_BLOCK_SIZE,
            softmax_scale=meta.softmax_scale,
            max_seqlen_k=meta.max_seqlen_k,
            deterministic=meta.deterministic,
            sparse_attn_p_mode=sparse_attn_p_mode,
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
        )


def _make_msav2_backend() -> MsaBackend:
    backend = _MsaV2Backend()
    return MsaBackend(
        indexer=backend,
        sparse_attention=backend,
        kl=backend,
        validate_inputs=_validate_msa_inputs,
        create_state=_create_backend_state,
    )


register_msa_backend(MsaKernelBackend.MSAV2, _make_msav2_backend)
