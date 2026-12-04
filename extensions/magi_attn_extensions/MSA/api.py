# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from magi_attention.api.magi_attn_interface import GeneralAttnMaskType
from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.meta.solver.dispatch_solver import DispatchConfig

from .runtime import (
    clear_runtime_cache,
    get_runtime_mgr,
    init_msa_runtime_key,
    init_msa_runtime_mgr,
)
from .types import (
    DEFAULT_MSA_DISPATCH_CONFIG,
    MsaConfig,
    MsaResult,
    MsaRuntimeKey,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
)


def make_magi_msa_key(
    cu_seqlens: torch.Tensor | Sequence[int],
    cp_group_or_mesh: dist.ProcessGroup | DeviceMesh,
    *,
    config: MsaConfig,
    dispatch_config: DispatchConfig = DEFAULT_MSA_DISPATCH_CONFIG,
    seqused_q: torch.Tensor | Sequence[int] | None = None,
    q_ranges: AttnRanges | None = None,
    k_ranges: AttnRanges | None = None,
    attn_mask_type: GeneralAttnMaskType = AttnMaskType.CAUSAL,
    comm_capacity_tokens: int | None = None,
) -> MsaRuntimeKey:
    """Create/cache the static packed-varlen MSA CP runtime.

    ``cu_seqlens`` and optional ``seqused_q`` must be host metadata.
    ``seqused_q[b]`` is the valid prefix length inside the physical range
    ``[cu_seqlens[b], cu_seqlens[b + 1])``. CP1 uses a real world-size-one
    process group, matching the native MagiAttention API. Kernel
    implementations and mutable per-forward state are not exposed through the
    returned key. ``comm_capacity_tokens`` optionally fixes the communication
    capacity across keys with different physical lengths. It must cover the
    current packed length and be divisible by the CP size.

    The default dispatch uses the hierarchical solver for CP > 1. Pass a
    ``DispatchConfig`` with ``alg=MinHeapDispatchAlg()`` to select MinHeap.

    Q/K ranges and ``attn_mask_type`` follow the native Magi flexible-mask API.
    Omit them for segmented causal attention. Explicit masks must contain one
    CAUSAL self region per cu_seqlens segment, optionally with preceding FULL
    K regions. Range inputs must not be mutated after key creation.
    """

    key = init_msa_runtime_key(
        cu_seqlens,
        cp_group_or_mesh,
        config,
        dispatch_config,
        seqused_q=seqused_q,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=attn_mask_type,
        comm_capacity_tokens=comm_capacity_tokens,
    )
    init_msa_runtime_mgr(key)
    return key


def dispatch(x: torch.Tensor, key: MsaRuntimeKey) -> torch.Tensor:
    """Dispatch a get-batch tensor into this rank's static query ownership."""

    return get_runtime_mgr(key).dispatch_qo(x)


def undispatch(x: torch.Tensor, key: MsaRuntimeKey) -> torch.Tensor:
    """Restore a local query-ordered tensor to global packed token order."""

    return get_runtime_mgr(key).undispatch_qo(x)


def get_position_ids(key: MsaRuntimeKey) -> torch.Tensor:
    """Return semantic RoPE positions for the dispatched local tokens.

    TREE positions count visible ancestor tokens followed by the offset within
    the causal self region. Kernel addressing retains its separate compact-K
    offsets in the internal calculation metadata.
    """

    return get_runtime_mgr(key).get_position_ids()


def calc_msa(
    inputs: MsaV1Inputs | MsaV2Inputs,
    key: MsaRuntimeKey,
) -> MsaResult:
    """Run serial CP MSA; the numerical baseline for the scheduled path.

    Inputs must match the backend: shared KV for v2, separate K/V for v1.
    """

    runtime_mgr = get_runtime_mgr(key)
    if isinstance(inputs, MsaV2Inputs):
        output = runtime_mgr.calc_msa_v2(
            inputs.q,
            inputs.shared_kv,
            inputs.index_q,
            inputs.index_k,
        )
        return MsaResult(output=output)
    if isinstance(inputs, MsaV1Inputs):
        output = runtime_mgr.calc_msa_v1(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.index_q,
            inputs.index_k,
        )
        return MsaResult(output=output)
    raise TypeError(
        f"calc_msa inputs must be MsaV1Inputs or MsaV2Inputs, got {type(inputs).__name__}"
    )


def calc_msa_scheduled(
    hidden_states: torch.Tensor,
    key: MsaRuntimeKey,
    *,
    schedule_ops: MsaV1ScheduleOps | MsaV2ScheduleOps,
) -> MsaResult:
    """Run MSA with model projections scheduled around communication and kernels.

    ``hidden_states`` is this rank's dispatched model activation before the
    index-QK and sparse-QK(V) projections owned by ``schedule_ops``.
    """

    runtime_mgr = get_runtime_mgr(key)
    if isinstance(schedule_ops, MsaV2ScheduleOps):
        output = runtime_mgr.calc_msa_v2_scheduled(
            hidden_states,
            schedule_ops,
        )
        return MsaResult(output=output)
    if isinstance(schedule_ops, MsaV1ScheduleOps):
        output = runtime_mgr.calc_msa_v1_scheduled(
            hidden_states,
            schedule_ops,
        )
        return MsaResult(output=output)
    raise TypeError(
        "schedule_ops must be MsaV1ScheduleOps or "
        f"MsaV2ScheduleOps, got {type(schedule_ops).__name__}"
    )


def clear_cache(cp_group: dist.ProcessGroup | None = None) -> None:
    """Clear all cached MSA runtimes, or only runtimes for one CP group."""

    clear_runtime_cache(cp_group)


__all__ = [
    "calc_msa",
    "calc_msa_scheduled",
    "clear_cache",
    "dispatch",
    "get_position_ids",
    "make_magi_msa_key",
    "undispatch",
]
