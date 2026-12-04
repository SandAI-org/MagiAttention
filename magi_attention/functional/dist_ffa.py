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

"""FFA launches for a distributed attention stage."""

import torch

from magi_attention import env
from magi_attention.common import AttnForwardMeta
from magi_attention.common.enum import MagiAttentionKernelBackend
from magi_attention.meta.collection.calc_meta import AttnArg

from .flex_flash_attn import _flex_flash_attn_backward, _flex_flash_attn_forward


def dist_ffa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_arg: AttnArg,
    softmax_scale: float | None,
    softcap: float,
    *,
    backend: MagiAttentionKernelBackend,
    sink: torch.Tensor | None = None,
    sm_margin: int = 0,
    return_max_logits: bool = False,
    max_logits: torch.Tensor | None = None,
    pack_gqa: bool | None = None,
    out_acc: torch.Tensor | None = None,
    lse_acc: torch.Tensor | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, AttnForwardMeta]:
    """Evaluate one stage and return its FP32 output and metadata."""
    ffa_args = attn_arg.to_ffa_args(is_bwd=False)
    if not ffa_args:
        raise RuntimeError("dist_ffa_fwd called with skip_attn_fwd=True")
    cutedsl = backend == MagiAttentionKernelBackend.CUTEDSL
    direct_store = attn_arg.disable_fwd_atomic_reduction and (
        attn_arg.fwd_args_q_sorted if cutedsl else out_acc is None
    )

    return _flex_flash_attn_forward(
        q=q,
        k=k,
        v=v,
        sink=sink,
        # CUTLASS can reduce directly into the preceding stage's output/LSE.
        out=None if cutedsl else out_acc,
        lse=None if cutedsl else lse_acc,
        **ffa_args,
        softmax_scale=softmax_scale,
        softcap=softcap,
        out_type=torch.float32,
        disable_fwd_atomic_reduction=direct_store,
        deterministic=deterministic,
        sm_margin=sm_margin,
        max_outer_range_width=attn_arg.q_ranges.max_seqlen if cutedsl else None,
        max_seqlen_k=attn_arg.k_ranges.max_seqlen if cutedsl else None,
        # AttnArg already supplies the merged range relations.
        range_merge=not cutedsl and env.general.is_range_merge_enable(),
        fill_uncovered_rows=cutedsl and attn_arg.fwd_args_q_coverage_end != q.shape[0],
        pack_gqa=pack_gqa if cutedsl else False,
        return_max_logits=return_max_logits,
        max_logits=max_logits if return_max_logits else None,
        backend=backend,
    )


def dist_ffa_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    attn_arg: AttnArg,
    softmax_scale: float | None,
    softcap: float,
    *,
    backend: MagiAttentionKernelBackend,
    dq_acc: torch.Tensor | None = None,
    dk: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    sink: torch.Tensor | None = None,
    sm_margin: int = 0,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute one stage's FP32 gradients, accumulating dQ if supplied."""
    ffa_args = attn_arg.to_ffa_args(is_bwd=True)
    if not ffa_args:
        raise RuntimeError("dist_ffa_bwd called with skip_attn_bwd=True")
    cutedsl = backend == MagiAttentionKernelBackend.CUTEDSL

    return _flex_flash_attn_backward(
        q=q,
        k=k,
        v=v,
        out=o,
        lse=lse,
        dout=do,
        dq=dq_acc,
        dk=dk,
        dv=dv,
        sink=sink,
        sink_layout="sh",
        **ffa_args,
        softmax_scale=softmax_scale,
        softcap=softcap,
        deterministic=deterministic,
        max_seqlen_q=attn_arg.q_ranges.max_seqlen if cutedsl else None,
        max_seqlen_k=attn_arg.k_ranges.max_seqlen if cutedsl else None,
        declared_q_full_coverage=(
            cutedsl and attn_arg.bwd_args_q_coverage_end == q.shape[0]
        ),
        declared_k_full_coverage=(
            cutedsl and attn_arg.bwd_args_k_partition_end == k.shape[0]
        ),
        disable_fwd_atomic_reduction=(
            cutedsl
            and attn_arg.disable_fwd_atomic_reduction
            and attn_arg.bwd_args_q_sorted
        ),
        disable_bwd_dkv_atomic_reduction=attn_arg.disable_bwd_dkv_atomic_reduction,
        range_merge=not cutedsl and env.general.is_range_merge_enable(),
        dq_type=torch.float32,
        dk_type=torch.float32,
        dv_type=torch.float32,
        sm_margin=sm_margin,
        cat_gqa=env.general.is_cat_gqa_enable(),
        bwd_pack_factor=env.general.bwd_pack_factor() if cutedsl else 1,
        backend=backend,
    )
