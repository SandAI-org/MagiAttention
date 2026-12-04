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

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch.autograd.function import FunctionCtx

from magi_attention import env
from magi_attention.common import AttnForwardMeta
from magi_attention.common.enum import AttnSinkLayout, MagiAttentionKernelBackend
from magi_attention.common.ranges import AttnRanges
from magi_attention.meta.collection.calc_meta import FA4AttnArg
from magi_attention.utils import nvtx
from magi_attention.utils.arch import is_blackwell

from ._flex_flash_attn_jit import _snapshot_env, get_ffa_jit_mod
from .fa4 import fa4_bwd, fa4_fwd
from .utils import (
    FFARanges,
    contiguous_ffa_inputs,
    maybe_profile_ffa_ctx,
    prepare_ffa_bwd_buffers,
    prepare_ffa_fwd_buffers,
    prepare_ffa_ranges,
    prepare_index_sparse_bwd,
    profile_mode,
    sparse_ffa_flags,
    start_ffa_prepare_event,
    torch_custom_op,
    torch_register_fake,
    validate_block_sparse,
    validate_bwd_layout,
    validate_bwd_schedule,
    validate_fa4_options,
    validate_ffa_mask,
    validate_index_sparse,
)

if TYPE_CHECKING:
    from magi_attention.kernel.cutedsl.ffa_utils import TorchFlexAttnArgs
    from magi_attention.kernel.cutedsl.range_merge import RangeMergePlan


def _resolve_ffa_backend(
    q: torch.Tensor, backend: MagiAttentionKernelBackend | None
) -> MagiAttentionKernelBackend:
    if backend is not None:
        return backend
    if is_blackwell(q.device):
        return MagiAttentionKernelBackend.CUTEDSL

    return MagiAttentionKernelBackend.FFA


# -------------------       ffa forward   ------------------- #


@torch_custom_op(
    "flex_flash_attn::_flex_flash_attn_forward_compilable",
    # NOTE: had better NOT use "out" in args since it is a reserved special arg for torch.compile
    mutates_args=("out_", "lse", "max_logits"),
    device_types="cuda",
)
def _flex_flash_attn_forward_compilable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    sink_layout: str,
    out_: torch.Tensor,
    lse: torch.Tensor,
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    softmax_scale: float,
    softcap: float,
    out_type: torch.dtype | None,
    disable_fwd_atomic_reduction: bool,
    deterministic: bool,
    sm_margin: int,
    kblock_m: int | None,
    kblock_n: int | None,
    max_outer_range_width: int | None,
    range_merge: bool,
    merge_q_ranges: torch.Tensor | None,
    fwd_qk_map: torch.Tensor | None,
    fwd_unique_count: torch.Tensor | None,
    swap_ab: bool,
    pack_gqa: bool,
    block_sparse: bool,
    index_sparse: bool,
    index_sparse_indices: torch.Tensor | None,
    inner_indices_cnt: int,
    return_max_logits: bool,
    max_logits: torch.Tensor | None,
    sparse_k_block_size: int,
) -> None:
    """torch.ops.flex_flash_attn._flex_flash_attn_forward_compilable"""
    mod = get_ffa_jit_mod(
        direction="fwd",
        head_dim=q.shape[-1],
        compute_dtype=q.dtype,
        output_dtype=out_type
        or (q.dtype if disable_fwd_atomic_reduction else torch.float32),
        softcap=softcap > 0.0,
        disable_atomic_reduction=disable_fwd_atomic_reduction,
        disable_dq_atomic_reduction=False,
        deterministic=deterministic,
        # NOTE: since torch compile does not support tuple args,
        # we make a detour to reconstruct ref_block_size here
        ref_block_size=(kblock_m, kblock_n)
        if kblock_m is not None and kblock_n is not None
        else None,
        range_merge=range_merge,
        swap_ab=swap_ab,
        pack_gqa=pack_gqa,
        cat_gqa=False,
        pack_gqa_factor=q.size(1) // k.size(1),
        block_sparse=block_sparse,
        index_sparse=index_sparse,
        profile_mode=profile_mode,
        return_max_logits=return_max_logits,
        sparse_k_block_size=sparse_k_block_size,
        _env_snapshot=_snapshot_env(),
    )
    # Call for side effects: out_, lse, max_logits are mutated in place (mutates_args).
    mod.fwd(
        q,
        k,
        v,
        sink,
        out_,
        lse,
        max_logits,
        q_ranges,
        k_ranges,
        attn_type_map,
        max_outer_range_width,
        # for range merge
        merge_q_ranges,
        fwd_qk_map,
        fwd_unique_count,
        # for IndexSparse direct path
        index_sparse_indices,
        inner_indices_cnt,
        sparse_k_block_size if index_sparse else 1,
        # for others
        softmax_scale,
        softcap,
        out_type,
        sink_layout,
        sm_margin,
    )


@torch_register_fake("flex_flash_attn::_flex_flash_attn_forward_compilable")
def _flex_flash_attn_forward_compilable_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    sink_layout: str,
    out_: torch.Tensor,
    lse: torch.Tensor,
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    softmax_scale: float,
    softcap: float,
    out_type: torch.dtype | None,
    disable_fwd_atomic_reduction: bool,
    deterministic: bool,
    sm_margin: int,
    kblock_m: int | None,
    kblock_n: int | None,
    max_outer_range_width: int | None,
    range_merge: bool,
    merge_q_ranges: torch.Tensor | None,
    fwd_qk_map: torch.Tensor | None,
    fwd_unique_count: torch.Tensor | None,
    swap_ab: bool,
    pack_gqa: bool,
    block_sparse: bool,
    index_sparse: bool,
    index_sparse_indices: torch.Tensor | None,
    inner_indices_cnt: int,
    return_max_logits: bool,
    max_logits: torch.Tensor | None,
    sparse_k_block_size: int,
) -> None:
    pass


@nvtx.instrument
def _flex_flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None = None,
    sink_layout: AttnSinkLayout = "sh",
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    q_ranges: torch.Tensor | None = None,
    k_ranges: torch.Tensor | None = None,
    attn_type_map: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    out_type: torch.dtype | None = None,
    disable_fwd_atomic_reduction: bool = False,
    deterministic: bool = False,
    sm_margin: int = 0,
    ref_block_size: tuple[int, int] | None = None,
    max_outer_range_width: int | None = None,
    range_merge: "bool | RangeMergePlan" = False,
    merge_q_ranges: torch.Tensor | None = None,
    fwd_qk_map: torch.Tensor | None = None,
    fwd_unique_count: torch.Tensor | None = None,
    swap_ab: bool = False,
    pack_gqa: bool | None = False,
    block_sparse: bool = False,
    index_sparse: bool = False,
    index_sparse_indices: torch.Tensor | None = None,
    inner_indices_cnt: int = 0,
    sparse_k_block_size: int = 1,
    return_max_logits: bool = False,
    max_logits: torch.Tensor | None = None,
    *,
    backend: MagiAttentionKernelBackend | None = MagiAttentionKernelBackend.FFA,
    max_seqlen_k: int | None = None,
    native_range_merge: bool | None = None,
    cutedsl_direct_store: bool = False,
    fill_uncovered_rows: bool = False,
    return_lse: bool = True,
    flex_attn_args: "TorchFlexAttnArgs | None" = None,
) -> tuple[torch.Tensor, AttnForwardMeta]:
    """Launch FFA and return its output and optional LSE and max logits.

    Pass ``backend=None`` to select CuTeDSL on Blackwell and CUTLASS otherwise.
    Backend launchers own the initialization of any buffers omitted by the caller.
    """
    backend = _resolve_ffa_backend(q, backend)
    if backend == MagiAttentionKernelBackend.CUTEDSL:
        from magi_attention.kernel.cutedsl.ffa_utils import normalize_mask_types
        from magi_attention.kernel.cutedsl.flex_flash_attn import _flex_flash_attn_fwd

        if return_max_logits and max_logits is None:
            max_logits = torch.full(
                (q.shape[-2],), float("-inf"), dtype=torch.float32, device=q.device
            )
        out, lse = _flex_flash_attn_fwd(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            mask_types=normalize_mask_types(attn_type_map),
            max_seqlen_q=max_outer_range_width,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            softcap=softcap,
            sink=sink,
            sink_layout=sink_layout,
            pack_gqa=pack_gqa,
            flex_attn_args=flex_attn_args,
            disable_fwd_atomic_reduction=(
                disable_fwd_atomic_reduction or cutedsl_direct_store
            ),
            range_merge=range_merge,
            out_dtype=out_type,
            sm_margin=sm_margin,
            max_logits=max_logits,
            fill_uncovered_rows=fill_uncovered_rows,
            return_lse=return_lse,
        )

        return out, AttnForwardMeta(lse=lse, max_logits=max_logits)

    if backend != MagiAttentionKernelBackend.FFA:
        raise ValueError(f"Unsupported FFA backend: {backend!r}")
    if native_range_merge is not None:
        range_merge = native_range_merge
    if not isinstance(range_merge, bool) or isinstance(attn_type_map, int):
        raise ValueError(
            "CUTLASS FFA requires a boolean range merge and a tensor type map"
        )
    if (
        range_merge
        and merge_q_ranges is None
        and fwd_qk_map is None
        and fwd_unique_count is None
    ):
        (
            q_ranges,
            k_ranges,
            attn_type_map,
            merge_q_ranges,
            fwd_qk_map,
            fwd_unique_count,
        ) = prepare_ffa_ranges(
            q_ranges,
            k_ranges,
            attn_type_map,
            merge=True,
            outer_q=True,
            profile_label="fwd_range_merge",
        )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    if sink is not None:
        sink = sink.float()
    start_ffa_prepare_event("fwd_prepare")

    q, k, v, sink, q_ranges, k_ranges = contiguous_ffa_inputs(
        q, k, v, sink, q_ranges, k_ranges
    )
    out, lse, max_logits = prepare_ffa_fwd_buffers(
        q,
        out=out,
        lse=lse,
        max_logits=max_logits,
        out_type=out_type,
        disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
        return_max_logits=return_max_logits,
    )

    if ref_block_size is not None:
        kblock_m, kblock_n = ref_block_size
    else:
        kblock_m = None
        kblock_n = None

    # NOTE: we can not directly compile `_flex_flash_attn_forward`
    # since torch.compile does not allow returning the mutated args (out, lse)
    _flex_flash_attn_forward_compilable(
        q=q,
        k=k,
        v=v,
        sink=sink,
        sink_layout=sink_layout,
        out_=out,
        lse=lse,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_type_map=attn_type_map,
        softmax_scale=softmax_scale,
        softcap=softcap,
        out_type=out_type,
        disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
        deterministic=deterministic,
        sm_margin=sm_margin,
        kblock_m=kblock_m,
        kblock_n=kblock_n,
        max_outer_range_width=max_outer_range_width,
        range_merge=range_merge,
        merge_q_ranges=merge_q_ranges,
        fwd_qk_map=fwd_qk_map,
        fwd_unique_count=fwd_unique_count,
        swap_ab=swap_ab,
        pack_gqa=bool(pack_gqa),
        block_sparse=block_sparse,
        index_sparse=index_sparse,
        index_sparse_indices=index_sparse_indices,
        inner_indices_cnt=inner_indices_cnt,
        return_max_logits=return_max_logits,
        max_logits=max_logits,
        sparse_k_block_size=sparse_k_block_size,
    )

    return out, AttnForwardMeta(lse=lse if return_lse else None, max_logits=max_logits)


# -------------------       ffa backward   ------------------- #


@torch_custom_op(
    "flex_flash_attn::_flex_flash_attn_backward_compilable",
    mutates_args=("dq", "dk", "dv", "dsink"),
    device_types="cuda",
)
def _flex_flash_attn_backward_compilable(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    sink_layout: str,
    out_: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dsink: torch.Tensor | None,
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    softmax_scale: float,
    softcap: float,
    dq_type: torch.dtype | None,
    dk_type: torch.dtype | None,
    dv_type: torch.dtype | None,
    disable_bwd_dkv_atomic_reduction: bool,
    disable_bwd_dq_atomic_reduction: bool,
    deterministic: bool,
    sm_margin: int,
    range_merge: bool,
    merge_k_ranges: torch.Tensor | None,
    bwd_kq_map: torch.Tensor | None,
    bwd_unique_count: torch.Tensor | None,
    bwd_inner_loop_k: bool,
    pack_gqa: bool,
    cat_gqa: bool,
    block_sparse: bool,
    index_sparse: bool,
    index_sparse_indices: torch.Tensor | None,
    inner_indices_cnt: int,
    kv_covered_mask: torch.Tensor | None,
    dlse: torch.Tensor | None,
    sparse_k_block_size: int,
) -> None:
    """torch.ops.flex_flash_attn._flex_flash_attn_backward_compilable"""
    mod = get_ffa_jit_mod(
        direction="bwd",
        head_dim=q.shape[-1],
        compute_dtype=q.dtype,
        output_dtype=None,
        softcap=softcap > 0.0,
        disable_atomic_reduction=disable_bwd_dkv_atomic_reduction,
        disable_dq_atomic_reduction=disable_bwd_dq_atomic_reduction,
        pack_gqa=pack_gqa,
        cat_gqa=cat_gqa,
        pack_gqa_factor=q.size(1) // k.size(1),
        deterministic=deterministic,
        range_merge=range_merge,
        bwd_inner_loop_k=bwd_inner_loop_k,
        block_sparse=block_sparse,
        index_sparse=index_sparse,
        profile_mode=profile_mode,
        dq_dtype=dq_type
        or (q.dtype if disable_bwd_dq_atomic_reduction else torch.float32),
        dkv_dtype=dk_type
        or (k.dtype if disable_bwd_dkv_atomic_reduction else torch.float32),
        sparse_k_block_size=sparse_k_block_size,
        _env_snapshot=_snapshot_env(),
    )

    (
        dq,
        dk,
        dv,
        # NOTE: when sink is not given
        # a new zero-sized empty dsink will be returned for convenience
        # no matter whether dsink buffer is given
        dsink,
    ) = mod.bwd(
        dout,
        q,
        k,
        v,
        sink,
        out_,
        dq,
        dk,
        dv,
        dsink,
        lse,
        q_ranges,
        k_ranges,
        attn_type_map,
        # for range merge
        merge_k_ranges,
        bwd_kq_map,
        bwd_unique_count,
        # for index attn
        index_sparse_indices,
        inner_indices_cnt,
        sparse_k_block_size,
        # for others
        softmax_scale,
        softcap,
        dq_type,
        dk_type,
        dv_type,
        sink_layout,
        sm_margin,
        # coverage mask for IndexSparse postprocess
        kv_covered_mask,
        dlse.contiguous() if dlse is not None else None,
    )


@torch_register_fake("flex_flash_attn::_flex_flash_attn_backward_compilable")
def _flex_flash_attn_backward_compilable_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    sink_layout: str,
    out_: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dsink: torch.Tensor | None,
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    softmax_scale: float,
    softcap: float,
    dq_type: torch.dtype | None,
    dk_type: torch.dtype | None,
    dv_type: torch.dtype | None,
    disable_bwd_dkv_atomic_reduction: bool,
    disable_bwd_dq_atomic_reduction: bool,
    deterministic: bool,
    sm_margin: int,
    range_merge: bool,
    merge_k_ranges: torch.Tensor | None,
    bwd_kq_map: torch.Tensor | None,
    bwd_unique_count: torch.Tensor | None,
    bwd_inner_loop_k: bool,
    pack_gqa: bool,
    cat_gqa: bool,
    block_sparse: bool,
    index_sparse: bool,
    index_sparse_indices: torch.Tensor | None,
    inner_indices_cnt: int,
    kv_covered_mask: torch.Tensor | None,
    dlse: torch.Tensor | None,
    sparse_k_block_size: int,
) -> None:
    pass


@nvtx.instrument
def _flex_flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    sink_layout: AttnSinkLayout,
    out: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor | None = None,
    dk: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    dsink: torch.Tensor | None = None,
    q_ranges: torch.Tensor | None = None,
    k_ranges: torch.Tensor | None = None,
    attn_type_map: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    dq_type: torch.dtype | None = None,
    dk_type: torch.dtype | None = None,
    dv_type: torch.dtype | None = None,
    disable_bwd_dkv_atomic_reduction: bool = False,
    disable_bwd_dq_atomic_reduction: bool = False,
    deterministic: bool = False,
    sm_margin: int = 0,
    range_merge: "bool | RangeMergePlan" = False,
    merge_k_ranges: torch.Tensor | None = None,
    bwd_kq_map: torch.Tensor | None = None,
    bwd_unique_count: torch.Tensor | None = None,
    bwd_inner_loop_k: bool = False,
    pack_gqa: bool = False,
    cat_gqa: bool = False,
    block_sparse: bool = False,
    index_sparse: bool = False,
    index_sparse_indices: torch.Tensor | None = None,
    inner_indices_cnt: int = 0,
    sparse_k_block_size: int = 1,
    dlse: torch.Tensor | None = None,
    *,
    backend: MagiAttentionKernelBackend | None = MagiAttentionKernelBackend.FFA,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    native_range_merge: bool | None = None,
    tiled_ranges: tuple[torch.Tensor, torch.Tensor, int | None, int | None]
    | None = None,
    bwd_pack_factor: int | None = 1,
    declared_q_full_coverage: bool = False,
    declared_k_full_coverage: bool = False,
    disable_fwd_atomic_reduction: bool = False,
    flex_attn_args: "TorchFlexAttnArgs | None" = None,
    match_input_grad_dtype: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Backpropagate through FFA using the supplied final output and LSE.

    A CuTeDSL tiled traversal, when supplied, describes the same mask as the
    base ranges. With no explicit GQA pack factor, choose one that divides the
    group and a 64-row Q tile. CUTLASS casts returned gradients after reduction
    when ``match_input_grad_dtype`` is enabled.
    """
    backend = _resolve_ffa_backend(q, backend)
    if backend == MagiAttentionKernelBackend.CUTEDSL:
        from magi_attention.kernel.cutedsl.ffa_utils import normalize_mask_types
        from magi_attention.kernel.cutedsl.flex_flash_attn import _flex_flash_attn_bwd

        if tiled_ranges is not None:
            q_ranges, k_ranges, max_seqlen_q, max_seqlen_k = tiled_ranges
        if bwd_pack_factor is None:
            bwd_pack_factor = (
                math.gcd(q.shape[-2] // k.shape[-2], 64) if softcap <= 0.0 else 1
            )
        if out.dtype != q.dtype:
            out = out.to(q.dtype)
            dout = dout.to(q.dtype)

        return _flex_flash_attn_bwd(
            q=q,
            k=k,
            v=v,
            out=out,
            lse=lse,
            dout=dout,
            dlse=dlse,
            sink=sink,
            sink_layout=sink_layout,
            dq=dq,
            dk=dk,
            dv=dv,
            dsink=dsink,
            dq_type=q.dtype if match_input_grad_dtype else dq_type,
            dk_type=k.dtype if match_input_grad_dtype else dk_type,
            dv_type=v.dtype if match_input_grad_dtype else dv_type,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            mask_types=normalize_mask_types(attn_type_map),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            softcap=softcap,
            bwd_pack_factor=bwd_pack_factor,
            cat_gqa=cat_gqa,
            deterministic=deterministic,
            disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
            disable_bwd_dkv_atomic_reduction=disable_bwd_dkv_atomic_reduction,
            flex_attn_args=flex_attn_args,
            range_merge=range_merge,
            declared_q_full_coverage=declared_q_full_coverage,
            declared_k_full_coverage=declared_k_full_coverage,
            sm_margin=sm_margin,
        )

    if backend != MagiAttentionKernelBackend.FFA:
        raise ValueError(f"Unsupported FFA backend: {backend!r}")
    if native_range_merge is not None:
        range_merge = native_range_merge
    if not isinstance(range_merge, bool) or isinstance(attn_type_map, int):
        raise ValueError(
            "CUTLASS FFA requires a boolean range merge and a tensor type map"
        )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    if sink is not None:
        sink = sink.float()
    if (
        range_merge
        and merge_k_ranges is None
        and bwd_kq_map is None
        and bwd_unique_count is None
    ):
        ranges = prepare_ffa_ranges(
            q_ranges,
            k_ranges,
            attn_type_map,
            merge=True,
            outer_q=bwd_inner_loop_k,
            profile_label="bwd_range_merge",
        )
        (
            q_ranges,
            k_ranges,
            attn_type_map,
            merge_k_ranges,
            bwd_kq_map,
            bwd_unique_count,
        ) = ranges

    start_ffa_prepare_event("bwd_prepare")
    # The compiled backward validates strides in the kernel.
    if not torch.compiler.is_compiling():
        (
            dout,
            q,
            k,
            v,
            sink,
            out,
            q_ranges,
            k_ranges,
            merge_k_ranges,
            bwd_kq_map,
        ) = contiguous_ffa_inputs(
            dout, q, k, v, sink, out, q_ranges, k_ranges, merge_k_ranges, bwd_kq_map
        )
    dq, dk, dv, dsink, kv_covered_mask = prepare_ffa_bwd_buffers(
        q,
        k,
        v,
        sink=sink,
        dq=dq,
        dk=dk,
        dv=dv,
        dsink=dsink,
        dq_type=dq_type,
        dk_type=dk_type,
        dv_type=dv_type,
        direct_dq=disable_bwd_dq_atomic_reduction and bwd_inner_loop_k,
        direct_dkv=disable_bwd_dkv_atomic_reduction,
        inverted_indices=index_sparse_indices if index_sparse else None,
    )
    assert dk is not None and dv is not None

    # NOTE: we can not directly compile `_flex_flash_attn_backward`
    # since torch.compile does not allow returning the mutated args (dq, dk, dv, dsink)
    _flex_flash_attn_backward_compilable(
        dout=dout,
        q=q,
        k=k,
        v=v,
        sink=sink,
        sink_layout=sink_layout,
        out_=out,
        lse=lse,
        dq=dq,
        dk=dk,
        dv=dv,
        dsink=dsink,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_type_map=attn_type_map,
        softmax_scale=softmax_scale,
        softcap=softcap,
        dq_type=dq_type,
        dk_type=dk_type,
        dv_type=dv_type,
        disable_bwd_dkv_atomic_reduction=disable_bwd_dkv_atomic_reduction,
        disable_bwd_dq_atomic_reduction=disable_bwd_dq_atomic_reduction,
        deterministic=deterministic,
        sm_margin=sm_margin,
        range_merge=range_merge,
        merge_k_ranges=merge_k_ranges,
        bwd_kq_map=bwd_kq_map,
        bwd_unique_count=bwd_unique_count,
        bwd_inner_loop_k=bwd_inner_loop_k,
        pack_gqa=pack_gqa,
        cat_gqa=cat_gqa,
        block_sparse=block_sparse,
        index_sparse=index_sparse,
        index_sparse_indices=index_sparse_indices,
        inner_indices_cnt=inner_indices_cnt,
        kv_covered_mask=kv_covered_mask,
        dlse=dlse,
        sparse_k_block_size=sparse_k_block_size,
    )

    if match_input_grad_dtype:
        dq, dk, dv = dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

    return dq, dk, dv, dsink


# -------------------       ffa autograd   ------------------- #


class _FFABwdConfig(NamedTuple):
    """Launch options shared by the autograd forward and backward."""

    backend: MagiAttentionKernelBackend
    sink_layout: AttnSinkLayout
    softmax_scale: float
    softcap: float
    deterministic: bool
    sm_margin: int
    range_merge: "bool | RangeMergePlan"
    block_sparse: bool
    index_sparse: bool
    inner_indices_cnt: int
    sparse_k_block_size: int
    bwd_inner_loop_k: bool
    disable_bwd_dkv_atomic_reduction: bool
    disable_bwd_dq_atomic_reduction: bool
    pack_gqa: bool
    cat_gqa: bool
    max_seqlen_q: int | None
    max_seqlen_k: int | None
    disable_fwd_atomic_reduction: bool
    bwd_pack_factor: int
    static_mask_type: int | None


class FlexFlashAttnFunc(torch.autograd.Function):
    """Autograd for local FFA, including CUTLASS, CuTeDSL and FA4."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor | None,
        sink_layout: AttnSinkLayout,
        q_ranges: torch.Tensor | None,
        k_ranges: torch.Tensor | None,
        attn_type_map: torch.Tensor | int | None,
        softmax_scale: float | None = None,
        softcap: float = 0.0,
        deterministic: bool = False,
        sm_margin: int = 0,
        disable_fwd_atomic_reduction: bool = False,
        disable_bwd_dkv_atomic_reduction: bool = False,
        disable_bwd_dq_atomic_reduction: bool = False,
        ref_block_size: tuple[int, int] | None = None,
        max_outer_range_width: int | None = None,
        range_merge: "bool | RangeMergePlan" = False,
        swap_ab: bool = False,
        pack_gqa: bool | None = False,
        cat_gqa: bool = False,
        block_sparse: bool = False,
        index_sparse: bool = False,
        bwd_inner_loop_k: bool | None = None,
        return_max_logits: bool = False,
        index_sparse_indices: torch.Tensor | None = None,
        inner_indices_cnt: int = 0,
        sparse_k_block_size: int = 1,
        lse_requires_grad: bool = False,
        bwd_q_ranges: torch.Tensor | None = None,
        bwd_k_ranges: torch.Tensor | None = None,
        bwd_attn_type_map: torch.Tensor | None = None,
        backend: MagiAttentionKernelBackend = MagiAttentionKernelBackend.FFA,
        max_seqlen_k: int | None = None,
        flex_attn_args: "TorchFlexAttnArgs | None" = None,
        out_dtype: torch.dtype | None = None,
        return_lse: bool = True,
        bwd_pack_factor: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ctx.set_materialize_grads(False)
        softmax_scale = (
            q.shape[-1] ** (-0.5) if softmax_scale is None else softmax_scale
        )

        # ---- FA4 backend fast path ---- #
        if backend == MagiAttentionKernelBackend.FA4:
            assert q_ranges is not None and k_ranges is not None
            assert not isinstance(attn_type_map, int)
            q_ranges_list = q_ranges.cpu().tolist()
            k_ranges_list = k_ranges.cpu().tolist()
            attn_type_map_list = (
                [0] * len(q_ranges_list)
                if attn_type_map is None
                else attn_type_map.cpu().tolist()
            )

            fa4_attn_arg = FA4AttnArg(
                q_ranges=AttnRanges.from_ranges(q_ranges_list),
                k_ranges=AttnRanges.from_ranges(k_ranges_list),
                attn_type_map=attn_type_map_list,
                seqlen_q=q.shape[0],
                seqlen_k=k.shape[0],
                headdim=q.shape[-1],
                headdim_v=v.shape[-1],
            )

            out, lse = fa4_fwd(
                q=q,
                k=k,
                v=v,
                sink=None,
                attn_arg=fa4_attn_arg,
                softmax_scale=softmax_scale,
                softcap=softcap,
            )
            out = out.to(q.dtype)

            ctx.save_for_backward(q, k, v, out, lse, q_ranges, k_ranges, attn_type_map)
            ctx.softmax_scale = softmax_scale
            ctx.softcap = softcap
            ctx.backend = backend
            ctx.fa4_attn_arg = fa4_attn_arg
            ctx.mark_non_differentiable(lse)

            return out, lse, None

        mask_tensor = attn_type_map if isinstance(attn_type_map, torch.Tensor) else None
        forward_ranges = FFARanges(q_ranges, k_ranges, mask_tensor)
        cutedsl = backend == MagiAttentionKernelBackend.CUTEDSL
        fwd_ranges = prepare_ffa_ranges(
            q_ranges,
            k_ranges,
            mask_tensor,
            merge=bool(range_merge) and not cutedsl,
            outer_q=True,
            profile_label="fwd_range_merge",
        )

        out, meta = _flex_flash_attn_forward(
            q=q,
            k=k,
            v=v,
            sink=sink,
            sink_layout=sink_layout,
            out=None,
            lse=None,
            q_ranges=fwd_ranges.q,
            k_ranges=fwd_ranges.k,
            attn_type_map=attn_type_map if cutedsl else fwd_ranges.mask,
            softmax_scale=softmax_scale,
            softcap=softcap,
            out_type=(
                out_dtype
                if cutedsl
                else (q.dtype if disable_fwd_atomic_reduction else torch.float32)
            ),
            disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
            deterministic=deterministic,
            sm_margin=sm_margin,
            # optional args below mainly for sparse attn
            ref_block_size=ref_block_size,
            max_outer_range_width=max_outer_range_width,
            range_merge=range_merge,
            merge_q_ranges=fwd_ranges.outer,
            fwd_qk_map=fwd_ranges.mapping,
            fwd_unique_count=fwd_ranges.unique_count,
            swap_ab=swap_ab,
            pack_gqa=pack_gqa,
            block_sparse=block_sparse,
            index_sparse=index_sparse,
            index_sparse_indices=index_sparse_indices,
            inner_indices_cnt=inner_indices_cnt,
            sparse_k_block_size=sparse_k_block_size,
            return_max_logits=return_max_logits,
            backend=backend,
            max_seqlen_k=max_seqlen_k,
            flex_attn_args=flex_attn_args,
            return_lse=return_lse,
        )
        lse = meta.lse
        max_logits = meta.max_logits

        # Cast output to the same dtype as q
        if out_dtype is None:
            with maybe_profile_ffa_ctx("fwd_cast"):
                out = out.to(q.dtype)

        bwd_range_merge = range_merge
        if cutedsl and range_merge:
            from magi_attention.kernel.cutedsl.range_merge import bwd_range_merge_arg

            bwd_range_merge = bwd_range_merge_arg(range_merge)

        FlexFlashAttnFunc._prepare_save_for_bwd(
            ctx,
            q=q,
            k=k,
            v=v,
            sink=sink,
            out=out,
            lse=lse,
            lse_requires_grad=lse_requires_grad,
            forward_ranges=forward_ranges,
            backward_ranges=FFARanges(bwd_q_ranges, bwd_k_ranges, bwd_attn_type_map),
            prepared_forward=fwd_ranges,
            index_sparse_indices=index_sparse_indices,
            flex_attn_args=flex_attn_args,
            config=_FFABwdConfig(
                backend=backend,
                sink_layout=sink_layout,
                softmax_scale=softmax_scale,
                softcap=softcap,
                deterministic=deterministic,
                sm_margin=sm_margin,
                range_merge=bwd_range_merge,
                block_sparse=block_sparse,
                index_sparse=index_sparse,
                inner_indices_cnt=inner_indices_cnt,
                sparse_k_block_size=sparse_k_block_size,
                bwd_inner_loop_k=bwd_inner_loop_k is True,
                disable_bwd_dkv_atomic_reduction=disable_bwd_dkv_atomic_reduction,
                disable_bwd_dq_atomic_reduction=disable_bwd_dq_atomic_reduction,
                pack_gqa=bool(pack_gqa),
                cat_gqa=cat_gqa,
                max_seqlen_q=max_outer_range_width,
                max_seqlen_k=max_seqlen_k,
                disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
                bwd_pack_factor=bwd_pack_factor,
                static_mask_type=attn_type_map
                if isinstance(attn_type_map, int)
                else None,
            ),
        )

        return out, lse, max_logits

    @staticmethod
    def _prepare_save_for_bwd(
        ctx: FunctionCtx,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor | None,
        out: torch.Tensor,
        lse: torch.Tensor | None,
        lse_requires_grad: bool,
        forward_ranges: FFARanges,
        backward_ranges: FFARanges,
        prepared_forward: FFARanges,
        index_sparse_indices: torch.Tensor | None,
        flex_attn_args: "TorchFlexAttnArgs | None",
        config: _FFABwdConfig,
    ) -> None:
        """Save the selected range layout and launch state for backward."""
        if backward_ranges.q is not None:
            ranges = backward_ranges
        elif config.bwd_inner_loop_k and prepared_forward.outer is not None:
            ranges = prepared_forward
        else:
            ranges = forward_ranges

        if lse is not None and not lse_requires_grad:
            ctx.mark_non_differentiable(lse)
        aux_tensors = flex_attn_args.aux_tensors if flex_attn_args is not None else None
        ctx.save_for_backward(
            q,
            k,
            v,
            sink,
            out,
            lse,
            *ranges,
            index_sparse_indices if config.index_sparse else None,
            *(aux_tensors or ()),
        )
        ctx.backend = config.backend
        ctx.bwd_config = config
        ctx.flex_attn_args = (
            flex_attn_args.drop_aux_tensors() if flex_attn_args is not None else None
        )

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        dout: torch.Tensor | None,
        dlse: torch.Tensor | None,
        _dmax_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:  # pragma: no cover
        # ---- FA4 backend backward ---- #
        if ctx.backend == MagiAttentionKernelBackend.FA4:
            q, k, v, out, lse, q_ranges, k_ranges, attn_type_map = ctx.saved_tensors
            if dout is None:
                dout = torch.zeros_like(out)
            dq, dk, dv, _ = fa4_bwd(
                do=dout,
                q=q,
                k=k,
                v=v,
                sink=None,
                o=out,
                lse=lse,
                attn_arg=ctx.fa4_attn_arg,
                softmax_scale=ctx.softmax_scale,
                softcap=ctx.softcap,
            )
            dq = dq.to(q.dtype)
            dk = dk.to(k.dtype)
            dv = dv.to(v.dtype)
            return (dq, dk, dv) + (None,) * (len(ctx.needs_input_grad) - 3)

        (
            # 1. Base Tensors
            q,
            k,
            v,
            sink,
            out,
            lse,
            # 2. Range Merge Tensors,
            q_ranges,
            k_ranges,
            attn_type_map,
            merge_q_ranges,
            fwd_qk_map,
            fwd_unique_count,
            # 3. IndexSparse Tensors
            index_sparse_indices,
            *aux,
        ) = ctx.saved_tensors

        config: _FFABwdConfig = ctx.bwd_config
        flex_attn_args: "TorchFlexAttnArgs | None" = ctx.flex_attn_args
        if flex_attn_args is not None:
            flex_attn_args = flex_attn_args.with_aux_tensors(aux)

        if dout is None:
            dout = torch.zeros_like(out)

        inner_indices_cnt = config.inner_indices_cnt
        if config.index_sparse:
            assert index_sparse_indices is not None
            index_sparse_indices, inner_indices_cnt = prepare_index_sparse_bwd(
                index_sparse_indices,
                inner_loop_k=config.bwd_inner_loop_k,
                inner_indices_cnt=inner_indices_cnt,
                num_kv_heads=k.size(1),
                seqlen_k=v.size(0),
                sparse_k_block_size=config.sparse_k_block_size,
            )

        dq, dk, dv, dsink = _flex_flash_attn_backward(
            dout=dout,
            q=q,
            k=k,
            v=v,
            sink=sink,
            sink_layout=config.sink_layout,
            out=out,
            lse=lse,
            dq=None,
            dk=None,
            dv=None,
            dsink=None,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_type_map=(
                config.static_mask_type if attn_type_map is None else attn_type_map
            ),
            softmax_scale=config.softmax_scale,
            softcap=config.softcap,
            dq_type=q.dtype
            if config.disable_bwd_dq_atomic_reduction
            else torch.float32,
            dk_type=k.dtype
            if config.disable_bwd_dkv_atomic_reduction
            else torch.float32,
            dv_type=v.dtype
            if config.disable_bwd_dkv_atomic_reduction
            else torch.float32,
            disable_bwd_dkv_atomic_reduction=config.disable_bwd_dkv_atomic_reduction,
            disable_bwd_dq_atomic_reduction=config.disable_bwd_dq_atomic_reduction,
            deterministic=config.deterministic,
            sm_margin=config.sm_margin,
            range_merge=False if config.index_sparse else config.range_merge,
            merge_k_ranges=merge_q_ranges,
            bwd_kq_map=fwd_qk_map,
            bwd_unique_count=fwd_unique_count,
            bwd_inner_loop_k=config.bwd_inner_loop_k,
            pack_gqa=config.pack_gqa,
            cat_gqa=config.cat_gqa,
            block_sparse=config.block_sparse,
            index_sparse=config.index_sparse,
            index_sparse_indices=index_sparse_indices,
            inner_indices_cnt=inner_indices_cnt,
            sparse_k_block_size=config.sparse_k_block_size,
            dlse=dlse,
            backend=config.backend,
            max_seqlen_q=config.max_seqlen_q,
            max_seqlen_k=config.max_seqlen_k,
            bwd_pack_factor=config.bwd_pack_factor,
            disable_fwd_atomic_reduction=config.disable_fwd_atomic_reduction,
            flex_attn_args=flex_attn_args,
            match_input_grad_dtype=config.backend == MagiAttentionKernelBackend.CUTEDSL,
        )

        # Cast gradients to the same dtype as inputs
        with maybe_profile_ffa_ctx("bwd_cast"):
            dq = dq.to(q.dtype)
            dk = dk.to(k.dtype)
            dv = dv.to(v.dtype)
            if sink is not None:
                assert dsink is not None  # mypy
                dsink = dsink.to(sink.dtype)

        return (dq, dk, dv, dsink) + (None,) * (len(ctx.needs_input_grad) - 4)


# -------------------       ffa interface   ------------------- #


def flex_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor | None = None,
    k_ranges: torch.Tensor | None = None,
    attn_type_map: torch.Tensor | int | None = None,
    *,
    index_sparse_indices: torch.Tensor | None = None,
    q_block_size: int = 1,
    sparse_k_block_size: int = 1,
    sink: torch.Tensor | None = None,
    sink_layout: AttnSinkLayout = "sh",
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
    disable_fwd_atomic_reduction: bool = False,
    disable_bwd_dkv_atomic_reduction: bool = False,
    disable_bwd_dq_atomic_reduction: bool = False,
    ref_block_size: tuple[int, int] | None = None,
    max_seqlen_q: int | None = None,
    range_merge: "bool | RangeMergePlan" = False,
    swap_ab: bool = False,
    pack_gqa: bool | None = False,
    cat_gqa: bool = False,
    block_sparse: bool = False,
    index_sparse: bool = False,
    swap_bwd_qk_loop: bool | None = None,
    return_max_logits: bool = False,
    lse_requires_grad: bool = False,
    bwd_q_ranges: torch.Tensor | None = None,
    bwd_k_ranges: torch.Tensor | None = None,
    bwd_attn_type_map: torch.Tensor | None = None,
    backend: MagiAttentionKernelBackend | None = None,
    max_seqlen_k: int | None = None,
    flex_attn_args: "TorchFlexAttnArgs | None" = None,
    out_dtype: torch.dtype | None = None,
    return_lse: bool = True,
    bwd_pack_factor: int = 1,
) -> tuple[torch.Tensor, AttnForwardMeta]:
    """
    Compute attention over local Q, K and V with a range mask or indexed keys.
    This interface does not perform context-parallel dispatch or undispatch.

    Args:
        q (torch.Tensor): Query tensor.

        k (torch.Tensor): Key tensor.

        v (torch.Tensor): Value tensor.

        q_ranges (torch.Tensor, optional): Query ranges tensor to represent the attn mask.
            Mutually exclusive with ``index_sparse_indices``.

        k_ranges (torch.Tensor, optional): Key ranges tensor to represent the attn mask.
            Must be provided together with ``q_ranges``.

        attn_type_map (torch.Tensor or int, optional): One int32 mask type per range pair.
            Defaults to ``None`` to apply full attention for all ranges:

                - 0: full attention
                - 1: causal attention
                - 2: inverse causal attention
                - 3: bidirectional causal attention

            More information about the attention type map can be found in the ``Note`` below.
            CuTeDSL also accepts a scalar 0 or 1 for a uniform mask.

        index_sparse_indices (torch.Tensor, optional): IndexSparse token indices.
            Shape: ``(total_q, num_kv_heads, max_topk)``, dtype=int32.
            Values are **logical** KV token positions: ``batch_idx * S_kv + token_idx``.
            The kernel internally converts to physical row via ``pos * NHK + kv_head``.
            Use ``-1`` for padding (must be contiguous at the tail of each row).
            Mutually exclusive with ``q_ranges``.
            The kernel scans trailing ``-1`` entries to determine loop count and
            invalid count internally — no Python-side preprocessing is needed.
            ``max_topk * sparse_k_block_size`` must be a multiple of the K tile size (128).

        q_block_size (int, optional): Q block size. Defaults to ``1``.
            Currently only ``1`` (per-token Q granularity) is supported.

        sparse_k_block_size (int, optional): Host-provided contiguous K block size.
            Defaults to ``1`` for scatter loads. Supply a larger size when the sparse
            layout supports contiguous loads. For IndexSparse this also sets the
            number of key tokens represented by one index and must be a power of two.

        sink (torch.Tensor, optional): Learnable sink token tensor.
            Defaults to ``None`` to not apply attention sink.

        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh". Available Options: "sh", "ssh".

        softmax_scale (float, optional): Softmax scale.
            Defaults to ``None`` to use: ``1/sqrt(head_dim)``.

        softcap (float, optional): Softcap. Defaults to ``0.0``.

        deterministic (bool, optional): Whether to use deterministic attention. Defaults to ``False``.

        sm_margin (int, optional): The amount of SMs reserved out,
            useful when considering overlapping with other kernels such as communication kernels.
            Defaults to ``0`` to use all available SMs.

        disable_fwd_atomic_reduction (bool, optional):
            Whether to disable forward atomic reduction. Defaults to ``False``.

                If you can ensure ``q_ranges`` is non-overlapped,
                you can set this to ``True`` for better performance.
                The "overlap" term among ``q_ranges`` is defined as:
                if any two ``q_range`` in ``q_ranges`` have non-empty intersection, then it is overlapped.
                For example, ``q_ranges`` = ``[[0, 15], [10, 20], [20, 30]]`` is overlapped
                since ``q_range1`` = ``[0, 15]`` and ``q_range2`` = ``[10, 20]`` intersect,
                while `` q_ranges`` = ``[[0, 15], [15, 20], [20, 30]]`` then is non-overlapped.

        disable_bwd_dkv_atomic_reduction (bool, optional):
            Whether to disable backward dK/dV atomic reduction. Defaults to ``False``.

                If you can ensure ``k_ranges`` (used in backward) is non-overlapped and sorted,
                you can set this to ``True`` for better performance.
                The "overlap" term among ``k_ranges`` is defined as:
                if any two ``k_range`` in ``k_ranges`` have non-empty intersection, then it is overlapped.
                For example, ``k_ranges`` = ``[[0, 15], [10, 20], [20, 30]]`` is overlapped
                since ``k_range1`` = ``[0, 15]`` and ``k_range2`` = ``[10, 20]`` intersect,
                while ``k_ranges`` = ``[[0, 15], [15, 20], [20, 30]]`` then is non-overlapped.
                **Note:** This flag can only be enabled with MHA or catGQA.

        disable_bwd_dq_atomic_reduction (bool, optional):
            Whether to disable backward dQ atomic reduction for BWD InnerLoopK
            (``swap_bwd_qk_loop=True``). Defaults to ``False``.

                When enabled, dQ uses the input dtype (bf16/fp16) instead of float32,
                skips zero-initialization (``empty_like``), and the epilogue uses per-element
                direct store instead of TMA atomic reduce-add. Safe when outer Q ranges
                are non-overlapping (guaranteed by BlockSparse/IndexSparse with RangeMerge).
                Auto-set to ``True`` for sparse scenarios with ``swap_bwd_qk_loop=True``.

        ref_block_size (tuple[int, int], optional):
            Reference block size (M, N) for kernel selection.
            Defaults to ``None`` to use the internal heuristic.
            **Note:** This flag is useful for sparse attention scenarios but still under development.

        max_seqlen_q (int | None, optional):
            Maximum sequence length for query. Defaults to ``None``.
            If provided, enables optimization for forward tile_scheduler,
            especially for block sparse attention scenarios.

        range_merge (bool or RangeMergePlan, optional):
            Whether to automatically merge k_ranges for the same q_range. Defaults to ``False``.
            CuTeDSL also accepts a precomputed merge plan.
            **Note:** This flag is useful for sparse attention scenarios but still under development.

        swap_ab (bool, optional): Whether to swap the order of A and B operands for the matmul operation
            (i.e. transpose `C=A x B^T` to `C^T= B x A^T`) in attention forward passes. Defaults to ``False``.
            **Not compatible with sparse attention** (``block_sparse`` or ``index_sparse``).
            Only applicable to dense attention with very small Q sequences.

        pack_gqa (bool, optional):
            Whether to group query heads sharing the same KV head into a single computation block tile for small
            seqlen_q scenarios. This method significantly improves the computational efficiency
            of block sparse attention when seqlen_q is small. Defaults to ``False``.
            **Note:** kblockm must be divisible by pack_gqa_factor (num_qhead // num_khead).
            For backward pass, this flag is only enabled when swap_bwd_qk_loop is True.

        cat_gqa (bool, optional):
            Whether to concatenate multiple Q heads sharing the same KV head,
            to optimize the backward performance under GQA settings. Defaults to ``False``.

        block_sparse (bool, optional):
            Whether to enable sparse load mode for optimizing performance when k_range size is small (< 64).
            Automatically enables ``range_merge``. Defaults to ``False``.
            Mutually exclusive with ``index_sparse_indices``.
            Uniform inner ranges at least one K tile wide can use TMA 2D loads.
            Smaller blocks use CpAsync scatter loads.
            **Contract:** all k_ranges (and, for ``swap_bwd_qk_loop=False`` backward, all q_ranges)
            must have one uniform size — the kernel relies on it for O(1) cursor seeks.
            Block-mask generated ranges satisfy this by construction; it is verified when
            ``MAGI_ATTENTION_SANITY_CHECK=1``.

        index_sparse (bool, optional):
            Whether to enable the IndexSparse kernel path, where the kernel directly reads
            ``index_sparse_indices`` instead of using q/k ranges. Automatically set to ``True``
            when ``index_sparse_indices`` is provided. Defaults to ``False``.

        swap_bwd_qk_loop (bool | None, optional): Controls backward double-loop order.
            ``False`` = LoopQ (outer K, inner Q), ``True`` = LoopK (outer Q, inner K).
            ``None`` (default) = auto-infer: IndexSparse with ``sparse_k_block_size < 128``
            uses LoopK (bounded inner K loop from forward indices),
            otherwise LoopQ.  LoopK requires ``pack_gqa_factor >= 128``; when
            not met, falls back to LoopQ automatically.

        return_max_logits (bool, optional): Whether to return the maximum attention logits,
            according to the Muon QK-Clip technique introduced in Kimi K2: https://arxiv.org/pdf/2507.20534.pdf.
            Defaults to ``False``.

        lse_requires_grad (bool): Differentiate the FP32 log-sum-exp output.
            Defaults to False. Supported by CUTLASS and CuTeDSL.

        bwd_q_ranges (torch.Tensor, optional):
            Query ranges for a separate backward traversal. Together with
            ``bwd_k_ranges`` and ``bwd_attn_type_map``, these must describe the
            same mask as the forward ranges. Supported by CUTLASS and CuTeDSL.

        bwd_k_ranges (torch.Tensor, optional):
            Key ranges paired with ``bwd_q_ranges``.

        bwd_attn_type_map (torch.Tensor, optional):
            Mask type per backward range. Required if the forward type map is set.

        backend (MagiAttentionKernelBackend, optional):
            Local FFA backend. Defaults to CUTLASS, or FA4 when configured
            and the requested features are compatible.

        max_seqlen_k (int, optional): CuTeDSL key range width bound.

        flex_attn_args (TorchFlexAttnArgs, optional):
            CuTeDSL score and mask modifiers and block-sparse metadata.

        out_dtype (torch.dtype, optional): Explicit CuTeDSL output dtype.
            Defaults to the query dtype.

        return_lse (bool, optional): Include the LSE in the returned metadata.

        bwd_pack_factor (int, optional): CuTeDSL backward GQA pack factor.

    Returns:
        tuple[torch.Tensor, AttnForwardMeta]:
            - out (torch.Tensor): Attention output in the query dtype.
            - meta (AttnForwardMeta): Optional FP32 log-sum-exp and maximum logits.
                Maximum logits are returned when ``return_max_logits`` is ``True``.

    Shape:
        - q: (num_tokens_q, num_heads_q, head_dim)
        - k: (num_tokens_kv, num_heads_kv, head_dim)
        - v: (num_tokens_kv, num_heads_kv, head_dim)
        - sink:
            - if sink_layout == "sh": (num_tokens_sink, num_heads_q)
            - if sink_layout == "ssh": (num_tokens_q, num_tokens_sink, num_heads_q)
        - q_ranges: (num_ranges, 2)
        - k_ranges: (num_ranges, 2)
        - attn_type_map: (num_ranges,)
        - out: (num_tokens_q, num_heads_q, head_dim)
        - lse: (num_tokens_q, num_heads_q)
        - max_logits: (num_heads_q,)

    Note:
        The ``attn_type_map`` explains the semantics of different attention mask types.
        In addition to the descriptions below, see our blog for a visual explanation:
        https://sandai-org.github.io/MagiAttention/blog/#flex-flash-attn

        1. Full attention:
            If seqlen_q = 5 and seqlen_k = 2::

                1 1
                1 1
                1 1
                1 1
                1 1

            If seqlen_q = 2 and seqlen_k = 5::

                1 1 1 1 1
                1 1 1 1 1

            If seqlen_q = 5 and seqlen_k = 5::

                1 1 1 1 1
                1 1 1 1 1
                1 1 1 1 1
                1 1 1 1 1
                1 1 1 1 1

        2. Causal attention (bottom-right aligned):
            If seqlen_q = 5 and seqlen_k = 2::

                0 0
                0 0
                0 0
                1 0
                1 1

            If seqlen_q = 2 and seqlen_k = 5::

                1 1 1 1 0
                1 1 1 1 1

            If seqlen_q = 5 and seqlen_k = 5::

                1 0 0 0 0
                1 1 0 0 0
                1 1 1 0 0
                1 1 1 1 0
                1 1 1 1 1

        3. Inverse causal attention (top-left aligned):
            If seqlen_q = 5 and seqlen_k = 2::

                1 1
                0 1
                0 0
                0 0
                0 0

            If seqlen_q = 2 and seqlen_k = 5::

                1 1 1 1 1
                0 1 1 1 1

            If seqlen_q = 5 and seqlen_k = 5::

                1 1 1 1 1
                0 1 1 1 1
                0 0 1 1 1
                0 0 0 1 1
                0 0 0 0 1

        4. Bidirectional causal attention (intersection of causal and inverse causal):
            This is the element-wise AND of causal and inverse causal masks.

            If seqlen_q = 5 and seqlen_k = 2::

                0 0
                0 0
                0 0
                0 0
                0 0

            If seqlen_q = 2 and seqlen_k = 5::

                1 1 1 1 0
                0 1 1 1 1

            If seqlen_q = 5 and seqlen_k = 5::

                1 0 0 0 0
                0 1 0 0 0
                0 0 1 0 0
                0 0 0 1 0
                0 0 0 0 1
    """

    if lse_requires_grad and not return_lse:
        raise ValueError("lse_requires_grad requires return_lse=True")
    index_sparse = index_sparse or index_sparse_indices is not None
    if backend is None:
        if (
            not lse_requires_grad
            and bwd_q_ranges is None
            and env.general.kernel_backend() == MagiAttentionKernelBackend.FA4
        ):
            backend = MagiAttentionKernelBackend.FA4
        else:
            backend = MagiAttentionKernelBackend.FFA

    cutedsl = backend == MagiAttentionKernelBackend.CUTEDSL
    mask_tensor = attn_type_map if isinstance(attn_type_map, torch.Tensor) else None
    if cutedsl:
        if (
            index_sparse
            or block_sparse
            or swap_ab
            or ref_block_size is not None
            or disable_bwd_dq_atomic_reduction
            or swap_bwd_qk_loop is not None
        ):
            raise ValueError("The requested FFA launch options require CUTLASS")
    else:
        if backend not in (
            MagiAttentionKernelBackend.FFA,
            MagiAttentionKernelBackend.FA4,
        ):
            raise ValueError(f"Unsupported local attention backend: {backend!r}")
        if isinstance(attn_type_map, int) or not isinstance(range_merge, bool):
            raise ValueError("Scalar masks and precomputed range plans require CuTeDSL")
        if flex_attn_args is not None or out_dtype is not None:
            raise ValueError("flex_attn_args and out_dtype require CuTeDSL")
        validate_ffa_mask(
            q_ranges,
            k_ranges,
            mask_tensor,
            index_sparse_indices,
            block_sparse=block_sparse,
            index_sparse=index_sparse,
            swap_ab=swap_ab,
        )
    validate_bwd_layout(
        bwd_q_ranges,
        bwd_k_ranges,
        bwd_attn_type_map,
        attn_type_map=mask_tensor,
        index_sparse=index_sparse,
    )
    max_outer_range_width = max_seqlen_q
    bwd_inner_loop_k = swap_bwd_qk_loop
    inner_indices_cnt = 0

    if backend == MagiAttentionKernelBackend.FA4:
        if lse_requires_grad or bwd_q_ranges is not None:
            raise ValueError(
                "FA4 does not support LSE gradients or separate backward ranges"
            )
        validate_fa4_options(
            sink=sink is not None,
            deterministic=deterministic,
            sm_margin=sm_margin != 0,
            disable_fwd_atomic_reduction=disable_fwd_atomic_reduction,
            disable_bwd_dkv_atomic_reduction=disable_bwd_dkv_atomic_reduction,
            ref_block_size=ref_block_size is not None,
            max_seqlen_q=max_seqlen_q is not None,
            range_merge=bool(range_merge),
            swap_ab=swap_ab,
            pack_gqa=bool(pack_gqa),
            cat_gqa=cat_gqa,
            block_sparse=block_sparse,
            index_sparse=index_sparse,
            swap_bwd_qk_loop=swap_bwd_qk_loop,
            return_max_logits=return_max_logits,
        )

    if index_sparse:
        assert index_sparse_indices is not None
        validate_index_sparse(
            index_sparse_indices,
            num_queries=q.size(0),
            num_kv_heads=k.size(1),
            q_block_size=q_block_size,
            sparse_k_block_size=sparse_k_block_size,
            tile_size=128,
        )
        index_sparse_indices = index_sparse_indices.contiguous()
        inner_indices_cnt = index_sparse_indices.shape[-1]
        max_outer_range_width = q_block_size if max_seqlen_q is None else max_seqlen_q
        ref_block_size = (128, 128)
        range_merge = False
    elif block_sparse:
        assert k_ranges is not None
        validate_block_sparse(k_ranges, sparse_k_block_size)
        if max_seqlen_q is None and bwd_q_ranges is None:
            max_outer_range_width = q_block_size
        ref_block_size = (128, 128)
        range_merge = True

    if index_sparse or block_sparse:
        flags = sparse_ffa_flags(
            num_q_heads=q.size(1),
            num_kv_heads=k.size(1),
            block_sparse=block_sparse,
            pack_gqa=bool(pack_gqa),
            cat_gqa=cat_gqa,
            inner_loop_k=bwd_inner_loop_k,
            sparse_k_block_size=sparse_k_block_size,
            disable_dkv_atomic=disable_bwd_dkv_atomic_reduction,
            disable_dq_atomic=disable_bwd_dq_atomic_reduction,
        )
        pack_gqa = flags.pack_gqa
        bwd_inner_loop_k = flags.inner_loop_k
        disable_fwd_atomic_reduction = True
        disable_bwd_dkv_atomic_reduction = flags.disable_dkv_atomic
        disable_bwd_dq_atomic_reduction = flags.disable_dq_atomic

    validate_bwd_schedule(
        inner_loop_k=bwd_inner_loop_k,
        deterministic=deterministic,
        disable_dkv_atomic=disable_bwd_dkv_atomic_reduction,
    )
    needs_lse = return_lse or (
        torch.is_grad_enabled()
        and any(t is not None and t.requires_grad for t in (q, k, v, sink))
    )
    out, lse, max_logits = FlexFlashAttnFunc.apply(
        q,
        k,
        v,
        sink,
        sink_layout,
        q_ranges,
        k_ranges,
        attn_type_map,
        softmax_scale,
        softcap,
        deterministic,
        sm_margin,
        disable_fwd_atomic_reduction,
        disable_bwd_dkv_atomic_reduction,
        disable_bwd_dq_atomic_reduction,
        ref_block_size,
        max_outer_range_width,
        range_merge,
        swap_ab,
        pack_gqa,
        cat_gqa,
        block_sparse,
        index_sparse,
        bwd_inner_loop_k,
        return_max_logits,
        # for IndexSparse direct path
        index_sparse_indices,
        inner_indices_cnt,
        sparse_k_block_size,
        lse_requires_grad,
        bwd_q_ranges,
        bwd_k_ranges,
        bwd_attn_type_map,
        backend,
        max_seqlen_k,
        flex_attn_args,
        out_dtype,
        needs_lse,
        bwd_pack_factor,
    )

    return out, AttnForwardMeta(lse=lse if return_lse else None, max_logits=max_logits)
