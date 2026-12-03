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

"""Range preparation and launch policy for native FFA."""

import warnings
from contextlib import contextmanager
from typing import NamedTuple

import torch
from packaging import version

from magi_attention.common.range_merge import merge_ranges
from magi_attention.env.general import is_profile_mode_enable, is_sanity_check_enable
from magi_attention.meta.collection.calc_meta import check_fa4_installation
from magi_attention.utils.sparse_utils import invert_index_sparse_indices

try:
    from magi_attention import magi_attn_ext  # type: ignore[attr-defined]
except ImportError:
    is_magi_attn_ext_installed = False
else:
    is_magi_attn_ext_installed = True


profile_mode = is_profile_mode_enable()
if profile_mode:
    assert (
        is_magi_attn_ext_installed
    ), "magi_attn_ext must be installed when profile mode is enabled."


# copied from https://github.com/Dao-AILab/flash-attention/blob/v2.8.2/flash_attn/flash_attn_interface.py#L56-73
is_torch_compile_supported = version.parse(torch.__version__) >= version.parse("2.4.0")
if is_torch_compile_supported:
    torch_custom_op = torch.library.custom_op
    torch_register_fake = torch.library.register_fake
else:

    def noop_custom_op_wrapper(
        name, fn=None, /, *, mutates_args, device_types=None, schema=None
    ):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    torch_custom_op = noop_custom_op_wrapper
    torch_register_fake = noop_register_fake_wrapper

# ---------------------------------------------------------------------------
# Range preparation
# ---------------------------------------------------------------------------


@contextmanager
def maybe_profile_ffa_ctx(event_name: str):
    if profile_mode:
        magi_attn_ext.start_event(event_name)

    yield

    if profile_mode:
        magi_attn_ext.stop_event(event_name)


def start_ffa_prepare_event(event_name: str) -> None:
    """Start an event whose end is recorded by the kernel."""
    if profile_mode:
        magi_attn_ext.start_event(event_name)


class FFARanges(NamedTuple):
    """Q/K range pairs and the optional mapping to unique outer ranges."""

    q: torch.Tensor | None
    k: torch.Tensor | None
    mask: torch.Tensor | None
    outer: torch.Tensor | None = None
    mapping: torch.Tensor | None = None
    unique_count: torch.Tensor | None = None


def prepare_ffa_ranges(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    *,
    merge: bool,
    outer_q: bool,
    profile_label: str,
) -> FFARanges:
    """Prepare Q/K pairs in the order of the outer kernel loop."""
    if not merge:
        return FFARanges(q_ranges, k_ranges, attn_type_map)

    assert q_ranges is not None and k_ranges is not None
    outer, inner = (q_ranges, k_ranges) if outer_q else (k_ranges, q_ranges)
    with maybe_profile_ffa_ctx(profile_label):
        merged, sorted_outer, sorted_inner, mask, mapping, count = merge_ranges(
            outer, inner, attn_type_map
        )
    q, k = (sorted_outer, sorted_inner) if outer_q else (sorted_inner, sorted_outer)

    return FFARanges(q, k, mask, merged, mapping, count)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_range_layout(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    *,
    phase: str,
) -> None:
    if q_ranges is None or k_ranges is None:
        raise ValueError(f"{phase} Q and K ranges must be provided together")
    if q_ranges.ndim != 2 or q_ranges.shape[1] != 2 or q_ranges.shape != k_ranges.shape:
        raise ValueError(f"{phase} Q and K ranges must have matching [N, 2] shapes")
    if attn_type_map is not None and attn_type_map.shape != (q_ranges.shape[0],):
        raise ValueError(f"{phase} attention type map must have one entry per range")


def validate_ffa_mask(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    attn_type_map: torch.Tensor | None,
    index_sparse_indices: torch.Tensor | None,
    *,
    block_sparse: bool,
    index_sparse: bool,
    swap_ab: bool,
) -> None:
    """Validate mask representation and shapes without reading device values."""
    if index_sparse:
        if index_sparse_indices is None:
            raise ValueError("IndexSparse requires index_sparse_indices")
        if block_sparse or any(
            x is not None for x in (q_ranges, k_ranges, attn_type_map)
        ):
            raise ValueError("IndexSparse and range masks are mutually exclusive")
    else:
        _validate_range_layout(q_ranges, k_ranges, attn_type_map, phase="Forward")
    if swap_ab and (block_sparse or index_sparse):
        raise ValueError("swap_ab is incompatible with block_sparse and index_sparse")


def validate_bwd_layout(
    bwd_q_ranges: torch.Tensor | None,
    bwd_k_ranges: torch.Tensor | None,
    bwd_attn_type_map: torch.Tensor | None,
    *,
    attn_type_map: torch.Tensor | None,
    index_sparse: bool,
) -> None:
    """Validate the optional backward traversal of a range mask."""
    if all(x is None for x in (bwd_q_ranges, bwd_k_ranges, bwd_attn_type_map)):
        return
    if index_sparse:
        raise ValueError("A separate backward layout requires an attention range mask")

    _validate_range_layout(
        bwd_q_ranges, bwd_k_ranges, bwd_attn_type_map, phase="Backward"
    )
    if bwd_attn_type_map is None and attn_type_map is not None:
        raise ValueError("bwd_attn_type_map is required when attn_type_map is set")


def validate_index_sparse(
    indices: torch.Tensor,
    *,
    num_queries: int,
    num_kv_heads: int,
    q_block_size: int,
    sparse_k_block_size: int,
    tile_size: int,
) -> None:
    """Validate the logical index layout and effective K width."""
    if indices.ndim != 3 or indices.shape[:2] != (num_queries, num_kv_heads):
        raise ValueError("IndexSparse needs one index row per query token and KV head")
    if q_block_size != 1:
        raise ValueError(f"IndexSparse requires q_block_size=1, got {q_block_size!r}")
    if sparse_k_block_size < 1 or sparse_k_block_size & (sparse_k_block_size - 1):
        raise ValueError(
            f"sparse_k_block_size must be a positive power of 2, got {sparse_k_block_size!r}"
        )
    if (indices.shape[-1] * sparse_k_block_size) % tile_size:
        raise ValueError(
            f"IndexSparse K width must be a multiple of {tile_size}. Pad unused indices with -1."
        )


def validate_block_sparse(k_ranges: torch.Tensor, sparse_k_block_size: int) -> None:
    """Validate the host block size and optionally check range values for debugging."""
    if sparse_k_block_size < 1:
        raise ValueError(
            f"sparse_k_block_size must be positive, got {sparse_k_block_size!r}"
        )
    if is_sanity_check_enable() and k_ranges.shape[0]:
        # Opt-in diagnostics inspect GPU values and may synchronize.
        sizes = k_ranges[:, 1] - k_ranges[:, 0]
        if not (sizes == sizes[0]).all().item():
            warnings.warn(
                "block_sparse: non-uniform K ranges will be normalized by range merge",
                stacklevel=2,
            )


def validate_bwd_schedule(
    *, inner_loop_k: bool | None, deterministic: bool, disable_dkv_atomic: bool
) -> None:
    """Reject incompatible InnerLoopK options."""
    if inner_loop_k and (deterministic or disable_dkv_atomic):
        raise ValueError(
            "InnerLoopK is incompatible with deterministic backward and direct dK/dV stores"
        )


def validate_fa4_options(**unsupported: bool | None) -> None:
    """Check the native-only options before using the FA4 backend."""
    check_fa4_installation()
    active = [name for name, enabled in unsupported.items() if enabled]
    if active:
        raise ValueError(
            f"FA4 does not support {active!r}. Unset MAGI_ATTENTION_FA4_BACKEND to use native FFA."
        )


# ---------------------------------------------------------------------------
# Sparse launch policy
# ---------------------------------------------------------------------------


class SparseFFAFlags(NamedTuple):
    pack_gqa: bool
    inner_loop_k: bool | None
    disable_dkv_atomic: bool
    disable_dq_atomic: bool


def sparse_ffa_flags(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    block_sparse: bool,
    pack_gqa: bool,
    cat_gqa: bool,
    inner_loop_k: bool | None,
    sparse_k_block_size: int,
    disable_dkv_atomic: bool,
    disable_dq_atomic: bool,
) -> SparseFFAFlags:
    """Derive GQA packing, loop order and atomic-reduction flags for sparse FFA."""
    if block_sparse:
        # BlockSparse's range map assumes head packing for shared KV.
        pack_gqa = pack_gqa or (not cat_gqa and num_kv_heads == 1)
    else:
        # With scatter loads, InnerLoopK avoids traversing an almost-dense inverted index.
        if inner_loop_k is None and sparse_k_block_size < 128:
            inner_loop_k = True
        if inner_loop_k and pack_gqa and num_q_heads // num_kv_heads < 128:
            # One tile would mix index lists from different query rows.
            inner_loop_k = None

    gqa_safe = num_q_heads == num_kv_heads or pack_gqa or cat_gqa

    return SparseFFAFlags(
        pack_gqa,
        inner_loop_k,
        disable_dkv_atomic or (not inner_loop_k and gqa_safe),
        disable_dq_atomic or inner_loop_k is True,
    )


# ---------------------------------------------------------------------------
# Launch buffers
# ---------------------------------------------------------------------------


def contiguous_ffa_inputs(
    *tensors: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    """Ensure unit last-dimension stride for the runtime inputs."""
    return tuple(
        x.contiguous() if x is not None and x.stride(-1) != 1 else x for x in tensors
    )


def prepare_ffa_fwd_buffers(
    q: torch.Tensor,
    *,
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    max_logits: torch.Tensor | None,
    out_type: torch.dtype | None,
    disable_fwd_atomic_reduction: bool,
    return_max_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Initialize the forward outputs absent from the caller's buffers."""
    out = (
        torch.empty_like(
            q,
            dtype=out_type
            or (q.dtype if disable_fwd_atomic_reduction else torch.float32),
            device=q.device,
        )
        if out is None
        else out
    )
    lse = (
        torch.full(
            (q.size(0), q.size(1)),
            fill_value=float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
        if lse is None
        else lse
    )
    if return_max_logits and max_logits is None:
        max_logits = torch.full(
            (q.size(1),),
            fill_value=float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if return_max_logits:
        assert q.size(1) <= 128, (
            f"num_qheads ({q.size(1)}) must be <= 128 because the epilogue shmem "
            "for max_logits reduction is fixed at 128 in C++ code. You can increase "
            "the shmem size by increasing the `smem_max_logits` in `epilogue_fwd.hpp`."
        )

    return out, lse, max_logits


def prepare_ffa_bwd_buffers(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sink: torch.Tensor | None,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    dsink: torch.Tensor | None,
    dq_type: torch.dtype | None,
    dk_type: torch.dtype | None,
    dv_type: torch.dtype | None,
    direct_dq: bool,
    direct_dkv: bool,
    inverted_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Initialize gradients and identify untouched keys for direct-store IndexSparse."""
    if dq is None:
        # InnerLoopK direct stores overwrite dQ. Inner-loop reductions need zeros.
        if direct_dq:
            dq = torch.empty_like(q, dtype=dq_type or q.dtype)
        else:
            dq = torch.zeros_like(q, dtype=dq_type or torch.float32)

    kv_covered_mask = None
    if dk is None and dv is None:
        if direct_dkv:
            dk = torch.empty_like(k, dtype=dk_type or k.dtype)
            dv = torch.empty_like(v, dtype=dv_type or v.dtype)
            if inverted_indices is not None:
                num_blocks = inverted_indices.size(0)
                covered = (inverted_indices.reshape(num_blocks, -1) >= 0).any(dim=1)
                kv_covered_mask = covered.repeat_interleave(k.size(0) // num_blocks)
        else:
            dk = torch.zeros_like(k, dtype=dk_type or torch.float32)
            dv = torch.zeros_like(v, dtype=dv_type or torch.float32)

    if sink is None:
        dsink = None
    elif dsink is None:
        dsink = torch.zeros_like(sink, dtype=torch.float32)

    return dq, dk, dv, dsink, kv_covered_mask


def prepare_index_sparse_bwd(
    indices: torch.Tensor,
    *,
    inner_loop_k: bool,
    inner_indices_cnt: int,
    num_kv_heads: int,
    seqlen_k: int,
    sparse_k_block_size: int,
) -> tuple[torch.Tensor, int]:
    """Use forward indices for InnerLoopK or invert them by K block for InnerLoopQ."""
    if inner_loop_k:
        return indices, inner_indices_cnt
    if sparse_k_block_size > 1 and num_kv_heads != 1:
        raise NotImplementedError(
            "IndexSparse InnerLoopQ requires one KV head when sparse_k_block_size > 1, "
            f"got {num_kv_heads!r}"
        )

    # The inversion uses a device scalar read to determine its padded width.
    inverted, width = invert_index_sparse_indices(
        indices,
        seqlen_k=seqlen_k,
        sparse_k_block_size=sparse_k_block_size,
        pad_multiple=64,
    )

    return inverted.contiguous(), width
