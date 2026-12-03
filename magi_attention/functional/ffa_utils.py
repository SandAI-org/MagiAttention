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

from magi_attention.env.general import is_profile_mode_enable, is_sanity_check_enable
from magi_attention.meta.collection.calc_meta import check_fa4_installation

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


# ---------------------------------------------------------------------------
# Range preparation
# ---------------------------------------------------------------------------


def merge_ranges(
    outer_ranges: torch.Tensor,
    inner_ranges: torch.Tensor,
    attn_type_map: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Sorts and deduplicates range tensors that represent Q-K attention block pairs.

    Args:
        outer_ranges (torch.Tensor): A tensor of shape `[num_ranges, 2]`,
            representing the outer ranges (e.g., Q-block ranges).
        inner_ranges (torch.Tensor): A tensor of shape `[num_ranges, 2]`,
            where each row is paired with the corresponding row in
            `outer_ranges`, representing the inner ranges (e.g., K-block ranges).
        attn_type_map (torch.Tensor): A tensor of shape `[num_ranges]`,
            representing the attn_type of each range.

    Returns:
        tuple: Merged ranges, the reordered range pairs and type map,
            the range map and the unique count.
        - merge_outer_ranges (torch.Tensor): The consecutive and unique ranges
          extracted from `outer_ranges`. Shape: `[num_ranges, 2]`.
        - sorted_outer_ranges (torch.Tensor): The original `outer_ranges` tensor
          after being sorted. Shape: `[num_ranges, 2]`.
        - sorted_inner_ranges (torch.Tensor): The original `inner_ranges` tensor,
          reordered to match the sorting of `outer_ranges`. Shape: `[num_ranges, 2]`.
        - sorted_attn_type_map (torch.Tensor | None): Mask types in sorted order.
        - range_map (torch.Tensor): The inverse index map. A tensor of shape
          `[num_ranges]`, where the value `range_map[i]` is the index of
          `sorted_outer_ranges[i]` in the `merge_outer_ranges` tensor.
        - unique_count (torch.Tensor): A scalar tensor containing a single
          integer, representing the number of unique ranges in `merge_outer_ranges`.

    Example:
        >>> outer_ranges = torch.tensor([[20, 30], [10, 20], [10, 20], [20, 30]], device='cuda', type=torch.int32)
        >>> inner_ranges = torch.tensor([[100, 110], [120, 130], [140, 150], [160, 170]], device='cuda', type=torch.int32)
        >>> attn_type_map = torch.tensor([0, 1, 0, 0], device='cuda', type=torch.int32)
        >>> (
        ...     merge_outer_ranges,
        ...     sorted_outer_ranges,
        ...     sorted_inner_ranges,
        ...     sorted_attn_type_map,
        ...     range_map,
        ...     unique_count,
        ... ) = merge_ranges(outer_ranges, inner_ranges, attn_type_map)
        >>> print("Unique Merged Outer Ranges:", merge_outer_ranges)
        Unique Merged Outer Ranges:
         tensor([[10, 20],
                [20, 30],
                [0, 0],
                [0, 0]])
        >>> print("Sorted Outer Ranges:", sorted_outer_ranges)
        Sorted Outer Ranges:
         tensor([[10, 20],
                [10, 20],
                [20, 30],
                [20, 30]])
        >>> print("Sorted Inner Ranges (paired with sorted outer):", sorted_inner_ranges)
        Sorted Inner Ranges (paired with sorted outer):
         tensor([[120, 130],
                [140, 150],
                [100, 110],
                [160, 170]])
        >>> print("Sorted Attention Type Map:", sorted_attn_type_map)
        Sorted Attention Type Map:
         tensor([1, 0, 0, 0])
        >>> print("Range Map (inverse indices):", range_map)
        Range Map (inverse indices):
         tensor([0, 2, 0, 0])
        >>> print("Unique Count:", unique_count)
        Unique Count:
         tensor(2, dtype=torch.int32)
    """
    assert (
        is_magi_attn_ext_installed
    ), "magi_attn_ext must be installed to use merge_ranges function."

    sorted_idx, is_sorted = magi_attn_ext.argsort_ranges(outer_ranges)
    # Reorder q/k ranges and attn_type_map in a single kernel based on the sorted index.
    (
        sorted_outer_ranges,
        sorted_inner_ranges,
        sorted_attn_type_map,
    ) = magi_attn_ext.reorder_ranges_and_attn_type_maps(
        outer_ranges, inner_ranges, attn_type_map, sorted_idx, is_sorted
    )

    if attn_type_map is None:
        sorted_attn_type_map = None

    (
        merge_outer_ranges,
        range_map,
        unique_count,
    ) = magi_attn_ext.unique_consecutive_pairs(sorted_outer_ranges)

    return (
        merge_outer_ranges,
        sorted_outer_ranges,
        sorted_inner_ranges,
        sorted_attn_type_map,
        range_map,
        unique_count,
    )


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
