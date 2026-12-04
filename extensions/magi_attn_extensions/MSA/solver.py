# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

import os
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate
from math import gcd

import torch

from magi_attention import env
from magi_attention.common import AttnRange, AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.meta._make_dispatch_meta import make_bucket_per_rank_from_qk_ranges
from magi_attention.meta.collection import DispatchMeta
from magi_attention.meta.collection.comm_meta import GroupCollectiveEntry
from magi_attention.meta.container import AttnBucket
from magi_attention.meta.solver.dist_attn_solver import BaseDistAttnSolver
from magi_attention.meta.solver.dynamic_attn_solver import DynamicAttnSolver
from magi_attention.utils.general import _make_device_tensor

from .backends import get_msa_backend_property
from .types import (
    MsaCalcMeta,
    MsaCommMeta,
    MsaIndexKCompressionContext,
    MsaIndexKLayout,
    MsaRuntimeKey,
)


def _make_k_boundary_mapper(ranges: tuple[AttnRange, ...]) -> Callable[[int], int]:
    starts = tuple(r.start for r in ranges)
    offsets = tuple(accumulate((r.seqlen for r in ranges), initial=0))

    def map_boundary(position: int) -> int:
        # Internal callers provide boundaries within gathered K ranges.
        index = bisect_right(starts, position) - 1
        return offsets[index] + position - starts[index]

    return map_boundary


def _required_k_compression_boundaries(
    required_ranges: tuple[AttnRange, ...], cu_seqlens: tuple[int, ...]
) -> tuple[int, ...]:
    """Split merged communication ranges at document boundaries."""
    offsets = [0]
    for r in required_ranges:
        start = r.start
        doc = bisect_right(cu_seqlens, start) - 1
        while start < r.end:
            end = min(r.end, cu_seqlens[doc + 1])
            offsets.append(offsets[-1] + end - start)
            start = end
            doc += 1
    return tuple(offsets)


def _required_k_compression_alignment(
    ranges_per_rank: tuple[tuple[AttnRange, ...], ...], cu_seqlens: tuple[int, ...]
) -> int:
    """GCD of document-relative required-K starts over all ranks.

    The runtime checks it against the compression block size. Causal prefixes
    may still end inside a block: compression uses the available tail, and KL
    filters the query's local block.
    """
    alignment = 0
    for ranges in ranges_per_rank:
        for r in ranges:
            doc = bisect_right(cu_seqlens, r.start) - 1
            alignment = gcd(alignment, r.start - cu_seqlens[doc])
    return alignment


@dataclass(frozen=True)
class _CompactIndexKLayout:
    """Compact index-K addressing derived from one required-K decomposition.

    The gathered required-K storage splits into per-document segments, and each
    segment contributes ``ceil(seqlen / window)`` rows that never straddle a
    document boundary. All three fields come from that single decomposition, so
    the offsets the kernels address, the rows the runtime samples and the rows
    the tree indexer expands back to cannot disagree.
    """

    cu_seqlens_ki: tuple[int, ...]
    window_rows: torch.Tensor
    window_sizes: torch.Tensor


def _compact_index_k_layout(
    fragment_boundaries: tuple[int, ...],
    segment_boundaries: tuple[int, ...],
    window: int,
) -> _CompactIndexKLayout:
    """Map required-K token offsets onto compact index-K rows.

    ``fragment_boundaries`` is ``cu_seqlens_k`` in required-K token space, and
    ``segment_boundaries`` splits that same storage at document boundaries. One
    row covers ``window`` original tokens of its own segment, so an offset
    landing on a segment boundary resolves to the next segment's first row.
    """

    if window <= 0:
        raise ValueError("window must be positive")
    if len(segment_boundaries) < 2:
        raise ValueError("segment_boundaries must describe at least one segment")

    starts = torch.tensor(segment_boundaries[:-1], dtype=torch.int64)
    ends = torch.tensor(segment_boundaries[1:], dtype=torch.int64)
    counts = (ends - starts + window - 1) // window
    # Exclusive prefix sum: bases[s] is the first compact row of segment s.
    bases = torch.cumsum(counts, 0) - counts
    ends_of_rows = torch.cumsum(counts, 0)

    # searchsorted(..., right=True) - 1 matches bisect_right, so a fragment
    # boundary sitting exactly on a segment start belongs to the next segment.
    positions = torch.tensor(fragment_boundaries, dtype=torch.int64)
    segment = torch.searchsorted(starts, positions, right=True) - 1
    segment = segment.clamp_(0, starts.numel() - 1)
    offsets = positions - starts[segment]
    cu_seqlens_ki = bases[segment] + (offsets + window - 1) // window

    # The rows that start a window are the representatives the layout keeps.
    index = torch.arange(int(counts.sum()), dtype=torch.int64)
    owner = torch.searchsorted(ends_of_rows, index, right=True)
    window_rows = starts[owner] + (index - bases[owner]) * window
    return _CompactIndexKLayout(
        cu_seqlens_ki=tuple(int(value) for value in cu_seqlens_ki),
        window_rows=window_rows,
        window_sizes=(ends[owner] - window_rows).clamp(max=window),
    )


class MsaAttnSolver(BaseDistAttnSolver):
    """Host-side MSA solver built on native dispatch buckets and range routing."""

    def __init__(
        self,
        key: MsaRuntimeKey,
        rank: int,
        dispatch_meta_q: DispatchMeta,
        dispatch_meta_k: DispatchMeta,
    ) -> None:
        if not 0 <= rank < key.cp_size:
            raise ValueError(f"rank must be in [0, {key.cp_size})")
        if (
            dispatch_meta_q.cp_size != key.cp_size
            or dispatch_meta_k.cp_size != key.cp_size
        ):
            raise ValueError("dispatch metadata CP size does not match the MSA key")
        self.key = key
        self.cp_rank = rank
        self.cp_size = key.cp_size
        self.cp_group = key.cp_group
        self.cp_mesh = key.cp_mesh
        self.dispatch_meta_q = dispatch_meta_q
        self.dispatch_meta_k = dispatch_meta_k
        # Buckets describe mask regions; repeated Q ranges do not duplicate storage.
        self._bucket_per_rank: tuple[AttnBucket, ...] | None = None
        self._required_k_ranges_per_rank: tuple[
            tuple[AttnRange, ...], ...
        ] | None = None

    def solve(self) -> None:
        buckets = make_bucket_per_rank_from_qk_ranges(
            q_ranges=self.key.q_ranges,
            k_ranges=self.key.k_ranges,
            attn_mask_type=list(self.key.attn_mask_type),
            dispatch_meta=self.dispatch_meta_q,
        )
        self._bucket_per_rank = tuple(buckets)
        self._required_k_ranges_per_rank = tuple(
            tuple(bucket.k_ranges.merge()) for bucket in buckets
        )

    @property
    def is_solved(self) -> bool:
        return (
            self._bucket_per_rank is not None
            and self._required_k_ranges_per_rank is not None
        )

    @property
    def bucket_per_rank(self) -> tuple[AttnBucket, ...]:
        if self._bucket_per_rank is None:
            raise RuntimeError("MsaAttnSolver.solve() must be called first")
        return self._bucket_per_rank

    @property
    def bucket_this_rank(self) -> AttnBucket:
        return self.bucket_per_rank[self.cp_rank]

    @property
    def q_ranges_this_rank(self) -> AttnRanges:
        """Partition Q ownership at sequence boundaries, independently of the mask."""
        cu = self.key.cu_seqlens
        ranges = AttnRanges()
        for owned in self.dispatch_meta_q.host_ranges_per_rank[self.cp_rank].merge():
            for doc in range(
                bisect_right(cu, owned.start) - 1, bisect_left(cu, owned.end)
            ):
                ranges.append(
                    AttnRange(max(owned.start, cu[doc]), min(owned.end, cu[doc + 1])),
                    check=False,
                )
        return ranges

    @property
    def required_k_ranges_per_rank(self) -> tuple[tuple[AttnRange, ...], ...]:
        if self._required_k_ranges_per_rank is None:
            raise RuntimeError("MsaAttnSolver.solve() must be called first")
        return self._required_k_ranges_per_rank

    @property
    def required_k_ranges_this_rank(self) -> tuple[AttnRange, ...]:
        return self.required_k_ranges_per_rank[self.cp_rank]

    @property
    def local_q_tokens(self) -> int:
        return (
            self.dispatch_meta_q.split_sizes[self.cp_rank]
            if self.dispatch_meta_q.split_sizes is not None
            else self.dispatch_meta_q.shard_seqlen
        )

    @property
    def calc_kv_tokens(self) -> int:
        return sum(attn_range.seqlen for attn_range in self.required_k_ranges_this_rank)

    @staticmethod
    def _make_hierarchy_meta(
        owner_ranges: list[AttnRanges],
        calc_ranges_per_rank: list[AttnRanges],
    ) -> tuple[GroupCollectiveEntry, ...]:
        """Preserve global tensor offsets needed by hierarchical relays."""

        owner_starts: dict[int, int] = {}
        consumer_events: dict[int, list[int]] = {}
        boundaries: set[int] = set()
        for owner, ranges in enumerate(owner_ranges):
            for attn_range in ranges:
                owner_starts[attn_range.start] = owner
                boundaries.update((attn_range.start, attn_range.end))
        for consumer, ranges in enumerate(calc_ranges_per_rank):
            for attn_range in ranges:
                consumer_events.setdefault(attn_range.start, []).append(consumer + 1)
                consumer_events.setdefault(attn_range.end, []).append(-consumer - 1)
                boundaries.update((attn_range.start, attn_range.end))

        owner = None
        active_consumers: set[int] = set()
        owner_offsets = [0] * len(owner_ranges)
        output_offsets = [0] * len(calc_ranges_per_rank)
        hierarchy_meta = []
        points = sorted(boundaries)
        for start, end in zip(points, points[1:]):
            owner = owner_starts.get(start, owner)
            for event in consumer_events.get(start, ()):
                if event > 0:
                    active_consumers.add(event - 1)
                else:
                    active_consumers.discard(-event - 1)
            assert owner is not None

            tokens = end - start
            hierarchy_meta.append(
                GroupCollectiveEntry(
                    owner=owner,
                    input_start=owner_offsets[owner],
                    n_tokens=tokens,
                    output_rank_starts=tuple(
                        (consumer, output_offsets[consumer])
                        for consumer in sorted(active_consumers)
                    ),
                )
            )
            owner_offsets[owner] += tokens
            for consumer in active_consumers:
                output_offsets[consumer] += tokens
        return tuple(hierarchy_meta)

    def make_comm_meta(self) -> MsaCommMeta:  # type: ignore[override]
        """Plan full-layout required-K group-cast and symmetric group-reduce."""

        calc_kv_tokens = self.calc_kv_tokens
        local_q_tokens = self.local_q_tokens
        expected_local_tokens = (
            self.dispatch_meta_k.split_sizes[self.cp_rank]
            if self.dispatch_meta_k.split_sizes is not None
            else self.dispatch_meta_k.shard_seqlen
        )
        if local_q_tokens != expected_local_tokens:
            raise ValueError(
                f"native bucket has {local_q_tokens} Q tokens but dispatch owns "
                f"{expected_local_tokens}"
            )

        group_collective_arg = None
        hierarchy_meta = None
        if self.cp_size > 1:
            owner_ranges = [
                ranges.merge() for ranges in self.dispatch_meta_k.host_ranges_per_rank
            ]
            calc_ranges_per_rank = [
                AttnRanges.from_ranges(list(required_ranges))
                for required_ranges in self.required_k_ranges_per_rank
            ]
            nvl_domain_size = int(os.environ.get("NVL_DOMAIN_SIZE", "8"))
            if env.comm.is_zero_cta_comm_enable() and self.cp_size > nvl_domain_size:
                hierarchy_meta = self._make_hierarchy_meta(
                    owner_ranges, calc_ranges_per_rank
                )
            group_collective_arg = (
                DynamicAttnSolver._calc_group_collective_arg_from_ranges(
                    host_ranges=owner_ranges,
                    calc_ranges_per_rank=calc_ranges_per_rank,
                    cp_rank=self.cp_rank,
                    cp_size=self.cp_size,
                    cp_group=self.cp_group,
                    cp_mesh=self.cp_mesh,
                    deterministic=self.key.config.deterministic,
                    split_alignment=1,
                    calc_local_range=True,
                )
            )
            if sum(group_collective_arg.input_split_size_list) != expected_local_tokens:
                raise ValueError("MSA group-cast input does not match dispatched K")
            if sum(group_collective_arg.output_split_size_list) != calc_kv_tokens:
                raise ValueError("MSA group-cast output does not match calc KV")
            group_collective_arg.hierarchy_meta = hierarchy_meta

        return MsaCommMeta(
            cp_size=self.cp_size,
            local_q_tokens=local_q_tokens,
            calc_kv_tokens=calc_kv_tokens,
            max_total_seq_len=(
                self.key.comm_capacity_tokens
                if self.key.comm_capacity_tokens is not None
                else max(
                    self.dispatch_meta_k.split_sizes
                    or [self.dispatch_meta_k.shard_seqlen]
                )
                * self.cp_size
            ),
            group_collective_arg=group_collective_arg,
        )

    def make_calc_meta(self) -> MsaCalcMeta:  # type: ignore[override]
        """Materialize device metadata for the three MSA kernels."""

        msa_config = self.key.config

        q_ranges = list(self.q_ranges_this_rank)
        # Each query fragment is a suffix of its own sequence's K layout anchor.
        cu = self.key.cu_seqlens
        k_ranges = [
            AttnRange(cu[bisect_right(cu, q.start) - 1], q.end) for q in q_ranges
        ]

        cu_seqlens_q = tuple(
            accumulate((q_range.seqlen for q_range in q_ranges), initial=0)
        )
        map_k_boundary = _make_k_boundary_mapper(self.required_k_ranges_this_rank)
        sparse_block_size = get_msa_backend_property(
            msa_config.kernel_backend
        ).SPARSE_BLOCK_SIZE
        cu_seqlens_k, fragment_indices = self._make_layout(k_ranges, map_k_boundary)
        logical_k_lengths = tuple(
            cu_seqlens_k[fragment_id + 1] - cu_seqlens_k[fragment_start]
            for fragment_id, fragment_start in enumerate(fragment_indices)
        )
        max_seqlen_k = max(logical_k_lengths)

        max_seqlen_q = max(q_range.seqlen for q_range in q_ranges)

        # Fragment metadata maps local Q slices onto their shared required-K storage.
        fragment_tensor = _make_device_tensor(fragment_indices, dtype=torch.int32)
        cu_seqlens_q_tensor = _make_device_tensor(
            cu_seqlens_q,
            dtype=torch.int32,
        )
        cu_seqlens_k_tensor = _make_device_tensor(
            cu_seqlens_k,
            dtype=torch.int32,
        )
        position_tensor = _make_device_tensor(self._make_position_ids())
        seqused_q = self.key.seqused_q
        valid_q_mask = None
        if seqused_q is not None:
            valid_q = torch.zeros(cu_seqlens_q[-1], dtype=torch.bool)
            local_q_start = 0
            for q_range in q_ranges:
                doc_index = bisect_right(self.key.cu_seqlens, q_range.start) - 1
                doc_start = self.key.cu_seqlens[doc_index]
                valid_q_tokens = min(
                    max(doc_start + seqused_q[doc_index] - q_range.start, 0),
                    q_range.seqlen,
                )
                valid_q[local_q_start : local_q_start + valid_q_tokens] = True
                local_q_start += q_range.seqlen
            valid_q_mask = _make_device_tensor(valid_q)

        global_valid_q_tokens = (
            sum(seqused_q) if seqused_q is not None else self.key.cu_seqlens[-1]
        )

        fragment_bases = cu_seqlens_k_tensor[fragment_tensor.to(torch.int64)]
        q_lengths = cu_seqlens_q_tensor[1:] - cu_seqlens_q_tensor[:-1]
        fragment_bases = torch.repeat_interleave(
            fragment_bases,
            q_lengths,
            output_size=cu_seqlens_q[-1],
        )
        q_block_bases = fragment_bases // sparse_block_size

        total_k_rows = sum(
            (logical_k_length + sparse_block_size - 1) // sparse_block_size
            for logical_k_length in logical_k_lengths
        )
        kl_normalization_scale = self.local_q_tokens / global_valid_q_tokens
        required_k_boundaries = _required_k_compression_boundaries(
            self.required_k_ranges_this_rank, self.key.cu_seqlens
        )
        # Compact index-K addressing mirrors the token layout in window rows.
        rows_per_block = getattr(
            get_msa_backend_property(msa_config.kernel_backend),
            "INDEX_K_ROWS_PER_BLOCK",
            0,
        )
        compact_layout = (
            _compact_index_k_layout(
                cu_seqlens_k,
                required_k_boundaries,
                sparse_block_size // rows_per_block,
            )
            if rows_per_block
            else None
        )
        cu_seqlens_ki_tensor = (
            _make_device_tensor(compact_layout.cu_seqlens_ki, dtype=torch.int32)
            if compact_layout is not None
            else None
        )

        compression = (
            MsaIndexKCompressionContext(
                required_k_doc_cu_seqlens=_make_device_tensor(
                    required_k_boundaries, dtype=torch.int32
                ),
                window=sparse_block_size // rows_per_block,
                starts=_make_device_tensor(
                    compact_layout.window_rows, dtype=torch.int32
                ),
                sizes=_make_device_tensor(
                    compact_layout.window_sizes, dtype=torch.int32
                ),
            )
            if compact_layout is not None
            else None
        )
        index_k_layout = MsaIndexKLayout(
            cu_seqlens_k=cu_seqlens_k_tensor,
            cu_seqlens_ki=cu_seqlens_ki_tensor,
            compression=compression,
        )
        return MsaCalcMeta(
            kernel_backend=msa_config.kernel_backend,
            cu_seqlens_q=cu_seqlens_q_tensor,
            valid_q_mask=valid_q_mask,
            index_k_layout=index_k_layout,
            fragment_indices=fragment_tensor,
            position_ids=position_tensor,
            required_k_compression_alignment=_required_k_compression_alignment(
                self.required_k_ranges_per_rank, self.key.cu_seqlens
            ),
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=float(msa_config.softmax_scale),
            indexer_softmax_scale=float(msa_config.indexer_softmax_scale),
            init_blocks=msa_config.init_blocks,
            local_blocks=msa_config.local_blocks,
            kl_loss_coeff=float(msa_config.kl_loss_coeff) * kl_normalization_scale,
            deterministic=msa_config.deterministic,
            high_precision_reduce=msa_config.high_precision_reduce,
            total_k_rows=total_k_rows,
            q_block_bases=q_block_bases,
        )

    def make_local_mask(
        self,
    ) -> tuple[AttnRanges, AttnRanges, tuple[AttnMaskType, ...], int]:
        bucket = self.bucket_this_rank
        q_ranges = self.q_ranges_this_rank.make_ranges_local(bucket.q_ranges)
        k_ranges = AttnRanges.from_ranges(
            list(self.required_k_ranges_this_rank)
        ).make_ranges_local(bucket.k_ranges, is_self_merged=True)
        mask_types_list: list[AttnMaskType] = []
        for attn_slice in bucket.attn_slices:
            if attn_slice.mask_type is None:
                raise ValueError("MSA local mask slice is missing a mask type")
            mask_types_list.append(attn_slice.mask_type)
        mask_types = tuple(mask_types_list)
        # Q chunks do not overlap; their slice counts bound intervals per Q.
        max_slices = max(len(c.attn_slices) for c in bucket.q_chunks)
        return q_ranges, k_ranges, mask_types, max_slices

    def _make_position_ids(self) -> torch.Tensor:
        """Return RoPE position IDs in local dispatched Q order."""
        positions = []
        for chunk in self.bucket_this_rank.q_chunks:
            regions = list(zip(chunk.q_ranges, chunk.k_ranges))
            boundaries = sorted({p for q, _ in regions for p in (q.start, q.end)})
            # Native chunks preserve dispatch order and limit the overlapping regions.
            for start, end in zip(boundaries, boundaries[1:]):
                context = AttnRanges.from_ranges(
                    [k for q, k in regions if q.start <= start and end <= q.end]
                )
                local_range, _ = context.make_range_local(AttnRange(start, end))
                positions.append(
                    torch.arange(local_range.start, local_range.end, dtype=torch.int64)
                )
        return torch.cat(positions)

    def _make_layout(
        self,
        k_ranges: list[AttnRange],
        map_k_boundary: Callable[[int], int],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Build shared-K storage boundaries without mask encoding."""

        component_starts: dict[int, int] = {}
        for q_range, k_range in zip(self.key.q_ranges, self.key.k_ranges):
            component_starts[q_range.start] = min(
                component_starts.get(q_range.start, k_range.start), k_range.start
            )

        first_fragment_per_component: dict[int, int] = {}
        fragment_indices = []
        fragment_k_ends = []
        for fragment_id, k_range in enumerate(k_ranges):
            k_start = map_k_boundary(component_starts.get(k_range.start, k_range.start))
            k_end = map_k_boundary(k_range.end)
            fragment_indices.append(
                first_fragment_per_component.setdefault(k_start, fragment_id)
            )
            fragment_k_ends.append(k_end)
        return (0, *fragment_k_ends), tuple(fragment_indices)


__all__ = ["MsaAttnSolver"]
