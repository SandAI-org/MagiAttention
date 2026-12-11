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

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

__all__ = [
    "GrpCollHandle",
    "GrpCollIntraHandle",
    "GrpCollInterHandle",
    "GrpCollSymmHandle",
]


def _canonicalize_indexed_splits(
    splits: Sequence[int],
    indices: Sequence[int],
    world_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Validate and strip right-tail ``(0, world_size)`` padding entries."""
    if len(splits) != len(indices):
        return None
    seen_pad = False
    unpadded_len = len(splits)
    for pos, (sz, idx) in enumerate(zip(splits, indices)):
        if idx == world_size:
            if sz != 0:
                return None
            if not seen_pad:
                seen_pad = True
                unpadded_len = pos
        else:
            if seen_pad or idx < 0 or idx >= world_size or sz < 0:
                return None
    return tuple(splits[:unpadded_len]), tuple(indices[:unpadded_len])


def _canonicalize_peer_sets(
    peer_lists: Sequence[Sequence[int]],
    world_size: int,
) -> tuple[tuple[int, ...], ...] | None:
    """Validate distinct peer ranks in ``[0, world_size)`` per split and sort ascending."""
    out: list[tuple[int, ...]] = []
    for peers in peer_lists:
        seen: set[int] = set()
        for r in peers:
            if r < 0 or r >= world_size or r in seen:
                return None
            seen.add(r)
        out.append(tuple(sorted(seen)))
    return tuple(out)


@dataclass
class GrpCollHandle:
    """This is a base dataclass for some meta tensors for symmetric group collective
    that will be passed to the group-reduce from the symmetric group-cast
    or directly passed to the cached group-cast to avoid notifying
    """


@dataclass
class GrpCollIntraHandle(GrpCollHandle):
    """Some meta tensors for intranode group collective
    that will be passed to the group-reduce from the symmetric group-cast
    or directly passed to the cached group-cast to avoid notifying

    rank_prefix_matrix: shape=[num_ranks, num_ranks]:
        rank_prefix_matrix[:, r]: the prefix sum of number of tokens (i.e. end idxs)
        sent by each rank to rank r calculated in notify stage

    channel_prefix_matrix: shape=[num_ranks, num_channels]:
        channel_prefix_matrix[r, :]: the prefix sum of send token end idxs
        sent by each send-channel to rank r calculated in notify stage

    recv_channel_prefix_matrix: shape=[num_ranks, num_channels]:
        recv_channel_prefix_matrix[r, :]: the prefix sum of recv token start idxs
        recv by each recv-channel from rank r calculated in group cast stage

    recv_src_idx: shape=[num_recv_tokens,]:
        the original token idx in the sender's buffer of each recv token
        so this is used in group reduce stage to indicate the original token position
        that each recv token should be reduced to calculated in group cast stage

    is_token_in_rank: shape=[num_tokens, num_ranks]
        is_token_in_rank[i][r]: whether ith token is sent to rank r (bool values)

    send_head: shape=[num_tokens, num_ranks]:
        send_head[i, r]: the offset in the corr. channel of send token i
        if it needs to be sent to rank r calculated in group cast stage
        NOTE: since the cached_channel_tail_idx starts at 0,
        when `token_idx == token_start_idx` for the corr. channel,
        the send_head[:, r] will be several cu_seqlens that look like:
            [0, 1, ... channel0_size, 0, 1, ... channel1_size, ...]
        and if is_token_in_rank[i, r] == -1, then send_head[i, r] == -1
        (and should be ignored in the cu_seqlens above)
    """

    rank_prefix_matrix: torch.Tensor
    channel_prefix_matrix: torch.Tensor
    recv_channel_prefix_matrix: torch.Tensor
    recv_src_idx: torch.Tensor
    is_token_in_rank: torch.Tensor
    send_head: torch.Tensor

    @property
    def num_recv_tokens(self) -> int:
        return self.recv_src_idx.size(0)


@dataclass
class GrpCollInterHandle(GrpCollHandle):
    """Some meta tensors for internode group collective
    that will be passed to the group-reduce from the symmetric group-cast
    or directly passed to the cached group-cast to avoid notifying

    is_token_in_rank: shape=[num_tokens, num_ranks]
        is_token_in_rank[i][r]: whether ith token is sent to rank r (bool values)

    rdma_channel_prefix_matrix: shape=[num_rdma_ranks, num_channels]:
        rdma_channel_prefix_matrix[r, :]: the prefix sum of send token end idxs sent by
        each send-channel to rdma rank r calculated in notify stage

    gbl_channel_prefix_matrix: shape=[num_ranks, num_channels]:
        gbl_channel_prefix_matrix[r, :]: the prefix sum of send token end idxs sent by
        each send-channel to rank r calculated in notify stage

    recv_rdma_channel_prefix_matrix: shape=[num_rdma_ranks, num_channels]:
        recv_rdma_channel_prefix_matrix[r, :]: the prefix sum of recv token end idxs recv by
        each recv-channel from rdma rank r calculated in group cast stage

    recv_rdma_rank_prefix_sum: shape=[num_rdma_ranks,]:
        the prefix sum of the number of tokens to recv from each rdma rank calculated in notify stage

    recv_gbl_channel_prefix_matrix: shape=[num_ranks, num_channels]:
        recv_gbl_channel_prefix_matrix[r, :]: the prefix sum of recv token start idxs
        recv by each recv-channel from global rank r calculated in group cast stage
        NOTE: the start idx is a global idx with rank prefix offsets,
        i.e. recv_gbl_channel_prefix_matrix[r, 0] does not start from 0 except for r == 0

    recv_gbl_rank_prefix_sum: shape=[num_ranks,]:
        the prefix sum of the number of tokens to recv from each global rank,
        thus recv_gbl_rank_prefix_sum[-1] == num_recv_tokens calculated in notify stage

    recv_src_meta: shape=[num_recv_tokens, sizeof(internode::SourceMeta)=8]:
        the source meta for each recv token calculated in group cast stage,
        NOTE: a `SourceMeta` struct object stores the src_rdma_rank
        and the is_token_in_nvl_rank_bits map of this recv token
        where the j-bit of is_token_in_nvl_rank_bits indicates
        whether this recv token needs to be sent to the j-th local rank of this node

    send_rdma_head: shape=[num_tokens, num_rdma_ranks]:
        send_rdma_head[i, r]: the offset in the corr. channel of send token i
        if it needs to be sent to rdma rank r calculated in group cast stage
        NOTE: since the rdma_tail_idx starts at 0 when token_idx == token_start_idx for the corr. channel
        thus the send_rdma_head[:, r] will be several cu_seqlens like:
            [0, 1, ... channel0_size, 0, 1, ... channel1_size, ...]
        and if all is_token_in_rank[i, r*8:(r+1)*8] == -1, then send_rdma_head[i, r] == -1 as well
        (and should be ignored in the cu_seqlens above)

    send_nvl_head: shape=[num_rdma_recv_tokens, num_local_ranks]:
        send_nvl_head[i, r]: the token offset of the ith recv token
        in the nvl forward "list" for local rank r calculated in group cast stage
        and if this recv token won't be sent to local rank r, then send_nvl_head[i, r] == -1 as well
    """

    is_token_in_rank: torch.Tensor
    rdma_channel_prefix_matrix: torch.Tensor
    gbl_channel_prefix_matrix: torch.Tensor
    recv_rdma_channel_prefix_matrix: torch.Tensor
    recv_rdma_rank_prefix_sum: torch.Tensor
    recv_gbl_channel_prefix_matrix: torch.Tensor
    recv_gbl_rank_prefix_sum: torch.Tensor
    recv_src_meta: torch.Tensor
    send_rdma_head: torch.Tensor
    send_nvl_head: torch.Tensor

    @property
    def num_recv_tokens(self) -> int:
        return self.recv_src_meta.size(0)

    @property
    def num_rdma_recv_tokens(self) -> int:
        return self.send_nvl_head.size(0)


@dataclass
class GrpCollSymmHandle(GrpCollHandle):
    """Host routing metadata handle for symmetric-memory group collective
    that is passed from symmetric group-cast to symmetric group-reduce
    or to cached group-cast so all-gathered per-rank split and peer routing
    tables are reused without repeating host metadata collection.

    Passing a cached ``GrpCollSymmHandle`` via ``native_grpcoll_handle_dict``
    activates a trust-based O(1) fast path: callers must not alter per-split
    sizes or peer indices while reusing the handle. The hot path enforces O(1)
    structural invariants (``world_size``, token count, split list lengths, and
    output buffer bounds); full O(N) route comparison remains available via
    ``matches_local_cast_route`` and ``matches_local_reduce_route``.

    num_tokens:
        input token count on this rank for group-cast (or output token count
        on this rank for the symmetric group-reduce).
    num_recv_tokens:
        output buffer token count on this rank for group-cast (or input buffer
        token count on this rank for the symmetric group-reduce).
    input_split_sizes_per_rank:
        per-rank group-cast input split sizes (symmetric group-reduce output
        split sizes).
    output_split_sizes_per_rank:
        per-rank group-cast output split sizes (symmetric group-reduce input
        split sizes).
    dst_indices_per_rank:
        per-rank group-cast destination rank lists per input split
        (symmetric group-reduce source rank lists per output split).
    src_index_per_rank:
        per-rank group-cast source rank per output split
        (symmetric group-reduce destination rank per input split).
    """

    num_tokens: int
    num_recv_tokens: int
    input_split_sizes_per_rank: list[list[int]]
    output_split_sizes_per_rank: list[list[int]]
    dst_indices_per_rank: list[list[list[int]]]
    src_index_per_rank: list[list[int]]
    _num_tokens_snapshot: int = field(init=False, repr=False, compare=False)
    _route_snapshot: tuple[
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[tuple[int, ...], ...], ...],
        tuple[tuple[int, ...], ...],
    ] = field(init=False, repr=False, compare=False)
    _cast_in_tokens_per_rank: tuple[int, ...] = field(
        init=False, repr=False, compare=False
    )
    _cast_out_tokens_per_rank: tuple[int, ...] = field(
        init=False, repr=False, compare=False
    )
    _cast_in_num_splits_per_rank: tuple[int, ...] = field(
        init=False, repr=False, compare=False
    )
    _cast_out_unpadded_splits_per_rank: tuple[int, ...] = field(
        init=False, repr=False, compare=False
    )
    _canon_dst_sets_per_rank: tuple[tuple[tuple[int, ...], ...] | None, ...] = field(
        init=False, repr=False, compare=False
    )
    _canon_out_splits_per_rank: tuple[
        tuple[tuple[int, ...], tuple[int, ...]] | None, ...
    ] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.num_tokens = int(self.num_tokens)
        self.num_recv_tokens = int(self.num_recv_tokens)
        if self.num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {self.num_tokens}")
        if self.num_recv_tokens < 0:
            raise ValueError(
                f"num_recv_tokens must be >= 0, got {self.num_recv_tokens}"
            )
        ws = len(self.input_split_sizes_per_rank)
        if ws < 1 or ws > 8:
            raise ValueError(f"world_size must be in [1, 8], got {ws}")
        if (
            len(self.output_split_sizes_per_rank) != ws
            or len(self.dst_indices_per_rank) != ws
            or len(self.src_index_per_rank) != ws
        ):
            raise ValueError(
                "All per-rank routing tables in GrpCollSymmHandle must have length world_size"
            )

        self.input_split_sizes_per_rank = [
            [int(v) for v in splits] for splits in self.input_split_sizes_per_rank
        ]
        self.output_split_sizes_per_rank = [
            [int(v) for v in splits] for splits in self.output_split_sizes_per_rank
        ]
        self.dst_indices_per_rank = [
            [[int(r) for r in dsts] for dsts in rank_dsts]
            for rank_dsts in self.dst_indices_per_rank
        ]
        self.src_index_per_rank = [
            [int(r) for r in srcs] for srcs in self.src_index_per_rank
        ]
        in_snap = tuple(tuple(splits) for splits in self.input_split_sizes_per_rank)
        out_snap = tuple(tuple(splits) for splits in self.output_split_sizes_per_rank)
        dst_snap = tuple(
            tuple(tuple(dsts) for dsts in rank_dsts)
            for rank_dsts in self.dst_indices_per_rank
        )
        src_snap = tuple(tuple(srcs) for srcs in self.src_index_per_rank)
        self._num_tokens_snapshot = self.num_tokens
        self._route_snapshot = (in_snap, out_snap, dst_snap, src_snap)
        self._cast_in_tokens_per_rank = tuple(sum(splits) for splits in in_snap)
        self._cast_out_tokens_per_rank = tuple(sum(splits) for splits in out_snap)
        self._cast_in_num_splits_per_rank = tuple(len(splits) for splits in in_snap)

        canon_dsts: list[tuple[tuple[int, ...], ...] | None] = []
        canon_outs: list[tuple[tuple[int, ...], tuple[int, ...]] | None] = []
        unpadded_lens: list[int] = []
        for r in range(ws):
            c_dst = (
                _canonicalize_peer_sets(dst_snap[r], ws)
                if len(in_snap[r]) == len(dst_snap[r])
                and all(sz >= 0 for sz in in_snap[r])
                else None
            )
            c_out = _canonicalize_indexed_splits(out_snap[r], src_snap[r], ws)
            canon_dsts.append(c_dst)
            canon_outs.append(c_out)
            unpadded_lens.append(len(c_out[0]) if c_out is not None else -1)

        self._canon_dst_sets_per_rank = tuple(canon_dsts)
        self._canon_out_splits_per_rank = tuple(canon_outs)
        self._cast_out_unpadded_splits_per_rank = tuple(unpadded_lens)

    @property
    def world_size(self) -> int:
        return len(self._route_snapshot[0])

    @property
    def max_cast_in_tokens(self) -> int:
        """Maximum local input token count across all ranks in the handle."""
        return max(self._cast_in_tokens_per_rank)

    def _public_lists_have_expected_shape(self, rank: int, world_size: int) -> bool:
        in_snap, out_snap, dst_snap, src_snap = self._route_snapshot
        if (
            rank < 0
            or rank >= world_size
            or len(in_snap) != world_size
            or len(self.input_split_sizes_per_rank) != world_size
            or len(self.output_split_sizes_per_rank) != world_size
            or len(self.dst_indices_per_rank) != world_size
            or len(self.src_index_per_rank) != world_size
        ):
            return False
        return (
            len(self.input_split_sizes_per_rank[rank]) == len(in_snap[rank])
            and len(self.output_split_sizes_per_rank[rank]) == len(out_snap[rank])
            and len(self.dst_indices_per_rank[rank]) == len(dst_snap[rank])
            and len(self.src_index_per_rank[rank]) == len(src_snap[rank])
        )

    def check_cached_cast_contract(
        self,
        *,
        rank: int,
        world_size: int,
        in_tokens: int,
        num_in_splits: int,
        num_dst_indices: int,
        num_out_splits: int,
        num_src_index: int,
    ) -> int:
        """Enforce O(1) structural invariants on the cached ``group_cast`` fast path
        and return ``actual_output_seqlen`` for ``rank``.
        """
        if len(self._route_snapshot[0]) != world_size:
            raise ValueError(
                f"Cached GrpCollSymmHandle world_size ({self.world_size}) "
                f"does not match group world_size ({world_size})"
            )
        unpadded_out = (
            self._cast_out_unpadded_splits_per_rank[rank]
            if 0 <= rank < world_size
            else -1
        )
        if (
            not self._public_lists_have_expected_shape(rank, world_size)
            or self._canon_dst_sets_per_rank[rank] is None
            or unpadded_out < 0
            or self._num_tokens_snapshot != in_tokens
            or self.num_tokens != in_tokens
            or self._cast_in_tokens_per_rank[rank] != in_tokens
            or num_in_splits != self._cast_in_num_splits_per_rank[rank]
            or num_dst_indices != num_in_splits
            or num_out_splits != num_src_index
            or num_out_splits < unpadded_out
        ):
            raise ValueError(
                "Cached GrpCollSymmHandle in native_grpcoll_handle_dict['group_cast'] "
                "does not match the supplied local routing arguments; pass a fresh "
                "handle_dict when routing metadata changes"
            )
        return self._cast_out_tokens_per_rank[rank]

    def check_cached_reduce_contract(
        self,
        *,
        rank: int,
        world_size: int,
        num_in_splits: int,
        num_dst_index: int,
        num_out_splits: int,
        num_src_indices: int,
    ) -> tuple[int, int]:
        """Enforce O(1) structural invariants on the cached ``group_reduce`` fast path
        and return ``(actual_input_seqlen, actual_output_seqlen)`` for ``rank``.
        """
        if len(self._route_snapshot[0]) != world_size:
            raise ValueError(
                f"Cached GrpCollSymmHandle world_size ({self.world_size}) "
                f"does not match group world_size ({world_size})"
            )
        unpadded_in = (
            self._cast_out_unpadded_splits_per_rank[rank]
            if 0 <= rank < world_size
            else -1
        )
        if (
            not self._public_lists_have_expected_shape(rank, world_size)
            or self._canon_dst_sets_per_rank[rank] is None
            or unpadded_in < 0
        ):
            raise ValueError(
                "Cached GrpCollSymmHandle in native_grpcoll_handle_dict['group_reduce'] "
                "does not match the supplied local routing arguments; pass a fresh "
                "handle_dict when routing metadata changes"
            )
        actual_out_tokens = self._cast_in_tokens_per_rank[rank]
        if (
            self._num_tokens_snapshot != actual_out_tokens
            or self.num_tokens != actual_out_tokens
            or num_out_splits != self._cast_in_num_splits_per_rank[rank]
            or num_src_indices != num_out_splits
            or num_in_splits != num_dst_index
            or num_in_splits < unpadded_in
        ):
            raise ValueError(
                "Cached GrpCollSymmHandle in native_grpcoll_handle_dict['group_reduce'] "
                "does not match the supplied local routing arguments; pass a fresh "
                "handle_dict when routing metadata changes"
            )
        return self._cast_out_tokens_per_rank[rank], actual_out_tokens

    def _public_lists_match_snapshot(self, rank: int, world_size: int) -> bool:
        in_snap, out_snap, dst_snap, src_snap = self._route_snapshot
        if (
            rank < 0
            or rank >= world_size
            or len(in_snap) != world_size
            or len(self.input_split_sizes_per_rank) != world_size
            or len(self.output_split_sizes_per_rank) != world_size
            or len(self.dst_indices_per_rank) != world_size
            or len(self.src_index_per_rank) != world_size
        ):
            return False
        return (
            tuple(self.input_split_sizes_per_rank[rank]) == in_snap[rank]
            and tuple(self.output_split_sizes_per_rank[rank]) == out_snap[rank]
            and tuple(tuple(d) for d in self.dst_indices_per_rank[rank])
            == dst_snap[rank]
            and tuple(self.src_index_per_rank[rank]) == src_snap[rank]
        )

    def matches_local_cast_route(
        self,
        rank: int,
        world_size: int,
        num_tokens: int,
        in_splits: list[int],
        out_splits: list[int],
        dst_indices: list[list[int]],
        src_index: list[int],
    ) -> bool:
        """Check whether the immutable route snapshot and fields match the supplied local cast route."""
        if (
            self._num_tokens_snapshot != num_tokens
            or self.num_tokens != num_tokens
            or not self._public_lists_match_snapshot(rank, world_size)
        ):
            return False
        in_snap = self._route_snapshot[0]
        if in_snap[rank] != tuple(in_splits):
            return False
        snap_dst = self._canon_dst_sets_per_rank[rank]
        cur_dst = _canonicalize_peer_sets(dst_indices, world_size)
        if snap_dst is None or cur_dst is None or snap_dst != cur_dst:
            return False
        snap_out = self._canon_out_splits_per_rank[rank]
        cur_out = _canonicalize_indexed_splits(out_splits, src_index, world_size)
        if snap_out is None or cur_out is None or snap_out != cur_out:
            return False
        return True

    def matches_local_reduce_route(
        self,
        rank: int,
        world_size: int,
        out_tokens: int,
        in_splits: list[int],
        out_splits: list[int],
        dst_index: list[int],
        src_indices: list[list[int]],
    ) -> bool:
        """Check whether the immutable route snapshot matches the transposed local reduce route."""
        if (
            self._num_tokens_snapshot != out_tokens
            or self.num_tokens != out_tokens
            or not self._public_lists_match_snapshot(rank, world_size)
        ):
            return False
        in_snap = self._route_snapshot[0]
        if in_snap[rank] != tuple(out_splits):
            return False
        snap_srcs = self._canon_dst_sets_per_rank[rank]
        cur_srcs = _canonicalize_peer_sets(src_indices, world_size)
        if snap_srcs is None or cur_srcs is None or snap_srcs != cur_srcs:
            return False
        snap_in = self._canon_out_splits_per_rank[rank]
        cur_in = _canonicalize_indexed_splits(in_splits, dst_index, world_size)
        if snap_in is None or cur_in is None or snap_in != cur_in:
            return False
        return True

    def snapshot_cast_routing_tables(
        self,
    ) -> tuple[
        list[list[int]],
        list[list[int]],
        list[list[list[int]]],
        list[list[int]],
    ]:
        """Materialize fresh nested group-cast routing lists from the immutable construction snapshot."""
        in_snap, out_snap, dst_snap, src_snap = self._route_snapshot
        return (
            [list(splits) for splits in in_snap],
            [list(splits) for splits in out_snap],
            [[list(dsts) for dsts in rank_dsts] for rank_dsts in dst_snap],
            [list(srcs) for srcs in src_snap],
        )

    def snapshot_reduce_routing_tables(
        self,
    ) -> tuple[
        list[list[int]],
        list[list[int]],
        list[list[int]],
        list[list[list[int]]],
    ]:
        """Materialize fresh nested group-reduce routing lists transposed from the immutable snapshot."""
        in_snap, out_snap, dst_snap, src_snap = self._route_snapshot
        return (
            [list(splits) for splits in out_snap],
            [list(splits) for splits in in_snap],
            [list(srcs) for srcs in src_snap],
            [[list(dsts) for dsts in rank_dsts] for rank_dsts in dst_snap],
        )

    def _cast_sender_targets(self, rank: int) -> set[int]:
        ws = self.world_size
        if rank < 0 or rank >= ws:
            raise ValueError(f"rank must be in [0, {ws}), got {rank}")
        in_snap, _, dst_snap, _ = self._route_snapshot
        in_splits = in_snap[rank]
        dst_lists = dst_snap[rank]
        if len(in_splits) != len(dst_lists):
            raise ValueError(
                f"input_split_sizes_per_rank[{rank}] and dst_indices_per_rank[{rank}] "
                "must have equal length"
            )
        canon_dsts = _canonicalize_peer_sets(dst_lists, ws)
        if canon_dsts is None:
            raise ValueError(
                f"dst_indices_per_rank[{rank}] contains out-of-range or duplicate rank"
            )
        targets: set[int] = set()
        for sz, dsts in zip(in_splits, canon_dsts):
            if sz < 0:
                raise ValueError(f"input_split_size must be >= 0, got {sz}")
            if sz > 0:
                targets.update(dsts)
        return targets

    def _cast_receiver_sources(self, rank: int) -> set[int]:
        ws = self.world_size
        if rank < 0 or rank >= ws:
            raise ValueError(f"rank must be in [0, {ws}), got {rank}")
        _, out_snap, _, src_snap = self._route_snapshot
        canon_out = _canonicalize_indexed_splits(out_snap[rank], src_snap[rank], ws)
        if canon_out is None:
            raise ValueError(
                f"Invalid output_split_sizes_per_rank[{rank}] or src_index_per_rank[{rank}]"
            )
        out_splits, src_list = canon_out
        return {src for sz, src in zip(out_splits, src_list) if sz > 0}

    def cast_notify_ranks(self, rank: int) -> tuple[int, ...]:
        """Return sorted remote peer ranks that ``rank`` writes to during ``group_cast``."""
        return tuple(sorted(d for d in self._cast_sender_targets(rank) if d != rank))

    def cast_wait_ranks(self, rank: int) -> tuple[int, ...]:
        """Return sorted remote peer ranks that ``rank`` waits on during ``group_cast``."""
        return tuple(sorted(s for s in self._cast_receiver_sources(rank) if s != rank))

    def reduce_notify_ranks(self, rank: int) -> tuple[int, ...]:
        """Return sorted remote peer ranks that ``rank`` writes to during transposed ``group_reduce``."""
        return self.cast_wait_ranks(rank)

    def reduce_wait_ranks(self, rank: int) -> tuple[int, ...]:
        """Return sorted remote peer ranks that ``rank`` waits on during transposed ``group_reduce``."""
        return self.cast_notify_ranks(rank)

    def has_self_target(self, rank: int) -> bool:
        """Return whether ``rank`` sends a non-empty ``group_cast`` split to itself."""
        return rank in self._cast_sender_targets(rank)

    def has_self_source(self, rank: int) -> bool:
        """Return whether ``rank`` receives a non-empty ``group_cast`` split from itself."""
        return rank in self._cast_receiver_sources(rank)
