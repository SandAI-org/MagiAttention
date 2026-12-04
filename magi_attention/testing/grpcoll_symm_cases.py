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

from __future__ import annotations

import datetime
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

__all__ = [
    "LoopbackTcpStoreMixin",
    "SymmCastRouteCase",
    "SymmReduceRouteCase",
    "extract_nccl_comm_ptr",
    "strip_right_padded_output_splits",
    "strip_right_padded_input_splits",
    "generate_symm_cast_route_cases",
    "generate_symm_reduce_route_cases",
]


def extract_nccl_comm_ptr(group: dist.ProcessGroup) -> int:
    """Bind ``ProcessGroupNCCL`` to ``current_device`` via device barrier and return ``_comm_ptr()``."""
    dev = torch.cuda.current_device()
    dist.barrier(group, device_ids=[dev])
    backend = group._get_backend(torch.device("cuda", dev))
    comm_ptr = int(backend._comm_ptr())
    if comm_ptr == 0:
        raise RuntimeError("ProcessGroupNCCL._comm_ptr() returned 0 after barrier")
    return comm_ptr


class LoopbackTcpStoreMixin:
    """Mixin for ``DistTestBase`` subclasses holding a parent ``TCPStore`` listener across worker spawn."""

    file_name: str
    rank: int
    _tcp_master_store: dist.TCPStore | None = None

    @property
    def world_size(self) -> int:
        return 1

    @property
    def backend(self) -> str:
        return "nccl"

    def _spawn_processes(self) -> None:
        # Hold a master TCPStore in the parent process across spawn to avoid ephemeral port TOCTOU races
        # and c10d::FileStore flock EAGAIN on FUSE TMPDIR.
        self._tcp_master_store = dist.TCPStore(
            "127.0.0.1",
            0,
            self.world_size,
            is_master=True,
            wait_for_workers=False,
        )
        Path(self.file_name).write_text(
            str(self._tcp_master_store.port), encoding="utf-8"
        )
        super()._spawn_processes()  # type: ignore[misc]

    def tearDown(self) -> None:
        try:
            super().tearDown()  # type: ignore[misc]
        finally:
            self._tcp_master_store = None

    def _init_loopback_process_group(self) -> None:
        tcp_port = int(Path(self.file_name).read_text(encoding="utf-8").strip())
        client_store = dist.TCPStore(
            "127.0.0.1",
            tcp_port,
            self.world_size,
            is_master=False,
            timeout=datetime.timedelta(minutes=30),
        )
        dist.init_process_group(
            backend=self.backend,
            store=client_store,
            world_size=self.world_size,
            rank=self.rank,
            timeout=datetime.timedelta(minutes=30),
        )
        torch.cuda.set_device(self.rank)

    def init_pg(self) -> None:
        self._init_loopback_process_group()
        self._set_random_seed()  # type: ignore[attr-defined]

    def destroy_pg(self) -> None:
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()

    @property
    def process_group(self) -> dist.ProcessGroup:
        return dist.distributed_c10d._get_default_group()


@dataclass(frozen=True)
class SymmCastRouteCase:
    """Deterministic per-rank routing descriptor for symmetric ``group_cast`` testing across ``ws = 1..8``."""

    name: str
    world_size: int
    input_split_sizes_per_rank: list[list[int]]
    output_split_sizes_per_rank: list[list[int]]
    dst_indices_per_rank: list[list[list[int]]]
    src_index_per_rank: list[list[int]]
    padded_output_seqlen_per_rank: list[int] | None = None


@dataclass(frozen=True)
class SymmReduceRouteCase:
    """Deterministic per-rank routing descriptor for symmetric ``group_reduce`` testing across ``ws = 1..8``."""

    name: str
    world_size: int
    input_split_sizes_per_rank: list[list[int]]
    output_split_sizes_per_rank: list[list[int]]
    dst_index_per_rank: list[list[int]]
    src_indices_per_rank: list[list[list[int]]]
    padded_input_seqlen_per_rank: list[int] | None = None


def strip_right_padded_output_splits(
    output_split_sizes: list[int],
    src_index: list[int],
    world_size: int,
) -> tuple[list[int], list[int]]:
    """Strip trailing ``(0, world_size)`` right-padding entries so unpadded reference impls can run."""
    if len(output_split_sizes) != len(src_index):
        raise ValueError(
            f"Length mismatch: len(output_split_sizes)={len(output_split_sizes)} "
            f"!= len(src_index)={len(src_index)}"
        )
    end = len(output_split_sizes)
    while end > 0 and src_index[end - 1] == world_size:
        if output_split_sizes[end - 1] != 0:
            raise ValueError(
                "Right-padded src_index == world_size requires output_split_size == 0"
            )
        end -= 1
    return list(output_split_sizes[:end]), list(src_index[:end])


def strip_right_padded_input_splits(
    input_split_sizes: list[int],
    dst_index: list[int],
    world_size: int,
) -> tuple[list[int], list[int]]:
    """Strip trailing ``(0, world_size)`` right-padding entries from ``group_reduce`` sender splits."""
    if len(input_split_sizes) != len(dst_index):
        raise ValueError(
            f"Length mismatch: len(input_split_sizes)={len(input_split_sizes)} "
            f"!= len(dst_index)={len(dst_index)}"
        )
    end = len(input_split_sizes)
    while end > 0 and dst_index[end - 1] == world_size:
        if input_split_sizes[end - 1] != 0:
            raise ValueError(
                "Right-padded dst_index == world_size requires input_split_size == 0"
            )
        end -= 1
    return list(input_split_sizes[:end]), list(dst_index[:end])


def _derive_receiver_tables(
    world_size: int,
    input_split_sizes_per_rank: list[list[int]],
    dst_indices_per_rank: list[list[list[int]]],
    rng: random.Random,
) -> tuple[list[list[int]], list[list[int]]]:
    """Derive stable per-receiver ``(output_split_sizes, src_index)`` preserving per-``(src, dst)`` FIFO order."""
    incoming_by_dst_and_src: list[list[list[int]]] = [
        [[] for _ in range(world_size)] for _ in range(world_size)
    ]
    for src_rank in range(world_size):
        in_splits = input_split_sizes_per_rank[src_rank]
        dst_lists = dst_indices_per_rank[src_rank]
        for split_sz, dsts in zip(in_splits, dst_lists):
            if split_sz <= 0:
                continue
            for dst_rank in dsts:
                incoming_by_dst_and_src[dst_rank][src_rank].append(split_sz)

    output_split_sizes_per_rank: list[list[int]] = []
    src_index_per_rank: list[list[int]] = []
    for dst_rank in range(world_size):
        cursors = [0] * world_size
        active_srcs = [
            s for s in range(world_size) if incoming_by_dst_and_src[dst_rank][s]
        ]
        out_splits: list[int] = []
        src_list: list[int] = []
        while active_srcs:
            chosen_src = rng.choice(active_srcs)
            idx = cursors[chosen_src]
            out_splits.append(incoming_by_dst_and_src[dst_rank][chosen_src][idx])
            src_list.append(chosen_src)
            cursors[chosen_src] = idx + 1
            if cursors[chosen_src] >= len(
                incoming_by_dst_and_src[dst_rank][chosen_src]
            ):
                active_srcs.remove(chosen_src)
        output_split_sizes_per_rank.append(out_splits)
        src_index_per_rank.append(src_list)

    return output_split_sizes_per_rank, src_index_per_rank


def generate_symm_cast_route_cases(
    world_size: int,
    base_seed: int = 20260403,
) -> list[SymmCastRouteCase]:
    """Build deterministic ``ws = 1..8`` ``group_cast`` route cases covering empty, coalesced, multicast, and padded splits."""
    if not (1 <= world_size <= 8):
        raise ValueError(f"world_size must be in [1, 8], got {world_size}")

    rng = random.Random(base_seed + 1009 * world_size)
    cases: list[SymmCastRouteCase] = []

    # 1. All-empty splits across all ranks (0-source and 0-dest everywhere).
    cases.append(
        SymmCastRouteCase(
            name=f"ws{world_size}_all_empty",
            world_size=world_size,
            input_split_sizes_per_rank=[[] for _ in range(world_size)],
            output_split_sizes_per_rank=[[] for _ in range(world_size)],
            dst_indices_per_rank=[[] for _ in range(world_size)],
            src_index_per_rank=[[] for _ in range(world_size)],
        )
    )

    # 2. Adjacent same-destination splits with > 64 KiB payload to exercise interval coalescing and multi-chunk TMA.
    coal_in: list[list[int]] = []
    coal_dsts: list[list[list[int]]] = []
    for r in range(world_size):
        nxt = (r + 1) % world_size
        targets_a = sorted({r, nxt})
        coal_in.append([140 + r * 3, 135 + r * 2, 16])
        coal_dsts.append([targets_a, targets_a, [r]])
    coal_out, coal_src = _derive_receiver_tables(
        world_size, coal_in, coal_dsts, random.Random(base_seed + 17 * world_size)
    )
    cases.append(
        SymmCastRouteCase(
            name=f"ws{world_size}_coalesced_multi_chunk",
            world_size=world_size,
            input_split_sizes_per_rank=coal_in,
            output_split_sizes_per_rank=coal_out,
            dst_indices_per_rank=coal_dsts,
            src_index_per_rank=coal_src,
        )
    )

    # 3. Seeded mixed dropped, zero-length, unicast, and multicast splits.
    mix_in: list[list[int]] = []
    mix_dsts: list[list[list[int]]] = []
    all_ranks = list(range(world_size))
    for r in range(world_size):
        num_splits = 4
        r_in: list[int] = []
        r_dsts: list[list[int]] = []
        for s_idx in range(num_splits):
            if s_idx == 0:
                # Multicast including self when possible.
                fanout = min(world_size, rng.randint(1, max(1, min(4, world_size))))
                chosen = sorted(rng.sample(all_ranks, fanout))
                r_in.append(rng.randint(1, 9))
                r_dsts.append(chosen)
            elif s_idx == 1:
                # Dropped split (empty destination list).
                r_in.append(rng.randint(1, 5))
                r_dsts.append([])
            elif s_idx == 2:
                # Zero-token split with non-empty destination list.
                r_in.append(0)
                r_dsts.append([all_ranks[(r + 1) % world_size]])
            else:
                # Unicast or broadcast split.
                chosen = (
                    all_ranks[:]
                    if (r + s_idx) % 2 == 0
                    else [all_ranks[(r + 2) % world_size]]
                )
                r_in.append(rng.randint(2, 11))
                r_dsts.append(chosen)
        mix_in.append(r_in)
        mix_dsts.append(r_dsts)
    mix_out, mix_src = _derive_receiver_tables(world_size, mix_in, mix_dsts, rng)
    cases.append(
        SymmCastRouteCase(
            name=f"ws{world_size}_seeded_mixed_unicast_multicast",
            world_size=world_size,
            input_split_sizes_per_rank=mix_in,
            output_split_sizes_per_rank=mix_out,
            dst_indices_per_rank=mix_dsts,
            src_index_per_rank=mix_src,
        )
    )

    # 4. Asymmetric 0-source rank and 0-dest rank.
    asym_in: list[list[int]] = []
    asym_dsts: list[list[list[int]]] = []
    if world_size == 1:
        asym_in.append([0, 6, 0])
        asym_dsts.append([[0], [], [0]])
    else:
        recv_candidates = list(range(world_size - 1))
        for r in range(world_size):
            if r == 0:
                # 0-source rank: sends 0 tokens, receives from peers.
                asym_in.append([0])
                asym_dsts.append([[1 % world_size]])
            elif r == world_size - 1:
                # Sends to all ranks except world_size - 1 (which is the 0-dest rank).
                asym_in.append([3 + r, 2])
                asym_dsts.append([recv_candidates, [0]])
            else:
                asym_in.append([4, 3])
                asym_dsts.append([[0, r], recv_candidates])
    asym_out, asym_src = _derive_receiver_tables(
        world_size, asym_in, asym_dsts, random.Random(base_seed + 31 * world_size)
    )
    cases.append(
        SymmCastRouteCase(
            name=f"ws{world_size}_asymmetric_zero_sender_zero_receiver",
            world_size=world_size,
            input_split_sizes_per_rank=asym_in,
            output_split_sizes_per_rank=asym_out,
            dst_indices_per_rank=asym_dsts,
            src_index_per_rank=asym_src,
        )
    )

    # 5. Right-padded (0, world_size) output splits with padded max_output_seqlen.
    pad_out: list[list[int]] = []
    pad_src: list[list[int]] = []
    pad_max_seqlen: list[int] = []
    for r in range(world_size):
        pad_len = (r % 3) + 1
        out_r = list(mix_out[r]) + [0] * pad_len
        src_r = list(mix_src[r]) + [world_size] * pad_len
        pad_out.append(out_r)
        pad_src.append(src_r)
        pad_max_seqlen.append(sum(mix_out[r]) + 6 + r)
    cases.append(
        SymmCastRouteCase(
            name=f"ws{world_size}_right_padded_max_output_seqlen",
            world_size=world_size,
            input_split_sizes_per_rank=[list(x) for x in mix_in],
            output_split_sizes_per_rank=pad_out,
            dst_indices_per_rank=[[list(d) for d in dl] for dl in mix_dsts],
            src_index_per_rank=pad_src,
            padded_output_seqlen_per_rank=pad_max_seqlen,
        )
    )

    return cases


def _derive_reduce_sender_tables(
    world_size: int,
    output_split_sizes_per_rank: list[list[int]],
    src_indices_per_rank: list[list[list[int]]],
    rng: random.Random,
) -> tuple[list[list[int]], list[list[int]]]:
    """Derive stable per-sender ``(input_split_sizes, dst_index)`` preserving per-``(src, owner)`` FIFO order."""
    outgoing_by_src_and_dst: list[list[list[int]]] = [
        [[] for _ in range(world_size)] for _ in range(world_size)
    ]
    for owner_rank in range(world_size):
        out_splits = output_split_sizes_per_rank[owner_rank]
        src_lists = src_indices_per_rank[owner_rank]
        for split_sz, srcs in zip(out_splits, src_lists):
            if split_sz <= 0:
                continue
            for src_rank in sorted(set(srcs)):
                outgoing_by_src_and_dst[src_rank][owner_rank].append(split_sz)

    input_split_sizes_per_rank: list[list[int]] = []
    dst_index_per_rank: list[list[int]] = []
    for src_rank in range(world_size):
        cursors = [0] * world_size
        active_dsts = [
            d for d in range(world_size) if outgoing_by_src_and_dst[src_rank][d]
        ]
        in_splits: list[int] = []
        dst_list: list[int] = []
        while active_dsts:
            chosen_dst = rng.choice(active_dsts)
            idx = cursors[chosen_dst]
            in_splits.append(outgoing_by_src_and_dst[src_rank][chosen_dst][idx])
            dst_list.append(chosen_dst)
            cursors[chosen_dst] = idx + 1
            if cursors[chosen_dst] >= len(
                outgoing_by_src_and_dst[src_rank][chosen_dst]
            ):
                active_dsts.remove(chosen_dst)
        input_split_sizes_per_rank.append(in_splits)
        dst_index_per_rank.append(dst_list)

    return input_split_sizes_per_rank, dst_index_per_rank


def generate_symm_reduce_route_cases(
    world_size: int,
    base_seed: int = 20260409,
) -> list[SymmReduceRouteCase]:
    """Build deterministic ``ws = 1..8`` ``group_reduce`` route cases across empty, coalesced, 0-src, and padded splits."""
    if not (1 <= world_size <= 8):
        raise ValueError(f"world_size must be in [1, 8], got {world_size}")

    rng = random.Random(base_seed + 1013 * world_size)
    cases: list[SymmReduceRouteCase] = []

    # 1. All-empty splits across all ranks (0-source and 0-dest everywhere).
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_all_empty",
            world_size=world_size,
            input_split_sizes_per_rank=[[] for _ in range(world_size)],
            output_split_sizes_per_rank=[[] for _ in range(world_size)],
            dst_index_per_rank=[[] for _ in range(world_size)],
            src_indices_per_rank=[[] for _ in range(world_size)],
        )
    )

    # 2. Adjacent same-owner splits with > 64 KiB payload to exercise interval coalescing and multi-chunk SM send.
    coal_out: list[list[int]] = []
    coal_srcs: list[list[list[int]]] = []
    for r in range(world_size):
        prev = (r - 1) % world_size
        srcs_a = sorted({r, prev})
        coal_out.append([140 + r * 3, 135 + r * 2, 16])
        coal_srcs.append([srcs_a, srcs_a, [r]])
    coal_in, coal_dst = _derive_reduce_sender_tables(
        world_size, coal_out, coal_srcs, random.Random(base_seed + 19 * world_size)
    )
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_coalesced_multi_chunk",
            world_size=world_size,
            input_split_sizes_per_rank=coal_in,
            output_split_sizes_per_rank=coal_out,
            dst_index_per_rank=coal_dst,
            src_indices_per_rank=coal_srcs,
        )
    )

    # 3. Seeded mixed uncovered (0-source), zero-length, unicast, and multi-source splits.
    mix_out: list[list[int]] = []
    mix_srcs: list[list[list[int]]] = []
    all_ranks = list(range(world_size))
    for r in range(world_size):
        r_out: list[int] = []
        r_srcs: list[list[int]] = []
        for s_idx in range(4):
            if s_idx == 0:
                fanin = min(world_size, rng.randint(1, max(1, min(4, world_size))))
                chosen = sorted(rng.sample(all_ranks, fanin))
                r_out.append(rng.randint(2, 9))
                r_srcs.append(chosen)
            elif s_idx == 1:
                # Uncovered output split (0 sources, non-zero tokens).
                r_out.append(rng.randint(1, 5))
                r_srcs.append([])
            elif s_idx == 2:
                # Zero-token output split with non-empty source list.
                r_out.append(0)
                r_srcs.append([all_ranks[(r + 1) % world_size]])
            else:
                chosen = (
                    all_ranks[:]
                    if (r + s_idx) % 2 == 0
                    else [all_ranks[(r + 2) % world_size]]
                )
                r_out.append(rng.randint(2, 11))
                r_srcs.append(chosen)
        mix_out.append(r_out)
        mix_srcs.append(r_srcs)
    mix_in, mix_dst = _derive_reduce_sender_tables(world_size, mix_out, mix_srcs, rng)
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_seeded_mixed_unicast_multicast",
            world_size=world_size,
            input_split_sizes_per_rank=mix_in,
            output_split_sizes_per_rank=mix_out,
            dst_index_per_rank=mix_dst,
            src_indices_per_rank=mix_srcs,
        )
    )

    # 4. Asymmetric 0-sender rank and 0-owner (empty reduce_splits) rank.
    asym_out: list[list[int]] = []
    asym_srcs: list[list[list[int]]] = []
    if world_size == 1:
        asym_out.append([0, 6, 0])
        asym_srcs.append([[0], [], [0]])
    else:
        sender_candidates = list(range(1, world_size))
        for r in range(world_size):
            if r == world_size - 1:
                # 0-owner rank: owns 0 output tokens (reduce_splits is empty) while sending to peers.
                asym_out.append([])
                asym_srcs.append([])
            elif r == 0:
                # Rank 0 sends 0 tokens (excluded from sender_candidates) while owning reductions from peers.
                asym_out.append([4, 3])
                asym_srcs.append([sender_candidates, [world_size - 1]])
            else:
                asym_out.append([3 + r, 2])
                asym_srcs.append([sorted({r, world_size - 1}), sender_candidates])
    asym_in, asym_dst = _derive_reduce_sender_tables(
        world_size, asym_out, asym_srcs, random.Random(base_seed + 37 * world_size)
    )
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_asymmetric_zero_sender_zero_owner",
            world_size=world_size,
            input_split_sizes_per_rank=asym_in,
            output_split_sizes_per_rank=asym_out,
            dst_index_per_rank=asym_dst,
            src_indices_per_rank=asym_srcs,
        )
    )

    # 5. Right-padded (0, world_size) input splits with padded max_input_seqlen.
    pad_in: list[list[int]] = []
    pad_dst: list[list[int]] = []
    pad_max_in_seqlen: list[int] = []
    for r in range(world_size):
        pad_len = (r % 3) + 1
        in_r = list(mix_in[r]) + [0] * pad_len
        dst_r = list(mix_dst[r]) + [world_size] * pad_len
        pad_in.append(in_r)
        pad_dst.append(dst_r)
        pad_max_in_seqlen.append(sum(mix_in[r]) + 6 + r)
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_right_padded_max_input_seqlen",
            world_size=world_size,
            input_split_sizes_per_rank=pad_in,
            output_split_sizes_per_rank=[list(x) for x in mix_out],
            dst_index_per_rank=pad_dst,
            src_indices_per_rank=[[list(s) for s in sl] for sl in mix_srcs],
            padded_input_seqlen_per_rank=pad_max_in_seqlen,
        )
    )

    # 6. Heterogeneous split granularity with interleaved owner staging slices:
    # sender 0 sends a single merged 1111-token split to each active owner while the owner
    # splits it into [334 (from {0, 1}), 777 (from {0})], placing sender 1's 334 staging tokens
    # between sender 0's two staging slices on the owner.
    het_in: list[list[int]] = [[] for _ in range(world_size)]
    het_dst: list[list[int]] = [[] for _ in range(world_size)]
    het_out: list[list[int]] = [[] for _ in range(world_size)]
    het_srcs: list[list[list[int]]] = [[] for _ in range(world_size)]
    if world_size == 1:
        het_in[0] = [1111]
        het_dst[0] = [0]
        het_out[0] = [334, 777]
        het_srcs[0] = [[0], [0]]
    else:
        active_owners = [0, 1] if world_size == 2 else [0, 1, 2]
        for owner in active_owners:
            het_out[owner] = [334, 777]
            het_srcs[owner] = [[0, 1], [0]]
            het_in[0].append(1111)
            het_dst[0].append(owner)
            het_in[1].append(334)
            het_dst[1].append(owner)
    cases.append(
        SymmReduceRouteCase(
            name=f"ws{world_size}_heterogeneous_split_granularity",
            world_size=world_size,
            input_split_sizes_per_rank=het_in,
            output_split_sizes_per_rank=het_out,
            dst_index_per_rank=het_dst,
            src_indices_per_rank=het_srcs,
        )
    )

    return cases
