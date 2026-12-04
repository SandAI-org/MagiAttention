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

import importlib
import importlib.util
import struct
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from unittest import TestCase

from magi_attention.comm.primitive.grpcoll._handle import (
    GrpCollHandle,
    GrpCollSymmHandle,
)
from magi_attention.meta.collection.comm_meta import SymmGroupCollectiveArg
from magi_attention.testing import parameterize
from magi_attention.testing.utils import switch_env

SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)
magi_attn_comm_symm: Any = (
    importlib.import_module("magi_attention.magi_attn_comm_symm")
    if SYMM_GRPCOLL_AVAILABLE
    else None
)

ALL_WORLD_SIZES: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]
ALL_LSE_HEADS: list[int] = [1, 2, 3, 4, 7, 64, 128]
ALL_LSE_ELEM_BYTES: list[int] = [4, 8]


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _build_cast_routing_from_sender_splits(
    world_size: int,
    input_split_sizes_per_rank: list[list[int]],
    dst_indices_per_rank: list[list[list[int]]],
    interleave_sources: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Construct valid receiver (output_split_sizes_per_rank, src_index_per_rank)
    matching the per-(src, dst) split stream order of the sender tables.
    """
    per_dst_from_src: list[list[list[int]]] = [
        [[] for _ in range(world_size)] for _ in range(world_size)
    ]
    for src in range(world_size):
        for sz, dsts in zip(input_split_sizes_per_rank[src], dst_indices_per_rank[src]):
            for dst in dsts:
                per_dst_from_src[dst][src].append(sz)

    output_split_sizes_per_rank: list[list[int]] = [[] for _ in range(world_size)]
    src_index_per_rank: list[list[int]] = [[] for _ in range(world_size)]
    for dst in range(world_size):
        if not interleave_sources:
            for src in range(world_size):
                for sz in per_dst_from_src[dst][src]:
                    output_split_sizes_per_rank[dst].append(sz)
                    src_index_per_rank[dst].append(src)
        else:
            cursors = [0] * world_size
            while True:
                progressed = False
                for offset in range(world_size):
                    src = (dst + offset) % world_size
                    if cursors[src] < len(per_dst_from_src[dst][src]):
                        output_split_sizes_per_rank[dst].append(
                            per_dst_from_src[dst][src][cursors[src]]
                        )
                        src_index_per_rank[dst].append(src)
                        cursors[src] += 1
                        progressed = True
                if not progressed:
                    break
    return output_split_sizes_per_rank, src_index_per_rank


def _build_reduce_sender_from_owner_splits(
    world_size: int,
    output_split_sizes_per_rank: list[list[int]],
    src_indices_per_rank: list[list[list[int]]],
    interleave_dests: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Construct valid sender (input_split_sizes_per_rank, dst_index_per_rank)
    matching the per-(src, owner) split stream order of the owner tables.
    """
    per_src_to_dst: list[list[list[int]]] = [
        [[] for _ in range(world_size)] for _ in range(world_size)
    ]
    for owner in range(world_size):
        for sz, srcs in zip(
            output_split_sizes_per_rank[owner], src_indices_per_rank[owner]
        ):
            for src in srcs:
                per_src_to_dst[src][owner].append(sz)

    input_split_sizes_per_rank: list[list[int]] = [[] for _ in range(world_size)]
    dst_index_per_rank: list[list[int]] = [[] for _ in range(world_size)]
    for src in range(world_size):
        if not interleave_dests:
            for dst in range(world_size):
                for sz in per_src_to_dst[src][dst]:
                    input_split_sizes_per_rank[src].append(sz)
                    dst_index_per_rank[src].append(dst)
        else:
            cursors = [0] * world_size
            while True:
                progressed = False
                for offset in range(world_size):
                    dst = (src + offset) % world_size
                    if cursors[dst] < len(per_src_to_dst[src][dst]):
                        input_split_sizes_per_rank[src].append(
                            per_src_to_dst[src][dst][cursors[dst]]
                        )
                        dst_index_per_rank[src].append(dst)
                        cursors[dst] += 1
                        progressed = True
                if not progressed:
                    break
    return input_split_sizes_per_rank, dst_index_per_rank


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmUnit(TestCase):
    """Pure-CPU unit tests for grpcoll_symm POD descriptors, slot layouts,
    TransferPlan compiler, and GrpCollSymmHandle across ws = 1..8.
    """

    def test_descriptor_pod_sizes_alignments_and_bounds(self) -> None:
        self.assertEqual(magi_attn_comm_symm.kChunkTaskBytes, 16)
        self.assertEqual(magi_attn_comm_symm.kChunkTaskAlign, 16)
        self.assertEqual(magi_attn_comm_symm.kReduceSplitDescBytes, 16)
        self.assertEqual(magi_attn_comm_symm.kReduceSplitDescAlign, 16)
        self.assertEqual(magi_attn_comm_symm.kReduceSrcEntryBytes, 16)
        self.assertEqual(magi_attn_comm_symm.kReduceSrcEntryAlign, 16)
        self.assertEqual(magi_attn_comm_symm.kLsaPeerAddrsBytes, 64)
        self.assertEqual(magi_attn_comm_symm.kLsaPeerAddrsAlign, 16)

        self.assertEqual(magi_attn_comm_symm.kMaxDataGroups, 3)
        self.assertEqual(magi_attn_comm_symm.kLseGroupIdx, 3)
        self.assertEqual(magi_attn_comm_symm.kMaxDataOffsetBytes, 64 * (1 << 30))
        self.assertEqual(magi_attn_comm_symm.kMaxLseOffsetBytes, 16 * (1 << 30))
        self.assertEqual(magi_attn_comm_symm.kMaxLseHeads, 128)

    @parameterize("lse_elem_bytes", ALL_LSE_ELEM_BYTES)
    @parameterize("num_heads", ALL_LSE_HEADS)
    def test_lse_first_slot_layouts_and_arbitrary_heads(
        self, lse_elem_bytes: int, num_heads: int
    ) -> None:
        # Odd token count exercises non-16B-multiple LSE sizes (e.g. H=1,3,7 with fp32).
        num_tokens = 13
        cast_layout = magi_attn_comm_symm.CastSlotLayout(
            num_tokens=num_tokens,
            group_tb=[192, 128],
            has_lse=True,
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
        )
        expected_lse_bytes = num_tokens * num_heads * lse_elem_bytes
        expected_g0_off = _align_up(expected_lse_bytes, 256)
        expected_g1_off = _align_up(expected_g0_off + num_tokens * 192, 256)
        expected_slot = _align_up(expected_g1_off + num_tokens * 128, 4096)

        self.assertEqual(cast_layout.lse_offset, 0)
        self.assertEqual(cast_layout.lse_bytes, expected_lse_bytes)
        self.assertEqual(cast_layout.lse_aligned_bytes, expected_g0_off)
        self.assertEqual(cast_layout.group_offset[0], expected_g0_off)
        self.assertEqual(cast_layout.group_offset[1], expected_g1_off)
        self.assertEqual(cast_layout.group_offset[0] % 256, 0)
        self.assertEqual(cast_layout.group_offset[1] % 256, 0)
        self.assertEqual(cast_layout.slot_bytes, expected_slot)
        self.assertEqual(cast_layout.slot_bytes % 4096, 0)

        # Without LSE, data group 0 starts directly at offset 0.
        no_lse_layout = magi_attn_comm_symm.CastSlotLayout(
            num_tokens=num_tokens,
            group_tb=[320],
            has_lse=False,
        )
        self.assertEqual(no_lse_layout.lse_offset, 0)
        self.assertEqual(no_lse_layout.lse_bytes, 0)
        self.assertEqual(no_lse_layout.lse_aligned_bytes, 0)
        self.assertEqual(no_lse_layout.group_offset[0], 0)
        self.assertEqual(no_lse_layout.slot_bytes, _align_up(num_tokens * 320, 4096))

        # ReduceSlotLayout with 3 equal-tb groups and LSE at offset 0.
        red_layout = magi_attn_comm_symm.ReduceSlotLayout(
            staging_tokens=num_tokens,
            group_tb=[256, 256, 256],
            has_lse=True,
            num_heads=num_heads,
            lse_elem_bytes=lse_elem_bytes,
        )
        expected_stride = _align_up(num_tokens * 256, 256)
        self.assertEqual(red_layout.lse_offset, 0)
        self.assertEqual(red_layout.lse_bytes, expected_lse_bytes)
        self.assertEqual(red_layout.group_stride, expected_stride)
        self.assertEqual(red_layout.group_stride % 256, 0)
        self.assertEqual(red_layout.group_stride_units, expected_stride // 16)
        for g in range(3):
            self.assertEqual(
                red_layout.group_offset[g], expected_g0_off + g * expected_stride
            )

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_interval_coalescing_and_64kib_chunk_splitting_cast(self, ws: int) -> None:
        # Each rank sends 3 consecutive splits of [10, 12, 11] tokens (33 tokens * 4096B = 135,168B > 128 KiB)
        # to dst_a = (r + 1) % ws AND a separated split after a gap to dst_b = r.
        # Because receiver orders splits by source rank (non-interleaved), the 3 consecutive splits
        # to dst_a are contiguous in BOTH src and dst and must coalesce into 1 CeSegment (135,168B)
        # and split into 3 ChunkTasks of [65536, 65536, 4096] bytes.
        tb = 4096
        in_splits: list[list[int]] = []
        dst_indices: list[list[list[int]]] = []
        for r in range(ws):
            dst_a = (r + 1) % ws
            # Multicast split 0 and split 1 to all ranks as well as dst_a to verify per-(dst, group) coalescing.
            all_peers = list(range(ws))
            in_splits.append([10, 12, 11, 5, 7])
            dst_indices.append(
                [
                    all_peers,
                    all_peers,
                    [dst_a],
                    [],  # 0-dest gap split breaks src adjacency between split 2 and split 4!
                    [dst_a],
                ]
            )

        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices, interleave_sources=False
        )

        plans = [
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
                input_tb=[tb],
                num_heads=3,
                lse_elem_bytes=4,
            )
            for r in range(ws)
        ]

        for r in range(ws):
            plan = plans[r]
            dst_a = (r + 1) % ws
            # Splits [0, 1, 2] (10+12+11 = 33 tokens) coalesce; split 3 (5 tokens, 0-dest) leaves a gap;
            # split 4 (7 tokens) forms a second segment -> exactly 2 CeSegments for (dst_a, group 0)!
            segs_g0_dst_a = [
                s
                for s in plan.ce_segments
                if s.dst_lsa_rank == dst_a and s.group_idx == 0
            ]
            self.assertEqual(len(segs_g0_dst_a), 2)
            self.assertEqual(segs_g0_dst_a[0].src_byte_off, 0)
            self.assertEqual(segs_g0_dst_a[0].nbytes, 33 * tb)
            self.assertEqual(segs_g0_dst_a[1].src_byte_off, (33 + 5) * tb)
            self.assertEqual(segs_g0_dst_a[1].nbytes, 7 * tb)

            tasks_g0_dst_a = [
                t
                for t in plan.chunk_tasks
                if t.dst_lsa_rank == dst_a and t.group_idx == 0
            ]
            # 33 * 4096 = 135168 -> [65536, 65536, 4096]; 7 * 4096 = 28672 -> [28672].
            self.assertEqual(
                [t.nbytes for t in tasks_g0_dst_a],
                [65536, 65536, 4096, 28672],
            )
            for t in plan.chunk_tasks:
                self.assertGreater(t.nbytes, 0)
                self.assertLessEqual(t.nbytes, 65536)
                self.assertEqual(t.flags, 0)
                if t.group_idx == magi_attn_comm_symm.kLseGroupIdx:
                    self.assertEqual(t.nbytes % 4, 0)
                else:
                    self.assertEqual(t.nbytes % 16, 0)

            # Verify notify/wait symmetry across all ranks.
            for peer in range(ws):
                if peer == r:
                    self.assertEqual(plan.has_self_target, plan.has_self_source)
                else:
                    self.assertEqual(
                        peer in plan.remote_notify_ranks,
                        r in plans[peer].remote_wait_ranks,
                    )

        # Also check that interleaving receiver source splits breaks dst adjacency (no false coalescing) when ws >= 2.
        if ws >= 2:
            out_interleaved, src_interleaved = _build_cast_routing_from_sender_splits(
                ws, in_splits, dst_indices, interleave_sources=True
            )
            plan0_interleaved = magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_interleaved,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_interleaved,
                input_tb=[tb],
            )
            segs_to_1 = [
                s
                for s in plan0_interleaved.ce_segments
                if s.dst_lsa_rank == 1 and s.group_idx == 0
            ]
            # Splits 0 and 1 on dst=1 have other sources interleaved between them, so at least 3 segments!
            self.assertGreaterEqual(len(segs_to_1), 3)

    @parameterize("ws", ALL_WORLD_SIZES)
    @parameterize("lse_elem_bytes", ALL_LSE_ELEM_BYTES)
    @parameterize("num_heads", ALL_LSE_HEADS)
    def test_cast_and_reduce_byte_simulation_all_ws_and_lse_heads(
        self, ws: int, lse_elem_bytes: int, num_heads: int
    ) -> None:
        # Test MLA unequal cast groups [192, 128] + LSE across all ws=1..8, fp32/fp64 LSE, H in {1,2,3,4,7,64,128}.
        cast_group_tb = [192, 128]
        in_splits: list[list[int]] = []
        dst_indices: list[list[list[int]]] = []
        for r in range(ws):
            targets_0 = sorted({r, (r + 1) % ws})
            targets_1 = sorted({(r + k) % ws for k in range(min(ws, 3))})
            in_splits.append([3, 0, 2, 1])
            dst_indices.append([targets_0, [r], targets_1, []])

        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices, interleave_sources=True
        )
        # Append right-padded (0, ws) entries on receiver to test padded cast splits.
        padded_out_splits = [s + [0, 0] for s in out_splits]
        padded_src_index = [idx + [ws, ws] for idx in src_index]

        cast_plans = [
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=padded_out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=padded_src_index,
                input_tb=cast_group_tb,
                num_heads=num_heads,
                lse_elem_bytes=lse_elem_bytes,
            )
            for r in range(ws)
        ]

        max_slot = cast_plans[0].max_slot_bytes
        for r in range(ws):
            self.assertEqual(cast_plans[r].max_slot_bytes, max_slot)
            self.assertEqual(max_slot % 4096, 0)

        # Simulate byte transfers on CPU via BOTH CeSegments and ChunkTasks and compare byte-for-byte!
        lse_row_bytes = num_heads * lse_elem_bytes
        src_g0 = [
            bytes(
                ((r * 37 + b) & 0xFF) for b in range(cast_plans[r].in_num_tokens * 192)
            )
            for r in range(ws)
        ]
        src_g1 = [
            bytes(
                ((r * 73 + b) & 0xFF) for b in range(cast_plans[r].in_num_tokens * 128)
            )
            for r in range(ws)
        ]
        src_lse = [
            bytes(
                ((r * 19 + b) & 0xFF)
                for b in range(cast_plans[r].in_num_tokens * lse_row_bytes)
            )
            for r in range(ws)
        ]

        slots_ce = [bytearray(max_slot) for _ in range(ws)]
        slots_tasks = [bytearray(max_slot) for _ in range(ws)]
        for r in range(ws):
            srcs = {0: src_g0[r], 1: src_g1[r], 3: src_lse[r]}
            for seg in cast_plans[r].ce_segments:
                payload = srcs[seg.group_idx][
                    seg.src_byte_off : seg.src_byte_off + seg.nbytes
                ]
                slots_ce[seg.dst_lsa_rank][
                    seg.dst_byte_off : seg.dst_byte_off + seg.nbytes
                ] = payload
            for task in cast_plans[r].chunk_tasks:
                s_off = task.src_byte_offset()
                d_off = task.dst_byte_offset()
                payload = srcs[task.group_idx][s_off : s_off + task.nbytes]
                slots_tasks[task.dst_lsa_rank][d_off : d_off + task.nbytes] = payload

        for r in range(ws):
            self.assertEqual(slots_ce[r], slots_tasks[r])

        # Now test symmetric group_reduce with UNSORTED src_indices, 0-source split, right-padded dst_index == ws,
        # 2 equal groups [128, 128], and LSE with arbitrary H and fp32/fp64!
        red_out_splits: list[list[int]] = []
        red_src_indices: list[list[list[int]]] = []
        for r in range(ws):
            # Reverse order sources to verify strictly ascending src_rank sorting in ReduceSrcEntry!
            srcs_split0 = list(reversed(sorted({r, (r + 1) % ws, (r + 2) % ws})))
            srcs_split2 = list(reversed(sorted({(r + ws - 1) % ws})))
            red_out_splits.append([3, 2, 1])
            red_src_indices.append([srcs_split0, [], srcs_split2])

        red_in_splits, red_dst_index = _build_reduce_sender_from_owner_splits(
            ws, red_out_splits, red_src_indices, interleave_dests=True
        )
        # Right-pad dst_index with world_size and input_split_sizes with 0 for padded dynamic splits.
        padded_red_in_splits = [s + [0, 0] for s in red_in_splits]
        padded_red_dst_index = [d + [ws, ws] for d in red_dst_index]

        # Record each sender's per-destination (src_tok_off, num_tokens) stream for independent LSE verification.
        sender_splits_to_owner: list[list[list[tuple[int, int]]]] = [
            [[] for _ in range(ws)] for _ in range(ws)
        ]
        for s_rank in range(ws):
            tok_cursor = 0
            for sz, dst in zip(
                padded_red_in_splits[s_rank], padded_red_dst_index[s_rank]
            ):
                if dst == ws:
                    continue
                if sz > 0:
                    sender_splits_to_owner[s_rank][dst].append((tok_cursor, sz))
                tok_cursor += sz

        red_tb = [128, 128]
        red_plans = [
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=padded_red_in_splits,
                output_split_sizes_per_rank=red_out_splits,
                dst_index_per_rank=padded_red_dst_index,
                src_indices_per_rank=red_src_indices,
                input_tb=red_tb,
                num_heads=num_heads,
                lse_elem_bytes=lse_elem_bytes,
            )
            for r in range(ws)
        ]

        red_max_slot = red_plans[0].max_slot_bytes
        red_slots_ce = [bytearray(red_max_slot) for _ in range(ws)]
        red_slots_tasks = [bytearray(red_max_slot) for _ in range(ws)]

        # Fill each sender split with deterministic identifiable bytes.
        red_src_g0: list[bytes] = []
        red_src_g1: list[bytes] = []
        red_src_lse: list[bytes] = []
        for r in range(ws):
            n_in = red_plans[r].in_num_tokens
            red_src_g0.append(
                b"".join(
                    struct.pack("<I", (r << 20) | (tok << 4) | 0) * (128 // 4)
                    for tok in range(n_in)
                )
            )
            red_src_g1.append(
                b"".join(
                    struct.pack("<I", (r << 20) | (tok << 4) | 1) * (128 // 4)
                    for tok in range(n_in)
                )
            )
            red_src_lse.append(
                b"".join(
                    bytes(
                        [((r * 31 + tok * 7 + b) & 0xFF) for b in range(lse_row_bytes)]
                    )
                    for tok in range(n_in)
                )
            )

        for r in range(ws):
            plan = red_plans[r]
            self.assertEqual(plan.max_slot_bytes, red_max_slot)
            self.assertTrue(plan.can_use_ce)
            self.assertEqual(len(plan.reduce_splits), 3)
            # Split 1 has num_tokens=2 and 0 sources!
            self.assertEqual(plan.reduce_splits[1].out_token_off, 3)
            self.assertEqual(plan.reduce_splits[1].num_tokens, 2)
            self.assertEqual(plan.reduce_splits[1].num_srcs, 0)

            # Verify strictly ascending src_rank order per split and independent lse_staging_off4 cursor.
            expected_staging_tok_cursor = 0
            for sp in plan.reduce_splits:
                entries = plan.reduce_src_entries[
                    sp.src_entry_off : sp.src_entry_off + sp.num_srcs
                ]
                src_ranks = [e.src_rank for e in entries]
                self.assertEqual(src_ranks, sorted(set(src_ranks)))
                for e in entries:
                    expected_lse_byte_off = expected_staging_tok_cursor * lse_row_bytes
                    self.assertEqual(e.lse_staging_off4, expected_lse_byte_off // 4)
                    self.assertEqual(e.lse_byte_offset(), expected_lse_byte_off)
                    expected_staging_tok_cursor += sp.num_tokens

            srcs = {0: red_src_g0[r], 1: red_src_g1[r], 3: red_src_lse[r]}
            for seg in plan.ce_segments:
                red_slots_ce[seg.dst_lsa_rank][
                    seg.dst_byte_off : seg.dst_byte_off + seg.nbytes
                ] = srcs[seg.group_idx][
                    seg.src_byte_off : seg.src_byte_off + seg.nbytes
                ]
            for task in plan.chunk_tasks:
                s_off = task.src_byte_offset()
                d_off = task.dst_byte_offset()
                red_slots_tasks[task.dst_lsa_rank][d_off : d_off + task.nbytes] = srcs[
                    task.group_idx
                ][s_off : s_off + task.nbytes]

        # Verify CeSegments and ChunkTasks produced identical owner slots AND every ReduceSrcEntry
        # points to the exact staged data and LSE bytes pushed by its sender rank.
        for owner in range(ws):
            self.assertEqual(red_slots_ce[owner], red_slots_tasks[owner])
            plan = red_plans[owner]
            recv_cursor_from_src = [0] * ws
            for sp in plan.reduce_splits:
                entries = plan.reduce_src_entries[
                    sp.src_entry_off : sp.src_entry_off + sp.num_srcs
                ]
                for e in entries:
                    g0_off = e.group_byte_offset(0)
                    g1_off = e.group_byte_offset(1)
                    tag0 = struct.unpack_from("<I", red_slots_ce[owner], g0_off)[0]
                    tag1 = struct.unpack_from("<I", red_slots_ce[owner], g1_off)[0]
                    self.assertEqual(tag0 >> 20, e.src_rank)
                    self.assertEqual(tag0 & 0xF, 0)
                    self.assertEqual(tag1 >> 20, e.src_rank)
                    self.assertEqual(tag1 & 0xF, 1)

                    src_idx = recv_cursor_from_src[e.src_rank]
                    recv_cursor_from_src[e.src_rank] += 1
                    src_tok_off, src_tok_cnt = sender_splits_to_owner[e.src_rank][
                        owner
                    ][src_idx]
                    self.assertEqual(src_tok_cnt, sp.num_tokens)
                    lse_off = e.lse_byte_offset()
                    lse_span = sp.num_tokens * lse_row_bytes
                    expected_lse_slice = red_src_lse[e.src_rank][
                        src_tok_off * lse_row_bytes : src_tok_off * lse_row_bytes
                        + lse_span
                    ]
                    self.assertEqual(
                        bytes(red_slots_ce[owner][lse_off : lse_off + lse_span]),
                        expected_lse_slice,
                    )

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_mla_fused_320_cast_and_unequal_reduce_rejection(self, ws: int) -> None:
        in_splits = [[4] for _ in range(ws)]
        dst_indices = [[[(r + 1) % ws]] for r in range(ws)]
        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices
        )

        # Fused 320B MLA group in cast succeeds.
        fused_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_indices_per_rank=dst_indices,
            src_index_per_rank=src_index,
            input_tb=[320],
        )
        self.assertGreater(fused_plan.plan_id, 0)
        self.assertEqual(fused_plan.local_cast_layout.group_tb[0], 320)
        self.assertEqual(fused_plan.local_cast_layout.group_bytes[0], 4 * 320)

        # Unequal [192, 128] in cast succeeds.
        unequal_cast_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_indices_per_rank=dst_indices,
            src_index_per_rank=src_index,
            input_tb=[192, 128],
        )
        self.assertGreater(unequal_cast_plan.plan_id, fused_plan.plan_id)
        self.assertEqual(unequal_cast_plan.local_cast_layout.group_tb[0], 192)
        self.assertEqual(unequal_cast_plan.local_cast_layout.group_tb[1], 128)

        # Unequal [192, 128] in ReduceSlotLayout and compile_group_reduce_plan MUST be rejected!
        with self.assertRaisesRegex(RuntimeError, "identical"):
            magi_attn_comm_symm.ReduceSlotLayout(
                staging_tokens=4,
                group_tb=[192, 128],
            )

        red_in, red_dst = _build_reduce_sender_from_owner_splits(
            ws, in_splits, dst_indices
        )
        with self.assertRaisesRegex(RuntimeError, "identical"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=red_in,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=red_dst,
                src_indices_per_rank=dst_indices,
                input_tb=[192, 128],
            )

    def test_per_dtype_tb_alignment_and_mixed_precision_reduce(self) -> None:
        in_splits = [[40], [40]]
        dst_index = [[1], [0]]
        out_splits = [[40], [40]]
        src_indices = [[[1]], [[0]]]

        # Every dtype stage (input, comm, output) must satisfy tb % 16 == 0 independently;
        # e.g. H=1, D=4 with fp32 input/output (16B) and bf16 comm (8B) must be rejected.
        with self.assertRaisesRegex(RuntimeError, "comm_tb"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_index_per_rank=dst_index,
                src_indices_per_rank=src_indices,
                input_tb=[16],
                comm_tb=[8],
                output_tb=[16],
            )

        with self.assertRaisesRegex(RuntimeError, "input_tb"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_index_per_rank=dst_index,
                src_indices_per_rank=src_indices,
                input_tb=[8],
                comm_tb=[16],
                output_tb=[16],
            )

        with self.assertRaisesRegex(RuntimeError, "output_tb"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_index_per_rank=dst_index,
                src_indices_per_rank=src_indices,
                input_tb=[16],
                comm_tb=[16],
                output_tb=[24],
            )

        # Valid fp32 -> bf16 reduce with multi-chunk (> 64 KiB) split:
        # 40 tokens * comm_tb=2048 = 81920 dst bytes ([65536, 16384]), src bytes = 163840 ([131072, 32768]).
        plan_fp32_to_bf16 = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=2,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_index,
            src_indices_per_rank=src_indices,
            input_tb=[4096],
            comm_tb=[2048],
            output_tb=[4096],
        )
        self.assertFalse(plan_fp32_to_bf16.can_use_ce)
        self.assertEqual(len(plan_fp32_to_bf16.ce_segments), 0)
        self.assertEqual(len(plan_fp32_to_bf16.chunk_tasks), 2)
        t0, t1 = plan_fp32_to_bf16.chunk_tasks
        self.assertEqual(t0.nbytes, 65536)
        self.assertEqual(t0.src_byte_offset(), 0)
        self.assertEqual(t0.dst_byte_offset(), 0)
        self.assertEqual(t1.nbytes, 81920 - 65536)
        self.assertEqual(t1.src_byte_offset(), 131072)
        self.assertEqual(t1.dst_byte_offset(), 65536)

        # Equal-byte-width cross-dtype conversion (e.g. bf16 <-> fp16, both 2048B/token) must disable
        # raw Copy Engine segments when requires_dtype_cast=True while keeping SM ChunkTasks intact.
        plan_bf16_to_fp16 = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=2,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_index,
            src_indices_per_rank=src_indices,
            input_tb=[2048],
            comm_tb=[2048],
            output_tb=[2048],
            num_heads=4,
            lse_elem_bytes=4,
            requires_dtype_cast=True,
        )
        self.assertFalse(plan_bf16_to_fp16.can_use_ce)
        self.assertEqual(len(plan_bf16_to_fp16.ce_segments), 0)
        data_tasks = [t for t in plan_bf16_to_fp16.chunk_tasks if t.group_idx == 0]
        lse_tasks = [
            t
            for t in plan_bf16_to_fp16.chunk_tasks
            if t.group_idx == magi_attn_comm_symm.kLseGroupIdx
        ]
        self.assertEqual([t.nbytes for t in data_tasks], [65536, 81920 - 65536])
        self.assertEqual([t.nbytes for t in lse_tasks], [40 * 4 * 4])

        # Without requires_dtype_cast, identical byte widths enable Copy Engine segments.
        plan_same_dtype = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=2,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_index,
            src_indices_per_rank=src_indices,
            input_tb=[2048],
            comm_tb=[2048],
            output_tb=[2048],
            requires_dtype_cast=False,
        )
        self.assertTrue(plan_same_dtype.can_use_ce)
        self.assertEqual(len(plan_same_dtype.ce_segments), 1)

        # Cast rejects dtype conversion (input_tb != comm_tb).
        with self.assertRaisesRegex(RuntimeError, "group_cast"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[4], [4]],
                output_split_sizes_per_rank=[[4], [4]],
                dst_indices_per_rank=[[[1]], [[0]]],
                src_index_per_rank=[[1], [0]],
                input_tb=[32],
                comm_tb=[16],
                output_tb=[32],
            )

    def test_overflow_rejection_64gib_data_and_16gib_lse(self) -> None:
        # 1. Data > 64 GiB rejection in CastSlotLayout, ReduceSlotLayout, and plan compilers.
        tb_large = 1 << 20  # 1 MiB per token (multiple of 16B)
        exact_64gib_tokens = (
            64 * (1 << 30)
        ) // tb_large  # 65,536 tokens -> exactly 64 GiB

        exact_cast = magi_attn_comm_symm.CastSlotLayout(
            num_tokens=exact_64gib_tokens,
            group_tb=[tb_large],
        )
        self.assertEqual(exact_cast.slot_bytes, 64 * (1 << 30))

        with self.assertRaisesRegex(RuntimeError, "64 GiB"):
            magi_attn_comm_symm.CastSlotLayout(
                num_tokens=exact_64gib_tokens + 1,
                group_tb=[tb_large],
            )

        with self.assertRaisesRegex(RuntimeError, "64 GiB"):
            magi_attn_comm_symm.ReduceSlotLayout(
                staging_tokens=exact_64gib_tokens + 1,
                group_tb=[tb_large],
            )

        # Plan compiler rejects > 64 GiB input tensor even when 0 tokens are sent to peers!
        with self.assertRaisesRegex(RuntimeError, "64 GiB"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=1,
                input_split_sizes_per_rank=[[exact_64gib_tokens + 1]],
                output_split_sizes_per_rank=[[]],
                dst_indices_per_rank=[[[]]],
                src_index_per_rank=[[]],
                input_tb=[tb_large],
            )

        # Plan compiler rejects > 64 GiB multi-group slot accumulation (two 33 GiB groups = 66 GiB > 64 GiB).
        tokens_33gib = (33 * (1 << 30)) // tb_large
        with self.assertRaisesRegex(RuntimeError, "64 GiB"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[tokens_33gib], []],
                output_split_sizes_per_rank=[[], [tokens_33gib]],
                dst_indices_per_rank=[[[1]], []],
                src_index_per_rank=[[], [0]],
                input_tb=[tb_large, tb_large],
            )

        # 2. LSE > 16 GiB rejection (H=128, fp64 -> 1024 B/token -> 16,777,216 tokens = 16 GiB).
        lse_row_bytes = 128 * 8  # 1024 B
        exact_16gib_lse_tokens = (16 * (1 << 30)) // lse_row_bytes  # 16,777,216 tokens
        # With data tb=16B, data takes only 256 MiB << 64 GiB, isolating the 16 GiB LSE bound!
        exact_lse_layout = magi_attn_comm_symm.CastSlotLayout(
            num_tokens=exact_16gib_lse_tokens,
            group_tb=[16],
            has_lse=True,
            num_heads=128,
            lse_elem_bytes=8,
        )
        self.assertEqual(exact_lse_layout.lse_bytes, 16 * (1 << 30))

        with self.assertRaisesRegex(RuntimeError, "16 GiB"):
            magi_attn_comm_symm.CastSlotLayout(
                num_tokens=exact_16gib_lse_tokens + 1,
                group_tb=[16],
                has_lse=True,
                num_heads=128,
                lse_elem_bytes=8,
            )

        with self.assertRaisesRegex(RuntimeError, "16 GiB"):
            magi_attn_comm_symm.ReduceSlotLayout(
                staging_tokens=exact_16gib_lse_tokens + 1,
                group_tb=[16],
                has_lse=True,
                num_heads=128,
                lse_elem_bytes=8,
            )

        with self.assertRaisesRegex(RuntimeError, "16 GiB"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=1,
                input_split_sizes_per_rank=[[exact_16gib_lse_tokens + 1]],
                output_split_sizes_per_rank=[[exact_16gib_lse_tokens + 1]],
                dst_index_per_rank=[[0]],
                src_indices_per_rank=[[[0]]],
                input_tb=[16],
                num_heads=128,
                lse_elem_bytes=8,
            )

        with self.assertRaisesRegex(RuntimeError, "16 GiB"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=1,
                input_split_sizes_per_rank=[[exact_16gib_lse_tokens + 1]],
                output_split_sizes_per_rank=[[]],
                dst_indices_per_rank=[[[]]],
                src_index_per_rank=[[]],
                input_tb=[16],
                num_heads=128,
                lse_elem_bytes=8,
            )

    def test_invalid_inputs_and_padding_validation(self) -> None:
        # Invalid world_size (0 and 9)
        for bad_ws in (0, 9):
            with self.assertRaisesRegex(RuntimeError, "world_size"):
                magi_attn_comm_symm.compile_group_cast_plan(
                    rank=0,
                    world_size=bad_ws,
                    input_split_sizes_per_rank=[],
                    output_split_sizes_per_rank=[],
                    dst_indices_per_rank=[],
                    src_index_per_rank=[],
                    input_tb=[16],
                )

        # Invalid LSE parameters (H=0, H=129, lse_elem_bytes=2)
        for bad_h, bad_eb in ((0, 4), (129, 4), (4, 2), (4, 0)):
            with self.assertRaises(RuntimeError):
                magi_attn_comm_symm.CastSlotLayout(
                    num_tokens=4,
                    group_tb=[16],
                    has_lse=(bad_eb != 0),
                    num_heads=bad_h,
                    lse_elem_bytes=bad_eb,
                )

        # Right-padded dst_index == ws with NON-ZERO split size must fail!
        with self.assertRaisesRegex(RuntimeError, "Right-padded dst_index"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[2], []],
                output_split_sizes_per_rank=[[], []],
                dst_index_per_rank=[[2], []],
                src_indices_per_rank=[[], []],
                input_tb=[16],
            )

        # Non-tail dst_index == ws followed by valid dst_index must fail!
        with self.assertRaisesRegex(RuntimeError, "right tail"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[0, 2], []],
                output_split_sizes_per_rank=[[], [2]],
                dst_index_per_rank=[[2, 1], []],
                src_indices_per_rank=[[], [[0]]],
                input_tb=[16],
            )

        # Duplicate rank in dst_indices or src_indices must fail!
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[2], []],
                output_split_sizes_per_rank=[[], [2, 2]],
                dst_indices_per_rank=[[[1, 1]], []],
                src_index_per_rank=[[], [0, 0]],
                input_tb=[16],
            )

        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[2], [2]],
                output_split_sizes_per_rank=[[2], []],
                dst_index_per_rank=[[0], [0]],
                src_indices_per_rank=[[[0, 0]], []],
                input_tb=[16],
            )

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_grpcoll_symm_handle(self, ws: int) -> None:
        in_splits = [[r + 1] for r in range(ws)]
        dst_indices = [[[(r + 1) % ws]] for r in range(ws)]
        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices
        )
        handle = GrpCollSymmHandle(
            num_tokens=in_splits[0][0],
            num_recv_tokens=sum(out_splits[0]),
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_indices_per_rank=dst_indices,
            src_index_per_rank=src_index,
        )
        self.assertIsInstance(handle, GrpCollHandle)
        self.assertEqual(handle.world_size, ws)
        self.assertEqual(handle.num_tokens, 1)
        self.assertEqual(handle.num_recv_tokens, sum(out_splits[0]))

        # Mutating caller lists after construction must not affect the handle or its snapshot.
        orig_dst_rank0 = [list(d) for d in handle.dst_indices_per_rank[0]]
        dst_indices[0][0].clear()
        self.assertEqual(handle.dst_indices_per_rank[0], orig_dst_rank0)
        self.assertTrue(
            handle.matches_local_cast_route(
                rank=0,
                world_size=ws,
                num_tokens=1,
                in_splits=in_splits[0],
                out_splits=out_splits[0],
                dst_indices=orig_dst_rank0,
                src_index=src_index[0],
            )
        )

        # Transposed group_reduce route matching, including right-padded (0, ws) sender entries.
        red_in, red_out, red_dst, red_srcs = handle.snapshot_reduce_routing_tables()
        self.assertEqual(red_in, out_splits)
        self.assertEqual(red_out, in_splits)
        self.assertEqual(red_dst, src_index)
        self.assertEqual(red_srcs[0], orig_dst_rank0)
        self.assertTrue(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=out_splits[0],
                out_splits=in_splits[0],
                dst_index=src_index[0],
                src_indices=orig_dst_rank0,
            )
        )
        self.assertTrue(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=list(out_splits[0]) + [0, 0],
                out_splits=in_splits[0],
                dst_index=list(src_index[0]) + [ws, ws],
                src_indices=orig_dst_rank0,
            )
        )
        # Non-zero right-padded split or non-tail ws entry must fail matches_local_reduce_route.
        self.assertFalse(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=list(out_splits[0]) + [2],
                out_splits=in_splits[0],
                dst_index=list(src_index[0]) + [ws],
                src_indices=orig_dst_rank0,
            )
        )
        self.assertFalse(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=[0] + list(out_splits[0]),
                out_splits=in_splits[0],
                dst_index=[ws] + list(src_index[0]),
                src_indices=orig_dst_rank0,
            )
        )

        # Mutating handle public lists in place must preserve snapshot_cast_routing_tables()
        # and cause both matches_local_cast_route() and matches_local_reduce_route() to return False.
        handle.dst_indices_per_rank[0][0].clear()
        self.assertEqual(handle.snapshot_cast_routing_tables()[2][0], orig_dst_rank0)
        self.assertEqual(handle.snapshot_reduce_routing_tables()[3][0], orig_dst_rank0)
        self.assertFalse(
            handle.matches_local_cast_route(
                rank=0,
                world_size=ws,
                num_tokens=1,
                in_splits=in_splits[0],
                out_splits=out_splits[0],
                dst_indices=orig_dst_rank0,
                src_index=src_index[0],
            )
        )
        self.assertFalse(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=out_splits[0],
                out_splits=in_splits[0],
                dst_index=src_index[0],
                src_indices=orig_dst_rank0,
            )
        )
        handle.dst_indices_per_rank.clear()
        self.assertEqual(handle.world_size, ws)
        self.assertFalse(
            handle.matches_local_cast_route(
                rank=0,
                world_size=ws,
                num_tokens=1,
                in_splits=in_splits[0],
                out_splits=out_splits[0],
                dst_indices=orig_dst_rank0,
                src_index=src_index[0],
            )
        )
        self.assertFalse(
            handle.matches_local_reduce_route(
                rank=0,
                world_size=ws,
                out_tokens=1,
                in_splits=out_splits[0],
                out_splits=in_splits[0],
                dst_index=src_index[0],
                src_indices=orig_dst_rank0,
            )
        )

        with self.assertRaises(ValueError):
            GrpCollSymmHandle(
                num_tokens=-1,
                num_recv_tokens=0,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
            )
        with self.assertRaises(ValueError):
            GrpCollSymmHandle(
                num_tokens=0,
                num_recv_tokens=0,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=[],
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
            )

    def test_symm_group_collective_arg_split_alignment_token_counts(self) -> None:
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_HIERARCHICAL_COMM": "0",
            }
        ):
            arg = SymmGroupCollectiveArg(
                input_split_size_list=[8, 4],
                output_split_size_list=[8, 4],
                dst_indices_list=[[0], []],
                src_index_list=[0, 0],
                rank=0,
                world_size=1,
                group=None,
                split_alignment=4,
            )
        self.assertEqual(arg.symm_handle.num_tokens, 12)
        self.assertEqual(arg.symm_handle.num_recv_tokens, 12)
        self.assertEqual(arg.to_group_cast_args()["input_split_sizes"], [2, 1])
        self.assertEqual(arg.to_group_cast_args()["output_split_sizes"], [2, 1])
        self.assertEqual(arg.to_group_cast_args()["split_alignment"], 4)
        self.assertEqual(arg.group_cast_comm_tokens, 12)
        self.assertEqual(arg.group_reduce_comm_tokens, 12)

        arg.compute_send_recv_token_counts(reduce_op="sum")
        self.assertEqual(arg.group_cast_comm_tokens, 20)
        self.assertEqual(arg.group_reduce_comm_tokens, 20)

        arg.compute_send_recv_token_counts(reduce_op="max")
        self.assertEqual(arg.group_cast_comm_tokens, 12)
        self.assertEqual(arg.group_reduce_comm_tokens, 12)

    @parameterize("ws", [2, 3, 4, 5, 6, 7, 8])
    def test_heterogeneous_split_granularity_cast_and_reduce(self, ws: int) -> None:
        # Mirrors DynamicAttnSolver multi-rank scanline: rank 0 holds 1111 tokens split into
        # [334 -> {dst_a, dst_b}, 777 -> {dst_a}] while receiver dst_a merges them into a single
        # 1111-token output split from src=0.
        dst_a = 0
        dst_b = 1

        in_splits: list[list[int]] = [[] for _ in range(ws)]
        dst_indices: list[list[list[int]]] = [[] for _ in range(ws)]
        in_splits[0] = [334, 777]
        dst_indices[0] = [[dst_a, dst_b], [dst_a]]

        out_splits: list[list[int]] = [[] for _ in range(ws)]
        src_index: list[list[int]] = [[] for _ in range(ws)]
        out_splits[dst_a].append(1111)
        src_index[dst_a].append(0)
        out_splits[dst_b].append(334)
        src_index[dst_b].append(0)

        tb = 128
        lse_heads = 3
        lse_elem_bytes = 4
        lse_row_bytes = lse_heads * lse_elem_bytes

        cast_plans = [
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
                input_tb=[tb],
                num_heads=lse_heads,
                lse_elem_bytes=lse_elem_bytes,
            )
            for r in range(ws)
        ]

        # On rank 0 -> dst_a, [334, 777] are contiguous on both sender and receiver, so they
        # coalesce into a single 1111-token CeSegment.
        segs_to_a = [
            s
            for s in cast_plans[0].ce_segments
            if s.dst_lsa_rank == dst_a and s.group_idx == 0
        ]
        self.assertEqual(len(segs_to_a), 1)
        self.assertEqual(segs_to_a[0].src_byte_off, 0)
        self.assertEqual(segs_to_a[0].nbytes, 1111 * tb)

        # Now compile the transposed group_reduce plan: dst_a sends ONE 1111-token split to owner 0,
        # while owner 0 stages split 0 (334 tokens from {dst_a, dst_b}) and split 1 (777 tokens from {dst_a}).
        # When dst_b != dst_a, dst_b's 334 staging tokens sit between dst_a's two staging slices on owner 0,
        # requiring two non-contiguous transfers from dst_a's single input split!
        red_plans = [
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=out_splits,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=src_index,
                src_indices_per_rank=dst_indices,
                input_tb=[tb],
                num_heads=lse_heads,
                lse_elem_bytes=lse_elem_bytes,
            )
            for r in range(ws)
        ]

        red_segs_from_a = [
            s
            for s in red_plans[dst_a].ce_segments
            if s.dst_lsa_rank == 0 and s.group_idx == 0
        ]
        self.assertEqual(len(red_segs_from_a), 2)
        self.assertEqual([s.nbytes for s in red_segs_from_a], [334 * tb, 777 * tb])

        red_max_slot = red_plans[0].max_slot_bytes
        slots_ce = [bytearray(red_max_slot) for _ in range(ws)]
        slots_tasks = [bytearray(red_max_slot) for _ in range(ws)]
        src_data = [
            b"".join(
                struct.pack("<I", (r << 20) | tok) * (tb // 4)
                for tok in range(red_plans[r].in_num_tokens)
            )
            for r in range(ws)
        ]
        src_lse = [
            b"".join(
                bytes([((r * 29 + tok * 11 + b) & 0xFF) for b in range(lse_row_bytes)])
                for tok in range(red_plans[r].in_num_tokens)
            )
            for r in range(ws)
        ]

        for r in range(ws):
            srcs = {0: src_data[r], 3: src_lse[r]}
            for seg in red_plans[r].ce_segments:
                slots_ce[seg.dst_lsa_rank][
                    seg.dst_byte_off : seg.dst_byte_off + seg.nbytes
                ] = srcs[seg.group_idx][
                    seg.src_byte_off : seg.src_byte_off + seg.nbytes
                ]
            for task in red_plans[r].chunk_tasks:
                s_off = task.src_byte_offset()
                d_off = task.dst_byte_offset()
                slots_tasks[task.dst_lsa_rank][d_off : d_off + task.nbytes] = srcs[
                    task.group_idx
                ][s_off : s_off + task.nbytes]

        self.assertEqual(slots_ce[0], slots_tasks[0])
        owner_plan = red_plans[0]
        self.assertEqual(len(owner_plan.reduce_splits), 2)

        # Verify split 0 (tokens 0..334) and split 1 (tokens 334..1111) staged exact sender payloads.
        expected_tok_cursor = {dst_a: 0, dst_b: 0}
        for sp in owner_plan.reduce_splits:
            entries = owner_plan.reduce_src_entries[
                sp.src_entry_off : sp.src_entry_off + sp.num_srcs
            ]
            for e in entries:
                tok_base = expected_tok_cursor[e.src_rank]
                expected_tok_cursor[e.src_rank] += sp.num_tokens
                data_off = e.group_byte_offset(0)
                first_tag = struct.unpack_from("<I", slots_ce[0], data_off)[0]
                last_tag = struct.unpack_from(
                    "<I", slots_ce[0], data_off + (sp.num_tokens - 1) * tb
                )[0]
                self.assertEqual(first_tag, (e.src_rank << 20) | tok_base)
                self.assertEqual(
                    last_tag, (e.src_rank << 20) | (tok_base + sp.num_tokens - 1)
                )
                lse_off = e.lse_byte_offset()
                lse_span = sp.num_tokens * lse_row_bytes
                self.assertEqual(
                    bytes(slots_ce[0][lse_off : lse_off + lse_span]),
                    src_lse[e.src_rank][
                        tok_base * lse_row_bytes : tok_base * lse_row_bytes + lse_span
                    ],
                )

        # Mismatched total token sum must still fail fast!
        bad_out = [list(s) for s in out_splits]
        bad_out[dst_a] = [1110]
        with self.assertRaisesRegex(RuntimeError, "Mismatched total token count"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=bad_out,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
                input_tb=[tb],
            )


ALL_OVERLAP_DEGREES: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]


@dataclass
class _SimSlotCollision:
    rank: int
    buf_idx: int
    slot_idx: int
    epoch: int
    op_label: str
    active_op_label: str


@dataclass
class _SimCastResult:
    rank: int
    buf_idx: int
    slot_idx: int
    epoch: int
    zero_copy: bool
    op_label: str
    done_ev_node: int
    remote_wait_ranks: tuple[int, ...]
    waited: bool = False
    released: bool = False


@dataclass
class _SimWork:
    done_ev_node: int | None


@dataclass
class _SimKernelBarrier:
    rank: int
    target: int
    generation: int = 0
    reset_node: int | None = None
    arrive_nodes: list[int] = field(default_factory=list)


class _SymmPipelineCreditDagSimulator:
    """Pure-CPU multi-rank simulator modeling SymmBuffer slots, epochs, credits,
    dual-stream reduction, and KernelBarrier edges across DistAttnFunc schedules.
    """

    def __init__(
        self,
        world_size: int,
        num_slots_per_buf: dict[int, int] | None = None,
        initial_epochs: dict[int, int] | None = None,
        broadcast_release_to_all_peers: bool = True,
        skip_phase_d_credit_wait: bool = False,
    ) -> None:
        self.ws = world_size
        default_slots = {0: 3, 1: 2, 2: 3, 3: 2}
        if num_slots_per_buf is not None:
            default_slots.update(num_slots_per_buf)
        self.num_slots = default_slots
        self.broadcast_release_to_all_peers = broadcast_release_to_all_peers
        self.skip_phase_d_credit_wait = skip_phase_d_credit_wait

        self.node_labels: list[str] = []
        self.adj: list[list[int]] = []
        self.stream_tail: dict[tuple[int, str], int] = {}

        self.epoch: dict[tuple[int, int], int] = {}
        self.slot_in_use: dict[tuple[int, int, int], bool] = {}
        self.slot_active_label: dict[tuple[int, int, int], str] = {}
        self.ev_sent: dict[tuple[int, int], int | None] = {}
        self.release_ev: dict[tuple[int, int, int], int | None] = {}

        self.data_ready_history: dict[
            tuple[int, int, int, int], list[tuple[int, int]]
        ] = {}
        self.released_from_history: dict[
            tuple[int, int, int, int], list[tuple[int, int]]
        ] = {}
        self.pending_memop_waits: list[
            tuple[str, tuple[int, int, int, int], int, int]
        ] = []
        self.kb_reset_arrive_pairs: list[tuple[int, int]] = []
        self.slot_epoch_consumer_done: dict[tuple[int, int, int, int], int] = {}
        self.slot_epoch_writers: list[tuple[int, int, int, int, int]] = []
        self.reduce_phase_f_nodes: dict[tuple[int, int, str], int] = {}
        self.cast_send_nodes: dict[tuple[int, int, str], int] = {}
        self.reach: list[int] = []

        for r in range(self.ws):
            for b, n_s in self.num_slots.items():
                init_e = 0 if initial_epochs is None else initial_epochs.get(b, 0)
                self.epoch[(r, b)] = init_e
                self.ev_sent[(r, b)] = None
                for s in range(n_s):
                    self.slot_in_use[(r, b, s)] = False
                    self.slot_active_label[(r, b, s)] = ""
                    self.release_ev[(r, b, s)] = None
                    for peer in range(self.ws):
                        self.data_ready_history[(r, b, s, peer)] = (
                            [(init_e, -1)] if init_e > 0 else []
                        )
                        self.released_from_history[(r, b, s, peer)] = (
                            [(init_e, -1)] if init_e > 0 else []
                        )

    def _add_stream_op(self, rank: int, stream: str, label: str) -> int:
        nid = len(self.node_labels)
        self.node_labels.append(f"r{rank}:{stream}:{label}")
        self.adj.append([])
        prev = self.stream_tail.get((rank, stream))
        if prev is not None:
            self.adj[prev].append(nid)
        self.stream_tail[(rank, stream)] = nid
        return nid

    def _add_edge(self, src: int | None, dst: int) -> None:
        if src is not None and src >= 0:
            self.adj[src].append(dst)

    def _record_signal(
        self,
        table: dict[tuple[int, int, int, int], list[tuple[int, int]]],
        cell: tuple[int, int, int, int],
        val: int,
        writer_node: int,
        kind: str,
    ) -> None:
        hist = table[cell]
        if hist:
            prev_val = hist[-1][0]
            if val <= prev_val:
                raise AssertionError(
                    f"Non-monotonic {kind} write on cell={cell}: {val} <= {prev_val}"
                )
        hist.append((val, writer_node))

    def _emit_release_on_stream(
        self,
        rank: int,
        stream: str,
        buf_idx: int,
        slot_idx: int,
        epoch: int,
        op_label: str,
        tag: str,
        wait_ranks: tuple[int, ...],
    ) -> None:
        wait_prev_rel = self._add_stream_op(
            rank, stream, f"{op_label}:{tag}_wait_prev_rel_ev"
        )
        self._add_edge(self.release_ev[(rank, buf_idx, slot_idx)], wait_prev_rel)
        peers = (
            [p for p in range(self.ws) if p != rank]
            if self.broadcast_release_to_all_peers
            else list(wait_ranks)
        )
        for peer in peers:
            rel_wr = self._add_stream_op(
                rank, stream, f"{op_label}:{tag}_rel_peer{peer}_e{epoch}"
            )
            self._record_signal(
                self.released_from_history,
                (peer, buf_idx, slot_idx, rank),
                epoch,
                rel_wr,
                "released_from",
            )
        rel_ev = self._add_stream_op(rank, stream, f"{op_label}:{tag}_release_ev")
        self.release_ev[(rank, buf_idx, slot_idx)] = rel_ev

    def kb_reset(self, kb: _SimKernelBarrier) -> None:
        kb.generation += 1
        kb.arrive_nodes = []
        kb.reset_node = self._add_stream_op(
            kb.rank, "compute", f"kb_reset_g{kb.generation}"
        )

    def kb_synchronize(self, kb: _SimKernelBarrier) -> None:
        if kb.target == 0:
            return
        if len(kb.arrive_nodes) != kb.target:
            raise AssertionError(
                f"Rank {kb.rank} KernelBarrier expected {kb.target} producers, "
                f"got {len(kb.arrive_nodes)}"
            )
        sync_node = self._add_stream_op(kb.rank, "compute", f"kb_sync_g{kb.generation}")
        for arr in kb.arrive_nodes:
            self._add_edge(arr, sync_node)

    @staticmethod
    def _plan_has_self_dst(plan: magi_attn_comm_symm.TransferPlan, rank: int) -> bool:
        return any(int(seg.dst_lsa_rank) == rank for seg in plan.ce_segments) or any(
            int(t.dst_lsa_rank) == rank for t in plan.chunk_tasks
        )

    def issue_group_cast(
        self,
        rank: int,
        buf_idx: int,
        plan: magi_attn_comm_symm.TransferPlan,
        zero_copy: bool,
        async_op: bool,
        op_label: str,
        kb: _SimKernelBarrier | None = None,
    ) -> _SimCastResult | _SimSlotCollision:
        n_s = self.num_slots[buf_idx]
        e = self.epoch[(rank, buf_idx)] + 1
        self.epoch[(rank, buf_idx)] = e
        s = (e - 1) % n_s

        if self.slot_in_use[(rank, buf_idx, s)]:
            return _SimSlotCollision(
                rank=rank,
                buf_idx=buf_idx,
                slot_idx=s,
                epoch=e,
                op_label=op_label,
                active_op_label=self.slot_active_label[(rank, buf_idx, s)],
            )

        comm_s = f"comm_{buf_idx}"
        ev_in = self._add_stream_op(rank, "compute", f"{op_label}:ev_in_rec")
        c_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_c")
        self._add_edge(ev_in, c_node)

        prev_e = e - n_s
        if prev_e >= 1 and not self.skip_phase_d_credit_wait:
            d_rel_ev_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:phase_d_wait_rel_ev_e{prev_e}"
            )
            self._add_edge(self.release_ev[(rank, buf_idx, s)], d_rel_ev_node)
            if plan.remote_notify_ranks:
                d_node = self._add_stream_op(
                    rank, comm_s, f"{op_label}:phase_d_e{prev_e}"
                )
                for dst in plan.remote_notify_ranks:
                    self.pending_memop_waits.append(
                        ("released_from", (rank, buf_idx, s, int(dst)), prev_e, d_node)
                    )

        if kb is not None:
            arr_node = self._add_stream_op(rank, comm_s, f"{op_label}:kb_arrive")
            kb.arrive_nodes.append(arr_node)
            if kb.reset_node is not None:
                self.kb_reset_arrive_pairs.append((kb.reset_node, arr_node))

        send_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_e_send")
        self.cast_send_nodes[(rank, buf_idx, op_label)] = send_node
        if self._plan_has_self_dst(plan, rank):
            self.slot_epoch_writers.append((rank, buf_idx, s, e, send_node))
        for dst in plan.remote_notify_ranks:
            self.slot_epoch_writers.append((int(dst), buf_idx, s, e, send_node))
            notify_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:notify_dst{dst}_e{e}"
            )
            self._record_signal(
                self.data_ready_history,
                (int(dst), buf_idx, s, rank),
                e,
                notify_node,
                "data_ready",
            )

        if plan.remote_wait_ranks:
            f_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_f_e{e}")
            for src in plan.remote_wait_ranks:
                self.pending_memop_waits.append(
                    ("data_ready", (rank, buf_idx, s, int(src)), e, f_node)
                )

        wait_tuple = tuple(int(x) for x in plan.remote_wait_ranks)
        if zero_copy:
            self.slot_in_use[(rank, buf_idx, s)] = True
            self.slot_active_label[(rank, buf_idx, s)] = op_label
            done_ev = self._add_stream_op(rank, comm_s, f"{op_label}:done_ev")
            res = _SimCastResult(
                rank=rank,
                buf_idx=buf_idx,
                slot_idx=s,
                epoch=e,
                zero_copy=True,
                op_label=op_label,
                done_ev_node=done_ev,
                remote_wait_ranks=wait_tuple,
            )
            if not async_op:
                self.wait_cast_result(res)
            return res

        copy_node = self._add_stream_op(rank, comm_s, f"{op_label}:copy_out")
        self.slot_epoch_consumer_done[(rank, buf_idx, s, e)] = copy_node
        self._emit_release_on_stream(
            rank, comm_s, buf_idx, s, e, op_label, "copy", wait_tuple
        )
        done_ev = self._add_stream_op(rank, comm_s, f"{op_label}:done_ev")
        res = _SimCastResult(
            rank=rank,
            buf_idx=buf_idx,
            slot_idx=s,
            epoch=e,
            zero_copy=False,
            op_label=op_label,
            done_ev_node=done_ev,
            remote_wait_ranks=wait_tuple,
            released=True,
        )
        if not async_op:
            self.wait_cast_result(res)
        return res

    def wait_cast_result(self, res: _SimCastResult) -> None:
        w_node = self._add_stream_op(res.rank, "compute", f"{res.op_label}:wait_done")
        self._add_edge(res.done_ev_node, w_node)
        res.waited = True

    def release_cast_result(self, res: _SimCastResult) -> None:
        if not res.zero_copy:
            raise AssertionError("release_cast_result called on copy-mode result")
        if not res.waited:
            raise AssertionError(f"release before wait on {res.op_label}")
        if res.released or not self.slot_in_use[(res.rank, res.buf_idx, res.slot_idx)]:
            raise AssertionError(f"duplicate release on {res.op_label}")
        consume_done = self._add_stream_op(
            res.rank, "compute", f"{res.op_label}:zc_consume_done"
        )
        self.slot_epoch_consumer_done[
            (res.rank, res.buf_idx, res.slot_idx, res.epoch)
        ] = consume_done
        self._emit_release_on_stream(
            res.rank,
            "compute",
            res.buf_idx,
            res.slot_idx,
            res.epoch,
            res.op_label,
            "zc",
            res.remote_wait_ranks,
        )
        self.slot_in_use[(res.rank, res.buf_idx, res.slot_idx)] = False
        self.slot_active_label[(res.rank, res.buf_idx, res.slot_idx)] = ""
        res.released = True

    def issue_group_reduce(
        self,
        rank: int,
        buf_idx: int,
        plan: magi_attn_comm_symm.TransferPlan,
        async_op: bool,
        op_label: str,
        kb: _SimKernelBarrier | None = None,
    ) -> _SimWork | _SimSlotCollision:
        n_s = self.num_slots[buf_idx]
        e = self.epoch[(rank, buf_idx)] + 1
        self.epoch[(rank, buf_idx)] = e
        s = (e - 1) % n_s

        if self.slot_in_use[(rank, buf_idx, s)]:
            return _SimSlotCollision(
                rank=rank,
                buf_idx=buf_idx,
                slot_idx=s,
                epoch=e,
                op_label=op_label,
                active_op_label=self.slot_active_label[(rank, buf_idx, s)],
            )

        comm_s = f"comm_{buf_idx}"
        ev_in = self._add_stream_op(rank, "compute", f"{op_label}:ev_in_rec")
        c_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_c")
        self._add_edge(ev_in, c_node)
        self._add_edge(self.ev_sent[(rank, buf_idx)], c_node)

        prev_e = e - n_s
        if prev_e >= 1 and not self.skip_phase_d_credit_wait:
            d_rel_ev_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:phase_d_wait_rel_ev_e{prev_e}"
            )
            self._add_edge(self.release_ev[(rank, buf_idx, s)], d_rel_ev_node)
            if plan.remote_notify_ranks:
                d_node = self._add_stream_op(
                    rank, comm_s, f"{op_label}:phase_d_e{prev_e}"
                )
                for dst in plan.remote_notify_ranks:
                    self.pending_memop_waits.append(
                        ("released_from", (rank, buf_idx, s, int(dst)), prev_e, d_node)
                    )

        if kb is not None:
            arr_node = self._add_stream_op(rank, comm_s, f"{op_label}:kb_arrive")
            kb.arrive_nodes.append(arr_node)
            if kb.reset_node is not None:
                self.kb_reset_arrive_pairs.append((kb.reset_node, arr_node))

        send_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_e_send")
        if self._plan_has_self_dst(plan, rank):
            self.slot_epoch_writers.append((rank, buf_idx, s, e, send_node))
        for dst in plan.remote_notify_ranks:
            self.slot_epoch_writers.append((int(dst), buf_idx, s, e, send_node))
            notify_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:notify_dst{dst}_e{e}"
            )
            self._record_signal(
                self.data_ready_history,
                (int(dst), buf_idx, s, rank),
                e,
                notify_node,
                "data_ready",
            )

        ev_sent_node = self.stream_tail[(rank, comm_s)]
        self.ev_sent[(rank, buf_idx)] = ev_sent_node

        red_wait = self._add_stream_op(rank, "reduce", f"{op_label}:ev_sent_wait")
        self._add_edge(ev_in, red_wait)
        self._add_edge(ev_sent_node, red_wait)
        if plan.remote_wait_ranks:
            f_node = self._add_stream_op(rank, "reduce", f"{op_label}:phase_f_e{e}")
            self.reduce_phase_f_nodes[(rank, buf_idx, op_label)] = f_node
            for src in plan.remote_wait_ranks:
                self.pending_memop_waits.append(
                    ("data_ready", (rank, buf_idx, s, int(src)), e, f_node)
                )

        owner_node = self._add_stream_op(rank, "reduce", f"{op_label}:owner_kernel")
        self.slot_epoch_consumer_done[(rank, buf_idx, s, e)] = owner_node

        wait_tuple = tuple(int(x) for x in plan.remote_wait_ranks)
        self._emit_release_on_stream(
            rank, "reduce", buf_idx, s, e, op_label, "red", wait_tuple
        )
        done_ev = self._add_stream_op(rank, "reduce", f"{op_label}:done_ev")
        work = _SimWork(done_ev_node=done_ev)
        if not async_op:
            self.wait_work(rank, work, op_label)
        return work

    def wait_work(self, rank: int, work: _SimWork, label: str) -> None:
        if work.done_ev_node is not None:
            w_node = self._add_stream_op(rank, "compute", f"{label}:wait_reduce")
            self._add_edge(work.done_ev_node, w_node)

    def finalize_and_verify_dag(self) -> int:
        for key, in_use in self.slot_in_use.items():
            if in_use:
                raise AssertionError(
                    f"Slot left unreleased at end of step: {key} ({self.slot_active_label[key]})"
                )

        for kind, cell, target_val, waiter_node in self.pending_memop_waits:
            table = (
                self.data_ready_history
                if kind == "data_ready"
                else self.released_from_history
            )
            hist = table[cell]
            matched_writer: int | None = None
            satisfied = False
            for written_val, writer_node in hist:
                if written_val >= target_val:
                    matched_writer = writer_node
                    satisfied = True
                    break
            if not satisfied:
                raise AssertionError(
                    f"Unsatisfied {kind} wait on cell={cell} for >={target_val}; history={hist}"
                )
            self._add_edge(matched_writer, waiter_node)

        n = len(self.node_labels)
        indeg = [0] * n
        for u in range(n):
            for v in self.adj[u]:
                indeg[v] += 1
        q = deque(i for i, d in enumerate(indeg) if d == 0)
        topo_order: list[int] = []
        while q:
            u = q.popleft()
            topo_order.append(u)
            for v in self.adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(topo_order) != n:
            cycle_nodes = [self.node_labels[i] for i in range(n) if indeg[i] > 0][:12]
            raise AssertionError(
                f"Cycle detected in multi-rank execution DAG ({len(topo_order)}/{n} visited): {cycle_nodes}"
            )

        reach = [1 << i for i in range(n)]
        for u in reversed(topo_order):
            mask = reach[u]
            for v in self.adj[u]:
                mask |= reach[v]
            reach[u] = mask
        self.reach = reach

        for reset_n, arrive_n in self.kb_reset_arrive_pairs:
            if ((reach[reset_n] >> arrive_n) & 1) == 0:
                raise AssertionError(
                    f"KernelBarrier arrive ({self.node_labels[arrive_n]}) is not reachable "
                    f"from reset ({self.node_labels[reset_n]})"
                )

        for target_rank, buf_idx, s, e, writer_node in self.slot_epoch_writers:
            prev_e = e - self.num_slots[buf_idx]
            if prev_e < 1:
                continue
            prev_done = self.slot_epoch_consumer_done.get(
                (target_rank, buf_idx, s, prev_e)
            )
            if prev_done is not None and ((reach[prev_done] >> writer_node) & 1) == 0:
                raise AssertionError(
                    f"Slot overwrite race on rank={target_rank} buf={buf_idx} slot={s}: "
                    f"writer {self.node_labels[writer_node]} (epoch={e}) is not reachable "
                    f"from prior consumer {self.node_labels[prev_done]} (epoch={prev_e})"
                )
        return n


def _make_simulated_stage_plans(
    ws: int,
    degree: int,
    pattern: str,
    with_lse: bool = False,
) -> tuple[
    list[list[magi_attn_comm_symm.TransferPlan]],
    list[list[magi_attn_comm_symm.TransferPlan]],
]:
    cast_plans_by_stage: list[list[magi_attn_comm_symm.TransferPlan]] = []
    red_plans_by_stage: list[list[magi_attn_comm_symm.TransferPlan]] = []
    for stage in range(degree):
        in_splits: list[list[int]] = []
        dst_indices: list[list[list[int]]] = []
        for r in range(ws):
            if ws == 1:
                in_splits.append([4])
                dst_indices.append([[]])
            elif pattern == "ring":
                peer = (r + 1 + (stage % (ws - 1))) % ws
                in_splits.append([4])
                dst_indices.append([[peer]])
            elif pattern == "full":
                peers = [p for p in range(ws) if p != r]
                in_splits.append([3, 2])
                dst_indices.append([peers, [peers[stage % len(peers)]]])
            elif pattern == "causal_doc":
                mod_base = max(1, min(degree, ws - 1))
                peers = [
                    p
                    for p in range(ws)
                    if p > r and (p - r - 1) % mod_base == stage % mod_base
                ]
                in_splits.append([5, 0, 3])
                dst_indices.append([peers, [], peers[:1]])
            elif pattern == "c7_full_doc_8k":
                # 8,192 tokens/rank partitioned across 3 variable-length FULL documents
                all_peers = [p for p in range(ws) if p != r]
                stage_peers = [
                    p
                    for idx, p in enumerate(all_peers)
                    if idx % degree == stage % len(all_peers)
                ]
                in_splits.append([2048, 4096, 2048])
                dst_indices.append(
                    [
                        stage_peers,
                        all_peers if stage == 0 else stage_peers,
                        stage_peers[:1],
                    ]
                )
            elif pattern == "c7_causal_doc_8k":
                # 8,192 tokens/rank partitioned across 4 CAUSAL documents with asymmetric load-balanced chunks
                mod_base = max(1, min(degree, ws - 1))
                fwd_peers = [
                    p
                    for p in range(ws)
                    if p != r and ((p - r) % ws - 1) % mod_base == stage % mod_base
                ]
                causal_peers = [p for p in fwd_peers if p > r]
                in_splits.append([2048, 2048, 1024, 3072])
                dst_indices.append([causal_peers, fwd_peers[:1], [], causal_peers[:2]])
            elif pattern == "c8_causal_doc_32k":
                # 32,768 tokens/rank partitioned across 4 CAUSAL documents at high overlap degree (6, 8)
                mod_base = max(1, min(degree, ws - 1))
                causal_peers = [
                    p
                    for p in range(ws)
                    if p > r and (p - r - 1) % mod_base == stage % mod_base
                ]
                paired_peer = (
                    [(ws - 1 - r)] if (ws - 1 - r) != r and stage % 2 == 0 else []
                )
                in_splits.append([8192, 8192, 8192, 8192])
                dst_indices.append([causal_peers, paired_peer, [], causal_peers[:1]])
            else:
                raise ValueError(f"Unknown routing pattern: {pattern}")

        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices, interleave_sources=False
        )
        c_plans = [
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
                input_tb=[256, 256],
                num_heads=4 if with_lse else 0,
                lse_elem_bytes=4 if with_lse else 0,
            )
            for r in range(ws)
        ]
        r_plans = [
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=out_splits,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=src_index,
                src_indices_per_rank=dst_indices,
                input_tb=[256, 256],
                comm_tb=[256, 256],
                output_tb=[256, 256],
                num_heads=4 if with_lse else 0,
                lse_elem_bytes=4 if with_lse else 0,
                requires_dtype_cast=False,
            )
            for r in range(ws)
        ]
        cast_plans_by_stage.append(c_plans)
        red_plans_by_stage.append(r_plans)
    return cast_plans_by_stage, red_plans_by_stage


def _simulate_dist_attn_schedule(
    ws: int,
    degree: int,
    pattern: str,
    run_bwd: bool,
    save_tail_stage: bool = False,
    qo_comm: bool = False,
    no_overlap: bool = False,
    num_slots_per_buf: dict[int, int] | None = None,
    initial_epochs: dict[int, int] | None = None,
    num_steps: int = 1,
    broadcast_release_to_all_peers: bool = True,
    skip_phase_d_credit_wait: bool = False,
    step_specs: list[tuple[int, str]] | None = None,
) -> tuple[_SimSlotCollision | None, _SymmPipelineCreditDagSimulator]:
    sim = _SymmPipelineCreditDagSimulator(
        world_size=ws,
        num_slots_per_buf=num_slots_per_buf,
        initial_epochs=initial_epochs,
        broadcast_release_to_all_peers=broadcast_release_to_all_peers,
        skip_phase_d_credit_wait=skip_phase_d_credit_wait,
    )
    if ws == 1:
        sim._add_stream_op(0, "compute", "ws1_local_attn")
        sim.finalize_and_verify_dag()
        return None, sim

    steps_to_run = (
        step_specs if step_specs is not None else [(degree, pattern)] * num_steps
    )
    plan_cache: dict[
        tuple[int, str, bool],
        tuple[
            list[list[magi_attn_comm_symm.TransferPlan]],
            list[list[magi_attn_comm_symm.TransferPlan]],
        ],
    ] = {}

    def _get_plans(
        d: int, pat: str, lse: bool
    ) -> tuple[
        list[list[magi_attn_comm_symm.TransferPlan]],
        list[list[magi_attn_comm_symm.TransferPlan]],
    ]:
        key = (d, pat, lse)
        if key not in plan_cache:
            plan_cache[key] = _make_simulated_stage_plans(ws, d, pat, with_lse=lse)
        return plan_cache[key]

    for step, (cur_degree, cur_pattern) in enumerate(steps_to_run):
        kv_cast_plans, kv_red_plans = _get_plans(cur_degree, cur_pattern, False)
        qo_cast_plans, qo_red_plans = (
            _get_plans(cur_degree, cur_pattern, True) if qo_comm else ([], [])
        )

        def _lbl(base: str, _step: int = step) -> str:
            return base if _step == 0 else f"s{_step}_{base}"

        if no_overlap:
            for r in range(ws):
                res = sim.issue_group_cast(
                    r,
                    0,
                    kv_cast_plans[0][r],
                    zero_copy=False,
                    async_op=False,
                    op_label=f"s{step}_no_ov_fwd_c0",
                )
                if isinstance(res, _SimSlotCollision):
                    return res, sim
                sim._add_stream_op(r, "compute", f"s{step}_no_ov_fwd_attn")
            if run_bwd:
                for r in range(ws):
                    res = sim.issue_group_cast(
                        r,
                        0,
                        kv_cast_plans[0][r],
                        zero_copy=False,
                        async_op=False,
                        op_label=f"s{step}_no_ov_bwd_c0",
                    )
                    if isinstance(res, _SimSlotCollision):
                        return res, sim
                    sim._add_stream_op(r, "compute", f"s{step}_no_ov_bwd_attn")
                    w = sim.issue_group_reduce(
                        r,
                        1,
                        kv_red_plans[0][r],
                        async_op=False,
                        op_label=f"s{step}_no_ov_bwd_r0",
                    )
                    if isinstance(w, _SimSlotCollision):
                        return w, sim
            continue

        fwd_kb_fetch = [
            _SimKernelBarrier(rank=r, target=2 if qo_comm else 1) for r in range(ws)
        ]
        fwd_kb_reduce = [
            _SimKernelBarrier(rank=r, target=1 if qo_comm else 0) for r in range(ws)
        ]
        fwd_kv_works: list[list[_SimCastResult | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]
        fwd_q_works: list[list[_SimCastResult | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]
        fwd_out_red_works: list[list[_SimWork | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]

        for r in range(ws):
            zc0 = not (save_tail_stage and cur_degree == 1)
            if qo_comm:
                rq = sim.issue_group_cast(
                    r,
                    2,
                    qo_cast_plans[0][r],
                    zero_copy=zc0,
                    async_op=True,
                    op_label=_lbl("fwd_q_c_0"),
                    kb=fwd_kb_fetch[r],
                )
                if isinstance(rq, _SimSlotCollision):
                    return rq, sim
                fwd_q_works[r][0] = rq
            rkv = sim.issue_group_cast(
                r,
                0,
                kv_cast_plans[0][r],
                zero_copy=zc0,
                async_op=True,
                op_label=_lbl("fwd_c_0"),
                kb=fwd_kb_fetch[r],
            )
            if isinstance(rkv, _SimSlotCollision):
                return rkv, sim
            fwd_kv_works[r][0] = rkv
            sim.kb_synchronize(fwd_kb_fetch[r])
            sim._add_stream_op(r, "compute", f"s{step}_fwd_host_attn")

        for st in range(cur_degree):
            for r in range(ws):
                sim.kb_reset(fwd_kb_fetch[r])
                consumed: list[_SimCastResult] = []
                if qo_comm:
                    qw = fwd_q_works[r][st]
                    assert qw is not None
                    sim.wait_cast_result(qw)
                    if qw.zero_copy:
                        consumed.append(qw)
                kvw = fwd_kv_works[r][st]
                assert kvw is not None
                sim.wait_cast_result(kvw)
                if kvw.zero_copy:
                    consumed.append(kvw)

                if st < cur_degree - 1:
                    ns = st + 1
                    zc_next = not (save_tail_stage and ns == cur_degree - 1)
                    if qo_comm:
                        rq = sim.issue_group_cast(
                            r,
                            2,
                            qo_cast_plans[ns][r],
                            zero_copy=zc_next,
                            async_op=True,
                            op_label=_lbl(f"fwd_q_c_{ns}"),
                            kb=fwd_kb_fetch[r],
                        )
                        if isinstance(rq, _SimSlotCollision):
                            return rq, sim
                        fwd_q_works[r][ns] = rq
                    rkv = sim.issue_group_cast(
                        r,
                        0,
                        kv_cast_plans[ns][r],
                        zero_copy=zc_next,
                        async_op=True,
                        op_label=_lbl(f"fwd_c_{ns}"),
                        kb=fwd_kb_fetch[r],
                    )
                    if isinstance(rkv, _SimSlotCollision):
                        return rkv, sim
                    fwd_kv_works[r][ns] = rkv
                    sim.kb_synchronize(fwd_kb_fetch[r])

                if st > 0:
                    sim.kb_synchronize(fwd_kb_reduce[r])

                sim._add_stream_op(r, "compute", f"s{step}_fwd_remote_attn_{st}")
                for cr in consumed:
                    sim.release_cast_result(cr)

                sim.kb_reset(fwd_kb_reduce[r])
                if qo_comm:
                    rw = sim.issue_group_reduce(
                        r,
                        3,
                        qo_red_plans[st][r],
                        async_op=True,
                        op_label=_lbl(f"fwd_out_r_{st}"),
                        kb=fwd_kb_reduce[r],
                    )
                    if isinstance(rw, _SimSlotCollision):
                        return rw, sim
                    fwd_out_red_works[r][st] = rw

        for r in range(ws):
            for st in range(cur_degree):
                fwd_rw = fwd_out_red_works[r][st]
                if fwd_rw is not None:
                    sim.wait_work(r, fwd_rw, _lbl(f"fwd_out_r_{st}"))

        if not run_bwd:
            continue

        bwd_kb_fetch = [
            _SimKernelBarrier(rank=r, target=2 if qo_comm else 1) for r in range(ws)
        ]
        bwd_kb_reduce = [
            _SimKernelBarrier(rank=r, target=2 if qo_comm else 1) for r in range(ws)
        ]
        bwd_kv_works: list[list[_SimCastResult | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]
        bwd_qo_works: list[list[_SimCastResult | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]
        bwd_dkv_red_works: list[list[_SimWork | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]
        bwd_dq_red_works: list[list[_SimWork | None]] = [
            [None] * cur_degree for _ in range(ws)
        ]

        if save_tail_stage:
            for r in range(ws):
                if cur_degree > 1:
                    rkv = sim.issue_group_cast(
                        r,
                        0,
                        kv_cast_plans[0][r],
                        zero_copy=True,
                        async_op=True,
                        op_label=_lbl("c_0"),
                        kb=bwd_kb_fetch[r],
                    )
                    if isinstance(rkv, _SimSlotCollision):
                        return rkv, sim
                    bwd_kv_works[r][0] = rkv
                    sim.kb_synchronize(bwd_kb_fetch[r])
                sim.kb_reset(bwd_kb_reduce[r])
                sim._add_stream_op(
                    r, "compute", f"s{step}_bwd_tail_attn_{cur_degree - 1}"
                )
                w_dkv = sim.issue_group_reduce(
                    r,
                    0,
                    kv_red_plans[cur_degree - 1][r],
                    async_op=True,
                    op_label=_lbl(f"r_{cur_degree - 1}"),
                    kb=bwd_kb_reduce[r],
                )
                if isinstance(w_dkv, _SimSlotCollision):
                    return w_dkv, sim
                bwd_dkv_red_works[r][cur_degree - 1] = w_dkv

            for st in range(cur_degree - 1):
                for r in range(ws):
                    sim.kb_reset(bwd_kb_fetch[r])
                    kvw = bwd_kv_works[r][st]
                    assert kvw is not None
                    sim.wait_cast_result(kvw)
                    if st < cur_degree - 2:
                        ns = st + 1
                        rkv = sim.issue_group_cast(
                            r,
                            0,
                            kv_cast_plans[ns][r],
                            zero_copy=True,
                            async_op=True,
                            op_label=_lbl(f"c_{ns}"),
                            kb=bwd_kb_fetch[r],
                        )
                        if isinstance(rkv, _SimSlotCollision):
                            return rkv, sim
                        bwd_kv_works[r][ns] = rkv
                        sim.kb_synchronize(bwd_kb_fetch[r])

                    sim.kb_synchronize(bwd_kb_reduce[r])
                    sim.kb_reset(bwd_kb_reduce[r])
                    sim._add_stream_op(r, "compute", f"s{step}_bwd_remote_attn_{st}")
                    sim.release_cast_result(kvw)

                    w_dkv = sim.issue_group_reduce(
                        r,
                        0,
                        kv_red_plans[st][r],
                        async_op=True,
                        op_label=_lbl(f"r_{st}"),
                        kb=bwd_kb_reduce[r],
                    )
                    if isinstance(w_dkv, _SimSlotCollision):
                        return w_dkv, sim
                    bwd_dkv_red_works[r][st] = w_dkv

            for r in range(ws):
                sim.kb_synchronize(bwd_kb_reduce[r])
                sim._add_stream_op(r, "compute", f"s{step}_bwd_host_attn")
                last_idx = (cur_degree - 2) if cur_degree > 1 else 0
                lw = bwd_dkv_red_works[r][last_idx]
                assert lw is not None
                sim.wait_work(r, lw, _lbl(f"tail_wait_{last_idx}"))
                for st in range(cur_degree):
                    tail_rw = bwd_dkv_red_works[r][st]
                    assert tail_rw is not None
                    sim.wait_work(r, tail_rw, _lbl(f"r_{st}"))
        else:
            for r in range(ws):
                rkv = sim.issue_group_cast(
                    r,
                    0,
                    kv_cast_plans[0][r],
                    zero_copy=True,
                    async_op=True,
                    op_label=_lbl("c_0"),
                    kb=bwd_kb_fetch[r],
                )
                if isinstance(rkv, _SimSlotCollision):
                    return rkv, sim
                bwd_kv_works[r][0] = rkv
                if qo_comm:
                    rqo = sim.issue_group_cast(
                        r,
                        2,
                        qo_cast_plans[0][r],
                        zero_copy=True,
                        async_op=True,
                        op_label=_lbl("qo_c_0"),
                        kb=bwd_kb_fetch[r],
                    )
                    if isinstance(rqo, _SimSlotCollision):
                        return rqo, sim
                    bwd_qo_works[r][0] = rqo
                sim.kb_synchronize(bwd_kb_fetch[r])
                sim._add_stream_op(r, "compute", f"s{step}_bwd_host_attn")

            for st in range(cur_degree):
                for r in range(ws):
                    sim.kb_reset(bwd_kb_fetch[r])
                    consumed_bwd: list[_SimCastResult] = []
                    kvw = bwd_kv_works[r][st]
                    assert kvw is not None
                    sim.wait_cast_result(kvw)
                    consumed_bwd.append(kvw)
                    if qo_comm:
                        qow = bwd_qo_works[r][st]
                        assert qow is not None
                        sim.wait_cast_result(qow)
                        consumed_bwd.append(qow)

                    if st < cur_degree - 1:
                        ns = st + 1
                        rkv = sim.issue_group_cast(
                            r,
                            0,
                            kv_cast_plans[ns][r],
                            zero_copy=True,
                            async_op=True,
                            op_label=_lbl(f"c_{ns}"),
                            kb=bwd_kb_fetch[r],
                        )
                        if isinstance(rkv, _SimSlotCollision):
                            return rkv, sim
                        bwd_kv_works[r][ns] = rkv
                        if qo_comm:
                            rqo = sim.issue_group_cast(
                                r,
                                2,
                                qo_cast_plans[ns][r],
                                zero_copy=True,
                                async_op=True,
                                op_label=_lbl(f"qo_c_{ns}"),
                                kb=bwd_kb_fetch[r],
                            )
                            if isinstance(rqo, _SimSlotCollision):
                                return rqo, sim
                            bwd_qo_works[r][ns] = rqo
                        sim.kb_synchronize(bwd_kb_fetch[r])

                    if st > 0:
                        sim.kb_synchronize(bwd_kb_reduce[r])
                    sim.kb_reset(bwd_kb_reduce[r])

                    sim._add_stream_op(r, "compute", f"s{step}_bwd_remote_attn_{st}")
                    for cr in consumed_bwd:
                        sim.release_cast_result(cr)

                    w_dkv = sim.issue_group_reduce(
                        r,
                        0,
                        kv_red_plans[st][r],
                        async_op=True,
                        op_label=_lbl(f"r_{st}"),
                        kb=bwd_kb_reduce[r],
                    )
                    if isinstance(w_dkv, _SimSlotCollision):
                        return w_dkv, sim
                    bwd_dkv_red_works[r][st] = w_dkv
                    if qo_comm:
                        w_dq = sim.issue_group_reduce(
                            r,
                            2,
                            qo_red_plans[st][r],
                            async_op=True,
                            op_label=_lbl(f"dq_r_{st}"),
                            kb=bwd_kb_reduce[r],
                        )
                        if isinstance(w_dq, _SimSlotCollision):
                            return w_dq, sim
                        bwd_dq_red_works[r][st] = w_dq

            for r in range(ws):
                for st in range(cur_degree):
                    if qo_comm:
                        fin_dq = bwd_dq_red_works[r][st]
                        assert fin_dq is not None
                        sim.wait_work(r, fin_dq, _lbl(f"dq_r_{st}"))
                    fin_dkv = bwd_dkv_red_works[r][st]
                    assert fin_dkv is not None
                    sim.wait_work(r, fin_dkv, _lbl(f"r_{st}"))

    sim.finalize_and_verify_dag()
    return None, sim


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmPipelineCreditAndDagSim(TestCase):
    """Pure-CPU credit, slot-sequence, and multi-rank dependency-DAG cycle simulator
    across ws = 1..8 and overlap_degree = 1..8.
    """

    @parameterize("ws", ALL_WORLD_SIZES)
    @parameterize("degree", ALL_OVERLAP_DEGREES)
    def test_three_slot_credit_and_acyclic_dag_all_schedules(
        self, ws: int, degree: int
    ) -> None:
        for pattern in ("ring", "full", "causal_doc"):
            for init_epochs in (
                {0: 0, 1: 0, 2: 0, 3: 0},
                {0: 5, 1: 3, 2: 7, 3: 2},
            ):
                col_std, sim_std = _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=degree,
                    pattern=pattern,
                    run_bwd=True,
                    save_tail_stage=False,
                    initial_epochs=init_epochs,
                    num_steps=2,
                )
                self.assertIsNone(col_std)
                self.assertGreater(len(sim_std.node_labels), 0)

                # Dual-stream decoupling: subsequent cast c_{st+2} on comm_0 uses a distinct slot
                # from preceding reduce r_{st} and must not depend on r_{st}'s Phase F on reduce_stream.
                if ws >= 2 and degree >= 3:
                    checked_decoupling = 0
                    for r in range(ws):
                        for st in range(degree - 2):
                            f_node = sim_std.reduce_phase_f_nodes.get((r, 0, f"r_{st}"))
                            c_next_send = sim_std.cast_send_nodes.get(
                                (r, 0, f"c_{st + 2}")
                            )
                            if f_node is not None and c_next_send is not None:
                                self.assertEqual(
                                    (sim_std.reach[f_node] >> c_next_send) & 1,
                                    0,
                                    msg=(
                                        f"Expected c_{st + 2} send on comm_0 to have no dependency "
                                        f"path from r_{st} Phase F on reduce stream (ws={ws}, pattern={pattern})"
                                    ),
                                )
                                checked_decoupling += 1
                    if pattern == "full":
                        self.assertGreater(checked_decoupling, 0)

                col_tail, sim_tail = _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=degree,
                    pattern=pattern,
                    run_bwd=True,
                    save_tail_stage=True,
                    initial_epochs=init_epochs,
                    num_steps=2,
                )
                self.assertIsNone(col_tail)
                self.assertGreater(len(sim_tail.node_labels), 0)

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_document_routes_key_transitions_and_overwrite_negative_control(
        self, ws: int
    ) -> None:
        doc_matrix: list[tuple[int, str, bool]] = [
            (3, "c7_full_doc_8k", False),
            (4, "c7_full_doc_8k", False),
            (3, "c7_causal_doc_8k", False),
            (4, "c7_causal_doc_8k", False),
            (6, "c8_causal_doc_32k", False),
            (8, "c8_causal_doc_32k", False),
            (1, "c8_causal_doc_32k", True),
            (2, "c8_causal_doc_32k", True),
        ]
        for deg, pat, qo in doc_matrix:
            for tail in (False,) if qo else (False, True):
                col, sim = _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=deg,
                    pattern=pat,
                    run_bwd=True,
                    save_tail_stage=tail,
                    qo_comm=qo,
                    num_steps=2,
                )
                self.assertIsNone(col)
                self.assertGreater(len(sim.node_labels), 0)

        # Runtime-key transitions across steps (including degree=2 -> degree=2/3/4 route changes)
        for tail in (False, True):
            col_trans, sim_trans = _simulate_dist_attn_schedule(
                ws=ws,
                degree=2,
                pattern="ring",
                run_bwd=True,
                save_tail_stage=tail,
                step_specs=[
                    (2, "ring"),
                    (2, "c7_causal_doc_8k"),
                    (3, "c7_full_doc_8k"),
                    (4, "c7_causal_doc_8k"),
                ],
            )
            self.assertIsNone(col_trans)
            self.assertGreater(len(sim_trans.node_labels), 0)

        # Negative control: omitting Phase D credit waits allows next-epoch writers to overwrite
        # slots without happens-before reachability from prior consumer completion.
        if ws >= 2:
            with self.assertRaisesRegex(AssertionError, "Slot overwrite race"):
                _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=4,
                    pattern="c7_full_doc_8k",
                    run_bwd=True,
                    save_tail_stage=False,
                    skip_phase_d_credit_wait=True,
                )

    @parameterize("ws", [2, 3, 4, 5, 6, 7, 8])
    @parameterize("degree", ALL_OVERLAP_DEGREES)
    def test_two_slot_collision_boundary_and_forward_safety(
        self, ws: int, degree: int
    ) -> None:
        # Forward-only never holds two unreleased slots across a reduce, so N_B = 2 never collides.
        col_fwd, _ = _simulate_dist_attn_schedule(
            ws=ws,
            degree=degree,
            pattern="full",
            run_bwd=False,
            num_slots_per_buf={0: 2},
        )
        self.assertIsNone(col_fwd)

        col_bwd, _ = _simulate_dist_attn_schedule(
            ws=ws,
            degree=degree,
            pattern="full",
            run_bwd=True,
            save_tail_stage=False,
            num_slots_per_buf={0: 2},
        )
        col_tail, _ = _simulate_dist_attn_schedule(
            ws=ws,
            degree=degree,
            pattern="full",
            run_bwd=True,
            save_tail_stage=True,
            num_slots_per_buf={0: 2},
        )
        if degree <= 2:
            self.assertIsNone(col_bwd)
            self.assertIsNone(col_tail)
        else:
            self.assertIsNotNone(col_bwd)
            assert col_bwd is not None
            self.assertEqual(col_bwd.op_label, "c_2")
            self.assertEqual(col_bwd.active_op_label, "c_1")

            self.assertIsNotNone(col_tail)
            assert col_tail is not None
            self.assertEqual(col_tail.op_label, "c_1")
            self.assertEqual(col_tail.active_op_label, "c_0")

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_qo_comm_no_overlap_and_all_peer_release_requirement(self, ws: int) -> None:
        for pattern in ("ring", "full", "causal_doc"):
            for qo_slots in (2, 3):
                col_qo, _ = _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=1,
                    pattern=pattern,
                    run_bwd=True,
                    qo_comm=True,
                    num_slots_per_buf={0: 3, 1: 2, 2: qo_slots, 3: 2},
                    num_steps=2,
                )
                self.assertIsNone(col_qo)

            col_no_ov, _ = _simulate_dist_attn_schedule(
                ws=ws,
                degree=1,
                pattern=pattern,
                run_bwd=True,
                no_overlap=True,
                num_steps=2,
            )
            self.assertIsNone(col_no_ov)

        # Verify why SymmBuffer::release_slot_on_stream must broadcast released_from to all peers:
        # under asymmetric causal routing on a shared cast/reduce buffer, signaling only active
        # remote_wait_ranks leaves transposed group_reduce Phase D credit unsatisfied.
        if ws >= 2:
            with self.assertRaisesRegex(
                AssertionError, "Unsatisfied released_from|Cycle detected"
            ):
                _simulate_dist_attn_schedule(
                    ws=ws,
                    degree=1,
                    pattern="causal_doc",
                    run_bwd=True,
                    save_tail_stage=True,
                    num_steps=2,
                    broadcast_release_to_all_peers=False,
                )


if __name__ == "__main__":
    unittest.main()
