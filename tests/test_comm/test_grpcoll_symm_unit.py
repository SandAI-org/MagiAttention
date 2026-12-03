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

import struct
import unittest
from unittest import TestCase

import magi_attention.magi_attn_comm_symm as magi_attn_comm_symm
from magi_attention.comm.primitive.grpcoll._handle import (
    GrpCollHandle,
    GrpCollSymmHandle,
)
from magi_attention.testing import parameterize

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


if __name__ == "__main__":
    unittest.main()
