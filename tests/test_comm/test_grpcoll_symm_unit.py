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
import inspect
import multiprocessing as mp
import os
import unittest
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import TestCase, mock

import torch
import torch.distributed as dist

from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._handle import (
    GrpCollHandle,
    GrpCollSymmHandle,
)
from magi_attention.comm.primitive.grpcoll._mgr import GrpCollBufferMgr
from magi_attention.common.enum import GrpCollBufferName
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
    """Pure-CPU compiler input, overflow, and validation unit tests for grpcoll_symm."""

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_mla_fused_320_cast_and_unequal_reduce(self, ws: int) -> None:
        in_splits = [[4] for _ in range(ws)]
        dst_indices = [[[(r + 1) % ws]] for r in range(ws)]
        out_splits, src_index = _build_cast_routing_from_sender_splits(
            ws, in_splits, dst_indices
        )

        # Fused 320B MLA group and unequal [192, 128] groups succeed in cast.
        fused_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_indices_per_rank=dst_indices,
            src_index_per_rank=src_index,
            input_tb=[320],
        )
        self.assertGreater(fused_plan.max_slot_bytes, 0)
        self.assertEqual(fused_plan.max_slot_bytes % 4096, 0)

        unequal_cast_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_indices_per_rank=dst_indices,
            src_index_per_rank=src_index,
            input_tb=[192, 128],
        )
        self.assertGreater(unequal_cast_plan.max_slot_bytes, 0)
        self.assertEqual(unequal_cast_plan.max_slot_bytes % 4096, 0)

        # Unequal [192, 128] and 3-group mixed-precision [384, 256, 128] -> [192, 128, 64]
        # succeed in group_reduce when num_heads == 0 (sum/avg).
        red_in, red_dst = _build_reduce_sender_from_owner_splits(
            ws, in_splits, dst_indices
        )
        unequal_red_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=red_in,
            output_split_sizes_per_rank=in_splits,
            dst_index_per_rank=red_dst,
            src_indices_per_rank=dst_indices,
            input_tb=[192, 128],
        )
        self.assertGreater(unequal_red_plan.max_slot_bytes, 0)
        self.assertEqual(unequal_red_plan.max_slot_bytes % 4096, 0)

        # Mixed-precision 3-group unequal reduce (e.g. fp32 -> bf16 comm -> bf16 out)
        # with multi-source fan-in exercises multimem eligibility when ws >= 2.
        fanin_out = [[8] for _ in range(ws)]
        fanin_src = [[list(range(ws))] for _ in range(ws)]
        fanin_in = [[8] * ws for _ in range(ws)]
        fanin_dst = [list(range(ws)) for _ in range(ws)]
        unequal_3g_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=fanin_in,
            output_split_sizes_per_rank=fanin_out,
            dst_index_per_rank=fanin_dst,
            src_indices_per_rank=fanin_src,
            input_tb=[384, 256, 128],
            comm_tb=[192, 128, 64],
            output_tb=[192, 128, 64],
            requires_dtype_cast=True,
        )
        self.assertGreater(unequal_3g_plan.max_slot_bytes, 0)
        self.assertEqual(unequal_3g_plan.max_slot_bytes % 4096, 0)
        self.assertEqual(unequal_3g_plan.can_use_multimem, ws >= 2)

        # Unequal [192, 128] with LSE (num_heads > 0) must still be rejected.
        with self.assertRaisesRegex(RuntimeError, "identical"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=red_in,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=red_dst,
                src_indices_per_rank=dst_indices,
                input_tb=[192, 128],
                num_heads=4,
                lse_elem_bytes=4,
            )

        # Inconsistent dtype ratios across groups must be rejected.
        with self.assertRaisesRegex(RuntimeError, "dtype ratio"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=red_in,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=red_dst,
                src_indices_per_rank=dst_indices,
                input_tb=[192, 256],
                comm_tb=[192, 128],
                output_tb=[192, 128],
            )
        with self.assertRaisesRegex(RuntimeError, "dtype ratio"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=ws,
                input_split_sizes_per_rank=red_in,
                output_split_sizes_per_rank=in_splits,
                dst_index_per_rank=red_dst,
                src_indices_per_rank=dst_indices,
                input_tb=[384, 256],
                comm_tb=[192, 128],
                output_tb=[192, 256],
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
        # 1. Exact 64 GiB data boundary compiles cleanly; +1 token or multi-group overflow is rejected.
        tb_large = 1 << 20  # 1 MiB per token (multiple of 16B)
        exact_64gib_tokens = (
            64 * (1 << 30)
        ) // tb_large  # 65,536 tokens -> exactly 64 GiB

        exact_data_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=1,
            input_split_sizes_per_rank=[[exact_64gib_tokens]],
            output_split_sizes_per_rank=[[exact_64gib_tokens]],
            dst_indices_per_rank=[[[0]]],
            src_index_per_rank=[[0]],
            input_tb=[tb_large],
        )
        self.assertEqual(exact_data_plan.max_slot_bytes, 64 * (1 << 30))

        # Plan compiler rejects > 64 GiB input tensor even when 0 tokens are sent to peers.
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

        with self.assertRaisesRegex(RuntimeError, "64 GiB"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=1,
                input_split_sizes_per_rank=[[exact_64gib_tokens + 1]],
                output_split_sizes_per_rank=[[exact_64gib_tokens + 1]],
                dst_index_per_rank=[[0]],
                src_indices_per_rank=[[[0]]],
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

        # 2. Exact 16 GiB LSE boundary compiles cleanly (H=128, fp64 -> 1024 B/token -> 16,777,216 tokens);
        # data tb=16B takes 256 MiB << 64 GiB, isolating the 16 GiB LSE bound.
        lse_row_bytes = 128 * 8  # 1024 B
        exact_16gib_lse_tokens = (16 * (1 << 30)) // lse_row_bytes  # 16,777,216 tokens
        exact_lse_plan = magi_attn_comm_symm.compile_group_cast_plan(
            rank=0,
            world_size=1,
            input_split_sizes_per_rank=[[exact_16gib_lse_tokens]],
            output_split_sizes_per_rank=[[exact_16gib_lse_tokens]],
            dst_indices_per_rank=[[[0]]],
            src_index_per_rank=[[0]],
            input_tb=[16],
            num_heads=128,
            lse_elem_bytes=8,
        )
        self.assertEqual(
            exact_lse_plan.max_slot_bytes,
            16 * (1 << 30) + exact_16gib_lse_tokens * 16,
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

        # Invalid LSE parameters (H=0, H=129, lse_elem_bytes=2, has_lse=False with H=4)
        lse_error_cases: list[tuple[int, int, str]] = [
            (0, 4, r"LSE num_heads must be in \[1, 128\]"),
            (129, 4, r"LSE num_heads must be in \[1, 128\]"),
            (4, 2, r"LSE element size must be 4"),
            (4, 0, r"num_heads and lse_elem_bytes must both be 0"),
        ]
        for bad_h, bad_eb, err_pattern in lse_error_cases:
            with self.assertRaisesRegex(RuntimeError, err_pattern):
                magi_attn_comm_symm.compile_group_cast_plan(
                    rank=0,
                    world_size=1,
                    input_split_sizes_per_rank=[[4]],
                    output_split_sizes_per_rank=[[4]],
                    dst_indices_per_rank=[[[0]]],
                    src_index_per_rank=[[0]],
                    input_tb=[16],
                    num_heads=bad_h,
                    lse_elem_bytes=bad_eb,
                )
            with self.assertRaisesRegex(RuntimeError, err_pattern):
                magi_attn_comm_symm.compile_group_reduce_plan(
                    rank=0,
                    world_size=1,
                    input_split_sizes_per_rank=[[4]],
                    output_split_sizes_per_rank=[[4]],
                    dst_index_per_rank=[[0]],
                    src_indices_per_rank=[[[0]]],
                    input_tb=[16],
                    num_heads=bad_h,
                    lse_elem_bytes=bad_eb,
                )

        # Right-padded dst_index == ws with non-zero split size must fail.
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

        # Non-tail dst_index == ws followed by valid dst_index must fail.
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

        # Duplicate rank in dst_indices or src_indices must fail.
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

        # Mismatched total token sum between sender and receiver must fail fast.
        with self.assertRaisesRegex(RuntimeError, "Mismatched total token count"):
            magi_attn_comm_symm.compile_group_cast_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[334, 777], []],
                output_split_sizes_per_rank=[[1110], [334]],
                dst_indices_per_rank=[[[0, 1], [0]], []],
                src_index_per_rank=[[0], [0]],
                input_tb=[128],
            )

        with self.assertRaisesRegex(RuntimeError, "Mismatched total token count"):
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=0,
                world_size=2,
                input_split_sizes_per_rank=[[1110], [334]],
                output_split_sizes_per_rank=[[334, 777], []],
                dst_index_per_rank=[[0], [0]],
                src_indices_per_rank=[[[0, 1], [0]], []],
                input_tb=[128],
            )

    def test_compile_group_reduce_plan_dynamic_macro_chunk_scaling_and_coalescing(
        self,
    ) -> None:
        # Multi-GiB staging (12 GiB across 7 remote peers + self) must dynamically scale
        # macro_chunk_tokens so receiver macro-chunk slots stay <= kMaxReduceMacroChunks (2048).
        ws = 8
        toks_per_peer = (
            393_216  # 393,216 * 4096 B = 1.5 GiB/peer -> 12 GiB total staging on rank 0
        )
        in_splits = [
            [toks_per_peer if dst == 0 else 0 for dst in range(ws)] for _ in range(ws)
        ]
        dst_idx = [list(range(ws)) for _ in range(ws)]
        out_splits = [[toks_per_peer] if r == 0 else [] for r in range(ws)]
        src_idxs = [[list(range(ws))] if r == 0 else [] for r in range(ws)]
        tb = [4096]

        for r in range(ws):
            plan = magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_index_per_rank=dst_idx,
                src_indices_per_rank=src_idxs,
                input_tb=tb,
                comm_tb=tb,
                output_tb=tb,
            )
            self.assertGreaterEqual(plan.max_slot_bytes, ws * toks_per_peer * tb[0])

        # Fragmented 2048-split all-to-all must group receiver staging per source rank without inflating slot size.
        frag_splits = 256
        in_frag = [[3] * (frag_splits * (ws - 1)) for _ in range(ws)]
        dst_frag = [
            [(r + 1 + step) % ws for _ in range(frag_splits) for step in range(ws - 1)]
            for r in range(ws)
        ]
        out_frag = [[3] * (frag_splits * (ws - 1)) for _ in range(ws)]
        src_frag = [
            [
                [(r - 1 - step) % ws]
                for _ in range(frag_splits)
                for step in range(ws - 1)
            ]
            for r in range(ws)
        ]
        frag_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_frag,
            output_split_sizes_per_rank=out_frag,
            dst_index_per_rank=dst_frag,
            src_indices_per_rank=src_frag,
            input_tb=[2048],
            comm_tb=[2048],
            output_tb=[2048],
        )
        self.assertGreaterEqual(
            frag_plan.max_slot_bytes, frag_splits * (ws - 1) * 3 * 2048
        )

    def test_compile_group_reduce_plan_asymmetric_fanout_per_peer_macro_chunk_bound(
        self,
    ) -> None:
        # Asymmetric 1-to-7 fan-out where rank 0 sends 2 GiB to each of ranks 1..7 (14 GiB total
        # outgoing on rank 0 while each receiver only has 1 remote source) must bound per-peer
        # macro-chunks to <= 256 so sender send_macro_chunks stays <= 2048 on rank 0.
        ws = 8
        toks_per_dst = 524_288  # 524,288 * 4096 B = 2 GiB per destination rank
        in_splits = [
            [toks_per_dst for dst in range(1, ws)] if r == 0 else [] for r in range(ws)
        ]
        dst_idx = [list(range(1, ws)) if r == 0 else [] for r in range(ws)]
        out_splits = [[] if r == 0 else [toks_per_dst] for r in range(ws)]
        src_idxs = [[] if r == 0 else [[0]] for r in range(ws)]
        tb = [4096]

        for r in range(ws):
            plan = magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_index_per_rank=dst_idx,
                src_indices_per_rank=src_idxs,
                input_tb=tb,
                comm_tb=tb,
                output_tb=tb,
            )
            self.assertGreaterEqual(plan.max_slot_bytes, toks_per_dst * tb[0])

    def test_compile_group_reduce_plan_multimem_eligibility_and_rank_uniformity(
        self,
    ) -> None:
        det_param = inspect.signature(group_reduce).parameters["deterministic"]
        self.assertIs(det_param.default, False)
        self.assertEqual(det_param.kind, inspect.Parameter.KEYWORD_ONLY)

        # 1. ws=1 and LSE plans never enable multimem.
        ws1_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=1,
            input_split_sizes_per_rank=[[16]],
            output_split_sizes_per_rank=[[16]],
            dst_index_per_rank=[[0]],
            src_indices_per_rank=[[[0]]],
            input_tb=[128],
        )
        self.assertFalse(ws1_plan.can_use_multimem)
        self.assertEqual(ws1_plan.total_mm_tokens, 0)

        lse_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=4,
            input_split_sizes_per_rank=[[16] * 4 for _ in range(4)],
            output_split_sizes_per_rank=[[16] for _ in range(4)],
            dst_index_per_rank=[list(range(4)) for _ in range(4)],
            src_indices_per_rank=[[list(range(4))] for _ in range(4)],
            input_tb=[128],
            num_heads=4,
            lse_elem_bytes=4,
        )
        self.assertFalse(lse_plan.can_use_multimem)

        # 2. Pure 1-source all-to-all disables multimem.
        ws = 8
        a2a_in = [[64] * (ws - 1) for _ in range(ws)]
        a2a_dst = [[d for d in range(ws) if d != r] for r in range(ws)]
        a2a_out = [[64] * (ws - 1) for _ in range(ws)]
        a2a_src = [[[s] for s in range(ws) if s != r] for r in range(ws)]
        for r in range(ws):
            p_a2a = magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=a2a_in,
                output_split_sizes_per_rank=a2a_out,
                dst_index_per_rank=a2a_dst,
                src_indices_per_rank=a2a_src,
                input_tb=[4096],
            )
            self.assertFalse(p_a2a.can_use_multimem)
            self.assertEqual(p_a2a.total_mm_tokens, 0)

        # 3. 8-way symmetric fanin (64 MiB/peer) and 7->1 single-owner fanin (64 MiB):
        #    verify rank-uniformity of can_use_multimem and mm_defer_prefer_unicast_ce across all 8 ranks.
        toks_64m = (64 * 1024 * 1024) // 4096
        sym_in = [[toks_64m] * (ws - 1) for _ in range(ws)]
        sym_dst = [[d for d in range(ws) if d != r] for r in range(ws)]
        sym_out = [[toks_64m] for _ in range(ws)]
        sym_src = [[[s for s in range(ws) if s != r]] for r in range(ws)]
        sym_plans = [
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=sym_in,
                output_split_sizes_per_rank=sym_out,
                dst_index_per_rank=sym_dst,
                src_indices_per_rank=sym_src,
                input_tb=[4096],
            )
            for r in range(ws)
        ]
        for r, p in enumerate(sym_plans):
            self.assertTrue(p.can_use_multimem, msg=f"rank={r}")
            self.assertTrue(p.mm_can_use_ce, msg=f"rank={r}")
            self.assertTrue(p.mm_defer_prefer_unicast_ce, msg=f"rank={r}")
            self.assertFalse(p.mm_prefer_direct_symm_out, msg=f"rank={r}")
            self.assertEqual(p.total_mm_tokens, ws * toks_64m)

        skew_in = [[] if r == 0 else [toks_64m] for r in range(ws)]
        skew_dst = [[] if r == 0 else [0] for r in range(ws)]
        skew_out = [[toks_64m] if r == 0 else [] for r in range(ws)]
        skew_src = [[list(range(1, ws))] if r == 0 else [] for r in range(ws)]
        skew_plans = [
            magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=skew_in,
                output_split_sizes_per_rank=skew_out,
                dst_index_per_rank=skew_dst,
                src_indices_per_rank=skew_src,
                input_tb=[4096],
            )
            for r in range(ws)
        ]
        for r, p in enumerate(skew_plans):
            self.assertTrue(p.can_use_multimem, msg=f"rank={r}")
            self.assertFalse(p.mm_defer_prefer_unicast_ce, msg=f"rank={r}")
            self.assertFalse(p.mm_prefer_direct_symm_out, msg=f"rank={r}")
            self.assertEqual(p.total_mm_tokens, toks_64m)

        # 4. Mixed 0 + 1 + K-source splits and large sparse K=2 density guard on ws=8.
        mix_out = [[5, 7, 9] if r == 0 else [4] for r in range(ws)]
        mix_src = [
            [[], [1], [1, 2, 3]] if r == 0 else [[(r + 1) % ws, (r + 2) % ws]]
            for r in range(ws)
        ]
        mix_in, mix_dst = _build_reduce_sender_from_owner_splits(ws, mix_out, mix_src)
        for r in range(ws):
            p_mix = magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=mix_in,
                output_split_sizes_per_rank=mix_out,
                dst_index_per_rank=mix_dst,
                src_indices_per_rank=mix_src,
                input_tb=[256],
            )
            self.assertTrue(p_mix.can_use_multimem)
            self.assertEqual(p_mix.total_mm_tokens, 9 + (ws - 1) * 4)

        sparse_toks = (8 * 1024 * 1024) // 4096
        sp_out = [[sparse_toks] for _ in range(ws)]
        sp_src = [[[r, (r + 1) % ws]] for r in range(ws)]
        sp_in, sp_dst = _build_reduce_sender_from_owner_splits(ws, sp_out, sp_src)
        for r in range(ws):
            p_sp = magi_attn_comm_symm.compile_group_reduce_plan(
                rank=r,
                world_size=ws,
                input_split_sizes_per_rank=sp_in,
                output_split_sizes_per_rank=sp_out,
                dst_index_per_rank=sp_dst,
                src_indices_per_rank=sp_src,
                input_tb=[4096],
            )
            self.assertFalse(p_sp.can_use_multimem)

        # 5. Unbalanced 4-segment block_causal backward on ws=8:
        #    every active multi-source segment has fan-in <= 2 and idle ranks, so rank-uniform
        #    traffic cost model selects point-to-point direct_symm_out across all 4 segments.
        seg_toks = 2048
        num_segs = 4
        chunks_per_seg = ws // num_segs
        for seg in range(num_segs):
            c_lo = max(1, seg * chunks_per_seg)
            c_hi = (seg + 1) * chunks_per_seg
            bc_out: list[list[int]] = []
            bc_src: list[list[list[int]]] = []
            for owner in range(ws):
                srcs = [
                    src
                    for src in range(ws)
                    if src > owner and c_lo <= ((src - owner) % ws) < c_hi
                ]
                if srcs:
                    bc_out.append([seg_toks])
                    bc_src.append([srcs])
                else:
                    bc_out.append([])
                    bc_src.append([])
            bc_in, bc_dst = _build_reduce_sender_from_owner_splits(ws, bc_out, bc_src)
            seg_plans = [
                magi_attn_comm_symm.compile_group_reduce_plan(
                    rank=r,
                    world_size=ws,
                    input_split_sizes_per_rank=bc_in,
                    output_split_sizes_per_rank=bc_out,
                    dst_index_per_rank=bc_dst,
                    src_indices_per_rank=bc_src,
                    input_tb=[4096],
                )
                for r in range(ws)
            ]
            for r, p_bc in enumerate(seg_plans):
                if p_bc.can_use_multimem:
                    self.assertTrue(
                        p_bc.mm_prefer_direct_symm_out,
                        msg=f"seg={seg} rank={r}",
                    )

    def test_group_cast_input_ready_event_rejects_non_symm_backends(self) -> None:
        import torch

        dummy = torch.empty((4, 16))
        fake_ev = torch.cuda.Event()
        for env_val in ("0", "1"):
            with switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", env_val):
                with self.assertRaisesRegex(
                    ValueError,
                    "input_ready_event is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm",
                ):
                    group_cast(
                        input=dummy,
                        output=None,
                        input_split_sizes=[4],
                        output_split_sizes=[4],
                        dst_indices=[[0]],
                        src_index=[0],
                        group=None,  # type: ignore[arg-type]
                        input_ready_event=fake_ev,
                    )

    def test_multi_tensor_list_rejects_a2av_and_hier_backends(self) -> None:
        import torch

        t0 = torch.empty((4, 16))
        t1 = torch.empty((4, 8))
        for native_val, hier_val in (("0", "0"), ("0", "1"), ("symm", "1")):
            with switch_env(
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": native_val,
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": hier_val,
                }
            ):
                with self.assertRaisesRegex(
                    NotImplementedError, "Multi-tensor list input/output"
                ):
                    group_cast(
                        input=[t0, t1],
                        output=None,
                        input_split_sizes=[4],
                        output_split_sizes=[4],
                        dst_indices=[[0]],
                        src_index=[0],
                        group=None,  # type: ignore[arg-type]
                    )
                with self.assertRaisesRegex(
                    NotImplementedError, "Multi-tensor list input/output"
                ):
                    group_reduce(
                        input=[t0, t1],
                        output=None,
                        input_split_sizes=[4],
                        output_split_sizes=[4],
                        dst_index=[0],
                        src_indices=[[0]],
                        group=None,  # type: ignore[arg-type]
                        acc_reduce=False,
                    )

    def test_compile_group_reduce_plan_direct_chunk_tasks(self) -> None:
        ws = 4
        # 1. Single-group and multi-group plans without LSE emit direct_chunk_tasks scaled by num_groups.
        in_splits = [[16] * ws for _ in range(ws)]
        dst_idx = [list(range(ws)) for _ in range(ws)]
        out_splits = [[16] * ws for _ in range(ws)]
        src_idxs = [[[s] for s in range(ws)] for _ in range(ws)]

        p_1g = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_idx,
            src_indices_per_rank=src_idxs,
            input_tb=[4096],
            comm_tb=[4096],
            output_tb=[4096],
        )
        p_2g = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_idx,
            src_indices_per_rank=src_idxs,
            input_tb=[8192, 8192],
            comm_tb=[4096, 4096],
            output_tb=[4096, 4096],
            requires_dtype_cast=True,
        )
        self.assertEqual(p_1g.num_direct_chunk_tasks, 8)
        self.assertEqual(p_2g.num_direct_chunk_tasks, 16)

        # 2. Plans with LSE omit direct_chunk_tasks because LSE requires log-sum-exp reduction.
        p_lse = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=in_splits,
            output_split_sizes_per_rank=out_splits,
            dst_index_per_rank=dst_idx,
            src_indices_per_rank=src_idxs,
            input_tb=[4096],
            num_heads=8,
            lse_elem_bytes=4,
        )
        self.assertEqual(p_lse.num_direct_chunk_tasks, 0)

        # 3. Idle sender rank (0 outgoing tokens) has 0 direct_chunk_tasks while active senders have > 0.
        skew_in = [[] if r == 0 else [32] for r in range(ws)]
        skew_dst = [[] if r == 0 else [0] for r in range(ws)]
        skew_out = [[32] if r == 0 else [] for r in range(ws)]
        skew_src = [[list(range(1, ws))] if r == 0 else [] for r in range(ws)]
        p_idle = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=ws,
            input_split_sizes_per_rank=skew_in,
            output_split_sizes_per_rank=skew_out,
            dst_index_per_rank=skew_dst,
            src_indices_per_rank=skew_src,
            input_tb=[4096],
        )
        p_sender = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=1,
            world_size=ws,
            input_split_sizes_per_rank=skew_in,
            output_split_sizes_per_rank=skew_out,
            dst_index_per_rank=skew_dst,
            src_indices_per_rank=skew_src,
            input_tb=[4096],
        )
        self.assertEqual(p_idle.num_direct_chunk_tasks, 0)
        self.assertGreater(p_sender.num_direct_chunk_tasks, 0)


class TestGrpCollSymmHandleAndArg(TestCase):
    """Pure-Python host unit tests for GrpCollSymmHandle and SymmGroupCollectiveArg."""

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

        # Notify/wait peer-set symmetry and self-route checks across all ranks.
        for r in range(ws):
            self.assertEqual(handle.has_self_target(r), handle.has_self_source(r))
            self.assertEqual(handle.has_self_target(r), ws == 1)
            self.assertEqual(handle.reduce_notify_ranks(r), handle.cast_wait_ranks(r))
            self.assertEqual(handle.reduce_wait_ranks(r), handle.cast_notify_ranks(r))
            for peer in range(ws):
                if peer == r:
                    continue
                self.assertEqual(
                    peer in handle.cast_notify_ranks(r),
                    r in handle.cast_wait_ranks(peer),
                )
                self.assertEqual(
                    peer in handle.reduce_notify_ranks(r),
                    r in handle.reduce_wait_ranks(peer),
                )

        # Multi-split multicast + 0-dest gap + 0-token + right-padded route symmetry.
        multi_in: list[list[int]] = []
        multi_dsts: list[list[list[int]]] = []
        for r in range(ws):
            dst_a = (r + 1) % ws
            all_peers = list(range(ws))
            multi_in.append([10, 0, 12, 5, 7])
            multi_dsts.append([all_peers, [dst_a], all_peers, [], [dst_a]])
        multi_out, multi_src = _build_cast_routing_from_sender_splits(
            ws, multi_in, multi_dsts, interleave_sources=True
        )
        padded_multi_out = [s + [0, 0] for s in multi_out]
        padded_multi_src = [idx + [ws, ws] for idx in multi_src]
        multi_handle = GrpCollSymmHandle(
            num_tokens=sum(multi_in[0]),
            num_recv_tokens=sum(multi_out[0]),
            input_split_sizes_per_rank=multi_in,
            output_split_sizes_per_rank=padded_multi_out,
            dst_indices_per_rank=multi_dsts,
            src_index_per_rank=padded_multi_src,
        )
        for r in range(ws):
            expected_remote = tuple(p for p in range(ws) if p != r)
            self.assertTrue(multi_handle.has_self_target(r))
            self.assertTrue(multi_handle.has_self_source(r))
            self.assertEqual(multi_handle.cast_notify_ranks(r), expected_remote)
            self.assertEqual(multi_handle.cast_wait_ranks(r), expected_remote)
            self.assertEqual(multi_handle.reduce_notify_ranks(r), expected_remote)
            self.assertEqual(multi_handle.reduce_wait_ranks(r), expected_remote)
        for bad_rank in (-1, ws):
            with self.assertRaises(ValueError):
                multi_handle.cast_notify_ranks(bad_rank)
            with self.assertRaises(ValueError):
                multi_handle.cast_wait_ranks(bad_rank)

        # O(1) cached-handle structural guards enforce world_size, num_tokens, and split counts
        # (including right-padded (0, ws) tails) without per-segment O(N) iteration.
        self.assertEqual(
            multi_handle.check_cached_cast_contract(
                rank=0,
                world_size=ws,
                in_tokens=sum(multi_in[0]),
                num_in_splits=len(multi_in[0]),
                num_dst_indices=len(multi_dsts[0]),
                num_out_splits=len(padded_multi_out[0]),
                num_src_index=len(padded_multi_src[0]),
            ),
            sum(multi_out[0]),
        )
        self.assertEqual(
            multi_handle.check_cached_reduce_contract(
                rank=0,
                world_size=ws,
                num_in_splits=len(padded_multi_out[0]),
                num_dst_index=len(padded_multi_src[0]),
                num_out_splits=len(multi_in[0]),
                num_src_indices=len(multi_dsts[0]),
            ),
            (sum(multi_out[0]), sum(multi_in[0])),
        )
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            multi_handle.check_cached_cast_contract(
                rank=0,
                world_size=ws,
                in_tokens=sum(multi_in[0]) + 1,
                num_in_splits=len(multi_in[0]),
                num_dst_indices=len(multi_dsts[0]),
                num_out_splits=len(padded_multi_out[0]),
                num_src_index=len(padded_multi_src[0]),
            )
        if len(multi_out[0]) > 0:
            with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
                multi_handle.check_cached_cast_contract(
                    rank=0,
                    world_size=ws,
                    in_tokens=sum(multi_in[0]),
                    num_in_splits=len(multi_in[0]),
                    num_dst_indices=len(multi_dsts[0]),
                    num_out_splits=len(multi_out[0]) - 1,
                    num_src_index=len(multi_src[0]) - 1,
                )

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

    def issue_group_cast(
        self,
        rank: int,
        buf_idx: int,
        handle: GrpCollSymmHandle,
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

        remote_notify_ranks = handle.cast_notify_ranks(rank)
        remote_wait_ranks = handle.cast_wait_ranks(rank)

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
            if remote_notify_ranks:
                d_node = self._add_stream_op(
                    rank, comm_s, f"{op_label}:phase_d_e{prev_e}"
                )
                for dst in remote_notify_ranks:
                    self.pending_memop_waits.append(
                        ("released_from", (rank, buf_idx, s, dst), prev_e, d_node)
                    )

        if kb is not None:
            arr_node = self._add_stream_op(rank, comm_s, f"{op_label}:kb_arrive")
            kb.arrive_nodes.append(arr_node)
            if kb.reset_node is not None:
                self.kb_reset_arrive_pairs.append((kb.reset_node, arr_node))

        send_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_e_send")
        self.cast_send_nodes[(rank, buf_idx, op_label)] = send_node
        if handle.has_self_target(rank):
            self.slot_epoch_writers.append((rank, buf_idx, s, e, send_node))
        for dst in remote_notify_ranks:
            self.slot_epoch_writers.append((dst, buf_idx, s, e, send_node))
            notify_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:notify_dst{dst}_e{e}"
            )
            self._record_signal(
                self.data_ready_history,
                (dst, buf_idx, s, rank),
                e,
                notify_node,
                "data_ready",
            )

        if remote_wait_ranks:
            f_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_f_e{e}")
            for src in remote_wait_ranks:
                self.pending_memop_waits.append(
                    ("data_ready", (rank, buf_idx, s, src), e, f_node)
                )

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
                remote_wait_ranks=remote_wait_ranks,
            )
            if not async_op:
                self.wait_cast_result(res)
            return res

        copy_node = self._add_stream_op(rank, comm_s, f"{op_label}:copy_out")
        self.slot_epoch_consumer_done[(rank, buf_idx, s, e)] = copy_node
        self._emit_release_on_stream(
            rank, comm_s, buf_idx, s, e, op_label, "copy", remote_wait_ranks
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
            remote_wait_ranks=remote_wait_ranks,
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
        handle: GrpCollSymmHandle,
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

        remote_notify_ranks = handle.reduce_notify_ranks(rank)
        remote_wait_ranks = handle.reduce_wait_ranks(rank)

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
            if remote_notify_ranks:
                d_node = self._add_stream_op(
                    rank, comm_s, f"{op_label}:phase_d_e{prev_e}"
                )
                for dst in remote_notify_ranks:
                    self.pending_memop_waits.append(
                        ("released_from", (rank, buf_idx, s, dst), prev_e, d_node)
                    )

        if kb is not None:
            arr_node = self._add_stream_op(rank, comm_s, f"{op_label}:kb_arrive")
            kb.arrive_nodes.append(arr_node)
            if kb.reset_node is not None:
                self.kb_reset_arrive_pairs.append((kb.reset_node, arr_node))

        send_node = self._add_stream_op(rank, comm_s, f"{op_label}:phase_e_send")
        if handle.has_self_source(rank):
            self.slot_epoch_writers.append((rank, buf_idx, s, e, send_node))
        for dst in remote_notify_ranks:
            self.slot_epoch_writers.append((dst, buf_idx, s, e, send_node))
            notify_node = self._add_stream_op(
                rank, comm_s, f"{op_label}:notify_dst{dst}_e{e}"
            )
            self._record_signal(
                self.data_ready_history,
                (dst, buf_idx, s, rank),
                e,
                notify_node,
                "data_ready",
            )

        ev_sent_node = self.stream_tail[(rank, comm_s)]
        self.ev_sent[(rank, buf_idx)] = ev_sent_node

        red_wait = self._add_stream_op(rank, "reduce", f"{op_label}:ev_sent_wait")
        self._add_edge(ev_in, red_wait)
        self._add_edge(ev_sent_node, red_wait)
        if remote_wait_ranks:
            f_node = self._add_stream_op(rank, "reduce", f"{op_label}:phase_f_e{e}")
            self.reduce_phase_f_nodes[(rank, buf_idx, op_label)] = f_node
            for src in remote_wait_ranks:
                self.pending_memop_waits.append(
                    ("data_ready", (rank, buf_idx, s, src), e, f_node)
                )

        owner_node = self._add_stream_op(rank, "reduce", f"{op_label}:owner_kernel")
        self.slot_epoch_consumer_done[(rank, buf_idx, s, e)] = owner_node

        self._emit_release_on_stream(
            rank, "reduce", buf_idx, s, e, op_label, "red", remote_wait_ranks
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


def _make_simulated_stage_handles(
    ws: int,
    degree: int,
    pattern: str,
) -> list[GrpCollSymmHandle]:
    handles_by_stage: list[GrpCollSymmHandle] = []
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
        handles_by_stage.append(
            GrpCollSymmHandle(
                num_tokens=sum(in_splits[0]),
                num_recv_tokens=sum(out_splits[0]),
                input_split_sizes_per_rank=in_splits,
                output_split_sizes_per_rank=out_splits,
                dst_indices_per_rank=dst_indices,
                src_index_per_rank=src_index,
            )
        )
    return handles_by_stage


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
    handle_cache: dict[tuple[int, str], list[GrpCollSymmHandle]] = {}

    def _get_handles(d: int, pat: str) -> list[GrpCollSymmHandle]:
        key = (d, pat)
        if key not in handle_cache:
            handle_cache[key] = _make_simulated_stage_handles(ws, d, pat)
        return handle_cache[key]

    for step, (cur_degree, cur_pattern) in enumerate(steps_to_run):
        stage_handles = _get_handles(cur_degree, cur_pattern)

        def _lbl(base: str, _step: int = step) -> str:
            return base if _step == 0 else f"s{_step}_{base}"

        if no_overlap:
            for r in range(ws):
                res = sim.issue_group_cast(
                    r,
                    0,
                    stage_handles[0],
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
                        stage_handles[0],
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
                        stage_handles[0],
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
                    stage_handles[0],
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
                stage_handles[0],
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
                            stage_handles[ns],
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
                        stage_handles[ns],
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
                        stage_handles[st],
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
                        stage_handles[0],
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
                    stage_handles[cur_degree - 1],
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
                            stage_handles[ns],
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
                        stage_handles[st],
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
                    stage_handles[0],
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
                        stage_handles[0],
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
                            stage_handles[ns],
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
                                stage_handles[ns],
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
                        stage_handles[st],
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
                            stage_handles[st],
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

    def test_transfer_plan_requires_dtype_cast_and_non_constructible_types(
        self,
    ) -> None:
        same_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=2,
            input_split_sizes_per_rank=[[4], [4]],
            output_split_sizes_per_rank=[[4], [4]],
            dst_index_per_rank=[[0], [1]],
            src_indices_per_rank=[[[0]], [[1]]],
            input_tb=[128],
            comm_tb=[128],
            output_tb=[128],
            requires_dtype_cast=False,
        )
        self.assertFalse(same_plan.requires_dtype_cast)

        cast_plan = magi_attn_comm_symm.compile_group_reduce_plan(
            rank=0,
            world_size=2,
            input_split_sizes_per_rank=[[4], [4]],
            output_split_sizes_per_rank=[[4], [4]],
            dst_index_per_rank=[[0], [1]],
            src_indices_per_rank=[[[0]], [[1]]],
            input_tb=[64],
            comm_tb=[128],
            output_tb=[128],
            requires_dtype_cast=True,
        )
        self.assertTrue(cast_plan.requires_dtype_cast)

        for cls in (
            magi_attn_comm_symm.TransferPlan,
            magi_attn_comm_symm.PreStagedDescriptors,
            magi_attn_comm_symm.PooledCudaEvent,
        ):
            with self.assertRaises(TypeError):
                cls()

    def test_hierarchical_comm_check_flag_comb_and_contracts(self) -> None:
        import torch

        from magi_attention.dist_attn_runtime_mgr import check_flag_comb
        from magi_attention.magi_attn_ext import KernelBarrier

        base_flags = {
            "MAGI_ATTENTION_SDPA_BACKEND": "0",
            "MAGI_ATTENTION_FA4_BACKEND": "0",
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_DETERMINISTIC_MODE": "0",
            "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "0",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0",
            "MAGI_ATTENTION_CATGQA": "0",
            "MAGI_ATTENTION_BWD_PACK_FACTOR": "1",
            "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
            "MAGI_ATTENTION_QO_COMM": "0",
            "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        }

        with switch_env({**base_flags, "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            check_flag_comb()

            dummy = torch.empty((4, 16))
            with self.assertRaisesRegex(ValueError, "zero_copy=True"):
                group_cast(
                    input=dummy,
                    output=None,
                    input_split_sizes=[4],
                    output_split_sizes=[4],
                    dst_indices=[[0]],
                    src_index=[0],
                    group=None,  # type: ignore[arg-type]
                    zero_copy=True,
                )
            with self.assertRaisesRegex(ValueError, "input_ready_event"):
                group_cast(
                    input=dummy,
                    output=dummy.clone(),
                    input_split_sizes=[4],
                    output_split_sizes=[4],
                    dst_indices=[[0]],
                    src_index=[0],
                    group=None,  # type: ignore[arg-type]
                    input_ready_event=torch.cuda.Event(),
                )
            with self.assertRaisesRegex(AssertionError, "kernel_barrier"):
                group_cast(
                    input=dummy,
                    output=dummy.clone(),
                    input_split_sizes=[4],
                    output_split_sizes=[4],
                    dst_indices=[[0]],
                    src_index=[0],
                    group=None,  # type: ignore[arg-type]
                    kernel_barrier=KernelBarrier(1),
                )
            with self.assertRaisesRegex(AssertionError, "kernel_barrier"):
                group_reduce(
                    input=dummy,
                    output=dummy.clone(),
                    input_split_sizes=[4],
                    output_split_sizes=[4],
                    dst_index=[0],
                    src_indices=[[0]],
                    group=None,  # type: ignore[arg-type]
                    acc_reduce=True,
                    kernel_barrier=KernelBarrier(1),
                )

        with switch_env({**base_flags, "MAGI_ATTENTION_NATIVE_GRPCOLL": "1"}):
            with self.assertRaisesRegex(
                AssertionError,
                "Hierarchical comm is not compatible with native grpcoll V1",
            ):
                check_flag_comb()

        with switch_env(
            {
                **base_flags,
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            }
        ):
            with self.assertRaisesRegex(AssertionError, "CUDA_DEVICE_MAX_CONNECTIONS"):
                check_flag_comb()

        with switch_env(
            {
                **base_flags,
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_QO_COMM": "1",
            }
        ):
            with self.assertRaisesRegex(AssertionError, "qo comm"):
                check_flag_comb()


def _run_a26_default_stream_worker(store_port_path: str, error_queue: Any) -> None:
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
    os.environ["MAGI_ATTENTION_NATIVE_GRPCOLL"] = "symm"
    try:
        tcp_port = int(Path(store_port_path).read_text(encoding="utf-8").strip())
        client_store = dist.TCPStore("127.0.0.1", tcp_port, 1, is_master=False)
        dist.init_process_group(
            backend="nccl",
            store=client_store,
            world_size=1,
            rank=0,
        )
        torch.cuda.set_device(0)
        from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr

        grpcoll_buffer_mgr.initialize(dist.distributed_c10d._get_default_group())
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(
            dist.distributed_c10d._get_default_group(),
            GrpCollBufferName.GroupReduceDefault,
        )
        symm_buf.ensure_direct_output_pool(4096)

        s_default = torch.cuda.default_stream()
        s_other = torch.cuda.Stream()

        def _count_wait_events(stream_ctx: torch.cuda.Stream) -> int:
            with (
                torch.cuda.stream(stream_ctx),
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof,
            ):
                symm_buf.ensure_direct_output_pool(4096)
            return sum(
                int(ev.count) for ev in prof.events() if ev.key == "cudaStreamWaitEvent"
            )

        with torch.cuda.stream(s_other):
            symm_buf.mark_direct_output_pool_consumed(s_default)
        assert _count_wait_events(s_default) == 0
        assert _count_wait_events(s_other) >= 1

        with torch.cuda.stream(s_other):
            symm_buf.native_buffer.mark_direct_output_pool_consumed(None)
        assert _count_wait_events(s_other) == 0
        assert _count_wait_events(s_default) >= 1
    except BaseException as exc:
        error_queue.put(repr(exc))
        raise
    finally:
        if dist.is_initialized():
            from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr

            grpcoll_buffer_mgr.release_group(dist.distributed_c10d._get_default_group())
            dist.destroy_process_group()


class TestGrpCollSymmBufferMgrAndStreamOwnership(TestCase):
    def test_derived_group_tracking_cascading_release_and_config_mismatch(self) -> None:
        mgr = GrpCollBufferMgr.__new__(GrpCollBufferMgr)
        GrpCollBufferMgr.__init__(mgr)
        parent_a = mock.Mock(spec=dist.ProcessGroup)
        parent_b = mock.Mock(spec=dist.ProcessGroup)
        child_only = mock.Mock(spec=dist.ProcessGroup)
        child_shared = mock.Mock(spec=dist.ProcessGroup)

        cfg_default = GrpCollConfig(num_sms=16, symm_num_slots=4)
        cfg_other = GrpCollConfig(num_sms=8, symm_num_slots=4)

        with switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"):
            mgr.initialize(group=parent_a, config=cfg_default)
            mgr.initialize(group=parent_b, config=cfg_default)

            mgr.ensure_derived_group_initialized(parent_a, child_only)
            mgr.ensure_derived_group_initialized(parent_a, child_shared)
            mgr.ensure_derived_group_initialized(parent_b, child_shared)
            self.assertTrue(mgr._is_initialized(child_only))
            self.assertTrue(mgr._is_initialized(child_shared))
            self.assertEqual(mgr.get_config(child_only), cfg_default)

            # Releasing parent_a cascades to child_only but keeps child_shared owned by parent_b.
            mgr.release_group(parent_a)
            self.assertFalse(mgr._is_initialized(parent_a))
            self.assertFalse(mgr._is_initialized(child_only))
            self.assertTrue(mgr._is_initialized(child_shared))

            # Releasing parent_b cascades to child_shared once no remaining parent owns it.
            mgr.release_group(parent_b)
            self.assertFalse(mgr._is_initialized(child_shared))

            # Manually pre-initialized derived group is validated but not cascade-released.
            child_manual = mock.Mock(spec=dist.ProcessGroup)
            mgr.initialize(group=parent_a, config=cfg_default)
            mgr.initialize(group=child_manual, config=cfg_default)
            mgr.ensure_derived_group_initialized(parent_a, child_manual)
            mgr.release_group(parent_a)
            self.assertTrue(mgr._is_initialized(child_manual))
            mgr.release_group(child_manual)

            # Re-initializing parent_a with a different config while child_only holds a stale
            # config raises RuntimeError rather than silently reusing mismatched buffers.
            mgr.initialize(group=parent_a, config=cfg_other)
            mgr.initialize(group=child_only, config=cfg_default)
            with self.assertRaisesRegex(RuntimeError, "does not match parent"):
                mgr.ensure_derived_group_initialized(parent_a, child_only)
            mgr.release_group(parent_a)
            mgr.release_group(child_only)

    @unittest.skipUnless(
        SYMM_GRPCOLL_AVAILABLE and torch.cuda.is_available(),
        "magi_attn_comm_symm and CUDA GPU required",
    )
    def test_mark_direct_output_pool_consumed_distinguishes_default_stream_from_omitted(
        self,
    ) -> None:
        tmp_dir = Path(__file__).resolve().parents[2] / ".agent-tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        port_file = tmp_dir / f"a26_port_{os.getpid()}.txt"
        master_store = dist.TCPStore(
            "127.0.0.1", 0, 1, is_master=True, wait_for_workers=False
        )
        port_file.write_text(str(master_store.port), encoding="utf-8")
        ctx = mp.get_context("spawn")
        err_q = ctx.SimpleQueue()
        proc = ctx.Process(
            target=_run_a26_default_stream_worker,
            args=(str(port_file), err_q),
        )
        try:
            proc.start()
            proc.join(timeout=60)
            self.assertEqual(
                proc.exitcode,
                0,
                msg=f"A2.6 GPU worker failed (exit={proc.exitcode}): {err_q.get() if not err_q.empty() else 'see stderr'}",
            )
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
            port_file.unlink(missing_ok=True)
            del master_store


if __name__ == "__main__":
    unittest.main()
