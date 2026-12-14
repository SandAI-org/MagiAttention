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
from magi_attention.comm.primitive.grpcoll._mgr import (
    GrpCollBufferMgr,
    grpcoll_buffer_mgr,
)
from magi_attention.comm.primitive.grpcoll._symm_buffer import SymmGrpCollBuffer
from magi_attention.common.enum import GrpCollBufferName
from magi_attention.dist_attn_runtime_mgr import check_flag_comb
from magi_attention.magi_attn_ext import KernelBarrier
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
ALL_OVERLAP_DEGREES: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]
_SlotKey = tuple[int, int, int]
_SignalCell = tuple[int, int, int, int]


def _as_tb(tb: int | list[int]) -> list[int]:
    return [tb] if isinstance(tb, int) else tb


def _transpose_splits(
    ws: int,
    splits: list[list[int]],
    peer_sets: list[list[list[int]]],
    interleave: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    streams: list[list[list[int]]] = [[[] for _ in range(ws)] for _ in range(ws)]
    for outer in range(ws):
        for sz, peers in zip(splits[outer], peer_sets[outer]):
            for inner in peers:
                streams[inner][outer].append(sz)
    splits_out, peers_out = [], []
    for row in range(ws):
        if not interleave:
            pairs = [(sz, col) for col in range(ws) for sz in streams[row][col]]
        else:
            max_len = max((len(s) for s in streams[row]), default=0)
            pairs = [
                (streams[row][(row + off) % ws][i], (row + off) % ws)
                for i in range(max_len)
                for off in range(ws)
                if i < len(streams[row][(row + off) % ws])
            ]
        splits_out.append([sz for sz, _ in pairs])
        peers_out.append([col for _, col in pairs])
    return splits_out, peers_out


def _plan_opts(
    c_tb: int | list[int] | None = None,
    o_tb: int | list[int] | None = None,
    nh: int = 0,
    eb: int = 0,
    req_cast: bool | None = None,
) -> dict[str, Any]:
    opt: dict[str, Any] = {}
    if c_tb is not None:
        opt["comm_tb"] = _as_tb(c_tb)
    if o_tb is not None:
        opt["output_tb"] = _as_tb(o_tb)
    if req_cast is not None:
        opt["requires_dtype_cast"] = req_cast
    if nh or eb:
        opt.update(num_heads=nh, lse_elem_bytes=eb)
    return opt


def _compile_cast(ws: int, *route_and_tb: Any, rank: int = 0, **kw: Any) -> Any:
    in_s, out_s, dst_s, src_i, in_tb = route_and_tb
    return magi_attn_comm_symm.compile_group_cast_plan(
        rank, ws, in_s, out_s, dst_s, src_i, _as_tb(in_tb), **_plan_opts(**kw)
    )


def _compile_reduce(ws: int, *route_and_tb: Any, rank: int = 0, **kw: Any) -> Any:
    in_s, out_s, dst_i, src_s, in_tb = route_and_tb
    return magi_attn_comm_symm.compile_group_reduce_plan(
        rank, ws, in_s, out_s, dst_i, src_s, _as_tb(in_tb), **_plan_opts(**kw)
    )


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmUnit(TestCase):
    """Pure-CPU compiler input, overflow, and validation unit tests for grpcoll_symm."""

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_mla_fused_320_cast_and_unequal_reduce(self, ws: int) -> None:
        in_s = [[4] for _ in range(ws)]
        dst_s = [[[(r + 1) % ws]] for r in range(ws)]
        out_s, src_i = _transpose_splits(ws, in_s, dst_s)

        for tb in ([320], [192, 128]):
            plan = _compile_cast(ws, in_s, out_s, dst_s, src_i, tb)
            self.assertTrue(plan.max_slot_bytes > 0 and plan.max_slot_bytes % 4096 == 0)

        red_in, red_dst = _transpose_splits(ws, in_s, dst_s)
        u_red = _compile_reduce(ws, red_in, in_s, red_dst, dst_s, [192, 128])
        self.assertTrue(u_red.max_slot_bytes > 0 and u_red.max_slot_bytes % 4096 == 0)

        all_r = list(range(ws))
        fan3 = _compile_reduce(
            ws,
            [[8] * ws] * ws,
            [[8]] * ws,
            [all_r] * ws,
            [[all_r]] * ws,
            [384, 256, 128],
            c_tb=[192, 128, 64],
            o_tb=[192, 128, 64],
            req_cast=True,
        )
        self.assertTrue(fan3.max_slot_bytes > 0 and fan3.max_slot_bytes % 4096 == 0)
        self.assertEqual(fan3.num_direct_chunk_tasks, 0)

        for in_tb, c_tb, o_tb, nh, eb, pat in (
            ([192, 128], None, None, 4, 4, "identical"),
            ([192, 256], [192, 128], [192, 128], 0, 0, "dtype ratio"),
            ([384, 256], [192, 128], [192, 256], 0, 0, "dtype ratio"),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                _compile_reduce(
                    ws,
                    red_in,
                    in_s,
                    red_dst,
                    dst_s,
                    in_tb,
                    c_tb=c_tb,
                    o_tb=o_tb,
                    nh=nh,
                    eb=eb,
                )

    def test_per_dtype_tb_alignment_and_mixed_precision_reduce(self) -> None:
        splits, peers, peer_sets = [[40], [40]], [[1], [0]], [[[1]], [[0]]]
        for in_tb, c_tb, o_tb, err_pat in (
            (16, 8, 16, "comm_tb"),
            (8, 16, 16, "input_tb"),
            (16, 16, 24, "output_tb"),
        ):
            with self.assertRaisesRegex(RuntimeError, err_pat):
                _compile_reduce(
                    2, splits, splits, peers, peer_sets, in_tb, c_tb=c_tb, o_tb=o_tb
                )

        with self.assertRaisesRegex(RuntimeError, "group_cast"):
            _compile_cast(
                2, [[4], [4]], [[4], [4]], peer_sets, peers, 32, c_tb=16, o_tb=32
            )

    def test_overflow_rejection_64gib_data_and_16gib_lse(self) -> None:
        tb = 1 << 20
        g64, g33 = (64 * (1 << 30)) // tb, (33 * (1 << 30)) // tb
        p64 = _compile_cast(1, [[g64]], [[g64]], [[[0]]], [[0]], tb)
        self.assertEqual(p64.max_slot_bytes, 64 * (1 << 30))
        l16 = (16 * (1 << 30)) // (128 * 8)
        p_lse = _compile_cast(1, [[l16]], [[l16]], [[[0]]], [[0]], 16, nh=128, eb=8)
        self.assertEqual(p_lse.max_slot_bytes, 16 * (1 << 30) + l16 * 16)

        lse_kw = {"nh": 128, "eb": 8}
        for pat, fn, args, kw in (
            ("64 GiB", _compile_cast, (1, [[g64 + 1]], [[]], [[[]]], [[]], tb), {}),
            (
                "64 GiB",
                _compile_reduce,
                (1, [[g64 + 1]], [[g64 + 1]], [[0]], [[[0]]], tb),
                {},
            ),
            (
                "64 GiB",
                _compile_cast,
                (2, [[g33], []], [[], [g33]], [[[1]], []], [[], [0]], [tb, tb]),
                {},
            ),
            (
                "16 GiB",
                _compile_reduce,
                (1, [[l16 + 1]], [[l16 + 1]], [[0]], [[[0]]], 16),
                lse_kw,
            ),
            ("16 GiB", _compile_cast, (1, [[l16 + 1]], [[]], [[[]]], [[]], 16), lse_kw),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                fn(*args, **kw)

    def test_invalid_inputs_and_padding_validation(self) -> None:
        for bad_ws in (0, 9):
            with self.assertRaisesRegex(RuntimeError, "world_size"):
                _compile_cast(bad_ws, [], [], [], [], 16)

        for bad_h, bad_eb, pat in (
            (0, 4, r"LSE num_heads must be in \[1, 128\]"),
            (129, 4, r"LSE num_heads must be in \[1, 128\]"),
            (4, 2, r"LSE element size must be 4"),
            (4, 0, r"num_heads and lse_elem_bytes must both be 0"),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                _compile_cast(1, [[4]], [[4]], [[[0]]], [[0]], 16, nh=bad_h, eb=bad_eb)
            with self.assertRaisesRegex(RuntimeError, pat):
                _compile_reduce(
                    1, [[4]], [[4]], [[0]], [[[0]]], 16, nh=bad_h, eb=bad_eb
                )

        for fn, in_s, out_s, p_a, p_b, tb, pat in (
            (
                _compile_cast,
                [[2], []],
                [[], [2, 2]],
                [[[1, 1]], []],
                [[], [0, 0]],
                16,
                "Duplicate",
            ),
            (
                _compile_cast,
                [[334, 777], []],
                [[1110], [334]],
                [[[0, 1], [0]], []],
                [[0], [0]],
                128,
                "Mismatched total token count",
            ),
            (
                _compile_reduce,
                [[2], []],
                [[], []],
                [[2], []],
                [[], []],
                16,
                "Right-padded dst_index",
            ),
            (
                _compile_reduce,
                [[0, 2], []],
                [[], [2]],
                [[2, 1], []],
                [[], [[0]]],
                16,
                "right tail",
            ),
            (
                _compile_reduce,
                [[2], [2]],
                [[2], []],
                [[0], [0]],
                [[[0, 0]], []],
                16,
                "Duplicate",
            ),
            (
                _compile_reduce,
                [[1110], [334]],
                [[334, 777], []],
                [[0], [0]],
                [[[0, 1], [0]], []],
                128,
                "Mismatched total token count",
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                fn(2, in_s, out_s, p_a, p_b, tb)

    def test_compile_group_reduce_plan_large_gather_and_fragment_coalescing(
        self,
    ) -> None:
        ws, toks, tb = 8, 393_216, 4096
        in_s = [[toks if d == 0 else 0 for d in range(ws)] for _ in range(ws)]
        dst_i = [list(range(ws)) for _ in range(ws)]
        out_s = [[toks] if r == 0 else [] for r in range(ws)]
        src_s = [[list(range(ws))] if r == 0 else [] for r in range(ws)]
        expected_chunks = (toks * tb) // 32_768

        for r in range(ws):
            plan = _compile_reduce(
                ws, in_s, out_s, dst_i, src_s, tb, rank=r, c_tb=tb, o_tb=tb
            )
            self.assertGreaterEqual(plan.max_slot_bytes, ws * toks * tb)
            self.assertEqual(plan.num_chunk_tasks, expected_chunks)

        frag = 256
        in_frag = [[3] * (frag * (ws - 1)) for _ in range(ws)]
        dst_frag = [
            [(r + 1 + step) % ws for _ in range(frag) for step in range(ws - 1)]
            for r in range(ws)
        ]
        src_frag = [
            [[(r - 1 - step) % ws] for _ in range(frag) for step in range(ws - 1)]
            for r in range(ws)
        ]
        frag_plan = _compile_reduce(
            ws, in_frag, in_frag, dst_frag, src_frag, 2048, c_tb=2048, o_tb=2048
        )
        self.assertGreaterEqual(frag_plan.max_slot_bytes, frag * (ws - 1) * 3 * 2048)

    def test_compile_group_reduce_plan_asymmetric_fanout_slot_sizing(
        self,
    ) -> None:
        ws, toks, tb = 8, 524_288, 4096
        in_s = [[toks] * (ws - 1) if r == 0 else [] for r in range(ws)]
        dst_i = [list(range(1, ws)) if r == 0 else [] for r in range(ws)]
        out_s = [[] if r == 0 else [toks] for r in range(ws)]
        src_s = [[] if r == 0 else [[0]] for r in range(ws)]
        expected_r0_chunks = (ws - 1) * ((toks * tb) // 32_768)

        for r in range(ws):
            plan = _compile_reduce(
                ws, in_s, out_s, dst_i, src_s, tb, rank=r, c_tb=tb, o_tb=tb
            )
            self.assertGreaterEqual(plan.max_slot_bytes, toks * tb)
            self.assertEqual(plan.num_chunk_tasks, expected_r0_chunks if r == 0 else 0)

    def test_group_reduce_public_and_symm_buffer_signature_cleanup(
        self,
    ) -> None:
        det_param = inspect.signature(group_reduce).parameters["deterministic"]
        self.assertIs(det_param.default, False)
        self.assertEqual(det_param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertNotIn("zero_copy", inspect.signature(group_reduce).parameters)
        for removed_kw in ("defer_epilogue", "force_sm_send"):
            self.assertNotIn(
                removed_kw,
                inspect.signature(SymmGrpCollBuffer.group_reduce).parameters,
            )
        self.assertNotIn(
            "force_sm_send",
            inspect.signature(SymmGrpCollBuffer.group_cast).parameters,
        )

        dummy = torch.empty((4, 16))
        no_pg: Any = None
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_HIERARCHICAL_COMM": "0",
            }
        ):
            with self.assertRaisesRegex(TypeError, "force_sm_send"):
                group_cast(
                    dummy,
                    None,
                    [4],
                    [4],
                    [[0]],
                    [0],
                    group=no_pg,
                    force_sm_send=True,
                )
            with self.assertRaisesRegex(TypeError, "force_sm_send"):
                group_reduce(
                    dummy,
                    dummy,
                    [4],
                    [4],
                    [0],
                    [[0]],
                    group=no_pg,
                    force_sm_send=True,
                )
            with self.assertRaisesRegex(TypeError, "zero_copy"):
                group_reduce(  # type: ignore[call-overload]
                    dummy,
                    dummy,
                    [4],
                    [4],
                    [0],
                    [[0]],
                    group=no_pg,
                    zero_copy=True,
                )

    def test_compile_plan_ce_eligibility_and_cross_rank_uniformity(self) -> None:
        tb = 4096
        tok_4m = (4 * 1024 * 1024) // tb
        tok_8m = (8 * 1024 * 1024) // tb
        tok_16m = (16 * 1024 * 1024) // tb

        # Small payload (< 8 MiB/seg): neither Cast nor Reduce enables CE.
        c_small = _compile_cast(
            2,
            [[tok_4m], [tok_4m]],
            [[tok_4m], [tok_4m]],
            [[[1]], [[0]]],
            [[1], [0]],
            tb,
        )
        r_small = _compile_reduce(
            2,
            [[tok_4m], [tok_4m]],
            [[tok_4m], [tok_4m]],
            [[1], [0]],
            [[[1]], [[0]]],
            tb,
        )
        self.assertFalse(c_small.can_use_ce)
        self.assertFalse(r_small.can_use_ce)
        self.assertFalse(r_small.all_senders_prefer_bulk_ce)

        # Bulk payload (>= 8 MiB/seg): Cast allows LSE, Reduce requires no LSE / no dtype cast.
        c_bulk = _compile_cast(
            2,
            [[tok_8m], [tok_8m]],
            [[tok_8m], [tok_8m]],
            [[[1]], [[0]]],
            [[1], [0]],
            tb,
        )
        c_lse = _compile_cast(
            2,
            [[tok_16m], [tok_16m]],
            [[tok_16m], [tok_16m]],
            [[[1]], [[0]]],
            [[1], [0]],
            tb,
            nh=4,
            eb=4,
        )
        self.assertTrue(c_bulk.can_use_ce)
        self.assertTrue(c_lse.can_use_ce)

        for r in range(2):
            r_bulk = _compile_reduce(
                2,
                [[tok_8m], [tok_8m]],
                [[tok_8m], [tok_8m]],
                [[1], [0]],
                [[[1]], [[0]]],
                tb,
                rank=r,
            )
            self.assertTrue(r_bulk.can_use_ce)
            self.assertTrue(r_bulk.all_senders_prefer_bulk_ce)

        r_lse = _compile_reduce(
            2,
            [[tok_16m], [tok_16m]],
            [[tok_16m], [tok_16m]],
            [[1], [0]],
            [[[1]], [[0]]],
            tb,
            nh=4,
            eb=4,
        )
        r_cast = _compile_reduce(
            2,
            [[tok_8m], [tok_8m]],
            [[tok_8m], [tok_8m]],
            [[1], [0]],
            [[[1]], [[0]]],
            tb,
            c_tb=tb,
            o_tb=tb,
            req_cast=True,
        )
        self.assertFalse(r_lse.can_use_ce)
        self.assertFalse(r_lse.all_senders_prefer_bulk_ce)
        self.assertFalse(r_cast.can_use_ce)
        self.assertFalse(r_cast.all_senders_prefer_bulk_ce)

        # Exceeding kMaxCeSegments (64): 65 non-coalescing 8 MiB segments disables CE.
        in_65 = [[tok_8m] * 65, [], []]
        dst_65 = [[1 if i % 2 == 0 else 2 for i in range(65)], [], []]
        out_65 = [[], [tok_8m] * 33, [tok_8m] * 32]
        src_65 = [[], [[0]] * 33, [[0]] * 32]
        r_65 = _compile_reduce(3, in_65, out_65, dst_65, src_65, tb, rank=0)
        self.assertFalse(r_65.can_use_ce)
        self.assertFalse(r_65.all_senders_prefer_bulk_ce)

        # Asymmetric sender sizes: rank 0 bulk, rank 1 small -> all_senders_prefer_bulk_ce is False on ALL ranks.
        r_asym = [
            _compile_reduce(
                2,
                [[tok_8m], [tok_4m]],
                [[tok_4m], [tok_8m]],
                [[1], [0]],
                [[[1]], [[0]]],
                tb,
                rank=r,
            )
            for r in range(2)
        ]
        self.assertEqual([p.can_use_ce for p in r_asym], [True, False])
        self.assertEqual([p.all_senders_prefer_bulk_ce for p in r_asym], [False, False])

        # Silent rank 0 + bulk active sender rank 1 -> all_senders_prefer_bulk_ce is True on ALL ranks.
        r_one_active = [
            _compile_reduce(
                2, [[], [tok_8m]], [[tok_8m], []], [[], [0]], [[[1]], []], tb, rank=r
            )
            for r in range(2)
        ]
        self.assertEqual([p.can_use_ce for p in r_one_active], [False, True])
        self.assertEqual(
            [p.all_senders_prefer_bulk_ce for p in r_one_active], [True, True]
        )

    def test_group_cast_input_ready_event_rejects_non_symm_backends(self) -> None:
        dummy, fake_ev = torch.empty((4, 16)), torch.cuda.Event()
        for env_val in ("0", "1"):
            with (
                switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", env_val),
                self.assertRaisesRegex(
                    ValueError,
                    "input_ready_event is only supported when MAGI_ATTENTION_NATIVE_GRPCOLL=symm",
                ),
            ):
                group_cast(dummy, None, [4], [4], [[0]], [0], group=None, input_ready_event=fake_ev)  # type: ignore[arg-type]

    def test_multi_tensor_list_rejects_a2av_and_hier_backends(self) -> None:
        t0, t1 = torch.empty((4, 16)), torch.empty((4, 8))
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
                    group_cast([t0, t1], None, [4], [4], [[0]], [0], group=None)  # type: ignore[arg-type]
                with self.assertRaisesRegex(
                    NotImplementedError, "Multi-tensor list input/output"
                ):
                    group_reduce([t0, t1], None, [4], [4], [0], [[0]], group=None, acc_reduce=False)  # type: ignore[arg-type]

    def test_compile_group_reduce_plan_direct_chunk_tasks(self) -> None:
        ws = 4
        in_s = [[16] * ws for _ in range(ws)]
        dst_i = [list(range(ws)) for _ in range(ws)]
        src_s = [[[s] for s in range(ws)] for _ in range(ws)]

        p_1g = _compile_reduce(ws, in_s, in_s, dst_i, src_s, 4096, c_tb=4096, o_tb=4096)
        p_2g_same = _compile_reduce(
            ws,
            in_s,
            in_s,
            dst_i,
            src_s,
            [4096, 4096],
            c_tb=[4096, 4096],
            o_tb=[4096, 4096],
        )
        p_2g_cast = _compile_reduce(
            ws,
            in_s,
            in_s,
            dst_i,
            src_s,
            [8192, 8192],
            c_tb=[4096, 4096],
            o_tb=[4096, 4096],
            req_cast=True,
        )
        p_eq_width_cast = _compile_reduce(
            ws, in_s, in_s, dst_i, src_s, 4096, c_tb=4096, o_tb=4096, req_cast=True
        )
        p_lse = _compile_reduce(ws, in_s, in_s, dst_i, src_s, 4096, nh=8, eb=4)
        self.assertEqual(
            (
                p_1g.num_direct_chunk_tasks,
                p_2g_same.num_direct_chunk_tasks,
                p_2g_cast.num_direct_chunk_tasks,
                p_eq_width_cast.num_direct_chunk_tasks,
                p_lse.num_direct_chunk_tasks,
            ),
            (8, 16, 0, 0, 0),
        )

        skew_in = [[] if r == 0 else [32] for r in range(ws)]
        skew_dst = [[] if r == 0 else [0] for r in range(ws)]
        skew_out = [[32] if r == 0 else [] for r in range(ws)]
        skew_src = [[list(range(1, ws))] if r == 0 else [] for r in range(ws)]
        p_r0 = _compile_reduce(ws, skew_in, skew_out, skew_dst, skew_src, 4096, rank=0)
        p_r1 = _compile_reduce(ws, skew_in, skew_out, skew_dst, skew_src, 4096, rank=1)
        self.assertEqual(p_r0.num_direct_chunk_tasks, 0)
        self.assertGreater(p_r1.num_direct_chunk_tasks, 0)


class TestGrpCollSymmHandleAndArg(TestCase):
    """Pure-Python host unit tests for GrpCollSymmHandle and SymmGroupCollectiveArg."""

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_grpcoll_symm_handle(self, ws: int) -> None:
        in_splits = [[r + 1] for r in range(ws)]
        dst_indices = [[[(r + 1) % ws]] for r in range(ws)]
        out_splits, src_index = _transpose_splits(ws, in_splits, dst_indices)
        handle = GrpCollSymmHandle(
            in_splits[0][0],
            sum(out_splits[0]),
            in_splits,
            out_splits,
            dst_indices,
            src_index,
        )
        self.assertIsInstance(handle, GrpCollHandle)
        self.assertEqual(
            (handle.world_size, handle.num_tokens, handle.num_recv_tokens),
            (ws, 1, sum(out_splits[0])),
        )
        for r in range(ws):
            self.assertEqual(handle.has_self_target(r), handle.has_self_source(r))
            self.assertEqual(handle.has_self_target(r), ws == 1)
            self.assertEqual(handle.reduce_notify_ranks(r), handle.cast_wait_ranks(r))
            self.assertEqual(handle.reduce_wait_ranks(r), handle.cast_notify_ranks(r))
            for peer in (p for p in range(ws) if p != r):
                self.assertEqual(
                    peer in handle.cast_notify_ranks(r),
                    r in handle.cast_wait_ranks(peer),
                )
                self.assertEqual(
                    peer in handle.reduce_notify_ranks(r),
                    r in handle.reduce_wait_ranks(peer),
                )

        all_p = list(range(ws))
        m_in = [[10, 0, 12, 5, 7] for _ in range(ws)]
        m_dsts = [[all_p, [(r + 1) % ws], all_p, [], [(r + 1) % ws]] for r in range(ws)]
        m_out, m_src = _transpose_splits(ws, m_in, m_dsts, True)
        p_out, p_src = [s + [0, 0] for s in m_out], [idx + [ws, ws] for idx in m_src]
        m_h = GrpCollSymmHandle(sum(m_in[0]), sum(m_out[0]), m_in, p_out, m_dsts, p_src)
        for r in range(ws):
            rem = tuple(p for p in range(ws) if p != r)
            self.assertTrue(m_h.has_self_target(r) and m_h.has_self_source(r))
            for q_fn in (
                m_h.cast_notify_ranks,
                m_h.cast_wait_ranks,
                m_h.reduce_notify_ranks,
                m_h.reduce_wait_ranks,
            ):
                self.assertEqual(q_fn(r), rem)
        for bad_rank in (-1, ws):
            with self.assertRaises(ValueError):
                m_h.cast_notify_ranks(bad_rank)
            with self.assertRaises(ValueError):
                m_h.cast_wait_ranks(bad_rank)

        in0, out0 = sum(m_in[0]), sum(m_out[0])
        n_in0, n_dst0, n_pout0, n_psrc0 = (
            len(m_in[0]),
            len(m_dsts[0]),
            len(p_out[0]),
            len(p_src[0]),
        )

        def _chk_cast(
            tok: int = in0, n_out: int = n_pout0, n_src: int = n_psrc0
        ) -> int:
            return m_h.check_cached_cast_contract(
                rank=0,
                world_size=ws,
                in_tokens=tok,
                num_in_splits=n_in0,
                num_dst_indices=n_dst0,
                num_out_splits=n_out,
                num_src_index=n_src,
            )

        self.assertEqual(_chk_cast(), out0)
        self.assertEqual(
            m_h.check_cached_reduce_contract(
                rank=0,
                world_size=ws,
                num_in_splits=n_pout0,
                num_dst_index=n_psrc0,
                num_out_splits=n_in0,
                num_src_indices=n_dst0,
            ),
            (out0, in0),
        )
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            _chk_cast(tok=in0 + 1)
        if m_out[0]:
            with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
                _chk_cast(n_out=len(m_out[0]) - 1, n_src=len(m_src[0]) - 1)

        orig_dst_rank0 = [list(d) for d in handle.dst_indices_per_rank[0]]
        dst_indices[0][0].clear()
        self.assertEqual(handle.dst_indices_per_rank[0], orig_dst_rank0)

        def _match_cast() -> bool:
            return handle.matches_local_cast_route(
                0, ws, 1, in_splits[0], out_splits[0], orig_dst_rank0, src_index[0]
            )

        def _match_reduce(
            r_in: list[int] | None = None, r_dst: list[int] | None = None
        ) -> bool:
            return handle.matches_local_reduce_route(
                0,
                ws,
                1,
                out_splits[0] if r_in is None else r_in,
                in_splits[0],
                src_index[0] if r_dst is None else r_dst,
                orig_dst_rank0,
            )

        self.assertTrue(_match_cast())
        red_in, red_out, red_dst, red_srcs = handle.snapshot_reduce_routing_tables()
        self.assertEqual(
            (red_in, red_out, red_dst, red_srcs[0]),
            (out_splits, in_splits, src_index, orig_dst_rank0),
        )
        self.assertTrue(_match_reduce())
        self.assertTrue(
            _match_reduce(list(out_splits[0]) + [0, 0], list(src_index[0]) + [ws, ws])
        )
        self.assertFalse(
            _match_reduce(list(out_splits[0]) + [2], list(src_index[0]) + [ws])
        )
        self.assertFalse(
            _match_reduce([0] + list(out_splits[0]), [ws] + list(src_index[0]))
        )

        handle.dst_indices_per_rank[0][0].clear()
        self.assertEqual(handle.snapshot_cast_routing_tables()[2][0], orig_dst_rank0)
        self.assertEqual(handle.snapshot_reduce_routing_tables()[3][0], orig_dst_rank0)
        self.assertFalse(_match_cast() or _match_reduce())

        handle.dst_indices_per_rank.clear()
        self.assertEqual(handle.world_size, ws)
        self.assertFalse(_match_cast() or _match_reduce())

        with self.assertRaises(ValueError):
            GrpCollSymmHandle(-1, 0, in_splits, out_splits, dst_indices, src_index)
        with self.assertRaises(ValueError):
            GrpCollSymmHandle(0, 0, in_splits, [], dst_indices, src_index)

    def test_symm_group_collective_arg_split_alignment_token_counts(self) -> None:
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_HIERARCHICAL_COMM": "0",
            }
        ):
            arg = SymmGroupCollectiveArg(
                [8, 4], [8, 4], [[0], []], [0, 0], 0, 1, None, split_alignment=4
            )
        self.assertEqual(
            (arg.symm_handle.num_tokens, arg.symm_handle.num_recv_tokens), (12, 12)
        )
        cast_args = arg.to_group_cast_args()
        self.assertEqual(
            (
                cast_args["input_split_sizes"],
                cast_args["output_split_sizes"],
                cast_args["split_alignment"],
            ),
            ([2, 1], [2, 1], 4),
        )
        self.assertEqual(
            (arg.group_cast_comm_tokens, arg.group_reduce_comm_tokens), (12, 12)
        )
        arg.compute_send_recv_token_counts(reduce_op="sum")
        self.assertEqual(
            (arg.group_cast_comm_tokens, arg.group_reduce_comm_tokens), (20, 20)
        )
        arg.compute_send_recv_token_counts(reduce_op="max")
        self.assertEqual(
            (arg.group_cast_comm_tokens, arg.group_reduce_comm_tokens), (12, 12)
        )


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
    key: _SlotKey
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


class _EarlySimCollision(Exception):
    def __init__(self, collision: _SimSlotCollision) -> None:
        super().__init__()
        self.collision = collision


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
        self.num_slots = {0: 3, 1: 2, 2: 3, 3: 2, **(num_slots_per_buf or {})}
        self.broadcast_release_to_all_peers = broadcast_release_to_all_peers
        self.skip_phase_d_credit_wait = skip_phase_d_credit_wait

        self.node_labels: list[str] = []
        self.adj: list[list[int]] = []
        self.stream_tail: dict[tuple[int, str], int] = {}
        self.epoch: dict[tuple[int, int], int] = {}
        self.slot_in_use: dict[_SlotKey, bool] = {}
        self.slot_active_label: dict[_SlotKey, str] = {}
        self.ev_sent: dict[tuple[int, int], int | None] = {}
        self.release_ev: dict[_SlotKey, int | None] = {}
        self.data_ready_history: dict[_SignalCell, list[tuple[int, int]]] = {}
        self.released_from_history: dict[_SignalCell, list[tuple[int, int]]] = {}
        self.pending_memop_waits: list[tuple[str, _SignalCell, int, int]] = []
        self.kb_reset_arrive_pairs: list[tuple[int, int]] = []
        self.slot_epoch_consumer_done: dict[_SignalCell, int] = {}
        self.slot_epoch_writers: list[tuple[int, int, int, int, int]] = []
        self.reduce_phase_f_nodes: dict[tuple[int, int, str], int] = {}
        self.cast_send_nodes: dict[tuple[int, int, str], int] = {}
        self.reach: list[int] = []

        for r in range(self.ws):
            for b, n_s in self.num_slots.items():
                init_e = 0 if initial_epochs is None else initial_epochs.get(b, 0)
                self.epoch[(r, b)], self.ev_sent[(r, b)] = init_e, None
                seed = [(init_e, -1)] if init_e > 0 else []
                for s in range(n_s):
                    self.slot_in_use[(r, b, s)] = False
                    self.slot_active_label[(r, b, s)] = ""
                    self.release_ev[(r, b, s)] = None
                    for peer in range(self.ws):
                        self.data_ready_history[(r, b, s, peer)] = list(seed)
                        self.released_from_history[(r, b, s, peer)] = list(seed)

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
        table: dict[_SignalCell, list[tuple[int, int]]],
        cell: _SignalCell,
        val: int,
        writer_node: int,
        kind: str,
    ) -> None:
        hist = table[cell]
        if hist and val <= hist[-1][0]:
            raise AssertionError(
                f"Non-monotonic {kind} write on cell={cell}: {val} <= {hist[-1][0]}"
            )
        hist.append((val, writer_node))

    def _emit_release(
        self,
        stream: str,
        key: _SlotKey,
        epoch: int,
        prefix: str,
        wait_ranks: tuple[int, ...],
    ) -> None:
        rank, buf_idx, slot_idx = key
        self._add_edge(
            self.release_ev[key],
            self._add_stream_op(rank, stream, f"{prefix}_wait_prev_rel_ev"),
        )
        peers = (
            [p for p in range(self.ws) if p != rank]
            if self.broadcast_release_to_all_peers
            else list(wait_ranks)
        )
        for peer in peers:
            rel_wr = self._add_stream_op(
                rank, stream, f"{prefix}_rel_peer{peer}_e{epoch}"
            )
            self._record_signal(
                self.released_from_history,
                (peer, buf_idx, slot_idx, rank),
                epoch,
                rel_wr,
                "released_from",
            )
        self.release_ev[key] = self._add_stream_op(rank, stream, f"{prefix}_release_ev")

    def _emit_data_ready_wait(
        self,
        stream: str,
        key: _SlotKey,
        e: int,
        label: str,
        wait_ranks: tuple[int, ...],
    ) -> int | None:
        if not wait_ranks:
            return None
        rank, buf_idx, s = key
        f_node = self._add_stream_op(rank, stream, f"{label}:phase_f_e{e}")
        for src in wait_ranks:
            self.pending_memop_waits.append(
                ("data_ready", (rank, buf_idx, s, src), e, f_node)
            )
        return f_node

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
                f"Rank {kb.rank} KernelBarrier expected {kb.target} producers, got {len(kb.arrive_nodes)}"
            )
        sync_node = self._add_stream_op(kb.rank, "compute", f"kb_sync_g{kb.generation}")
        for arr in kb.arrive_nodes:
            self._add_edge(arr, sync_node)

    def _issue_send_phases(
        self,
        rank: int,
        buf_idx: int,
        label: str,
        notify: tuple[int, ...],
        has_self: bool,
        is_reduce: bool,
        kb: _SimKernelBarrier | None,
    ) -> tuple[_SlotKey, int, int, str] | _SimSlotCollision:
        n_s = self.num_slots[buf_idx]
        e = self.epoch[(rank, buf_idx)] + 1
        self.epoch[(rank, buf_idx)] = e
        s = (e - 1) % n_s
        key = (rank, buf_idx, s)
        if self.slot_in_use[key]:
            return _SimSlotCollision(
                rank, buf_idx, s, e, label, self.slot_active_label[key]
            )

        comm_s = f"comm_{buf_idx}"
        ev_in = self._add_stream_op(rank, "compute", f"{label}:ev_in_rec")
        c_node = self._add_stream_op(rank, comm_s, f"{label}:phase_c")
        self._add_edge(ev_in, c_node)
        if is_reduce:
            self._add_edge(self.ev_sent[(rank, buf_idx)], c_node)

        prev_e = e - n_s
        if prev_e >= 1 and not self.skip_phase_d_credit_wait:
            self._add_edge(
                self.release_ev[key],
                self._add_stream_op(
                    rank, comm_s, f"{label}:phase_d_wait_rel_ev_e{prev_e}"
                ),
            )
            if notify:
                d_node = self._add_stream_op(rank, comm_s, f"{label}:phase_d_e{prev_e}")
                for dst in notify:
                    self.pending_memop_waits.append(
                        ("released_from", (rank, buf_idx, s, dst), prev_e, d_node)
                    )

        if kb is not None:
            arr_node = self._add_stream_op(rank, comm_s, f"{label}:kb_arrive")
            kb.arrive_nodes.append(arr_node)
            if kb.reset_node is not None:
                self.kb_reset_arrive_pairs.append((kb.reset_node, arr_node))

        send_node = self._add_stream_op(rank, comm_s, f"{label}:phase_e_send")
        if not is_reduce:
            self.cast_send_nodes[(rank, buf_idx, label)] = send_node
        if has_self:
            self.slot_epoch_writers.append((rank, buf_idx, s, e, send_node))
        for dst in notify:
            self.slot_epoch_writers.append((dst, buf_idx, s, e, send_node))
            n_node = self._add_stream_op(rank, comm_s, f"{label}:notify_dst{dst}_e{e}")
            self._record_signal(
                self.data_ready_history,
                (dst, buf_idx, s, rank),
                e,
                n_node,
                "data_ready",
            )
        return key, e, ev_in, comm_s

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
        wait_ranks = handle.cast_wait_ranks(rank)
        sent = self._issue_send_phases(
            rank,
            buf_idx,
            op_label,
            handle.cast_notify_ranks(rank),
            handle.has_self_target(rank),
            False,
            kb,
        )
        if isinstance(sent, _SimSlotCollision):
            return sent
        key, e, _, comm_s = sent
        self._emit_data_ready_wait(comm_s, key, e, op_label, wait_ranks)

        if zero_copy:
            self.slot_in_use[key], self.slot_active_label[key] = True, op_label
        else:
            self.slot_epoch_consumer_done[(*key, e)] = self._add_stream_op(
                rank, comm_s, f"{op_label}:copy_out"
            )
            self._emit_release(comm_s, key, e, f"{op_label}:copy", wait_ranks)

        done_ev = self._add_stream_op(rank, comm_s, f"{op_label}:done_ev")
        res = _SimCastResult(
            key, e, zero_copy, op_label, done_ev, wait_ranks, released=not zero_copy
        )
        if not async_op:
            self.wait_cast_result(res)
        return res

    def wait_cast_result(self, res: _SimCastResult) -> None:
        self._add_edge(
            res.done_ev_node,
            self._add_stream_op(res.key[0], "compute", f"{res.op_label}:wait_done"),
        )
        res.waited = True

    def release_cast_result(self, res: _SimCastResult) -> None:
        if not res.zero_copy or not res.waited:
            raise AssertionError(f"Invalid release on {res.op_label}")
        if res.released or not self.slot_in_use[res.key]:
            raise AssertionError(f"Duplicate release on {res.op_label}")
        self.slot_epoch_consumer_done[(*res.key, res.epoch)] = self._add_stream_op(
            res.key[0], "compute", f"{res.op_label}:zc_consume_done"
        )
        self._emit_release(
            "compute", res.key, res.epoch, f"{res.op_label}:zc", res.remote_wait_ranks
        )
        self.slot_in_use[res.key], self.slot_active_label[res.key] = False, ""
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
        wait_ranks = handle.reduce_wait_ranks(rank)
        sent = self._issue_send_phases(
            rank,
            buf_idx,
            op_label,
            handle.reduce_notify_ranks(rank),
            handle.has_self_source(rank),
            True,
            kb,
        )
        if isinstance(sent, _SimSlotCollision):
            return sent
        key, e, ev_in, comm_s = sent

        ev_sent_node = self.stream_tail[(rank, comm_s)]
        self.ev_sent[(rank, buf_idx)] = ev_sent_node

        red_wait = self._add_stream_op(rank, "reduce", f"{op_label}:ev_sent_wait")
        self._add_edge(ev_in, red_wait)
        self._add_edge(ev_sent_node, red_wait)
        f_node = self._emit_data_ready_wait("reduce", key, e, op_label, wait_ranks)
        if f_node is not None:
            self.reduce_phase_f_nodes[(rank, buf_idx, op_label)] = f_node

        self.slot_epoch_consumer_done[(*key, e)] = self._add_stream_op(
            rank, "reduce", f"{op_label}:owner_kernel"
        )
        self._emit_release("reduce", key, e, f"{op_label}:red", wait_ranks)
        work = _SimWork(self._add_stream_op(rank, "reduce", f"{op_label}:done_ev"))
        if not async_op:
            self.wait_work(rank, work, op_label)
        return work

    def wait_work(self, rank: int, work: _SimWork, label: str) -> None:
        if work.done_ev_node is not None:
            self._add_edge(
                work.done_ev_node,
                self._add_stream_op(rank, "compute", f"{label}:wait_reduce"),
            )

    def finalize_and_verify_dag(self) -> int:
        for key, in_use in self.slot_in_use.items():
            if in_use:
                raise AssertionError(
                    f"Slot left unreleased: {key} ({self.slot_active_label[key]})"
                )

        for kind, cell, target_val, waiter_node in self.pending_memop_waits:
            hist = (
                self.data_ready_history
                if kind == "data_ready"
                else self.released_from_history
            )[cell]
            matched = [w_node for w_val, w_node in hist if w_val >= target_val]
            if not matched:
                raise AssertionError(
                    f"Unsatisfied {kind} wait on cell={cell} for >={target_val}; history={hist}"
                )
            self._add_edge(matched[0], waiter_node)

        n = len(self.node_labels)
        indeg = [0] * n
        for u in range(n):
            for v in self.adj[u]:
                indeg[v] += 1
        q = deque(i for i, d in enumerate(indeg) if d == 0)
        topo: list[int] = []
        while q:
            u = q.popleft()
            topo.append(u)
            for v in self.adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(topo) != n:
            cyc = [self.node_labels[i] for i in range(n) if indeg[i] > 0][:12]
            raise AssertionError(
                f"Cycle detected in multi-rank execution DAG ({len(topo)}/{n}): {cyc}"
            )

        reach = [1 << i for i in range(n)]
        for u in reversed(topo):
            mask = reach[u]
            for v in self.adj[u]:
                mask |= reach[v]
            reach[u] = mask
        self.reach = reach

        for reset_n, arrive_n in self.kb_reset_arrive_pairs:
            if ((reach[reset_n] >> arrive_n) & 1) == 0:
                raise AssertionError(
                    f"KernelBarrier arrive ({self.node_labels[arrive_n]}) unreachable "
                    f"from reset ({self.node_labels[reset_n]})"
                )

        for target_rank, buf_idx, s, e, writer_node in self.slot_epoch_writers:
            prev_e = e - self.num_slots[buf_idx]
            prev_done = (
                self.slot_epoch_consumer_done.get((target_rank, buf_idx, s, prev_e))
                if prev_e >= 1
                else None
            )
            if prev_done is not None and ((reach[prev_done] >> writer_node) & 1) == 0:
                raise AssertionError(
                    f"Slot overwrite race on rank={target_rank} buf={buf_idx} slot={s}: "
                    f"{self.node_labels[writer_node]} vs {self.node_labels[prev_done]}"
                )
        return n


def _make_simulated_stage_handles(
    ws: int, degree: int, pattern: str
) -> list[GrpCollSymmHandle]:
    handles_by_stage: list[GrpCollSymmHandle] = []
    mod_base = max(1, min(degree, ws - 1))
    for stage in range(degree):
        in_splits, dst_indices = [], []
        for r in range(ws):
            all_peers = [p for p in range(ws) if p != r]
            causal_mod = [
                p
                for p in range(ws)
                if p > r and (p - r - 1) % mod_base == stage % mod_base
            ]
            splits: list[int]
            dsts: list[list[int]]
            if ws == 1:
                splits, dsts = [4], [[]]
            else:
                match pattern:
                    case "ring":
                        splits, dsts = [4], [[(r + 1 + (stage % (ws - 1))) % ws]]
                    case "full":
                        splits = [3, 2]
                        dsts = [all_peers, [all_peers[stage % len(all_peers)]]]
                    case "causal_doc":
                        splits, dsts = [5, 0, 3], [causal_mod, [], causal_mod[:1]]
                    case "c7_full_doc_8k":
                        st_p = [
                            p
                            for i, p in enumerate(all_peers)
                            if i % degree == stage % len(all_peers)
                        ]
                        splits = [2048, 4096, 2048]
                        dsts = [st_p, all_peers if stage == 0 else st_p, st_p[:1]]
                    case "c7_causal_doc_8k":
                        fwd_p = [
                            p
                            for p in all_peers
                            if ((p - r) % ws - 1) % mod_base == stage % mod_base
                        ]
                        c_p = [p for p in fwd_p if p > r]
                        splits, dsts = [2048, 2048, 1024, 3072], [
                            c_p,
                            fwd_p[:1],
                            [],
                            c_p[:2],
                        ]
                    case "c8_causal_doc_32k":
                        paired = (
                            [ws - 1 - r] if (ws - 1 - r) != r and stage % 2 == 0 else []
                        )
                        splits, dsts = [8192] * 4, [
                            causal_mod,
                            paired,
                            [],
                            causal_mod[:1],
                        ]
                    case _:
                        raise ValueError(f"Unknown routing pattern: {pattern}")
            in_splits.append(splits)
            dst_indices.append(dsts)

        out_splits, src_index = _transpose_splits(ws, in_splits, dst_indices, False)
        handles_by_stage.append(
            GrpCollSymmHandle(
                sum(in_splits[0]),
                sum(out_splits[0]),
                in_splits,
                out_splits,
                dst_indices,
                src_index,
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
        ws,
        num_slots_per_buf,
        initial_epochs,
        broadcast_release_to_all_peers,
        skip_phase_d_credit_wait,
    )
    if ws == 1:
        sim._add_stream_op(0, "compute", "ws1_local_attn")
        sim.finalize_and_verify_dag()
        return None, sim

    steps = step_specs if step_specs is not None else [(degree, pattern)] * num_steps
    handle_cache: dict[tuple[int, str], list[GrpCollSymmHandle]] = {}

    try:
        for step, (cur_deg, cur_pat) in enumerate(steps):
            handles = handle_cache.setdefault(
                (cur_deg, cur_pat), _make_simulated_stage_handles(ws, cur_deg, cur_pat)
            )

            def _lbl(base: str, _s: int = step) -> str:
                return base if _s == 0 else f"s{_s}_{base}"

            def _grid() -> list[list[Any]]:
                return [[None] * cur_deg for _ in range(ws)]

            def _cast(
                r: int,
                buf: int,
                st: int,
                lbl: str,
                zc: bool = True,
                async_op: bool = True,
                kb: Any = None,
            ) -> _SimCastResult:
                res = sim.issue_group_cast(r, buf, handles[st], zc, async_op, lbl, kb)
                if isinstance(res, _SimSlotCollision):
                    raise _EarlySimCollision(res)
                return res

            def _reduce(
                r: int,
                buf: int,
                st: int,
                lbl: str,
                async_op: bool = True,
                kb: Any = None,
            ) -> _SimWork:
                w = sim.issue_group_reduce(r, buf, handles[st], async_op, lbl, kb)
                if isinstance(w, _SimSlotCollision):
                    raise _EarlySimCollision(w)
                return w

            def _wait_casts(
                r: int, st: int, tables: tuple[list[list[Any]], ...]
            ) -> list[_SimCastResult]:
                consumed: list[_SimCastResult] = []
                for tbl in tables:
                    cw = tbl[r][st]
                    assert cw is not None
                    sim.wait_cast_result(cw)
                    if cw.zero_copy:
                        consumed.append(cw)
                return consumed

            if no_overlap:
                for r in range(ws):
                    _cast(r, 0, 0, f"s{step}_no_ov_fwd_c0", zc=False, async_op=False)
                    sim._add_stream_op(r, "compute", f"s{step}_no_ov_fwd_attn")
                if run_bwd:
                    for r in range(ws):
                        _cast(
                            r, 0, 0, f"s{step}_no_ov_bwd_c0", zc=False, async_op=False
                        )
                        sim._add_stream_op(r, "compute", f"s{step}_no_ov_bwd_attn")
                        _reduce(r, 1, 0, f"s{step}_no_ov_bwd_r0", async_op=False)
                continue

            def _run_pipelined_pass(is_bwd: bool) -> None:
                kb_f = [_SimKernelBarrier(r, 2 if qo_comm else 1) for r in range(ws)]
                kb_r = [
                    _SimKernelBarrier(
                        r, (2 if qo_comm else 1) if is_bwd else (1 if qo_comm else 0)
                    )
                    for r in range(ws)
                ]
                kv_w, qo_w, red_a, red_b = _grid(), _grid(), _grid(), _grid()
                cast_specs = (
                    ((0, "c", kv_w), *((2, "qo_c", qo_w) for _ in (1,) if qo_comm))
                    if is_bwd
                    else (
                        *((2, "fwd_q_c", qo_w) for _ in (1,) if qo_comm),
                        (0, "fwd_c", kv_w),
                    )
                )
                red_specs = (
                    ((0, "r", red_a), *((2, "dq_r", red_b) for _ in (1,) if qo_comm))
                    if is_bwd
                    else (*((3, "fwd_out_r", red_a) for _ in (1,) if qo_comm),)
                )
                drain_specs = (
                    (*((red_b, "dq_r") for _ in (1,) if qo_comm), (red_a, "r"))
                    if is_bwd
                    else (*((red_a, "fwd_out_r") for _ in (1,) if qo_comm),)
                )

                def _prefetch(r: int, st: int) -> None:
                    zc = True if is_bwd else not (save_tail_stage and st == cur_deg - 1)
                    for buf, pfx, tbl in cast_specs:
                        tbl[r][st] = _cast(
                            r, buf, st, _lbl(f"{pfx}_{st}"), zc=zc, kb=kb_f[r]
                        )
                    sim.kb_synchronize(kb_f[r])

                phase_tag = "bwd" if is_bwd else "fwd"
                for r in range(ws):
                    _prefetch(r, 0)
                    sim._add_stream_op(r, "compute", f"s{step}_{phase_tag}_host_attn")

                cast_tbls = tuple(tbl for _, _, tbl in cast_specs)
                for st in range(cur_deg):
                    for r in range(ws):
                        sim.kb_reset(kb_f[r])
                        consumed = _wait_casts(r, st, cast_tbls)
                        if st < cur_deg - 1:
                            _prefetch(r, st + 1)
                        if st > 0:
                            sim.kb_synchronize(kb_r[r])
                        if is_bwd:
                            sim.kb_reset(kb_r[r])
                        sim._add_stream_op(
                            r, "compute", f"s{step}_{phase_tag}_remote_attn_{st}"
                        )
                        for cr in consumed:
                            sim.release_cast_result(cr)
                        if not is_bwd:
                            sim.kb_reset(kb_r[r])
                        for buf, pfx, r_tbl in red_specs:
                            r_tbl[r][st] = _reduce(
                                r, buf, st, _lbl(f"{pfx}_{st}"), kb=kb_r[r]
                            )

                for r in range(ws):
                    for st in range(cur_deg):
                        for r_tbl, pfx in drain_specs:
                            sim.wait_work(r, r_tbl[r][st], _lbl(f"{pfx}_{st}"))

            _run_pipelined_pass(is_bwd=False)
            if not run_bwd:
                continue

            if not save_tail_stage:
                _run_pipelined_pass(is_bwd=True)
                continue

            bwd_kb_f = [_SimKernelBarrier(r, 2 if qo_comm else 1) for r in range(ws)]
            bwd_kb_r = [_SimKernelBarrier(r, 2 if qo_comm else 1) for r in range(ws)]
            bwd_kv, bwd_dkv = _grid(), _grid()
            tail = cur_deg - 1

            def _prefetch_tail_bwd(r: int, st: int) -> None:
                bwd_kv[r][st] = _cast(r, 0, st, _lbl(f"c_{st}"), kb=bwd_kb_f[r])
                sim.kb_synchronize(bwd_kb_f[r])

            for r in range(ws):
                if cur_deg > 1:
                    _prefetch_tail_bwd(r, 0)
                sim.kb_reset(bwd_kb_r[r])
                sim._add_stream_op(r, "compute", f"s{step}_bwd_tail_attn_{tail}")
                bwd_dkv[r][tail] = _reduce(
                    r, 0, tail, _lbl(f"r_{tail}"), kb=bwd_kb_r[r]
                )

            for st in range(tail):
                for r in range(ws):
                    sim.kb_reset(bwd_kb_f[r])
                    (kvw,) = _wait_casts(r, st, (bwd_kv,))
                    if st < cur_deg - 2:
                        _prefetch_tail_bwd(r, st + 1)
                    sim.kb_synchronize(bwd_kb_r[r])
                    sim.kb_reset(bwd_kb_r[r])
                    sim._add_stream_op(r, "compute", f"s{step}_bwd_remote_attn_{st}")
                    sim.release_cast_result(kvw)
                    bwd_dkv[r][st] = _reduce(r, 0, st, _lbl(f"r_{st}"), kb=bwd_kb_r[r])

            for r in range(ws):
                sim.kb_synchronize(bwd_kb_r[r])
                sim._add_stream_op(r, "compute", f"s{step}_bwd_host_attn")
                last_idx = (cur_deg - 2) if cur_deg > 1 else 0
                sim.wait_work(r, bwd_dkv[r][last_idx], _lbl(f"tail_wait_{last_idx}"))
                for st, rw in enumerate(bwd_dkv[r]):
                    sim.wait_work(r, rw, _lbl(f"r_{st}"))
    except _EarlySimCollision as exc:
        return exc.collision, sim

    sim.finalize_and_verify_dag()
    return None, sim


class TestGrpCollSymmPipelineCreditAndDagSim(TestCase):
    """Pure-CPU credit, slot-sequence, and multi-rank dependency-DAG cycle simulator
    across ws = 1..8 and overlap_degree = 1..8.
    """

    def _assert_clean_sim(
        self, *args: Any, **kwargs: Any
    ) -> _SymmPipelineCreditDagSimulator:
        col, sim = _simulate_dist_attn_schedule(*args, **kwargs)
        self.assertIsNone(col)
        self.assertGreater(len(sim.node_labels), 0)
        return sim

    @parameterize("ws", ALL_WORLD_SIZES)
    @parameterize("degree", ALL_OVERLAP_DEGREES)
    def test_three_slot_credit_and_acyclic_dag_all_schedules(
        self, ws: int, degree: int
    ) -> None:
        for pattern in ("ring", "full", "causal_doc"):
            for init_epochs in ({0: 0, 1: 0, 2: 0, 3: 0}, {0: 5, 1: 3, 2: 7, 3: 2}):
                sim_std = self._assert_clean_sim(
                    ws, degree, pattern, True, initial_epochs=init_epochs, num_steps=2
                )
                if ws >= 2 and degree >= 3:
                    checked = 0
                    for r in range(ws):
                        for st in range(degree - 2):
                            f_node = sim_std.reduce_phase_f_nodes.get((r, 0, f"r_{st}"))
                            c_send = sim_std.cast_send_nodes.get((r, 0, f"c_{st + 2}"))
                            if f_node is not None and c_send is not None:
                                self.assertEqual(
                                    (sim_std.reach[f_node] >> c_send) & 1,
                                    0,
                                    msg=f"c_{st + 2} depends on r_{st} Phase F (ws={ws}, {pattern})",
                                )
                                checked += 1
                    if pattern == "full":
                        self.assertGreater(checked, 0)

                self._assert_clean_sim(
                    ws,
                    degree,
                    pattern,
                    True,
                    save_tail_stage=True,
                    initial_epochs=init_epochs,
                    num_steps=2,
                )

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_document_routes_key_transitions_and_overwrite_negative_control(
        self, ws: int
    ) -> None:
        for deg, pat, qo in (
            (3, "c7_full_doc_8k", False),
            (4, "c7_full_doc_8k", False),
            (3, "c7_causal_doc_8k", False),
            (4, "c7_causal_doc_8k", False),
            (6, "c8_causal_doc_32k", False),
            (8, "c8_causal_doc_32k", False),
            (1, "c8_causal_doc_32k", True),
            (2, "c8_causal_doc_32k", True),
        ):
            for tail in (False,) if qo else (False, True):
                self._assert_clean_sim(
                    ws, deg, pat, True, save_tail_stage=tail, qo_comm=qo, num_steps=2
                )

        specs = [
            (2, "ring"),
            (2, "c7_causal_doc_8k"),
            (3, "c7_full_doc_8k"),
            (4, "c7_causal_doc_8k"),
        ]
        for tail in (False, True):
            self._assert_clean_sim(
                ws, 2, "ring", True, save_tail_stage=tail, step_specs=specs
            )

        if ws >= 2:
            with self.assertRaisesRegex(AssertionError, "Slot overwrite race"):
                _simulate_dist_attn_schedule(
                    ws, 4, "c7_full_doc_8k", True, skip_phase_d_credit_wait=True
                )

    @parameterize("ws", [2, 3, 4, 5, 6, 7, 8])
    @parameterize("degree", ALL_OVERLAP_DEGREES)
    def test_two_slot_collision_boundary_and_forward_safety(
        self, ws: int, degree: int
    ) -> None:
        self._assert_clean_sim(ws, degree, "full", False, num_slots_per_buf={0: 2})
        col_bwd, _ = _simulate_dist_attn_schedule(
            ws, degree, "full", True, save_tail_stage=False, num_slots_per_buf={0: 2}
        )
        col_tail, _ = _simulate_dist_attn_schedule(
            ws, degree, "full", True, save_tail_stage=True, num_slots_per_buf={0: 2}
        )
        if degree <= 2:
            self.assertIsNone(col_bwd)
            self.assertIsNone(col_tail)
        else:
            assert col_bwd is not None and col_tail is not None
            self.assertEqual(
                (col_bwd.op_label, col_bwd.active_op_label), ("c_2", "c_1")
            )
            self.assertEqual(
                (col_tail.op_label, col_tail.active_op_label), ("c_1", "c_0")
            )

    @parameterize("ws", ALL_WORLD_SIZES)
    def test_qo_comm_no_overlap_and_all_peer_release_requirement(self, ws: int) -> None:
        for pattern in ("ring", "full", "causal_doc"):
            for qo_s in (2, 3):
                slots = {0: 3, 1: 2, 2: qo_s, 3: 2}
                self._assert_clean_sim(
                    ws,
                    1,
                    pattern,
                    True,
                    qo_comm=True,
                    num_slots_per_buf=slots,
                    num_steps=2,
                )
            self._assert_clean_sim(ws, 1, pattern, True, no_overlap=True, num_steps=2)

        if ws >= 2:
            with self.assertRaisesRegex(
                AssertionError, "Unsatisfied released_from|Cycle detected"
            ):
                _simulate_dist_attn_schedule(
                    ws,
                    1,
                    "causal_doc",
                    True,
                    save_tail_stage=True,
                    num_steps=2,
                    broadcast_release_to_all_peers=False,
                )

    def test_transfer_plan_requires_dtype_cast_and_non_constructible_types(
        self,
    ) -> None:
        sp = [[4], [4]]
        for in_tb, req in ((128, False), (64, True)):
            p = _compile_reduce(
                2,
                sp,
                sp,
                [[0], [1]],
                [[[0]], [[1]]],
                in_tb,
                c_tb=128,
                o_tb=128,
                req_cast=req,
            )
            self.assertEqual(p.requires_dtype_cast, req)

        for cls in (
            magi_attn_comm_symm.TransferPlan,
            magi_attn_comm_symm.PreparedPlan,
            magi_attn_comm_symm.PooledCudaEvent,
        ):
            with self.assertRaises(TypeError):
                cls()

    def test_hierarchical_comm_check_flag_comb_and_contracts(self) -> None:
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
            t4, t4_out = torch.empty((4, 16)), torch.empty((4, 16))
            no_pg: Any = None
            ev0, kb1 = torch.cuda.Event(), KernelBarrier(1)
            for err_cls, pat, out_t, zc, ev, kb in (
                (ValueError, "zero_copy=True", None, True, None, None),
                (ValueError, "input_ready_event", t4_out, False, ev0, None),
                (AssertionError, "kernel_barrier", t4_out, False, None, kb1),
            ):
                with self.assertRaisesRegex(err_cls, pat):
                    group_cast(
                        t4,
                        out_t,
                        [4],
                        [4],
                        [[0]],
                        [0],
                        group=no_pg,
                        zero_copy=zc,
                        input_ready_event=ev,
                        kernel_barrier=kb,
                    )
            with self.assertRaisesRegex(AssertionError, "kernel_barrier"):
                group_reduce(
                    t4,
                    t4_out,
                    [4],
                    [4],
                    [0],
                    [[0]],
                    group=no_pg,
                    acc_reduce=True,
                    kernel_barrier=kb1,
                )

        for ovr, pat in (
            (
                {"MAGI_ATTENTION_NATIVE_GRPCOLL": "1"},
                "not compatible with native grpcoll V1",
            ),
            (
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                },
                "CUDA_DEVICE_MAX_CONNECTIONS",
            ),
            (
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                    "MAGI_ATTENTION_QO_COMM": "1",
                },
                "qo comm",
            ),
        ):
            with (
                switch_env({**base_flags, **ovr}),
                self.assertRaisesRegex(AssertionError, pat),
            ):
                check_flag_comb()


def _run_a26_default_stream_worker(store_port_path: str, error_queue: Any) -> None:
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
    os.environ["MAGI_ATTENTION_NATIVE_GRPCOLL"] = "symm"
    try:
        tcp_port = int(Path(store_port_path).read_text(encoding="utf-8").strip())
        client_store = dist.TCPStore("127.0.0.1", tcp_port, 1, is_master=False)
        dist.init_process_group(
            backend="nccl", store=client_store, world_size=1, rank=0
        )
        torch.cuda.set_device(0)

        pg = dist.distributed_c10d._get_default_group()
        grpcoll_buffer_mgr.initialize(pg)
        symm_buf = grpcoll_buffer_mgr.get_symm_buffer(
            pg, GrpCollBufferName.GroupReduceDefault
        )
        symm_buf.ensure_direct_output_pool(4096)

        s_default, s_other = torch.cuda.default_stream(), torch.cuda.Stream()

        def _count_wait_events(stream_ctx: torch.cuda.Stream) -> int:
            acts = [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
            with (
                torch.cuda.stream(stream_ctx),
                torch.profiler.profile(activities=acts) as prof,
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
            self.assertTrue(
                mgr._is_initialized(child_only) and mgr._is_initialized(child_shared)
            )
            self.assertEqual(mgr.get_config(child_only), cfg_default)

            mgr.release_group(parent_a)
            self.assertFalse(
                mgr._is_initialized(parent_a) or mgr._is_initialized(child_only)
            )
            self.assertTrue(mgr._is_initialized(child_shared))

            mgr.release_group(parent_b)
            self.assertFalse(mgr._is_initialized(child_shared))

            child_manual = mock.Mock(spec=dist.ProcessGroup)
            mgr.initialize(group=parent_a, config=cfg_default)
            mgr.initialize(group=child_manual, config=cfg_default)
            mgr.ensure_derived_group_initialized(parent_a, child_manual)
            mgr.release_group(parent_a)
            self.assertTrue(mgr._is_initialized(child_manual))
            mgr.release_group(child_manual)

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
            target=_run_a26_default_stream_worker, args=(str(port_file), err_q)
        )
        try:
            proc.start()
            proc.join(timeout=60)
            self.assertEqual(
                proc.exitcode,
                0,
                msg=(
                    f"A2.6 GPU worker failed (exit={proc.exitcode}): "
                    f"{err_q.get() if not err_q.empty() else 'see stderr'}"
                ),
            )
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
            port_file.unlink(missing_ok=True)
            del master_store


if __name__ == "__main__":
    unittest.main()
