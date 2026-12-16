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

import gc
import importlib
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.testing._internal.common_utils import run_tests

from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.common.enum import GrpCollBufferName
from magi_attention.testing.dist_common import (
    DistTestBase,
    should_run_world_size,
    with_comms,
)
from magi_attention.testing.grpcoll_symm_cases import (
    LoopbackTcpStoreMixin,
    extract_nccl_comm_ptr,
)
from magi_attention.testing.utils import switch_env

SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)
symm: Any = (
    importlib.import_module("magi_attention.magi_attn_comm_symm")
    if SYMM_GRPCOLL_AVAILABLE
    else None
)


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmContextBase(LoopbackTcpStoreMixin, DistTestBase):
    """Distributed validation of SymmContext, SymmWindow, DeviceStreamPool, EventPool, and driver checks."""

    _world_size: int = 1

    @property
    def world_size(self) -> int:
        return self._world_size

    def setUp(self) -> None:
        if not should_run_world_size(self.world_size):
            self.skipTest(f"world_size={self.world_size} filtered out")
        if not (
            torch.cuda.is_available() and torch.cuda.device_count() >= self.world_size
        ):
            self.skipTest(f"Requires >= {self.world_size} CUDA GPUs")
        super().setUp()

    def _run_context_and_window_suite(self) -> None:
        ws = self.world_size
        rank = self.rank
        dev = torch.cuda.current_device()
        if rank == 0:
            print(
                f"[RUNNING] test_grpcoll_symm_context lifecycle_and_growth ws={ws} device={dev}",
                flush=True,
            )

        self.assertEqual(dev, rank)

        # 1. Verify CUDA_DEVICE_MAX_CONNECTIONS validation and null-comm rejection before
        # binding DeviceStreamPool state so subsequent valid initialization succeeds.
        comm_ptr = extract_nccl_comm_ptr(self.process_group)
        group_ranks = dist.get_process_group_ranks(self.process_group)
        self.assertEqual(group_ranks, list(range(ws)))

        for max_conn, err_pat in (
            ("1", "CUDA_DEVICE_MAX_CONNECTIONS=1"),
            ("2", r"must exceed active_device_symm_streams \+ 1 \(2\)"),
            ("0", "CUDA_DEVICE_MAX_CONNECTIONS"),
        ):
            with (
                switch_env("CUDA_DEVICE_MAX_CONNECTIONS", max_conn),
                self.assertRaisesRegex(RuntimeError, err_pat),
            ):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with self.assertRaisesRegex(RuntimeError, "non-null NCCL communicator"):
            symm.SymmContext(0, rank, ws, group_ranks, dev)

        def _make_ring_plans(
            l_rank: int, l_ws: int, input_tb: tuple[int, ...] = (128,)
        ) -> tuple[Any, Any]:
            tb, splits = list(input_tb), [[4]] * l_ws
            nxt = [(r + 1) % l_ws for r in range(l_ws)]
            prv = [(r - 1) % l_ws for r in range(l_ws)]
            c_plan = symm.compile_group_cast_plan(
                l_rank,
                l_ws,
                splits,
                splits,
                [[[d]] for d in nxt],
                [[s] for s in prv],
                tb,
            )
            r_plan = symm.compile_group_reduce_plan(
                l_rank,
                l_ws,
                splits,
                splits,
                [[d] for d in nxt],
                [[[s]] for s in prv],
                tb,
            )
            return c_plan, r_plan

        cast_plan, reduce_plan = _make_ring_plans(rank, ws)

        def _full_cell(val: float) -> torch.Tensor:
            return torch.full((4, 32), val, dtype=torch.float32, device=dev)

        def _verify_ring_cast(
            buf: Any,
            buf_idx: int,
            tag: int,
            l_rank: int = rank,
            l_ws: int = ws,
            plan: Any = cast_plan,
        ) -> None:
            src_v = float((l_rank + 1) * 1000 + buf_idx * 17 + tag)
            exp_v = float((((l_rank - 1) % l_ws) + 1) * 1000 + buf_idx * 17 + tag)
            prepared = buf.prepare_plan(plan)
            outs, _, _, _, ev = buf.group_cast(
                [_full_cell(src_v)], prepared, zero_copy=False
            )
            ev.wait(int(torch.cuda.current_stream(dev).cuda_stream))
            ev.release()
            self.assertTrue(torch.equal(outs[0], _full_cell(exp_v)))

        def _verify_ring_reduce(
            buf: Any,
            buf_idx: int,
            tag: int,
            l_rank: int = rank,
            l_ws: int = ws,
            plan: Any = reduce_plan,
        ) -> None:
            src_v = float((l_rank + 1) * 2000 + buf_idx * 19 + tag)
            exp_v = float((((l_rank - 1) % l_ws) + 1) * 2000 + buf_idx * 19 + tag)
            prepared = buf.prepare_plan(plan)
            outs, _, ev = buf.group_reduce(
                [_full_cell(src_v)],
                prepared,
                reduce_op="sum",
                acc_reduce=False,
            )
            ev.wait(int(torch.cuda.current_stream(dev).cuda_stream))
            ev.release()
            self.assertTrue(torch.equal(outs[0], _full_cell(exp_v)))

        def _verify_group_ring(
            buf: Any,
            local_rank: int,
            local_ws: int,
            c_plan: Any,
            r_plan: Any,
            tag: int,
        ) -> None:
            _verify_ring_cast(buf, 3, tag, local_rank, local_ws, c_plan)
            _verify_ring_reduce(buf, 4, tag, local_rank, local_ws, r_plan)

        def _destroy_pgs(*pgs: Any) -> None:
            for pg in pgs:
                if pg is not None and pg is not dist.GroupMember.NON_GROUP_MEMBER:
                    dist.destroy_process_group(pg)

        # 2. Construct primary SymmContext, exercise SymmBuffer.ensure_capacity overflow/no-op/growth,
        # and verify DeviceStreamPool headroom plus 32-slot high-priority stream pool wrap-around.
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)
        try:
            self.assertFalse(ctx.is_closed)
            self.assertEqual(ctx.device_id, dev)
            self.assertEqual(ctx.group_rank, rank)
            self.assertEqual(ctx.group_size, ws)

            bufs = [
                symm.SymmBuffer(ctx, b, symm.kMaxSlots if b % 2 == 0 else 2)
                for b in range(4)
            ]
            try:
                with self.assertRaisesRegex(RuntimeError, "min_slot_bytes overflows"):
                    bufs[0].ensure_capacity((1 << 64) - 100)
                init_win = bufs[0].ensure_capacity(64 * 1024)
                self.assertGreaterEqual(init_win, 2 * 1024 * 1024)
                self.assertGreaterEqual(bufs[0].slot_stride_bytes, 64 * 1024)
                self.assertEqual(bufs[0].ensure_capacity(16 * 1024), init_win)
                grown_win = bufs[0].ensure_capacity(1024 * 1024)
                self.assertGreater(grown_win, init_win)
                self.assertGreaterEqual(bufs[0].slot_stride_bytes, 1024 * 1024)

                # Allocate comm streams for buf_idx 0..2 (active_streams == 3).
                for b in range(3):
                    _verify_ring_cast(bufs[b], b, tag=1)

                # Allocating the 4th comm stream requires CUDA_DEVICE_MAX_CONNECTIONS > 5.
                with (
                    switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "5"),
                    self.assertRaisesRegex(
                        RuntimeError,
                        r"must exceed active_device_symm_streams \+ 1 \(5\)",
                    ),
                ):
                    bufs[3].prepare_plan(cast_plan)

                # Exhaust 31 entries of PyTorch's 32-entry high-priority stream pool before
                # acquiring comm_stream(3) and reduce_stream() (active_streams == 5).
                highest_prio = torch.cuda.Stream.priority_range()[1]
                external_hp_streams = [
                    torch.cuda.Stream(device=dev, priority=highest_prio)
                    for _ in range(31)
                ]
                _verify_ring_cast(bufs[3], 3, tag=1)
                _verify_ring_reduce(bufs[3], 3, tag=2)

                # Growing data window while a deferred reduce is pending must flush cleanly
                # (this also acquires reduce_stream() while external_hp_streams are held, reaching active_streams == 5).
                _, reduce_2g_plan = _make_ring_plans(rank, ws, input_tb=(128, 128))
                reduce_2g_prepared = bufs[3].prepare_plan(reduce_2g_plan)
                in_g0 = _full_cell(float(rank + 1))
                in_g1 = _full_cell(float((rank + 1) * 3))
                prev_rank_1 = float(((rank - 1) % ws) + 1)
                out_g0 = _full_cell(10.0)
                out_g1 = _full_cell(20.0)
                pending_done = bufs[3].group_reduce(
                    inputs=[in_g0, in_g1],
                    plan=reduce_2g_prepared,
                    outputs=[out_g0, out_g1],
                    reduce_op="sum",
                    acc_reduce=True,
                )[2]
                grown_b3 = bufs[3].ensure_capacity(2 * 1024 * 1024)
                self.assertGreaterEqual(grown_b3, 4 * 1024 * 1024)
                pending_done.release()
                self.assertTrue(torch.equal(out_g0, _full_cell(10.0 + prev_rank_1)))
                self.assertTrue(
                    torch.equal(out_g1, _full_cell(20.0 + prev_rank_1 * 3.0))
                )

                # Growing data window while a zero-copy slot lease is active on that buf_idx fails fast.
                buf0_cast_prepared = bufs[0].prepare_plan(cast_plan)
                _, _, zc_slot, zc_epoch, zc_done = bufs[0].group_cast(
                    inputs=[in_g0],
                    plan=buf0_cast_prepared,
                    zero_copy=True,
                )
                zc_done.wait(int(torch.cuda.current_stream(dev).cuda_stream))
                zc_done.release()
                try:
                    with self.assertRaisesRegex(RuntimeError, "zero-copy slot"):
                        bufs[0].ensure_capacity(2 * 1024 * 1024)
                finally:
                    bufs[0].release_slot(
                        zc_slot,
                        zc_epoch,
                        int(torch.cuda.current_stream(dev).cuda_stream),
                    )

                # Verify explicit input_ready_event fences cross-stream producers.
                prod_stream = torch.cuda.Stream(device=dev)
                ev_in = torch.cuda.Event()
                staged_in = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                torch.cuda.synchronize(dev)
                with torch.cuda.stream(prod_stream):
                    staged_in.fill_(float((rank + 1) * 77))
                    ev_in.record(prod_stream)
                ev_cast_outs, _, _, _, ev_done = bufs[0].group_cast(
                    inputs=[staged_in],
                    plan=buf0_cast_prepared,
                    zero_copy=False,
                    input_ready_event=int(ev_in.cuda_event),
                )
                ev_done.wait(int(torch.cuda.current_stream(dev).cuda_stream))
                ev_done.release()
                self.assertTrue(
                    torch.equal(
                        ev_cast_outs[0],
                        _full_cell(float((((rank - 1) % ws) + 1) * 77)),
                    )
                )

                # Regression check: releasing or GC-dropping a later deferred reduce B before
                # waiting on an earlier deferred reduce A must still record A's completion event
                # on reduce_stream so another non-blocking stream waiting on A observes A's write.
                reduce_1g_prepared = bufs[3].prepare_plan(reduce_plan)
                s_caller = torch.cuda.Stream(device=dev)
                s_consumer = torch.cuda.Stream(device=dev)
                for release_mode in ("explicit_release", "gc_destructor"):
                    in_a = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                    in_b = _full_cell(float((rank + 1) * 5))
                    out_a = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                    out_b = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                    exp_a = _full_cell(float((((rank - 1) % ws) + 1) * 9))
                    torch.cuda.synchronize(dev)
                    with torch.cuda.stream(s_caller):
                        torch.cuda._sleep(80_000_000)
                        in_a.fill_(float((rank + 1) * 9))
                        _, _, done_a = bufs[3].group_reduce(
                            inputs=[in_a],
                            plan=reduce_1g_prepared,
                            outputs=[out_a],
                            reduce_op="sum",
                            acc_reduce=True,
                        )
                        _, _, done_b = bufs[3].group_reduce(
                            inputs=[in_b],
                            plan=reduce_1g_prepared,
                            outputs=[out_b],
                            reduce_op="sum",
                            acc_reduce=True,
                        )
                    if release_mode == "explicit_release":
                        done_b.release()
                    else:
                        del done_b
                        gc.collect()
                    with torch.cuda.stream(s_consumer):
                        done_a.wait(int(s_consumer.cuda_stream))
                        snap_a = out_a.clone()
                    s_consumer.synchronize()
                    done_a.release()
                    self.assertTrue(
                        torch.equal(snap_a, exp_a),
                        msg=f"Out-of-order {release_mode} dropped cross-stream sync for earlier reduce A",
                    )
                    torch.cuda.synchronize(dev)

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])
            finally:
                for buf in bufs:
                    buf.destroy()

            # 3. Verify a second ProcessGroup (nonblocking NCCL config.blocking=0) with identical
            # global rank membership succeeds under headroom > 6 across all 4 buffers.
            nb_opts = dist.ProcessGroupNCCL.Options()
            nb_opts.config.blocking = 0
            dup_pg = dist.new_group(ranks=list(range(ws)), pg_options=nb_opts)
            assert dup_pg is not None
            dup_comm_ptr = extract_nccl_comm_ptr(dup_pg)
            with (
                switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "6"),
                self.assertRaisesRegex(
                    RuntimeError, r"must exceed active_device_symm_streams \+ 1 \(6\)"
                ),
            ):
                symm.SymmContext(dup_comm_ptr, rank, ws, group_ranks, dev)
            with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "7"):
                ctx_dup = symm.SymmContext(dup_comm_ptr, rank, ws, group_ranks, dev)
            try:
                dup_bufs = [
                    symm.SymmBuffer(ctx_dup, b, symm.kMaxSlots if b % 2 == 0 else 2)
                    for b in range(symm.kNumBuffers)
                ]
                try:
                    for b, dup_buf in enumerate(dup_bufs):
                        _verify_ring_cast(dup_buf, b, tag=10)
                    _verify_ring_reduce(dup_bufs[3], 3, tag=11)
                    torch.cuda.synchronize(dev)
                    dist.barrier(dup_pg, device_ids=[dev])
                finally:
                    for dup_buf in dup_bufs:
                        dup_buf.destroy()
            finally:
                del external_hp_streams
                ctx_dup.close()
            self.assertTrue(ctx_dup.is_closed)
            dist.destroy_process_group(dup_pg)

            # 4. Verify multiple heterogeneous intra-node ProcessGroups coexist simultaneously on
            # the same physical GPU while sharing DeviceStreamPool: single-rank [0],
            # reversed-rank [ws-1..0], disjoint halves, and strided even/odd.
            if ws >= 2:

                def _open_pg_symm(
                    pg: dist.ProcessGroup, buf_idx: int, num_slots: int
                ) -> tuple[Any, Any, Any, Any]:
                    g_ranks = dist.get_process_group_ranks(pg)
                    l_rank, l_ws = pg.rank(), pg.size()
                    s_ctx = symm.SymmContext(
                        extract_nccl_comm_ptr(pg), l_rank, l_ws, g_ranks, dev
                    )
                    s_buf = symm.SymmBuffer(s_ctx, buf_idx, num_slots)
                    c_p, r_p = _make_ring_plans(l_rank, l_ws)
                    return s_ctx, s_buf, c_p, r_p

                def _verify_mgr_ring(
                    pg: dist.ProcessGroup, buf_name: GrpCollBufferName, tag: int
                ) -> None:
                    mgr_buf = grpcoll_buffer_mgr.get_symm_buffer(pg, buf_name)
                    l_rank, l_ws = pg.rank(), pg.size()
                    c_p, r_p = _make_ring_plans(l_rank, l_ws)
                    _verify_group_ring(
                        mgr_buf.native_buffer, l_rank, l_ws, c_p, r_p, tag=tag
                    )

                primary_buf = symm.SymmBuffer(ctx, 0, symm.kMaxSlots)
                try:
                    _verify_ring_cast(primary_buf, 0, tag=20)

                    # 4a. Single-rank subgroup [0] live alongside primary ctx [0..ws-1].
                    sub_pg = dist.new_group(ranks=[0])
                    sub_ctx: Any = None
                    sub_buf: Any = None
                    try:
                        if rank == 0:
                            assert sub_pg is not None
                            sub_ctx, sub_buf, c1, r1 = _open_pg_symm(sub_pg, 0, 2)
                            self.assertEqual(sub_ctx.group_size, 1)
                            _verify_group_ring(sub_buf, 0, 1, c1, r1, tag=1)

                        _verify_ring_cast(primary_buf, 0, tag=21)
                        _verify_ring_reduce(primary_buf, 0, tag=22)

                        if rank == 0:
                            c1, r1 = _make_ring_plans(0, 1)
                            _verify_group_ring(sub_buf, 0, 1, c1, r1, tag=2)
                    finally:
                        if sub_buf is not None:
                            sub_buf.destroy()
                        if sub_ctx is not None:
                            sub_ctx.close()
                        dist.barrier(self.process_group, device_ids=[dev])
                        _destroy_pgs(sub_pg)

                    # 4b. Reversed-rank group [ws-1..0] plus disjoint halves and strided even/odd
                    # subgroups (ws >= 4) coexisting simultaneously with primary ctx [0..ws-1].
                    rev_ranks = list(reversed(range(ws)))
                    rev_pg = dist.new_group(ranks=rev_ranks, sort_ranks=False)
                    assert rev_pg is not None
                    self.assertEqual(dist.get_process_group_ranks(rev_pg), rev_ranks)

                    half_pgs: list[Any] = []
                    stride_pgs: list[Any] = []
                    my_half_pg: Any = None
                    my_stride_pg: Any = None
                    if ws >= 4:
                        mid = ws // 2
                        half_pgs = [
                            dist.new_group(ranks=list(range(0, mid))),
                            dist.new_group(ranks=list(range(mid, ws))),
                        ]
                        my_half_pg = half_pgs[0 if rank < mid else 1]
                        stride_pgs = [
                            dist.new_group(ranks=list(range(0, ws, 2))),
                            dist.new_group(ranks=list(range(1, ws, 2))),
                        ]
                        my_stride_pg = stride_pgs[rank % 2]

                    opened: list[tuple[Any, Any]] = []
                    try:
                        rev_ctx, rev_buf, rev_c, rev_r = _open_pg_symm(rev_pg, 1, 4)
                        opened.append((rev_ctx, rev_buf))
                        if ws >= 4:
                            assert my_half_pg is not None and my_stride_pg is not None
                            half_ctx, half_buf, half_c, half_r = _open_pg_symm(
                                my_half_pg, 2, 2
                            )
                            opened.append((half_ctx, half_buf))
                            stride_ctx, stride_buf, stride_c, stride_r = _open_pg_symm(
                                my_stride_pg, 3, 2
                            )
                            opened.append((stride_ctx, stride_buf))

                        _verify_ring_cast(primary_buf, 0, tag=31)
                        _verify_group_ring(rev_buf, rev_pg.rank(), ws, rev_c, rev_r, 41)
                        if ws >= 4:
                            for pg_i, buf_i, c_i, r_i, t_i in (
                                (my_half_pg, half_buf, half_c, half_r, 51),
                                (my_stride_pg, stride_buf, stride_c, stride_r, 61),
                            ):
                                _verify_group_ring(
                                    buf_i, pg_i.rank(), pg_i.size(), c_i, r_i, t_i
                                )
                        _verify_ring_reduce(primary_buf, 0, tag=32)
                        _verify_group_ring(rev_buf, rev_pg.rank(), ws, rev_c, rev_r, 42)
                        torch.cuda.synchronize(dev)
                        dist.barrier(self.process_group, device_ids=[dev])
                    finally:
                        for s_ctx, s_buf in reversed(opened):
                            s_buf.destroy()
                        for s_ctx, _ in reversed(opened):
                            s_ctx.close()

                    # Verify primary ctx remains healthy after heterogeneous contexts close.
                    _verify_ring_cast(primary_buf, 0, tag=33)
                    _verify_ring_reduce(primary_buf, 0, tag=34)

                    # 4c. Verify grpcoll_buffer_mgr manages heterogeneous ProcessGroups concurrently.
                    with switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"):
                        grpcoll_buffer_mgr.initialize(
                            rev_pg, GrpCollConfig(symm_num_slots=2)
                        )
                        if ws >= 4:
                            assert my_half_pg is not None
                            grpcoll_buffer_mgr.initialize(
                                my_half_pg, GrpCollConfig(symm_num_slots=4)
                            )
                        try:
                            _verify_mgr_ring(
                                rev_pg, GrpCollBufferName.GroupCastDefault, tag=71
                            )
                            _verify_mgr_ring(
                                rev_pg, GrpCollBufferName.GroupReduceDefault, tag=72
                            )
                            if ws >= 4:
                                assert my_half_pg is not None
                                _verify_mgr_ring(
                                    my_half_pg,
                                    GrpCollBufferName.GroupCastDefault,
                                    tag=81,
                                )
                            _verify_ring_cast(primary_buf, 0, tag=35)
                            _verify_ring_reduce(primary_buf, 0, tag=36)
                            torch.cuda.synchronize(dev)
                            dist.barrier(self.process_group, device_ids=[dev])
                        finally:
                            if ws >= 4 and my_half_pg is not None:
                                grpcoll_buffer_mgr.release_group(my_half_pg)
                            grpcoll_buffer_mgr.release_group(rev_pg)

                    dist.barrier(self.process_group, device_ids=[dev])
                    _destroy_pgs(*stride_pgs, *half_pgs, rev_pg)
                finally:
                    primary_buf.destroy()
        finally:
            ctx.close()

        self.assertTrue(ctx.is_closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            symm.SymmBuffer(ctx, 0, symm.kMaxSlots)

        # 5. Closing the last SymmContext unbinds DeviceStreamPool so a different group can bind.
        if ws >= 2:
            rebind_pg = dist.new_group(ranks=[0])
            if rank == 0:
                assert rebind_pg is not None
                rebind_ctx = symm.SymmContext(
                    extract_nccl_comm_ptr(rebind_pg), 0, 1, [0], dev
                )
                self.assertEqual(rebind_ctx.group_size, 1)
                rebind_ctx.close()
            dist.barrier(self.process_group, device_ids=[dev])
            _destroy_pgs(rebind_pg)

        # 6. Verify GrpCollConfig.symm_num_slots propagates through grpcoll_buffer_mgr into
        # SymmGrpCollBuffer and drives slot wrap-around on the underlying SymmBuffer.
        with switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"):
            grpcoll_buffer_mgr.initialize(
                self.process_group, GrpCollConfig(symm_num_slots=2)
            )
            try:
                cast_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastDefault
                )
                reduce_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupReduceDefault
                )
                self.assertEqual(cast_buf.num_slots, 2)
                self.assertEqual(reduce_buf.num_slots, 2)
                self.assertEqual(
                    grpcoll_buffer_mgr.get_config(self.process_group).symm_num_slots, 2
                )

                x_slot = _full_cell(float(rank + 1))
                exp_slot = _full_cell(float(((rank - 1) % ws) + 1))
                observed_slots: list[int] = []
                stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
                cast_buf_prepared = cast_buf.native_buffer.prepare_plan(cast_plan)
                for _ in range(3):
                    (
                        recv_outs,
                        _,
                        slot_idx,
                        epoch,
                        done_ev,
                    ) = cast_buf.native_buffer.group_cast(
                        inputs=[x_slot],
                        plan=cast_buf_prepared,
                        zero_copy=True,
                    )
                    done_ev.wait(stream_ptr)
                    done_ev.release()
                    self.assertTrue(torch.equal(recv_outs[0], exp_slot))
                    observed_slots.append(int(slot_idx))
                    cast_buf.native_buffer.release_slot(slot_idx, epoch, stream_ptr)
                self.assertEqual(observed_slots, [0, 1, 0])

                grpcoll_buffer_mgr.initialize(
                    self.process_group, GrpCollConfig(symm_num_slots=4)
                )
                with self.assertRaisesRegex(
                    RuntimeError, "mismatches configured symm_num_slots=4"
                ):
                    grpcoll_buffer_mgr.get_symm_buffer(
                        self.process_group, GrpCollBufferName.GroupCastDefault
                    )
            finally:
                grpcoll_buffer_mgr.release_group(self.process_group)

            grpcoll_buffer_mgr.initialize(
                self.process_group, GrpCollConfig(symm_num_slots=symm.kMaxSlots)
            )
            try:
                qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastQO
                )
                self.assertEqual(qo_buf.num_slots, symm.kMaxSlots)
                _verify_ring_cast(qo_buf.native_buffer, 2, tag=99)

                gr_qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupReduceQO
                )
                self.assertEqual(gr_qo_buf.num_slots, symm.kMaxSlots)
                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])
            finally:
                grpcoll_buffer_mgr.release_group(self.process_group)

        if ws == 1:
            self._verify_ws1_cross_stream_and_destroy_device_guard(
                comm_ptr, dev, cast_plan, reduce_plan
            )
            self._verify_jit_runtime_behaviors(comm_ptr, dev, cast_plan, reduce_plan)
        elif ws == 2:
            self._verify_jit_compile_failure_multi_rank_recovery(
                comm_ptr, rank, ws, group_ranks, dev, cast_plan, reduce_plan
            )

        if rank == 0:
            print(
                f"[PASSED] test_grpcoll_symm_context lifecycle_and_growth ws={ws}",
                flush=True,
            )

    def _verify_jit_compile_failure_multi_rank_recovery(
        self,
        comm_ptr: int,
        rank: int,
        ws: int,
        group_ranks: list[int],
        dev: int,
        cast_plan: Any,
        reduce_plan: Any,
    ) -> None:
        """Verify JIT compile failures leave epoch_ untouched and allow multi-rank ring wraparound reuse."""
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)
        try:
            cast_buf = symm.SymmBuffer(ctx, 0, 2)
            reduce_buf = symm.SymmBuffer(ctx, 1, 2)
            try:
                cast_prepared = cast_buf.prepare_plan(cast_plan)
                reduce_prepared = reduce_buf.prepare_plan(reduce_plan)
                stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
                prev_rank = (rank - 1) % ws

                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    empty_cache = root / f"empty_r{rank}"
                    partial_cache = root / f"partial_r{rank}"

                    # 1) Cold compile failure on both group_cast (TMA send) and group_reduce (TMA send + epilogue)
                    # must leave epoch_ unchanged on every rank.
                    symm.configure_jit(None, str(empty_cache))
                    with switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"):
                        src = torch.full(
                            (4, 32), float(rank + 1), dtype=torch.float32, device=dev
                        )
                        out = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                        with self.assertRaisesRegex(
                            RuntimeError, "MAGI_ATTENTION_JIT_COMPILE_DISABLED"
                        ):
                            cast_buf.group_cast(
                                inputs=[src], plan=cast_prepared, zero_copy=False
                            )
                        self.assertEqual(cast_buf.epoch, 0)

                        with self.assertRaisesRegex(
                            RuntimeError, "MAGI_ATTENTION_JIT_COMPILE_DISABLED"
                        ):
                            reduce_buf.group_reduce(
                                inputs=[src],
                                plan=reduce_prepared,
                                outputs=[out],
                                reduce_op="sum",
                                acc_reduce=True,
                            )
                        self.assertEqual(reduce_buf.epoch, 0)

                    # 2) Pre-warm cast_tma_send only into partial_cache, then disable compilation:
                    # group_reduce must still fail BEFORE ++epoch_ when its deferred epilogue kernel is uncached.
                    symm.configure_jit(None, str(partial_cache))
                    with switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "0"):
                        warm_src = torch.full(
                            (4, 32), float(rank + 10), dtype=torch.float32, device=dev
                        )
                        warm_outs, _, _, _, warm_done = cast_buf.group_cast(
                            inputs=[warm_src],
                            plan=cast_prepared,
                            zero_copy=False,
                            debug_wait_timeout_ms=5000,
                        )
                        warm_done.wait(stream_ptr)
                        warm_done.release()
                        torch.cuda.synchronize(dev)
                        self.assertTrue(
                            torch.equal(
                                warm_outs[0],
                                torch.full(
                                    (4, 32),
                                    float(prev_rank + 10),
                                    dtype=torch.float32,
                                    device=dev,
                                ),
                            )
                        )
                        self.assertEqual(cast_buf.epoch, 1)

                    symm.clear_jit_cache()
                    with switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"):
                        out = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                        with self.assertRaisesRegex(
                            RuntimeError, "MAGI_ATTENTION_JIT_COMPILE_DISABLED"
                        ):
                            reduce_buf.group_reduce(
                                inputs=[warm_src],
                                plan=reduce_prepared,
                                outputs=[out],
                                reduce_op="sum",
                                acc_reduce=True,
                            )
                        self.assertEqual(reduce_buf.epoch, 0)

                    # 3) Restore JIT and run 6 consecutive multi-rank rounds (> num_slots=2) on BOTH buffers
                    # with watchdog timeout enabled so any missing released_from signal would trap immediately.
                    symm.configure_jit(None, None)
                    for step in range(6):
                        val = float((step + 1) * 10 + rank + 1)
                        expected_peer = float((step + 1) * 10 + prev_rank + 1)
                        src = torch.full((4, 32), val, dtype=torch.float32, device=dev)

                        c_outs, _, _, _, c_done = cast_buf.group_cast(
                            inputs=[src],
                            plan=cast_prepared,
                            zero_copy=False,
                            debug_wait_timeout_ms=5000,
                        )
                        c_done.wait(stream_ptr)
                        c_done.release()

                        r_out = torch.full(
                            (4, 32), 2.0, dtype=torch.float32, device=dev
                        )
                        _, _, r_done = reduce_buf.group_reduce(
                            inputs=[src],
                            plan=reduce_prepared,
                            outputs=[r_out],
                            reduce_op="sum",
                            acc_reduce=True,
                            debug_wait_timeout_ms=5000,
                        )
                        r_done.wait(stream_ptr)
                        r_done.release()
                        torch.cuda.synchronize(dev)

                        self.assertTrue(
                            torch.equal(
                                c_outs[0],
                                torch.full(
                                    (4, 32),
                                    expected_peer,
                                    dtype=torch.float32,
                                    device=dev,
                                ),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                r_out,
                                torch.full(
                                    (4, 32),
                                    2.0 + expected_peer,
                                    dtype=torch.float32,
                                    device=dev,
                                ),
                            )
                        )
                    self.assertEqual(cast_buf.epoch, 7)
                    self.assertEqual(reduce_buf.epoch, 6)
                    dist.barrier(self.process_group, device_ids=[dev])
            finally:
                symm.configure_jit(None, None)
                reduce_buf.destroy()
                cast_buf.destroy()
        finally:
            ctx.close()

    def _verify_jit_runtime_behaviors(
        self,
        comm_ptr: int,
        dev: int,
        cast_plan: Any,
        reduce_plan: Any,
    ) -> None:
        """Verify cubin JIT cold compile, ASM dump, spill check, disk cache hit, fallback cache, and header invalidation."""
        ctx = symm.SymmContext(comm_ptr, 0, 1, [0], dev)
        try:
            buf = symm.SymmBuffer(ctx, 0, 4)
            try:
                cast_prepared = buf.prepare_plan(cast_plan)
                reduce_prepared = buf.prepare_plan(reduce_plan)
                src = torch.full((4, 32), 3.5, dtype=torch.float32, device=dev)
                lse_in = torch.full((4, 2), 1.25, dtype=torch.float32, device=dev)
                lse_plan = symm.compile_group_reduce_plan(
                    rank=0,
                    world_size=1,
                    input_split_sizes_per_rank=[[4]],
                    output_split_sizes_per_rank=[[4]],
                    dst_index_per_rank=[[0]],
                    src_indices_per_rank=[[[0]]],
                    input_tb=[128],
                    num_heads=2,
                    lse_elem_bytes=4,
                )
                lse_prepared = buf.prepare_plan(lse_plan)

                with tempfile.TemporaryDirectory() as tmpdir:
                    root = Path(tmpdir)
                    cache_a = root / "cache_a"
                    cache_b = root / "cache_b"
                    cache_hdr = root / "cache_hdr"
                    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

                    def _run_cast() -> torch.Tensor:
                        outs, _, _, _, done = buf.group_cast(
                            inputs=[src], plan=cast_prepared, zero_copy=False
                        )
                        done.wait(stream_ptr)
                        done.release()
                        torch.cuda.synchronize(dev)
                        return outs[0]

                    def _run_reduce() -> torch.Tensor:
                        out = torch.full((4, 32), 1.5, dtype=torch.float32, device=dev)
                        _, _, done = buf.group_reduce(
                            inputs=[src],
                            plan=reduce_prepared,
                            outputs=[out],
                            reduce_op="sum",
                            acc_reduce=True,
                        )
                        done.wait(stream_ptr)
                        done.release()
                        torch.cuda.synchronize(dev)
                        return out

                    def _run_lse_reduce() -> tuple[torch.Tensor, torch.Tensor]:
                        src_3d = src.view(4, 2, 16)
                        out = torch.zeros((4, 2, 16), dtype=torch.float32, device=dev)
                        out_lse = torch.full(
                            (4, 2), float("-inf"), dtype=torch.float32, device=dev
                        )
                        _, _, done = buf.group_reduce(
                            inputs=[src_3d],
                            plan=lse_prepared,
                            outputs=[out],
                            reduce_op="lse",
                            acc_reduce=False,
                            input_lse=lse_in,
                            output_lse=out_lse,
                        )
                        done.wait(stream_ptr)
                        done.release()
                        torch.cuda.synchronize(dev)
                        return out, out_lse

                    # 1) Cold miss under MAGI_ATTENTION_JIT_COMPILE_DISABLED=1 must fail fast.
                    symm.configure_jit(None, str(cache_a))
                    with (
                        switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"),
                        self.assertRaisesRegex(
                            RuntimeError, "MAGI_ATTENTION_JIT_COMPILE_DISABLED"
                        ),
                    ):
                        _run_cast()

                    # 2) Cold compile with PTX/SASS dump + register spill check.
                    with switch_env(
                        {
                            "MAGI_ATTENTION_JIT_COMPILE_DISABLED": "0",
                            "MAGI_ATTENTION_GRPCOLL_SYMM_JIT_DUMP_ASM": "1",
                            "MAGI_ATTENTION_GRPCOLL_SYMM_JIT_CHECK_NO_SPILLS": "1",
                        }
                    ):
                        self.assertTrue(torch.equal(_run_cast(), src))
                        self.assertTrue(
                            torch.equal(
                                _run_reduce(),
                                torch.full(
                                    (4, 32), 5.0, dtype=torch.float32, device=dev
                                ),
                            )
                        )
                        lse_out, lse_out_lse = _run_lse_reduce()
                        self.assertTrue(torch.allclose(lse_out, src.view(4, 2, 16)))
                        self.assertTrue(torch.allclose(lse_out_lse, lse_in))

                        entries = sorted((cache_a / "cache").iterdir())
                        self.assertGreaterEqual(len(entries), 3)
                        for entry in entries:
                            self.assertTrue((entry / ".committed").is_file())
                            self.assertGreater(
                                (entry / "kernel.cubin").stat().st_size, 0
                            )
                            self.assertGreater((entry / "kernel.ptx").stat().st_size, 0)
                            self.assertGreater(
                                (entry / "kernel.sass").stat().st_size, 0
                            )
                            self.assertTrue((entry / "meta.txt").is_file())

                        # 3) Warm disk reload must work with compilation disabled.
                        symm.clear_jit_cache()
                        with switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"):
                            self.assertTrue(torch.equal(_run_cast(), src))
                            self.assertTrue(
                                torch.equal(
                                    _run_reduce(),
                                    torch.full(
                                        (4, 32), 5.0, dtype=torch.float32, device=dev
                                    ),
                                )
                            )

                        # 4) Colon-separated read-only fallback cache hits cache_a without writing cache_b.
                        symm.configure_jit(None, f"{cache_b}:{cache_a}")
                        with switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"):
                            self.assertTrue(torch.equal(_run_cast(), src))
                        self.assertFalse((cache_b / "cache").exists())

                    # 5) Editing a transitive header invalidates the content digest.
                    src_include = (
                        Path(symm.__file__).resolve().parent
                        / "csrc"
                        / "comm"
                        / "grpcoll_symm"
                        / "include"
                    )
                    tmp_include = root / "include"
                    shutil.copytree(src_include, tmp_include)
                    symm.configure_jit(str(tmp_include), str(cache_hdr))
                    with switch_env(
                        {
                            "MAGI_ATTENTION_JIT_COMPILE_DISABLED": "0",
                            "MAGI_ATTENTION_GRPCOLL_SYMM_JIT_DUMP_ASM": "0",
                        }
                    ):
                        self.assertTrue(torch.equal(_run_cast(), src))
                        first_entries = {
                            p.name for p in (cache_hdr / "cache").iterdir()
                        }
                        self.assertEqual(len(first_entries), 1)

                        cfg_cuh = tmp_include / "grpcoll_symm" / "common" / "config.cuh"
                        cfg_cuh.write_text(
                            cfg_cuh.read_text() + "\n// jit_invalidation_probe\n"
                        )
                        symm.clear_jit_cache()
                        with (
                            switch_env("MAGI_ATTENTION_JIT_COMPILE_DISABLED", "1"),
                            self.assertRaisesRegex(
                                RuntimeError, "MAGI_ATTENTION_JIT_COMPILE_DISABLED"
                            ),
                        ):
                            _run_cast()

                        self.assertTrue(torch.equal(_run_cast(), src))
                        second_entries = {
                            p.name for p in (cache_hdr / "cache").iterdir()
                        }
                        self.assertEqual(len(second_entries), 2)
                        self.assertGreater(len(second_entries - first_entries), 0)
            finally:
                symm.configure_jit(None, None)
                buf.destroy()
        finally:
            ctx.close()

    def _verify_ws1_cross_stream_and_destroy_device_guard(
        self,
        comm_ptr: int,
        dev: int,
        cast_plan: Any,
        reduce_plan: Any,
    ) -> None:
        """Verify ws=1 cross-stream slot reuse (num_slots=1), window re-attach cache, and cross-device destroy()."""
        ctx = symm.SymmContext(comm_ptr, 0, 1, [0], dev)
        try:
            default_stream = torch.cuda.current_stream(dev)
            default_stream_ptr = int(default_stream.cuda_stream)
            consumer_stream = torch.cuda.Stream(device=dev)
            consumer_stream_ptr = int(consumer_stream.cuda_stream)

            cast_buf = symm.SymmBuffer(ctx, 0, 1)
            reduce_buf = symm.SymmBuffer(ctx, 1, 1)
            try:
                cast_prepared = cast_buf.prepare_plan(cast_plan)
                reduce_prepared = reduce_buf.prepare_plan(reduce_plan)

                # 1) ws=1 zero-copy group_cast with num_slots=1: epoch 2 on comm_stream must wait for
                # consumer_stream's delayed release_slot(ev_release) before overwriting slot 0.
                x1 = torch.full((4, 32), 11.0, dtype=torch.float32, device=dev)
                x2 = torch.full((4, 32), 99.0, dtype=torch.float32, device=dev)
                torch.cuda.synchronize(dev)

                zc_outs1, _, slot1, ep1, done1 = cast_buf.group_cast(
                    inputs=[x1], plan=cast_prepared, zero_copy=True
                )
                self.assertEqual((slot1, ep1), (0, 1))
                with torch.cuda.stream(consumer_stream):
                    done1.wait(consumer_stream_ptr)
                    torch.cuda._sleep(150_000_000)
                    snap1 = zc_outs1[0].clone()
                    cast_buf.release_slot(slot1, ep1, consumer_stream_ptr)
                done1.release()

                zc_outs2, _, slot2, ep2, done2 = cast_buf.group_cast(
                    inputs=[x2], plan=cast_prepared, zero_copy=True
                )
                self.assertEqual((slot2, ep2), (0, 2))
                done2.wait(default_stream_ptr)
                done2.release()
                snap2 = zc_outs2[0].clone()
                cast_buf.release_slot(slot2, ep2, default_stream_ptr)
                torch.cuda.synchronize(dev)
                self.assertTrue(
                    torch.equal(snap1, x1),
                    msg="ws=1 epoch-2 group_cast overwrote slot 0 before consumer_stream release_slot",
                )
                self.assertTrue(torch.equal(snap2, x2))

                # 2) ws=1 deferred group_reduce with num_slots=1: epoch 2 on comm_stream must wait for
                # consumer_stream's delayed epilogue (ev_release) before overwriting slot 0.
                r1 = torch.full((4, 32), 23.0, dtype=torch.float32, device=dev)
                r2 = torch.full((4, 32), 77.0, dtype=torch.float32, device=dev)
                out1 = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                out2 = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                torch.cuda.synchronize(dev)

                _, _, r_done1 = reduce_buf.group_reduce(
                    inputs=[r1],
                    plan=reduce_prepared,
                    outputs=[out1],
                    reduce_op="sum",
                    acc_reduce=False,
                )
                with torch.cuda.stream(consumer_stream):
                    torch.cuda._sleep(150_000_000)
                    r_done1.wait(consumer_stream_ptr)
                r_done1.release()

                _, _, r_done2 = reduce_buf.group_reduce(
                    inputs=[r2],
                    plan=reduce_prepared,
                    outputs=[out2],
                    reduce_op="sum",
                    acc_reduce=False,
                )
                r_done2.wait(default_stream_ptr)
                r_done2.release()
                torch.cuda.synchronize(dev)
                self.assertTrue(
                    torch.equal(out1, r1),
                    msg="ws=1 epoch-2 group_reduce overwrote slot 0 before consumer_stream epilogue",
                )
                self.assertTrue(torch.equal(out2, r2))

                # Reuse one slot across both ev_ready consumers and consecutive copy-outs.
                mixed_cast = reduce_buf.prepare_plan(cast_plan)
                _, _, pending = reduce_buf.group_reduce(
                    inputs=[r1],
                    plan=reduce_prepared,
                    outputs=[out2],
                    reduce_op="sum",
                    acc_reduce=False,
                )
                views, _, slot, epoch, ready = reduce_buf.group_cast(
                    inputs=[x1], plan=mixed_cast, zero_copy=True
                )
                with torch.cuda.stream(consumer_stream):
                    ready.wait(consumer_stream_ptr)
                    torch.cuda._sleep(20_000_000)
                    snapshot = views[0].clone()
                    reduce_buf.release_slot(slot, epoch, consumer_stream_ptr)
                ready.release()
                copies = [
                    reduce_buf.group_cast(inputs=[x], plan=mixed_cast, zero_copy=False)
                    for x in (x2, r2)
                ]
                pending.wait(default_stream_ptr)
                pending.release()
                for (outputs, _, _, _, done), expected in zip(copies, (x2, r2)):
                    done.wait(default_stream_ptr)
                    done.release()
                    self.assertTrue(torch.equal(outputs[0], expected))
                self.assertTrue(torch.equal(out2, r1))
                self.assertTrue(torch.equal(snapshot, x1))
            finally:
                reduce_buf.destroy()
                cast_buf.destroy()

            # 3) Re-attach a fresh SymmBuffer onto buf_idx=0 with an already-registered data window
            # (win_bytes > 0 in ctor, hitting ensure_capacity fast-path) and verify cross-device destroy().
            reattached_buf = symm.SymmBuffer(ctx, 0, 1)
            try:
                re_cast_plan = reattached_buf.prepare_plan(cast_plan)
                re_reduce_plan = reattached_buf.prepare_plan(reduce_plan)
                re_in = torch.full((4, 32), 42.0, dtype=torch.float32, device=dev)
                re_outs, _, _, _, re_ev = reattached_buf.group_cast(
                    inputs=[re_in], plan=re_cast_plan, zero_copy=False
                )
                re_ev.wait(default_stream_ptr)
                re_ev.release()
                torch.cuda.synchronize(dev)
                self.assertTrue(torch.equal(re_outs[0], re_in))

                if torch.cuda.device_count() >= 2:
                    other_dev = (dev + 1) % torch.cuda.device_count()
                    _, _, zc_s, zc_e, zc_ev = reattached_buf.group_cast(
                        inputs=[re_in], plan=re_cast_plan, zero_copy=True
                    )
                    zc_ev.wait(default_stream_ptr)
                    zc_ev.release()
                    try:
                        torch.cuda.set_device(other_dev)
                        with self.assertRaisesRegex(RuntimeError, "zero-copy slot"):
                            reattached_buf.destroy()
                        self.assertEqual(torch.cuda.current_device(), other_dev)
                    finally:
                        torch.cuda.set_device(dev)
                    reattached_buf.release_slot(zc_s, zc_e, default_stream_ptr)

                    pending_out = torch.zeros_like(re_in)
                    _, _, pending_done = reattached_buf.group_reduce(
                        inputs=[re_in],
                        plan=re_reduce_plan,
                        outputs=[pending_out],
                        reduce_op="sum",
                        acc_reduce=False,
                    )
                    try:
                        torch.cuda.set_device(other_dev)
                        reattached_buf.destroy()
                        self.assertEqual(torch.cuda.current_device(), other_dev)
                    finally:
                        torch.cuda.set_device(dev)
                    pending_done.release()
                    self.assertTrue(torch.equal(pending_out, re_in))
            finally:
                reattached_buf.destroy()
        finally:
            ctx.close()

    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS2(TestGrpCollSymmContextBase):
    _world_size = 2


class TestGrpCollSymmContextWS3(TestGrpCollSymmContextBase):
    _world_size = 3


class TestGrpCollSymmContextWS4(TestGrpCollSymmContextBase):
    _world_size = 4


class TestGrpCollSymmContextWS5(TestGrpCollSymmContextBase):
    _world_size = 5


class TestGrpCollSymmContextWS6(TestGrpCollSymmContextBase):
    _world_size = 6


class TestGrpCollSymmContextWS7(TestGrpCollSymmContextBase):
    _world_size = 7


class TestGrpCollSymmContextWS8(TestGrpCollSymmContextBase):
    _world_size = 8


if __name__ == "__main__":
    run_tests()
