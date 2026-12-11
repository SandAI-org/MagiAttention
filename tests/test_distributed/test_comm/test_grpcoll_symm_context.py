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

import importlib
import importlib.util
import unittest
from typing import Any

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.common.enum import GrpCollBufferName
from magi_attention.testing.dist_common import (
    DistTestBase,
    skip_if_world_size_filtered,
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

    @property
    def world_size(self) -> int:
        return 1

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

        with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "1"):
            with self.assertRaisesRegex(RuntimeError, "CUDA_DEVICE_MAX_CONNECTIONS=1"):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "2"):
            with self.assertRaisesRegex(
                RuntimeError, r"must exceed active_device_symm_streams \+ 1 \(2\)"
            ):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "0"):
            with self.assertRaisesRegex(RuntimeError, "CUDA_DEVICE_MAX_CONNECTIONS"):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with self.assertRaisesRegex(RuntimeError, "non-null NCCL communicator"):
            symm.SymmContext(0, rank, ws, group_ranks, dev)

        cast_plan = symm.compile_group_cast_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=[[4]] * ws,
            output_split_sizes_per_rank=[[4]] * ws,
            dst_indices_per_rank=[[[(r + 1) % ws]] for r in range(ws)],
            src_index_per_rank=[[(r - 1) % ws] for r in range(ws)],
            input_tb=[128],
        )
        reduce_plan = symm.compile_group_reduce_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=[[4]] * ws,
            output_split_sizes_per_rank=[[4]] * ws,
            dst_index_per_rank=[[(r + 1) % ws] for r in range(ws)],
            src_indices_per_rank=[[[(r - 1) % ws]] for r in range(ws)],
            input_tb=[128],
        )

        def _verify_ring_cast(buf: Any, buf_idx: int, tag: int) -> None:
            src_val = float((rank + 1) * 1000 + buf_idx * 17 + tag)
            exp_val = float(((rank - 1) % ws + 1) * 1000 + buf_idx * 17 + tag)
            x = torch.full((4, 32), src_val, dtype=torch.float32, device=dev)
            recv_outs, _, _, _, done_ev = buf.group_cast(
                inputs=[x], plan=cast_plan, zero_copy=False, async_op=False
            )
            done_ev.release()
            expected = torch.full((4, 32), exp_val, dtype=torch.float32, device=dev)
            self.assertTrue(torch.equal(recv_outs[0], expected))

        def _verify_ring_reduce(buf: Any, buf_idx: int, tag: int) -> None:
            src_val = float((rank + 1) * 2000 + buf_idx * 19 + tag)
            exp_val = float(((rank - 1) % ws + 1) * 2000 + buf_idx * 19 + tag)
            x = torch.full((4, 32), src_val, dtype=torch.float32, device=dev)
            red_outs, _, done_ev = buf.group_reduce(
                inputs=[x],
                plan=reduce_plan,
                reduce_op="sum",
                acc_reduce=False,
                async_op=False,
            )
            done_ev.release()
            expected = torch.full((4, 32), exp_val, dtype=torch.float32, device=dev)
            self.assertTrue(torch.equal(red_outs[0], expected))

        # 2. Construct primary SymmContext, exercise SymmBuffer.ensure_capacity overflow/no-op/growth,
        # and verify DeviceStreamPool headroom plus 32-slot high-priority stream pool wrap-around.
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)
        try:
            self.assertFalse(ctx.is_closed)
            self.assertEqual(ctx.device_id, dev)
            self.assertEqual(ctx.group_rank, rank)
            self.assertEqual(ctx.group_size, ws)

            bufs = [
                symm.SymmBuffer(ctx, 0, symm.kMaxSlots),
                symm.SymmBuffer(ctx, 1, 2),
                symm.SymmBuffer(ctx, 2, symm.kMaxSlots),
                symm.SymmBuffer(ctx, 3, 2),
            ]
            try:
                with self.assertRaisesRegex(RuntimeError, "min_slot_bytes overflows"):
                    bufs[0].ensure_capacity((1 << 64) - 100)
                init_win = bufs[0].ensure_capacity(64 * 1024)
                self.assertGreaterEqual(init_win, 2 * 1024 * 1024)
                self.assertGreaterEqual(bufs[0].slot_stride_bytes, 64 * 1024)
                # Smaller request is a monotonic no-op returning the same window size.
                self.assertEqual(bufs[0].ensure_capacity(16 * 1024), init_win)
                # Larger request grows the window and increases slot_stride_bytes.
                grown_win = bufs[0].ensure_capacity(1024 * 1024)
                self.assertGreater(grown_win, init_win)
                self.assertGreaterEqual(bufs[0].slot_stride_bytes, 1024 * 1024)

                # Allocate comm streams for buf_idx 0..2 (active_streams == 3).
                for b in range(3):
                    _verify_ring_cast(bufs[b], b, tag=1)

                # Allocating the 4th comm stream would make active_streams == 4, requiring
                # CUDA_DEVICE_MAX_CONNECTIONS > 5 (rejected at 5).
                with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "5"):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        r"must exceed active_device_symm_streams \+ 1 \(5\)",
                    ):
                        bufs[3].upload_plan_descriptors(cast_plan)

                # Exhaust 31 entries of PyTorch's 32-entry high-priority stream pool before
                # acquiring comm_stream(3) and reduce_stream() (active_streams == 5).
                highest_prio = torch.cuda.Stream.priority_range()[1]
                external_hp_streams = [
                    torch.cuda.Stream(device=dev, priority=highest_prio)
                    for _ in range(31)
                ]
                _verify_ring_cast(bufs[3], 3, tag=1)
                _verify_ring_reduce(bufs[3], 3, tag=2)

                # Regression check: back-to-back user symmetric window allocations (potentially
                # contiguous in virtual address space) both resolve cleanly for 2-group direct
                # symmetric-output group_reduce, and explicit input_ready_event fences cross-stream producers.
                adj_t0 = ctx.allocate_symm_tensor([4, 32], torch.float32)
                adj_t1 = ctx.allocate_symm_tensor([4, 32], torch.float32)
                adj_t0.fill_(10.0)
                adj_t1.fill_(20.0)
                reduce_2g_plan = symm.compile_group_reduce_plan(
                    rank=rank,
                    world_size=ws,
                    input_split_sizes_per_rank=[[4]] * ws,
                    output_split_sizes_per_rank=[[4]] * ws,
                    dst_index_per_rank=[[(r + 1) % ws] for r in range(ws)],
                    src_indices_per_rank=[[[(r - 1) % ws]] for r in range(ws)],
                    input_tb=[128, 128],
                )
                in_g0 = torch.full(
                    (4, 32), float(rank + 1), dtype=torch.float32, device=dev
                )
                in_g1 = torch.full(
                    (4, 32), float((rank + 1) * 3), dtype=torch.float32, device=dev
                )
                bufs[3].group_reduce(
                    inputs=[in_g0, in_g1],
                    plan=reduce_2g_plan,
                    outputs=[adj_t0, adj_t1],
                    reduce_op="sum",
                    acc_reduce=True,
                    async_op=False,
                )[2].release()
                prev_rank_1 = float(((rank - 1) % ws) + 1)
                self.assertTrue(
                    torch.equal(
                        adj_t0,
                        torch.full(
                            (4, 32), 10.0 + prev_rank_1, dtype=torch.float32, device=dev
                        ),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        adj_t1,
                        torch.full(
                            (4, 32),
                            20.0 + prev_rank_1 * 3.0,
                            dtype=torch.float32,
                            device=dev,
                        ),
                    )
                )
                ctx.clear_symm_tensors()

                # Verify monotonic per-buffer direct_out_windows_ pool lifecycle:
                # validation, initial allocation, zero-sync smaller reuse, monotonic growth,
                # deferred-reduce draining on growth, and 1-hop group_reduce into sliced views.
                with self.assertRaisesRegex(
                    RuntimeError, "ensure_direct_output_pool|min_bytes"
                ):
                    bufs[3].ensure_direct_output_pool(0)
                with self.assertRaisesRegex(RuntimeError, "min_bytes overflows"):
                    bufs[3].ensure_direct_output_pool((1 << 64) - 100)

                pool_init = bufs[3].ensure_direct_output_pool(64 * 1024)
                self.assertEqual(pool_init.dtype, torch.uint8)
                self.assertEqual(pool_init.ndim, 1)
                self.assertGreaterEqual(pool_init.numel(), 64 * 1024)
                self.assertEqual(pool_init.data_ptr() % 4096, 0)

                torch.cuda.synchronize(dev)
                torch.cuda.set_sync_debug_mode("error")
                try:
                    pool_reuse = bufs[3].ensure_direct_output_pool(16 * 1024)
                    self.assertEqual(pool_reuse.numel(), pool_init.numel())
                    self.assertEqual(pool_reuse.data_ptr(), pool_init.data_ptr())
                finally:
                    torch.cuda.set_sync_debug_mode(0)

                pool_grown = bufs[3].ensure_direct_output_pool(1024 * 1024)
                self.assertGreater(pool_grown.numel(), pool_init.numel())
                self.assertEqual(pool_grown.data_ptr() % 4096, 0)

                # Slice two 256B-aligned regions from the direct-output pool and run
                # 1-hop direct-output 2-group group_reduce (both async non-deferred and deferred).
                g0_bytes = 4 * 32 * 4
                g1_off = 512
                view_g0 = pool_grown[:g0_bytes].view(torch.float32).view(4, 32)
                view_g1 = (
                    pool_grown[g1_off : g1_off + g0_bytes]
                    .view(torch.float32)
                    .view(4, 32)
                )
                for use_defer in (False, True):
                    view_g0.fill_(10.0)
                    view_g1.fill_(20.0)
                    _, _, dir_done = bufs[3].group_reduce(
                        inputs=[in_g0, in_g1],
                        plan=reduce_2g_plan,
                        outputs=[view_g0, view_g1],
                        reduce_op="sum",
                        acc_reduce=True,
                        async_op=True,
                        defer_epilogue=use_defer,
                    )
                    dir_done.wait(int(torch.cuda.current_stream(dev).cuda_stream))
                    dir_done.release()
                    self.assertTrue(
                        torch.equal(
                            view_g0,
                            torch.full(
                                (4, 32),
                                10.0 + prev_rank_1,
                                dtype=torch.float32,
                                device=dev,
                            ),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            view_g1,
                            torch.full(
                                (4, 32),
                                20.0 + prev_rank_1 * 3.0,
                                dtype=torch.float32,
                                device=dev,
                            ),
                        )
                    )

                # Growing the direct-output pool while a deferred reduce is still pending
                # must flush all deferred reduces cleanly before reallocating.
                view_g0.fill_(1.0)
                view_g1.fill_(2.0)
                _, _, pending_done = bufs[3].group_reduce(
                    inputs=[in_g0, in_g1],
                    plan=reduce_2g_plan,
                    outputs=[view_g0, view_g1],
                    reduce_op="sum",
                    acc_reduce=True,
                    async_op=True,
                    defer_epilogue=True,
                )
                pool_grown2 = bufs[3].ensure_direct_output_pool(2 * 1024 * 1024)
                self.assertGreater(pool_grown2.numel(), pool_grown.numel())
                pending_done.release()

                # Growing a buffer's direct-output pool while a zero-copy slot lease is
                # active on that same buf_idx must fail fast.
                _, _, zc_slot, zc_epoch, zc_done = bufs[0].group_cast(
                    inputs=[in_g0], plan=cast_plan, zero_copy=True, async_op=False
                )
                zc_done.release()
                try:
                    with self.assertRaisesRegex(RuntimeError, "zero-copy slot"):
                        bufs[0].ensure_direct_output_pool(64 * 1024)
                finally:
                    bufs[0].release_slot(
                        zc_slot,
                        zc_epoch,
                        int(torch.cuda.current_stream(dev).cuda_stream),
                    )

                prod_stream = torch.cuda.Stream(device=dev)
                ev_in = torch.cuda.Event()
                staged_in = torch.zeros((4, 32), dtype=torch.float32, device=dev)
                torch.cuda.synchronize(dev)
                with torch.cuda.stream(prod_stream):
                    staged_in.fill_(float((rank + 1) * 77))
                    ev_in.record(prod_stream)
                ev_cast_outs, _, _, _, ev_done = bufs[0].group_cast(
                    inputs=[staged_in],
                    plan=cast_plan,
                    zero_copy=False,
                    async_op=True,
                    input_ready_event=int(ev_in.cuda_event),
                )
                ev_done.wait(int(torch.cuda.current_stream(dev).cuda_stream))
                ev_done.release()
                exp_ev_val = float((((rank - 1) % ws) + 1) * 77)
                self.assertTrue(
                    torch.equal(
                        ev_cast_outs[0],
                        torch.full(
                            (4, 32), exp_ev_val, dtype=torch.float32, device=dev
                        ),
                    )
                )

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])
            finally:
                for buf in bufs:
                    buf.destroy()

            # 3. Verify a second ProcessGroup (configured with nonblocking NCCL config.blocking=0)
            # having identical global rank membership succeeds under headroom > 6 and runs
            # collectives on all 4 buffers while the 31 external high-priority streams remain live.
            nb_opts = dist.ProcessGroupNCCL.Options()
            nb_opts.config.blocking = 0
            dup_pg = dist.new_group(ranks=list(range(ws)), pg_options=nb_opts)
            assert dup_pg is not None
            dup_comm_ptr = extract_nccl_comm_ptr(dup_pg)
            with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "6"):
                with self.assertRaisesRegex(
                    RuntimeError, r"must exceed active_device_symm_streams \+ 1 \(6\)"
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
            # the same physical GPU while sharing DeviceStreamPool (at most 5 streams total):
            # single-rank [0], reversed-rank [ws-1..0], disjoint halves, and strided even/odd.
            if ws >= 2:

                def _make_ring_plans(local_rank: int, local_ws: int) -> tuple[Any, Any]:
                    c_plan = symm.compile_group_cast_plan(
                        rank=local_rank,
                        world_size=local_ws,
                        input_split_sizes_per_rank=[[4]] * local_ws,
                        output_split_sizes_per_rank=[[4]] * local_ws,
                        dst_indices_per_rank=[
                            [[(r + 1) % local_ws]] for r in range(local_ws)
                        ],
                        src_index_per_rank=[
                            [(r - 1) % local_ws] for r in range(local_ws)
                        ],
                        input_tb=[128],
                    )
                    r_plan = symm.compile_group_reduce_plan(
                        rank=local_rank,
                        world_size=local_ws,
                        input_split_sizes_per_rank=[[4]] * local_ws,
                        output_split_sizes_per_rank=[[4]] * local_ws,
                        dst_index_per_rank=[
                            [(r + 1) % local_ws] for r in range(local_ws)
                        ],
                        src_indices_per_rank=[
                            [[(r - 1) % local_ws]] for r in range(local_ws)
                        ],
                        input_tb=[128],
                    )
                    return c_plan, r_plan

                def _verify_group_ring(
                    buf: Any,
                    local_rank: int,
                    local_ws: int,
                    c_plan: Any,
                    r_plan: Any,
                    tag: int,
                ) -> None:
                    c_src = float((local_rank + 1) * 3000 + tag)
                    c_exp = float((((local_rank - 1) % local_ws) + 1) * 3000 + tag)
                    x_c = torch.full((4, 32), c_src, dtype=torch.float32, device=dev)
                    c_outs, _, _, _, c_ev = buf.group_cast(
                        inputs=[x_c], plan=c_plan, zero_copy=False, async_op=False
                    )
                    c_ev.release()
                    self.assertTrue(
                        torch.equal(
                            c_outs[0],
                            torch.full((4, 32), c_exp, dtype=torch.float32, device=dev),
                        )
                    )

                    r_src = float((local_rank + 1) * 4000 + tag)
                    r_exp = float((((local_rank - 1) % local_ws) + 1) * 4000 + tag)
                    x_r = torch.full((4, 32), r_src, dtype=torch.float32, device=dev)
                    r_outs, _, r_ev = buf.group_reduce(
                        inputs=[x_r],
                        plan=r_plan,
                        reduce_op="sum",
                        acc_reduce=False,
                        async_op=False,
                    )
                    r_ev.release()
                    self.assertTrue(
                        torch.equal(
                            r_outs[0],
                            torch.full((4, 32), r_exp, dtype=torch.float32, device=dev),
                        )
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
                            sub_ctx = symm.SymmContext(
                                extract_nccl_comm_ptr(sub_pg), 0, 1, [0], dev
                            )
                            self.assertEqual(sub_ctx.group_size, 1)
                            sub_buf = symm.SymmBuffer(sub_ctx, 0, 2)
                            c1, r1 = _make_ring_plans(0, 1)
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
                        if (
                            sub_pg is not None
                            and sub_pg is not dist.GroupMember.NON_GROUP_MEMBER
                        ):
                            dist.destroy_process_group(sub_pg)

                    # 4b. Reversed-rank group [ws-1..0] plus disjoint halves and strided even/odd
                    # subgroups (ws >= 4) coexisting simultaneously with primary ctx [0..ws-1].
                    rev_ranks = list(reversed(range(ws)))
                    rev_pg = dist.new_group(ranks=rev_ranks, sort_ranks=False)
                    assert rev_pg is not None
                    rev_group_ranks = dist.get_process_group_ranks(rev_pg)
                    self.assertEqual(rev_group_ranks, rev_ranks)

                    half_pgs: list[Any] = []
                    stride_pgs: list[Any] = []
                    my_half_pg: Any = None
                    my_stride_pg: Any = None
                    if ws >= 4:
                        mid = ws // 2
                        left_ranks = list(range(0, mid))
                        right_ranks = list(range(mid, ws))
                        left_pg = dist.new_group(ranks=left_ranks)
                        right_pg = dist.new_group(ranks=right_ranks)
                        half_pgs = [left_pg, right_pg]
                        my_half_pg = left_pg if rank < mid else right_pg

                        even_ranks = list(range(0, ws, 2))
                        odd_ranks = list(range(1, ws, 2))
                        even_pg = dist.new_group(ranks=even_ranks)
                        odd_pg = dist.new_group(ranks=odd_ranks)
                        stride_pgs = [even_pg, odd_pg]
                        my_stride_pg = even_pg if rank % 2 == 0 else odd_pg

                    rev_ctx: Any = None
                    rev_buf: Any = None
                    half_ctx: Any = None
                    half_buf: Any = None
                    stride_ctx: Any = None
                    stride_buf: Any = None
                    try:
                        rev_rank = rev_pg.rank()
                        rev_ctx = symm.SymmContext(
                            extract_nccl_comm_ptr(rev_pg),
                            rev_rank,
                            ws,
                            rev_group_ranks,
                            dev,
                        )
                        rev_buf = symm.SymmBuffer(rev_ctx, 1, 4)
                        rev_c_plan, rev_r_plan = _make_ring_plans(rev_rank, ws)

                        if ws >= 4:
                            assert my_half_pg is not None and my_stride_pg is not None
                            h_ranks = dist.get_process_group_ranks(my_half_pg)
                            h_rank = my_half_pg.rank()
                            h_ws = my_half_pg.size()
                            half_ctx = symm.SymmContext(
                                extract_nccl_comm_ptr(my_half_pg),
                                h_rank,
                                h_ws,
                                h_ranks,
                                dev,
                            )
                            half_buf = symm.SymmBuffer(half_ctx, 2, 2)
                            half_c_plan, half_r_plan = _make_ring_plans(h_rank, h_ws)

                            s_ranks = dist.get_process_group_ranks(my_stride_pg)
                            s_rank = my_stride_pg.rank()
                            s_ws = my_stride_pg.size()
                            stride_ctx = symm.SymmContext(
                                extract_nccl_comm_ptr(my_stride_pg),
                                s_rank,
                                s_ws,
                                s_ranks,
                                dev,
                            )
                            stride_buf = symm.SymmBuffer(stride_ctx, 3, 2)
                            stride_c_plan, stride_r_plan = _make_ring_plans(
                                s_rank, s_ws
                            )

                        # Interleave operations across all open heterogeneous contexts.
                        _verify_ring_cast(primary_buf, 0, tag=31)
                        _verify_group_ring(
                            rev_buf, rev_rank, ws, rev_c_plan, rev_r_plan, tag=41
                        )
                        if ws >= 4:
                            _verify_group_ring(
                                half_buf,
                                my_half_pg.rank(),
                                my_half_pg.size(),
                                half_c_plan,
                                half_r_plan,
                                tag=51,
                            )
                            _verify_group_ring(
                                stride_buf,
                                my_stride_pg.rank(),
                                my_stride_pg.size(),
                                stride_c_plan,
                                stride_r_plan,
                                tag=61,
                            )
                        _verify_ring_reduce(primary_buf, 0, tag=32)
                        _verify_group_ring(
                            rev_buf, rev_rank, ws, rev_c_plan, rev_r_plan, tag=42
                        )
                        torch.cuda.synchronize(dev)
                        dist.barrier(self.process_group, device_ids=[dev])
                    finally:
                        if stride_buf is not None:
                            stride_buf.destroy()
                        if half_buf is not None:
                            half_buf.destroy()
                        if rev_buf is not None:
                            rev_buf.destroy()
                        if stride_ctx is not None:
                            stride_ctx.close()
                        if half_ctx is not None:
                            half_ctx.close()
                        if rev_ctx is not None:
                            rev_ctx.close()

                    # Verify primary ctx remains healthy after heterogeneous contexts close.
                    _verify_ring_cast(primary_buf, 0, tag=33)
                    _verify_ring_reduce(primary_buf, 0, tag=34)

                    # 4c. Verify grpcoll_buffer_mgr also manages heterogeneous ProcessGroups
                    # concurrently while primary ctx remains open.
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
                            mgr_rev_buf = grpcoll_buffer_mgr.get_symm_buffer(
                                rev_pg, GrpCollBufferName.GroupCastDefault
                            )
                            mgr_rev_red_buf = grpcoll_buffer_mgr.get_symm_buffer(
                                rev_pg, GrpCollBufferName.GroupReduceDefault
                            )
                            _verify_group_ring(
                                mgr_rev_buf.native_buffer,
                                rev_pg.rank(),
                                ws,
                                *_make_ring_plans(rev_pg.rank(), ws),
                                tag=71,
                            )
                            _verify_group_ring(
                                mgr_rev_red_buf.native_buffer,
                                rev_pg.rank(),
                                ws,
                                *_make_ring_plans(rev_pg.rank(), ws),
                                tag=72,
                            )
                            if ws >= 4:
                                assert my_half_pg is not None
                                mgr_half_buf = grpcoll_buffer_mgr.get_symm_buffer(
                                    my_half_pg, GrpCollBufferName.GroupCastDefault
                                )
                                _verify_group_ring(
                                    mgr_half_buf.native_buffer,
                                    my_half_pg.rank(),
                                    my_half_pg.size(),
                                    *_make_ring_plans(
                                        my_half_pg.rank(), my_half_pg.size()
                                    ),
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
                    for pg in (*stride_pgs, *half_pgs, rev_pg):
                        if (
                            pg is not None
                            and pg is not dist.GroupMember.NON_GROUP_MEMBER
                        ):
                            dist.destroy_process_group(pg)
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
            if (
                rebind_pg is not None
                and rebind_pg is not dist.GroupMember.NON_GROUP_MEMBER
            ):
                dist.destroy_process_group(rebind_pg)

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
                    grpcoll_buffer_mgr.get_config(self.process_group).symm_num_slots,
                    2,
                )

                x_slot = torch.full(
                    (4, 32), float(rank + 1), dtype=torch.float32, device=dev
                )
                exp_slot = torch.full(
                    (4, 32),
                    float(((rank - 1) % ws) + 1),
                    dtype=torch.float32,
                    device=dev,
                )
                observed_slots: list[int] = []
                stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
                for _ in range(3):
                    (
                        recv_outs,
                        _,
                        slot_idx,
                        epoch,
                        done_ev,
                    ) = cast_buf.native_buffer.group_cast(
                        inputs=[x_slot],
                        plan=cast_plan,
                        zero_copy=True,
                        async_op=False,
                    )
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
                with self.assertRaisesRegex(ValueError, "min_bytes must be > 0"):
                    gr_qo_buf.ensure_direct_output_pool(0)
                py_pool = gr_qo_buf.ensure_direct_output_pool(64 * 1024)
                self.assertEqual(py_pool.dtype, torch.uint8)
                self.assertGreaterEqual(py_pool.numel(), 64 * 1024)
                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])
            finally:
                grpcoll_buffer_mgr.release_group(self.process_group)

        if rank == 0:
            print(
                f"[PASSED] test_grpcoll_symm_context lifecycle_and_growth ws={ws}",
                flush=True,
            )

    @skip_if_lt_x_gpu(1)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS2(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=2."""

    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS3(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=3."""

    @property
    def world_size(self) -> int:
        return 3

    @skip_if_lt_x_gpu(3)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS4(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=4."""

    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS5(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=5."""

    @property
    def world_size(self) -> int:
        return 5

    @skip_if_lt_x_gpu(5)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS6(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=6."""

    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS7(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=7."""

    @property
    def world_size(self) -> int:
        return 7

    @skip_if_lt_x_gpu(7)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


class TestGrpCollSymmContextWS8(TestGrpCollSymmContextBase):
    """SymmContext distributed test suite at world_size=8."""

    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_context_and_windows(self) -> None:
        self._run_context_and_window_suite()


if __name__ == "__main__":
    run_tests()
