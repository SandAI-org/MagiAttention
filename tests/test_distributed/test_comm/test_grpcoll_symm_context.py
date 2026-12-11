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

            # 4. Reject subgroup and reversed-rank ProcessGroups while the device pool is bound.
            if ws >= 2:
                sub_pg = dist.new_group(ranks=[0])
                if rank == 0:
                    assert sub_pg is not None
                    sub_comm_ptr = extract_nccl_comm_ptr(sub_pg)
                    with self.assertRaisesRegex(
                        RuntimeError, "Mismatched ProcessGroup global rank membership"
                    ):
                        symm.SymmContext(sub_comm_ptr, 0, 1, [0], dev)
                dist.barrier(self.process_group, device_ids=[dev])
                if (
                    sub_pg is not None
                    and sub_pg is not dist.GroupMember.NON_GROUP_MEMBER
                ):
                    dist.destroy_process_group(sub_pg)

                rev_ranks = list(reversed(range(ws)))
                rev_pg = dist.new_group(ranks=rev_ranks, sort_ranks=False)
                assert rev_pg is not None
                rev_group_ranks = dist.get_process_group_ranks(rev_pg)
                self.assertEqual(rev_group_ranks, rev_ranks)
                rev_comm_ptr = extract_nccl_comm_ptr(rev_pg)
                with self.assertRaisesRegex(
                    RuntimeError, "Mismatched ProcessGroup global rank membership"
                ):
                    symm.SymmContext(
                        rev_comm_ptr, rev_pg.rank(), ws, rev_group_ranks, dev
                    )
                dist.destroy_process_group(rev_pg)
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
