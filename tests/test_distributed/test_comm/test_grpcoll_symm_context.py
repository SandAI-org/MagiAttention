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

import datetime
from pathlib import Path

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

import magi_attention.magi_attn_comm_symm as symm
from magi_attention.testing.dist_common import (
    DistTestBase,
    skip_if_world_size_filtered,
    with_comms,
)
from magi_attention.testing.utils import switch_env


def _extract_nccl_comm_ptr(group: dist.ProcessGroup) -> int:
    """Bind the ProcessGroupNCCL communicator to current_device via barrier, then read _comm_ptr()."""
    dev = torch.cuda.current_device()
    dist.barrier(group, device_ids=[dev])
    backend = group._get_backend(torch.device("cuda", dev))
    comm_ptr = int(backend._comm_ptr())
    if comm_ptr == 0:
        raise RuntimeError("ProcessGroupNCCL._comm_ptr() returned 0 after barrier")
    return comm_ptr


class TestGrpCollSymmContextBase(DistTestBase):
    """Distributed validation of SymmContext, SymmWindow, DeviceStreamPool, EventPool, and driver checks."""

    @property
    def backend(self) -> str:
        return "nccl"

    def _spawn_processes(self) -> None:
        # Hold a master TCPStore in the parent process across spawn to avoid port TOCTOU races
        # and c10d::FileStore flock EAGAIN on FUSE TMPDIR.
        self._tcp_master_store: dist.TCPStore | None = dist.TCPStore(
            "127.0.0.1",
            0,
            self.world_size,
            is_master=True,
            wait_for_workers=False,
        )
        Path(self.file_name).write_text(
            str(self._tcp_master_store.port), encoding="utf-8"
        )
        super()._spawn_processes()

    def tearDown(self) -> None:
        try:
            super().tearDown()
        finally:
            self._tcp_master_store = None

    def init_pg(self) -> None:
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
        self._set_random_seed()

    def destroy_pg(self) -> None:
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()

    @property
    def process_group(self) -> dist.ProcessGroup:
        return dist.distributed_c10d._get_default_group()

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
        self.assertTrue(symm.can_use_64_bit_stream_mem_ops(dev))

        # 1. Verify copy_engine_push rejects legacy NULL stream (stream == 0) unconditionally.
        default_stream_ptr = int(torch.cuda.default_stream(dev).cuda_stream)
        self.assertEqual(default_stream_ptr, 0)
        src_probe = torch.ones(8, dtype=torch.int64, device=dev)
        dst_probe = torch.zeros(8, dtype=torch.int64, device=dev)
        with self.assertRaisesRegex(RuntimeError, "non-NULL CUDA stream"):
            symm.copy_engine_push(0, [], [], [])
        with self.assertRaisesRegex(RuntimeError, "non-NULL CUDA stream"):
            symm.copy_engine_push(
                0,
                [int(dst_probe.data_ptr())],
                [int(src_probe.data_ptr())],
                [64],
            )

        # 2. Verify CUDA_DEVICE_MAX_CONNECTIONS=1 and invalid values are rejected cleanly
        # before binding DeviceStreamPool state so subsequent valid initialization succeeds.
        comm_ptr = _extract_nccl_comm_ptr(self.process_group)
        group_ranks = dist.get_process_group_ranks(self.process_group)
        self.assertEqual(group_ranks, list(range(ws)))

        with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "1"):
            with self.assertRaisesRegex(RuntimeError, "CUDA_DEVICE_MAX_CONNECTIONS=1"):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "0"):
            with self.assertRaisesRegex(RuntimeError, "CUDA_DEVICE_MAX_CONNECTIONS"):
                symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        with self.assertRaisesRegex(RuntimeError, "non-null NCCL communicator"):
            symm.SymmContext(0, rank, ws, group_ranks, dev)

        # 3. Construct primary SymmContext and verify SymmWorkspace alignment & zero-init.
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)
        try:
            self.assertFalse(ctx.is_closed)
            self.assertEqual(ctx.device_id, dev)
            self.assertEqual(ctx.group_rank, rank)
            self.assertEqual(ctx.group_size, ws)
            self.assertEqual(ctx.group_ranks, group_ranks)
            self.assertEqual(ctx.bound_group_ranks(), group_ranks)
            self.assertEqual(ctx.workspace_size(), symm.kSymmWorkspaceBytes)
            self.assertEqual(ctx.workspace_size(), 4 * symm.kSlotAlignBytes)
            self.assertEqual(ctx.local_workspace_ptr() % symm.kSlotAlignBytes, 0)

            peer_ws_addrs = ctx.peer_workspace_addrs()
            self.assertEqual(len(peer_ws_addrs), ws)
            for peer_r, addr in enumerate(peer_ws_addrs):
                self.assertGreater(addr, 0)
                self.assertEqual(addr % symm.kSlotAlignBytes, 0)
                self.assertEqual(addr, ctx.peer_workspace_ptr(peer_r))

            for b in range(symm.kNumBuffers):
                self.assertEqual(
                    ctx.local_cta_done_counter_addr(b) % symm.kSymmWorkspaceCellBytes,
                    0,
                )
                for s in range(symm.kMaxSlots):
                    self.assertEqual(
                        ctx.local_epoch_staging_addr(b, s)
                        % symm.kSymmWorkspaceCellBytes,
                        0,
                    )
                    self.assertEqual(
                        ctx.local_release_staging_addr(b, s)
                        % symm.kSymmWorkspaceCellBytes,
                        0,
                    )
                    for r in range(ws):
                        self.assertEqual(
                            ctx.local_data_ready_addr(b, s, r)
                            % symm.kSymmWorkspaceCellBytes,
                            0,
                        )
                        self.assertEqual(
                            ctx.local_released_from_addr(b, s, r)
                            % symm.kSymmWorkspaceCellBytes,
                            0,
                        )

            ws_tensor = ctx.workspace_tensor()
            self.assertEqual(int((ws_tensor != 0).sum().item()), 0)

            # 4. Verify DeviceStreamPool lazy stream creation, connection headroom, and 32-entry pool wrap-around.
            stream_ptrs = [ctx.comm_stream_ptr(b) for b in range(3)]
            self.assertEqual(ctx.active_symm_streams(), 3)
            with switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "5"):
                # Next stream would make next_active=4, requiring max_connections > 5 (fails at 5).
                with self.assertRaisesRegex(
                    RuntimeError, "CUDA_DEVICE_MAX_CONNECTIONS"
                ):
                    ctx.comm_stream_ptr(3)
            highest_prio = torch.cuda.Stream.priority_range()[1]
            _external_hp_streams = [
                torch.cuda.Stream(device=dev, priority=highest_prio) for _ in range(31)
            ]
            self.assertTrue(
                {stream_ptrs[0], stream_ptrs[1]}.issubset(
                    {int(s.cuda_stream) for s in _external_hp_streams}
                )
            )
            stream_ptrs.append(ctx.comm_stream_ptr(3))
            reduce_ptr = ctx.reduce_stream_ptr()
            del _external_hp_streams
            self.assertEqual(ctx.active_symm_streams(), 5)
            all_streams = stream_ptrs + [reduce_ptr]
            self.assertTrue(all(ptr != 0 for ptr in all_streams))
            self.assertEqual(len(set(all_streams)), 5)

            # 5. Verify EventPool acquisition, unrecorded no-op semantics across leases, and recycling.
            ev = ctx.acquire_event()
            self.assertTrue(ev.valid)
            self.assertFalse(ev.is_recorded)
            self.assertTrue(ev.query())
            ev.wait(0)
            ev.synchronize()
            self.assertEqual(ev.device_id, dev)
            ev.record(stream_ptrs[0])
            self.assertTrue(ev.is_recorded)
            ev.wait(0)
            ev.synchronize()
            self.assertTrue(ev.query())
            free_before = ctx.event_pool_free_count()
            ev.release()
            self.assertFalse(ev.valid)
            self.assertFalse(ev.is_recorded)
            self.assertEqual(ctx.event_pool_free_count(), free_before + 1)

            sync_ev = ctx.acquire_event()
            self.assertFalse(sync_ev.is_recorded)
            self.assertTrue(sync_ev.query())
            sync_ev.wait(0)
            sync_ev.synchronize()

            # 6. Verify chunked stream_wait_value64_batch across 0, 1, 254, 255, 508, 509 cells.
            comm0 = stream_ptrs[0]
            wait_buf = torch.zeros(600, dtype=torch.int64, device=dev)
            sync_ev.record(0)
            sync_ev.wait(comm0)
            base_addr = int(wait_buf.data_ptr())
            symm.stream_wait_value64_batch(comm0, [], 1)
            for count, target in [(1, 3), (254, 5), (255, 7), (508, 9), (509, 11)]:
                addrs = [base_addr + i * 8 for i in range(count)]
                for addr in addrs:
                    symm.stream_write_value64(comm0, addr, target)
                symm.stream_wait_value64_batch(comm0, addrs, target)
            torch.cuda.synchronize(dev)
            self.assertTrue(torch.all(wait_buf[:509] == 11))

            # 7. Verify data SymmWindow allocation, size-overflow guard, CE write, monotonic growth, and deregister.
            self.assertFalse(ctx.has_data_window(0))
            with self.assertRaisesRegex(RuntimeError, "ensure_data_window"):
                ctx.ensure_data_window(0, (1 << 64) - 100)
            init_bytes = 64 * 1024
            alloc_bytes = ctx.ensure_data_window(0, init_bytes)
            self.assertEqual(alloc_bytes, init_bytes)
            self.assertTrue(ctx.has_data_window(0))
            self.assertEqual(ctx.data_window_size(0), init_bytes)

            win_view: torch.Tensor | None = ctx.data_window_tensor(0)
            assert win_view is not None
            self.assertEqual(int((win_view != 0).sum().item()), 0)
            dist.barrier(self.process_group, device_ids=[dev])

            words_per_rank = 64
            chunk_bytes = words_per_rank * 8
            src_words = torch.full(
                (words_per_rank,),
                fill_value=(rank + 1) * 100003,
                dtype=torch.int64,
                device=dev,
            )
            sync_ev.record(0)
            sync_ev.wait(comm0)
            dsts = [
                ctx.peer_data_ptr(0, dst_r) + rank * chunk_bytes for dst_r in range(ws)
            ]
            srcs = [int(src_words.data_ptr())] * ws
            sizes = [chunk_bytes] * ws
            symm.copy_engine_push(comm0, dsts, srcs, sizes)
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            for src_r in range(ws):
                seg = win_view[src_r * words_per_rank : (src_r + 1) * words_per_rank]
                expected_val = (src_r + 1) * 100003
                self.assertTrue(torch.all(seg == expected_val))

            # Smaller request must be a monotonic no-op preserving pointers and existing contents.
            old_local_ptr = ctx.local_data_ptr(0)
            old_peer_addrs = ctx.peer_data_addrs(0)
            old_ws_ptr = ctx.local_workspace_ptr()
            kept_bytes = ctx.ensure_data_window(0, 16 * 1024)
            self.assertEqual(kept_bytes, init_bytes)
            self.assertEqual(ctx.local_data_ptr(0), old_local_ptr)
            self.assertEqual(ctx.peer_data_addrs(0), old_peer_addrs)
            for src_r in range(ws):
                seg = win_view[src_r * words_per_rank : (src_r + 1) * words_per_rank]
                self.assertTrue(torch.all(seg == (src_r + 1) * 100003))
            win_view = None
            dist.barrier(self.process_group, device_ids=[dev])

            # Larger request must grow the data window, preserve SymmWorkspace, and zero the new window.
            grown_target = 512 * 1024
            grown_bytes = ctx.ensure_data_window(0, grown_target)
            self.assertEqual(grown_bytes, grown_target)
            self.assertEqual(ctx.data_window_size(0), grown_target)
            self.assertEqual(ctx.local_workspace_ptr(), old_ws_ptr)

            grown_view = ctx.data_window_tensor(0)
            self.assertEqual(int((grown_view != 0).sum().item()), 0)
            dist.barrier(self.process_group, device_ids=[dev])

            tail_offset_words = (grown_target // 8) - (ws * words_per_rank)
            tail_offset_bytes = tail_offset_words * 8
            src_words_grown = torch.full(
                (words_per_rank,),
                fill_value=(rank + 1) * 700001,
                dtype=torch.int64,
                device=dev,
            )
            sync_ev.record(0)
            sync_ev.wait(comm0)
            dsts_grown = [
                ctx.peer_data_ptr(0, dst_r) + tail_offset_bytes + rank * chunk_bytes
                for dst_r in range(ws)
            ]
            symm.copy_engine_push(
                comm0, dsts_grown, [int(src_words_grown.data_ptr())] * ws, sizes
            )
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            for src_r in range(ws):
                start = tail_offset_words + src_r * words_per_rank
                seg = grown_view[start : start + words_per_rank]
                self.assertTrue(torch.all(seg == (src_r + 1) * 700001))

            ctx.deregister_data_window(0)
            self.assertFalse(ctx.has_data_window(0))
            self.assertEqual(ctx.data_window_size(0), 0)
            sync_ev.release()

            # 8. Verify a second ProcessGroup (configured with nonblocking NCCL config.blocking=0)
            # having identical global rank membership on the same device succeeds, whereas any
            # subgroup or reordered-rank ProcessGroup sharing the device stream pool is rejected.
            nb_opts = dist.ProcessGroupNCCL.Options()
            nb_opts.config.blocking = 0
            dup_pg = dist.new_group(ranks=list(range(ws)), pg_options=nb_opts)
            assert dup_pg is not None
            dup_comm_ptr = _extract_nccl_comm_ptr(dup_pg)
            ctx_dup = symm.SymmContext(dup_comm_ptr, rank, ws, group_ranks, dev)
            self.assertEqual(ctx_dup.bound_group_ranks(), group_ranks)
            self.assertEqual(ctx_dup.ensure_data_window(0, 32 * 1024), 32 * 1024)
            ctx_dup.close()
            self.assertTrue(ctx_dup.is_closed)
            dist.destroy_process_group(dup_pg)

            if ws >= 2:
                sub_pg = dist.new_group(ranks=[0])
                if rank == 0:
                    assert sub_pg is not None
                    sub_comm_ptr = _extract_nccl_comm_ptr(sub_pg)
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
                rev_comm_ptr = _extract_nccl_comm_ptr(rev_pg)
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
            ctx.local_workspace_ptr()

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
