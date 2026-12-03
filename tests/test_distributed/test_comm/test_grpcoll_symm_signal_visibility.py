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

NUM_EPOCHS = 4000
WORDS_PER_PEER = 512
BYTES_PER_PEER = WORDS_PER_PEER * 8

_VISIBILITY_KERNELS_CUDA_SRC = r"""
extern "C" __global__ void sm_saturate_spin_kernel(
    unsigned long long* ready_ctas,
    const unsigned long long* stop_flag,
    unsigned int* sm_bitmap,
    int* timeout_count,
    int max_ms) {
  if (threadIdx.x == 0) {
    unsigned int smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    atomicOr(&sm_bitmap[smid >> 5], 1u << (smid & 31u));
    atomicAdd(ready_ctas, 1ULL);
  }
  __syncthreads();

  unsigned long long start_ns = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start_ns));
  const unsigned long long max_ns = static_cast<unsigned long long>(max_ms) * 1000000ULL;

  float acc = static_cast<float>(threadIdx.x) * 0.001f + 1.0f;
  int timed_out = 0;

  while (true) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc = fmaf(acc, 1.000001f, 0.000001f);
    }
    int local_stop = 0;
    if (threadIdx.x == 0) {
      unsigned long long stop_v = 0;
      asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(stop_v) : "l"(stop_flag));
      unsigned long long now_ns = 0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
      if (stop_v != 0ULL) {
        local_stop = 1;
      } else if ((now_ns - start_ns) >= max_ns) {
        local_stop = 1;
        timed_out = 1;
      }
    }
    if (__syncthreads_or(local_stop)) {
      break;
    }
  }

  if (acc < -1.0e30f) {
    atomicAdd(timeout_count, 1);
  }
  if (threadIdx.x == 0 && timed_out != 0) {
    atomicAdd(timeout_count, 1);
  }
}

extern "C" __global__ void delay_spin_kernel(int delay_ms) {
  if (threadIdx.x == 0) {
    unsigned long long start_ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start_ns));
    const unsigned long long target_ns = static_cast<unsigned long long>(delay_ms) * 1000000ULL;
    while (true) {
      unsigned long long now_ns = 0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
      if ((now_ns - start_ns) >= target_ns) {
        break;
      }
    }
  }
}

extern "C" __global__ void verify_slot_kernel(
    const long long* slot_ptr,
    unsigned long long* mismatch_count,
    int step_val) {
  const long long src_rank = static_cast<long long>(blockIdx.x);
  const long long w = static_cast<long long>(threadIdx.x);
  const long long actual = slot_ptr[src_rank * 512LL + w];
  const long long expected =
      (static_cast<long long>(step_val) * 1000003LL) ^
      ((src_rank + 1LL) * 10007LL) ^
      (w * 257LL);
  if (actual != expected) {
    atomicAdd(mismatch_count, 1ULL);
  }
}
"""


def _extract_nccl_comm_ptr(group: dist.ProcessGroup) -> int:
    """Bind ProcessGroupNCCL to current_device via barrier before reading _comm_ptr()."""
    dev = torch.cuda.current_device()
    dist.barrier(group, device_ids=[dev])
    backend = group._get_backend(torch.device("cuda", dev))
    comm_ptr = int(backend._comm_ptr())
    if comm_ptr == 0:
        raise RuntimeError("ProcessGroupNCCL._comm_ptr() returned 0 after barrier")
    return comm_ptr


class TestGrpCollSymmSignalVisibilityBase(DistTestBase):
    """End-to-end 2-batch CE push + WAIT_VALUE_64 + BARRIER(SYS) + default-stream release_slot visibility gate."""

    timeout = 600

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

    def _run_visibility_and_negative_controls(self) -> None:
        ws = self.world_size
        rank = self.rank
        dev = torch.cuda.current_device()
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        if rank == 0:
            print(
                f"[RUNNING] test_grpcoll_symm_signal_visibility ws={ws} num_sms={num_sms} epochs={NUM_EPOCHS}",
                flush=True,
            )

        # Compile test-only CUDA kernels in memory via NVRTC (zero disk / /tmp / gcc usage).
        sm_saturate_spin = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "sm_saturate_spin_kernel"
        )
        delay_spin = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "delay_spin_kernel"
        )
        verify_slot = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "verify_slot_kernel"
        )

        comm_ptr = _extract_nccl_comm_ptr(self.process_group)
        group_ranks = dist.get_process_group_ranks(self.process_group)
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        try:
            buf_idx = 0
            num_slots = symm.kMaxSlots
            slot_words = (
                (ws * WORDS_PER_PEER * 8 + symm.kSlotAlignBytes - 1)
                // symm.kSlotAlignBytes
            ) * (symm.kSlotAlignBytes // 8)
            slot_bytes = slot_words * 8
            total_win_bytes = num_slots * slot_bytes
            ctx.ensure_data_window(buf_idx, total_win_bytes)
            win_view = ctx.data_window_tensor(buf_idx)
            slot_views = [
                win_view[s * slot_words : (s + 1) * slot_words]
                for s in range(num_slots)
            ]

            # Precompute unique payload rows for all epochs (4000 + 4 negative-control steps)
            # so comm_stream executes pure 0-SM Copy Engine batches with zero SM send kernels.
            total_steps = NUM_EPOCHS + 4
            steps_col = torch.arange(1, total_steps + 1, dtype=torch.int64, device=dev)[
                :, None
            ]
            words_row = torch.arange(WORDS_PER_PEER, dtype=torch.int64, device=dev)[
                None, :
            ]
            src_table = (steps_col * 1000003) ^ ((rank + 1) * 10007) ^ (words_row * 257)
            src_base_addr = int(src_table.data_ptr())

            ready_ctas = torch.zeros(1, dtype=torch.int64, device=dev)
            stop_flag = torch.zeros(1, dtype=torch.int64, device=dev)
            sm_bitmap = torch.zeros(8, dtype=torch.int32, device=dev)
            timeout_count = torch.zeros(1, dtype=torch.int32, device=dev)
            mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)

            default_stream = torch.cuda.default_stream(dev)
            default_stream_ptr = int(default_stream.cuda_stream)
            self.assertEqual(default_stream_ptr, 0)
            self.assertEqual(int(torch.cuda.current_stream(dev).cuda_stream), 0)

            # Warm up NVRTC kernels before entering set_sync_debug_mode("error").
            stop_flag.fill_(1)
            sm_saturate_spin(
                grid=(1, 1, 1),
                block=(512, 1, 1),
                args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, 1000],
                stream=default_stream,
            )
            delay_spin(
                grid=(1, 1, 1),
                block=(32, 1, 1),
                args=[1],
                stream=default_stream,
            )
            verify_slot(
                grid=(ws, 1, 1),
                block=(WORDS_PER_PEER, 1, 1),
                args=[slot_views[0], mismatch_count, 1],
                stream=default_stream,
            )
            torch.cuda.synchronize(dev)

            ready_ctas.zero_()
            stop_flag.zero_()
            sm_bitmap.zero_()
            timeout_count.zero_()
            mismatch_count.zero_()
            win_view.zero_()
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            comm_stream_ptr = ctx.comm_stream_ptr(buf_idx)
            remote_ranks = [r for r in range(ws) if r != rank]
            dst_slot_addrs = [
                [
                    ctx.peer_data_ptr(buf_idx, dst_r)
                    + s * slot_bytes
                    + rank * BYTES_PER_PEER
                    for dst_r in range(ws)
                ]
                for s in range(num_slots)
            ]
            local_epoch_staging_addrs = [
                ctx.local_epoch_staging_addr(buf_idx, s) for s in range(num_slots)
            ]
            local_release_staging_addrs = [
                ctx.local_release_staging_addr(buf_idx, s) for s in range(num_slots)
            ]
            peer_data_ready_addrs = [
                [
                    ctx.peer_data_ready_addr(dst_r, buf_idx, s, rank)
                    for dst_r in remote_ranks
                ]
                for s in range(num_slots)
            ]
            local_data_ready_addrs = [
                [ctx.local_data_ready_addr(buf_idx, s, src_r) for src_r in remote_ranks]
                for s in range(num_slots)
            ]
            local_released_addrs = [
                [
                    ctx.local_released_from_addr(buf_idx, s, dst_r)
                    for dst_r in remote_ranks
                ]
                for s in range(num_slots)
            ]
            peer_released_cells = [
                [
                    ctx.peer_released_from_addr(peer_r, buf_idx, s, rank)
                    for peer_r in remote_ranks
                ]
                for s in range(num_slots)
            ]

            done_events = [ctx.acquire_event() for _ in range(num_slots)]
            release_events = [ctx.acquire_event() for _ in range(num_slots)]
            release_recorded = [False] * num_slots

            # ------------------------------------------------------------------
            # Part 1: 4000-epoch live visibility gate under full 132-SM saturation
            # with release_slot executing on torch.cuda.default_stream() (stream 0)
            # and zero host-device synchronizations.
            # ------------------------------------------------------------------
            bg_spin_stream = torch.cuda.Stream(device=dev)
            sm_saturate_spin(
                grid=(num_sms, 1, 1),
                block=(512, 1, 1),
                args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, 30000],
                stream=bg_spin_stream,
            )

            # Hardware-gate epoch 1 until all `num_sms` (132 on H200) spin CTAs are resident.
            symm.stream_wait_value64_batch(
                comm_stream_ptr, [int(ready_ctas.data_ptr())], num_sms
            )

            prev_sync_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                for step in range(1, NUM_EPOCHS + 1):
                    s = (step - 1) % num_slots
                    slot_epoch = (step - 1) // num_slots + 1
                    src_step_addr = src_base_addr + (step - 1) * BYTES_PER_PEER

                    # Phase D: wait for prior slot consumption (local self target via release_event,
                    # remote peers via local WAIT_VALUE_64 + BARRIER(SYS)).
                    if slot_epoch > 1:
                        release_events[s].wait(comm_stream_ptr)
                        if remote_ranks:
                            symm.stream_wait_value64_batch(
                                comm_stream_ptr,
                                local_released_addrs[s],
                                slot_epoch - 1,
                            )

                    # Phase E: 2-batch Copy Engine push on non-NULL comm_stream.
                    symm.stream_write_value64(
                        comm_stream_ptr, local_epoch_staging_addrs[s], slot_epoch
                    )
                    symm.copy_engine_push(
                        comm_stream_ptr,
                        dst_slot_addrs[s],
                        [src_step_addr] * ws,
                        [BYTES_PER_PEER] * ws,
                    )
                    if remote_ranks:
                        symm.copy_engine_push(
                            comm_stream_ptr,
                            peer_data_ready_addrs[s],
                            [local_epoch_staging_addrs[s]] * len(remote_ranks),
                            [8] * len(remote_ranks),
                        )

                    # Phase F: local WAIT_VALUE_64 + BARRIER(SYS) on comm_stream, then hand off to caller stream.
                    if remote_ranks:
                        symm.stream_wait_value64_batch(
                            comm_stream_ptr, local_data_ready_addrs[s], slot_epoch
                        )
                    done_events[s].record(comm_stream_ptr)

                    # Consumer + release_slot on torch.cuda.default_stream() (legacy NULL stream 0).
                    done_events[s].wait(0)
                    verify_slot(
                        grid=(ws, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[slot_views[s], mismatch_count, step],
                        stream=default_stream,
                    )
                    if release_recorded[s]:
                        release_events[s].wait(0)
                    symm.stream_write_value64(
                        0, local_release_staging_addrs[s], slot_epoch
                    )
                    symm.release_signal_push(
                        0, local_release_staging_addrs[s], peer_released_cells[s]
                    )
                    release_events[s].record(0)
                    release_recorded[s] = True

                # Stop the 132-SM background kernel only after epoch 4000 finishes on stream 0.
                symm.stream_write_value64(0, int(stop_flag.data_ptr()), 1)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync_mode)

            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            observed_sms = sum(
                (int(word) & 0xFFFFFFFF).bit_count()
                for word in sm_bitmap.cpu().tolist()
            )
            self.assertEqual(int(ready_ctas.item()), num_sms)
            self.assertEqual(observed_sms, num_sms)
            self.assertEqual(int(timeout_count.item()), 0)
            self.assertEqual(int(mismatch_count.item()), 0)

            # ------------------------------------------------------------------
            # Part 2: N1 negative-control self-check (early signal before payload).
            # Verifies verify_slot_kernel genuinely detects premature signal arrival.
            # ------------------------------------------------------------------
            n1_base_step = NUM_EPOCHS + 1
            n1_next_step = NUM_EPOCHS + 2
            n1_epoch = (NUM_EPOCHS // num_slots) + 10

            symm.copy_engine_push(
                comm_stream_ptr,
                dst_slot_addrs[0],
                [src_base_addr + (n1_base_step - 1) * BYTES_PER_PEER] * ws,
                [BYTES_PER_PEER] * ws,
            )
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])
            mismatch_count.zero_()
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            comm_stream_obj = torch.cuda.ExternalStream(comm_stream_ptr, device=dev)
            if remote_ranks:
                # Violation N1: push 8B data_ready_epoch FIRST, delay 25 ms on comm_stream,
                # and push the new payload AFTER the signal.
                symm.stream_write_value64(
                    comm_stream_ptr, local_epoch_staging_addrs[0], n1_epoch
                )
                symm.copy_engine_push(
                    comm_stream_ptr,
                    peer_data_ready_addrs[0],
                    [local_epoch_staging_addrs[0]] * len(remote_ranks),
                    [8] * len(remote_ranks),
                )
                delay_spin(
                    grid=(1, 1, 1),
                    block=(32, 1, 1),
                    args=[25],
                    stream=comm_stream_obj,
                )
                symm.copy_engine_push(
                    comm_stream_ptr,
                    dst_slot_addrs[0],
                    [src_base_addr + (n1_next_step - 1) * BYTES_PER_PEER] * ws,
                    [BYTES_PER_PEER] * ws,
                )

                # Receiver wakes as soon as early data_ready_epoch arrives and reads stale slot 0.
                symm.stream_wait_value64_batch(0, local_data_ready_addrs[0], n1_epoch)
                verify_slot(
                    grid=(ws, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[slot_views[0], mismatch_count, n1_next_step],
                    stream=default_stream,
                )
            else:
                # Single-rank loopback N1 equivalent: record done_event before delayed CE push.
                done_events[0].record(comm_stream_ptr)
                delay_spin(
                    grid=(1, 1, 1),
                    block=(32, 1, 1),
                    args=[25],
                    stream=comm_stream_obj,
                )
                symm.copy_engine_push(
                    comm_stream_ptr,
                    dst_slot_addrs[0],
                    [src_base_addr + (n1_next_step - 1) * BYTES_PER_PEER],
                    [BYTES_PER_PEER],
                )
                done_events[0].wait(0)
                verify_slot(
                    grid=(1, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[slot_views[0], mismatch_count, n1_next_step],
                    stream=default_stream,
                )

            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])
            n1_mismatches = int(mismatch_count.item())
            self.assertGreater(
                n1_mismatches,
                0,
                "N1 negative control failed: early signal before payload must trigger detector mismatch",
            )

            # ------------------------------------------------------------------
            # Part 3: LATE negative-control self-check (premature slot overwrite
            # when consumer reads late / sender omits release-credit wait).
            # ------------------------------------------------------------------
            late_step_initial = NUM_EPOCHS + 3
            late_step_overwrite = NUM_EPOCHS + 4

            symm.copy_engine_push(
                comm_stream_ptr,
                dst_slot_addrs[0],
                [src_base_addr + (late_step_initial - 1) * BYTES_PER_PEER] * ws,
                [BYTES_PER_PEER] * ws,
            )
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])
            mismatch_count.zero_()
            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])

            # Consumer on stream 0 delays 25 ms before reading late_step_initial, while sender on
            # comm_stream omits Phase D release_event and released_from waits and overwrites slot 0.
            delay_spin(
                grid=(1, 1, 1),
                block=(32, 1, 1),
                args=[25],
                stream=default_stream,
            )
            verify_slot(
                grid=(ws, 1, 1),
                block=(WORDS_PER_PEER, 1, 1),
                args=[slot_views[0], mismatch_count, late_step_initial],
                stream=default_stream,
            )
            symm.copy_engine_push(
                comm_stream_ptr,
                dst_slot_addrs[0],
                [src_base_addr + (late_step_overwrite - 1) * BYTES_PER_PEER] * ws,
                [BYTES_PER_PEER] * ws,
            )

            torch.cuda.synchronize(dev)
            dist.barrier(self.process_group, device_ids=[dev])
            late_mismatches = int(mismatch_count.item())
            self.assertGreater(
                late_mismatches,
                0,
                "LATE negative control failed: premature overwrite before consumer read must trigger mismatch",
            )

            if rank == 0:
                print(
                    f"[PASSED] test_grpcoll_symm_signal_visibility ws={ws} "
                    f"observed_sms={observed_sms}/{num_sms} epochs={NUM_EPOCHS} "
                    f"mismatches=0 n1_detected={n1_mismatches} late_detected={late_mismatches}",
                    flush=True,
                )
        finally:
            ctx.close()

    @skip_if_lt_x_gpu(1)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS2(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=2."""

    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS3(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=3."""

    @property
    def world_size(self) -> int:
        return 3

    @skip_if_lt_x_gpu(3)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS4(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=4."""

    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS5(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=5."""

    @property
    def world_size(self) -> int:
        return 5

    @skip_if_lt_x_gpu(5)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS6(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=6."""

    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS7(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=7."""

    @property
    def world_size(self) -> int:
        return 7

    @skip_if_lt_x_gpu(7)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS8(TestGrpCollSymmSignalVisibilityBase):
    """Signal visibility & default-stream release_slot gate at world_size=8."""

    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


if __name__ == "__main__":
    run_tests()
