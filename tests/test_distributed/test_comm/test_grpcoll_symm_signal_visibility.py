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
from torch.testing._internal.common_utils import run_tests

from magi_attention.comm.primitive.grpcoll._handle import GrpCollSymmHandle
from magi_attention.comm.primitive.grpcoll._symm_buffer import SymmGrpCollBuffer
from magi_attention.testing.dist_common import (
    DistTestBase,
    should_run_world_size,
    with_comms,
)
from magi_attention.testing.grpcoll_symm_cases import (
    LoopbackTcpStoreMixin,
    extract_nccl_comm_ptr,
)

SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)
symm: Any = (
    importlib.import_module("magi_attention.magi_attn_comm_symm")
    if SYMM_GRPCOLL_AVAILABLE
    else None
)

NUM_EPOCHS = 4000
WORDS_PER_PEER = 512
BULK_CE_WORDS_PER_PEER = (8 * 1024 * 1024) // 8
COMM_SM_MARGIN = 8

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

extern "C" __global__ void wait_ready_ctas_kernel(
    unsigned long long* ready_ctas,
    int target_ctas,
    int* timeout_count,
    int max_ms) {
  if (threadIdx.x == 0) {
    unsigned long long start_ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start_ns));
    const unsigned long long max_ns = static_cast<unsigned long long>(max_ms) * 1000000ULL;
    const unsigned long long target = static_cast<unsigned long long>(target_ctas);
    while (true) {
      unsigned long long cur = atomicAdd(ready_ctas, 0ULL);
      if (cur >= target) {
        break;
      }
      unsigned long long now_ns = 0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
      if ((now_ns - start_ns) >= max_ns) {
        atomicAdd(timeout_count, 1);
        break;
      }
    }
  }
}

extern "C" __global__ void write_u64_flag_kernel(unsigned long long* flag) {
  if (threadIdx.x == 0) {
    atomicExch(flag, 1ULL);
  }
}

extern "C" __global__ void verify_slot_kernel(
    const long long* slot_ptr,
    unsigned long long* mismatch_count,
    int step_val,
    long long words_per_peer) {
  const long long src_rank = static_cast<long long>(blockIdx.x);
  for (long long w = static_cast<long long>(threadIdx.x);
       w < words_per_peer;
       w += static_cast<long long>(blockDim.x)) {
    const long long actual = slot_ptr[src_rank * words_per_peer + w];
    const long long expected =
        (static_cast<long long>(step_val) * 1000003LL) ^
        ((src_rank + 1LL) * 10007LL) ^
        (w * 257LL);
    if (actual != expected) {
      atomicAdd(mismatch_count, 1ULL);
    }
  }
}
"""


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmSignalVisibilityBase(LoopbackTcpStoreMixin, DistTestBase):
    """End-to-end zero-copy group_cast + default-stream release visibility stress under SM saturation."""

    timeout = 600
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
        sm_saturate_spin, wait_ready_ctas, write_u64_flag, verify_slot = (
            torch.cuda._compile_kernel(_VISIBILITY_KERNELS_CUDA_SRC, name)
            for name in (
                "sm_saturate_spin_kernel",
                "wait_ready_ctas_kernel",
                "write_u64_flag_kernel",
                "verify_slot_kernel",
            )
        )

        comm_ptr = extract_nccl_comm_ptr(self.process_group)
        group_ranks = dist.get_process_group_ranks(self.process_group)
        ctx = symm.SymmContext(comm_ptr, rank, ws, group_ranks, dev)

        try:
            num_slots = int(symm.kMaxSlots)
            symm_buf = SymmGrpCollBuffer(
                group=self.process_group,
                ctx=ctx,
                buf_idx=0,
                num_slots=num_slots,
            )
            try:
                all_ranks = list(range(ws))
                handle = GrpCollSymmHandle(
                    num_tokens=1,
                    num_recv_tokens=ws,
                    input_split_sizes_per_rank=[[1] for _ in range(ws)],
                    output_split_sizes_per_rank=[[1] * ws for _ in range(ws)],
                    dst_indices_per_rank=[[all_ranks] for _ in range(ws)],
                    src_index_per_rank=[all_ranks for _ in range(ws)],
                )

                def _make_payload(
                    steps: torch.Tensor | int, words_row: torch.Tensor
                ) -> torch.Tensor:
                    return (
                        ((steps * 1000003) ^ ((rank + 1) * 10007) ^ (words_row * 257))
                        .contiguous()
                        .view(torch.float64)
                    )

                steps_col = torch.arange(
                    0, NUM_EPOCHS + 1, dtype=torch.int64, device=dev
                )[:, None, None]
                words_row = torch.arange(WORDS_PER_PEER, dtype=torch.int64, device=dev)[
                    None, None, :
                ]
                src_table = _make_payload(steps_col, words_row)

                ready_ctas = torch.zeros(1, dtype=torch.int64, device=dev)
                stop_flag = torch.zeros(1, dtype=torch.int64, device=dev)
                sm_bitmap = torch.zeros(8, dtype=torch.int32, device=dev)
                timeout_count = torch.zeros(1, dtype=torch.int32, device=dev)
                mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)
                stale_mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)
                future_mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)
                all_counters = (
                    ready_ctas,
                    stop_flag,
                    sm_bitmap,
                    timeout_count,
                    mismatch_count,
                    stale_mismatch_count,
                    future_mismatch_count,
                )

                default_stream = torch.cuda.default_stream(dev)
                self.assertEqual(int(default_stream.cuda_stream), 0)
                self.assertEqual(int(torch.cuda.current_stream(dev).cuda_stream), 0)

                def _check_slot(
                    view: torch.Tensor,
                    counter: torch.Tensor,
                    step_val: int,
                    words: int = WORDS_PER_PEER,
                ) -> None:
                    verify_slot(
                        grid=(ws, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[view, counter, step_val, words],
                        stream=default_stream,
                    )

                def _launch_spin_and_wait(
                    target_sms: int,
                    spin_stream: torch.cuda.Stream,
                    max_ms: int = 30000,
                ) -> None:
                    # Match sm_saturate_spin's 512-thread CTA geometry so helper kernels share
                    # the same Hopper L1/shared-memory carveout and co-schedule concurrently.
                    sm_saturate_spin(
                        grid=(target_sms, 1, 1),
                        block=(512, 1, 1),
                        args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, max_ms],
                        stream=spin_stream,
                    )
                    wait_ready_ctas(
                        grid=(1, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[ready_ctas, target_sms, timeout_count, max_ms],
                        stream=default_stream,
                    )

                def _signal_stop() -> None:
                    write_u64_flag(
                        grid=(1, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[stop_flag],
                        stream=default_stream,
                    )

                def _reset_and_barrier() -> None:
                    for t in all_counters:
                        t.zero_()
                    torch.cuda.synchronize(dev)
                    dist.barrier(self.process_group, device_ids=[dev])

                def _observed_sms() -> int:
                    return sum(
                        (int(w) & 0xFFFFFFFF).bit_count()
                        for w in sm_bitmap.cpu().tolist()
                    )

                # Warm up TransferPlan cache, symmetric window, and NVRTC kernels before
                # entering set_sync_debug_mode("error").
                warm_res = symm_buf.group_cast(
                    inputs=[src_table[0]], handle=handle, zero_copy=True, async_op=True
                )
                _check_slot(
                    warm_res.wait_post_process().view(torch.int64), mismatch_count, 0
                )
                warm_res.release(stream=default_stream)

                stop_flag.fill_(1)
                _launch_spin_and_wait(1, default_stream, max_ms=1000)
                _signal_stop()
                torch.cuda.synchronize(dev)
                self.assertEqual(int(mismatch_count.item()), 0)
                _reset_and_barrier()

                # 1. 4000-epoch low-SM TMA visibility gate with background spin occupying
                # `spin_sms = max(1, num_sms - COMM_SM_MARGIN)` SMs and release() on
                # torch.cuda.default_stream() (legacy NULL stream 0) with zero host syncs.
                spin_sms = max(1, num_sms - COMM_SM_MARGIN)
                bg_spin_stream = torch.cuda.Stream(device=dev)
                _launch_spin_and_wait(spin_sms, bg_spin_stream)

                sensitivity_step = num_slots + 1
                prev_sync_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    for step in range(1, NUM_EPOCHS + 1):
                        res = symm_buf.group_cast(
                            inputs=[src_table[step]],
                            handle=handle,
                            zero_copy=True,
                            async_op=True,
                        )
                        recv_view = res.wait_post_process().view(torch.int64)
                        _check_slot(recv_view, mismatch_count, step)
                        if step == sensitivity_step:
                            # Structural sensitivity checks: stale slot reuse (k - num_slots) and future epoch (k + 1).
                            _check_slot(
                                recv_view, stale_mismatch_count, step - num_slots
                            )
                            _check_slot(recv_view, future_mismatch_count, step + 1)
                        res.release(stream=default_stream)
                    _signal_stop()
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                observed_sms = _observed_sms()
                expected_words = ws * WORDS_PER_PEER
                stale_mismatches = int(stale_mismatch_count.item())
                future_mismatches = int(future_mismatch_count.item())
                self.assertEqual(int(ready_ctas.item()), spin_sms)
                self.assertEqual(observed_sms, spin_sms)
                self.assertEqual(int(timeout_count.item()), 0)
                self.assertEqual(int(mismatch_count.item()), 0)
                self.assertEqual(stale_mismatches, expected_words)
                self.assertEqual(future_mismatches, expected_words)

                # 2. 0-SM bulk Copy Engine (>= 8 MiB/peer) visibility gate under 100% `num_sms`
                # SM saturation: all `num_slots` zero-copy group_cast epochs must complete before
                # `default_stream` clears `stop_flag`, proving zero SM dependency during overlap.
                bulk_words_row = torch.arange(
                    BULK_CE_WORDS_PER_PEER, dtype=torch.int64, device=dev
                )[None, :]
                bulk_warm_res = symm_buf.group_cast(
                    inputs=[_make_payload(0, bulk_words_row)],
                    handle=handle,
                    zero_copy=True,
                    async_op=True,
                )
                _check_slot(
                    bulk_warm_res.wait_post_process().view(torch.int64),
                    mismatch_count,
                    0,
                    BULK_CE_WORDS_PER_PEER,
                )
                bulk_warm_res.release(stream=default_stream)
                torch.cuda.synchronize(dev)
                self.assertEqual(int(mismatch_count.item()), 0)

                bulk_src_steps = [
                    _make_payload(step, bulk_words_row)
                    for step in range(1, num_slots + 1)
                ]
                _reset_and_barrier()
                _launch_spin_and_wait(num_sms, bg_spin_stream)

                torch.cuda.set_sync_debug_mode("error")
                try:
                    held_bulk: list[tuple[Any, torch.Tensor]] = []
                    for step in range(1, num_slots + 1):
                        bulk_res = symm_buf.group_cast(
                            inputs=[bulk_src_steps[step - 1]],
                            handle=handle,
                            zero_copy=True,
                            async_op=True,
                        )
                        held_bulk.append(
                            (bulk_res, bulk_res.wait_post_process().view(torch.int64))
                        )

                    _signal_stop()
                    for step, (bulk_res, bulk_recv_view) in enumerate(
                        held_bulk, start=1
                    ):
                        _check_slot(
                            bulk_recv_view, mismatch_count, step, BULK_CE_WORDS_PER_PEER
                        )
                        bulk_res.release(stream=default_stream)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                bulk_observed_sms = _observed_sms()
                self.assertEqual(int(ready_ctas.item()), num_sms)
                self.assertEqual(bulk_observed_sms, num_sms)
                self.assertEqual(int(timeout_count.item()), 0)
                self.assertEqual(int(mismatch_count.item()), 0)

                if rank == 0:
                    print(
                        f"[PASSED] test_grpcoll_symm_signal_visibility ws={ws} "
                        f"low_sm_observed={observed_sms}/{spin_sms} "
                        f"bulk_ce_observed={bulk_observed_sms}/{num_sms} epochs={NUM_EPOCHS} "
                        f"mismatches=0 stale_detected={stale_mismatches} "
                        f"future_detected={future_mismatches}",
                        flush=True,
                    )
            finally:
                symm_buf.destroy()
        finally:
            ctx.close()

    @with_comms
    def test_signal_visibility_and_negative_controls(self) -> None:
        self._run_visibility_and_negative_controls()


class TestGrpCollSymmSignalVisibilityWS2(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 2


class TestGrpCollSymmSignalVisibilityWS3(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 3


class TestGrpCollSymmSignalVisibilityWS4(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 4


class TestGrpCollSymmSignalVisibilityWS5(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 5


class TestGrpCollSymmSignalVisibilityWS6(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 6


class TestGrpCollSymmSignalVisibilityWS7(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 7


class TestGrpCollSymmSignalVisibilityWS8(TestGrpCollSymmSignalVisibilityBase):
    _world_size = 8


if __name__ == "__main__":
    run_tests()
