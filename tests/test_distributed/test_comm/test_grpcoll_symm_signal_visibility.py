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

from magi_attention.comm.primitive.grpcoll._handle import GrpCollSymmHandle
from magi_attention.comm.primitive.grpcoll._symm_buffer import SymmGrpCollBuffer
from magi_attention.testing.dist_common import (
    DistTestBase,
    skip_if_world_size_filtered,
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
COMM_SM_MARGIN = 16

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
        wait_ready_ctas = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "wait_ready_ctas_kernel"
        )
        write_u64_flag = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "write_u64_flag_kernel"
        )
        verify_slot = torch.cuda._compile_kernel(
            _VISIBILITY_KERNELS_CUDA_SRC, "verify_slot_kernel"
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

                # Precompute distinct per-epoch payloads (step 0 for warmup, 1..NUM_EPOCHS for live loop).
                steps_col = torch.arange(
                    0, NUM_EPOCHS + 1, dtype=torch.int64, device=dev
                )[:, None, None]
                words_row = torch.arange(WORDS_PER_PEER, dtype=torch.int64, device=dev)[
                    None, None, :
                ]
                src_table = (
                    ((steps_col * 1000003) ^ ((rank + 1) * 10007) ^ (words_row * 257))
                    .contiguous()
                    .view(torch.float64)
                )

                ready_ctas = torch.zeros(1, dtype=torch.int64, device=dev)
                stop_flag = torch.zeros(1, dtype=torch.int64, device=dev)
                sm_bitmap = torch.zeros(8, dtype=torch.int32, device=dev)
                timeout_count = torch.zeros(1, dtype=torch.int32, device=dev)
                mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)
                stale_mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)
                future_mismatch_count = torch.zeros(1, dtype=torch.int64, device=dev)

                default_stream = torch.cuda.default_stream(dev)
                self.assertEqual(int(default_stream.cuda_stream), 0)
                self.assertEqual(int(torch.cuda.current_stream(dev).cuda_stream), 0)

                # Warm up TransferPlan cache, symmetric window, and NVRTC kernels before
                # entering set_sync_debug_mode("error").
                warm_res = symm_buf.group_cast(
                    inputs=[src_table[0]],
                    handle=handle,
                    zero_copy=True,
                    async_op=True,
                )
                warm_view = warm_res.wait_post_process().view(torch.int64)
                verify_slot(
                    grid=(ws, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[warm_view, mismatch_count, 0, WORDS_PER_PEER],
                    stream=default_stream,
                )
                warm_res.release(stream=default_stream)

                stop_flag.fill_(1)
                sm_saturate_spin(
                    grid=(1, 1, 1),
                    block=(512, 1, 1),
                    args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, 1000],
                    stream=default_stream,
                )
                wait_ready_ctas(
                    grid=(1, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[ready_ctas, 1, timeout_count, 1000],
                    stream=default_stream,
                )
                write_u64_flag(
                    grid=(1, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[stop_flag],
                    stream=default_stream,
                )
                torch.cuda.synchronize(dev)
                self.assertEqual(int(mismatch_count.item()), 0)

                ready_ctas.zero_()
                stop_flag.zero_()
                sm_bitmap.zero_()
                timeout_count.zero_()
                mismatch_count.zero_()
                stale_mismatch_count.zero_()
                future_mismatch_count.zero_()
                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                # 1. 4000-epoch low-SM TMA visibility gate with background spin occupying
                # `spin_sms = max(1, num_sms - COMM_SM_MARGIN)` SMs and release() on
                # torch.cuda.default_stream() (legacy NULL stream 0) with zero host syncs.
                spin_sms = max(1, num_sms - COMM_SM_MARGIN)
                bg_spin_stream = torch.cuda.Stream(device=dev)
                sm_saturate_spin(
                    grid=(spin_sms, 1, 1),
                    block=(512, 1, 1),
                    args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, 30000],
                    stream=bg_spin_stream,
                )

                # Hardware-gate epoch 1 until all `spin_sms` spin CTAs are resident.
                # Match sm_saturate_spin's 512-thread CTA geometry so helper kernels share
                # the same Hopper L1/shared-memory carveout and co-schedule concurrently.
                wait_ready_ctas(
                    grid=(1, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[ready_ctas, spin_sms, timeout_count, 30000],
                    stream=default_stream,
                )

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
                        verify_slot(
                            grid=(ws, 1, 1),
                            block=(WORDS_PER_PEER, 1, 1),
                            args=[recv_view, mismatch_count, step, WORDS_PER_PEER],
                            stream=default_stream,
                        )
                        if step == sensitivity_step:
                            # Structural sensitivity checks: compare epoch k output against
                            # stale slot reuse (k - num_slots) and future epoch (k + 1).
                            verify_slot(
                                grid=(ws, 1, 1),
                                block=(WORDS_PER_PEER, 1, 1),
                                args=[
                                    recv_view,
                                    stale_mismatch_count,
                                    step - num_slots,
                                    WORDS_PER_PEER,
                                ],
                                stream=default_stream,
                            )
                            verify_slot(
                                grid=(ws, 1, 1),
                                block=(WORDS_PER_PEER, 1, 1),
                                args=[
                                    recv_view,
                                    future_mismatch_count,
                                    step + 1,
                                    WORDS_PER_PEER,
                                ],
                                stream=default_stream,
                            )
                        res.release(stream=default_stream)

                    # Stop the SM saturation kernel only after epoch 4000 finishes on stream 0.
                    write_u64_flag(
                        grid=(1, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[stop_flag],
                        stream=default_stream,
                    )
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                observed_sms = sum(
                    (int(word) & 0xFFFFFFFF).bit_count()
                    for word in sm_bitmap.cpu().tolist()
                )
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
                # SM saturation: all `num_slots` zero-copy group_cast epochs must complete and
                # satisfy their receive barriers on `comm_stream` before `default_stream` clears
                # `stop_flag`, proving zero SM dependency during compute overlap.
                bulk_words_row = torch.arange(
                    BULK_CE_WORDS_PER_PEER, dtype=torch.int64, device=dev
                )[None, :]
                bulk_warm_src = (
                    (((rank + 1) * 10007) ^ (bulk_words_row * 257))
                    .contiguous()
                    .view(torch.float64)
                )
                bulk_warm_res = symm_buf.group_cast(
                    inputs=[bulk_warm_src],
                    handle=handle,
                    zero_copy=True,
                    async_op=True,
                )
                bulk_warm_view = bulk_warm_res.wait_post_process().view(torch.int64)
                verify_slot(
                    grid=(ws, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[bulk_warm_view, mismatch_count, 0, BULK_CE_WORDS_PER_PEER],
                    stream=default_stream,
                )
                bulk_warm_res.release(stream=default_stream)
                torch.cuda.synchronize(dev)
                self.assertEqual(int(mismatch_count.item()), 0)

                ready_ctas.zero_()
                stop_flag.zero_()
                sm_bitmap.zero_()
                timeout_count.zero_()
                mismatch_count.zero_()
                bulk_src_steps = [
                    (
                        (
                            (step * 1000003)
                            ^ ((rank + 1) * 10007)
                            ^ (bulk_words_row * 257)
                        )
                        .contiguous()
                        .view(torch.float64)
                    )
                    for step in range(1, num_slots + 1)
                ]
                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                sm_saturate_spin(
                    grid=(num_sms, 1, 1),
                    block=(512, 1, 1),
                    args=[ready_ctas, stop_flag, sm_bitmap, timeout_count, 30000],
                    stream=bg_spin_stream,
                )
                wait_ready_ctas(
                    grid=(1, 1, 1),
                    block=(WORDS_PER_PEER, 1, 1),
                    args=[ready_ctas, num_sms, timeout_count, 30000],
                    stream=default_stream,
                )

                torch.cuda.set_sync_debug_mode("error")
                try:
                    held_bulk_results = []
                    held_bulk_views = []
                    for step in range(1, num_slots + 1):
                        bulk_res = symm_buf.group_cast(
                            inputs=[bulk_src_steps[step - 1]],
                            handle=handle,
                            zero_copy=True,
                            async_op=True,
                        )
                        held_bulk_views.append(
                            bulk_res.wait_post_process().view(torch.int64)
                        )
                        held_bulk_results.append(bulk_res)

                    # `default_stream` reaches `write_u64_flag` only after all `num_slots`
                    # 0-SM Copy Engine group_cast epochs complete while `num_sms` spin CTAs run.
                    write_u64_flag(
                        grid=(1, 1, 1),
                        block=(WORDS_PER_PEER, 1, 1),
                        args=[stop_flag],
                        stream=default_stream,
                    )

                    for step, (bulk_res, bulk_recv_view) in enumerate(
                        zip(held_bulk_results, held_bulk_views), start=1
                    ):
                        verify_slot(
                            grid=(ws, 1, 1),
                            block=(WORDS_PER_PEER, 1, 1),
                            args=[
                                bulk_recv_view,
                                mismatch_count,
                                step,
                                BULK_CE_WORDS_PER_PEER,
                            ],
                            stream=default_stream,
                        )
                        bulk_res.release(stream=default_stream)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)

                torch.cuda.synchronize(dev)
                dist.barrier(self.process_group, device_ids=[dev])

                bulk_observed_sms = sum(
                    (int(word) & 0xFFFFFFFF).bit_count()
                    for word in sm_bitmap.cpu().tolist()
                )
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
