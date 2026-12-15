/**********************************************************************************
 * Copyright (c) 2025-2026 SandAI. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *********************************************************************************/

#pragma once

// Low-latency 1-warp LSA signal wait gate kernel (0 stack frame, 0 shared memory)
// and optional watchdog polling kernel (when MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS > 0).
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/ptx.cuh>

namespace magi_attn_comm::grpcoll_symm {

constexpr int kDebugWaitThreads = 32;
constexpr size_t kDebugPhaseNameMaxBytes = 32;

struct alignas(16) SignalWaitGateArgs {
  const uint64_t* addrs[kMaxLsaRanks];
  uint64_t target_epoch;
  int count;
  int pad_;
};

SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<SignalWaitGateArgs>&& std::is_trivially_copyable_v<SignalWaitGateArgs>,
    "SignalWaitGateArgs must be standard-layout and trivially copyable");

struct alignas(16) DebugWaitArgs {
  const uint64_t* addrs[kMaxLsaRanks];
  int peer_ranks[kMaxLsaRanks];
  int count;
  int self_rank;
  int buf_idx;
  int slot_idx;
  uint64_t target_epoch;
  uint64_t timeout_ms;
  char phase_name[kDebugPhaseNameMaxBytes];
};

SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<DebugWaitArgs>&& std::is_trivially_copyable_v<DebugWaitArgs>,
    "DebugWaitArgs must be standard-layout and trivially copyable");

#ifdef __CUDACC__

template <int kBlockThreads = kDebugWaitThreads>
__global__ __launch_bounds__(kBlockThreads) void signal_wait_gate_kernel(const __grid_constant__ SignalWaitGateArgs args) {
  SYMM_STATIC_ASSERT(kBlockThreads == kDebugWaitThreads, "signal_wait_gate_kernel requires 1 warp");
  if (args.count <= 0) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const uint64_t* addr = (lane < args.count) ? args.addrs[lane] : nullptr;
  uint32_t sleep_ns = 64u;

  while (true) {
    // Poll with relaxed .sys load to avoid repeating CCTL.IVALL (SM-wide L1 invalidation)
    // on co-resident compute warps; fence_acq_rel_sys() below establishes formal acquire ordering.
    const uint64_t observed = (addr != nullptr) ? ld_relaxed_sys_u64(addr) : args.target_epoch;
    if (__all_sync(0xffffffffu, observed >= args.target_epoch)) {
      break;
    }
    nanosleep_u32(sleep_ns);
    if (sleep_ns < 256u) {
      sleep_ns <<= 1;
    }
  }

  fence_acq_rel_sys();
}

template <int kBlockThreads = kDebugWaitThreads>
__global__ __launch_bounds__(kBlockThreads) void debug_wait_kernel(DebugWaitArgs args) {
  SYMM_STATIC_ASSERT(kBlockThreads == kDebugWaitThreads, "debug_wait_kernel requires 1 warp");
  SYMM_DEVICE_ASSERT(args.count >= 0 && args.count <= kMaxLsaRanks, "Invalid wait gate count=%d", args.count);
  if (args.count == 0) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  if (lane < args.count) {
    SYMM_DEVICE_ASSERT(args.addrs[lane] != nullptr, "Null signal pointer at index %d", lane);
  }

  const uint64_t start_ns = globaltimer_ns();
  const uint64_t timeout_ns = args.timeout_ms * 1000000ULL;
  uint32_t sleep_ns = 64u;

  while (true) {
    uint64_t observed = args.target_epoch;
    if (lane < args.count) {
      observed = ld_relaxed_sys_u64(args.addrs[lane]);
    }
    const bool ready = (observed >= args.target_epoch);
    if (__all_sync(0xffffffffu, ready)) {
      break;
    }

    const uint64_t elapsed_ns = globaltimer_ns() - start_ns;
    if (__any_sync(0xffffffffu, elapsed_ns > timeout_ns)) {
      if (lane < args.count && !ready) {
        printf(
            "[grpcoll_symm watchdog timeout] rank=%d buf_idx=%d slot_idx=%d phase=%s "
            "peer_rank=%d target_epoch=%llu observed=%llu timeout_ms=%llu\n",
            args.self_rank,
            args.buf_idx,
            args.slot_idx,
            args.phase_name,
            args.peer_ranks[lane],
            static_cast<unsigned long long>(args.target_epoch),
            static_cast<unsigned long long>(observed),
            static_cast<unsigned long long>(args.timeout_ms));
      }
      __syncwarp();
      trap();
    }

    nanosleep_u32(sleep_ns);
    if (sleep_ns < 256u) {
      sleep_ns <<= 1;
    }
  }

  fence_acq_rel_sys();
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
