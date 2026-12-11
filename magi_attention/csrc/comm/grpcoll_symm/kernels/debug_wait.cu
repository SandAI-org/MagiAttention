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

#include "api.hpp"

#include <cstring>

#include <grpcoll_symm/impls/debug_wait.cuh>

namespace magi_attn_comm::grpcoll_symm {

void launch_debug_wait(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms) {
  SYMM_HOST_ASSERT(count >= 0 && count <= kMaxLsaRanks, "launch_debug_wait requires count in [0, kMaxLsaRanks]");
  if (count == 0 || timeout_ms == 0) {
    return;
  }
  SYMM_HOST_ASSERT(addrs != nullptr && peer_ranks != nullptr, "launch_debug_wait requires non-null addrs and peer_ranks when count > 0");

  DebugWaitArgs args{};
  args.count = count;
  args.self_rank = self_rank;
  args.buf_idx = buf_idx;
  args.slot_idx = slot_idx;
  args.target_epoch = target_epoch;
  args.timeout_ms = timeout_ms;
  if (phase_name != nullptr) {
    std::strncpy(args.phase_name, phase_name, kDebugPhaseNameMaxBytes - 1);
    args.phase_name[kDebugPhaseNameMaxBytes - 1] = '\0';
  } else {
    std::strncpy(args.phase_name, "unknown", kDebugPhaseNameMaxBytes - 1);
  }

  for (int i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(addrs[i] != nullptr, "launch_debug_wait requires non-null signal address");
    args.addrs[i] = addrs[i];
    args.peer_ranks[i] = peer_ranks[i];
  }

  debug_wait_kernel<<<1, kDebugWaitThreads, 0, stream>>>(args);
  CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_signal_wait_gate(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms) {
  SYMM_HOST_ASSERT(count >= 0 && count <= kMaxLsaRanks, "launch_signal_wait_gate requires count in [0, kMaxLsaRanks]");
  if (count == 0) {
    return;
  }
  if (timeout_ms > 0) {
    launch_debug_wait(stream, addrs, peer_ranks, count, self_rank, buf_idx, slot_idx, phase_name, target_epoch, timeout_ms);
    return;
  }
  SYMM_HOST_ASSERT(addrs != nullptr, "launch_signal_wait_gate requires non-null addrs when count > 0");

  SignalWaitGateArgs gate_args{};
  gate_args.target_epoch = target_epoch;
  gate_args.count = count;
  for (int i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(addrs[i] != nullptr, "launch_signal_wait_gate requires non-null signal address");
    gate_args.addrs[i] = addrs[i];
  }

  signal_wait_gate_kernel<<<1, kDebugWaitThreads, 0, stream>>>(gate_args);
  CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace magi_attn_comm::grpcoll_symm
