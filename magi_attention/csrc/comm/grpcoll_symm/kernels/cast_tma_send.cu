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

#include <algorithm>
#include <array>
#include <mutex>

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/cast_tma_send.cuh>

namespace magi_attn_comm::grpcoll_symm {

namespace {

constexpr size_t kMaxTrackedCudaDevices = 64;

void ensure_cast_tma_smem_attribute() {
  int dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
  SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, "Invalid CUDA device ordinal in launch_cast_tma_send");

  static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
  std::call_once(once_flags[static_cast<size_t>(dev)], []() {
    CUDA_RUNTIME_CHECK(
        cudaFuncSetAttribute(cast_tma_send_kernel<kCastTmaSendThreads, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(CastTmaSmem))));
    CUDA_RUNTIME_CHECK(
        cudaFuncSetAttribute(cast_tma_send_kernel<kCastTmaSendThreads, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(CastTmaSmem))));
  });
}

} // namespace

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* d_macro_chunks,
    size_t num_macro_chunks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* cta_done_counter,
    int* kernel_barrier_d_val,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch,
    bool macro_chunk_notify,
    int max_ctas) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_cast_tma_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");
  SYMM_HOST_ASSERT(!macro_chunk_notify || num_macro_chunks == 0 || d_macro_chunks != nullptr, "d_macro_chunks must not be null when num_macro_chunks > 0");

  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(CastTmaSmem) : 0;
  if (dynamic_smem_bytes > 0) {
    ensure_cast_tma_smem_attribute();
  }

  const size_t needed_ctas =
      macro_chunk_notify ? std::max<size_t>(1u, num_macro_chunks) : (num_tasks == 0 ? 1u : ceil_div(num_tasks, static_cast<size_t>(kCastTmaWarps)));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(needed_ctas, static_cast<size_t>(max_ctas)));

  CastInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  if (macro_chunk_notify) {
    cast_tma_send_kernel<kCastTmaSendThreads, true><<<grid_x, kCastTmaSendThreads, dynamic_smem_bytes, stream>>>(
        d_tasks,
        num_tasks,
        d_macro_chunks,
        num_macro_chunks,
        dev_input_ptrs,
        input_lse_ptr,
        slot_peer_addrs,
        peer_ws_addrs,
        cta_done_counter,
        kernel_barrier_d_val,
        buf_idx,
        slot_idx,
        self_rank,
        remote_notify_mask,
        epoch);
  } else {
    cast_tma_send_kernel<kCastTmaSendThreads, false><<<grid_x, kCastTmaSendThreads, dynamic_smem_bytes, stream>>>(
        d_tasks,
        num_tasks,
        nullptr,
        0,
        dev_input_ptrs,
        input_lse_ptr,
        slot_peer_addrs,
        peer_ws_addrs,
        cta_done_counter,
        kernel_barrier_d_val,
        buf_idx,
        slot_idx,
        self_rank,
        remote_notify_mask,
        epoch);
  }
  CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_publish_release(cudaStream_t stream, const LsaPeerAddrs& peer_ws_addrs, int buf_idx, int slot_idx, int self_rank, int world_size, uint64_t epoch_val) {
  if (world_size <= 1) {
    return;
  }
  publish_release_kernel<kWarpSize><<<1u, kWarpSize, 0, stream>>>(peer_ws_addrs, buf_idx, slot_idx, self_rank, world_size, epoch_val);
  CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace magi_attn_comm::grpcoll_symm
