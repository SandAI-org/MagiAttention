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

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/cast_tma_send.cuh>

namespace magi_attn_comm::grpcoll_symm {

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    int max_ctas) {
  using namespace kernel_launch_detail;
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_cast_tma_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");

  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(CastTmaSmem) : 0;
  const size_t needed_ctas = num_tasks == 0 ? 1u : ceil_div(num_tasks, static_cast<size_t>(kCastTmaWarps));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(needed_ctas, static_cast<size_t>(max_ctas)));

  CastInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  if (dynamic_smem_bytes > 0) {
    ensure_kernel_max_dynamic_smem<&cast_tma_send_kernel<kCastTmaSendThreads>, sizeof(CastTmaSmem)>("launch_cast_tma_send");
  }
  cast_tma_send_kernel<kCastTmaSendThreads>
      <<<grid_x, kCastTmaSendThreads, dynamic_smem_bytes, stream>>>(d_tasks, num_tasks, dev_input_ptrs, input_lse_ptr, slot_peer_addrs, peer_ws_addrs, ctrl);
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
