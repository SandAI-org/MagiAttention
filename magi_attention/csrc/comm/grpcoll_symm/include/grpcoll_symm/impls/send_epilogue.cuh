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

// Multi-CTA send epilogue shared by cast_tma_send and reduce_cast_send kernels:
// drains all in-flight bulk TMA stores, establishes system-scope visibility across
// all threads and CTAs, resets cta_done_counter on the last completing CTA, and
// publishes data_ready_epoch via st.release.sys.global.u64 to notified remote peers.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstdint>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

namespace magi_attn_comm::grpcoll_symm {

#ifdef __CUDACC__

__device__ __forceinline__ void publish_remote_data_ready(
    const LsaPeerAddrs& peer_ws_addrs,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch) {
#pragma unroll
  for (int r = 0; r < kMaxLsaRanks; ++r) {
    if ((remote_notify_mask & static_cast<uint8_t>(1u << r)) != 0u) {
      void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[r]);
      SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for rank %d", r);
      uint64_t* cell = SymmWorkspace::data_ready_epoch_ptr(peer_ws, buf_idx, slot_idx, self_rank);
      st_release_sys_u64(cell, epoch);
    }
  }
}

__device__ __forceinline__ void send_epilogue(
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* cta_done_counter,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch) {
  cp_async_bulk_wait_group_0();
  // Fence each warp's prior global/LSA writes at .sys scope before CTA barrier so
  // thread 0 cannot run ahead of non-zero warps after __syncthreads().
  fence_acq_rel_sys();
  __syncthreads();
  fence_acq_rel_sys();

  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    if (gridDim.x == 1) {
      publish_remote_data_ready(peer_ws_addrs, buf_idx, slot_idx, self_rank, remote_notify_mask, epoch);
    } else {
      SYMM_DEVICE_ASSERT(cta_done_counter != nullptr, "Multi-CTA send_epilogue requires non-null cta_done_counter");
      const uint32_t prev = atomicAdd(cta_done_counter, 1u);
      if (prev + 1u == gridDim.x) {
        fence_acq_rel_sys();
        *cta_done_counter = 0u;
        fence_acq_rel_sys();
        publish_remote_data_ready(peer_ws_addrs, buf_idx, slot_idx, self_rank, remote_notify_mask, epoch);
      }
    }
  }
}

// Per-target completion barrier for pipelined group_reduce sends: drains all prior TMA/LDST
// writes for dst_rank on this CTA, synchronizes across gridDim.x CTAs via peer_done_counter,
// and immediately publishes data_ready_epoch = epoch to dst_rank (including self_rank).
__device__ __forceinline__ void complete_target_and_notify(
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* peer_done_counter,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int dst_rank,
    uint64_t epoch) {
  cp_async_bulk_wait_group_0();
  fence_acq_rel_sys();
  __syncthreads();
  fence_acq_rel_sys();

  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[dst_rank]);
    SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for dst_rank %d", dst_rank);
    uint64_t* cell = SymmWorkspace::data_ready_epoch_ptr(peer_ws, buf_idx, slot_idx, self_rank);
    if (gridDim.x == 1) {
      st_release_sys_u64(cell, epoch);
    } else {
      SYMM_DEVICE_ASSERT(peer_done_counter != nullptr, "Multi-CTA complete_target_and_notify requires non-null peer_done_counter");
      const uint32_t prev = atomicAdd(peer_done_counter, 1u);
      if (prev + 1u == gridDim.x) {
        fence_acq_rel_sys();
        *peer_done_counter = 0u;
        fence_acq_rel_sys();
        st_release_sys_u64(cell, epoch);
      }
    }
  }
}

// Single-warp slot release kernel compatible with explicit streams and legacy NULL stream 0:
// publishes released_from = epoch_val to all remote peers in parallel via st.release.sys.global.u64.
template <int kBlockThreads = kWarpSize>
__global__ __launch_bounds__(kBlockThreads) void publish_release_kernel(
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch_val) {
  SYMM_STATIC_ASSERT(kBlockThreads == kWarpSize, "publish_release_kernel requires one warp");
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < world_size && lane != self_rank) {
    void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[lane]);
    SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for rank %d", lane);
    uint64_t* cell = SymmWorkspace::released_from_ptr(peer_ws, buf_idx, slot_idx, self_rank);
    st_release_sys_u64(cell, epoch_val);
  }
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
