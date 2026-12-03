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

// SM90 1D bulk TMA group_cast send kernel with 4-byte cooperative copy fallback
// for non-16B-aligned LSE payloads.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/impls/send_epilogue.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

namespace magi_attn_comm::grpcoll_symm {

constexpr int kCastTmaSendThreads = 256;

struct alignas(8) CastInputPtrs {
  const void* ptr[kMaxDataGroups];
};

SYMM_STATIC_ASSERT(sizeof(CastInputPtrs) == 24 && alignof(CastInputPtrs) == 8, "CastInputPtrs must be 24 bytes and 8-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<CastInputPtrs>&& std::is_trivially_copyable_v<CastInputPtrs>,
    "CastInputPtrs must be standard-layout and trivially copyable");

struct alignas(128) CastTmaSmem {
  alignas(128) uint8_t chunk_buf[kMaxTmaChunkBytes];
  alignas(8) uint64_t mbar;
};

SYMM_STATIC_ASSERT(alignof(CastTmaSmem) == 128, "CastTmaSmem must be 128-byte aligned");

#ifdef __CUDACC__

// Launched with gridDim.x >= 1 even when num_tasks == 0 so CTA 0 thread 0 unconditionally
// arrives at kernel_barrier_d_val at entry and executes send_epilogue at exit.
template <int kBlockThreads = kCastTmaSendThreads>
__global__ __launch_bounds__(kBlockThreads) void cast_tma_send_kernel(
    const ChunkTask* __restrict__ tasks,
    size_t num_tasks,
    CastInputPtrs input_ptrs,
    const void* __restrict__ input_lse_ptr,
    LsaPeerAddrs slot_peer_addrs,
    LsaPeerAddrs peer_ws_addrs,
    uint32_t* __restrict__ cta_done_counter,
    int* __restrict__ kernel_barrier_d_val,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch) {
  kernel_barrier_arrive(kernel_barrier_d_val);

  if (num_tasks > 0) {
    SYMM_DEVICE_ASSERT(tasks != nullptr, "tasks must not be null when num_tasks > 0");
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<CastTmaSmem*>(smem_raw);

    if (threadIdx.x == 0) {
      mbarrier_init(&smem->mbar, 1u);
    }
    __syncthreads();

    uint32_t parity = 0u;
    for (size_t task_idx = static_cast<size_t>(blockIdx.x); task_idx < num_tasks; task_idx += static_cast<size_t>(gridDim.x)) {
      const ChunkTask task = tasks[task_idx];
      SYMM_DEVICE_ASSERT(task.nbytes > 0 && task.nbytes <= kMaxTmaChunkBytes, "Invalid ChunkTask nbytes=%u", task.nbytes);
      SYMM_DEVICE_ASSERT(
          task.dst_lsa_rank < kMaxLsaRanks && slot_peer_addrs.addr[task.dst_lsa_rank] != 0, "Invalid dst_lsa_rank=%u", static_cast<unsigned>(task.dst_lsa_rank));

      const uint8_t* src_base = nullptr;
      if (task.group_idx < kMaxDataGroups) {
        src_base = static_cast<const uint8_t*>(input_ptrs.ptr[task.group_idx]);
        SYMM_DEVICE_ASSERT(src_base != nullptr, "Null data input_ptr for group %u", static_cast<unsigned>(task.group_idx));
      } else {
        SYMM_DEVICE_ASSERT(
            task.group_idx == kLseGroupIdx && input_lse_ptr != nullptr, "Invalid group_idx=%u or null input_lse_ptr", static_cast<unsigned>(task.group_idx));
        src_base = static_cast<const uint8_t*>(input_lse_ptr);
      }

      const void* src_ptr = src_base + task.src_byte_offset();
      void* dst_ptr = reinterpret_cast<void*>(slot_peer_addrs.addr[task.dst_lsa_rank] + task.dst_byte_offset());

      const bool is_16b_aligned = ((reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(dst_ptr) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u;

      if (is_16b_aligned) {
        if (threadIdx.x == 0) {
          mbarrier_arrive_expect_tx(&smem->mbar, task.nbytes);
          cp_async_bulk_g2s(smem->chunk_buf, src_ptr, task.nbytes, &smem->mbar);
          mbarrier_wait_parity(&smem->mbar, parity);
          parity ^= 1u;
          fence_proxy_async_shared_cta();
          cp_async_bulk_s2g(dst_ptr, smem->chunk_buf, task.nbytes);
          cp_async_bulk_commit_group();
          cp_async_bulk_wait_group_read_0();
        }
        __syncthreads();
      } else {
        SYMM_DEVICE_ASSERT(
            task.group_idx == kLseGroupIdx && (task.nbytes & 0x3u) == 0u &&
                ((reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(dst_ptr)) & 0x3u) == 0u,
            "Unaligned fallback is reserved for 4-byte-aligned LSE chunks");
        const auto* src_u32 = static_cast<const uint32_t*>(src_ptr);
        auto* dst_u32 = static_cast<uint32_t*>(dst_ptr);
        const uint32_t num_words = task.nbytes >> 2;
        for (uint32_t w = threadIdx.x; w < num_words; w += static_cast<uint32_t>(kBlockThreads)) {
          dst_u32[w] = src_u32[w];
        }
      }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
      mbarrier_inval(&smem->mbar);
    }
  }

  send_epilogue(peer_ws_addrs, cta_done_counter, buf_idx, slot_idx, self_rank, remote_notify_mask, epoch);
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
