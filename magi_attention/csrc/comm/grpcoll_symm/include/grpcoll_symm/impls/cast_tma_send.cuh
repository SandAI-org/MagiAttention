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

// SM90 multi-warp double-buffered 1D bulk TMA send kernel with warp-local 4-byte
// fallback for non-16B-aligned LSE payloads.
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

constexpr int kCastTmaWarps = 3;
constexpr int kCastTmaStages = 2;
constexpr int kCastTmaSendThreads = kCastTmaWarps * kWarpSize;

struct alignas(8) CastInputPtrs {
  const void* ptr[kMaxDataGroups];
};

SYMM_STATIC_ASSERT(sizeof(CastInputPtrs) == 24 && alignof(CastInputPtrs) == 8, "CastInputPtrs must be 24 bytes and 8-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<CastInputPtrs>&& std::is_trivially_copyable_v<CastInputPtrs>,
    "CastInputPtrs must be standard-layout and trivially copyable");

struct alignas(128) CastTmaSmem {
  alignas(128) uint8_t chunk_buf[kCastTmaWarps][kCastTmaStages][kMaxTmaChunkBytes];
  alignas(8) uint64_t mbar[kCastTmaWarps][kCastTmaStages];
};

SYMM_STATIC_ASSERT(alignof(CastTmaSmem) == 128, "CastTmaSmem must be 128-byte aligned");
SYMM_STATIC_ASSERT(sizeof(CastTmaSmem) <= 227 * 1024, "CastTmaSmem must fit within SM90+ per-CTA dynamic shared memory limit");

#ifdef __CUDACC__

struct ResolvedTmaChunk {
  const void* src_ptr;
  void* dst_ptr;
  uint32_t nbytes;
  uint8_t group_idx;
  bool use_tma;
  bool is_zero_fill;
};

__device__ __forceinline__ ResolvedTmaChunk
resolve_tma_chunk_task(const ChunkTask& task, const CastInputPtrs& input_ptrs, const void* input_lse_ptr, const LsaPeerAddrs& slot_peer_addrs) {
  SYMM_DEVICE_ASSERT(task.nbytes > 0 && task.nbytes <= kMaxTmaChunkBytes, "Invalid ChunkTask nbytes=%u", task.nbytes);
  SYMM_DEVICE_ASSERT(
      task.dst_lsa_rank < kMaxLsaRanks && slot_peer_addrs.addr[task.dst_lsa_rank] != 0, "Invalid dst_lsa_rank=%u", static_cast<unsigned>(task.dst_lsa_rank));

  void* dst_ptr = reinterpret_cast<void*>(slot_peer_addrs.addr[task.dst_lsa_rank] + task.dst_byte_offset());
  const bool is_zero_fill = (task.flags & kChunkTaskFlagZeroFill) != 0u;
  if (is_zero_fill) {
    return ResolvedTmaChunk{nullptr, dst_ptr, task.nbytes, task.group_idx, false, true};
  }

  const uint8_t* src_base = nullptr;
  if (task.group_idx < kMaxDataGroups) {
    src_base = static_cast<const uint8_t*>(input_ptrs.ptr[task.group_idx]);
    SYMM_DEVICE_ASSERT(src_base != nullptr, "Null data input_ptr for group %u", static_cast<unsigned>(task.group_idx));
  } else {
    SYMM_DEVICE_ASSERT(task.group_idx == kLseGroupIdx && input_lse_ptr != nullptr, "Invalid group_idx=%u or null input_lse_ptr", static_cast<unsigned>(task.group_idx));
    src_base = static_cast<const uint8_t*>(input_lse_ptr);
  }

  const void* src_ptr = src_base + task.src_byte_offset();
  const bool is_16b_aligned = ((reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(dst_ptr) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u;
  return ResolvedTmaChunk{src_ptr, dst_ptr, task.nbytes, task.group_idx, is_16b_aligned, false};
}

__device__ __forceinline__ void cast_tma_process_task_range(
    const ChunkTask* __restrict__ tasks,
    size_t task_begin,
    size_t task_end,
    const CastInputPtrs& input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    CastTmaSmem* smem,
    int warp_id,
    int lane_id,
    bool is_leader,
    uint32_t (&parity)[kCastTmaStages]) {
  const size_t warp_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(kCastTmaWarps);
  size_t cur_task_idx = task_begin + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kCastTmaWarps) + static_cast<size_t>(warp_id);

  int stage = 0;
  int s2g_in_flight = 0;
  bool issued_s2g = false;
  bool prefetched_g2s = false;
  ResolvedTmaChunk cur{};

  if (cur_task_idx < task_end) {
    cur = resolve_tma_chunk_task(tasks[cur_task_idx], input_ptrs, input_lse_ptr, slot_peer_addrs);
    if (cur.use_tma) {
      if (is_leader) {
        mbarrier_arrive_expect_tx(&smem->mbar[warp_id][0], cur.nbytes);
        cp_async_bulk_g2s_evict_first(smem->chunk_buf[warp_id][0], cur.src_ptr, cur.nbytes, &smem->mbar[warp_id][0]);
      }
      __syncwarp();
      prefetched_g2s = true;
    }
  }

  while (cur_task_idx < task_end) {
    const size_t next_task_idx = cur_task_idx + warp_stride;
    const bool has_next = (next_task_idx < task_end);
    ResolvedTmaChunk next{};
    if (has_next) {
      next = resolve_tma_chunk_task(tasks[next_task_idx], input_ptrs, input_lse_ptr, slot_peer_addrs);
    }

    if (cur.use_tma) {
      const int next_stage = stage ^ 1;
      const bool prefetch_next = has_next && next.use_tma;
      if (is_leader) {
        if (!prefetched_g2s) {
          if (s2g_in_flight > 0) {
            cp_async_bulk_wait_group_read_0();
          }
          mbarrier_arrive_expect_tx(&smem->mbar[warp_id][stage], cur.nbytes);
          cp_async_bulk_g2s_evict_first(smem->chunk_buf[warp_id][stage], cur.src_ptr, cur.nbytes, &smem->mbar[warp_id][stage]);
        }
        mbarrier_wait_parity(&smem->mbar[warp_id][stage], parity[stage]);
        fence_proxy_async_shared_cta();
        cp_async_bulk_s2g(cur.dst_ptr, smem->chunk_buf[warp_id][stage], cur.nbytes);
        cp_async_bulk_commit_group();
        if (prefetch_next) {
          if (prefetched_g2s && s2g_in_flight >= 1) {
            cp_async_bulk_wait_group_read_1();
          }
          mbarrier_arrive_expect_tx(&smem->mbar[warp_id][next_stage], next.nbytes);
          cp_async_bulk_g2s_evict_first(smem->chunk_buf[warp_id][next_stage], next.src_ptr, next.nbytes, &smem->mbar[warp_id][next_stage]);
        }
      }
      __syncwarp();
      parity[stage] ^= 1u;
      issued_s2g = true;
      s2g_in_flight = prefetch_next ? 1 : ((prefetched_g2s ? s2g_in_flight : 0) + 1);
      stage = next_stage;
      prefetched_g2s = prefetch_next;
    } else if (cur.is_zero_fill) {
      SYMM_DEVICE_ASSERT(
          ((reinterpret_cast<uintptr_t>(cur.dst_ptr) | static_cast<uintptr_t>(cur.nbytes)) & 0xFu) == 0u,
          "Zero-fill ChunkTask requires 16-byte alignment on dst and nbytes");
      auto* dst_u4 = static_cast<uint4*>(cur.dst_ptr);
      const uint32_t num_u4 = cur.nbytes >> 4;
      for (uint32_t w = static_cast<uint32_t>(lane_id); w < num_u4; w += static_cast<uint32_t>(kWarpSize)) {
        dst_u4[w] = uint4{0u, 0u, 0u, 0u};
      }
      if (has_next && next.use_tma) {
        if (is_leader) {
          if (s2g_in_flight > 0) {
            cp_async_bulk_wait_group_read_0();
          }
          mbarrier_arrive_expect_tx(&smem->mbar[warp_id][stage], next.nbytes);
          cp_async_bulk_g2s_evict_first(smem->chunk_buf[warp_id][stage], next.src_ptr, next.nbytes, &smem->mbar[warp_id][stage]);
        }
        s2g_in_flight = 0;
        prefetched_g2s = true;
      } else {
        prefetched_g2s = false;
      }
      __syncwarp();
    } else {
      SYMM_DEVICE_ASSERT(
          cur.group_idx == kLseGroupIdx && (cur.nbytes & 0x3u) == 0u &&
              ((reinterpret_cast<uintptr_t>(cur.src_ptr) | reinterpret_cast<uintptr_t>(cur.dst_ptr)) & 0x3u) == 0u,
          "Unaligned fallback is reserved for 4-byte-aligned LSE chunks");
      const auto* src_u32 = static_cast<const uint32_t*>(cur.src_ptr);
      auto* dst_u32 = static_cast<uint32_t*>(cur.dst_ptr);
      const uint32_t num_words = cur.nbytes >> 2;
      for (uint32_t w = static_cast<uint32_t>(lane_id); w < num_words; w += static_cast<uint32_t>(kWarpSize)) {
        dst_u32[w] = src_u32[w];
      }
      if (has_next && next.use_tma) {
        if (is_leader) {
          if (s2g_in_flight > 0) {
            cp_async_bulk_wait_group_read_0();
          }
          mbarrier_arrive_expect_tx(&smem->mbar[warp_id][stage], next.nbytes);
          cp_async_bulk_g2s_evict_first(smem->chunk_buf[warp_id][stage], next.src_ptr, next.nbytes, &smem->mbar[warp_id][stage]);
        }
        s2g_in_flight = 0;
        prefetched_g2s = true;
      } else {
        prefetched_g2s = false;
      }
      __syncwarp();
    }

    cur_task_idx = next_task_idx;
    cur = next;
  }

  if (is_leader && issued_s2g) {
    cp_async_bulk_wait_group_0();
  }
  __syncwarp();
}

// Launched with gridDim.x >= 1 even when num_tasks == 0 so CTA 0 thread 0 unconditionally
// arrives at kernel_barrier_d_val at entry and executes send_epilogue (or cooperative macro-chunk notify).
template <int kBlockThreads = kCastTmaSendThreads, bool kMacroChunkNotify = false>
__global__ __launch_bounds__(kBlockThreads) void cast_tma_send_kernel(
    const ChunkTask* __restrict__ tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* __restrict__ macro_chunks,
    size_t num_macro_chunks,
    const __grid_constant__ CastInputPtrs input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const __grid_constant__ LsaPeerAddrs slot_peer_addrs,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    const __grid_constant__ SendControlArgs ctrl) {
  SYMM_STATIC_ASSERT(kBlockThreads == kCastTmaWarps * kWarpSize, "cast_tma_send_kernel requires kCastTmaWarps warps per CTA");
  kernel_barrier_arrive(ctrl.kernel_barrier_d_val);
  send_prologue_wait_release(ctrl);

  if (num_tasks > 0) {
    SYMM_DEVICE_ASSERT(tasks != nullptr, "tasks must not be null when num_tasks > 0");
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<CastTmaSmem*>(smem_raw);

    const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
    // Elect one fixed leader lane per warp before the loop so all cp.async.bulk.commit_group
    // and cp.async.bulk.wait_group calls execute on the same hardware thread's FIFO queue.
    const bool is_leader = elect_one_sync();

    if (is_leader) {
#pragma unroll
      for (int st = 0; st < kCastTmaStages; ++st) {
        mbarrier_init(&smem->mbar[warp_id][st], 1u);
      }
    }
    __syncwarp();

    uint32_t parity[kCastTmaStages] = {0u, 0u};

    if constexpr (kMacroChunkNotify) {
      SYMM_DEVICE_ASSERT(macro_chunks != nullptr || num_macro_chunks == 0, "macro_chunks must not be null when num_macro_chunks > 0");
      SYMM_DEVICE_ASSERT(
          num_macro_chunks == 0 || (ctrl.macro_chunk_cta_count != nullptr && num_macro_chunks <= kMaxReduceMacroChunks),
          "Invalid macro_chunk_cta_count or num_macro_chunks=%llu",
          static_cast<unsigned long long>(num_macro_chunks));
      for (size_t mc_idx = 0; mc_idx < num_macro_chunks; ++mc_idx) {
        const SendMacroChunkDesc mc = macro_chunks[mc_idx];
        cast_tma_process_task_range(
            tasks,
            static_cast<size_t>(mc.task_begin),
            static_cast<size_t>(mc.task_end),
            input_ptrs,
            input_lse_ptr,
            slot_peer_addrs,
            smem,
            warp_id,
            lane_id,
            is_leader,
            parity);
        complete_macro_chunk_and_notify(peer_ws_addrs, &ctrl.macro_chunk_cta_count[mc_idx], ctrl.buf_idx, ctrl.slot_idx, mc.dst_lsa_rank, mc.dst_chunk_idx, ctrl.epoch);
      }
    } else {
      (void)macro_chunks;
      (void)num_macro_chunks;
      cast_tma_process_task_range(tasks, 0, num_tasks, input_ptrs, input_lse_ptr, slot_peer_addrs, smem, warp_id, lane_id, is_leader, parity);
    }

    if (is_leader) {
#pragma unroll
      for (int st = 0; st < kCastTmaStages; ++st) {
        mbarrier_inval(&smem->mbar[warp_id][st]);
      }
    }
    __syncwarp();
  }

  if constexpr (!kMacroChunkNotify) {
    send_epilogue(peer_ws_addrs, ctrl);
  } else {
    SYMM_DEVICE_ASSERT(ctrl.remote_wait_mask == 0u, "kMacroChunkNotify mode must not request send_epilogue Phase F wait");
  }
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
