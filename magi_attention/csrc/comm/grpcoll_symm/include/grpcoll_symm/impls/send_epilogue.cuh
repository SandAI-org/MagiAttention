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

// Multi-CTA send/reduce control-plane primitives shared by cast_tma_send, reduce_cast_send,
// and reduce_owner kernels:
// - optional in-kernel Phase D slot-release credit wait (released_from >= prev_epoch);
// - single-fence multi-CTA send epilogue with optional in-kernel Phase F receive wait;
// - all-CTA cooperative non-blocking macro-chunk completion notification;
// - fused last-CTA slot-release notification inside reduce_owner.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

namespace magi_attn_comm::grpcoll_symm {

struct alignas(16) SendControlArgs {
  const SymmWorkspace* local_ws = nullptr;
  uint32_t* cta_done_counter = nullptr;
  uint32_t* macro_chunk_cta_count = nullptr;
  int* kernel_barrier_d_val = nullptr;
  uint64_t epoch = 0;
  uint64_t prev_epoch = 0;
  uint64_t timeout_ms = 0;
  int buf_idx = 0;
  int slot_idx = 0;
  int self_rank = 0;
  uint8_t remote_notify_mask = 0;
  uint8_t wait_release_mask = 0;
  uint8_t remote_wait_mask = 0;
  uint8_t is_reduce_phase = 0;
  uint8_t direct_out_notify_mask = 0;
  uint8_t direct_out_wait_mask = 0;
  uint8_t publish_release_world_size = 0;
};

SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<SendControlArgs>&& std::is_trivially_copyable_v<SendControlArgs>,
    "SendControlArgs must be standard-layout and trivially copyable");

#ifdef __CUDACC__

enum class WorkspaceSignalKind : uint8_t {
  kReleasedFrom = 0,
  kDataReady = 1,
  kDirectOutReady = 2,
};

template <WorkspaceSignalKind kSignalKind>
__device__ __forceinline__ void wait_workspace_signal_kind_mask(
    const SymmWorkspace* local_ws,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t peer_mask,
    uint64_t target_epoch,
    uint64_t timeout_ms,
    const char* phase_name) {
  if (peer_mask == 0u) {
    return;
  }
  SYMM_DEVICE_ASSERT(local_ws != nullptr, "wait_workspace_signal_kind_mask requires non-null local_ws when peer_mask != 0");

  const int lane = static_cast<int>(threadIdx.x);
  const bool active = (lane < kMaxLsaRanks) && ((peer_mask & static_cast<uint8_t>(1u << lane)) != 0u);
  const uint64_t* addr = nullptr;
  if (active) {
    if constexpr (kSignalKind == WorkspaceSignalKind::kDataReady) {
      addr = local_ws->data_ready_epoch_ptr(buf_idx, slot_idx, lane);
    } else if constexpr (kSignalKind == WorkspaceSignalKind::kDirectOutReady) {
      addr = local_ws->direct_out_ready_ptr(buf_idx, slot_idx, lane);
    } else {
      addr = local_ws->released_from_ptr(buf_idx, slot_idx, lane);
    }
  }

  const uint64_t start_ns = (timeout_ms > 0) ? globaltimer_ns() : 0ULL;
  const uint64_t timeout_ns = timeout_ms * 1000000ULL;
  uint32_t sleep_ns = 128u;

  while (true) {
    uint64_t observed = target_epoch;
    if (active) {
      observed = ld_relaxed_sys_u64(addr);
    }
    const bool ready = (observed >= target_epoch);
    if (__all_sync(0xffffffffu, ready)) {
      break;
    }

    if (timeout_ms > 0) {
      const uint64_t elapsed_ns = globaltimer_ns() - start_ns;
      if (__any_sync(0xffffffffu, elapsed_ns > timeout_ns)) {
        if (active && !ready) {
          printf(
              "[grpcoll_symm watchdog timeout] rank=%d buf_idx=%d slot_idx=%d phase=%s "
              "peer_rank=%d target_epoch=%llu observed=%llu timeout_ms=%llu\n",
              self_rank,
              buf_idx,
              slot_idx,
              phase_name != nullptr ? phase_name : "unknown",
              lane,
              static_cast<unsigned long long>(target_epoch),
              static_cast<unsigned long long>(observed),
              static_cast<unsigned long long>(timeout_ms));
        }
        __syncwarp();
        trap();
      }
    }

    nanosleep_u32(sleep_ns);
    if (sleep_ns < 1024u) {
      sleep_ns <<= 1;
    }
  }

  // Establish one formal .sys acquire edge per active peer after arrival without
  // invalidating the SM L1 cache (CCTL.IVALL) on every spin-wait iteration.
  while (!__all_sync(0xffffffffu, !active || ld_acquire_sys_u64(addr) >= target_epoch)) {
  }
}

template <bool kWaitDataReady>
__device__ __forceinline__ void wait_workspace_signal_mask(
    const SymmWorkspace* local_ws,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t peer_mask,
    uint64_t target_epoch,
    uint64_t timeout_ms,
    const char* phase_name) {
  constexpr WorkspaceSignalKind kKind = kWaitDataReady ? WorkspaceSignalKind::kDataReady : WorkspaceSignalKind::kReleasedFrom;
  wait_workspace_signal_kind_mask<kKind>(local_ws, buf_idx, slot_idx, self_rank, peer_mask, target_epoch, timeout_ms, phase_name);
}

__device__ __forceinline__ void send_prologue_direct_out_handshake(
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    const uint64_t (&self_byte_off)[kMaxDataGroups]) {
  if (blockIdx.x == 0 && ctrl.direct_out_notify_mask != 0u) {
    if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
      fence_acq_rel_sys();
      const int lane = static_cast<int>(threadIdx.x);
      if (lane < kMaxLsaRanks && (ctrl.direct_out_notify_mask & static_cast<uint8_t>(1u << lane)) != 0u) {
        void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[lane]);
        SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for direct_out_ready rank %d", lane);
        SymmDirectOutCell* cell = SymmWorkspace::direct_out_cell_ptr(peer_ws, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank);
#pragma unroll
        for (int g = 0; g < kMaxDataGroups; ++g) {
          cell->group_byte_off[g] = self_byte_off[g];
        }
        st_release_sys_u64(&cell->value, ctrl.epoch);
      }
    }
  }
  if (ctrl.direct_out_wait_mask != 0u) {
    if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
      const uint64_t cta_timeout_ms = (blockIdx.x == 0) ? ctrl.timeout_ms : 0ULL;
      wait_workspace_signal_kind_mask<WorkspaceSignalKind::kDirectOutReady>(
          ctrl.local_ws, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank, ctrl.direct_out_wait_mask, ctrl.epoch, cta_timeout_ms, "direct_symm_out_ready");
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void send_prologue_wait_release(const SendControlArgs& ctrl) {
  if (ctrl.wait_release_mask == 0u) {
    return;
  }
  if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
    const uint64_t cta_timeout_ms = (blockIdx.x == 0) ? ctrl.timeout_ms : 0ULL;
    const char* phase_name = (ctrl.is_reduce_phase != 0u) ? "reduce_phase_d_released_from" : "cast_phase_d_released_from";
    wait_workspace_signal_mask<false>(ctrl.local_ws, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank, ctrl.wait_release_mask, ctrl.prev_epoch, cta_timeout_ms, phase_name);
  }
  __syncthreads();
}

__device__ __forceinline__ void publish_remote_data_ready_warp(
    const LsaPeerAddrs& peer_ws_addrs,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < kMaxLsaRanks && (remote_notify_mask & static_cast<uint8_t>(1u << lane)) != 0u) {
    void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[lane]);
    SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for rank %d", lane);
    uint64_t* cell = SymmWorkspace::data_ready_epoch_ptr(peer_ws, buf_idx, slot_idx, self_rank);
    st_release_sys_u64(cell, epoch);
  }
}

__device__ __forceinline__ void send_epilogue(const LsaPeerAddrs& peer_ws_addrs, const SendControlArgs& ctrl) {
  // Drain each warp's prior TMA/LDST global and LSA writes at .sys scope before the CTA barrier
  // so the completing warp observes system-wide payload visibility across all SM sub-partitions.
  fence_acq_rel_sys();
  __syncthreads();

  uint32_t is_last_cta = 0u;
  if (gridDim.x == 1) {
    is_last_cta = 1u;
  } else if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    SYMM_DEVICE_ASSERT(ctrl.cta_done_counter != nullptr, "Multi-CTA send_epilogue requires non-null cta_done_counter");
    const uint32_t prev = atom_add_acq_rel_gpu_u32(ctrl.cta_done_counter, 1u);
    if (prev + 1u == gridDim.x) {
      st_release_gpu_u32(ctrl.cta_done_counter, 0u);
      is_last_cta = 1u;
    }
  }

  if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
    is_last_cta = warp_bcast_lane0(is_last_cta);
    if (is_last_cta != 0u) {
      publish_remote_data_ready_warp(peer_ws_addrs, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank, ctrl.remote_notify_mask, ctrl.epoch);
      if (ctrl.remote_wait_mask != 0u) {
        const char* phase_f_name = (ctrl.is_reduce_phase != 0u) ? "reduce_phase_f_data_ready" : "cast_phase_f_data_ready";
        wait_workspace_signal_mask<true>(ctrl.local_ws, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank, ctrl.remote_wait_mask, ctrl.epoch, ctrl.timeout_ms, phase_f_name);
      }
      if (ctrl.publish_release_world_size > 1u) {
        const int lane = static_cast<int>(threadIdx.x);
        if (lane < static_cast<int>(ctrl.publish_release_world_size) && lane != ctrl.self_rank) {
          void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[lane]);
          SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for release rank %d", lane);
          uint64_t* cell = SymmWorkspace::released_from_ptr(peer_ws, ctrl.buf_idx, ctrl.slot_idx, ctrl.self_rank);
          st_release_sys_u64(cell, ctrl.epoch);
        }
      }
    }
  }
}

// Cooperative all-CTA macro-chunk completion notification for pipelined group_reduce sends:
// drains all warps in the calling CTA at .sys scope, atomically increments chunk_cta_counter
// without blocking non-final CTAs, and has the final CTA reset the counter and publish
// reduce_chunk_ready[buf_idx][slot_idx][dst_chunk_idx] = epoch on dst_rank.
__device__ __forceinline__ void complete_macro_chunk_and_notify(
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* chunk_cta_counter,
    int buf_idx,
    int slot_idx,
    uint16_t dst_rank,
    uint16_t dst_chunk_idx,
    uint64_t epoch) {
  fence_acq_rel_sys();
  __syncthreads();

  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    bool should_notify = false;
    if (gridDim.x == 1) {
      should_notify = true;
    } else {
      SYMM_DEVICE_ASSERT(chunk_cta_counter != nullptr, "Multi-CTA macro-chunk notify requires non-null chunk_cta_counter");
      const uint32_t prev = atom_add_acq_rel_gpu_u32(chunk_cta_counter, 1u);
      if (prev + 1u == gridDim.x) {
        st_release_gpu_u32(chunk_cta_counter, 0u);
        should_notify = true;
      }
    }
    if (should_notify) {
      SYMM_DEVICE_ASSERT(
          dst_rank < static_cast<uint16_t>(kMaxLsaRanks) && static_cast<size_t>(dst_chunk_idx) < kMaxReduceMacroChunks,
          "Invalid macro-chunk target (dst_rank=%u, dst_chunk_idx=%u)",
          static_cast<unsigned>(dst_rank),
          static_cast<unsigned>(dst_chunk_idx));
      void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[dst_rank]);
      SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for dst_rank %u", static_cast<unsigned>(dst_rank));
      uint64_t* cell = SymmWorkspace::reduce_chunk_ready_ptr(peer_ws, buf_idx, slot_idx, static_cast<size_t>(dst_chunk_idx));
      st_release_sys_u64(cell, epoch);
    }
  }
}

// Fused multi-CTA slot release epilogue for reduce_owner kernels:
// after all warps in every CTA retire their reads from local_slot_base and reduce_chunk_ready,
// the final completing CTA resets reduce_cta_done_counter and publishes released_from = epoch
// across all remote peers in parallel via a single warp.
__device__ __forceinline__ void reduce_epilogue_publish_release(
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch) {
  if (world_size <= 1 || reduce_cta_done_counter == nullptr) {
    return;
  }
  fence_acq_rel_sys();
  __syncthreads();

  uint32_t is_last_cta = 0u;
  if (gridDim.x == 1) {
    is_last_cta = 1u;
  } else if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    const uint32_t prev = atom_add_acq_rel_gpu_u32(reduce_cta_done_counter, 1u);
    if (prev + 1u == gridDim.x) {
      st_release_gpu_u32(reduce_cta_done_counter, 0u);
      is_last_cta = 1u;
    }
  }

  if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
    is_last_cta = warp_bcast_lane0(is_last_cta);
    if (is_last_cta != 0u) {
      const int lane = static_cast<int>(threadIdx.x);
      if (lane < world_size && lane != self_rank) {
        void* peer_ws = reinterpret_cast<void*>(peer_ws_addrs.addr[lane]);
        SYMM_DEVICE_ASSERT(peer_ws != nullptr, "Null peer workspace address for rank %d", lane);
        uint64_t* cell = SymmWorkspace::released_from_ptr(peer_ws, buf_idx, slot_idx, self_rank);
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
