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

// Second-hop owner reduction kernels for symmetric group_reduce on reduce_stream:
// reduces staged peer contributions in strictly ascending src_rank order across
// SUM, AVG (IEEE division), and LSE (IEEE float/double exp + log1p + -inf handling).
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

namespace magi_attn_comm::grpcoll_symm {

enum class SymmReduceOp : uint8_t {
  kSum = 0,
  kAvg = 1,
  kLse = 2,
};

constexpr int kReduceOwnerThreads = 256;
constexpr int kReduceOwnerWarpsPerBlock = kReduceOwnerThreads / kWarpSize;
constexpr size_t kReduceOwnerMaxLaneVecBytes = 64;
constexpr size_t kReduceOwnerSmemStageBytes = static_cast<size_t>(kWarpSize) * kReduceOwnerMaxLaneVecBytes;
constexpr size_t kReduceChunkBitsetWords = kMaxReduceMacroChunks / 32;

template <int kWarpsPerBlock, bool kWaitPerChunk>
struct alignas(128) ReduceOwnerSumAvgSmem {
  alignas(128) uint8_t stage_buf[kWarpsPerBlock][2][kReduceOwnerSmemStageBytes];
  alignas(8) uint64_t mbar[kWarpsPerBlock][2];
  uint32_t warp_chunk_ready_bits[kWaitPerChunk ? kWarpsPerBlock : 1][kWaitPerChunk ? kReduceChunkBitsetWords : 1];
};

template <typename OutT, int kWarpsPerBlock, size_t kColsPerPass, bool kWaitPerChunk>
struct alignas(128) ReduceOwnerLseSmem {
  alignas(128) OutT stage_buf[kWarpsPerBlock][2][kColsPerPass];
  uint32_t warp_chunk_ready_bits[kWaitPerChunk ? kWarpsPerBlock : 1][kWaitPerChunk ? kReduceChunkBitsetWords : 1];
};

template <typename OutT, typename CommT>
__host__ __device__ __forceinline__ constexpr int reduce_owner_vec_elems() noexcept {
  constexpr size_t kMinElemBytes = sizeof(OutT) < sizeof(CommT) ? sizeof(OutT) : sizeof(CommT);
  return static_cast<int>(kDataUnitBytes / kMinElemBytes);
}

template <typename OutT, typename CommT>
__host__ __device__ __forceinline__ constexpr int reduce_owner_unroll() noexcept {
  constexpr int kVec = reduce_owner_vec_elems<OutT, CommT>();
  constexpr size_t kOutVecBytes = sizeof(OutT) * static_cast<size_t>(kVec);
  constexpr size_t kCommVecBytes = sizeof(CommT) * static_cast<size_t>(kVec);
  constexpr size_t kMaxVecBytes = kOutVecBytes > kCommVecBytes ? kOutVecBytes : kCommVecBytes;
  return static_cast<int>(kReduceOwnerMaxLaneVecBytes / kMaxVecBytes);
}

template <typename OutT, typename CommT>
__host__ __device__ __forceinline__ constexpr size_t reduce_owner_warp_tile_vecs() noexcept {
  return static_cast<size_t>(kWarpSize * reduce_owner_unroll<OutT, CommT>());
}

struct alignas(8) ReduceOutputPtrs {
  void* ptr[kMaxDataGroups];
};

SYMM_STATIC_ASSERT(sizeof(ReduceOutputPtrs) == 24 && alignof(ReduceOutputPtrs) == 8, "ReduceOutputPtrs must be 24 bytes and 8-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceOutputPtrs>&& std::is_trivially_copyable_v<ReduceOutputPtrs>,
    "ReduceOutputPtrs must be standard-layout and trivially copyable");

#ifdef __CUDACC__

template <typename OutT, typename CommT>
using ReduceAccType = std::conditional_t<(std::is_same_v<OutT, double> || std::is_same_v<CommT, double>), double, float>;

template <typename AccT, typename LseT>
using ReduceLseMathType = std::conditional_t<(std::is_same_v<AccT, double> || std::is_same_v<LseT, double>), double, float>;

template <typename LseMathT>
__device__ __forceinline__ LseMathT lse_math_min(LseMathT a, LseMathT b) {
  if constexpr (std::is_same_v<LseMathT, double>) {
    return ::fmin(a, b);
  } else {
    return ::fminf(a, b);
  }
}

template <typename LseMathT>
__device__ __forceinline__ LseMathT lse_math_max(LseMathT a, LseMathT b) {
  if constexpr (std::is_same_v<LseMathT, double>) {
    return ::fmax(a, b);
  } else {
    return ::fmaxf(a, b);
  }
}

template <typename LseMathT>
__device__ __forceinline__ LseMathT lse_math_log1p(LseMathT val) {
  if constexpr (std::is_same_v<LseMathT, double>) {
    return ::log1p(val);
  } else {
    return ::log1pf(val);
  }
}

template <typename LseMathT>
__device__ __forceinline__ LseMathT lse_safe_sub_exp(LseMathT a, LseMathT b) {
  if constexpr (std::is_same_v<LseMathT, double>) {
    const double v = ::exp(a - b);
    return ::isnan(v) ? 0.0 : v;
  } else {
    const float v = ::expf(a - b);
    return ::isnan(v) ? 0.0f : v;
  }
}

template <typename AccT>
__device__ __forceinline__ AccT reduce_mul_rn(AccT a, AccT b) {
  if constexpr (std::is_same_v<AccT, double>) {
    return __dmul_rn(a, b);
  } else {
    return __fmul_rn(a, b);
  }
}

template <typename AccT>
__device__ __forceinline__ AccT reduce_fma_rn(AccT a, AccT b, AccT c) {
  if constexpr (std::is_same_v<AccT, double>) {
    return ::fma(a, b, c);
  } else {
    return ::fmaf(a, b, c);
  }
}

__device__ __forceinline__ size_t find_reduce_split_idx(const ReduceSplitDesc* __restrict__ splits, size_t num_splits, uint32_t sched_tok) {
  size_t lo = 0;
  size_t hi = num_splits;
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (splits[mid].sched_token_off <= sched_tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Per-warp cached system-scope acquire poll on local_ws->reduce_chunk_ready[buf_idx][slot_idx][chunk_idx].
// Coalesces uniform ld.acquire.sys.global.u64 across all 32 lanes and records observed readiness in
// warp-private shared memory so each warp polls a given macro-chunk at most once per kernel execution.
__device__ __forceinline__ void wait_reduce_chunk_ready(
    const SymmWorkspace* __restrict__ local_ws,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint16_t src_rank,
    uint32_t chunk_idx,
    uint64_t epoch,
    uint64_t timeout_ms,
    uint32_t* warp_ready_bits,
    int lane_id) {
  SYMM_DEVICE_ASSERT(local_ws != nullptr && chunk_idx < static_cast<uint32_t>(kMaxReduceMacroChunks), "Invalid local_ws or chunk_idx=%u", chunk_idx);
  const uint32_t word_idx = chunk_idx >> 5;
  const uint32_t bit_mask = (1u << (chunk_idx & 31u));
  if ((warp_ready_bits[word_idx] & bit_mask) != 0u) {
    return;
  }

  const uint64_t* addr = local_ws->reduce_chunk_ready_ptr(buf_idx, slot_idx, static_cast<size_t>(chunk_idx));
  const uint64_t start_ns = (timeout_ms > 0 && lane_id == 0) ? globaltimer_ns() : 0ULL;
  const uint64_t timeout_ns = timeout_ms * 1000000ULL;
  uint32_t sleep_ns = 128u;

  while (true) {
    uint32_t lane0_state = 0u; // bit 0: ready, bit 1: timed out
    uint64_t observed = 0ULL;
    if (lane_id == 0) {
      observed = ld_volatile_global_u64(addr);
      if (observed >= epoch) {
        lane0_state = 1u;
      } else if (timeout_ms > 0 && (globaltimer_ns() - start_ns) > timeout_ns) {
        lane0_state = 2u;
      }
    }
    lane0_state = warp_bcast_lane0(lane0_state);
    if (lane0_state == 1u) {
      break;
    }
    if (lane0_state == 2u) {
      if (lane_id == 0) {
        printf(
            "[grpcoll_symm watchdog timeout] rank=%d buf_idx=%d slot_idx=%d phase=reduce_owner_chunk_ready "
            "peer_rank=%u chunk_idx=%u target_epoch=%llu observed=%llu timeout_ms=%llu\n",
            self_rank,
            buf_idx,
            slot_idx,
            static_cast<unsigned>(src_rank),
            chunk_idx,
            static_cast<unsigned long long>(epoch),
            static_cast<unsigned long long>(observed),
            static_cast<unsigned long long>(timeout_ms));
      }
      __syncwarp();
      trap();
    }
    nanosleep_u32(sleep_ns);
    if (sleep_ns < 1024u) {
      sleep_ns <<= 1;
    }
  }

  // Execute one coalesced warp-wide system-scope acquire load after lane 0 observes epoch arrival
  // so every lane establishes formal acquire ordering before reading remote staged payload.
  while (!__all_sync(0xffffffffu, ld_acquire_sys_u64(addr) >= epoch)) {
  }

  if (lane_id == 0) {
    warp_ready_bits[word_idx] |= bit_mask;
  }
  __syncwarp();
}

// Ensures all source macro-chunks covering `tok_in_split` in `sp` have arrived, and computes
// the contiguous token sub-range `[ready_tok_begin, ready_tok_begin + ready_tok_span)` within `sp`
// that maps to the exact same set of macro-chunks across all sources.
__device__ __forceinline__ void ensure_split_token_chunks_ready(
    const ReduceSplitDesc& sp,
    size_t tok_in_split,
    const ReduceSrcEntry* __restrict__ d_entries,
    uint32_t macro_chunk_tokens,
    const SymmWorkspace* __restrict__ local_ws,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint64_t epoch,
    uint64_t timeout_ms,
    uint32_t* warp_ready_bits,
    int lane_id,
    size_t& ready_tok_begin,
    size_t& ready_tok_span) {
  SYMM_DEVICE_ASSERT(macro_chunk_tokens > 0, "macro_chunk_tokens must be > 0 when kWaitPerChunk is enabled");
  const size_t mc_tokens = static_cast<size_t>(macro_chunk_tokens);
  size_t back_room = tok_in_split;
  size_t fwd_room = static_cast<size_t>(sp.num_tokens) - tok_in_split;
  const uint32_t num_srcs = sp.num_srcs();
  const uint32_t entry_off = sp.src_entry_off();

  for (uint32_t k = 0; k < num_srcs; ++k) {
    const ReduceSrcEntry entry = d_entries[entry_off + k];
    const size_t rel_tok = static_cast<size_t>(entry.src_rel_tok_off) + tok_in_split;
    const size_t chunk_off = rel_tok / mc_tokens;
    const size_t rem_in_chunk = rel_tok - chunk_off * mc_tokens;
    const size_t left_after = mc_tokens - rem_in_chunk;
    if (rem_in_chunk < back_room) {
      back_room = rem_in_chunk;
    }
    if (left_after < fwd_room) {
      fwd_room = left_after;
    }
    const uint32_t chunk_idx = static_cast<uint32_t>(entry.chunk_base_idx) + static_cast<uint32_t>(chunk_off);
    wait_reduce_chunk_ready(local_ws, buf_idx, slot_idx, self_rank, entry.src_rank, chunk_idx, epoch, timeout_ms, warp_ready_bits, lane_id);
  }

  ready_tok_begin = tok_in_split - back_room;
  ready_tok_span = back_room + fwd_room;
}

template <typename OutT, typename CommT, bool kWaitPerChunk, bool kUseBulkAtomicAdd, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads, 1) void reduce_owner_sum_avg_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    const SymmWorkspace* __restrict__ local_ws,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    uint32_t* __restrict__ reduce_cta_done_counter,
    const __grid_constant__ ReduceOutputPtrs output_ptrs,
    const __grid_constant__ ReduceOwnerGroupHints hints,
    int num_groups,
    size_t out_num_tokens,
    uint32_t macro_chunk_tokens,
    bool is_avg,
    bool acc_reduce,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms) {
  SYMM_STATIC_ASSERT(
      !kUseBulkAtomicAdd || std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>,
      "kUseBulkAtomicAdd requires OutT in {float, __nv_bfloat16, __half}");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  using AccT = ReduceAccType<OutT, CommT>;
  constexpr int kVec = reduce_owner_vec_elems<OutT, CommT>();
  constexpr int kUnroll = reduce_owner_unroll<OutT, CommT>();
  constexpr size_t kWarpTileVecs = reduce_owner_warp_tile_vecs<OutT, CommT>();
  constexpr size_t kOutVecBytes = sizeof(OutT) * static_cast<size_t>(kVec);
  constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
  using SmemT = ReduceOwnerSumAvgSmem<kWarpsPerBlock, kWaitPerChunk>;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* smem = reinterpret_cast<SmemT*>(smem_raw);

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
  const bool is_leader = elect_one_sync();
  constexpr bool kEnableSingleSrcTmaG2S = kUseBulkAtomicAdd && std::is_same_v<OutT, CommT>;

  if constexpr (kEnableSingleSrcTmaG2S) {
    if (is_leader) {
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        mbarrier_init(&smem->mbar[warp_id][st], 1u);
      }
    }
    __syncwarp();
  }

  if constexpr (kWaitPerChunk) {
#pragma unroll
    for (size_t w = static_cast<size_t>(lane_id); w < kReduceChunkBitsetWords; w += static_cast<size_t>(kWarpSize)) {
      smem->warp_chunk_ready_bits[warp_id][w] = 0u;
    }
    __syncwarp();
  } else {
    (void)local_ws;
    (void)macro_chunk_tokens;
    (void)timeout_ms;
  }

  const size_t group_tiles_per_token = hints.tile_prefix[num_groups];
  const size_t total_tiles = out_num_tokens * group_tiles_per_token;
  const size_t num_cta_tiles = ceil_div(total_tiles, static_cast<size_t>(kWarpsPerBlock));
  const bool use_u32_div = (total_tiles <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  const uint32_t group_tiles_u32 = static_cast<uint32_t>(group_tiles_per_token);

  bool has_cached_split = false;
  ReduceSplitDesc cached_sp{};
  size_t ready_tok_begin = 0;
  size_t ready_tok_span = 0;
  int stage = 0;
  int s2g_in_flight = 0;
  uint32_t parity[2] = {0u, 0u};

  for (size_t cta_tile = static_cast<size_t>(blockIdx.x); cta_tile < num_cta_tiles; cta_tile += static_cast<size_t>(gridDim.x)) {
    const size_t tile_idx = cta_tile * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
    if (tile_idx >= total_tiles) {
      continue;
    }

    size_t sched_tok_sz = 0;
    size_t rem = 0;
    if (use_u32_div) {
      const uint32_t t32 = static_cast<uint32_t>(tile_idx);
      const uint32_t tok32 = t32 / group_tiles_u32;
      const uint32_t rem32 = t32 - tok32 * group_tiles_u32;
      sched_tok_sz = static_cast<size_t>(tok32);
      rem = static_cast<size_t>(rem32);
    } else {
      sched_tok_sz = tile_idx / group_tiles_per_token;
      rem = tile_idx - sched_tok_sz * group_tiles_per_token;
    }
    int g = 0;
    if (num_groups > 1 && rem >= hints.tile_prefix[1]) {
      g = (num_groups > 2 && rem >= hints.tile_prefix[2]) ? 2 : 1;
    }
    const size_t tile_in_tok = rem - hints.tile_prefix[g];
    const size_t elems_per_token = hints.elems_per_token[g];
    const size_t vecs_per_token = hints.vecs_per_token[g];

    const uint32_t sched_tok = static_cast<uint32_t>(sched_tok_sz);
    if (!has_cached_split || sched_tok < cached_sp.sched_token_off || (sched_tok - cached_sp.sched_token_off) >= cached_sp.num_tokens) {
      const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, sched_tok);
      cached_sp = d_splits[split_idx];
      has_cached_split = true;
      ready_tok_begin = 0;
      ready_tok_span = 0;
    }
    const ReduceSplitDesc sp = cached_sp;
    SYMM_DEVICE_ASSERT(
        sched_tok >= sp.sched_token_off && (sched_tok - sp.sched_token_off) < sp.num_tokens,
        "sched_tok=%u outside ReduceSplitDesc [%u, %u)",
        sched_tok,
        sp.sched_token_off,
        sp.sched_token_off + sp.num_tokens);

    const uint32_t num_srcs = sp.num_srcs();
    if (acc_reduce && num_srcs == 0) {
      continue;
    }

    const size_t tok_in_split = static_cast<size_t>(sched_tok - sp.sched_token_off);
    if constexpr (kWaitPerChunk) {
      if (num_srcs > 0 && (tok_in_split < ready_tok_begin || (tok_in_split - ready_tok_begin) >= ready_tok_span)) {
        ensure_split_token_chunks_ready(
            sp,
            tok_in_split,
            d_entries,
            macro_chunk_tokens,
            local_ws,
            buf_idx,
            slot_idx,
            self_rank,
            epoch,
            timeout_ms,
            smem->warp_chunk_ready_bits[warp_id],
            lane_id,
            ready_tok_begin,
            ready_tok_span);
      }
    }

    const size_t tile_vec_base = tile_in_tok * kWarpTileVecs;
    if (tile_vec_base >= vecs_per_token) {
      continue;
    }
    const size_t rem_vecs = vecs_per_token - tile_vec_base;
    const size_t valid_vecs = rem_vecs < kWarpTileVecs ? rem_vecs : kWarpTileVecs;
    const bool full_tile = (valid_vecs == kWarpTileVecs);

    const size_t out_tok_sz = static_cast<size_t>(sp.out_token_off) + tok_in_split;
    auto* out_group_ptr = static_cast<OutT*>(output_ptrs.ptr[g]);
    OutT* out_tile_ptr = out_group_ptr + out_tok_sz * elems_per_token + tile_vec_base * static_cast<size_t>(kVec);
    const uint8_t* staged_group_base = local_slot_base + static_cast<size_t>(hints.group_base_units[g]) * kDataUnitBytes;
    const size_t staged_tok_elem_off = tok_in_split * elems_per_token + tile_vec_base * static_cast<size_t>(kVec);
    const uint32_t entry_off = sp.src_entry_off();

    if constexpr (kEnableSingleSrcTmaG2S) {
      if (num_srcs == 1u) {
        const ReduceSrcEntry entry0 = d_entries[entry_off];
        const auto* staged0_ptr =
            reinterpret_cast<const OutT*>(staged_group_base) + static_cast<size_t>(entry0.staging_tok_off) * elems_per_token + staged_tok_elem_off;
        const uint32_t copy_bytes = static_cast<uint32_t>(valid_vecs * kOutVecBytes);
        auto* smem_stage_out = reinterpret_cast<OutT*>(smem->stage_buf[warp_id][stage]);
        if (is_leader) {
          if (s2g_in_flight >= 2) {
            cp_async_bulk_wait_group_read_1();
          }
          mbarrier_arrive_expect_tx(&smem->mbar[warp_id][stage], copy_bytes);
          cp_async_bulk_g2s_evict_first(smem_stage_out, staged0_ptr, copy_bytes, &smem->mbar[warp_id][stage]);
          mbarrier_wait_parity(&smem->mbar[warp_id][stage], parity[stage]);
          fence_proxy_async_shared_cta();
          cp_reduce_async_bulk_add_typed(out_tile_ptr, smem_stage_out, copy_bytes);
          cp_async_bulk_commit_group();
        }
        __syncwarp();
        parity[stage] ^= 1u;
        stage ^= 1;
        if (s2g_in_flight < 2) {
          ++s2g_in_flight;
        }
        continue;
      }
    }

    AccT acc[kUnroll][kVec];
    if (full_tile) {
      AlignedVec<OutT, kVec> old_vec[kUnroll];
      if constexpr (!kUseBulkAtomicAdd) {
        if (acc_reduce) {
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
            old_vec[u].load(out_tile_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
          }
        }
      }

      AlignedVec<CommT, kVec> first_src_vec[kUnroll];
      if (num_srcs > 0) {
        const ReduceSrcEntry entry0 = d_entries[entry_off];
        const auto* staged0_ptr =
            reinterpret_cast<const CommT*>(staged_group_base) + static_cast<size_t>(entry0.staging_tok_off) * elems_per_token + staged_tok_elem_off;
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          first_src_vec[u].load_cs(staged0_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
        }
      }

      if constexpr (!kUseBulkAtomicAdd) {
        if (acc_reduce) {
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
              acc[u][v] = symm_cast_scalar<AccT>(old_vec[u].data.elems[v]);
            }
          }
        } else {
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
              acc[u][v] = AccT(0);
            }
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            acc[u][v] = AccT(0);
          }
        }
      }

      if (num_srcs > 0) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            acc[u][v] += symm_cast_scalar<AccT>(first_src_vec[u].data.elems[v]);
          }
        }
      }

      for (uint32_t k = 1; k < num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[entry_off + k];
        const auto* staged_base_ptr =
            reinterpret_cast<const CommT*>(staged_group_base) + static_cast<size_t>(entry.staging_tok_off) * elems_per_token + staged_tok_elem_off;
        AlignedVec<CommT, kVec> src_vec[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          src_vec[u].load_cs(staged_base_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            acc[u][v] += symm_cast_scalar<AccT>(src_vec[u].data.elems[v]);
          }
        }
      }

      if constexpr (!kUseBulkAtomicAdd) {
        if (is_avg) {
          const uint32_t cnt = (acc_reduce ? 1u : 0u) + num_srcs;
          if (cnt > 1u) {
            const AccT denom = static_cast<AccT>(cnt);
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
              for (int v = 0; v < kVec; ++v) {
                acc[u][v] /= denom;
              }
            }
          }
        }
      }

      if (s2g_in_flight >= 2) {
        if (is_leader) {
          cp_async_bulk_wait_group_read_1();
        }
        __syncwarp();
      }
      auto* smem_stage_out = reinterpret_cast<OutT*>(smem->stage_buf[warp_id][stage]);
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        AlignedVec<OutT, kVec> res_vec;
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
          res_vec.data.elems[v] = symm_cast_scalar<OutT>(acc[u][v]);
        }
        res_vec.store(smem_stage_out + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
      }
      __syncwarp();
      if (is_leader) {
        fence_proxy_async_shared_cta();
        constexpr uint32_t kFullTileBytes = static_cast<uint32_t>(kWarpTileVecs * kOutVecBytes);
        if constexpr (kUseBulkAtomicAdd) {
          cp_reduce_async_bulk_add_typed(out_tile_ptr, smem_stage_out, kFullTileBytes);
        } else {
          cp_async_bulk_s2g(out_tile_ptr, smem_stage_out, kFullTileBytes);
        }
        cp_async_bulk_commit_group();
      }
      __syncwarp();
      stage ^= 1;
      if (s2g_in_flight < 2) {
        ++s2g_in_flight;
      }
    } else {
      if constexpr (!kUseBulkAtomicAdd) {
        if (acc_reduce) {
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
            const size_t vec_in_tile = static_cast<size_t>(u * kWarpSize + lane_id);
            if (vec_in_tile < valid_vecs) {
              AlignedVec<OutT, kVec> old_vec;
              old_vec.load(out_tile_ptr + vec_in_tile * static_cast<size_t>(kVec));
#pragma unroll
              for (int v = 0; v < kVec; ++v) {
                acc[u][v] = symm_cast_scalar<AccT>(old_vec.data.elems[v]);
              }
            }
          }
        } else {
#pragma unroll
          for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
              acc[u][v] = AccT(0);
            }
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            acc[u][v] = AccT(0);
          }
        }
      }

      for (uint32_t k = 0; k < num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[entry_off + k];
        const auto* staged_base_ptr =
            reinterpret_cast<const CommT*>(staged_group_base) + static_cast<size_t>(entry.staging_tok_off) * elems_per_token + staged_tok_elem_off;
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const size_t vec_in_tile = static_cast<size_t>(u * kWarpSize + lane_id);
          if (vec_in_tile < valid_vecs) {
            AlignedVec<CommT, kVec> src_vec;
            src_vec.load_cs(staged_base_ptr + vec_in_tile * static_cast<size_t>(kVec));
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
              acc[u][v] += symm_cast_scalar<AccT>(src_vec.data.elems[v]);
            }
          }
        }
      }

      if constexpr (!kUseBulkAtomicAdd) {
        if (is_avg) {
          const uint32_t cnt = (acc_reduce ? 1u : 0u) + num_srcs;
          if (cnt > 1u) {
            const AccT denom = static_cast<AccT>(cnt);
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
              for (int v = 0; v < kVec; ++v) {
                acc[u][v] /= denom;
              }
            }
          }
        }
      }

      if (s2g_in_flight >= 2) {
        if (is_leader) {
          cp_async_bulk_wait_group_read_1();
        }
        __syncwarp();
      }
      auto* smem_stage_out = reinterpret_cast<OutT*>(smem->stage_buf[warp_id][stage]);
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const size_t vec_in_tile = static_cast<size_t>(u * kWarpSize + lane_id);
        if (vec_in_tile < valid_vecs) {
          AlignedVec<OutT, kVec> res_vec;
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_vec.data.elems[v] = symm_cast_scalar<OutT>(acc[u][v]);
          }
          res_vec.store(smem_stage_out + vec_in_tile * static_cast<size_t>(kVec));
        }
      }
      __syncwarp();
      if (is_leader) {
        fence_proxy_async_shared_cta();
        const uint32_t tail_bytes = static_cast<uint32_t>(valid_vecs * kOutVecBytes);
        if constexpr (kUseBulkAtomicAdd) {
          cp_reduce_async_bulk_add_typed(out_tile_ptr, smem_stage_out, tail_bytes);
        } else {
          cp_async_bulk_s2g(out_tile_ptr, smem_stage_out, tail_bytes);
        }
        cp_async_bulk_commit_group();
      }
      __syncwarp();
      stage ^= 1;
      if (s2g_in_flight < 2) {
        ++s2g_in_flight;
      }
    }
  }

  if (is_leader && s2g_in_flight > 0) {
    cp_async_bulk_wait_group_0();
  }
  __syncwarp();

  if constexpr (kEnableSingleSrcTmaG2S) {
    if (is_leader) {
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        mbarrier_inval(&smem->mbar[warp_id][st]);
      }
    }
    __syncwarp();
  }

  reduce_epilogue_publish_release(peer_ws_addrs, reduce_cta_done_counter, buf_idx, slot_idx, self_rank, world_size, epoch);
}

template <typename OutT, typename CommT, typename LseT, bool kWaitPerChunk, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads, 1) void reduce_owner_lse_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    const SymmWorkspace* __restrict__ local_ws,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    uint32_t* __restrict__ reduce_cta_done_counter,
    const __grid_constant__ ReduceOutputPtrs output_ptrs,
    const __grid_constant__ ReduceOwnerGroupHints hints,
    LseT* __restrict__ output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t num_heads,
    size_t head_dim,
    uint32_t macro_chunk_tokens,
    bool acc_reduce,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms) {
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  using AccT = ReduceAccType<OutT, CommT>;
  using LseMathT = ReduceLseMathType<AccT, LseT>;
  constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
  constexpr int kItemsPerLane = 4;
  constexpr size_t kColsPerPass = static_cast<size_t>(kWarpSize * kItemsPerLane);
  using SmemT = ReduceOwnerLseSmem<OutT, kWarpsPerBlock, kColsPerPass, kWaitPerChunk>;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto* smem = reinterpret_cast<SmemT*>(smem_raw);

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
  const bool is_leader = elect_one_sync();

  if constexpr (kWaitPerChunk) {
#pragma unroll
    for (size_t w = static_cast<size_t>(lane_id); w < kReduceChunkBitsetWords; w += static_cast<size_t>(kWarpSize)) {
      smem->warp_chunk_ready_bits[warp_id][w] = 0u;
    }
    __syncwarp();
  } else {
    (void)local_ws;
    (void)macro_chunk_tokens;
    (void)timeout_ms;
  }

  const size_t total_token_heads = out_num_tokens * num_heads;
  const size_t num_cta_tiles = ceil_div(total_token_heads, static_cast<size_t>(kWarpsPerBlock));
  const size_t elems_per_token = num_heads * head_dim;

  bool has_cached_split = false;
  ReduceSplitDesc cached_sp{};
  size_t ready_tok_begin = 0;
  size_t ready_tok_span = 0;
  int stage = 0;
  int s2g_in_flight = 0;

  for (size_t cta_tile = static_cast<size_t>(blockIdx.x); cta_tile < num_cta_tiles; cta_tile += static_cast<size_t>(gridDim.x)) {
    const size_t th_idx = cta_tile * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
    if (th_idx >= total_token_heads) {
      continue;
    }

    const size_t sched_tok_sz = th_idx / num_heads;
    const size_t h = th_idx % num_heads;
    const uint32_t sched_tok = static_cast<uint32_t>(sched_tok_sz);

    if (!has_cached_split || sched_tok < cached_sp.sched_token_off || (sched_tok - cached_sp.sched_token_off) >= cached_sp.num_tokens) {
      const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, sched_tok);
      cached_sp = d_splits[split_idx];
      has_cached_split = true;
      ready_tok_begin = 0;
      ready_tok_span = 0;
    }
    const ReduceSplitDesc sp = cached_sp;
    SYMM_DEVICE_ASSERT(
        sched_tok >= sp.sched_token_off && (sched_tok - sp.sched_token_off) < sp.num_tokens,
        "sched_tok=%u outside ReduceSplitDesc [%u, %u)",
        sched_tok,
        sp.sched_token_off,
        sp.sched_token_off + sp.num_tokens);

    const uint32_t num_srcs = sp.num_srcs();
    if (acc_reduce && num_srcs == 0) {
      continue;
    }

    const size_t tok_in_split = static_cast<size_t>(sched_tok - sp.sched_token_off);
    if constexpr (kWaitPerChunk) {
      if (num_srcs > 0 && (tok_in_split < ready_tok_begin || (tok_in_split - ready_tok_begin) >= ready_tok_span)) {
        ensure_split_token_chunks_ready(
            sp,
            tok_in_split,
            d_entries,
            macro_chunk_tokens,
            local_ws,
            buf_idx,
            slot_idx,
            self_rank,
            epoch,
            timeout_ms,
            smem->warp_chunk_ready_bits[warp_id],
            lane_id,
            ready_tok_begin,
            ready_tok_span);
      }
    }

    const size_t out_tok_sz = static_cast<size_t>(sp.out_token_off) + tok_in_split;
    const size_t out_lse_idx = out_tok_sz * num_heads + h;
    LseMathT init_out_lse = -std::numeric_limits<LseMathT>::infinity();
    if (acc_reduce && lane_id == 0) {
      init_out_lse = static_cast<LseMathT>(output_lse_ptr[out_lse_idx]);
    }

    const size_t out_head_elem_base = out_tok_sz * elems_per_token + h * head_dim;
    const size_t staged_head_elem_base = tok_in_split * elems_per_token + h * head_dim;
    const size_t staged_lse_elem_off = tok_in_split * num_heads + h;
    const uint32_t entry_off = sp.src_entry_off();

    for (size_t d_base = 0; d_base < head_dim; d_base += kColsPerPass) {
      LseMathT out_lse = init_out_lse;
      AccT out_reg[kMaxDataGroups][kItemsPerLane];

#pragma unroll
      for (int g = 0; g < kMaxDataGroups; ++g) {
#pragma unroll
        for (int i = 0; i < kItemsPerLane; ++i) {
          out_reg[g][i] = AccT(0);
        }
      }

      if (acc_reduce) {
        for (int g = 0; g < num_groups; ++g) {
          const auto* out_g_ptr = static_cast<const OutT*>(output_ptrs.ptr[g]) + out_head_elem_base;
#pragma unroll
          for (int i = 0; i < kItemsPerLane; ++i) {
            const size_t d = d_base + static_cast<size_t>(i * kWarpSize + lane_id);
            if (d < head_dim) {
              out_reg[g][i] = symm_cast_scalar<AccT>(out_g_ptr[d]);
            }
          }
        }
      }

      for (uint32_t k = 0; k < num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[entry_off + k];
        LseMathT out_w_lane0 = LseMathT(0);
        LseMathT inp_w_lane0 = LseMathT(0);

        if (lane_id == 0) {
          const auto* staged_lse_ptr = reinterpret_cast<const LseT*>(local_slot_base + entry.lse_byte_offset());
          const LseMathT inp_lse = static_cast<LseMathT>(staged_lse_ptr[staged_lse_elem_off]);
          const LseMathT min_lse = lse_math_min(inp_lse, out_lse);
          const LseMathT max_lse = lse_math_max(inp_lse, out_lse);
          const LseMathT reduced_lse = max_lse + lse_math_log1p(lse_safe_sub_exp(min_lse, max_lse));
          out_w_lane0 = lse_safe_sub_exp(out_lse, reduced_lse);
          inp_w_lane0 = lse_safe_sub_exp(inp_lse, reduced_lse);
          out_lse = reduced_lse;
        }

        const LseMathT out_w = warp_bcast_lane0(out_w_lane0);
        const LseMathT inp_w = warp_bcast_lane0(inp_w_lane0);
        const AccT out_w_acc = static_cast<AccT>(out_w);
        const AccT inp_w_acc = static_cast<AccT>(inp_w);
        const bool zero_out_w = (out_w_acc == AccT(0));
        const bool zero_inp_w = (inp_w_acc == AccT(0));

        for (int g = 0; g < num_groups; ++g) {
          const auto* staged_g_ptr = reinterpret_cast<const CommT*>(local_slot_base + static_cast<size_t>(hints.group_base_units[g]) * kDataUnitBytes) +
              static_cast<size_t>(entry.staging_tok_off) * elems_per_token + staged_head_elem_base;
#pragma unroll
          for (int i = 0; i < kItemsPerLane; ++i) {
            const size_t d = d_base + static_cast<size_t>(i * kWarpSize + lane_id);
            if (d < head_dim) {
              const AccT safe_out = zero_out_w ? AccT(0) : out_reg[g][i];
              const AccT safe_inp = zero_inp_w ? AccT(0) : symm_cast_scalar<AccT>(staged_g_ptr[d]);
              out_reg[g][i] = reduce_fma_rn(out_w_acc, safe_out, reduce_mul_rn(inp_w_acc, safe_inp));
            }
          }
        }
      }

      const size_t rem_cols = head_dim - d_base;
      const size_t pass_elems = rem_cols < kColsPerPass ? rem_cols : kColsPerPass;
      const size_t pass_bytes = pass_elems * sizeof(OutT);

      for (int g = 0; g < num_groups; ++g) {
        auto* out_pass_ptr = static_cast<OutT*>(output_ptrs.ptr[g]) + out_head_elem_base + d_base;
        const bool can_tma_s2g = (((reinterpret_cast<uintptr_t>(out_pass_ptr) | pass_bytes) & 0xFu) == 0u);
        if (can_tma_s2g) {
          if (s2g_in_flight >= 2) {
            if (is_leader) {
              cp_async_bulk_wait_group_read_1();
            }
            __syncwarp();
          }
          OutT* smem_stage = smem->stage_buf[warp_id][stage];
#pragma unroll
          for (int i = 0; i < kItemsPerLane; ++i) {
            const size_t col = static_cast<size_t>(i * kWarpSize + lane_id);
            if (col < pass_elems) {
              smem_stage[col] = symm_cast_scalar<OutT>(out_reg[g][i]);
            }
          }
          __syncwarp();
          if (is_leader) {
            fence_proxy_async_shared_cta();
            cp_async_bulk_s2g(out_pass_ptr, smem_stage, static_cast<uint32_t>(pass_bytes));
            cp_async_bulk_commit_group();
          }
          __syncwarp();
          stage ^= 1;
          if (s2g_in_flight < 2) {
            ++s2g_in_flight;
          }
        } else {
#pragma unroll
          for (int i = 0; i < kItemsPerLane; ++i) {
            const size_t col = static_cast<size_t>(i * kWarpSize + lane_id);
            if (col < pass_elems) {
              out_pass_ptr[col] = symm_cast_scalar<OutT>(out_reg[g][i]);
            }
          }
        }
      }

      if (d_base == 0 && lane_id == 0) {
        output_lse_ptr[out_lse_idx] = static_cast<LseT>(out_lse);
      }
    }
  }

  if (is_leader && s2g_in_flight > 0) {
    cp_async_bulk_wait_group_0();
  }
  __syncwarp();

  reduce_epilogue_publish_release(peer_ws_addrs, reduce_cta_done_counter, buf_idx, slot_idx, self_rank, world_size, epoch);
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
