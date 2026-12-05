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

template <typename T>
__device__ __forceinline__ T warp_bcast_lane0(T val) {
  return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ size_t find_reduce_split_idx(const ReduceSplitDesc* __restrict__ splits, size_t num_splits, uint32_t out_tok) {
  size_t lo = 0;
  size_t hi = num_splits;
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (splits[mid].out_token_off <= out_tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Bijection on [0, num_cta_tiles) that visits peer chunks in reverse-rotated arrival order
// (self_rank - 1, self_rank - 2, ..., self_rank + 1) matching senders' +1 rotated order.
__device__ __forceinline__ size_t map_arrival_order_cta_tile(size_t cta_step, size_t num_cta_tiles, int self_rank, int world_size) {
  if (world_size <= 1 || num_cta_tiles <= 1) {
    return cta_step;
  }
  const size_t denom = static_cast<size_t>(world_size - 1);
  size_t pivot = (num_cta_tiles * static_cast<size_t>(self_rank)) / denom;
  if (pivot > num_cta_tiles) {
    pivot = num_cta_tiles;
  }
  return (pivot + num_cta_tiles - 1 - cta_step) % num_cta_tiles;
}

// Per-warp cached system-scope acquire poll on local_ws->data_ready_epoch[buf_idx][slot_idx][src_rank].
// Coalesces uniform ld.acquire.sys.global.u64 across all 32 lanes and caches readiness in ready_mask
// so each warp polls a given src_rank at most once across the entire kernel execution.
__device__ __forceinline__ void wait_src_data_ready(
    const SymmWorkspace* __restrict__ local_ws,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint32_t src_rank,
    uint64_t epoch,
    uint64_t timeout_ms,
    uint32_t& ready_mask,
    int lane_id) {
  const uint32_t bit = (1u << src_rank);
  if ((ready_mask & bit) != 0u) {
    return;
  }
  SYMM_DEVICE_ASSERT(local_ws != nullptr && src_rank < static_cast<uint32_t>(kMaxLsaRanks), "Invalid local_ws or src_rank=%u", src_rank);
  const uint64_t* addr = local_ws->data_ready_epoch_ptr(buf_idx, slot_idx, static_cast<int>(src_rank));
  const uint64_t start_ns = (timeout_ms > 0) ? globaltimer_ns() : 0ULL;
  const uint64_t timeout_ns = timeout_ms * 1000000ULL;

  while (true) {
    const uint64_t observed = ld_acquire_sys_u64(addr);
    const bool ready = (observed >= epoch);
    if (__all_sync(0xffffffffu, ready)) {
      break;
    }
    if (timeout_ms > 0) {
      const uint64_t elapsed_ns = globaltimer_ns() - start_ns;
      if (__any_sync(0xffffffffu, elapsed_ns > timeout_ns)) {
        if (lane_id == 0) {
          printf(
              "[grpcoll_symm watchdog timeout] rank=%d buf_idx=%d slot_idx=%d phase=reduce_owner_data_ready "
              "peer_rank=%u target_epoch=%llu observed=%llu timeout_ms=%llu\n",
              self_rank,
              buf_idx,
              slot_idx,
              src_rank,
              static_cast<unsigned long long>(epoch),
              static_cast<unsigned long long>(observed),
              static_cast<unsigned long long>(timeout_ms));
        }
        __syncwarp();
        trap();
      }
    }
    nanosleep_u32(64u);
  }
  ready_mask |= bit;
}

template <typename OutT, typename CommT, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads) void reduce_owner_sum_avg_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    const SymmWorkspace* __restrict__ local_ws,
    const __grid_constant__ ReduceOutputPtrs output_ptrs,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    bool is_avg,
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
  constexpr int kVec = reduce_owner_vec_elems<OutT, CommT>();
  constexpr int kUnroll = reduce_owner_unroll<OutT, CommT>();
  constexpr size_t kWarpTileVecs = reduce_owner_warp_tile_vecs<OutT, CommT>();
  constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;

  const size_t vecs_per_token = elems_per_token / static_cast<size_t>(kVec);
  const size_t tiles_per_token = ceil_div(vecs_per_token, kWarpTileVecs);
  const size_t group_tiles_per_token = static_cast<size_t>(num_groups) * tiles_per_token;
  const size_t total_tiles = out_num_tokens * group_tiles_per_token;
  const size_t num_cta_tiles = ceil_div(total_tiles, static_cast<size_t>(kWarpsPerBlock));
  const bool use_u32_div = (total_tiles <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  const uint32_t group_tiles_u32 = static_cast<uint32_t>(group_tiles_per_token);
  const uint32_t tiles_per_tok_u32 = static_cast<uint32_t>(tiles_per_token);

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;

  uint32_t ready_mask = 0u;
  bool has_cached_split = false;
  ReduceSplitDesc cached_sp{};

  for (size_t cta_step = static_cast<size_t>(blockIdx.x); cta_step < num_cta_tiles; cta_step += static_cast<size_t>(gridDim.x)) {
    const size_t cta_tile = map_arrival_order_cta_tile(cta_step, num_cta_tiles, self_rank, world_size);
    const size_t tile_idx = cta_tile * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
    if (tile_idx >= total_tiles) {
      continue;
    }

    size_t out_tok_sz = 0;
    int g = 0;
    size_t tile_in_tok = 0;
    if (use_u32_div) {
      const uint32_t t32 = static_cast<uint32_t>(tile_idx);
      const uint32_t tok32 = t32 / group_tiles_u32;
      const uint32_t rem32 = t32 - tok32 * group_tiles_u32;
      out_tok_sz = static_cast<size_t>(tok32);
      if (num_groups == 1) {
        g = 0;
        tile_in_tok = static_cast<size_t>(rem32);
      } else {
        const uint32_t g32 = rem32 / tiles_per_tok_u32;
        g = static_cast<int>(g32);
        tile_in_tok = static_cast<size_t>(rem32 - g32 * tiles_per_tok_u32);
      }
    } else {
      out_tok_sz = tile_idx / group_tiles_per_token;
      const size_t rem = tile_idx % group_tiles_per_token;
      g = static_cast<int>(rem / tiles_per_token);
      tile_in_tok = rem % tiles_per_token;
    }

    const uint32_t out_tok = static_cast<uint32_t>(out_tok_sz);
    if (!has_cached_split || out_tok < cached_sp.out_token_off || (out_tok - cached_sp.out_token_off) >= cached_sp.num_tokens) {
      const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, out_tok);
      cached_sp = d_splits[split_idx];
      has_cached_split = true;
      for (uint32_t k = 0; k < cached_sp.num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[cached_sp.src_entry_off + k];
        wait_src_data_ready(local_ws, buf_idx, slot_idx, self_rank, entry.src_rank, epoch, timeout_ms, ready_mask, lane_id);
      }
    }
    const ReduceSplitDesc sp = cached_sp;
    SYMM_DEVICE_ASSERT(
        out_tok >= sp.out_token_off && (out_tok - sp.out_token_off) < sp.num_tokens,
        "out_tok=%u outside ReduceSplitDesc [%u, %u)",
        out_tok,
        sp.out_token_off,
        sp.out_token_off + sp.num_tokens);

    if (acc_reduce && sp.num_srcs == 0) {
      continue;
    }

    const size_t tile_vec_base = tile_in_tok * kWarpTileVecs;
    if (tile_vec_base >= vecs_per_token) {
      continue;
    }
    const size_t rem_vecs = vecs_per_token - tile_vec_base;
    const size_t valid_vecs = rem_vecs < kWarpTileVecs ? rem_vecs : kWarpTileVecs;
    const bool full_tile = (valid_vecs == kWarpTileVecs);

    auto* out_group_ptr = static_cast<OutT*>(output_ptrs.ptr[g]);
    OutT* out_tile_ptr = out_group_ptr + out_tok_sz * elems_per_token + tile_vec_base * static_cast<size_t>(kVec);
    const size_t tok_in_split = static_cast<size_t>(out_tok - sp.out_token_off);
    const size_t staged_tok_elem_off = tok_in_split * elems_per_token + tile_vec_base * static_cast<size_t>(kVec);

    AccT acc[kUnroll][kVec];
    if (full_tile) {
      AlignedVec<OutT, kVec> old_vec[kUnroll];
      if (acc_reduce) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          old_vec[u].load(out_tile_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
        }
      }

      AlignedVec<CommT, kVec> first_src_vec[kUnroll];
      if (sp.num_srcs > 0) {
        const ReduceSrcEntry entry0 = d_entries[sp.src_entry_off];
        const auto* staged0_ptr = reinterpret_cast<const CommT*>(local_slot_base + entry0.group_byte_offset(g)) + staged_tok_elem_off;
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          first_src_vec[u].load_cs(staged0_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
        }
      }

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

      if (sp.num_srcs > 0) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            acc[u][v] += symm_cast_scalar<AccT>(first_src_vec[u].data.elems[v]);
          }
        }
      }

      for (uint32_t k = 1; k < sp.num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[sp.src_entry_off + k];
        const auto* staged_base_ptr = reinterpret_cast<const CommT*>(local_slot_base + entry.group_byte_offset(g)) + staged_tok_elem_off;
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

      if (is_avg) {
        const uint32_t cnt = (acc_reduce ? 1u : 0u) + sp.num_srcs;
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

#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        AlignedVec<OutT, kVec> res_vec;
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
          res_vec.data.elems[v] = symm_cast_scalar<OutT>(acc[u][v]);
        }
        res_vec.store(out_tile_ptr + static_cast<size_t>(u * kWarpSize + lane_id) * static_cast<size_t>(kVec));
      }
    } else {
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

      for (uint32_t k = 0; k < sp.num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[sp.src_entry_off + k];
        const auto* staged_base_ptr = reinterpret_cast<const CommT*>(local_slot_base + entry.group_byte_offset(g)) + staged_tok_elem_off;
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

      if (is_avg) {
        const uint32_t cnt = (acc_reduce ? 1u : 0u) + sp.num_srcs;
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

#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const size_t vec_in_tile = static_cast<size_t>(u * kWarpSize + lane_id);
        if (vec_in_tile < valid_vecs) {
          AlignedVec<OutT, kVec> res_vec;
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_vec.data.elems[v] = symm_cast_scalar<OutT>(acc[u][v]);
          }
          res_vec.store(out_tile_ptr + vec_in_tile * static_cast<size_t>(kVec));
        }
      }
    }
  }
}

template <typename OutT, typename CommT, typename LseT, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads) void reduce_owner_lse_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    const SymmWorkspace* __restrict__ local_ws,
    const __grid_constant__ ReduceOutputPtrs output_ptrs,
    LseT* __restrict__ output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t num_heads,
    size_t head_dim,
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

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;

  const size_t total_token_heads = out_num_tokens * num_heads;
  const size_t num_cta_tiles = ceil_div(total_token_heads, static_cast<size_t>(kWarpsPerBlock));
  const size_t elems_per_token = num_heads * head_dim;

  uint32_t ready_mask = 0u;
  bool has_cached_split = false;
  ReduceSplitDesc cached_sp{};

  for (size_t cta_step = static_cast<size_t>(blockIdx.x); cta_step < num_cta_tiles; cta_step += static_cast<size_t>(gridDim.x)) {
    const size_t cta_tile = map_arrival_order_cta_tile(cta_step, num_cta_tiles, self_rank, world_size);
    const size_t th_idx = cta_tile * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
    if (th_idx >= total_token_heads) {
      continue;
    }

    const size_t out_tok_sz = th_idx / num_heads;
    const size_t h = th_idx % num_heads;
    const uint32_t out_tok = static_cast<uint32_t>(out_tok_sz);

    if (!has_cached_split || out_tok < cached_sp.out_token_off || (out_tok - cached_sp.out_token_off) >= cached_sp.num_tokens) {
      const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, out_tok);
      cached_sp = d_splits[split_idx];
      has_cached_split = true;
      for (uint32_t k = 0; k < cached_sp.num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[cached_sp.src_entry_off + k];
        wait_src_data_ready(local_ws, buf_idx, slot_idx, self_rank, entry.src_rank, epoch, timeout_ms, ready_mask, lane_id);
      }
    }
    const ReduceSplitDesc sp = cached_sp;
    SYMM_DEVICE_ASSERT(
        out_tok >= sp.out_token_off && (out_tok - sp.out_token_off) < sp.num_tokens,
        "out_tok=%u outside ReduceSplitDesc [%u, %u)",
        out_tok,
        sp.out_token_off,
        sp.out_token_off + sp.num_tokens);

    if (acc_reduce && sp.num_srcs == 0) {
      continue;
    }

    const size_t out_lse_idx = out_tok_sz * num_heads + h;
    LseMathT init_out_lse = -std::numeric_limits<LseMathT>::infinity();
    if (acc_reduce && lane_id == 0) {
      init_out_lse = static_cast<LseMathT>(output_lse_ptr[out_lse_idx]);
    }

    const size_t tok_in_split = static_cast<size_t>(out_tok - sp.out_token_off);
    const size_t out_head_elem_base = out_tok_sz * elems_per_token + h * head_dim;
    const size_t staged_head_elem_base = tok_in_split * elems_per_token + h * head_dim;
    const size_t staged_lse_elem_off = tok_in_split * num_heads + h;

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

      for (uint32_t k = 0; k < sp.num_srcs; ++k) {
        const ReduceSrcEntry entry = d_entries[sp.src_entry_off + k];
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
          const auto* staged_g_ptr = reinterpret_cast<const CommT*>(local_slot_base + entry.group_byte_offset(g)) + staged_head_elem_base;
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

      for (int g = 0; g < num_groups; ++g) {
        auto* out_g_ptr = static_cast<OutT*>(output_ptrs.ptr[g]) + out_head_elem_base;
#pragma unroll
        for (int i = 0; i < kItemsPerLane; ++i) {
          const size_t d = d_base + static_cast<size_t>(i * kWarpSize + lane_id);
          if (d < head_dim) {
            out_g_ptr[d] = symm_cast_scalar<OutT>(out_reg[g][i]);
          }
        }
      }

      if (d_base == 0 && lane_id == 0) {
        output_lse_ptr[out_lse_idx] = static_cast<LseT>(out_lse);
      }
    }
  }
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
