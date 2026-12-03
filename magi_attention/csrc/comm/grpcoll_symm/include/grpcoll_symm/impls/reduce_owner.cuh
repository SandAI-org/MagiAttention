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
#include <limits>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

namespace magi_attn_comm::grpcoll_symm {

enum class SymmReduceOp : uint8_t {
  kSum = 0,
  kAvg = 1,
  kLse = 2,
};

constexpr int kReduceOwnerThreads = 256;
constexpr int kReduceOwnerWarpsPerBlock = kReduceOwnerThreads / kWarpSize;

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

template <typename OutT, typename CommT, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads) void reduce_owner_sum_avg_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    ReduceOutputPtrs output_ptrs,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    bool is_avg,
    bool acc_reduce) {
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  using AccT = ReduceAccType<OutT, CommT>;
  constexpr size_t kMinElemBytes = sizeof(OutT) < sizeof(CommT) ? sizeof(OutT) : sizeof(CommT);
  constexpr int kVec = static_cast<int>(kDataUnitBytes / kMinElemBytes);
  constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;

  const size_t vecs_per_token = elems_per_token / static_cast<size_t>(kVec);
  const size_t tiles_per_token = ceil_div(vecs_per_token, static_cast<size_t>(kWarpSize));
  const size_t group_tiles_per_token = static_cast<size_t>(num_groups) * tiles_per_token;
  const size_t total_tiles = out_num_tokens * group_tiles_per_token;

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
  const size_t global_warp_id = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
  const size_t total_warps = static_cast<size_t>(gridDim.x) * static_cast<size_t>(kWarpsPerBlock);

  for (size_t tile_idx = global_warp_id; tile_idx < total_tiles; tile_idx += total_warps) {
    const size_t out_tok_sz = tile_idx / group_tiles_per_token;
    const size_t rem = tile_idx % group_tiles_per_token;
    const int g = static_cast<int>(rem / tiles_per_token);
    const size_t tile_in_tok = rem % tiles_per_token;

    const uint32_t out_tok = static_cast<uint32_t>(out_tok_sz);
    const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, out_tok);
    const ReduceSplitDesc sp = d_splits[split_idx];
    SYMM_DEVICE_ASSERT(
        out_tok >= sp.out_token_off && (out_tok - sp.out_token_off) < sp.num_tokens,
        "out_tok=%u outside ReduceSplitDesc [%u, %u)",
        out_tok,
        sp.out_token_off,
        sp.out_token_off + sp.num_tokens);

    if (acc_reduce && sp.num_srcs == 0) {
      continue;
    }

    const size_t vec_idx = tile_in_tok * static_cast<size_t>(kWarpSize) + static_cast<size_t>(lane_id);
    if (vec_idx >= vecs_per_token) {
      continue;
    }

    const size_t elem_off = vec_idx * static_cast<size_t>(kVec);
    auto* out_group_ptr = static_cast<OutT*>(output_ptrs.ptr[g]);
    OutT* out_vec_ptr = out_group_ptr + out_tok_sz * elems_per_token + elem_off;

    AccT acc[kVec];
    if (acc_reduce) {
      AlignedVec<OutT, kVec> old_vec;
      old_vec.load(out_vec_ptr);
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        acc[v] = symm_cast_scalar<AccT>(old_vec.data.elems[v]);
      }
    } else {
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        acc[v] = AccT(0);
      }
    }

    const size_t tok_in_split = static_cast<size_t>(out_tok - sp.out_token_off);
    for (uint32_t k = 0; k < sp.num_srcs; ++k) {
      const ReduceSrcEntry entry = d_entries[sp.src_entry_off + k];
      const auto* staged_group_ptr = reinterpret_cast<const CommT*>(local_slot_base + entry.group_byte_offset(g));
      AlignedVec<CommT, kVec> src_vec;
      src_vec.load(staged_group_ptr + tok_in_split * elems_per_token + elem_off);
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        acc[v] += symm_cast_scalar<AccT>(src_vec.data.elems[v]);
      }
    }

    if (is_avg) {
      const uint32_t cnt = (acc_reduce ? 1u : 0u) + sp.num_srcs;
      if (cnt > 1u) {
        const AccT denom = static_cast<AccT>(cnt);
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
          acc[v] /= denom;
        }
      }
    }

    AlignedVec<OutT, kVec> res_vec;
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      res_vec.data.elems[v] = symm_cast_scalar<OutT>(acc[v]);
    }
    res_vec.store(out_vec_ptr);
  }
}

template <typename OutT, typename CommT, typename LseT, int kBlockThreads = kReduceOwnerThreads>
__global__ __launch_bounds__(kBlockThreads) void reduce_owner_lse_kernel(
    const ReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const ReduceSrcEntry* __restrict__ d_entries,
    const uint8_t* __restrict__ local_slot_base,
    ReduceOutputPtrs output_ptrs,
    LseT* __restrict__ output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t num_heads,
    size_t head_dim,
    bool acc_reduce) {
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
  const size_t global_warp_id = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
  const size_t total_warps = static_cast<size_t>(gridDim.x) * static_cast<size_t>(kWarpsPerBlock);

  const size_t total_token_heads = out_num_tokens * num_heads;
  const size_t elems_per_token = num_heads * head_dim;

  for (size_t th_idx = global_warp_id; th_idx < total_token_heads; th_idx += total_warps) {
    const size_t out_tok_sz = th_idx / num_heads;
    const size_t h = th_idx % num_heads;
    const uint32_t out_tok = static_cast<uint32_t>(out_tok_sz);

    const size_t split_idx = find_reduce_split_idx(d_splits, num_splits, out_tok);
    const ReduceSplitDesc sp = d_splits[split_idx];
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
        const bool zero_out_w = (out_w == LseMathT(0));
        const bool zero_inp_w = (inp_w == LseMathT(0));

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
