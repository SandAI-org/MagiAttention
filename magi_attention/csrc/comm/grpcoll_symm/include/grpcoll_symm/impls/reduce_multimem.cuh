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

// Single-hop NVSwitch in-fabric sum reduction kernel via SM90+ multimem.ld_reduce.global.add.
// Supports mixed plans containing multimem (num_srcs >= 2), unicast (num_srcs == 1), and
// uncovered (num_srcs == 0) output splits in a single kernel launch.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/impls/reduce_owner.cuh>
#include <grpcoll_symm/impls/send_epilogue.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

namespace magi_attn_comm::grpcoll_symm {

constexpr int kReduceMultimemThreads = 256;
constexpr int kReduceMultimemWarpsPerBlock = kReduceMultimemThreads / kWarpSize;
constexpr size_t kReduceMultimemMaxLaneVecBytes = 128;

template <typename OutT, typename CommT>
__host__ __device__ __forceinline__ constexpr int reduce_multimem_unroll() noexcept {
  constexpr int kVec = reduce_owner_vec_elems<OutT, CommT>();
  constexpr size_t kOutVecBytes = sizeof(OutT) * static_cast<size_t>(kVec);
  constexpr size_t kCommVecBytes = sizeof(CommT) * static_cast<size_t>(kVec);
  constexpr size_t kMaxVecBytes = kOutVecBytes > kCommVecBytes ? kOutVecBytes : kCommVecBytes;
  return static_cast<int>(kReduceMultimemMaxLaneVecBytes / kMaxVecBytes);
}

template <typename OutT, typename CommT>
__host__ __device__ __forceinline__ constexpr size_t reduce_multimem_warp_tile_vecs() noexcept {
  return static_cast<size_t>(kWarpSize * reduce_multimem_unroll<OutT, CommT>());
}

#ifdef __CUDACC__

__device__ __forceinline__ size_t find_multimem_split_idx(const MultimemReduceSplitDesc* __restrict__ splits, size_t num_splits, uint32_t sched_tok) {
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

template <typename CommT, int kVec>
__device__ __forceinline__ void multimem_load_reduce_vec(AlignedVec<CommT, kVec>& dst, const CommT* mc_ptr) {
  static_assert((sizeof(CommT) * static_cast<size_t>(kVec)) % kDataUnitBytes == 0, "multimem_load_reduce_vec requires 16-byte multiple width");
  constexpr int kNum16B = static_cast<int>((sizeof(CommT) * static_cast<size_t>(kVec)) / kDataUnitBytes);
  const auto* base_bytes = reinterpret_cast<const uint8_t*>(mc_ptr);

#pragma unroll
  for (int i = 0; i < kNum16B; ++i) {
    const void* addr = base_bytes + static_cast<size_t>(i) * kDataUnitBytes;
    if constexpr (std::is_same_v<CommT, __nv_bfloat16>) {
      dst.data.words[i] = multimem_ld_reduce_add_bf16x8(addr);
    } else if constexpr (std::is_same_v<CommT, __half>) {
      dst.data.words[i] = multimem_ld_reduce_add_f16x8(addr);
    } else if constexpr (std::is_same_v<CommT, float>) {
      const float4 f4 = multimem_ld_reduce_add_f32x4(addr);
      dst.data.elems[i * 4 + 0] = f4.x;
      dst.data.elems[i * 4 + 1] = f4.y;
      dst.data.elems[i * 4 + 2] = f4.z;
      dst.data.elems[i * 4 + 3] = f4.w;
    } else if constexpr (std::is_same_v<CommT, double>) {
      multimem_ld_reduce_add_f64x2(addr, dst.data.elems[i * 2 + 0], dst.data.elems[i * 2 + 1]);
    } else {
      static_assert(sizeof(CommT) == 0, "Unsupported CommT in multimem_load_reduce_vec");
    }
  }
}

template <typename OutT, typename CommT, int kBlockThreads = kReduceMultimemThreads>
__global__ __launch_bounds__(kBlockThreads, 1) void reduce_multimem_sum_kernel(
    const MultimemReduceSplitDesc* __restrict__ d_splits,
    size_t num_splits,
    const uint8_t* __restrict__ mc_slot_base,
    const uint8_t* __restrict__ local_slot_base,
    const SymmWorkspace* __restrict__ local_ws,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    uint32_t* __restrict__ reduce_cta_done_counter,
    const __grid_constant__ ReduceOutputPtrs output_ptrs,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    uint32_t mm_group_stride_units,
    uint32_t uni_group_stride_units,
    bool acc_reduce,
    uint8_t remote_wait_mask,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms) {
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  if (remote_wait_mask != 0u) {
    if (threadIdx.x < static_cast<uint32_t>(kWarpSize) && threadIdx.y == 0 && threadIdx.z == 0) {
      const uint64_t cta_timeout_ms = (blockIdx.x == 0) ? timeout_ms : 0ULL;
      wait_workspace_signal_mask<true>(local_ws, buf_idx, slot_idx, self_rank, remote_wait_mask, epoch, cta_timeout_ms, "reduce_multimem_data_ready");
    }
    __syncthreads();
  }

  using AccT = ReduceAccType<OutT, CommT>;
  constexpr int kVec = reduce_owner_vec_elems<OutT, CommT>();
  constexpr int kUnroll = reduce_multimem_unroll<OutT, CommT>();
  constexpr size_t kWarpTileVecs = reduce_multimem_warp_tile_vecs<OutT, CommT>();
  constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;

  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;

  const size_t vecs_per_token = elems_per_token / static_cast<size_t>(kVec);
  const size_t total_vecs_per_group = out_num_tokens * vecs_per_token;
  const size_t tiles_per_group = ceil_div(total_vecs_per_group, kWarpTileVecs);
  const size_t total_tiles = static_cast<size_t>(num_groups) * tiles_per_group;
  const size_t num_cta_tiles = ceil_div(total_tiles, static_cast<size_t>(kWarpsPerBlock));

  bool has_cached_split = false;
  MultimemReduceSplitDesc cached_sp{};

  for (size_t cta_tile = static_cast<size_t>(blockIdx.x); cta_tile < num_cta_tiles; cta_tile += static_cast<size_t>(gridDim.x)) {
    const size_t tile_idx = cta_tile * static_cast<size_t>(kWarpsPerBlock) + static_cast<size_t>(warp_id);
    if (tile_idx >= total_tiles) {
      continue;
    }

    const int g = (num_groups == 1) ? 0 : static_cast<int>(tile_idx / tiles_per_group);
    const size_t tile_in_group = (num_groups == 1) ? tile_idx : (tile_idx - static_cast<size_t>(g) * tiles_per_group);
    const size_t tile_vec_start = tile_in_group * kWarpTileVecs;
    if (tile_vec_start >= total_vecs_per_group) {
      continue;
    }

    const uint32_t start_sched_tok = static_cast<uint32_t>(tile_vec_start / vecs_per_token);
    if (!has_cached_split || start_sched_tok < cached_sp.sched_token_off || (start_sched_tok - cached_sp.sched_token_off) >= cached_sp.num_tokens) {
      const size_t split_idx = find_multimem_split_idx(d_splits, num_splits, start_sched_tok);
      cached_sp = d_splits[split_idx];
      has_cached_split = true;
    }

    const MultimemReduceSplitDesc sp = cached_sp;
    const size_t split_vec_begin = static_cast<size_t>(sp.sched_token_off) * vecs_per_token;
    const size_t split_vec_end = (static_cast<size_t>(sp.sched_token_off) + static_cast<size_t>(sp.num_tokens)) * vecs_per_token;
    auto* out_group_ptr = static_cast<OutT*>(output_ptrs.ptr[g]);

    if (tile_vec_start >= split_vec_begin && (tile_vec_start + kWarpTileVecs) <= split_vec_end) {
      const MultimemSplitMode sp_mode = sp.mode();
      if (acc_reduce && sp_mode == MultimemSplitMode::kZeroSource) {
        continue;
      }

      const size_t split_rel_vec = tile_vec_start - split_vec_begin;
      const size_t out_vec_base = static_cast<size_t>(sp.out_token_off) * vecs_per_token + split_rel_vec;

      AlignedVec<CommT, kVec> mm_vec[kUnroll];
      if (sp_mode == MultimemSplitMode::kMultimem) {
        const size_t group_byte_off = (static_cast<size_t>(sp.staging_off16()) + static_cast<size_t>(g) * static_cast<size_t>(mm_group_stride_units)) * kDataUnitBytes;
        const auto* mc_split_ptr = reinterpret_cast<const CommT*>(mc_slot_base + group_byte_off);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const size_t vec_off = split_rel_vec + static_cast<size_t>(u * kWarpSize + lane_id);
          multimem_load_reduce_vec<CommT, kVec>(mm_vec[u], mc_split_ptr + vec_off * static_cast<size_t>(kVec));
        }
      } else if (sp_mode == MultimemSplitMode::kUnicast) {
        const size_t group_byte_off = (static_cast<size_t>(sp.staging_off16()) + static_cast<size_t>(g) * static_cast<size_t>(uni_group_stride_units)) * kDataUnitBytes;
        const auto* uni_split_ptr = reinterpret_cast<const CommT*>(local_slot_base + group_byte_off);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const size_t vec_off = split_rel_vec + static_cast<size_t>(u * kWarpSize + lane_id);
          mm_vec[u].load_cs(uni_split_ptr + vec_off * static_cast<size_t>(kVec));
        }
      }

      AlignedVec<OutT, kVec> old_vec[kUnroll];
      if (acc_reduce) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          const size_t out_vec_idx = out_vec_base + static_cast<size_t>(u * kWarpSize + lane_id);
          old_vec[u].load(out_group_ptr + out_vec_idx * static_cast<size_t>(kVec));
        }
      }

#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        AlignedVec<OutT, kVec> res_vec;
        if (sp_mode == MultimemSplitMode::kZeroSource) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_vec.data.elems[v] = symm_cast_scalar<OutT>(AccT(0));
          }
        } else if (acc_reduce) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            const AccT sum_val = symm_cast_scalar<AccT>(old_vec[u].data.elems[v]) + symm_cast_scalar<AccT>(mm_vec[u].data.elems[v]);
            res_vec.data.elems[v] = symm_cast_scalar<OutT>(sum_val);
          }
        } else {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_vec.data.elems[v] = symm_cast_scalar<OutT>(mm_vec[u].data.elems[v]);
          }
        }
        const size_t out_vec_idx = out_vec_base + static_cast<size_t>(u * kWarpSize + lane_id);
        res_vec.store(out_group_ptr + out_vec_idx * static_cast<size_t>(kVec));
      }
    } else {
      MultimemReduceSplitDesc lane_sp = sp;
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const size_t global_vec = tile_vec_start + static_cast<size_t>(u * kWarpSize + lane_id);
        if (global_vec >= total_vecs_per_group) {
          continue;
        }
        const uint32_t sched_tok = static_cast<uint32_t>(global_vec / vecs_per_token);
        if (sched_tok < lane_sp.sched_token_off || (sched_tok - lane_sp.sched_token_off) >= lane_sp.num_tokens) {
          const size_t split_idx = find_multimem_split_idx(d_splits, num_splits, sched_tok);
          lane_sp = d_splits[split_idx];
        }

        const MultimemSplitMode lane_mode = lane_sp.mode();
        if (acc_reduce && lane_mode == MultimemSplitMode::kZeroSource) {
          continue;
        }

        const size_t lane_split_vec_begin = static_cast<size_t>(lane_sp.sched_token_off) * vecs_per_token;
        const size_t lane_rel_vec = global_vec - lane_split_vec_begin;
        const size_t out_vec_idx = static_cast<size_t>(lane_sp.out_token_off) * vecs_per_token + lane_rel_vec;

        AlignedVec<CommT, kVec> mm_v;
        if (lane_mode == MultimemSplitMode::kMultimem) {
          const size_t group_byte_off =
              (static_cast<size_t>(lane_sp.staging_off16()) + static_cast<size_t>(g) * static_cast<size_t>(mm_group_stride_units)) * kDataUnitBytes;
          const auto* mc_split_ptr = reinterpret_cast<const CommT*>(mc_slot_base + group_byte_off);
          multimem_load_reduce_vec<CommT, kVec>(mm_v, mc_split_ptr + lane_rel_vec * static_cast<size_t>(kVec));
        } else if (lane_mode == MultimemSplitMode::kUnicast) {
          const size_t group_byte_off =
              (static_cast<size_t>(lane_sp.staging_off16()) + static_cast<size_t>(g) * static_cast<size_t>(uni_group_stride_units)) * kDataUnitBytes;
          const auto* uni_split_ptr = reinterpret_cast<const CommT*>(local_slot_base + group_byte_off);
          mm_v.load_cs(uni_split_ptr + lane_rel_vec * static_cast<size_t>(kVec));
        }

        AlignedVec<OutT, kVec> res_v;
        if (lane_mode == MultimemSplitMode::kZeroSource) {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_v.data.elems[v] = symm_cast_scalar<OutT>(AccT(0));
          }
        } else if (acc_reduce) {
          AlignedVec<OutT, kVec> old_v;
          old_v.load(out_group_ptr + out_vec_idx * static_cast<size_t>(kVec));
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            const AccT sum_val = symm_cast_scalar<AccT>(old_v.data.elems[v]) + symm_cast_scalar<AccT>(mm_v.data.elems[v]);
            res_v.data.elems[v] = symm_cast_scalar<OutT>(sum_val);
          }
        } else {
#pragma unroll
          for (int v = 0; v < kVec; ++v) {
            res_v.data.elems[v] = symm_cast_scalar<OutT>(mm_v.data.elems[v]);
          }
        }
        res_v.store(out_group_ptr + out_vec_idx * static_cast<size_t>(kVec));
      }
    }
  }

  reduce_epilogue_publish_release(peer_ws_addrs, reduce_cta_done_counter, buf_idx, slot_idx, self_rank, world_size, epoch);
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
