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
#include <grpcoll_symm/impls/reduce_owner.cuh>

namespace magi_attn_comm::grpcoll_symm {

void launch_reduce_owner(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    size_t num_entries,
    const void* local_slot_base,
    const SymmWorkspace* local_ws,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    const std::array<size_t, kMaxDataGroups>& elems_per_token,
    size_t num_heads,
    size_t head_dim,
    const std::array<uint32_t, kMaxDataGroups>& group_base_units,
    uint32_t macro_chunk_tokens,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    bool wait_per_chunk,
    bool deterministic,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms,
    int max_ctas) {
  using namespace kernel_launch_detail;
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_owner requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_owner requires num_groups in [1, 3]");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  SYMM_HOST_ASSERT(d_splits != nullptr, "d_splits must not be null when num_splits > 0");
  SYMM_HOST_ASSERT(num_entries == 0 || d_entries != nullptr, "d_entries must not be null when num_entries > 0");
  SYMM_HOST_ASSERT(!wait_per_chunk || num_entries == 0 || macro_chunk_tokens > 0, "macro_chunk_tokens must be > 0 when wait_per_chunk is true");
  SYMM_HOST_ASSERT(local_slot_base != nullptr && local_ws != nullptr, "local_slot_base and local_ws must not be null");
  SYMM_HOST_ASSERT(world_size <= 1 || reduce_cta_done_counter != nullptr, "reduce_cta_done_counter must not be null when world_size > 1");

  const ReduceOutputPtrs dev_output_ptrs = make_reduce_output_ptrs(output_ptrs, num_groups, "Null output_ptr for group in launch_reduce_owner");
  const auto* slot_base_u8 = static_cast<const uint8_t*>(local_slot_base);

  const auto compute_grid_x = [&](size_t total_warps) -> uint32_t {
    const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
    return static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(max_ctas)));
  };

  dispatch_symm_dtype(output_dtype, "Unsupported output_dtype in launch_reduce_owner", [&](auto out_tag) {
    using OutT = typename decltype(out_tag)::type;
    dispatch_symm_dtype(comm_dtype, "Unsupported comm_dtype in launch_reduce_owner", [&](auto comm_tag) {
      using CommT = typename decltype(comm_tag)::type;
      ReduceOwnerGroupHints hints{};
      hints.tile_prefix[0] = 0;

      if (reduce_op == SymmReduceOp::kSum || reduce_op == SymmReduceOp::kAvg) {
        constexpr size_t kVec = static_cast<size_t>(reduce_owner_vec_elems<OutT, CommT>());
        constexpr size_t kWarpTileVecs = reduce_owner_warp_tile_vecs<OutT, CommT>();
        for (int g = 0; g < num_groups; ++g) {
          const size_t ep = elems_per_token[static_cast<size_t>(g)];
          SYMM_HOST_ASSERT(ep > 0 && (ep % kVec) == 0, "elems_per_token[g] must be > 0 and divisible by 16-byte vector width");
          const size_t vecs = ep / kVec;
          hints.elems_per_token[g] = ep;
          hints.vecs_per_token[g] = vecs;
          hints.tile_prefix[g + 1] = hints.tile_prefix[g] + ceil_div(vecs, kWarpTileVecs);
          hints.group_base_units[g] = group_base_units[static_cast<size_t>(g)];
        }

        const uint32_t grid_x = compute_grid_x(out_num_tokens * hints.tile_prefix[num_groups]);
        const bool is_avg = (reduce_op == SymmReduceOp::kAvg);

        dispatch_bool(wait_per_chunk, [&](auto wait_tag) {
          constexpr bool kWait = decltype(wait_tag)::value;
          constexpr size_t kSmemBytes = sizeof(ReduceOwnerSumAvgSmem<kReduceOwnerWarpsPerBlock, kWait>);
          static_assert(kSmemBytes <= 48 * 1024, "ReduceOwnerSumAvgSmem must fit within default 48 KiB dynamic shared memory");

          const auto launch_sum_avg = [&](auto atomic_tag) {
            constexpr bool kAtomic = decltype(atomic_tag)::value;
            reduce_owner_sum_avg_kernel<OutT, CommT, kWait, kAtomic, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, kSmemBytes, stream>>>(
                d_splits,
                num_splits,
                d_entries,
                slot_base_u8,
                local_ws,
                peer_ws_addrs,
                reduce_cta_done_counter,
                dev_output_ptrs,
                hints,
                num_groups,
                out_num_tokens,
                macro_chunk_tokens,
                is_avg,
                acc_reduce,
                buf_idx,
                slot_idx,
                self_rank,
                world_size,
                epoch,
                timeout_ms);
            CUDA_KERNEL_LAUNCH_CHECK();
          };

          if constexpr (std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>) {
            if (!deterministic && acc_reduce && !is_avg) {
              launch_sum_avg(std::true_type{});
              return;
            }
          }
          launch_sum_avg(std::false_type{});
        });
        return;
      }

      SYMM_HOST_ASSERT(reduce_op == SymmReduceOp::kLse, "Unsupported SymmReduceOp in launch_reduce_owner");
      SYMM_HOST_ASSERT(output_lse_ptr != nullptr, "launch_reduce_owner LSE requires non-null output_lse_ptr");
      SYMM_HOST_ASSERT(num_heads >= 1 && num_heads <= kMaxLseHeads, "launch_reduce_owner LSE requires num_heads in [1, 128]");
      for (int g = 0; g < num_groups; ++g) {
        SYMM_HOST_ASSERT(
            head_dim >= 1 && elems_per_token[static_cast<size_t>(g)] == num_heads * head_dim,
            "launch_reduce_owner LSE requires elems_per_token == num_heads * head_dim");
        hints.elems_per_token[g] = elems_per_token[static_cast<size_t>(g)];
        hints.group_base_units[g] = group_base_units[static_cast<size_t>(g)];
      }

      const uint32_t grid_x = compute_grid_x(out_num_tokens * num_heads);
      dispatch_symm_lse_dtype(lse_dtype, "launch_reduce_owner LSE requires float32 or float64 lse_dtype", [&](auto lse_tag) {
        using LseT = typename decltype(lse_tag)::type;
        dispatch_bool(wait_per_chunk, [&](auto wait_tag) {
          constexpr bool kWait = decltype(wait_tag)::value;
          constexpr size_t kColsPerPass = static_cast<size_t>(kWarpSize * 4);
          constexpr size_t kSmemBytes = sizeof(ReduceOwnerLseSmem<OutT, kReduceOwnerWarpsPerBlock, kColsPerPass, kWait>);
          static_assert(kSmemBytes <= 48 * 1024, "ReduceOwnerLseSmem must fit within default 48 KiB dynamic shared memory");

          reduce_owner_lse_kernel<OutT, CommT, LseT, kWait, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, kSmemBytes, stream>>>(
              d_splits,
              num_splits,
              d_entries,
              slot_base_u8,
              local_ws,
              peer_ws_addrs,
              reduce_cta_done_counter,
              dev_output_ptrs,
              hints,
              static_cast<LseT*>(output_lse_ptr),
              num_groups,
              out_num_tokens,
              num_heads,
              head_dim,
              macro_chunk_tokens,
              acc_reduce,
              buf_idx,
              slot_idx,
              self_rank,
              world_size,
              epoch,
              timeout_ms);
          CUDA_KERNEL_LAUNCH_CHECK();
        });
      });
    });
  });
}

} // namespace magi_attn_comm::grpcoll_symm
