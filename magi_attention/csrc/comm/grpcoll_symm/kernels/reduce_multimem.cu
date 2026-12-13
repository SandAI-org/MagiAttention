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
#include <grpcoll_symm/impls/reduce_multimem.cuh>

namespace magi_attn_comm::grpcoll_symm {

void launch_reduce_multimem(
    cudaStream_t stream,
    const MultimemReduceSplitDesc* d_splits,
    size_t num_splits,
    const void* mc_slot_base,
    const void* local_slot_base,
    const SymmWorkspace* local_ws,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    int num_groups,
    size_t out_num_tokens,
    const std::array<size_t, kMaxDataGroups>& elems_per_token,
    const std::array<uint32_t, kMaxDataGroups>& mm_group_base_units,
    const std::array<uint32_t, kMaxDataGroups>& uni_group_base_units,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    bool acc_reduce,
    uint8_t remote_wait_mask,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms,
    int max_ctas) {
  using namespace kernel_launch_detail;
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_multimem requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_multimem requires num_groups in [1, 3]");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  SYMM_HOST_ASSERT(d_splits != nullptr, "d_splits must not be null when num_splits > 0");
  SYMM_HOST_ASSERT(mc_slot_base != nullptr && local_slot_base != nullptr && local_ws != nullptr, "mc_slot_base, local_slot_base, and local_ws must not be null");
  SYMM_HOST_ASSERT(world_size >= 2 && reduce_cta_done_counter != nullptr, "launch_reduce_multimem requires world_size >= 2 and non-null reduce_cta_done_counter");

  const ReduceOutputPtrs dev_output_ptrs = make_reduce_output_ptrs(output_ptrs, num_groups, "Null output_ptr for group in launch_reduce_multimem");
  const auto* mc_base_u8 = static_cast<const uint8_t*>(mc_slot_base);
  const auto* local_base_u8 = static_cast<const uint8_t*>(local_slot_base);

  dispatch_symm_dtype(output_dtype, "Unsupported output_dtype in launch_reduce_multimem", [&](auto out_tag) {
    using OutT = typename decltype(out_tag)::type;
    dispatch_symm_dtype(comm_dtype, "Unsupported comm_dtype in launch_reduce_multimem", [&](auto comm_tag) {
      using CommT = typename decltype(comm_tag)::type;
      constexpr size_t kVec = static_cast<size_t>(reduce_owner_vec_elems<OutT, CommT>());
      constexpr size_t kWarpTileVecs = reduce_multimem_warp_tile_vecs<OutT, CommT>();
      ReduceMultimemGroupHints hints{};
      hints.tile_prefix[0] = 0;
      for (int g = 0; g < num_groups; ++g) {
        const size_t ep = elems_per_token[static_cast<size_t>(g)];
        SYMM_HOST_ASSERT(ep > 0 && (ep % kVec) == 0, "elems_per_token[g] must be > 0 and divisible by 16-byte vector width");
        const size_t vecs = ep / kVec;
        const size_t total_vecs = out_num_tokens * vecs;
        hints.vecs_per_token[g] = vecs;
        hints.total_vecs[g] = total_vecs;
        hints.tile_prefix[g + 1] = hints.tile_prefix[g] + ceil_div(total_vecs, kWarpTileVecs);
        hints.mm_base_units[g] = mm_group_base_units[static_cast<size_t>(g)];
        hints.uni_base_units[g] = uni_group_base_units[static_cast<size_t>(g)];
      }

      const size_t needed_ctas = ceil_div(hints.tile_prefix[num_groups], static_cast<size_t>(kReduceMultimemWarpsPerBlock));
      const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(max_ctas)));

      const auto launch_mm = [&](auto atomic_tag) {
        constexpr bool kAtomic = decltype(atomic_tag)::value;
        constexpr size_t kSmemBytes = sizeof(ReduceMultimemSmem<kReduceMultimemWarpsPerBlock>);
        ensure_kernel_max_dynamic_smem<&reduce_multimem_sum_kernel<OutT, CommT, kAtomic, kReduceMultimemThreads>, kSmemBytes>("launch_reduce_multimem");

        reduce_multimem_sum_kernel<OutT, CommT, kAtomic, kReduceMultimemThreads><<<grid_x, kReduceMultimemThreads, kSmemBytes, stream>>>(
            d_splits,
            num_splits,
            mc_base_u8,
            local_base_u8,
            local_ws,
            peer_ws_addrs,
            reduce_cta_done_counter,
            dev_output_ptrs,
            hints,
            num_groups,
            out_num_tokens,
            acc_reduce,
            remote_wait_mask,
            buf_idx,
            slot_idx,
            self_rank,
            world_size,
            epoch,
            timeout_ms);
        CUDA_KERNEL_LAUNCH_CHECK();
      };

      if constexpr (std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>) {
        if (acc_reduce) {
          launch_mm(std::true_type{});
          return;
        }
      }
      launch_mm(std::false_type{});
    });
  });
}

} // namespace magi_attn_comm::grpcoll_symm
