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

namespace {

template <typename OutT, typename CommT>
void dispatch_reduce_owner_typed(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    const uint8_t* local_slot_base,
    const SymmWorkspace* local_ws,
    const ReduceOutputPtrs& dev_output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    size_t num_heads,
    size_t head_dim,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms,
    int max_ctas) {
  if (reduce_op == SymmReduceOp::kSum || reduce_op == SymmReduceOp::kAvg) {
    constexpr size_t kVec = static_cast<size_t>(reduce_owner_vec_elems<OutT, CommT>());
    constexpr size_t kWarpTileVecs = reduce_owner_warp_tile_vecs<OutT, CommT>();
    SYMM_HOST_ASSERT(elems_per_token > 0 && (elems_per_token % kVec) == 0, "elems_per_token must be > 0 and divisible by 16-byte vector width");

    const size_t vecs_per_token = elems_per_token / kVec;
    const size_t tiles_per_token = ceil_div(vecs_per_token, kWarpTileVecs);
    const size_t total_warps = out_num_tokens * static_cast<size_t>(num_groups) * tiles_per_token;
    const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
    const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(max_ctas)));

    reduce_owner_sum_avg_kernel<OutT, CommT, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, 0, stream>>>(
        d_splits,
        num_splits,
        d_entries,
        local_slot_base,
        local_ws,
        dev_output_ptrs,
        num_groups,
        out_num_tokens,
        elems_per_token,
        reduce_op == SymmReduceOp::kAvg,
        acc_reduce,
        buf_idx,
        slot_idx,
        self_rank,
        world_size,
        epoch,
        timeout_ms);
    CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  SYMM_HOST_ASSERT(reduce_op == SymmReduceOp::kLse, "Unsupported SymmReduceOp in launch_reduce_owner");
  SYMM_HOST_ASSERT(output_lse_ptr != nullptr, "launch_reduce_owner LSE requires non-null output_lse_ptr");
  SYMM_HOST_ASSERT(num_heads >= 1 && num_heads <= kMaxLseHeads, "launch_reduce_owner LSE requires num_heads in [1, 128]");
  SYMM_HOST_ASSERT(head_dim >= 1 && elems_per_token == num_heads * head_dim, "launch_reduce_owner LSE requires elems_per_token == num_heads * head_dim");

  const size_t total_warps = out_num_tokens * num_heads;
  const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(max_ctas)));

  if (lse_dtype == SymmDType::kFloat32) {
    reduce_owner_lse_kernel<OutT, CommT, float, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, 0, stream>>>(
        d_splits,
        num_splits,
        d_entries,
        local_slot_base,
        local_ws,
        dev_output_ptrs,
        static_cast<float*>(output_lse_ptr),
        num_groups,
        out_num_tokens,
        num_heads,
        head_dim,
        acc_reduce,
        buf_idx,
        slot_idx,
        self_rank,
        world_size,
        epoch,
        timeout_ms);
    CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (lse_dtype == SymmDType::kFloat64) {
    reduce_owner_lse_kernel<OutT, CommT, double, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, 0, stream>>>(
        d_splits,
        num_splits,
        d_entries,
        local_slot_base,
        local_ws,
        dev_output_ptrs,
        static_cast<double*>(output_lse_ptr),
        num_groups,
        out_num_tokens,
        num_heads,
        head_dim,
        acc_reduce,
        buf_idx,
        slot_idx,
        self_rank,
        world_size,
        epoch,
        timeout_ms);
    CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  SYMM_HOST_ASSERT(false, "launch_reduce_owner LSE requires float32 or float64 lse_dtype");
}

template <typename OutT>
void dispatch_reduce_owner_comm(
    SymmDType comm_dtype,
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    const uint8_t* local_slot_base,
    const SymmWorkspace* local_ws,
    const ReduceOutputPtrs& dev_output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    size_t num_heads,
    size_t head_dim,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms,
    int max_ctas) {
  switch (comm_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_owner_typed<OutT, __nv_bfloat16>(
          stream,
          d_splits,
          num_splits,
          d_entries,
          local_slot_base,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_owner_typed<OutT, __half>(
          stream,
          d_splits,
          num_splits,
          d_entries,
          local_slot_base,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_owner_typed<OutT, float>(
          stream,
          d_splits,
          num_splits,
          d_entries,
          local_slot_base,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_owner_typed<OutT, double>(
          stream,
          d_splits,
          num_splits,
          d_entries,
          local_slot_base,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported comm_dtype in launch_reduce_owner");
}

} // namespace

void launch_reduce_owner(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    size_t num_entries,
    const void* local_slot_base,
    const SymmWorkspace* local_ws,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    size_t elems_per_token,
    size_t num_heads,
    size_t head_dim,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms,
    int max_ctas) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_owner requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_owner requires num_groups in [1, 3]");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  SYMM_HOST_ASSERT(d_splits != nullptr, "d_splits must not be null when num_splits > 0");
  SYMM_HOST_ASSERT(num_entries == 0 || d_entries != nullptr, "d_entries must not be null when num_entries > 0");
  SYMM_HOST_ASSERT(local_slot_base != nullptr && local_ws != nullptr, "local_slot_base and local_ws must not be null");

  ReduceOutputPtrs dev_output_ptrs{};
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(output_ptrs[static_cast<size_t>(g)] != nullptr, "Null output_ptr for group in launch_reduce_owner");
    dev_output_ptrs.ptr[g] = output_ptrs[static_cast<size_t>(g)];
  }

  const auto* slot_u8 = static_cast<const uint8_t*>(local_slot_base);

  switch (output_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_owner_comm<__nv_bfloat16>(
          comm_dtype,
          stream,
          d_splits,
          num_splits,
          d_entries,
          slot_u8,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_owner_comm<__half>(
          comm_dtype,
          stream,
          d_splits,
          num_splits,
          d_entries,
          slot_u8,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_owner_comm<float>(
          comm_dtype,
          stream,
          d_splits,
          num_splits,
          d_entries,
          slot_u8,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_owner_comm<double>(
          comm_dtype,
          stream,
          d_splits,
          num_splits,
          d_entries,
          slot_u8,
          local_ws,
          dev_output_ptrs,
          output_lse_ptr,
          num_groups,
          out_num_tokens,
          elems_per_token,
          num_heads,
          head_dim,
          lse_dtype,
          reduce_op,
          acc_reduce,
          buf_idx,
          slot_idx,
          self_rank,
          world_size,
          epoch,
          timeout_ms,
          max_ctas);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported output_dtype in launch_reduce_owner");
}

} // namespace magi_attn_comm::grpcoll_symm
