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
#include <mutex>

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/reduce_multimem.cuh>

namespace magi_attn_comm::grpcoll_symm {

namespace {

constexpr size_t kMaxTrackedCudaDevices = 64;

template <typename OutT, typename CommT, bool kUseBulkAtomicAdd>
void ensure_reduce_multimem_smem_attribute() {
  constexpr size_t kSmemBytes = sizeof(ReduceMultimemSmem<kReduceMultimemWarpsPerBlock>);
  if constexpr (kSmemBytes > 48 * 1024) {
    int dev = -1;
    CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
    SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, "Invalid CUDA device ordinal in launch_reduce_multimem");

    static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
    std::call_once(once_flags[static_cast<size_t>(dev)], []() {
      CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(
          reduce_multimem_sum_kernel<OutT, CommT, kUseBulkAtomicAdd, kReduceMultimemThreads>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kSmemBytes)));
    });
  }
}

struct ReduceMultimemLaunchCtx {
  cudaStream_t stream;
  const MultimemReduceSplitDesc* d_splits;
  size_t num_splits;
  const uint8_t* mc_slot_base;
  const uint8_t* local_slot_base;
  const SymmWorkspace* local_ws;
  const LsaPeerAddrs& peer_ws_addrs;
  uint32_t* reduce_cta_done_counter;
  const ReduceOutputPtrs& dev_output_ptrs;
  int num_groups;
  size_t out_num_tokens;
  const std::array<size_t, kMaxDataGroups>& elems_per_token;
  const std::array<uint32_t, kMaxDataGroups>& mm_group_base_units;
  const std::array<uint32_t, kMaxDataGroups>& uni_group_base_units;
  bool acc_reduce;
  uint8_t remote_wait_mask;
  int buf_idx;
  int slot_idx;
  int self_rank;
  int world_size;
  uint64_t epoch;
  uint64_t timeout_ms;
  int max_ctas;
};

template <typename OutT, typename CommT, bool kUseBulkAtomicAdd>
void launch_reduce_multimem_kernel(uint32_t grid_x, const ReduceMultimemGroupHints& hints, const ReduceMultimemLaunchCtx& ctx) {
  constexpr size_t kSmemBytes = sizeof(ReduceMultimemSmem<kReduceMultimemWarpsPerBlock>);
  ensure_reduce_multimem_smem_attribute<OutT, CommT, kUseBulkAtomicAdd>();

  reduce_multimem_sum_kernel<OutT, CommT, kUseBulkAtomicAdd, kReduceMultimemThreads><<<grid_x, kReduceMultimemThreads, kSmemBytes, ctx.stream>>>(
      ctx.d_splits,
      ctx.num_splits,
      ctx.mc_slot_base,
      ctx.local_slot_base,
      ctx.local_ws,
      ctx.peer_ws_addrs,
      ctx.reduce_cta_done_counter,
      ctx.dev_output_ptrs,
      hints,
      ctx.num_groups,
      ctx.out_num_tokens,
      ctx.acc_reduce,
      ctx.remote_wait_mask,
      ctx.buf_idx,
      ctx.slot_idx,
      ctx.self_rank,
      ctx.world_size,
      ctx.epoch,
      ctx.timeout_ms);
  CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT, typename CommT>
void dispatch_reduce_multimem_typed(const ReduceMultimemLaunchCtx& ctx) {
  constexpr size_t kVec = static_cast<size_t>(reduce_owner_vec_elems<OutT, CommT>());
  constexpr size_t kWarpTileVecs = reduce_multimem_warp_tile_vecs<OutT, CommT>();
  ReduceMultimemGroupHints hints{};
  hints.tile_prefix[0] = 0;
  for (int g = 0; g < ctx.num_groups; ++g) {
    const size_t ep = ctx.elems_per_token[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(ep > 0 && (ep % kVec) == 0, "elems_per_token[g] must be > 0 and divisible by 16-byte vector width");
    const size_t vecs = ep / kVec;
    const size_t total_vecs = ctx.out_num_tokens * vecs;
    const size_t tiles = ceil_div(total_vecs, kWarpTileVecs);
    hints.vecs_per_token[g] = vecs;
    hints.total_vecs[g] = total_vecs;
    hints.tile_prefix[g + 1] = hints.tile_prefix[g] + tiles;
    hints.mm_base_units[g] = ctx.mm_group_base_units[static_cast<size_t>(g)];
    hints.uni_base_units[g] = ctx.uni_group_base_units[static_cast<size_t>(g)];
  }

  const size_t total_warps = hints.tile_prefix[ctx.num_groups];
  const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceMultimemWarpsPerBlock));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(ctx.max_ctas)));

  if constexpr (std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>) {
    if (ctx.acc_reduce) {
      launch_reduce_multimem_kernel<OutT, CommT, true>(grid_x, hints, ctx);
      return;
    }
  }
  launch_reduce_multimem_kernel<OutT, CommT, false>(grid_x, hints, ctx);
}

template <typename OutT>
void dispatch_reduce_multimem_comm(SymmDType comm_dtype, const ReduceMultimemLaunchCtx& ctx) {
  switch (comm_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_multimem_typed<OutT, __nv_bfloat16>(ctx);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_multimem_typed<OutT, __half>(ctx);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_multimem_typed<OutT, float>(ctx);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_multimem_typed<OutT, double>(ctx);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported comm_dtype in launch_reduce_multimem");
}

} // namespace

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
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_multimem requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_multimem requires num_groups in [1, 3]");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  SYMM_HOST_ASSERT(d_splits != nullptr, "d_splits must not be null when num_splits > 0");
  SYMM_HOST_ASSERT(mc_slot_base != nullptr && local_slot_base != nullptr && local_ws != nullptr, "mc_slot_base, local_slot_base, and local_ws must not be null");
  SYMM_HOST_ASSERT(world_size >= 2 && reduce_cta_done_counter != nullptr, "launch_reduce_multimem requires world_size >= 2 and non-null reduce_cta_done_counter");

  ReduceOutputPtrs dev_output_ptrs{};
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(output_ptrs[static_cast<size_t>(g)] != nullptr, "Null output_ptr for group in launch_reduce_multimem");
    dev_output_ptrs.ptr[g] = output_ptrs[static_cast<size_t>(g)];
  }

  const ReduceMultimemLaunchCtx ctx{
      stream,
      d_splits,
      num_splits,
      static_cast<const uint8_t*>(mc_slot_base),
      static_cast<const uint8_t*>(local_slot_base),
      local_ws,
      peer_ws_addrs,
      reduce_cta_done_counter,
      dev_output_ptrs,
      num_groups,
      out_num_tokens,
      elems_per_token,
      mm_group_base_units,
      uni_group_base_units,
      acc_reduce,
      remote_wait_mask,
      buf_idx,
      slot_idx,
      self_rank,
      world_size,
      epoch,
      timeout_ms,
      max_ctas,
  };

  switch (output_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_multimem_comm<__nv_bfloat16>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_multimem_comm<__half>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_multimem_comm<float>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_multimem_comm<double>(comm_dtype, ctx);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported output_dtype in launch_reduce_multimem");
}

} // namespace magi_attn_comm::grpcoll_symm
