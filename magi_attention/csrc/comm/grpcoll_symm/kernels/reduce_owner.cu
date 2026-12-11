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

struct ReduceOwnerLaunchCtx {
  cudaStream_t stream;
  const ReduceSplitDesc* d_splits;
  size_t num_splits;
  const ReduceSrcEntry* d_entries;
  const uint8_t* local_slot_base;
  const SymmWorkspace* local_ws;
  const LsaPeerAddrs& peer_ws_addrs;
  uint32_t* reduce_cta_done_counter;
  const ReduceOutputPtrs& dev_output_ptrs;
  void* output_lse_ptr;
  int num_groups;
  size_t out_num_tokens;
  const std::array<size_t, kMaxDataGroups>& elems_per_token;
  size_t num_heads;
  size_t head_dim;
  const std::array<uint32_t, kMaxDataGroups>& group_base_units;
  uint32_t macro_chunk_tokens;
  SymmDType lse_dtype;
  SymmReduceOp reduce_op;
  bool acc_reduce;
  bool wait_per_chunk;
  bool deterministic;
  int buf_idx;
  int slot_idx;
  int self_rank;
  int world_size;
  uint64_t epoch;
  uint64_t timeout_ms;
  int max_ctas;
};

template <typename OutT, typename CommT, bool kWaitPerChunk>
void launch_reduce_owner_sum_avg_wait(uint32_t grid_x, bool is_avg, const ReduceOwnerGroupHints& hints, const ReduceOwnerLaunchCtx& ctx) {
  constexpr size_t kSmemBytes = sizeof(ReduceOwnerSumAvgSmem<kReduceOwnerWarpsPerBlock, kWaitPerChunk>);
  static_assert(kSmemBytes <= 48 * 1024, "ReduceOwnerSumAvgSmem must fit within default 48 KiB dynamic shared memory");

  if constexpr (std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16> || std::is_same_v<OutT, __half>) {
    if (!ctx.deterministic && ctx.acc_reduce && !is_avg) {
      reduce_owner_sum_avg_kernel<OutT, CommT, kWaitPerChunk, true, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, kSmemBytes, ctx.stream>>>(
          ctx.d_splits,
          ctx.num_splits,
          ctx.d_entries,
          ctx.local_slot_base,
          ctx.local_ws,
          ctx.peer_ws_addrs,
          ctx.reduce_cta_done_counter,
          ctx.dev_output_ptrs,
          hints,
          ctx.num_groups,
          ctx.out_num_tokens,
          ctx.macro_chunk_tokens,
          is_avg,
          ctx.acc_reduce,
          ctx.buf_idx,
          ctx.slot_idx,
          ctx.self_rank,
          ctx.world_size,
          ctx.epoch,
          ctx.timeout_ms);
      CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }

  reduce_owner_sum_avg_kernel<OutT, CommT, kWaitPerChunk, false, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, kSmemBytes, ctx.stream>>>(
      ctx.d_splits,
      ctx.num_splits,
      ctx.d_entries,
      ctx.local_slot_base,
      ctx.local_ws,
      ctx.peer_ws_addrs,
      ctx.reduce_cta_done_counter,
      ctx.dev_output_ptrs,
      hints,
      ctx.num_groups,
      ctx.out_num_tokens,
      ctx.macro_chunk_tokens,
      is_avg,
      ctx.acc_reduce,
      ctx.buf_idx,
      ctx.slot_idx,
      ctx.self_rank,
      ctx.world_size,
      ctx.epoch,
      ctx.timeout_ms);
  CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT, typename CommT, typename LseT, bool kWaitPerChunk>
void launch_reduce_owner_lse_wait(uint32_t grid_x, LseT* output_lse_ptr, const ReduceOwnerGroupHints& hints, const ReduceOwnerLaunchCtx& ctx) {
  constexpr size_t kColsPerPass = static_cast<size_t>(kWarpSize * 4);
  constexpr size_t kSmemBytes = sizeof(ReduceOwnerLseSmem<OutT, kReduceOwnerWarpsPerBlock, kColsPerPass, kWaitPerChunk>);
  static_assert(kSmemBytes <= 48 * 1024, "ReduceOwnerLseSmem must fit within default 48 KiB dynamic shared memory");

  reduce_owner_lse_kernel<OutT, CommT, LseT, kWaitPerChunk, kReduceOwnerThreads><<<grid_x, kReduceOwnerThreads, kSmemBytes, ctx.stream>>>(
      ctx.d_splits,
      ctx.num_splits,
      ctx.d_entries,
      ctx.local_slot_base,
      ctx.local_ws,
      ctx.peer_ws_addrs,
      ctx.reduce_cta_done_counter,
      ctx.dev_output_ptrs,
      hints,
      output_lse_ptr,
      ctx.num_groups,
      ctx.out_num_tokens,
      ctx.num_heads,
      ctx.head_dim,
      ctx.macro_chunk_tokens,
      ctx.acc_reduce,
      ctx.buf_idx,
      ctx.slot_idx,
      ctx.self_rank,
      ctx.world_size,
      ctx.epoch,
      ctx.timeout_ms);
  CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OutT, typename CommT>
void dispatch_reduce_owner_typed(const ReduceOwnerLaunchCtx& ctx) {
  ReduceOwnerGroupHints hints{};
  hints.tile_prefix[0] = 0;

  if (ctx.reduce_op == SymmReduceOp::kSum || ctx.reduce_op == SymmReduceOp::kAvg) {
    constexpr size_t kVec = static_cast<size_t>(reduce_owner_vec_elems<OutT, CommT>());
    constexpr size_t kWarpTileVecs = reduce_owner_warp_tile_vecs<OutT, CommT>();
    for (int g = 0; g < ctx.num_groups; ++g) {
      const size_t ep = ctx.elems_per_token[static_cast<size_t>(g)];
      SYMM_HOST_ASSERT(ep > 0 && (ep % kVec) == 0, "elems_per_token[g] must be > 0 and divisible by 16-byte vector width");
      const size_t vecs = ep / kVec;
      const size_t tiles = ceil_div(vecs, kWarpTileVecs);
      hints.elems_per_token[g] = ep;
      hints.vecs_per_token[g] = vecs;
      hints.tile_prefix[g + 1] = hints.tile_prefix[g] + tiles;
      hints.group_base_units[g] = ctx.group_base_units[static_cast<size_t>(g)];
    }

    const size_t total_warps = ctx.out_num_tokens * hints.tile_prefix[ctx.num_groups];
    const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
    const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(ctx.max_ctas)));

    const bool is_avg = (ctx.reduce_op == SymmReduceOp::kAvg);
    if (ctx.wait_per_chunk) {
      launch_reduce_owner_sum_avg_wait<OutT, CommT, true>(grid_x, is_avg, hints, ctx);
    } else {
      launch_reduce_owner_sum_avg_wait<OutT, CommT, false>(grid_x, is_avg, hints, ctx);
    }
    return;
  }

  SYMM_HOST_ASSERT(ctx.reduce_op == SymmReduceOp::kLse, "Unsupported SymmReduceOp in launch_reduce_owner");
  SYMM_HOST_ASSERT(ctx.output_lse_ptr != nullptr, "launch_reduce_owner LSE requires non-null output_lse_ptr");
  SYMM_HOST_ASSERT(ctx.num_heads >= 1 && ctx.num_heads <= kMaxLseHeads, "launch_reduce_owner LSE requires num_heads in [1, 128]");
  for (int g = 0; g < ctx.num_groups; ++g) {
    SYMM_HOST_ASSERT(
        ctx.head_dim >= 1 && ctx.elems_per_token[static_cast<size_t>(g)] == ctx.num_heads * ctx.head_dim,
        "launch_reduce_owner LSE requires elems_per_token == num_heads * head_dim");
    hints.elems_per_token[g] = ctx.elems_per_token[static_cast<size_t>(g)];
    hints.group_base_units[g] = ctx.group_base_units[static_cast<size_t>(g)];
  }

  const size_t total_warps = ctx.out_num_tokens * ctx.num_heads;
  const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(ctx.max_ctas)));

  if (ctx.lse_dtype == SymmDType::kFloat32) {
    if (ctx.wait_per_chunk) {
      launch_reduce_owner_lse_wait<OutT, CommT, float, true>(grid_x, static_cast<float*>(ctx.output_lse_ptr), hints, ctx);
    } else {
      launch_reduce_owner_lse_wait<OutT, CommT, float, false>(grid_x, static_cast<float*>(ctx.output_lse_ptr), hints, ctx);
    }
    return;
  }
  if (ctx.lse_dtype == SymmDType::kFloat64) {
    if (ctx.wait_per_chunk) {
      launch_reduce_owner_lse_wait<OutT, CommT, double, true>(grid_x, static_cast<double*>(ctx.output_lse_ptr), hints, ctx);
    } else {
      launch_reduce_owner_lse_wait<OutT, CommT, double, false>(grid_x, static_cast<double*>(ctx.output_lse_ptr), hints, ctx);
    }
    return;
  }
  SYMM_HOST_ASSERT(false, "launch_reduce_owner LSE requires float32 or float64 lse_dtype");
}

template <typename OutT>
void dispatch_reduce_owner_comm(SymmDType comm_dtype, const ReduceOwnerLaunchCtx& ctx) {
  switch (comm_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_owner_typed<OutT, __nv_bfloat16>(ctx);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_owner_typed<OutT, __half>(ctx);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_owner_typed<OutT, float>(ctx);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_owner_typed<OutT, double>(ctx);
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

  ReduceOutputPtrs dev_output_ptrs{};
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(output_ptrs[static_cast<size_t>(g)] != nullptr, "Null output_ptr for group in launch_reduce_owner");
    dev_output_ptrs.ptr[g] = output_ptrs[static_cast<size_t>(g)];
  }

  const ReduceOwnerLaunchCtx ctx{
      stream,
      d_splits,
      num_splits,
      d_entries,
      static_cast<const uint8_t*>(local_slot_base),
      local_ws,
      peer_ws_addrs,
      reduce_cta_done_counter,
      dev_output_ptrs,
      output_lse_ptr,
      num_groups,
      out_num_tokens,
      elems_per_token,
      num_heads,
      head_dim,
      group_base_units,
      macro_chunk_tokens,
      lse_dtype,
      reduce_op,
      acc_reduce,
      wait_per_chunk,
      deterministic,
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
      dispatch_reduce_owner_comm<__nv_bfloat16>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_owner_comm<__half>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_owner_comm<float>(comm_dtype, ctx);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_owner_comm<double>(comm_dtype, ctx);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported output_dtype in launch_reduce_owner");
}

} // namespace magi_attn_comm::grpcoll_symm
