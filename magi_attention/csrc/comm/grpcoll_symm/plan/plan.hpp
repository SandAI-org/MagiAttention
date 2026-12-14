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

// Pure-host transfer plan data structures and compiler entry points.
// Zero GPU, CUDA runtime/driver, or NCCL calls: pinned H2D descriptor staging lives in buffers/.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/slot_layout.cuh>

namespace magi_attn_comm::grpcoll_symm {

enum class TransferPlanKind : uint8_t {
  kCast = 0,
  kReduce = 1,
};

// Unsplit coalesced contiguous byte segment for 0-SM Copy Engine (cudaMemcpyBatchAsync).
struct CeSegment {
  uint64_t src_byte_off = 0;
  uint64_t dst_byte_off = 0;
  uint64_t nbytes = 0;
  uint16_t dst_lsa_rank = 0;
  uint8_t group_idx = 0;
};

struct PeerSet {
  PeerMask notify_mask = 0;
  PeerMask wait_mask = 0;
};

struct TransferPlan {
  TransferPlanKind kind = TransferPlanKind::kCast;
  int rank = 0;
  int world_size = 1;
  int num_groups = 1;
  bool has_lse = false;
  size_t num_heads = 0;
  size_t lse_elem_bytes = 0;

  std::array<size_t, kMaxDataGroups> input_tb = {0, 0, 0};
  std::array<size_t, kMaxDataGroups> comm_tb = {0, 0, 0};
  std::array<size_t, kMaxDataGroups> output_tb = {0, 0, 0};

  // Local input and output token counts on this rank.
  size_t in_num_tokens = 0;
  size_t out_num_tokens = 0;

  // Local slot layout and group-wide window slot sizing.
  CastSlotLayout local_cast_layout;
  ReduceSlotLayout local_reduce_layout;
  size_t max_slot_bytes = 0;

  // True iff the plan qualifies for 0-SM Copy Engine bulk transfers (bounded segment count
  // and large average contiguous segment size; group_cast allows LSE while group_reduce
  // requires no dtype conversion or LSE).
  bool can_use_ce = false;
  bool requires_dtype_cast = false;

  // Peer handshake bitmasks (remote LSA ranks in [0, world_size), excluding self rank).
  bool has_self_source = false;
  PeerSet peers{};

  // Sender transfer descriptors on this rank.
  std::vector<CeSegment> ce_segments;
  std::vector<ChunkTask> chunk_tasks;
  std::vector<ChunkTask> direct_chunk_tasks;

  // Owner reduction descriptors on this rank (populated when kind == TransferPlanKind::kReduce).
  bool all_senders_prefer_bulk_ce = false;
  std::vector<ReduceSplitDesc> reduce_splits;
  std::vector<ReduceSrcEntry> reduce_src_entries;
};

TransferPlan compile_group_cast_plan(
    int rank,
    int world_size,
    const std::vector<std::vector<int64_t>>& input_split_sizes_per_rank,
    const std::vector<std::vector<int64_t>>& output_split_sizes_per_rank,
    const std::vector<std::vector<std::vector<int>>>& dst_indices_per_rank,
    const std::vector<std::vector<int>>& src_index_per_rank,
    const std::vector<size_t>& input_tb,
    const std::vector<size_t>& comm_tb,
    const std::vector<size_t>& output_tb,
    size_t num_heads = 0,
    size_t lse_elem_bytes = 0);

TransferPlan compile_group_reduce_plan(
    int rank,
    int world_size,
    const std::vector<std::vector<int64_t>>& input_split_sizes_per_rank,
    const std::vector<std::vector<int64_t>>& output_split_sizes_per_rank,
    const std::vector<std::vector<int>>& dst_index_per_rank,
    const std::vector<std::vector<std::vector<int>>>& src_indices_per_rank,
    const std::vector<size_t>& input_tb,
    const std::vector<size_t>& comm_tb,
    const std::vector<size_t>& output_tb,
    size_t num_heads = 0,
    size_t lse_elem_bytes = 0,
    bool requires_dtype_cast = false);

} // namespace magi_attn_comm::grpcoll_symm
