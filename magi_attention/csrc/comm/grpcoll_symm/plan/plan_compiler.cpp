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

#include "plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/slot_layout.cuh>

namespace magi_attn_comm::grpcoll_symm {

namespace {

uint64_t next_transfer_plan_id() noexcept {
  static std::atomic<uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

struct SplitSpan {
  size_t tok_off = 0;
  size_t num_tokens = 0;
};

struct TokenTransferInterval {
  size_t src_tok_off = 0;
  size_t dst_tok_off = 0;
  size_t num_tokens = 0;
};

struct PendingReduceEntry {
  size_t staging_tok_off = 0;
  uint32_t src_rank = 0;
};

void validate_world_and_rank(int rank, int world_size) {
  SYMM_HOST_ASSERT(world_size >= 1 && world_size <= kMaxLsaRanks, "world_size must be in [1, 8]");
  SYMM_HOST_ASSERT(rank >= 0 && rank < world_size, "rank must be in [0, world_size)");
}

int validate_tb_vectors(const std::vector<size_t>& input_tb, const std::vector<size_t>& comm_tb, const std::vector<size_t>& output_tb, bool is_reduce) {
  const size_t num_groups = input_tb.size();
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= static_cast<size_t>(kMaxDataGroups), "num_groups must be in [1, 3]");
  SYMM_HOST_ASSERT(comm_tb.size() == num_groups && output_tb.size() == num_groups, "input_tb, comm_tb, and output_tb must all have length num_groups");

  for (size_t g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(input_tb[g] > 0 && input_tb[g] % kDataUnitBytes == 0, "input_tb[g] must be > 0 and divisible by 16");
    SYMM_HOST_ASSERT(comm_tb[g] > 0 && comm_tb[g] % kDataUnitBytes == 0, "comm_tb[g] must be > 0 and divisible by 16");
    SYMM_HOST_ASSERT(output_tb[g] > 0 && output_tb[g] % kDataUnitBytes == 0, "output_tb[g] must be > 0 and divisible by 16");
    if (!is_reduce) {
      SYMM_HOST_ASSERT(input_tb[g] == comm_tb[g] && comm_tb[g] == output_tb[g], "group_cast requires input_tb == comm_tb == output_tb for each group");
    }
  }

  if (is_reduce) {
    for (size_t g = 1; g < num_groups; ++g) {
      SYMM_HOST_ASSERT(input_tb[g] == input_tb[0], "group_reduce requires identical input_tb across all data groups");
      SYMM_HOST_ASSERT(comm_tb[g] == comm_tb[0], "group_reduce requires identical comm_tb across all data groups");
      SYMM_HOST_ASSERT(output_tb[g] == output_tb[0], "group_reduce requires identical output_tb across all data groups");
    }
  }

  return static_cast<int>(num_groups);
}

void validate_rank_tensor_bounds(
    size_t in_tokens,
    size_t out_tokens,
    int num_groups,
    const std::array<size_t, kMaxDataGroups>& input_tb,
    const std::array<size_t, kMaxDataGroups>& output_tb,
    bool has_lse,
    size_t lse_row_bytes) {
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(in_tokens <= kMaxDataOffsetBytes / input_tb[g], "Input data tensor exceeds 64 GiB uint32_t 16-byte offset limit");
    SYMM_HOST_ASSERT(out_tokens <= kMaxDataOffsetBytes / output_tb[g], "Output data tensor exceeds 64 GiB uint32_t 16-byte offset limit");
  }
  if (has_lse) {
    SYMM_HOST_ASSERT(in_tokens <= kMaxLseOffsetBytes / lse_row_bytes, "Input LSE tensor exceeds 16 GiB uint32_t 4-byte offset limit");
    SYMM_HOST_ASSERT(out_tokens <= kMaxLseOffsetBytes / lse_row_bytes, "Output LSE tensor exceeds 16 GiB uint32_t 4-byte offset limit");
  }
}

size_t sum_split_tokens(const std::vector<SplitSpan>& splits) {
  size_t total = 0;
  for (const auto& sp : splits) {
    SYMM_HOST_ASSERT(sp.num_tokens <= std::numeric_limits<size_t>::max() - total, "Split token stream sum overflow");
    total += sp.num_tokens;
  }
  return total;
}

void validate_split_matching(
    int world_size,
    const std::vector<std::vector<std::vector<SplitSpan>>>& send_splits,
    const std::vector<std::vector<std::vector<SplitSpan>>>& recv_splits) {
  for (int src = 0; src < world_size; ++src) {
    for (int dst = 0; dst < world_size; ++dst) {
      const size_t send_tokens = sum_split_tokens(send_splits[src][dst]);
      const size_t recv_tokens = sum_split_tokens(recv_splits[src][dst]);
      SYMM_HOST_ASSERT(send_tokens == recv_tokens, "Mismatched total token count between sender and receiver");
    }
  }
}

std::vector<TokenTransferInterval> coalesce_token_intervals(const std::vector<SplitSpan>& send_list, const std::vector<SplitSpan>& recv_list) {
  std::vector<TokenTransferInterval> coalesced;
  coalesced.reserve(std::max(send_list.size(), recv_list.size()));
  size_t si = 0;
  size_t s_rel = 0;
  size_t ri = 0;
  size_t r_rel = 0;
  while (si < send_list.size() && ri < recv_list.size()) {
    const size_t s_rem = send_list[si].num_tokens - s_rel;
    const size_t r_rem = recv_list[ri].num_tokens - r_rel;
    const size_t step = std::min(s_rem, r_rem);
    const size_t s_off = send_list[si].tok_off + s_rel;
    const size_t d_off = recv_list[ri].tok_off + r_rel;
    if (!coalesced.empty()) {
      auto& back = coalesced.back();
      if (back.src_tok_off + back.num_tokens == s_off && back.dst_tok_off + back.num_tokens == d_off) {
        back.num_tokens += step;
      } else {
        coalesced.push_back(TokenTransferInterval{s_off, d_off, step});
      }
    } else {
      coalesced.push_back(TokenTransferInterval{s_off, d_off, step});
    }
    s_rel += step;
    if (s_rel == send_list[si].num_tokens) {
      ++si;
      s_rel = 0;
    }
    r_rel += step;
    if (r_rel == recv_list[ri].num_tokens) {
      ++ri;
      r_rel = 0;
    }
  }
  SYMM_HOST_ASSERT(si == send_list.size() && ri == recv_list.size(), "Unconsumed split remainder after stream matching");
  return coalesced;
}

void emit_lse_transfers_for_target(
    int dst_rank,
    const std::vector<TokenTransferInterval>& intervals,
    size_t dst_lse_offset,
    size_t lse_row_bytes,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  for (const auto& iv : intervals) {
    const uint64_t src_byte_off = static_cast<uint64_t>(iv.src_tok_off) * static_cast<uint64_t>(lse_row_bytes);
    const uint64_t dst_byte_off = static_cast<uint64_t>(dst_lse_offset) + static_cast<uint64_t>(iv.dst_tok_off) * static_cast<uint64_t>(lse_row_bytes);
    const uint64_t seg_bytes = static_cast<uint64_t>(iv.num_tokens) * static_cast<uint64_t>(lse_row_bytes);
    SYMM_HOST_ASSERT(seg_bytes > 0, "Coalesced LSE segment must be non-empty");
    SYMM_HOST_ASSERT(
        src_byte_off <= kMaxLseOffsetBytes - seg_bytes && dst_byte_off <= kMaxLseOffsetBytes - seg_bytes,
        "LSE transfer offset exceeds 16 GiB uint32_t 4-byte offset limit");

    if (emit_ce) {
      ce_segments.push_back(
          CeSegment{
              src_byte_off,
              dst_byte_off,
              seg_bytes,
              static_cast<uint16_t>(dst_rank),
              kLseGroupIdx,
              0,
          });
    }

    uint64_t rel = 0;
    while (rel < seg_bytes) {
      const uint64_t chunk_bytes = std::min<uint64_t>(seg_bytes - rel, kMaxTmaChunkBytes);
      const uint64_t c_src = src_byte_off + rel;
      const uint64_t c_dst = dst_byte_off + rel;
      SYMM_HOST_ASSERT(
          c_src % kLseUnitBytes == 0 && c_dst % kLseUnitBytes == 0 && chunk_bytes % kLseUnitBytes == 0, "LSE chunk offsets and byte size must be multiples of 4 bytes");
      const uint64_t src_units = c_src / kLseUnitBytes;
      const uint64_t dst_units = c_dst / kLseUnitBytes;
      SYMM_HOST_ASSERT(
          src_units <= std::numeric_limits<uint32_t>::max() && dst_units <= std::numeric_limits<uint32_t>::max(), "LSE chunk offset overflows uint32_t 4-byte units");
      chunk_tasks.push_back(
          ChunkTask{
              static_cast<uint32_t>(src_units),
              static_cast<uint32_t>(dst_units),
              static_cast<uint32_t>(chunk_bytes),
              static_cast<uint16_t>(dst_rank),
              kLseGroupIdx,
              0,
          });
      rel += chunk_bytes;
    }
  }
}

void emit_data_transfers_for_target(
    int dst_rank,
    uint8_t group_idx,
    const std::vector<TokenTransferInterval>& intervals,
    size_t dst_group_offset,
    size_t in_tb,
    size_t dst_tb,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  const size_t g_tb = std::gcd(in_tb, dst_tb);
  const uint64_t in_ratio = static_cast<uint64_t>(in_tb / g_tb);
  const uint64_t comm_ratio = static_cast<uint64_t>(dst_tb / g_tb);
  const uint64_t unit_dst_granularity = static_cast<uint64_t>(kDataUnitBytes) * comm_ratio;
  SYMM_HOST_ASSERT(unit_dst_granularity <= kMaxTmaChunkBytes, "Data group input/comm byte ratio exceeds kMaxTmaChunkBytes chunk granularity");
  const uint64_t max_chunk_dst_bytes = (kMaxTmaChunkBytes / unit_dst_granularity) * unit_dst_granularity;

  for (const auto& iv : intervals) {
    const uint64_t src_byte_off = static_cast<uint64_t>(iv.src_tok_off) * static_cast<uint64_t>(in_tb);
    const uint64_t seg_src_bytes = static_cast<uint64_t>(iv.num_tokens) * static_cast<uint64_t>(in_tb);
    const uint64_t dst_byte_off = static_cast<uint64_t>(dst_group_offset) + static_cast<uint64_t>(iv.dst_tok_off) * static_cast<uint64_t>(dst_tb);
    const uint64_t seg_dst_bytes = static_cast<uint64_t>(iv.num_tokens) * static_cast<uint64_t>(dst_tb);
    SYMM_HOST_ASSERT(seg_dst_bytes > 0, "Coalesced data segment must be non-empty");
    SYMM_HOST_ASSERT(
        src_byte_off <= kMaxDataOffsetBytes - seg_src_bytes && dst_byte_off <= kMaxDataOffsetBytes - seg_dst_bytes,
        "Data transfer offset exceeds 64 GiB uint32_t 16-byte offset limit");

    if (emit_ce) {
      SYMM_HOST_ASSERT(in_tb == dst_tb, "Copy Engine path requires identical input and comm byte widths");
      ce_segments.push_back(
          CeSegment{
              src_byte_off,
              dst_byte_off,
              seg_dst_bytes,
              static_cast<uint16_t>(dst_rank),
              group_idx,
              0,
          });
    }

    uint64_t dst_rel = 0;
    while (dst_rel < seg_dst_bytes) {
      const uint64_t chunk_dst_bytes = std::min<uint64_t>(seg_dst_bytes - dst_rel, max_chunk_dst_bytes);
      SYMM_HOST_ASSERT(dst_rel % comm_ratio == 0 && chunk_dst_bytes % kDataUnitBytes == 0, "Data chunk destination offset and size must align to 16-byte ratio units");
      const uint64_t src_rel = (dst_rel / comm_ratio) * in_ratio;
      const uint64_t c_src = src_byte_off + src_rel;
      const uint64_t c_dst = dst_byte_off + dst_rel;
      SYMM_HOST_ASSERT(c_src % kDataUnitBytes == 0 && c_dst % kDataUnitBytes == 0, "Data chunk offsets must be multiples of 16 bytes");
      const uint64_t src_units = c_src / kDataUnitBytes;
      const uint64_t dst_units = c_dst / kDataUnitBytes;
      SYMM_HOST_ASSERT(
          src_units <= std::numeric_limits<uint32_t>::max() && dst_units <= std::numeric_limits<uint32_t>::max(), "Data chunk offset overflows uint32_t 16-byte units");
      chunk_tasks.push_back(
          ChunkTask{
              static_cast<uint32_t>(src_units),
              static_cast<uint32_t>(dst_units),
              static_cast<uint32_t>(chunk_dst_bytes),
              static_cast<uint16_t>(dst_rank),
              group_idx,
              0,
          });
      dst_rel += chunk_dst_bytes;
    }
  }
}

} // namespace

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
    size_t num_heads,
    size_t lse_elem_bytes) {
  validate_world_and_rank(rank, world_size);
  const int num_groups = validate_tb_vectors(input_tb, comm_tb, output_tb, /*is_reduce=*/false);
  const bool has_lse = lse_elem_bytes != 0;
  validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);

  const size_t ws = static_cast<size_t>(world_size);
  SYMM_HOST_ASSERT(
      input_split_sizes_per_rank.size() == ws && output_split_sizes_per_rank.size() == ws && dst_indices_per_rank.size() == ws && src_index_per_rank.size() == ws,
      "All per-rank group_cast routing tables must have length world_size");

  TransferPlan plan;
  plan.plan_id = next_transfer_plan_id();
  plan.kind = TransferPlanKind::kCast;
  plan.rank = rank;
  plan.world_size = world_size;
  plan.num_groups = num_groups;
  plan.has_lse = has_lse;
  plan.num_heads = num_heads;
  plan.lse_elem_bytes = lse_elem_bytes;
  plan.can_use_ce = false;

  for (int g = 0; g < num_groups; ++g) {
    plan.input_tb[g] = input_tb[g];
    plan.comm_tb[g] = comm_tb[g];
    plan.output_tb[g] = output_tb[g];
  }

  const size_t lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;

  std::vector<size_t> in_tokens_per_rank(ws, 0);
  std::vector<size_t> out_tokens_per_rank(ws, 0);
  std::vector<std::vector<std::vector<SplitSpan>>> send_splits(ws, std::vector<std::vector<SplitSpan>>(ws));
  std::vector<std::vector<std::vector<SplitSpan>>> recv_splits(ws, std::vector<std::vector<SplitSpan>>(ws));

  for (int r = 0; r < world_size; ++r) {
    const auto& in_sizes = input_split_sizes_per_rank[r];
    const auto& dst_lists = dst_indices_per_rank[r];
    SYMM_HOST_ASSERT(in_sizes.size() == dst_lists.size(), "input_split_sizes_per_rank[r] and dst_indices_per_rank[r] must have equal length");

    size_t in_cursor = 0;
    for (size_t i = 0; i < in_sizes.size(); ++i) {
      const int64_t sz_i64 = in_sizes[i];
      SYMM_HOST_ASSERT(sz_i64 >= 0, "input_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(sz_i64);

      uint32_t seen_mask = 0;
      for (int dst : dst_lists[i]) {
        SYMM_HOST_ASSERT(dst >= 0 && dst < world_size, "dst_indices entry must be in [0, world_size)");
        SYMM_HOST_ASSERT((seen_mask & (uint32_t{1} << dst)) == 0, "Duplicate destination rank in dst_indices split");
        seen_mask |= (uint32_t{1} << dst);
        if (sz > 0) {
          send_splits[r][dst].push_back(SplitSpan{in_cursor, sz});
        }
      }

      SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - in_cursor, "Input token count overflow");
      in_cursor += sz;
    }
    in_tokens_per_rank[r] = in_cursor;

    const auto& out_sizes = output_split_sizes_per_rank[r];
    const auto& src_list = src_index_per_rank[r];
    SYMM_HOST_ASSERT(out_sizes.size() == src_list.size(), "output_split_sizes_per_rank[r] and src_index_per_rank[r] must have equal length");

    size_t out_cursor = 0;
    bool seen_padded_src = false;
    for (size_t j = 0; j < out_sizes.size(); ++j) {
      const int64_t sz_i64 = out_sizes[j];
      const int src = src_list[j];
      SYMM_HOST_ASSERT(sz_i64 >= 0, "output_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(sz_i64);

      if (src == world_size) {
        SYMM_HOST_ASSERT(sz == 0, "Right-padded src_index == world_size requires output_split_size == 0");
        seen_padded_src = true;
        continue;
      }
      SYMM_HOST_ASSERT(!seen_padded_src, "src_index == world_size padding must only appear at the right tail");
      SYMM_HOST_ASSERT(src >= 0 && src < world_size, "src_index entry must be in [0, world_size)");

      if (sz > 0) {
        recv_splits[src][r].push_back(SplitSpan{out_cursor, sz});
      }
      SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - out_cursor, "Output token count overflow");
      out_cursor += sz;
    }
    out_tokens_per_rank[r] = out_cursor;

    validate_rank_tensor_bounds(in_tokens_per_rank[r], out_tokens_per_rank[r], num_groups, plan.input_tb, plan.output_tb, has_lse, lse_row_bytes);
  }

  validate_split_matching(world_size, send_splits, recv_splits);

  std::vector<CastSlotLayout> cast_layouts(ws);
  plan.slot_bytes_per_rank.resize(ws, 0);
  size_t max_slot_bytes = 0;
  for (int r = 0; r < world_size; ++r) {
    cast_layouts[r] = CastSlotLayout::make(out_tokens_per_rank[r], num_groups, plan.comm_tb.data(), has_lse, num_heads, lse_elem_bytes);
    plan.slot_bytes_per_rank[r] = cast_layouts[r].slot_bytes;
    max_slot_bytes = std::max(max_slot_bytes, cast_layouts[r].slot_bytes);
  }

  plan.in_num_tokens = in_tokens_per_rank[rank];
  plan.out_num_tokens = out_tokens_per_rank[rank];
  plan.staging_num_tokens = out_tokens_per_rank[rank];
  plan.total_recv_tokens = out_tokens_per_rank[rank];
  plan.local_cast_layout = cast_layouts[rank];
  plan.local_slot_bytes = cast_layouts[rank].slot_bytes;
  plan.max_slot_bytes = max_slot_bytes;

  // Emit per-destination transfers in rotated peer order (rank + 1 + dst_step) % world_size
  // so concurrent senders target distinct receivers at each step and self-transfers run last.
  plan.send_schedule.target_task_offsets[0] = 0;
  plan.send_schedule.num_targets = 0;
  for (int dst_step = 0; dst_step < world_size; ++dst_step) {
    const int dst = (rank + 1 + dst_step) % world_size;
    const auto coalesced = coalesce_token_intervals(send_splits[rank][dst], recv_splits[rank][dst]);
    if (coalesced.empty()) {
      continue;
    }
    for (const auto& iv : coalesced) {
      plan.total_send_tokens += iv.num_tokens;
    }
    if (dst == rank) {
      plan.has_self_target = true;
    } else {
      plan.remote_notify_ranks.push_back(dst);
    }

    const auto& dst_layout = cast_layouts[dst];
    if (has_lse) {
      emit_lse_transfers_for_target(dst, coalesced, dst_layout.lse_offset, lse_row_bytes, /*emit_ce=*/true, plan.ce_segments, plan.chunk_tasks);
    }
    for (int g = 0; g < num_groups; ++g) {
      emit_data_transfers_for_target(
          dst,
          static_cast<uint8_t>(g),
          coalesced,
          dst_layout.group_offset[g],
          plan.input_tb[g],
          plan.comm_tb[g],
          /*emit_ce=*/true,
          plan.ce_segments,
          plan.chunk_tasks);
    }
    SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "chunk_tasks count overflows uint32_t");
    const uint32_t target_slot = plan.send_schedule.num_targets++;
    plan.send_schedule.target_ranks[target_slot] = static_cast<uint8_t>(dst);
    plan.send_schedule.target_task_offsets[target_slot + 1] = static_cast<uint32_t>(plan.chunk_tasks.size());
  }
  std::sort(plan.remote_notify_ranks.begin(), plan.remote_notify_ranks.end());

  if (!plan.ce_segments.empty() && plan.ce_segments.size() <= kMaxCeSegments) {
    uint64_t total_ce_bytes = 0;
    for (const auto& seg : plan.ce_segments) {
      total_ce_bytes += seg.nbytes;
    }
    const uint64_t min_total_bytes = static_cast<uint64_t>(plan.ce_segments.size()) * kMinAvgCeSegmentBytes;
    plan.can_use_ce = (total_ce_bytes >= min_total_bytes);
  }
  if (!plan.can_use_ce) {
    std::vector<CeSegment>().swap(plan.ce_segments);
  }

  for (int src = 0; src < world_size; ++src) {
    if (recv_splits[src][rank].empty()) {
      continue;
    }
    if (src == rank) {
      plan.has_self_source = true;
    } else {
      plan.remote_wait_ranks.push_back(src);
    }
  }

  return plan;
}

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
    size_t num_heads,
    size_t lse_elem_bytes,
    bool requires_dtype_cast) {
  validate_world_and_rank(rank, world_size);
  const int num_groups = validate_tb_vectors(input_tb, comm_tb, output_tb, /*is_reduce=*/true);
  const bool has_lse = lse_elem_bytes != 0;
  validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);

  const size_t ws = static_cast<size_t>(world_size);
  SYMM_HOST_ASSERT(
      input_split_sizes_per_rank.size() == ws && output_split_sizes_per_rank.size() == ws && dst_index_per_rank.size() == ws && src_indices_per_rank.size() == ws,
      "All per-rank group_reduce routing tables must have length world_size");

  (void)requires_dtype_cast;

  TransferPlan plan;
  plan.plan_id = next_transfer_plan_id();
  plan.kind = TransferPlanKind::kReduce;
  plan.rank = rank;
  plan.world_size = world_size;
  plan.num_groups = num_groups;
  plan.has_lse = has_lse;
  plan.num_heads = num_heads;
  plan.lse_elem_bytes = lse_elem_bytes;
  plan.can_use_ce = false;

  for (int g = 0; g < num_groups; ++g) {
    plan.input_tb[g] = input_tb[g];
    plan.comm_tb[g] = comm_tb[g];
    plan.output_tb[g] = output_tb[g];
  }

  const size_t lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;

  std::vector<size_t> in_tokens_per_rank(ws, 0);
  std::vector<size_t> out_tokens_per_rank(ws, 0);
  std::vector<size_t> staging_tokens_per_rank(ws, 0);
  std::vector<std::vector<std::vector<SplitSpan>>> send_splits(ws, std::vector<std::vector<SplitSpan>>(ws));
  std::vector<std::vector<std::vector<SplitSpan>>> recv_splits(ws, std::vector<std::vector<SplitSpan>>(ws));

  std::vector<PendingReduceEntry> local_pending_entries;

  for (int r = 0; r < world_size; ++r) {
    const auto& in_sizes = input_split_sizes_per_rank[r];
    const auto& dst_list = dst_index_per_rank[r];
    SYMM_HOST_ASSERT(in_sizes.size() == dst_list.size(), "input_split_sizes_per_rank[r] and dst_index_per_rank[r] must have equal length");

    size_t in_cursor = 0;
    bool seen_padded_dst = false;
    for (size_t i = 0; i < in_sizes.size(); ++i) {
      const int64_t sz_i64 = in_sizes[i];
      const int dst = dst_list[i];
      SYMM_HOST_ASSERT(sz_i64 >= 0, "input_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(sz_i64);

      if (dst == world_size) {
        SYMM_HOST_ASSERT(sz == 0, "Right-padded dst_index == world_size requires input_split_size == 0");
        seen_padded_dst = true;
        continue;
      }
      SYMM_HOST_ASSERT(!seen_padded_dst, "dst_index == world_size padding must only appear at the right tail");
      SYMM_HOST_ASSERT(dst >= 0 && dst < world_size, "dst_index entry must be in [0, world_size)");

      if (sz > 0) {
        send_splits[r][dst].push_back(SplitSpan{in_cursor, sz});
      }
      SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - in_cursor, "Input token count overflow");
      in_cursor += sz;
    }
    in_tokens_per_rank[r] = in_cursor;

    const auto& out_sizes = output_split_sizes_per_rank[r];
    const auto& src_lists = src_indices_per_rank[r];
    SYMM_HOST_ASSERT(out_sizes.size() == src_lists.size(), "output_split_sizes_per_rank[r] and src_indices_per_rank[r] must have equal length");

    size_t out_cursor = 0;
    size_t staging_cursor = 0;
    size_t entry_count_on_rank = 0;
    for (size_t j = 0; j < out_sizes.size(); ++j) {
      const int64_t sz_i64 = out_sizes[j];
      SYMM_HOST_ASSERT(sz_i64 >= 0, "output_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(sz_i64);

      uint32_t seen_mask = 0;
      for (int src : src_lists[j]) {
        SYMM_HOST_ASSERT(src >= 0 && src < world_size, "src_indices entry must be in [0, world_size)");
        SYMM_HOST_ASSERT((seen_mask & (uint32_t{1} << src)) == 0, "Duplicate source rank in src_indices split");
        seen_mask |= (uint32_t{1} << src);
      }

      std::array<int, kMaxLsaRanks> sorted_srcs{};
      int num_srcs = 0;
      for (int src = 0; src < world_size; ++src) {
        if ((seen_mask & (uint32_t{1} << src)) != 0) {
          sorted_srcs[num_srcs++] = src;
        }
      }

      if (sz > 0) {
        SYMM_HOST_ASSERT(
            out_cursor <= std::numeric_limits<uint32_t>::max() && sz <= std::numeric_limits<uint32_t>::max(),
            "ReduceSplitDesc token offset or count overflows uint32_t");
        SYMM_HOST_ASSERT(entry_count_on_rank <= std::numeric_limits<uint32_t>::max() - static_cast<size_t>(num_srcs), "ReduceSrcEntry index overflows uint32_t");

        const uint32_t src_entry_off = static_cast<uint32_t>(entry_count_on_rank);
        for (int k = 0; k < num_srcs; ++k) {
          const int src = sorted_srcs[k];
          SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - staging_cursor, "Reduce staging token count overflow");
          recv_splits[src][r].push_back(SplitSpan{staging_cursor, sz});
          if (r == rank) {
            local_pending_entries.push_back(
                PendingReduceEntry{
                    staging_cursor,
                    static_cast<uint32_t>(src),
                });
          }
          staging_cursor += sz;
        }
        entry_count_on_rank += static_cast<size_t>(num_srcs);

        if (r == rank) {
          plan.reduce_splits.push_back(
              ReduceSplitDesc{
                  static_cast<uint32_t>(out_cursor),
                  static_cast<uint32_t>(sz),
                  src_entry_off,
                  static_cast<uint32_t>(num_srcs),
              });
        }

        SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - out_cursor, "Output token count overflow");
        out_cursor += sz;
      }
    }

    out_tokens_per_rank[r] = out_cursor;
    staging_tokens_per_rank[r] = staging_cursor;

    validate_rank_tensor_bounds(in_tokens_per_rank[r], out_tokens_per_rank[r], num_groups, plan.input_tb, plan.output_tb, has_lse, lse_row_bytes);
  }

  validate_split_matching(world_size, send_splits, recv_splits);

  std::vector<ReduceSlotLayout> reduce_layouts(ws);
  plan.slot_bytes_per_rank.resize(ws, 0);
  size_t max_slot_bytes = 0;
  for (int r = 0; r < world_size; ++r) {
    reduce_layouts[r] = ReduceSlotLayout::make(staging_tokens_per_rank[r], num_groups, plan.comm_tb.data(), has_lse, num_heads, lse_elem_bytes);
    plan.slot_bytes_per_rank[r] = reduce_layouts[r].slot_bytes;
    max_slot_bytes = std::max(max_slot_bytes, reduce_layouts[r].slot_bytes);
  }

  plan.in_num_tokens = in_tokens_per_rank[rank];
  plan.out_num_tokens = out_tokens_per_rank[rank];
  plan.staging_num_tokens = staging_tokens_per_rank[rank];
  plan.total_recv_tokens = staging_tokens_per_rank[rank];
  plan.local_reduce_layout = reduce_layouts[rank];
  plan.local_slot_bytes = reduce_layouts[rank].slot_bytes;
  plan.max_slot_bytes = max_slot_bytes;

  // Materialize local owner ReduceSrcEntry table from local_reduce_layout.
  plan.reduce_src_entries.reserve(local_pending_entries.size());
  for (const auto& pe : local_pending_entries) {
    const uint64_t g0_byte_off = static_cast<uint64_t>(plan.local_reduce_layout.token_group_byte_offset(0, pe.staging_tok_off));
    SYMM_HOST_ASSERT(g0_byte_off % kDataUnitBytes == 0, "Reduce staging group 0 offset must be 16-byte aligned");
    const uint64_t staging_off16 = g0_byte_off / kDataUnitBytes;
    SYMM_HOST_ASSERT(staging_off16 <= std::numeric_limits<uint32_t>::max(), "ReduceSrcEntry staging_off16 overflows uint32_t");

    uint64_t lse_off4 = 0;
    if (has_lse) {
      const uint64_t lse_byte_off = static_cast<uint64_t>(plan.local_reduce_layout.token_lse_byte_offset(pe.staging_tok_off));
      SYMM_HOST_ASSERT(lse_byte_off % kLseUnitBytes == 0, "Reduce staging LSE offset must be 4-byte aligned");
      lse_off4 = lse_byte_off / kLseUnitBytes;
      SYMM_HOST_ASSERT(lse_off4 <= std::numeric_limits<uint32_t>::max(), "ReduceSrcEntry lse_staging_off4 overflows uint32_t");
    }

    plan.reduce_src_entries.push_back(
        ReduceSrcEntry{
            static_cast<uint32_t>(staging_off16),
            static_cast<uint32_t>(lse_off4),
            plan.local_reduce_layout.group_stride_units,
            pe.src_rank,
        });
  }

  // Emit per-destination staging transfers in rotated peer order (rank + 1 + dst_step) % world_size
  // so concurrent senders target distinct owners at each step and self-staging runs last.
  plan.send_schedule.target_task_offsets[0] = 0;
  plan.send_schedule.num_targets = 0;
  for (int dst_step = 0; dst_step < world_size; ++dst_step) {
    const int dst = (rank + 1 + dst_step) % world_size;
    const auto coalesced = coalesce_token_intervals(send_splits[rank][dst], recv_splits[rank][dst]);
    if (coalesced.empty()) {
      continue;
    }
    for (const auto& iv : coalesced) {
      plan.total_send_tokens += iv.num_tokens;
    }
    if (dst == rank) {
      plan.has_self_target = true;
    } else {
      plan.remote_notify_ranks.push_back(dst);
    }

    const auto& dst_layout = reduce_layouts[dst];
    if (has_lse) {
      emit_lse_transfers_for_target(dst, coalesced, dst_layout.lse_offset, lse_row_bytes, /*emit_ce=*/false, plan.ce_segments, plan.chunk_tasks);
    }
    for (int g = 0; g < num_groups; ++g) {
      emit_data_transfers_for_target(
          dst,
          static_cast<uint8_t>(g),
          coalesced,
          dst_layout.group_offset[g],
          plan.input_tb[g],
          plan.comm_tb[g],
          /*emit_ce=*/false,
          plan.ce_segments,
          plan.chunk_tasks);
    }
    SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "chunk_tasks count overflows uint32_t");
    const uint32_t target_slot = plan.send_schedule.num_targets++;
    plan.send_schedule.target_ranks[target_slot] = static_cast<uint8_t>(dst);
    plan.send_schedule.target_task_offsets[target_slot + 1] = static_cast<uint32_t>(plan.chunk_tasks.size());
  }
  std::sort(plan.remote_notify_ranks.begin(), plan.remote_notify_ranks.end());

  for (int src = 0; src < world_size; ++src) {
    if (recv_splits[src][rank].empty()) {
      continue;
    }
    if (src == rank) {
      plan.has_self_source = true;
    } else {
      plan.remote_wait_ranks.push_back(src);
    }
  }

  return plan;
}

} // namespace magi_attn_comm::grpcoll_symm
