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
#include <bit>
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
  uint32_t src_rel_tok_off = 0;
  uint16_t chunk_base_idx = 0;
  uint16_t src_rank = 0;
};

struct RawReduceSplit {
  size_t out_tok_off = 0;
  size_t num_tokens = 0;
  uint32_t seen_mask = 0;
};

struct LocalReduceSplitBuild {
  uint32_t out_token_off = 0;
  uint32_t num_tokens = 0;
  uint32_t src_entry_off = 0;
  uint32_t num_srcs = 0;
  int arrival_step = -1;
};

void validate_world_and_rank(int rank, int world_size) {
  SYMM_HOST_ASSERT(world_size >= 1 && world_size <= kMaxLsaRanks, "world_size must be in [1, 8]");
  SYMM_HOST_ASSERT(rank >= 0 && rank < world_size, "rank must be in [0, world_size)");
}

int validate_tb_vectors(const std::vector<size_t>& input_tb, const std::vector<size_t>& comm_tb, const std::vector<size_t>& output_tb, bool is_reduce, bool has_lse) {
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

  if (is_reduce && num_groups > 1) {
    const size_t gcd_ic0 = std::gcd(input_tb[0], comm_tb[0]);
    const size_t in_r0 = input_tb[0] / gcd_ic0;
    const size_t cm_r0 = comm_tb[0] / gcd_ic0;
    const size_t gcd_oc0 = std::gcd(output_tb[0], comm_tb[0]);
    const size_t out_r0 = output_tb[0] / gcd_oc0;
    const size_t cm_or0 = comm_tb[0] / gcd_oc0;
    for (size_t g = 1; g < num_groups; ++g) {
      if (has_lse) {
        SYMM_HOST_ASSERT(input_tb[g] == input_tb[0], "group_reduce with LSE requires identical input_tb across all data groups");
        SYMM_HOST_ASSERT(comm_tb[g] == comm_tb[0], "group_reduce with LSE requires identical comm_tb across all data groups");
        SYMM_HOST_ASSERT(output_tb[g] == output_tb[0], "group_reduce with LSE requires identical output_tb across all data groups");
      }
      const size_t gcd_icg = std::gcd(input_tb[g], comm_tb[g]);
      SYMM_HOST_ASSERT(
          (input_tb[g] / gcd_icg) == in_r0 && (comm_tb[g] / gcd_icg) == cm_r0, "group_reduce requires consistent input/comm dtype ratio across all data groups");
      const size_t gcd_ocg = std::gcd(output_tb[g], comm_tb[g]);
      SYMM_HOST_ASSERT(
          (output_tb[g] / gcd_ocg) == out_r0 && (comm_tb[g] / gcd_ocg) == cm_or0, "group_reduce requires consistent output/comm dtype ratio across all data groups");
    }
  }

  return static_cast<int>(num_groups);
}

bool can_fit_reduce_slot(size_t staging_tokens, int num_groups, const std::array<size_t, kMaxDataGroups>& tb_per_group, size_t max_bytes) noexcept {
  size_t cursor = 0;
  size_t raw_end = 0;
  for (int g = 0; g < num_groups; ++g) {
    const size_t tb = tb_per_group[static_cast<size_t>(g)];
    if (tb == 0 || (tb % kDataUnitBytes) != 0 || staging_tokens > max_bytes / tb) {
      return false;
    }
    const size_t g_bytes = staging_tokens * tb;
    if (cursor > max_bytes - g_bytes) {
      return false;
    }
    raw_end = cursor + g_bytes;
    cursor = align_up(raw_end, kGroupAlignBytes);
  }
  return align_up(raw_end, kSlotAlignBytes) <= max_bytes;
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

void emit_zero_fill_transfers_for_local_slot(
    int self_rank,
    uint8_t group_idx,
    const std::vector<SplitSpan>& zero_spans,
    size_t dst_group_offset,
    size_t dst_tb,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  for (const auto& sp : zero_spans) {
    const uint64_t dst_byte_off = static_cast<uint64_t>(dst_group_offset) + static_cast<uint64_t>(sp.tok_off) * static_cast<uint64_t>(dst_tb);
    const uint64_t seg_dst_bytes = static_cast<uint64_t>(sp.num_tokens) * static_cast<uint64_t>(dst_tb);
    SYMM_HOST_ASSERT(seg_dst_bytes > 0, "Zero-fill segment must be non-empty");
    SYMM_HOST_ASSERT(dst_byte_off <= kMaxDataOffsetBytes - seg_dst_bytes, "Zero-fill offset exceeds 64 GiB uint32_t 16-byte offset limit");

    if (emit_ce) {
      ce_segments.push_back(
          CeSegment{
              0ULL,
              dst_byte_off,
              seg_dst_bytes,
              static_cast<uint16_t>(self_rank),
              group_idx,
              kChunkTaskFlagZeroFill,
          });
    }

    uint64_t dst_rel = 0;
    while (dst_rel < seg_dst_bytes) {
      const uint64_t chunk_dst_bytes = std::min<uint64_t>(seg_dst_bytes - dst_rel, kMaxTmaChunkBytes);
      const uint64_t c_dst = dst_byte_off + dst_rel;
      SYMM_HOST_ASSERT(c_dst % kDataUnitBytes == 0 && chunk_dst_bytes % kDataUnitBytes == 0, "Zero-fill chunk offset and size must be multiples of 16 bytes");
      const uint64_t dst_units = c_dst / kDataUnitBytes;
      SYMM_HOST_ASSERT(dst_units <= std::numeric_limits<uint32_t>::max(), "Zero-fill chunk offset overflows uint32_t 16-byte units");
      chunk_tasks.push_back(
          ChunkTask{
              0u,
              static_cast<uint32_t>(dst_units),
              static_cast<uint32_t>(chunk_dst_bytes),
              static_cast<uint16_t>(self_rank),
              group_idx,
              kChunkTaskFlagZeroFill,
          });
      dst_rel += chunk_dst_bytes;
    }
  }
}

void append_coalesced_transfer_interval(std::vector<TokenTransferInterval>& list, size_t src_off, size_t dst_off, size_t len) {
  if (len == 0) {
    return;
  }
  if (!list.empty()) {
    auto& back = list.back();
    if (back.src_tok_off + back.num_tokens == src_off && back.dst_tok_off + back.num_tokens == dst_off) {
      back.num_tokens += len;
      return;
    }
  }
  list.push_back(TokenTransferInterval{src_off, dst_off, len});
}

void append_coalesced_split_span(std::vector<SplitSpan>& list, size_t tok_off, size_t len) {
  if (len == 0) {
    return;
  }
  if (!list.empty()) {
    auto& back = list.back();
    if (back.tok_off + back.num_tokens == tok_off) {
      back.num_tokens += len;
      return;
    }
  }
  list.push_back(SplitSpan{tok_off, len});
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
  const bool has_lse = lse_elem_bytes != 0;
  validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);
  const int num_groups = validate_tb_vectors(input_tb, comm_tb, output_tb, /*is_reduce=*/false, has_lse);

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
  plan.requires_dtype_cast = false;
  plan.can_use_sync_single_stream = true;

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
  uint64_t cast_staging_bytes = static_cast<uint64_t>(plan.staging_num_tokens) * static_cast<uint64_t>(lse_row_bytes);
  for (int g = 0; g < num_groups; ++g) {
    cast_staging_bytes += static_cast<uint64_t>(plan.staging_num_tokens) * static_cast<uint64_t>(plan.comm_tb[g]);
  }
  plan.total_staging_bytes = cast_staging_bytes;
  plan.total_recv_tokens = out_tokens_per_rank[rank];
  plan.local_cast_layout = cast_layouts[rank];
  plan.local_slot_bytes = cast_layouts[rank].slot_bytes;
  plan.max_slot_bytes = max_slot_bytes;

  // Emit per-destination transfers in rotated peer order (rank + 1 + dst_step) % world_size
  // so concurrent senders target distinct receivers at each step and self-transfers run last.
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
  const bool has_lse = lse_elem_bytes != 0;
  validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);
  const int num_groups = validate_tb_vectors(input_tb, comm_tb, output_tb, /*is_reduce=*/true, has_lse);

  const size_t ws = static_cast<size_t>(world_size);
  SYMM_HOST_ASSERT(
      input_split_sizes_per_rank.size() == ws && output_split_sizes_per_rank.size() == ws && dst_index_per_rank.size() == ws && src_indices_per_rank.size() == ws,
      "All per-rank group_reduce routing tables must have length world_size");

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
  plan.requires_dtype_cast = requires_dtype_cast;
  plan.can_use_sync_single_stream = true;

  for (int g = 0; g < num_groups; ++g) {
    plan.input_tb[g] = input_tb[g];
    plan.comm_tb[g] = comm_tb[g];
    plan.output_tb[g] = output_tb[g];
  }

  const size_t lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;

  std::vector<size_t> in_tokens_per_rank(ws, 0);
  std::vector<size_t> out_tokens_per_rank(ws, 0);
  std::vector<size_t> staging_tokens_per_rank(ws, 0);
  std::vector<uint32_t> macro_chunk_tokens_per_rank(ws, 0);
  std::vector<std::array<size_t, kMaxLsaRanks>> recv_tokens_from_src(ws);
  std::vector<std::array<size_t, kMaxLsaRanks>> src_staging_base(ws);
  std::vector<std::array<uint16_t, kMaxLsaRanks>> chunk_slot_base(ws);
  std::vector<std::vector<std::vector<SplitSpan>>> send_splits(ws, std::vector<std::vector<SplitSpan>>(ws));
  std::vector<std::vector<std::vector<SplitSpan>>> recv_splits(ws, std::vector<std::vector<SplitSpan>>(ws));
  std::vector<std::vector<std::vector<SplitSpan>>> direct_out_splits(ws, std::vector<std::vector<SplitSpan>>(ws));

  std::vector<PendingReduceEntry> local_pending_entries;
  std::vector<std::vector<RawReduceSplit>> raw_splits_per_rank(ws);
  std::vector<LocalReduceSplitBuild> local_builds;

  uint64_t bytes_per_staging_tok = static_cast<uint64_t>(lse_row_bytes);
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(static_cast<uint64_t>(plan.comm_tb[g]) <= std::numeric_limits<uint64_t>::max() - bytes_per_staging_tok, "Per-token staging byte size overflow");
    bytes_per_staging_tok += static_cast<uint64_t>(plan.comm_tb[g]);
  }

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

    auto& raw_splits = raw_splits_per_rank[r];
    raw_splits.clear();
    recv_tokens_from_src[r].fill(0);
    src_staging_base[r].fill(0);
    chunk_slot_base[r].fill(0);

    size_t out_cursor = 0;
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

      if (sz > 0) {
        SYMM_HOST_ASSERT(
            out_cursor <= std::numeric_limits<uint32_t>::max() && sz <= std::numeric_limits<uint32_t>::max(),
            "ReduceSplitDesc token offset or count overflows uint32_t");
        for (int src = 0; src < world_size; ++src) {
          if ((seen_mask & (uint32_t{1} << src)) != 0u) {
            SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - recv_tokens_from_src[r][src], "Per-source staging token count overflow");
            recv_tokens_from_src[r][src] += sz;
          }
        }

        if (!raw_splits.empty() && raw_splits.back().seen_mask == seen_mask && raw_splits.back().out_tok_off + raw_splits.back().num_tokens == out_cursor &&
            raw_splits.back().num_tokens <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - sz) {
          raw_splits.back().num_tokens += sz;
        } else {
          raw_splits.push_back(RawReduceSplit{out_cursor, sz, seen_mask});
        }

        SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - out_cursor, "Output token count overflow");
        out_cursor += sz;
      }
    }

    out_tokens_per_rank[r] = out_cursor;

    // Group staging tokens contiguously per source rank so multi-split sender streams coalesce
    // into contiguous transfers and map monotonically to per-source macro-chunk indices.
    size_t staging_cursor = 0;
    size_t max_src_tokens_r = 0;
    int num_remote_srcs_r = 0;
    for (int src = 0; src < world_size; ++src) {
      src_staging_base[r][src] = staging_cursor;
      const size_t tok_cnt = recv_tokens_from_src[r][src];
      SYMM_HOST_ASSERT(tok_cnt <= std::numeric_limits<size_t>::max() - staging_cursor, "Reduce staging token count overflow");
      staging_cursor += tok_cnt;
      if (tok_cnt > max_src_tokens_r) {
        max_src_tokens_r = tok_cnt;
      }
      if (src != r && tok_cnt > 0) {
        ++num_remote_srcs_r;
      }
    }
    staging_tokens_per_rank[r] = staging_cursor;

    validate_rank_tensor_bounds(in_tokens_per_rank[r], out_tokens_per_rank[r], num_groups, plan.input_tb, plan.output_tb, has_lse, lse_row_bytes);

    SYMM_HOST_ASSERT(
        staging_cursor == 0 || bytes_per_staging_tok <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(staging_cursor),
        "Total staging byte size overflow");
    const uint64_t total_staging_bytes_r = static_cast<uint64_t>(staging_cursor) * bytes_per_staging_tok;
    const uint64_t sync_single_stream_max_bytes_r =
        std::max(kSyncSingleStreamReduceMaxBytes, static_cast<uint64_t>(num_remote_srcs_r) * kMultiPeerReduceMacroChunkBytes);
    if (total_staging_bytes_r > sync_single_stream_max_bytes_r) {
      plan.can_use_sync_single_stream = false;
    }
    const uint64_t target_chunk_bytes = (num_remote_srcs_r >= 4)
        ? kMultiPeerReduceMacroChunkBytes
        : std::clamp<uint64_t>(ceil_div(total_staging_bytes_r, uint64_t{16}), kMinPairReduceMacroChunkBytes, kMaxPairReduceMacroChunkBytes);
    const size_t target_mc_tokens = static_cast<size_t>(ceil_div(target_chunk_bytes, bytes_per_staging_tok));
    const size_t budget_mc_tokens = max_src_tokens_r > 0 ? ceil_div(max_src_tokens_r, kMaxReduceMacroChunksPerPeer) : size_t{1};
    const size_t mc_tokens_r = align_up(std::max<size_t>(1, std::max(target_mc_tokens, budget_mc_tokens)), size_t{4});
    SYMM_HOST_ASSERT(mc_tokens_r <= std::numeric_limits<uint32_t>::max(), "macro_chunk_tokens overflows uint32_t");
    macro_chunk_tokens_per_rank[r] = static_cast<uint32_t>(mc_tokens_r);

    size_t chunk_cursor = 0;
    for (int src = 0; src < world_size; ++src) {
      chunk_slot_base[r][src] = static_cast<uint16_t>(chunk_cursor);
      const size_t tok_cnt = recv_tokens_from_src[r][src];
      if (tok_cnt > 0) {
        const size_t src_chunks = ceil_div(tok_cnt, mc_tokens_r);
        SYMM_HOST_ASSERT(src_chunks <= kMaxReduceMacroChunksPerPeer, "Per-source macro-chunk count exceeds kMaxReduceMacroChunksPerPeer");
        chunk_cursor += src_chunks;
      }
    }
    SYMM_HOST_ASSERT(chunk_cursor <= kMaxReduceMacroChunks, "Receiver macro-chunk count exceeds kMaxReduceMacroChunks");

    std::array<size_t, kMaxLsaRanks> src_rel_cursor{};
    size_t entry_count_on_rank = 0;
    if (r == rank) {
      local_builds.clear();
      local_builds.reserve(raw_splits.size());
    }

    for (const auto& rsp : raw_splits) {
      std::array<int, kMaxLsaRanks> sorted_srcs{};
      uint32_t num_srcs = 0;
      int max_arrival_step = -1;
      for (int src = 0; src < world_size; ++src) {
        if ((rsp.seen_mask & (uint32_t{1} << src)) != 0u) {
          sorted_srcs[num_srcs++] = src;
          const int step = (r - src - 1 + world_size) % world_size;
          if (step > max_arrival_step) {
            max_arrival_step = step;
          }
        }
      }

      SYMM_HOST_ASSERT(entry_count_on_rank <= static_cast<size_t>(kMaxReduceSrcEntryOffset), "ReduceSrcEntry offset exceeds 28-bit limit");
      const uint32_t src_entry_off = static_cast<uint32_t>(entry_count_on_rank);

      for (uint32_t k = 0; k < num_srcs; ++k) {
        const int src = sorted_srcs[k];
        const size_t rel_tok = src_rel_cursor[src];
        const size_t staging_tok = src_staging_base[r][src] + rel_tok;
        recv_splits[src][r].push_back(SplitSpan{staging_tok, rsp.num_tokens});
        direct_out_splits[src][r].push_back(SplitSpan{rsp.out_tok_off, rsp.num_tokens});
        if (r == rank) {
          SYMM_HOST_ASSERT(rel_tok <= std::numeric_limits<uint32_t>::max(), "ReduceSrcEntry src_rel_tok_off overflows uint32_t");
          local_pending_entries.push_back(
              PendingReduceEntry{
                  staging_tok,
                  static_cast<uint32_t>(rel_tok),
                  chunk_slot_base[r][src],
                  static_cast<uint16_t>(src),
              });
        }
        src_rel_cursor[src] += rsp.num_tokens;
      }
      entry_count_on_rank += static_cast<size_t>(num_srcs);

      if (r == rank) {
        local_builds.push_back(
            LocalReduceSplitBuild{
                static_cast<uint32_t>(rsp.out_tok_off),
                static_cast<uint32_t>(rsp.num_tokens),
                src_entry_off,
                num_srcs,
                max_arrival_step,
            });
      }
    }

    if (r == rank) {
      std::stable_sort(
          local_builds.begin(), local_builds.end(), [](const LocalReduceSplitBuild& a, const LocalReduceSplitBuild& b) { return a.arrival_step < b.arrival_step; });
      uint32_t sched_cursor = 0;
      plan.reduce_splits.reserve(local_builds.size());
      for (const auto& lb : local_builds) {
        plan.reduce_splits.push_back(
            ReduceSplitDesc{
                sched_cursor,
                lb.out_token_off,
                lb.num_tokens,
                ReduceSplitDesc::pack_src_entry(lb.src_entry_off, lb.num_srcs),
            });
        sched_cursor += lb.num_tokens;
      }
      SYMM_HOST_ASSERT(static_cast<size_t>(sched_cursor) == out_cursor, "Scheduled reduce token count mismatch");
    }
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
  plan.total_staging_bytes = static_cast<uint64_t>(plan.staging_num_tokens) * bytes_per_staging_tok;
  plan.total_recv_tokens = staging_tokens_per_rank[rank];
  plan.local_reduce_layout = reduce_layouts[rank];
  plan.local_slot_bytes = reduce_layouts[rank].slot_bytes;
  plan.max_slot_bytes = max_slot_bytes;
  plan.reduce_macro_chunk_tokens = macro_chunk_tokens_per_rank[rank];

  // Materialize local owner ReduceSrcEntry table from local_reduce_layout.
  plan.reduce_src_entries.reserve(local_pending_entries.size());
  for (const auto& pe : local_pending_entries) {
    SYMM_HOST_ASSERT(pe.staging_tok_off <= std::numeric_limits<uint32_t>::max(), "ReduceSrcEntry staging_tok_off overflows uint32_t");

    uint64_t lse_off4 = 0;
    if (has_lse) {
      const uint64_t lse_byte_off = static_cast<uint64_t>(plan.local_reduce_layout.token_lse_byte_offset(pe.staging_tok_off));
      SYMM_HOST_ASSERT(lse_byte_off % kLseUnitBytes == 0, "Reduce staging LSE offset must be 4-byte aligned");
      lse_off4 = lse_byte_off / kLseUnitBytes;
      SYMM_HOST_ASSERT(lse_off4 <= std::numeric_limits<uint32_t>::max(), "ReduceSrcEntry lse_staging_off4 overflows uint32_t");
    }

    plan.reduce_src_entries.push_back(
        ReduceSrcEntry{
            static_cast<uint32_t>(pe.staging_tok_off),
            static_cast<uint32_t>(lse_off4),
            pe.src_rel_tok_off,
            pe.chunk_base_idx,
            pe.src_rank,
        });
  }

  // Emit per-destination staging transfers in rotated peer order (rank + 1 + dst_step) % world_size
  // sliced along receiver macro-chunk boundaries so all send CTAs cooperate on one peer's macro-chunk
  // at a time before publishing macro-chunk arrival, while also collecting unsplit Copy Engine segments.
  const bool candidate_for_ce = (!requires_dtype_cast && !has_lse && plan.input_tb == plan.comm_tb);
  std::vector<TokenTransferInterval> chunk_ivs;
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
    if (candidate_for_ce) {
      for (int g = 0; g < num_groups; ++g) {
        const size_t in_tb_g = plan.input_tb[g];
        const size_t dst_off_g = dst_layout.group_offset[g];
        for (const auto& iv : coalesced) {
          plan.ce_segments.push_back(
              CeSegment{
                  static_cast<uint64_t>(iv.src_tok_off) * static_cast<uint64_t>(in_tb_g),
                  static_cast<uint64_t>(dst_off_g) + static_cast<uint64_t>(iv.dst_tok_off) * static_cast<uint64_t>(in_tb_g),
                  static_cast<uint64_t>(iv.num_tokens) * static_cast<uint64_t>(in_tb_g),
                  static_cast<uint16_t>(dst),
                  static_cast<uint8_t>(g),
                  0,
              });
        }
      }
    }

    const size_t dst_base = src_staging_base[dst][rank];
    const size_t total_dst_toks = recv_tokens_from_src[dst][rank];
    const size_t mc_tokens_dst = static_cast<size_t>(macro_chunk_tokens_per_rank[dst]);
    const size_t num_dst_chunks = ceil_div(total_dst_toks, mc_tokens_dst);

    size_t iv_idx = 0;
    size_t iv_rel = 0;
    for (size_t c = 0; c < num_dst_chunks; ++c) {
      const size_t chunk_end_dst = dst_base + std::min((c + 1) * mc_tokens_dst, total_dst_toks);
      chunk_ivs.clear();
      while (iv_idx < coalesced.size()) {
        const auto& iv = coalesced[iv_idx];
        const size_t cur_dst = iv.dst_tok_off + iv_rel;
        if (cur_dst >= chunk_end_dst) {
          break;
        }
        const size_t cur_src = iv.src_tok_off + iv_rel;
        const size_t step = std::min(iv.num_tokens - iv_rel, chunk_end_dst - cur_dst);
        chunk_ivs.push_back(TokenTransferInterval{cur_src, cur_dst, step});
        iv_rel += step;
        if (iv_rel == iv.num_tokens) {
          ++iv_idx;
          iv_rel = 0;
        }
      }
      SYMM_HOST_ASSERT(!chunk_ivs.empty(), "Macro-chunk slice must contain at least one transfer interval");
      SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "chunk_tasks count overflows uint32_t");
      const uint32_t task_begin = static_cast<uint32_t>(plan.chunk_tasks.size());

      if (has_lse) {
        emit_lse_transfers_for_target(dst, chunk_ivs, dst_layout.lse_offset, lse_row_bytes, /*emit_ce=*/false, plan.ce_segments, plan.chunk_tasks);
      }
      for (int g = 0; g < num_groups; ++g) {
        emit_data_transfers_for_target(
            dst,
            static_cast<uint8_t>(g),
            chunk_ivs,
            dst_layout.group_offset[g],
            plan.input_tb[g],
            plan.comm_tb[g],
            /*emit_ce=*/false,
            plan.ce_segments,
            plan.chunk_tasks);
      }

      SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "chunk_tasks count overflows uint32_t");
      const uint32_t task_end = static_cast<uint32_t>(plan.chunk_tasks.size());
      const uint16_t dst_chunk_idx = static_cast<uint16_t>(static_cast<size_t>(chunk_slot_base[dst][rank]) + c);
      plan.send_macro_chunks.push_back(
          SendMacroChunkDesc{
              task_begin,
              task_end,
              static_cast<uint16_t>(dst),
              dst_chunk_idx,
              0u,
          });
    }
    SYMM_HOST_ASSERT(iv_idx == coalesced.size() && iv_rel == 0, "Unconsumed coalesced transfer interval after macro-chunk slicing");
  }
  SYMM_HOST_ASSERT(plan.send_macro_chunks.size() <= kMaxReduceMacroChunks, "Sender macro-chunk count exceeds kMaxReduceMacroChunks");
  std::sort(plan.remote_notify_ranks.begin(), plan.remote_notify_ranks.end());

  if (candidate_for_ce && !plan.ce_segments.empty() && plan.ce_segments.size() <= kMaxCeSegments) {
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

  // Compile direct single-hop destination-output ChunkTasks targeting peer symmetric output tensors.
  if (!has_lse) {
    std::vector<CeSegment> unused_direct_ce;
    for (int dst_step = 0; dst_step < world_size; ++dst_step) {
      const int dst = (rank + 1 + dst_step) % world_size;
      const auto direct_coal = coalesce_token_intervals(send_splits[rank][dst], direct_out_splits[rank][dst]);
      if (direct_coal.empty()) {
        continue;
      }
      for (int g = 0; g < num_groups; ++g) {
        emit_data_transfers_for_target(
            dst,
            static_cast<uint8_t>(g),
            direct_coal,
            /*dst_group_offset=*/0,
            plan.input_tb[g],
            plan.output_tb[g],
            /*emit_ce=*/false,
            unused_direct_ce,
            plan.direct_chunk_tasks);
      }
    }
  }

  // Compute rank-independent global Copy Engine bulk preference across all active senders so all ranks
  // select identical execution protocols even on asymmetric routing topologies.
  if (!has_lse && world_size >= 2 && candidate_for_ce) {
    bool any_det_sender_active = false;
    bool all_active_senders_det_ce = true;
    for (int s_rank = 0; s_rank < world_size; ++s_rank) {
      size_t det_seg_count = 0;
      uint64_t det_ce_bytes = 0;
      for (int dst_step = 0; dst_step < world_size; ++dst_step) {
        const int dst = (s_rank + 1 + dst_step) % world_size;
        const auto coal = coalesce_token_intervals(send_splits[s_rank][dst], recv_splits[s_rank][dst]);
        if (coal.empty()) {
          continue;
        }
        det_seg_count += static_cast<size_t>(num_groups) * coal.size();
        for (int g = 0; g < num_groups; ++g) {
          for (const auto& iv : coal) {
            det_ce_bytes += static_cast<uint64_t>(iv.num_tokens) * static_cast<uint64_t>(plan.input_tb[g]);
          }
        }
      }
      if (det_seg_count > 0) {
        any_det_sender_active = true;
        if (det_seg_count > kMaxCeSegments || det_ce_bytes < static_cast<uint64_t>(det_seg_count) * kMinAvgCeSegmentBytes) {
          all_active_senders_det_ce = false;
          break;
        }
      }
    }
    plan.all_senders_prefer_bulk_ce = any_det_sender_active && all_active_senders_det_ce;
  }

  // Compile optional NVSwitch LSA multimem single-hop sum-reduction descriptors when
  // !has_lse && world_size >= 2 and multi-source splits (num_srcs >= 2) are present.
  if (!has_lse && world_size >= 2) {
    size_t total_mm_tokens = 0;
    std::vector<size_t> mm_owner_tokens(ws, 0);
    std::vector<size_t> mm_owner_contrib_tokens(ws, 0);
    std::vector<size_t> unicast_tokens_per_rank(ws, 0);
    std::vector<uint64_t> mm_uni_remote_send_tokens(ws, 0);
    std::vector<uint64_t> mm_uni_remote_recv_tokens(ws, 0);

    for (int owner = 0; owner < world_size; ++owner) {
      for (const auto& rsp : raw_splits_per_rank[owner]) {
        const uint32_t num_srcs = static_cast<uint32_t>(std::popcount(rsp.seen_mask));
        if (num_srcs >= 2u) {
          SYMM_HOST_ASSERT(rsp.num_tokens <= std::numeric_limits<size_t>::max() - total_mm_tokens, "Multimem token count overflow");
          total_mm_tokens += rsp.num_tokens;
          mm_owner_tokens[owner] += rsp.num_tokens;
          mm_owner_contrib_tokens[owner] += static_cast<size_t>(num_srcs) * rsp.num_tokens;
        } else if (num_srcs == 1u) {
          unicast_tokens_per_rank[owner] += rsp.num_tokens;
          const int only_src = std::countr_zero(rsp.seen_mask);
          if (only_src != owner) {
            mm_uni_remote_send_tokens[static_cast<size_t>(only_src)] += static_cast<uint64_t>(rsp.num_tokens);
            mm_uni_remote_recv_tokens[static_cast<size_t>(owner)] += static_cast<uint64_t>(rsp.num_tokens);
          }
        }
      }
    }

    if (total_mm_tokens > 0 && bytes_per_staging_tok <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(total_mm_tokens)) {
      const uint64_t total_mm_bytes = static_cast<uint64_t>(total_mm_tokens) * bytes_per_staging_tok;
      const size_t max_mm_owner_contrib = *std::max_element(mm_owner_contrib_tokens.begin(), mm_owner_contrib_tokens.end());
      constexpr uint64_t kSmallMultimemSlotBytes = 16ULL * 1024ULL * 1024ULL;
      const bool mm_density_ok = (total_mm_bytes <= kSmallMultimemSlotBytes) || (total_mm_tokens <= 2 * max_mm_owner_contrib);

      bool offset_bounds_ok = mm_density_ok && (total_mm_tokens <= static_cast<size_t>(kMaxMultimemStagingTokens)) && (total_mm_bytes <= kMaxDataOffsetBytes) &&
          can_fit_reduce_slot(total_mm_tokens, num_groups, plan.comm_tb, kMaxDataOffsetBytes);

      ReduceSlotLayout mm_layout{};
      std::vector<ReduceSlotLayout> unicast_layouts(ws);
      if (offset_bounds_ok) {
        mm_layout = ReduceSlotLayout::make(total_mm_tokens, num_groups, plan.comm_tb.data(), /*has_lse=*/false, 0, 0);
        for (int r = 0; r < world_size; ++r) {
          if (unicast_tokens_per_rank[r] > 0) {
            if (unicast_tokens_per_rank[r] > static_cast<size_t>(kMaxMultimemStagingTokens) ||
                !can_fit_reduce_slot(unicast_tokens_per_rank[r], num_groups, plan.comm_tb, kMaxDataOffsetBytes - mm_layout.slot_bytes)) {
              offset_bounds_ok = false;
              break;
            }
            unicast_layouts[r] = ReduceSlotLayout::make(unicast_tokens_per_rank[r], num_groups, plan.comm_tb.data(), /*has_lse=*/false, 0, 0);
            if (mm_layout.slot_bytes > kMaxDataOffsetBytes - unicast_layouts[r].slot_bytes) {
              offset_bounds_ok = false;
              break;
            }
          }
        }
      }

      if (offset_bounds_ok) {
        plan.can_use_multimem = true;
        plan.total_mm_tokens = total_mm_tokens;
        plan.total_mm_bytes = total_mm_bytes;
        for (int g = 0; g < num_groups; ++g) {
          const uint64_t mm_units = static_cast<uint64_t>(mm_layout.group_offset[g]) / kDataUnitBytes;
          SYMM_HOST_ASSERT(mm_units <= std::numeric_limits<uint32_t>::max(), "Multimem group base offset overflows uint32_t 16-byte units");
          plan.mm_group_base_units[g] = static_cast<uint32_t>(mm_units);
          if (unicast_tokens_per_rank[rank] > 0) {
            const uint64_t uni_byte_off = static_cast<uint64_t>(mm_layout.slot_bytes) + static_cast<uint64_t>(unicast_layouts[rank].group_offset[g]);
            SYMM_HOST_ASSERT(
                uni_byte_off % kDataUnitBytes == 0 && (uni_byte_off / kDataUnitBytes) <= std::numeric_limits<uint32_t>::max(),
                "Multimem unicast group base offset overflows uint32_t 16-byte units");
            plan.mm_unicast_group_base_units[g] = static_cast<uint32_t>(uni_byte_off / kDataUnitBytes);
          } else {
            plan.mm_unicast_group_base_units[g] = 0u;
          }
        }

        const size_t max_det_staging_tokens = *std::max_element(staging_tokens_per_rank.begin(), staging_tokens_per_rank.end());
        const uint64_t max_det_staging_bytes = static_cast<uint64_t>(max_det_staging_tokens) * bytes_per_staging_tok;
        plan.mm_defer_prefer_unicast_ce = plan.all_senders_prefer_bulk_ce && (total_mm_bytes * 3ULL > max_det_staging_bytes);

        uint64_t max_direct_rank_tokens = 0;
        uint64_t max_mm_rank_tokens = 0;
        for (int r = 0; r < world_size; ++r) {
          uint64_t direct_send_r = 0;
          uint64_t direct_recv_r = 0;
          for (int peer = 0; peer < world_size; ++peer) {
            if (peer == r) {
              continue;
            }
            direct_send_r += static_cast<uint64_t>(recv_tokens_from_src[static_cast<size_t>(peer)][static_cast<size_t>(r)]);
            direct_recv_r += static_cast<uint64_t>(recv_tokens_from_src[static_cast<size_t>(r)][static_cast<size_t>(peer)]);
          }
          max_direct_rank_tokens = std::max(max_direct_rank_tokens, direct_send_r + direct_recv_r);

          const uint64_t mm_rank_r = static_cast<uint64_t>(total_mm_tokens) + static_cast<uint64_t>(mm_owner_tokens[static_cast<size_t>(r)]) +
              mm_uni_remote_send_tokens[static_cast<size_t>(r)] + mm_uni_remote_recv_tokens[static_cast<size_t>(r)];
          max_mm_rank_tokens = std::max(max_mm_rank_tokens, mm_rank_r);
        }
        plan.mm_prefer_direct_symm_out = (max_direct_rank_tokens <= max_mm_rank_tokens);

        struct ExpectedOwnerRecv {
          bool is_mm = false;
          size_t dst_tok_off = 0;
          size_t num_tokens = 0;
        };

        std::vector<TokenTransferInterval> local_mm_copy_intervals;
        std::vector<SplitSpan> local_mm_zero_spans;
        std::vector<std::vector<TokenTransferInterval>> unicast_intervals_to_dst(ws);
        std::array<bool, kMaxLsaRanks> unicast_remote_notify{};
        std::array<bool, kMaxLsaRanks> unicast_remote_wait{};

        size_t mm_tok_cursor = 0;
        uint32_t local_sched_cursor = 0;
        std::vector<ExpectedOwnerRecv> expected_for_owner;

        for (int owner = 0; owner < world_size; ++owner) {
          expected_for_owner.clear();
          size_t uni_tok_cursor_owner = 0;

          for (const auto& rsp : raw_splits_per_rank[owner]) {
            const uint32_t num_srcs = static_cast<uint32_t>(std::popcount(rsp.seen_mask));
            if (num_srcs >= 2u) {
              const size_t cur_mm_off = mm_tok_cursor;
              mm_tok_cursor += rsp.num_tokens;
              if ((rsp.seen_mask & (uint32_t{1} << rank)) != 0u) {
                expected_for_owner.push_back(ExpectedOwnerRecv{true, cur_mm_off, rsp.num_tokens});
              } else {
                append_coalesced_split_span(local_mm_zero_spans, cur_mm_off, rsp.num_tokens);
              }
              if (owner == rank) {
                plan.mm_reduce_splits.push_back(
                    MultimemReduceSplitDesc{
                        local_sched_cursor,
                        static_cast<uint32_t>(rsp.out_tok_off),
                        static_cast<uint32_t>(rsp.num_tokens),
                        MultimemReduceSplitDesc::pack_tok_and_mode(static_cast<uint32_t>(cur_mm_off), MultimemSplitMode::kMultimem),
                    });
                local_sched_cursor += static_cast<uint32_t>(rsp.num_tokens);
              }
            } else if (num_srcs == 1u) {
              const size_t cur_uni_off = uni_tok_cursor_owner;
              uni_tok_cursor_owner += rsp.num_tokens;
              const int sole_src = std::countr_zero(rsp.seen_mask);
              if (sole_src == rank) {
                expected_for_owner.push_back(ExpectedOwnerRecv{false, cur_uni_off, rsp.num_tokens});
                if (owner != rank) {
                  unicast_remote_notify[static_cast<size_t>(owner)] = true;
                }
              }
              if (owner == rank) {
                if (sole_src != rank) {
                  unicast_remote_wait[static_cast<size_t>(sole_src)] = true;
                }
                plan.mm_reduce_splits.push_back(
                    MultimemReduceSplitDesc{
                        local_sched_cursor,
                        static_cast<uint32_t>(rsp.out_tok_off),
                        static_cast<uint32_t>(rsp.num_tokens),
                        MultimemReduceSplitDesc::pack_tok_and_mode(static_cast<uint32_t>(cur_uni_off), MultimemSplitMode::kUnicast),
                    });
                local_sched_cursor += static_cast<uint32_t>(rsp.num_tokens);
              }
            } else {
              if (owner == rank) {
                plan.mm_reduce_splits.push_back(
                    MultimemReduceSplitDesc{
                        local_sched_cursor,
                        static_cast<uint32_t>(rsp.out_tok_off),
                        static_cast<uint32_t>(rsp.num_tokens),
                        MultimemReduceSplitDesc::pack_tok_and_mode(0u, MultimemSplitMode::kZeroSource),
                    });
                local_sched_cursor += static_cast<uint32_t>(rsp.num_tokens);
              }
            }
          }

          const auto& s_list = send_splits[rank][owner];
          size_t si = 0;
          size_t s_rel = 0;
          size_t ei = 0;
          size_t e_rel = 0;
          while (si < s_list.size() && ei < expected_for_owner.size()) {
            const size_t s_rem = s_list[si].num_tokens - s_rel;
            const size_t e_rem = expected_for_owner[ei].num_tokens - e_rel;
            const size_t step = std::min(s_rem, e_rem);
            const size_t s_off = s_list[si].tok_off + s_rel;
            const size_t d_off = expected_for_owner[ei].dst_tok_off + e_rel;
            if (expected_for_owner[ei].is_mm) {
              append_coalesced_transfer_interval(local_mm_copy_intervals, s_off, d_off, step);
            } else {
              append_coalesced_transfer_interval(unicast_intervals_to_dst[owner], s_off, d_off, step);
            }
            s_rel += step;
            if (s_rel == s_list[si].num_tokens) {
              ++si;
              s_rel = 0;
            }
            e_rel += step;
            if (e_rel == expected_for_owner[ei].num_tokens) {
              ++ei;
              e_rel = 0;
            }
          }
          SYMM_HOST_ASSERT(si == s_list.size() && ei == expected_for_owner.size(), "Multimem sender/receiver stream mismatch");
        }
        SYMM_HOST_ASSERT(mm_tok_cursor == total_mm_tokens, "Multimem total token cursor mismatch");
        SYMM_HOST_ASSERT(static_cast<size_t>(local_sched_cursor) == out_tokens_per_rank[rank], "Multimem scheduled output token count mismatch");

        if (!local_mm_copy_intervals.empty()) {
          for (int g = 0; g < num_groups; ++g) {
            emit_data_transfers_for_target(
                rank,
                static_cast<uint8_t>(g),
                local_mm_copy_intervals,
                mm_layout.group_offset[g],
                plan.input_tb[g],
                plan.comm_tb[g],
                candidate_for_ce,
                plan.mm_ce_segments,
                plan.mm_chunk_tasks);
          }
        }

        if (!local_mm_zero_spans.empty()) {
          for (int g = 0; g < num_groups; ++g) {
            emit_zero_fill_transfers_for_local_slot(
                rank,
                static_cast<uint8_t>(g),
                local_mm_zero_spans,
                mm_layout.group_offset[g],
                plan.comm_tb[g],
                candidate_for_ce,
                plan.mm_ce_segments,
                plan.mm_chunk_tasks);
          }
        }

        for (int dst_step = 0; dst_step < world_size; ++dst_step) {
          const int dst = (rank + 1 + dst_step) % world_size;
          if (unicast_intervals_to_dst[dst].empty()) {
            continue;
          }
          for (int g = 0; g < num_groups; ++g) {
            emit_data_transfers_for_target(
                dst,
                static_cast<uint8_t>(g),
                unicast_intervals_to_dst[dst],
                mm_layout.slot_bytes + unicast_layouts[dst].group_offset[g],
                plan.input_tb[g],
                plan.comm_tb[g],
                candidate_for_ce,
                plan.mm_ce_segments,
                plan.mm_chunk_tasks);
          }
        }
        SYMM_HOST_ASSERT(plan.mm_chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "mm_chunk_tasks count overflows uint32_t");

        if (candidate_for_ce && !plan.mm_ce_segments.empty() && plan.mm_ce_segments.size() <= kMaxCeSegments) {
          uint64_t total_mm_ce_bytes = 0;
          size_t num_zero_segs = 0;
          for (const auto& seg : plan.mm_ce_segments) {
            total_mm_ce_bytes += seg.nbytes;
            if ((seg.flags & kChunkTaskFlagZeroFill) != 0u) {
              ++num_zero_segs;
            }
          }
          const uint64_t min_total_bytes = static_cast<uint64_t>(plan.mm_ce_segments.size()) * kMinAvgCeSegmentBytes;
          plan.mm_can_use_ce = (num_zero_segs <= 16) && (total_mm_ce_bytes >= min_total_bytes);
        }
        if (!plan.mm_can_use_ce) {
          std::vector<CeSegment>().swap(plan.mm_ce_segments);
        }

        for (int peer = 0; peer < world_size; ++peer) {
          if (peer == rank) {
            continue;
          }
          if ((mm_owner_tokens[peer] > 0) || unicast_remote_notify[static_cast<size_t>(peer)]) {
            plan.mm_remote_notify_ranks.push_back(peer);
          }
          if ((mm_owner_tokens[rank] > 0) || unicast_remote_wait[static_cast<size_t>(peer)]) {
            plan.mm_remote_wait_ranks.push_back(peer);
          }
        }
        SYMM_HOST_ASSERT(!plan.mm_reduce_splits.empty() || plan.mm_remote_wait_ranks.empty(), "Empty mm_reduce_splits cannot have remote wait peers");

        for (int r = 0; r < world_size; ++r) {
          const size_t mm_slot_r = mm_layout.slot_bytes + (unicast_tokens_per_rank[r] > 0 ? unicast_layouts[r].slot_bytes : 0);
          plan.slot_bytes_per_rank[r] = std::max(plan.slot_bytes_per_rank[r], mm_slot_r);
          plan.max_slot_bytes = std::max(plan.max_slot_bytes, mm_slot_r);
        }
        plan.local_slot_bytes = plan.slot_bytes_per_rank[rank];
      }
    }
  }

  return plan;
}

} // namespace magi_attn_comm::grpcoll_symm
