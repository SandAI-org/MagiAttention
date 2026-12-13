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

size_t checked_add_size(size_t a, size_t b, const char* err_msg) {
  SYMM_HOST_ASSERT(b <= std::numeric_limits<size_t>::max() - a, err_msg);
  return a + b;
}

uint32_t to_u32_checked(uint64_t val, const char* err_msg) {
  SYMM_HOST_ASSERT(val <= std::numeric_limits<uint32_t>::max(), err_msg);
  return static_cast<uint32_t>(val);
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

struct PaddedSplitErrors {
  const char* len_mismatch;
  const char* neg_size;
  const char* pad_nonzero;
  const char* pad_not_tail;
  const char* peer_range;
  const char* count_overflow;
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
    const size_t gcd_oc0 = std::gcd(output_tb[0], comm_tb[0]);
    for (size_t g = 1; g < num_groups; ++g) {
      if (has_lse) {
        SYMM_HOST_ASSERT(input_tb[g] == input_tb[0], "group_reduce with LSE requires identical input_tb across all data groups");
        SYMM_HOST_ASSERT(comm_tb[g] == comm_tb[0], "group_reduce with LSE requires identical comm_tb across all data groups");
        SYMM_HOST_ASSERT(output_tb[g] == output_tb[0], "group_reduce with LSE requires identical output_tb across all data groups");
      }
      const size_t gcd_icg = std::gcd(input_tb[g], comm_tb[g]);
      SYMM_HOST_ASSERT(
          (input_tb[g] / gcd_icg) == (input_tb[0] / gcd_ic0) && (comm_tb[g] / gcd_icg) == (comm_tb[0] / gcd_ic0),
          "group_reduce requires consistent input/comm dtype ratio across all data groups");
      const size_t gcd_ocg = std::gcd(output_tb[g], comm_tb[g]);
      SYMM_HOST_ASSERT(
          (output_tb[g] / gcd_ocg) == (output_tb[0] / gcd_oc0) && (comm_tb[g] / gcd_ocg) == (comm_tb[0] / gcd_oc0),
          "group_reduce requires consistent output/comm dtype ratio across all data groups");
    }
  }
  return static_cast<int>(num_groups);
}

TransferPlan make_base_plan(
    TransferPlanKind kind,
    int rank,
    int world_size,
    const std::vector<size_t>& input_tb,
    const std::vector<size_t>& comm_tb,
    const std::vector<size_t>& output_tb,
    size_t num_heads,
    size_t lse_elem_bytes,
    bool requires_dtype_cast) {
  validate_world_and_rank(rank, world_size);
  const bool has_lse = lse_elem_bytes != 0;
  validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);
  const int num_groups = validate_tb_vectors(input_tb, comm_tb, output_tb, kind == TransferPlanKind::kReduce, has_lse);

  TransferPlan plan;
  plan.plan_id = next_transfer_plan_id();
  plan.kind = kind;
  plan.rank = rank;
  plan.world_size = world_size;
  plan.num_groups = num_groups;
  plan.has_lse = has_lse;
  plan.num_heads = num_heads;
  plan.lse_elem_bytes = lse_elem_bytes;
  plan.requires_dtype_cast = requires_dtype_cast;
  for (int g = 0; g < num_groups; ++g) {
    plan.input_tb[g] = input_tb[g];
    plan.comm_tb[g] = comm_tb[g];
    plan.output_tb[g] = output_tb[g];
  }
  return plan;
}

uint32_t parse_unique_peer_mask(const std::vector<int>& peers, int world_size, const char* range_err, const char* dup_err) {
  uint32_t seen_mask = 0;
  for (int p : peers) {
    SYMM_HOST_ASSERT(p >= 0 && p < world_size, range_err);
    SYMM_HOST_ASSERT((seen_mask & (uint32_t{1} << p)) == 0, dup_err);
    seen_mask |= (uint32_t{1} << p);
  }
  return seen_mask;
}

template <typename OnSpanFn>
size_t parse_padded_peer_splits(
    int world_size,
    const std::vector<int64_t>& split_sizes,
    const std::vector<int>& peer_indices,
    const PaddedSplitErrors& errs,
    OnSpanFn&& on_span) {
  SYMM_HOST_ASSERT(split_sizes.size() == peer_indices.size(), errs.len_mismatch);
  size_t cursor = 0;
  bool seen_padded = false;
  for (size_t i = 0; i < split_sizes.size(); ++i) {
    SYMM_HOST_ASSERT(split_sizes[i] >= 0, errs.neg_size);
    const size_t sz = static_cast<size_t>(split_sizes[i]);
    const int peer = peer_indices[i];
    if (peer == world_size) {
      SYMM_HOST_ASSERT(sz == 0, errs.pad_nonzero);
      seen_padded = true;
      continue;
    }
    SYMM_HOST_ASSERT(!seen_padded, errs.pad_not_tail);
    SYMM_HOST_ASSERT(peer >= 0 && peer < world_size, errs.peer_range);
    if (sz > 0) {
      on_span(peer, cursor, sz);
    }
    cursor = checked_add_size(cursor, sz, errs.count_overflow);
  }
  return cursor;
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

void validate_rank_tensor_bounds(const TransferPlan& plan, size_t in_tokens, size_t out_tokens, size_t lse_row_bytes) {
  for (int g = 0; g < plan.num_groups; ++g) {
    SYMM_HOST_ASSERT(in_tokens <= kMaxDataOffsetBytes / plan.input_tb[g], "Input data tensor exceeds 64 GiB uint32_t 16-byte offset limit");
    SYMM_HOST_ASSERT(out_tokens <= kMaxDataOffsetBytes / plan.output_tb[g], "Output data tensor exceeds 64 GiB uint32_t 16-byte offset limit");
  }
  if (plan.has_lse) {
    SYMM_HOST_ASSERT(in_tokens <= kMaxLseOffsetBytes / lse_row_bytes, "Input LSE tensor exceeds 16 GiB uint32_t 4-byte offset limit");
    SYMM_HOST_ASSERT(out_tokens <= kMaxLseOffsetBytes / lse_row_bytes, "Output LSE tensor exceeds 16 GiB uint32_t 4-byte offset limit");
  }
}

void validate_split_matching(
    int world_size,
    const std::vector<std::vector<std::vector<SplitSpan>>>& send_splits,
    const std::vector<std::vector<std::vector<SplitSpan>>>& recv_splits) {
  const auto sum_tokens = [](const std::vector<SplitSpan>& splits) {
    size_t total = 0;
    for (const auto& sp : splits) {
      total = checked_add_size(total, sp.num_tokens, "Split token stream sum overflow");
    }
    return total;
  };
  for (int src = 0; src < world_size; ++src) {
    for (int dst = 0; dst < world_size; ++dst) {
      SYMM_HOST_ASSERT(sum_tokens(send_splits[src][dst]) == sum_tokens(recv_splits[src][dst]), "Mismatched total token count between sender and receiver");
    }
  }
}

void append_coalesced_transfer_interval(std::vector<TokenTransferInterval>& list, size_t src_off, size_t dst_off, size_t len) {
  if (len == 0) {
    return;
  }
  if (!list.empty() && list.back().src_tok_off + list.back().num_tokens == src_off && list.back().dst_tok_off + list.back().num_tokens == dst_off) {
    list.back().num_tokens += len;
    return;
  }
  list.push_back(TokenTransferInterval{src_off, dst_off, len});
}

void append_coalesced_split_span(std::vector<SplitSpan>& list, size_t tok_off, size_t len) {
  if (len == 0) {
    return;
  }
  if (!list.empty() && list.back().tok_off + list.back().num_tokens == tok_off) {
    list.back().num_tokens += len;
    return;
  }
  list.push_back(SplitSpan{tok_off, len});
}

template <typename SrcVec, typename DstVec, typename OnStepFn>
void zip_token_streams(const SrcVec& s_list, const DstVec& r_list, const char* mismatch_err, OnStepFn&& on_step) {
  size_t si = 0, s_rel = 0, ri = 0, r_rel = 0;
  while (si < s_list.size() && ri < r_list.size()) {
    const size_t step = std::min(s_list[si].num_tokens - s_rel, r_list[ri].num_tokens - r_rel);
    on_step(s_list[si], s_rel, r_list[ri], r_rel, step);
    if ((s_rel += step) == s_list[si].num_tokens) {
      ++si;
      s_rel = 0;
    }
    if ((r_rel += step) == r_list[ri].num_tokens) {
      ++ri;
      r_rel = 0;
    }
  }
  SYMM_HOST_ASSERT(si == s_list.size() && ri == r_list.size(), mismatch_err);
}

std::vector<TokenTransferInterval> coalesce_token_intervals(const std::vector<SplitSpan>& send_list, const std::vector<SplitSpan>& recv_list) {
  std::vector<TokenTransferInterval> coalesced;
  coalesced.reserve(std::max(send_list.size(), recv_list.size()));
  zip_token_streams(
      send_list, recv_list, "Unconsumed split remainder after stream matching", [&](const SplitSpan& s, size_t s_rel, const SplitSpan& r, size_t r_rel, size_t step) {
        append_coalesced_transfer_interval(coalesced, s.tok_off + s_rel, r.tok_off + r_rel, step);
      });
  return coalesced;
}

void emit_lse_transfers(
    int dst_rank,
    const std::vector<TokenTransferInterval>& intervals,
    size_t dst_lse_offset,
    size_t lse_row_bytes,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  for (const auto& iv : intervals) {
    const uint64_t src_byte_off = static_cast<uint64_t>(iv.src_tok_off) * lse_row_bytes;
    const uint64_t dst_byte_off = static_cast<uint64_t>(dst_lse_offset) + static_cast<uint64_t>(iv.dst_tok_off) * lse_row_bytes;
    const uint64_t seg_bytes = static_cast<uint64_t>(iv.num_tokens) * lse_row_bytes;
    SYMM_HOST_ASSERT(seg_bytes > 0, "Coalesced LSE segment must be non-empty");
    SYMM_HOST_ASSERT(
        src_byte_off <= kMaxLseOffsetBytes - seg_bytes && dst_byte_off <= kMaxLseOffsetBytes - seg_bytes,
        "LSE transfer offset exceeds 16 GiB uint32_t 4-byte offset limit");
    if (emit_ce) {
      ce_segments.push_back(CeSegment{src_byte_off, dst_byte_off, seg_bytes, static_cast<uint16_t>(dst_rank), kLseGroupIdx, 0});
    }
    for (uint64_t rel = 0; rel < seg_bytes;) {
      const uint64_t chunk_bytes = std::min<uint64_t>(seg_bytes - rel, kMaxTmaChunkBytes);
      const uint64_t c_src = src_byte_off + rel, c_dst = dst_byte_off + rel;
      SYMM_HOST_ASSERT(
          c_src % kLseUnitBytes == 0 && c_dst % kLseUnitBytes == 0 && chunk_bytes % kLseUnitBytes == 0, "LSE chunk offsets and byte size must be multiples of 4 bytes");
      const uint32_t src_u = to_u32_checked(c_src / kLseUnitBytes, "LSE chunk offset overflows uint32_t 4-byte units");
      const uint32_t dst_u = to_u32_checked(c_dst / kLseUnitBytes, "LSE chunk offset overflows uint32_t 4-byte units");
      chunk_tasks.push_back(ChunkTask{src_u, dst_u, static_cast<uint32_t>(chunk_bytes), static_cast<uint16_t>(dst_rank), kLseGroupIdx, 0});
      rel += chunk_bytes;
    }
  }
}

void emit_data_group_transfers(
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
  const uint64_t in_ratio = in_tb / g_tb, comm_ratio = dst_tb / g_tb;
  const uint64_t unit_dst_granularity = static_cast<uint64_t>(kDataUnitBytes) * comm_ratio;
  SYMM_HOST_ASSERT(unit_dst_granularity <= kMaxTmaChunkBytes, "Data group input/comm byte ratio exceeds kMaxTmaChunkBytes chunk granularity");
  const uint64_t max_chunk_dst_bytes = (kMaxTmaChunkBytes / unit_dst_granularity) * unit_dst_granularity;

  for (const auto& iv : intervals) {
    const uint64_t src_byte_off = static_cast<uint64_t>(iv.src_tok_off) * in_tb;
    const uint64_t seg_src_bytes = static_cast<uint64_t>(iv.num_tokens) * in_tb;
    const uint64_t dst_byte_off = static_cast<uint64_t>(dst_group_offset) + static_cast<uint64_t>(iv.dst_tok_off) * dst_tb;
    const uint64_t seg_dst_bytes = static_cast<uint64_t>(iv.num_tokens) * dst_tb;
    SYMM_HOST_ASSERT(seg_dst_bytes > 0, "Coalesced data segment must be non-empty");
    SYMM_HOST_ASSERT(
        src_byte_off <= kMaxDataOffsetBytes - seg_src_bytes && dst_byte_off <= kMaxDataOffsetBytes - seg_dst_bytes,
        "Data transfer offset exceeds 64 GiB uint32_t 16-byte offset limit");
    if (emit_ce) {
      SYMM_HOST_ASSERT(in_tb == dst_tb, "Copy Engine path requires identical input and comm byte widths");
      ce_segments.push_back(CeSegment{src_byte_off, dst_byte_off, seg_dst_bytes, static_cast<uint16_t>(dst_rank), group_idx, 0});
    }
    for (uint64_t dst_rel = 0; dst_rel < seg_dst_bytes;) {
      const uint64_t chunk_dst_bytes = std::min<uint64_t>(seg_dst_bytes - dst_rel, max_chunk_dst_bytes);
      SYMM_HOST_ASSERT(dst_rel % comm_ratio == 0 && chunk_dst_bytes % kDataUnitBytes == 0, "Data chunk destination offset and size must align to 16-byte ratio units");
      const uint64_t c_src = src_byte_off + (dst_rel / comm_ratio) * in_ratio, c_dst = dst_byte_off + dst_rel;
      SYMM_HOST_ASSERT(c_src % kDataUnitBytes == 0 && c_dst % kDataUnitBytes == 0, "Data chunk offsets must be multiples of 16 bytes");
      const uint32_t src_u = to_u32_checked(c_src / kDataUnitBytes, "Data chunk offset overflows uint32_t 16-byte units");
      const uint32_t dst_u = to_u32_checked(c_dst / kDataUnitBytes, "Data chunk offset overflows uint32_t 16-byte units");
      chunk_tasks.push_back(ChunkTask{src_u, dst_u, static_cast<uint32_t>(chunk_dst_bytes), static_cast<uint16_t>(dst_rank), group_idx, 0});
      dst_rel += chunk_dst_bytes;
    }
  }
}

void emit_all_data_groups(
    const TransferPlan& plan,
    int dst_rank,
    const std::vector<TokenTransferInterval>& intervals,
    const size_t* group_offsets,
    size_t base_offset,
    const std::array<size_t, kMaxDataGroups>& dst_tb,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  if (intervals.empty()) {
    return;
  }
  for (int g = 0; g < plan.num_groups; ++g) {
    const size_t off = base_offset + (group_offsets != nullptr ? group_offsets[g] : 0);
    emit_data_group_transfers(dst_rank, static_cast<uint8_t>(g), intervals, off, plan.input_tb[g], dst_tb[g], emit_ce, ce_segments, chunk_tasks);
  }
}

void emit_zero_fill_all_groups(
    int self_rank,
    const std::vector<SplitSpan>& zero_spans,
    const ReduceSlotLayout& mm_layout,
    int num_groups,
    const std::array<size_t, kMaxDataGroups>& dst_tb,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  if (zero_spans.empty()) {
    return;
  }
  for (int g = 0; g < num_groups; ++g) {
    for (const auto& sp : zero_spans) {
      const uint64_t dst_byte_off = static_cast<uint64_t>(mm_layout.group_offset[g]) + static_cast<uint64_t>(sp.tok_off) * dst_tb[g];
      const uint64_t seg_dst_bytes = static_cast<uint64_t>(sp.num_tokens) * dst_tb[g];
      SYMM_HOST_ASSERT(seg_dst_bytes > 0, "Zero-fill segment must be non-empty");
      SYMM_HOST_ASSERT(dst_byte_off <= kMaxDataOffsetBytes - seg_dst_bytes, "Zero-fill offset exceeds 64 GiB uint32_t 16-byte offset limit");
      if (emit_ce) {
        ce_segments.push_back(CeSegment{0ULL, dst_byte_off, seg_dst_bytes, static_cast<uint16_t>(self_rank), static_cast<uint8_t>(g), kChunkTaskFlagZeroFill});
      }
      for (uint64_t dst_rel = 0; dst_rel < seg_dst_bytes;) {
        const uint64_t chunk_dst_bytes = std::min<uint64_t>(seg_dst_bytes - dst_rel, kMaxTmaChunkBytes);
        const uint64_t c_dst = dst_byte_off + dst_rel;
        SYMM_HOST_ASSERT(c_dst % kDataUnitBytes == 0 && chunk_dst_bytes % kDataUnitBytes == 0, "Zero-fill chunk offset and size must be multiples of 16 bytes");
        const uint32_t dst_u = to_u32_checked(c_dst / kDataUnitBytes, "Zero-fill chunk offset overflows uint32_t 16-byte units");
        chunk_tasks.push_back(
            ChunkTask{0u, dst_u, static_cast<uint32_t>(chunk_dst_bytes), static_cast<uint16_t>(self_rank), static_cast<uint8_t>(g), kChunkTaskFlagZeroFill});
        dst_rel += chunk_dst_bytes;
      }
    }
  }
}

template <typename SlotLayoutT>
void emit_target_lse_and_data(
    const TransferPlan& plan,
    int dst,
    const std::vector<TokenTransferInterval>& intervals,
    const SlotLayoutT& dst_layout,
    size_t lse_row_bytes,
    bool emit_ce,
    std::vector<CeSegment>& ce_segments,
    std::vector<ChunkTask>& chunk_tasks) {
  if (plan.has_lse) {
    emit_lse_transfers(dst, intervals, dst_layout.lse_offset, lse_row_bytes, emit_ce, ce_segments, chunk_tasks);
  }
  emit_all_data_groups(plan, dst, intervals, dst_layout.group_offset, 0, plan.comm_tb, emit_ce, ce_segments, chunk_tasks);
}

void record_outgoing_target(TransferPlan& plan, int dst, const std::vector<TokenTransferInterval>& coalesced) {
  for (const auto& iv : coalesced) {
    plan.total_send_tokens += iv.num_tokens;
  }
  if (dst == plan.rank) {
    plan.has_self_target = true;
  } else {
    plan.remote_notify_ranks.push_back(dst);
  }
}

bool finalize_ce_segments(bool candidate, std::vector<CeSegment>& segs, size_t max_zero_segs = std::numeric_limits<size_t>::max()) {
  bool can_use = false;
  if (candidate && !segs.empty() && segs.size() <= kMaxCeSegments) {
    uint64_t total_ce_bytes = 0;
    size_t num_zero_segs = 0;
    for (const auto& seg : segs) {
      total_ce_bytes += seg.nbytes;
      if ((seg.flags & kChunkTaskFlagZeroFill) != 0u) {
        ++num_zero_segs;
      }
    }
    can_use = (num_zero_segs <= max_zero_segs) && (total_ce_bytes >= static_cast<uint64_t>(segs.size()) * kMinAvgCeSegmentBytes);
  }
  if (!can_use) {
    std::vector<CeSegment>().swap(segs);
  }
  return can_use;
}

void populate_incoming_sources(const std::vector<std::vector<std::vector<SplitSpan>>>& recv_splits, TransferPlan& plan) {
  for (int src = 0; src < plan.world_size; ++src) {
    if (!recv_splits[src][plan.rank].empty()) {
      if (src == plan.rank) {
        plan.has_self_source = true;
      } else {
        plan.remote_wait_ranks.push_back(src);
      }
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
  TransferPlan plan = make_base_plan(TransferPlanKind::kCast, rank, world_size, input_tb, comm_tb, output_tb, num_heads, lse_elem_bytes, /*requires_dtype_cast=*/false);
  const bool has_lse = plan.has_lse;
  const int num_groups = plan.num_groups;
  const size_t ws = static_cast<size_t>(world_size);
  SYMM_HOST_ASSERT(
      input_split_sizes_per_rank.size() == ws && output_split_sizes_per_rank.size() == ws && dst_indices_per_rank.size() == ws && src_index_per_rank.size() == ws,
      "All per-rank group_cast routing tables must have length world_size");

  const size_t lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;
  std::vector<size_t> in_tokens_per_rank(ws, 0), out_tokens_per_rank(ws, 0);
  std::vector<std::vector<std::vector<SplitSpan>>> send_splits(ws, std::vector<std::vector<SplitSpan>>(ws));
  std::vector<std::vector<std::vector<SplitSpan>>> recv_splits(ws, std::vector<std::vector<SplitSpan>>(ws));

  constexpr PaddedSplitErrors kCastRecvErrs{
      "output_split_sizes_per_rank[r] and src_index_per_rank[r] must have equal length",
      "output_split_size must be non-negative",
      "Right-padded src_index == world_size requires output_split_size == 0",
      "src_index == world_size padding must only appear at the right tail",
      "src_index entry must be in [0, world_size)",
      "Output token count overflow"};

  for (int r = 0; r < world_size; ++r) {
    const auto& in_sizes = input_split_sizes_per_rank[r];
    const auto& dst_lists = dst_indices_per_rank[r];
    SYMM_HOST_ASSERT(in_sizes.size() == dst_lists.size(), "input_split_sizes_per_rank[r] and dst_indices_per_rank[r] must have equal length");

    size_t in_cursor = 0;
    for (size_t i = 0; i < in_sizes.size(); ++i) {
      SYMM_HOST_ASSERT(in_sizes[i] >= 0, "input_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(in_sizes[i]);
      (void)parse_unique_peer_mask(dst_lists[i], world_size, "dst_indices entry must be in [0, world_size)", "Duplicate destination rank in dst_indices split");
      if (sz > 0) {
        for (int dst : dst_lists[i]) {
          send_splits[r][dst].push_back(SplitSpan{in_cursor, sz});
        }
      }
      in_cursor = checked_add_size(in_cursor, sz, "Input token count overflow");
    }
    in_tokens_per_rank[r] = in_cursor;
    out_tokens_per_rank[r] =
        parse_padded_peer_splits(world_size, output_split_sizes_per_rank[r], src_index_per_rank[r], kCastRecvErrs, [&](int src, size_t off, size_t sz) {
          recv_splits[src][r].push_back(SplitSpan{off, sz});
        });
    validate_rank_tensor_bounds(plan, in_tokens_per_rank[r], out_tokens_per_rank[r], lse_row_bytes);
  }

  validate_split_matching(world_size, send_splits, recv_splits);

  std::vector<CastSlotLayout> cast_layouts(ws);
  plan.slot_bytes_per_rank.resize(ws, 0);
  for (int r = 0; r < world_size; ++r) {
    cast_layouts[r] = CastSlotLayout::make(out_tokens_per_rank[r], num_groups, plan.comm_tb.data(), has_lse, num_heads, lse_elem_bytes);
    plan.slot_bytes_per_rank[r] = cast_layouts[r].slot_bytes;
    plan.max_slot_bytes = std::max(plan.max_slot_bytes, cast_layouts[r].slot_bytes);
  }

  plan.in_num_tokens = in_tokens_per_rank[rank];
  plan.out_num_tokens = out_tokens_per_rank[rank];
  plan.staging_num_tokens = out_tokens_per_rank[rank];
  plan.total_staging_bytes = static_cast<uint64_t>(plan.staging_num_tokens) * lse_row_bytes;
  for (int g = 0; g < num_groups; ++g) {
    plan.total_staging_bytes += static_cast<uint64_t>(plan.staging_num_tokens) * plan.comm_tb[g];
  }
  plan.total_recv_tokens = out_tokens_per_rank[rank];
  plan.local_cast_layout = cast_layouts[rank];
  plan.local_slot_bytes = cast_layouts[rank].slot_bytes;

  for (int dst_step = 0; dst_step < world_size; ++dst_step) {
    const int dst = (rank + 1 + dst_step) % world_size;
    const auto coalesced = coalesce_token_intervals(send_splits[rank][dst], recv_splits[rank][dst]);
    if (coalesced.empty()) {
      continue;
    }
    record_outgoing_target(plan, dst, coalesced);
    emit_target_lse_and_data(plan, dst, coalesced, cast_layouts[dst], lse_row_bytes, /*emit_ce=*/true, plan.ce_segments, plan.chunk_tasks);
    SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "chunk_tasks count overflows uint32_t");
  }
  std::sort(plan.remote_notify_ranks.begin(), plan.remote_notify_ranks.end());

  plan.can_use_ce = finalize_ce_segments(/*candidate=*/true, plan.ce_segments);
  populate_incoming_sources(recv_splits, plan);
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
  TransferPlan plan = make_base_plan(TransferPlanKind::kReduce, rank, world_size, input_tb, comm_tb, output_tb, num_heads, lse_elem_bytes, requires_dtype_cast);
  const bool has_lse = plan.has_lse;
  const int num_groups = plan.num_groups;
  const size_t ws = static_cast<size_t>(world_size);
  SYMM_HOST_ASSERT(
      input_split_sizes_per_rank.size() == ws && output_split_sizes_per_rank.size() == ws && dst_index_per_rank.size() == ws && src_indices_per_rank.size() == ws,
      "All per-rank group_reduce routing tables must have length world_size");

  const size_t lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;
  std::vector<size_t> in_tokens_per_rank(ws, 0), out_tokens_per_rank(ws, 0), staging_tokens_per_rank(ws, 0);
  std::vector<uint32_t> macro_chunk_tokens_per_rank(ws, 0);
  std::vector<std::array<size_t, kMaxLsaRanks>> recv_tokens_from_src(ws), src_staging_base(ws);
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

  constexpr PaddedSplitErrors kReduceSendErrs{
      "input_split_sizes_per_rank[r] and dst_index_per_rank[r] must have equal length",
      "input_split_size must be non-negative",
      "Right-padded dst_index == world_size requires input_split_size == 0",
      "dst_index == world_size padding must only appear at the right tail",
      "dst_index entry must be in [0, world_size)",
      "Input token count overflow"};

  for (int r = 0; r < world_size; ++r) {
    in_tokens_per_rank[r] =
        parse_padded_peer_splits(world_size, input_split_sizes_per_rank[r], dst_index_per_rank[r], kReduceSendErrs, [&](int dst, size_t off, size_t sz) {
          send_splits[r][dst].push_back(SplitSpan{off, sz});
        });

    const auto& out_sizes = output_split_sizes_per_rank[r];
    const auto& src_lists = src_indices_per_rank[r];
    SYMM_HOST_ASSERT(out_sizes.size() == src_lists.size(), "output_split_sizes_per_rank[r] and src_indices_per_rank[r] must have equal length");

    auto& raw_splits = raw_splits_per_rank[r];
    recv_tokens_from_src[r].fill(0);
    src_staging_base[r].fill(0);
    chunk_slot_base[r].fill(0);

    size_t out_cursor = 0;
    for (size_t j = 0; j < out_sizes.size(); ++j) {
      SYMM_HOST_ASSERT(out_sizes[j] >= 0, "output_split_size must be non-negative");
      const size_t sz = static_cast<size_t>(out_sizes[j]);
      const uint32_t seen_mask =
          parse_unique_peer_mask(src_lists[j], world_size, "src_indices entry must be in [0, world_size)", "Duplicate source rank in src_indices split");
      if (sz > 0) {
        SYMM_HOST_ASSERT(
            out_cursor <= std::numeric_limits<uint32_t>::max() && sz <= std::numeric_limits<uint32_t>::max(),
            "ReduceSplitDesc token offset or count overflows uint32_t");
        for (int src = 0; src < world_size; ++src) {
          if ((seen_mask & (uint32_t{1} << src)) != 0u) {
            recv_tokens_from_src[r][src] = checked_add_size(recv_tokens_from_src[r][src], sz, "Per-source staging token count overflow");
          }
        }
        if (!raw_splits.empty() && raw_splits.back().seen_mask == seen_mask && raw_splits.back().out_tok_off + raw_splits.back().num_tokens == out_cursor &&
            raw_splits.back().num_tokens <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - sz) {
          raw_splits.back().num_tokens += sz;
        } else {
          raw_splits.push_back(RawReduceSplit{out_cursor, sz, seen_mask});
        }
        out_cursor = checked_add_size(out_cursor, sz, "Output token count overflow");
      }
    }
    out_tokens_per_rank[r] = out_cursor;

    size_t staging_cursor = 0, max_src_tokens_r = 0;
    int num_remote_srcs_r = 0;
    for (int src = 0; src < world_size; ++src) {
      src_staging_base[r][src] = staging_cursor;
      const size_t tok_cnt = recv_tokens_from_src[r][src];
      staging_cursor = checked_add_size(staging_cursor, tok_cnt, "Reduce staging token count overflow");
      max_src_tokens_r = std::max(max_src_tokens_r, tok_cnt);
      if (src != r && tok_cnt > 0) {
        ++num_remote_srcs_r;
      }
    }
    staging_tokens_per_rank[r] = staging_cursor;
    validate_rank_tensor_bounds(plan, in_tokens_per_rank[r], out_tokens_per_rank[r], lse_row_bytes);

    SYMM_HOST_ASSERT(
        staging_cursor == 0 || bytes_per_staging_tok <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(staging_cursor),
        "Total staging byte size overflow");
    const uint64_t total_staging_bytes_r = static_cast<uint64_t>(staging_cursor) * bytes_per_staging_tok;
    if (total_staging_bytes_r > std::max(kSyncSingleStreamReduceMaxBytes, static_cast<uint64_t>(num_remote_srcs_r) * kMultiPeerReduceMacroChunkBytes)) {
      plan.can_use_sync_single_stream = false;
    }
    const uint64_t target_chunk_bytes = (num_remote_srcs_r >= 4)
        ? kMultiPeerReduceMacroChunkBytes
        : std::clamp<uint64_t>(ceil_div(total_staging_bytes_r, uint64_t{16}), kMinPairReduceMacroChunkBytes, kMaxPairReduceMacroChunkBytes);
    const size_t target_mc_tokens = static_cast<size_t>(ceil_div(target_chunk_bytes, bytes_per_staging_tok));
    const size_t budget_mc_tokens = max_src_tokens_r > 0 ? ceil_div(max_src_tokens_r, kMaxReduceMacroChunksPerPeer) : size_t{1};
    const size_t mc_tokens_r = align_up(std::max<size_t>(1, std::max(target_mc_tokens, budget_mc_tokens)), size_t{4});
    macro_chunk_tokens_per_rank[r] = to_u32_checked(mc_tokens_r, "macro_chunk_tokens overflows uint32_t");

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
          max_arrival_step = std::max(max_arrival_step, (r - src - 1 + world_size) % world_size);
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
          const uint32_t rel_tok_u32 = to_u32_checked(rel_tok, "ReduceSrcEntry src_rel_tok_off overflows uint32_t");
          local_pending_entries.push_back(PendingReduceEntry{staging_tok, rel_tok_u32, chunk_slot_base[r][src], static_cast<uint16_t>(src)});
        }
        src_rel_cursor[src] += rsp.num_tokens;
      }
      entry_count_on_rank += static_cast<size_t>(num_srcs);
      if (r == rank) {
        local_builds.push_back(
            LocalReduceSplitBuild{static_cast<uint32_t>(rsp.out_tok_off), static_cast<uint32_t>(rsp.num_tokens), src_entry_off, num_srcs, max_arrival_step});
      }
    }

    if (r == rank) {
      std::stable_sort(
          local_builds.begin(), local_builds.end(), [](const LocalReduceSplitBuild& a, const LocalReduceSplitBuild& b) { return a.arrival_step < b.arrival_step; });
      uint32_t sched_cursor = 0;
      plan.reduce_splits.reserve(local_builds.size());
      for (const auto& lb : local_builds) {
        plan.reduce_splits.push_back(ReduceSplitDesc{sched_cursor, lb.out_token_off, lb.num_tokens, ReduceSplitDesc::pack_src_entry(lb.src_entry_off, lb.num_srcs)});
        sched_cursor += lb.num_tokens;
      }
      SYMM_HOST_ASSERT(static_cast<size_t>(sched_cursor) == out_cursor, "Scheduled reduce token count mismatch");
    }
  }

  validate_split_matching(world_size, send_splits, recv_splits);

  std::vector<ReduceSlotLayout> reduce_layouts(ws);
  plan.slot_bytes_per_rank.resize(ws, 0);
  for (int r = 0; r < world_size; ++r) {
    reduce_layouts[r] = ReduceSlotLayout::make(staging_tokens_per_rank[r], num_groups, plan.comm_tb.data(), has_lse, num_heads, lse_elem_bytes);
    plan.slot_bytes_per_rank[r] = reduce_layouts[r].slot_bytes;
    plan.max_slot_bytes = std::max(plan.max_slot_bytes, reduce_layouts[r].slot_bytes);
  }

  plan.in_num_tokens = in_tokens_per_rank[rank];
  plan.out_num_tokens = out_tokens_per_rank[rank];
  plan.staging_num_tokens = staging_tokens_per_rank[rank];
  plan.total_staging_bytes = static_cast<uint64_t>(plan.staging_num_tokens) * bytes_per_staging_tok;
  plan.total_recv_tokens = staging_tokens_per_rank[rank];
  plan.local_reduce_layout = reduce_layouts[rank];
  plan.local_slot_bytes = reduce_layouts[rank].slot_bytes;
  plan.reduce_macro_chunk_tokens = macro_chunk_tokens_per_rank[rank];

  plan.reduce_src_entries.reserve(local_pending_entries.size());
  for (const auto& pe : local_pending_entries) {
    const uint32_t staging_tok_u32 = to_u32_checked(pe.staging_tok_off, "ReduceSrcEntry staging_tok_off overflows uint32_t");
    uint32_t lse_off4 = 0;
    if (has_lse) {
      const uint64_t lse_byte_off = static_cast<uint64_t>(plan.local_reduce_layout.token_lse_byte_offset(pe.staging_tok_off));
      SYMM_HOST_ASSERT(lse_byte_off % kLseUnitBytes == 0, "Reduce staging LSE offset must be 4-byte aligned");
      lse_off4 = to_u32_checked(lse_byte_off / kLseUnitBytes, "ReduceSrcEntry lse_staging_off4 overflows uint32_t");
    }
    plan.reduce_src_entries.push_back(ReduceSrcEntry{staging_tok_u32, lse_off4, pe.src_rel_tok_off, pe.chunk_base_idx, pe.src_rank});
  }

  const bool candidate_for_ce = (!requires_dtype_cast && !has_lse && plan.input_tb == plan.comm_tb);
  std::vector<TokenTransferInterval> chunk_ivs;
  for (int dst_step = 0; dst_step < world_size; ++dst_step) {
    const int dst = (rank + 1 + dst_step) % world_size;
    const auto coalesced = coalesce_token_intervals(send_splits[rank][dst], recv_splits[rank][dst]);
    if (coalesced.empty()) {
      continue;
    }
    record_outgoing_target(plan, dst, coalesced);

    const auto& dst_layout = reduce_layouts[dst];
    if (candidate_for_ce) {
      for (int g = 0; g < num_groups; ++g) {
        const uint64_t tb_g = plan.input_tb[g], dst_off_g = dst_layout.group_offset[g];
        for (const auto& iv : coalesced) {
          plan.ce_segments.push_back(
              CeSegment{iv.src_tok_off * tb_g, dst_off_g + iv.dst_tok_off * tb_g, iv.num_tokens * tb_g, static_cast<uint16_t>(dst), static_cast<uint8_t>(g), 0});
        }
      }
    }

    const size_t dst_base = src_staging_base[dst][rank];
    const size_t total_dst_toks = recv_tokens_from_src[dst][rank];
    const size_t mc_tokens_dst = static_cast<size_t>(macro_chunk_tokens_per_rank[dst]);
    const size_t num_dst_chunks = ceil_div(total_dst_toks, mc_tokens_dst);

    size_t iv_idx = 0, iv_rel = 0;
    for (size_t c = 0; c < num_dst_chunks; ++c) {
      const size_t chunk_end_dst = dst_base + std::min((c + 1) * mc_tokens_dst, total_dst_toks);
      chunk_ivs.clear();
      while (iv_idx < coalesced.size()) {
        const auto& iv = coalesced[iv_idx];
        const size_t cur_dst = iv.dst_tok_off + iv_rel;
        if (cur_dst >= chunk_end_dst) {
          break;
        }
        const size_t step = std::min(iv.num_tokens - iv_rel, chunk_end_dst - cur_dst);
        chunk_ivs.push_back(TokenTransferInterval{iv.src_tok_off + iv_rel, cur_dst, step});
        if ((iv_rel += step) == iv.num_tokens) {
          ++iv_idx;
          iv_rel = 0;
        }
      }
      SYMM_HOST_ASSERT(!chunk_ivs.empty(), "Macro-chunk slice must contain at least one transfer interval");
      const uint32_t task_begin = to_u32_checked(plan.chunk_tasks.size(), "chunk_tasks count overflows uint32_t");
      emit_target_lse_and_data(plan, dst, chunk_ivs, dst_layout, lse_row_bytes, /*emit_ce=*/false, plan.ce_segments, plan.chunk_tasks);
      const uint32_t task_end = to_u32_checked(plan.chunk_tasks.size(), "chunk_tasks count overflows uint32_t");
      const uint16_t dst_chunk_idx = static_cast<uint16_t>(static_cast<size_t>(chunk_slot_base[dst][rank]) + c);
      plan.send_macro_chunks.push_back(SendMacroChunkDesc{task_begin, task_end, static_cast<uint16_t>(dst), dst_chunk_idx, 0u});
    }
    SYMM_HOST_ASSERT(iv_idx == coalesced.size() && iv_rel == 0, "Unconsumed coalesced transfer interval after macro-chunk slicing");
  }
  SYMM_HOST_ASSERT(plan.send_macro_chunks.size() <= kMaxReduceMacroChunks, "Sender macro-chunk count exceeds kMaxReduceMacroChunks");
  std::sort(plan.remote_notify_ranks.begin(), plan.remote_notify_ranks.end());

  plan.can_use_ce = finalize_ce_segments(candidate_for_ce, plan.ce_segments);
  populate_incoming_sources(recv_splits, plan);

  if (!has_lse) {
    std::vector<CeSegment> unused_direct_ce;
    for (int dst_step = 0; dst_step < world_size; ++dst_step) {
      const int dst = (rank + 1 + dst_step) % world_size;
      const auto direct_coal = coalesce_token_intervals(send_splits[rank][dst], direct_out_splits[rank][dst]);
      emit_all_data_groups(plan, dst, direct_coal, nullptr, 0, plan.output_tb, false, unused_direct_ce, plan.direct_chunk_tasks);
    }
  }

  if (!has_lse && world_size >= 2 && candidate_for_ce) {
    bool any_det_sender_active = false, all_active_senders_det_ce = true;
    for (int s_rank = 0; s_rank < world_size; ++s_rank) {
      size_t det_seg_count = 0;
      uint64_t det_ce_bytes = 0;
      for (int dst_step = 0; dst_step < world_size; ++dst_step) {
        const int dst = (s_rank + 1 + dst_step) % world_size;
        const auto coal = coalesce_token_intervals(send_splits[s_rank][dst], recv_splits[s_rank][dst]);
        det_seg_count += static_cast<size_t>(num_groups) * coal.size();
        for (int g = 0; g < num_groups; ++g) {
          for (const auto& iv : coal) {
            det_ce_bytes += static_cast<uint64_t>(iv.num_tokens) * plan.input_tb[g];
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

  if (!has_lse && world_size >= 2) {
    size_t total_mm_tokens = 0;
    std::vector<size_t> mm_owner_tokens(ws, 0), mm_owner_contrib_tokens(ws, 0), unicast_tokens_per_rank(ws, 0);
    std::vector<uint64_t> mm_uni_remote_send_tokens(ws, 0), mm_uni_remote_recv_tokens(ws, 0);

    for (int owner = 0; owner < world_size; ++owner) {
      for (const auto& rsp : raw_splits_per_rank[owner]) {
        const uint32_t num_srcs = static_cast<uint32_t>(std::popcount(rsp.seen_mask));
        if (num_srcs >= 2u) {
          total_mm_tokens = checked_add_size(total_mm_tokens, rsp.num_tokens, "Multimem token count overflow");
          mm_owner_tokens[owner] += rsp.num_tokens;
          mm_owner_contrib_tokens[owner] += static_cast<size_t>(num_srcs) * rsp.num_tokens;
        } else if (num_srcs == 1u) {
          unicast_tokens_per_rank[owner] += rsp.num_tokens;
          const int only_src = std::countr_zero(rsp.seen_mask);
          if (only_src != owner) {
            mm_uni_remote_send_tokens[static_cast<size_t>(only_src)] += rsp.num_tokens;
            mm_uni_remote_recv_tokens[static_cast<size_t>(owner)] += rsp.num_tokens;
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
          plan.mm_group_base_units[g] =
              to_u32_checked(static_cast<uint64_t>(mm_layout.group_offset[g]) / kDataUnitBytes, "Multimem group base offset overflows uint32_t 16-byte units");
          if (unicast_tokens_per_rank[rank] > 0) {
            const uint64_t uni_byte_off = static_cast<uint64_t>(mm_layout.slot_bytes) + unicast_layouts[rank].group_offset[g];
            SYMM_HOST_ASSERT(
                uni_byte_off % kDataUnitBytes == 0 && (uni_byte_off / kDataUnitBytes) <= std::numeric_limits<uint32_t>::max(),
                "Multimem unicast group base offset overflows uint32_t 16-byte units");
            plan.mm_unicast_group_base_units[g] = static_cast<uint32_t>(uni_byte_off / kDataUnitBytes);
          }
        }

        const size_t max_det_staging_tokens = *std::max_element(staging_tokens_per_rank.begin(), staging_tokens_per_rank.end());
        plan.mm_defer_prefer_unicast_ce =
            plan.all_senders_prefer_bulk_ce && (total_mm_bytes * 3ULL > static_cast<uint64_t>(max_det_staging_tokens) * bytes_per_staging_tok);

        uint64_t max_direct_rank_tokens = 0, max_mm_rank_tokens = 0;
        for (int r = 0; r < world_size; ++r) {
          uint64_t direct_send_r = 0, direct_recv_r = 0;
          for (int peer = 0; peer < world_size; ++peer) {
            if (peer != r) {
              direct_send_r += recv_tokens_from_src[static_cast<size_t>(peer)][static_cast<size_t>(r)];
              direct_recv_r += recv_tokens_from_src[static_cast<size_t>(r)][static_cast<size_t>(peer)];
            }
          }
          max_direct_rank_tokens = std::max(max_direct_rank_tokens, direct_send_r + direct_recv_r);
          max_mm_rank_tokens = std::max(
              max_mm_rank_tokens,
              static_cast<uint64_t>(total_mm_tokens) + mm_owner_tokens[static_cast<size_t>(r)] + mm_uni_remote_send_tokens[static_cast<size_t>(r)] +
                  mm_uni_remote_recv_tokens[static_cast<size_t>(r)]);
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
        std::array<bool, kMaxLsaRanks> unicast_remote_notify{}, unicast_remote_wait{};

        size_t mm_tok_cursor = 0;
        uint32_t local_sched_cursor = 0;
        std::vector<ExpectedOwnerRecv> expected_for_owner;
        const auto append_local_mm_split = [&](const RawReduceSplit& rsp, uint32_t tok_off, MultimemSplitMode mode) {
          plan.mm_reduce_splits.push_back(
              MultimemReduceSplitDesc{
                  local_sched_cursor,
                  static_cast<uint32_t>(rsp.out_tok_off),
                  static_cast<uint32_t>(rsp.num_tokens),
                  MultimemReduceSplitDesc::pack_tok_and_mode(tok_off, mode)});
          local_sched_cursor += static_cast<uint32_t>(rsp.num_tokens);
        };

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
                append_local_mm_split(rsp, static_cast<uint32_t>(cur_mm_off), MultimemSplitMode::kMultimem);
              }
            } else if (num_srcs == 1u) {
              const size_t cur_uni_off = uni_tok_cursor_owner;
              uni_tok_cursor_owner += rsp.num_tokens;
              const int sole_src = std::countr_zero(rsp.seen_mask);
              if (sole_src == rank) {
                expected_for_owner.push_back(ExpectedOwnerRecv{false, cur_uni_off, rsp.num_tokens});
                unicast_remote_notify[static_cast<size_t>(owner)] |= (owner != rank);
              }
              if (owner == rank) {
                unicast_remote_wait[static_cast<size_t>(sole_src)] |= (sole_src != rank);
                append_local_mm_split(rsp, static_cast<uint32_t>(cur_uni_off), MultimemSplitMode::kUnicast);
              }
            } else if (owner == rank) {
              append_local_mm_split(rsp, 0u, MultimemSplitMode::kZeroSource);
            }
          }

          zip_token_streams(
              send_splits[rank][owner],
              expected_for_owner,
              "Multimem sender/receiver stream mismatch",
              [&](const SplitSpan& s, size_t s_rel, const ExpectedOwnerRecv& e, size_t e_rel, size_t step) {
                append_coalesced_transfer_interval(e.is_mm ? local_mm_copy_intervals : unicast_intervals_to_dst[owner], s.tok_off + s_rel, e.dst_tok_off + e_rel, step);
              });
        }
        SYMM_HOST_ASSERT(mm_tok_cursor == total_mm_tokens, "Multimem total token cursor mismatch");
        SYMM_HOST_ASSERT(static_cast<size_t>(local_sched_cursor) == out_tokens_per_rank[rank], "Multimem scheduled output token count mismatch");

        emit_all_data_groups(plan, rank, local_mm_copy_intervals, mm_layout.group_offset, 0, plan.comm_tb, candidate_for_ce, plan.mm_ce_segments, plan.mm_chunk_tasks);
        emit_zero_fill_all_groups(rank, local_mm_zero_spans, mm_layout, num_groups, plan.comm_tb, candidate_for_ce, plan.mm_ce_segments, plan.mm_chunk_tasks);
        for (int dst_step = 0; dst_step < world_size; ++dst_step) {
          const int dst = (rank + 1 + dst_step) % world_size;
          emit_all_data_groups(
              plan,
              dst,
              unicast_intervals_to_dst[dst],
              unicast_layouts[dst].group_offset,
              mm_layout.slot_bytes,
              plan.comm_tb,
              candidate_for_ce,
              plan.mm_ce_segments,
              plan.mm_chunk_tasks);
        }
        SYMM_HOST_ASSERT(plan.mm_chunk_tasks.size() <= std::numeric_limits<uint32_t>::max(), "mm_chunk_tasks count overflows uint32_t");
        plan.mm_can_use_ce = finalize_ce_segments(candidate_for_ce, plan.mm_ce_segments, /*max_zero_segs=*/16);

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
