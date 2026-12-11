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

// Host/Device POD descriptors for symmetric-memory group collectives.
// Pure header layer: must not include ATen, pybind11, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Maximum addressable byte span for uint32_t unit offsets:
// 2^32 * 16 B = 64 GiB for data groups (0..2), 2^32 * 4 B = 16 GiB for LSE (group 3).
constexpr uint64_t kMaxDataOffsetBytes = (uint64_t{1} << 32) * kDataUnitBytes;
constexpr uint64_t kMaxLseOffsetBytes = (uint64_t{1} << 32) * kLseUnitBytes;

// Supported attention head count upper bound when LSE transfer/reduction is enabled.
constexpr size_t kMaxLseHeads = 128;

SYMM_STATIC_ASSERT(kMaxDataOffsetBytes == (uint64_t{64} << 30), "Data offset span must equal 64 GiB");
SYMM_STATIC_ASSERT(kMaxLseOffsetBytes == (uint64_t{16} << 30), "LSE offset span must equal 16 GiB");

// ChunkTask flags bitmask:
// - kChunkTaskFlagZeroFill: writes 16B-aligned zeros into dst_lsa_rank's slot without reading input_ptrs.
constexpr uint8_t kChunkTaskFlagZeroFill = 1u << 0;

// 16-byte SM send task descriptor (<= kMaxTmaChunkBytes destination payload per task).
// Data groups 0..2 address source tensor and destination slot offsets in 16-byte units;
// LSE group 3 addresses source tensor and destination slot offsets in 4-byte units.
struct alignas(16) ChunkTask {
  uint32_t src_off_units;
  uint32_t dst_off_units;
  uint32_t nbytes;
  uint16_t dst_lsa_rank;
  uint8_t group_idx;
  uint8_t flags;

  __host__ __device__ __forceinline__ constexpr size_t src_byte_offset() const {
    return static_cast<size_t>(src_off_units) * unit_bytes(group_idx);
  }

  __host__ __device__ __forceinline__ constexpr size_t dst_byte_offset() const {
    return static_cast<size_t>(dst_off_units) * unit_bytes(group_idx);
  }
};

SYMM_STATIC_ASSERT(sizeof(ChunkTask) == 16 && alignof(ChunkTask) == 16, "ChunkTask must be 16 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<ChunkTask>&& std::is_trivially_copyable_v<ChunkTask>, "ChunkTask must be standard-layout and trivially copyable");

// 16-byte cooperative macro-chunk descriptor for pipelined group_reduce sends.
// All send CTAs cooperatively process ChunkTasks in [task_begin, task_end), and the last
// completing CTA publishes reduce_chunk_ready[buf_idx][slot_idx][dst_chunk_idx] = epoch on dst_lsa_rank.
struct alignas(16) SendMacroChunkDesc {
  uint32_t task_begin;
  uint32_t task_end;
  uint16_t dst_lsa_rank;
  uint16_t dst_chunk_idx;
  uint32_t reserved;
};

SYMM_STATIC_ASSERT(sizeof(SendMacroChunkDesc) == 16 && alignof(SendMacroChunkDesc) == 16, "SendMacroChunkDesc must be 16 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<SendMacroChunkDesc>&& std::is_trivially_copyable_v<SendMacroChunkDesc>,
    "SendMacroChunkDesc must be standard-layout and trivially copyable");

constexpr uint32_t kMaxReduceSrcEntryOffset = 0x0FFFFFFFu;

// 16-byte owner reduction descriptor for one contiguous local output split,
// ordered monotonically by sched_token_off in peer-arrival schedule order.
// src_entry_packed packs 28-bit src_entry_off in [0:27] and 4-bit num_srcs in [28:31].
struct alignas(16) ReduceSplitDesc {
  uint32_t sched_token_off;
  uint32_t out_token_off;
  uint32_t num_tokens;
  uint32_t src_entry_packed;

  static __host__ __device__ __forceinline__ constexpr uint32_t pack_src_entry(uint32_t entry_off, uint32_t num_srcs) noexcept {
    return (entry_off & kMaxReduceSrcEntryOffset) | (num_srcs << 28);
  }

  __host__ __device__ __forceinline__ constexpr uint32_t src_entry_off() const noexcept {
    return src_entry_packed & kMaxReduceSrcEntryOffset;
  }

  __host__ __device__ __forceinline__ constexpr uint32_t num_srcs() const noexcept {
    return src_entry_packed >> 28;
  }
};

SYMM_STATIC_ASSERT(sizeof(ReduceSplitDesc) == 16 && alignof(ReduceSplitDesc) == 16, "ReduceSplitDesc must be 16 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceSplitDesc>&& std::is_trivially_copyable_v<ReduceSplitDesc>,
    "ReduceSplitDesc must be standard-layout and trivially copyable");

// 16-byte staged contribution entry within an owner reduction split.
// Entries for each split are ordered in strictly ascending src_rank order for deterministic reduction.
// staging_tok_off is the starting token index within each data group's staging region;
// lse_staging_off4 is in 4-byte units from the owner slot base;
// src_rel_tok_off and chunk_base_idx map token `tok_in_split` to macro-chunk
// `chunk_base_idx + (src_rel_tok_off + tok_in_split) / macro_chunk_tokens`.
struct alignas(16) ReduceSrcEntry {
  uint32_t staging_tok_off;
  uint32_t lse_staging_off4;
  uint32_t src_rel_tok_off;
  uint16_t chunk_base_idx;
  uint16_t src_rank;

  __host__ __device__ __forceinline__ constexpr size_t group_byte_offset(uint32_t group_base_units, size_t comm_tb_bytes, size_t tok_in_split) const {
    return static_cast<size_t>(group_base_units) * kDataUnitBytes + (static_cast<size_t>(staging_tok_off) + tok_in_split) * comm_tb_bytes;
  }

  __host__ __device__ __forceinline__ constexpr size_t lse_byte_offset() const {
    return static_cast<size_t>(lse_staging_off4) * kLseUnitBytes;
  }
};

SYMM_STATIC_ASSERT(sizeof(ReduceSrcEntry) == 16 && alignof(ReduceSrcEntry) == 16, "ReduceSrcEntry must be 16 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceSrcEntry>&& std::is_trivially_copyable_v<ReduceSrcEntry>,
    "ReduceSrcEntry must be standard-layout and trivially copyable");

// Per-group staging base units and warp-tile partition prefix passed by value to reduce_owner kernels.
struct alignas(16) ReduceOwnerGroupHints {
  size_t elems_per_token[kMaxDataGroups];
  size_t vecs_per_token[kMaxDataGroups];
  size_t tile_prefix[kMaxDataGroups + 1];
  uint32_t group_base_units[kMaxDataGroups];
  uint32_t pad0;
};

SYMM_STATIC_ASSERT(sizeof(ReduceOwnerGroupHints) == 96 && alignof(ReduceOwnerGroupHints) == 16, "ReduceOwnerGroupHints must be 96 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceOwnerGroupHints>&& std::is_trivially_copyable_v<ReduceOwnerGroupHints>,
    "ReduceOwnerGroupHints must be standard-layout and trivially copyable");

// Pre-resolved intra-node LSA peer base addresses passed by value to device kernels.
struct alignas(16) LsaPeerAddrs {
  uint64_t addr[kMaxLsaRanks];
};

SYMM_STATIC_ASSERT(sizeof(LsaPeerAddrs) == 64 && alignof(LsaPeerAddrs) == 16, "LsaPeerAddrs must be 64 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<LsaPeerAddrs>&& std::is_trivially_copyable_v<LsaPeerAddrs>, "LsaPeerAddrs must be standard-layout and trivially copyable");

struct alignas(16) DirectOutputPeerAddrs {
  LsaPeerAddrs group[kMaxDataGroups];
  uint64_t self_byte_off[kMaxDataGroups];
  uint64_t pad0;
};

SYMM_STATIC_ASSERT(sizeof(DirectOutputPeerAddrs) == 224 && alignof(DirectOutputPeerAddrs) == 16, "DirectOutputPeerAddrs must be 224 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<DirectOutputPeerAddrs>&& std::is_trivially_copyable_v<DirectOutputPeerAddrs>,
    "DirectOutputPeerAddrs must be standard-layout and trivially copyable");

enum class MultimemSplitMode : uint32_t {
  kMultimem = 0u,
  kUnicast = 1u,
  kZeroSource = 2u,
};

// 30-bit token index span (up to 1 Gi - 1 tokens within the multimem or unicast sub-region).
constexpr uint32_t kMaxMultimemStagingTokens = 0x3FFFFFFFu;

// 16-byte owner reduction descriptor for NVSwitch multimem single-hop sum reduction.
// staging_tok_and_mode packs 30-bit staging token offset in [0:29] and 2-bit MultimemSplitMode in [30:31]:
// - kMultimem   (0): 128-bit multimem.ld_reduce.global.add from mc_slot_base + mm_base_units[g] * 16 + staging_tok_off * comm_tb[g]
// - kUnicast    (1): 128-bit ld.global.cs.v4.u32 from local_slot_base + uni_base_units[g] * 16 + staging_tok_off * comm_tb[g]
// - kZeroSource (2): 0-source uncovered split (writes 0 when !acc_reduce, skipped when acc_reduce)
struct alignas(16) MultimemReduceSplitDesc {
  uint32_t sched_token_off;
  uint32_t out_token_off;
  uint32_t num_tokens;
  uint32_t staging_tok_and_mode;

  static __host__ __device__ __forceinline__ constexpr uint32_t pack_tok_and_mode(uint32_t staging_tok_off, MultimemSplitMode mode) noexcept {
    return (staging_tok_off & kMaxMultimemStagingTokens) | (static_cast<uint32_t>(mode) << 30);
  }

  __host__ __device__ __forceinline__ constexpr uint32_t staging_tok_off() const noexcept {
    return staging_tok_and_mode & kMaxMultimemStagingTokens;
  }

  __host__ __device__ __forceinline__ constexpr MultimemSplitMode mode() const noexcept {
    return static_cast<MultimemSplitMode>(staging_tok_and_mode >> 30);
  }
};

SYMM_STATIC_ASSERT(sizeof(MultimemReduceSplitDesc) == 16 && alignof(MultimemReduceSplitDesc) == 16, "MultimemReduceSplitDesc must be 16 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<MultimemReduceSplitDesc>&& std::is_trivially_copyable_v<MultimemReduceSplitDesc>,
    "MultimemReduceSplitDesc must be standard-layout and trivially copyable");

// Per-group staging base units and warp-tile partition prefix passed by value to reduce_multimem_sum_kernel.
struct alignas(16) ReduceMultimemGroupHints {
  size_t vecs_per_token[kMaxDataGroups];
  size_t total_vecs[kMaxDataGroups];
  size_t tile_prefix[kMaxDataGroups + 1];
  uint32_t mm_base_units[kMaxDataGroups];
  uint32_t uni_base_units[kMaxDataGroups];
  uint64_t pad0;
};

SYMM_STATIC_ASSERT(
    sizeof(ReduceMultimemGroupHints) == 112 && alignof(ReduceMultimemGroupHints) == 16,
    "ReduceMultimemGroupHints must be 112 bytes and 16-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceMultimemGroupHints>&& std::is_trivially_copyable_v<ReduceMultimemGroupHints>,
    "ReduceMultimemGroupHints must be standard-layout and trivially copyable");

} // namespace magi_attn_comm::grpcoll_symm
