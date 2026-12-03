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

// Intra-slot byte layouts for group_cast receive slots and group_reduce owner staging slots.
// LSE is placed first at slot offset 0 so uint32_t 4-byte offsets address [0, 16 GiB) regardless
// of data payload size; data groups 0..num_groups-1 follow at 256-byte-aligned start offsets,
// and total slot_bytes is rounded up to kSlotAlignBytes (4096 B).
// Pure header layer: must not include ATen, pybind11, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

namespace magi_attn_comm::grpcoll_symm {

inline void validate_lse_layout_params(bool has_lse, size_t num_heads, size_t lse_elem_bytes) {
  if (!has_lse) {
    SYMM_HOST_ASSERT(num_heads == 0 && lse_elem_bytes == 0, "When has_lse is false, num_heads and lse_elem_bytes must both be 0");
    return;
  }
  SYMM_HOST_ASSERT(lse_elem_bytes == 4 || lse_elem_bytes == 8, "LSE element size must be 4 (fp32) or 8 (fp64) bytes");
  SYMM_HOST_ASSERT(num_heads >= 1 && num_heads <= kMaxLseHeads, "LSE num_heads must be in [1, 128]");
}

struct CastSlotLayout {
  size_t num_tokens = 0;
  int num_groups = 0;
  bool has_lse = false;
  size_t num_heads = 0;
  size_t lse_elem_bytes = 0;
  size_t lse_row_bytes = 0;
  size_t lse_offset = 0;
  size_t lse_bytes = 0;
  size_t lse_aligned_bytes = 0;
  size_t group_tb[kMaxDataGroups] = {0, 0, 0};
  size_t group_offset[kMaxDataGroups] = {0, 0, 0};
  size_t group_bytes[kMaxDataGroups] = {0, 0, 0};
  size_t slot_bytes = 0;

  __host__ __device__ __forceinline__ constexpr size_t token_lse_byte_offset(size_t token_idx) const {
    return lse_offset + token_idx * lse_row_bytes;
  }

  __host__ __device__ __forceinline__ constexpr size_t token_group_byte_offset(int group_idx, size_t token_idx) const {
    return group_offset[group_idx] + token_idx * group_tb[group_idx];
  }

  static inline CastSlotLayout make(
      size_t num_tokens,
      int num_groups,
      const size_t* tb_per_group,
      bool has_lse = false,
      size_t num_heads = 0,
      size_t lse_elem_bytes = 0) {
    SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "CastSlotLayout requires num_groups in [1, 3]");
    SYMM_HOST_ASSERT(tb_per_group != nullptr, "tb_per_group must not be null");
    validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);

    CastSlotLayout layout;
    layout.num_tokens = num_tokens;
    layout.num_groups = num_groups;
    layout.has_lse = has_lse;
    layout.num_heads = num_heads;
    layout.lse_elem_bytes = lse_elem_bytes;
    layout.lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;
    layout.lse_offset = 0;

    if (has_lse) {
      SYMM_HOST_ASSERT(num_tokens <= kMaxLseOffsetBytes / layout.lse_row_bytes, "Cast LSE slot region exceeds 16 GiB uint32_t 4-byte offset limit");
      layout.lse_bytes = num_tokens * layout.lse_row_bytes;
      layout.lse_aligned_bytes = align_up(layout.lse_bytes, kGroupAlignBytes);
    }

    size_t cursor = layout.lse_aligned_bytes;
    for (int g = 0; g < num_groups; ++g) {
      const size_t tb = tb_per_group[g];
      SYMM_HOST_ASSERT(tb > 0 && tb % kDataUnitBytes == 0, "CastSlotLayout requires per-token byte size > 0 and divisible by 16");
      SYMM_HOST_ASSERT(num_tokens <= kMaxDataOffsetBytes / tb, "Cast data group payload exceeds 64 GiB uint32_t 16-byte offset limit");
      const size_t g_bytes = num_tokens * tb;
      SYMM_HOST_ASSERT(cursor <= kMaxDataOffsetBytes - g_bytes, "Cast slot data offset exceeds 64 GiB uint32_t 16-byte offset limit");
      layout.group_tb[g] = tb;
      layout.group_offset[g] = cursor;
      layout.group_bytes[g] = g_bytes;
      cursor = align_up(cursor + g_bytes, kGroupAlignBytes);
    }

    const size_t raw_end = layout.group_offset[num_groups - 1] + layout.group_bytes[num_groups - 1];
    layout.slot_bytes = align_up(raw_end, kSlotAlignBytes);
    SYMM_HOST_ASSERT(layout.slot_bytes <= kMaxDataOffsetBytes, "Cast slot_bytes exceeds 64 GiB limit");
    return layout;
  }
};

SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<CastSlotLayout>&& std::is_trivially_copyable_v<CastSlotLayout>,
    "CastSlotLayout must be standard-layout and trivially copyable");

struct ReduceSlotLayout {
  size_t staging_tokens = 0;
  int num_groups = 0;
  bool has_lse = false;
  size_t num_heads = 0;
  size_t lse_elem_bytes = 0;
  size_t lse_row_bytes = 0;
  size_t lse_offset = 0;
  size_t lse_bytes = 0;
  size_t lse_aligned_bytes = 0;
  size_t comm_tb = 0;
  size_t group_bytes = 0;
  size_t group_aligned_bytes = 0;
  // Byte distance between consecutive data group regions (multiple of kGroupAlignBytes; 0 when num_groups == 1).
  size_t group_stride = 0;
  uint32_t group_stride_units = 0;
  size_t group_offset[kMaxDataGroups] = {0, 0, 0};
  size_t slot_bytes = 0;

  __host__ __device__ __forceinline__ constexpr size_t token_lse_byte_offset(size_t staging_token_idx) const {
    return lse_offset + staging_token_idx * lse_row_bytes;
  }

  __host__ __device__ __forceinline__ constexpr size_t token_group_byte_offset(int group_idx, size_t staging_token_idx) const {
    return group_offset[group_idx] + staging_token_idx * comm_tb;
  }

  static inline ReduceSlotLayout make(
      size_t staging_tokens,
      int num_groups,
      const size_t* tb_per_group,
      bool has_lse = false,
      size_t num_heads = 0,
      size_t lse_elem_bytes = 0) {
    SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "ReduceSlotLayout requires num_groups in [1, 3]");
    SYMM_HOST_ASSERT(tb_per_group != nullptr, "tb_per_group must not be null");
    validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);

    const size_t tb0 = tb_per_group[0];
    SYMM_HOST_ASSERT(tb0 > 0 && tb0 % kDataUnitBytes == 0, "ReduceSlotLayout requires per-token byte size > 0 and divisible by 16");
    for (int g = 1; g < num_groups; ++g) {
      SYMM_HOST_ASSERT(
          tb_per_group[g] > 0 && tb_per_group[g] % kDataUnitBytes == 0, "ReduceSlotLayout requires every group per-token byte size > 0 and divisible by 16");
      SYMM_HOST_ASSERT(tb_per_group[g] == tb0, "ReduceSlotLayout requires identical per-token byte size across all data groups");
    }

    ReduceSlotLayout layout;
    layout.staging_tokens = staging_tokens;
    layout.num_groups = num_groups;
    layout.has_lse = has_lse;
    layout.num_heads = num_heads;
    layout.lse_elem_bytes = lse_elem_bytes;
    layout.lse_row_bytes = has_lse ? (num_heads * lse_elem_bytes) : 0;
    layout.lse_offset = 0;
    layout.comm_tb = tb0;

    if (has_lse) {
      SYMM_HOST_ASSERT(staging_tokens <= kMaxLseOffsetBytes / layout.lse_row_bytes, "Reduce LSE staging region exceeds 16 GiB uint32_t 4-byte offset limit");
      layout.lse_bytes = staging_tokens * layout.lse_row_bytes;
      layout.lse_aligned_bytes = align_up(layout.lse_bytes, kGroupAlignBytes);
    }

    SYMM_HOST_ASSERT(staging_tokens <= kMaxDataOffsetBytes / tb0, "Reduce data group payload exceeds 64 GiB uint32_t 16-byte offset limit");
    layout.group_bytes = staging_tokens * tb0;
    layout.group_aligned_bytes = align_up(layout.group_bytes, kGroupAlignBytes);
    layout.group_stride = num_groups > 1 ? layout.group_aligned_bytes : 0;

    size_t cursor = layout.lse_aligned_bytes;
    for (int g = 0; g < num_groups; ++g) {
      SYMM_HOST_ASSERT(cursor <= kMaxDataOffsetBytes - layout.group_bytes, "Reduce slot data offset exceeds 64 GiB uint32_t 16-byte offset limit");
      layout.group_offset[g] = cursor;
      cursor += layout.group_aligned_bytes;
    }

    const uint64_t stride_units = layout.group_stride / kDataUnitBytes;
    SYMM_HOST_ASSERT(stride_units <= std::numeric_limits<uint32_t>::max(), "Reduce group_stride_units overflows uint32_t");
    layout.group_stride_units = static_cast<uint32_t>(stride_units);

    const size_t raw_end = layout.group_offset[num_groups - 1] + layout.group_bytes;
    layout.slot_bytes = align_up(raw_end, kSlotAlignBytes);
    SYMM_HOST_ASSERT(layout.slot_bytes <= kMaxDataOffsetBytes, "Reduce slot_bytes exceeds 64 GiB limit");
    return layout;
  }
};

SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceSlotLayout>&& std::is_trivially_copyable_v<ReduceSlotLayout>,
    "ReduceSlotLayout must be standard-layout and trivially copyable");

} // namespace magi_attn_comm::grpcoll_symm
