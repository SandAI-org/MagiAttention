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

struct SlotLayout {
  size_t lse_bytes = 0;
  size_t group_offset[kMaxDataGroups] = {0, 0, 0};
  size_t group_bytes[kMaxDataGroups] = {0, 0, 0};
  size_t slot_bytes = 0;

  static inline SlotLayout make(size_t num_tokens, int num_groups, const size_t* tb_per_group, bool has_lse = false, size_t num_heads = 0, size_t lse_elem_bytes = 0) {
    SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "SlotLayout requires num_groups in [1, 3]");
    SYMM_HOST_ASSERT(tb_per_group != nullptr, "tb_per_group must not be null");
    validate_lse_layout_params(has_lse, num_heads, lse_elem_bytes);

    SlotLayout layout;
    size_t cursor = 0;
    if (has_lse) {
      const size_t lse_row_bytes = num_heads * lse_elem_bytes;
      SYMM_HOST_ASSERT(num_tokens <= kMaxLseOffsetBytes / lse_row_bytes, "LSE slot region exceeds 16 GiB uint32_t 4-byte offset limit");
      layout.lse_bytes = num_tokens * lse_row_bytes;
      cursor = align_up(layout.lse_bytes, kGroupAlignBytes);
    }

    for (int g = 0; g < num_groups; ++g) {
      const size_t tb = tb_per_group[g];
      SYMM_HOST_ASSERT(tb > 0 && tb % kDataUnitBytes == 0, "SlotLayout requires per-token byte size > 0 and divisible by 16");
      SYMM_HOST_ASSERT(num_tokens <= kMaxDataOffsetBytes / tb, "Slot data group payload exceeds 64 GiB uint32_t 16-byte offset limit");
      const size_t g_bytes = num_tokens * tb;
      SYMM_HOST_ASSERT(cursor <= kMaxDataOffsetBytes - g_bytes, "Slot data offset exceeds 64 GiB uint32_t 16-byte offset limit");
      layout.group_offset[g] = cursor;
      layout.group_bytes[g] = g_bytes;
      cursor = align_up(cursor + g_bytes, kGroupAlignBytes);
    }

    const size_t raw_end = layout.group_offset[num_groups - 1] + layout.group_bytes[num_groups - 1];
    layout.slot_bytes = align_up(raw_end, kSlotAlignBytes);
    SYMM_HOST_ASSERT(layout.slot_bytes <= kMaxDataOffsetBytes, "Slot slot_bytes exceeds 64 GiB limit");
    return layout;
  }
};

SYMM_STATIC_ASSERT(std::is_standard_layout_v<SlotLayout>&& std::is_trivially_copyable_v<SlotLayout>, "SlotLayout must be standard-layout and trivially copyable");

} // namespace magi_attn_comm::grpcoll_symm
