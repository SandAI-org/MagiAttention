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

// Control-plane symmetric workspace layout shared between host orchestration and device kernels.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Every signal or counter cell occupies its own 64-byte cache sector pair so concurrent
// cross-peer NVLink writes and local stream-memop polls do not contend on shared sectors.
constexpr size_t kSymmWorkspaceCellBytes = 64;

template <typename T>
struct alignas(kSymmWorkspaceCellBytes) SymmAlignedCell {
  SYMM_STATIC_ASSERT(sizeof(T) <= kSymmWorkspaceCellBytes, "Workspace cell value exceeds 64-byte cell size");

  T value;
  uint8_t pad[kSymmWorkspaceCellBytes - sizeof(T)];

  __host__ __device__ __forceinline__ T* ptr() noexcept {
    return &value;
  }

  __host__ __device__ __forceinline__ const T* ptr() const noexcept {
    return &value;
  }
};

using SymmSignalCell = SymmAlignedCell<uint64_t>;
using SymmCounterCell = SymmAlignedCell<uint32_t>;

struct alignas(kSymmWorkspaceCellBytes) SymmDirectOutCell {
  uint64_t value;
  uint64_t group_byte_off[kMaxDataGroups];
  uint8_t pad[kSymmWorkspaceCellBytes - sizeof(uint64_t) * (1 + kMaxDataGroups)];

  __host__ __device__ __forceinline__ uint64_t* ptr() noexcept {
    return &value;
  }

  __host__ __device__ __forceinline__ const uint64_t* ptr() const noexcept {
    return &value;
  }
};

SYMM_STATIC_ASSERT(sizeof(SymmSignalCell) == kSymmWorkspaceCellBytes, "SymmSignalCell must be 64 bytes");
SYMM_STATIC_ASSERT(alignof(SymmSignalCell) == kSymmWorkspaceCellBytes, "SymmSignalCell must be 64-byte aligned");
SYMM_STATIC_ASSERT(offsetof(SymmSignalCell, value) == 0, "SymmSignalCell::value must sit at offset 0");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<SymmSignalCell>, "SymmSignalCell must have standard layout");
SYMM_STATIC_ASSERT(std::is_trivially_copyable_v<SymmSignalCell>, "SymmSignalCell must be trivially copyable");

SYMM_STATIC_ASSERT(sizeof(SymmDirectOutCell) == kSymmWorkspaceCellBytes, "SymmDirectOutCell must be 64 bytes");
SYMM_STATIC_ASSERT(alignof(SymmDirectOutCell) == kSymmWorkspaceCellBytes, "SymmDirectOutCell must be 64-byte aligned");
SYMM_STATIC_ASSERT(offsetof(SymmDirectOutCell, value) == 0, "SymmDirectOutCell::value must sit at offset 0");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<SymmDirectOutCell>, "SymmDirectOutCell must have standard layout");
SYMM_STATIC_ASSERT(std::is_trivially_copyable_v<SymmDirectOutCell>, "SymmDirectOutCell must be trivially copyable");

SYMM_STATIC_ASSERT(sizeof(SymmCounterCell) == kSymmWorkspaceCellBytes, "SymmCounterCell must be 64 bytes");
SYMM_STATIC_ASSERT(alignof(SymmCounterCell) == kSymmWorkspaceCellBytes, "SymmCounterCell must be 64-byte aligned");
SYMM_STATIC_ASSERT(offsetof(SymmCounterCell, value) == 0, "SymmCounterCell::value must sit at offset 0");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<SymmCounterCell>, "SymmCounterCell must have standard layout");
SYMM_STATIC_ASSERT(std::is_trivially_copyable_v<SymmCounterCell>, "SymmCounterCell must be trivially copyable");

// Registered once per SymmContext in symmetric GPU memory and zero-initialized before
// collective window registration so epoch 1 never observes uninitialized control state.
struct alignas(kSlotAlignBytes) SymmWorkspace {
  // Written remotely by sender `src_rank` (via 8B Copy Engine push or SM st.release.sys.u64)
  // into receiver's LSA mapping; polled locally by receiver via WAIT_VALUE_64(GEQ).
  SymmSignalCell data_ready_epoch[kNumBuffers][kMaxSlots][kMaxLsaRanks];

  // Written remotely by releaser `peer_rank` (via st.release.sys.global.u64) into sender's LSA mapping
  // when `peer_rank` finishes consuming slot (b, s); polled locally by sender via WAIT_VALUE_64(GEQ).
  SymmSignalCell released_from[kNumBuffers][kMaxSlots][kMaxLsaRanks];

  // Written remotely by destination `dst_rank` into sender's LSA mapping when `dst_rank`'s symmetric
  // output tensor initialization on caller_stream has completed for direct 1-hop atomic accumulation,
  // carrying `dst_rank`'s per-group byte offsets within the registered symmetric output window.
  SymmDirectOutCell direct_out_ready[kNumBuffers][kMaxSlots][kMaxLsaRanks];

  // Written locally via WRITE_VALUE_64 on comm_stream[b] to stage the 8B epoch value pushed by
  // the second Copy Engine batch into remote peers' data_ready_epoch[b][s][self_rank].
  SymmSignalCell epoch_staging[kNumBuffers][kMaxSlots];

  // Incremented atomically by each CTA in multi-CTA send kernels for slot (b, s);
  // the final CTA resets this counter to 0 before publishing data_ready_epoch.
  SymmCounterCell cta_done_counter[kNumBuffers][kMaxSlots];

  // Incremented atomically by each CTA in multi-CTA owner reduction kernels for slot (b, s);
  // the final CTA resets this counter to 0 before publishing released_from to remote peers.
  SymmCounterCell reduce_cta_done_counter[kNumBuffers][kMaxSlots];

  // Written remotely by the last completing send CTA of each cooperative macro-chunk via
  // st.release.sys.global.u64 into receiver's LSA mapping when macro-chunk `chunk_idx` finishes
  // staging into slot (b, s); polled locally by reduce_owner via ld.acquire.sys.global.u64.
  SymmSignalCell reduce_chunk_ready[kNumBuffers][kMaxSlots][kMaxReduceMacroChunks];

  // Local-GPU per-macro-chunk CTA arrival counters for non-blocking cooperative send streaming;
  // each completing CTA increments macro_chunk_cta_count[b][s][mc_idx] and advances immediately,
  // while the final CTA resets the counter to 0 and publishes reduce_chunk_ready.
  alignas(kSymmWorkspaceCellBytes) uint32_t macro_chunk_cta_count[kNumBuffers][kMaxSlots][kMaxReduceMacroChunks];

  static __host__ __device__ __forceinline__ constexpr size_t data_ready_epoch_offset(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return offsetof(SymmWorkspace, data_ready_epoch) +
        ((static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * kMaxLsaRanks + static_cast<size_t>(lsa_rank)) * sizeof(SymmSignalCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t released_from_offset(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return offsetof(SymmWorkspace, released_from) +
        ((static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * kMaxLsaRanks + static_cast<size_t>(lsa_rank)) * sizeof(SymmSignalCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t direct_out_ready_offset(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return offsetof(SymmWorkspace, direct_out_ready) +
        ((static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * kMaxLsaRanks + static_cast<size_t>(lsa_rank)) * sizeof(SymmSignalCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t epoch_staging_offset(int buf_idx, int slot_idx) noexcept {
    return offsetof(SymmWorkspace, epoch_staging) + (static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * sizeof(SymmSignalCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t cta_done_counter_offset(int buf_idx, int slot_idx) noexcept {
    return offsetof(SymmWorkspace, cta_done_counter) + (static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * sizeof(SymmCounterCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t reduce_cta_done_counter_offset(int buf_idx, int slot_idx) noexcept {
    return offsetof(SymmWorkspace, reduce_cta_done_counter) + (static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * sizeof(SymmCounterCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t reduce_chunk_ready_offset(int buf_idx, int slot_idx, size_t chunk_idx) noexcept {
    return offsetof(SymmWorkspace, reduce_chunk_ready) +
        ((static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * kMaxReduceMacroChunks + chunk_idx) * sizeof(SymmSignalCell);
  }

  static __host__ __device__ __forceinline__ constexpr size_t macro_chunk_cta_count_offset(int buf_idx, int slot_idx, size_t mc_idx) noexcept {
    return offsetof(SymmWorkspace, macro_chunk_cta_count) +
        ((static_cast<size_t>(buf_idx) * kMaxSlots + static_cast<size_t>(slot_idx)) * kMaxReduceMacroChunks + mc_idx) * sizeof(uint32_t);
  }

  __host__ __device__ __forceinline__ uint64_t* data_ready_epoch_ptr(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return data_ready_epoch[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ const uint64_t* data_ready_epoch_ptr(int buf_idx, int slot_idx, int lsa_rank) const noexcept {
    return data_ready_epoch[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ uint64_t* released_from_ptr(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return released_from[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ const uint64_t* released_from_ptr(int buf_idx, int slot_idx, int lsa_rank) const noexcept {
    return released_from[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ uint64_t* direct_out_ready_ptr(int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return direct_out_ready[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ const uint64_t* direct_out_ready_ptr(int buf_idx, int slot_idx, int lsa_rank) const noexcept {
    return direct_out_ready[buf_idx][slot_idx][lsa_rank].ptr();
  }

  __host__ __device__ __forceinline__ const SymmDirectOutCell* direct_out_cell_ptr(int buf_idx, int slot_idx, int lsa_rank) const noexcept {
    return &direct_out_ready[buf_idx][slot_idx][lsa_rank];
  }

  __host__ __device__ __forceinline__ uint64_t* epoch_staging_ptr(int buf_idx, int slot_idx) noexcept {
    return epoch_staging[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ const uint64_t* epoch_staging_ptr(int buf_idx, int slot_idx) const noexcept {
    return epoch_staging[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ uint32_t* cta_done_counter_ptr(int buf_idx, int slot_idx) noexcept {
    return cta_done_counter[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ const uint32_t* cta_done_counter_ptr(int buf_idx, int slot_idx) const noexcept {
    return cta_done_counter[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ uint32_t* reduce_cta_done_counter_ptr(int buf_idx, int slot_idx) noexcept {
    return reduce_cta_done_counter[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ const uint32_t* reduce_cta_done_counter_ptr(int buf_idx, int slot_idx) const noexcept {
    return reduce_cta_done_counter[buf_idx][slot_idx].ptr();
  }

  __host__ __device__ __forceinline__ uint64_t* reduce_chunk_ready_ptr(int buf_idx, int slot_idx, size_t chunk_idx) noexcept {
    return reduce_chunk_ready[buf_idx][slot_idx][chunk_idx].ptr();
  }

  __host__ __device__ __forceinline__ const uint64_t* reduce_chunk_ready_ptr(int buf_idx, int slot_idx, size_t chunk_idx) const noexcept {
    return reduce_chunk_ready[buf_idx][slot_idx][chunk_idx].ptr();
  }

  __host__ __device__ __forceinline__ uint32_t* macro_chunk_cta_count_base_ptr(int buf_idx, int slot_idx) noexcept {
    return &macro_chunk_cta_count[buf_idx][slot_idx][0];
  }

  __host__ __device__ __forceinline__ const uint32_t* macro_chunk_cta_count_base_ptr(int buf_idx, int slot_idx) const noexcept {
    return &macro_chunk_cta_count[buf_idx][slot_idx][0];
  }

  static __host__ __device__ __forceinline__ uint64_t* data_ready_epoch_ptr(void* ws_base, int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return advance_ptr<uint64_t>(ws_base, static_cast<ptrdiff_t>(data_ready_epoch_offset(buf_idx, slot_idx, lsa_rank)));
  }

  static __host__ __device__ __forceinline__ uint64_t* released_from_ptr(void* ws_base, int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return advance_ptr<uint64_t>(ws_base, static_cast<ptrdiff_t>(released_from_offset(buf_idx, slot_idx, lsa_rank)));
  }

  static __host__ __device__ __forceinline__ uint64_t* direct_out_ready_ptr(void* ws_base, int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return advance_ptr<uint64_t>(ws_base, static_cast<ptrdiff_t>(direct_out_ready_offset(buf_idx, slot_idx, lsa_rank)));
  }

  static __host__ __device__ __forceinline__ SymmDirectOutCell* direct_out_cell_ptr(void* ws_base, int buf_idx, int slot_idx, int lsa_rank) noexcept {
    return advance_ptr<SymmDirectOutCell>(ws_base, static_cast<ptrdiff_t>(direct_out_ready_offset(buf_idx, slot_idx, lsa_rank)));
  }

  static __host__ __device__ __forceinline__ uint64_t* reduce_chunk_ready_ptr(void* ws_base, int buf_idx, int slot_idx, size_t chunk_idx) noexcept {
    return advance_ptr<uint64_t>(ws_base, static_cast<ptrdiff_t>(reduce_chunk_ready_offset(buf_idx, slot_idx, chunk_idx)));
  }
};

SYMM_STATIC_ASSERT(alignof(SymmWorkspace) == kSlotAlignBytes, "SymmWorkspace must be 4096-byte aligned");
SYMM_STATIC_ASSERT(sizeof(SymmWorkspace) % kSlotAlignBytes == 0, "SymmWorkspace size must be a multiple of 4096 bytes");
SYMM_STATIC_ASSERT(sizeof(SymmWorkspace) == 1102 * kSlotAlignBytes, "SymmWorkspace must occupy 4513792 bytes");
SYMM_STATIC_ASSERT(sizeof(SymmWorkspace) <= 3 * kWinAlignBytes, "SymmWorkspace must fit within three 2 MiB symmetric allocation pages");
SYMM_STATIC_ASSERT(std::is_standard_layout_v<SymmWorkspace>, "SymmWorkspace must have standard layout");
SYMM_STATIC_ASSERT(std::is_trivially_copyable_v<SymmWorkspace>, "SymmWorkspace must be trivially copyable");

SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, data_ready_epoch) == 0, "data_ready_epoch must start at offset 0");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, data_ready_epoch) % kSymmWorkspaceCellBytes == 0, "data_ready_epoch must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, released_from) == sizeof(SymmSignalCell) * kNumBuffers * kMaxSlots * kMaxLsaRanks,
    "released_from must immediately follow data_ready_epoch");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, released_from) % kSymmWorkspaceCellBytes == 0, "released_from must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, direct_out_ready) == offsetof(SymmWorkspace, released_from) + sizeof(SymmSignalCell) * kNumBuffers * kMaxSlots * kMaxLsaRanks,
    "direct_out_ready must immediately follow released_from");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, direct_out_ready) % kSymmWorkspaceCellBytes == 0, "direct_out_ready must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, epoch_staging) == offsetof(SymmWorkspace, direct_out_ready) + sizeof(SymmDirectOutCell) * kNumBuffers * kMaxSlots * kMaxLsaRanks,
    "epoch_staging must immediately follow direct_out_ready");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, epoch_staging) % kSymmWorkspaceCellBytes == 0, "epoch_staging must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, cta_done_counter) == offsetof(SymmWorkspace, epoch_staging) + sizeof(SymmSignalCell) * kNumBuffers * kMaxSlots,
    "cta_done_counter must immediately follow epoch_staging");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, cta_done_counter) % kSymmWorkspaceCellBytes == 0, "cta_done_counter must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, reduce_cta_done_counter) == offsetof(SymmWorkspace, cta_done_counter) + sizeof(SymmCounterCell) * kNumBuffers * kMaxSlots,
    "reduce_cta_done_counter must immediately follow cta_done_counter");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, reduce_cta_done_counter) % kSymmWorkspaceCellBytes == 0, "reduce_cta_done_counter must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, reduce_chunk_ready) == offsetof(SymmWorkspace, reduce_cta_done_counter) + sizeof(SymmCounterCell) * kNumBuffers * kMaxSlots,
    "reduce_chunk_ready must immediately follow reduce_cta_done_counter");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, reduce_chunk_ready) % kSymmWorkspaceCellBytes == 0, "reduce_chunk_ready must be 64-byte aligned");
SYMM_STATIC_ASSERT(
    offsetof(SymmWorkspace, macro_chunk_cta_count) ==
        offsetof(SymmWorkspace, reduce_chunk_ready) + sizeof(SymmSignalCell) * kNumBuffers * kMaxSlots * kMaxReduceMacroChunks,
    "macro_chunk_cta_count must immediately follow reduce_chunk_ready");
SYMM_STATIC_ASSERT(offsetof(SymmWorkspace, macro_chunk_cta_count) % kSymmWorkspaceCellBytes == 0, "macro_chunk_cta_count must be 64-byte aligned");

} // namespace magi_attn_comm::grpcoll_symm
