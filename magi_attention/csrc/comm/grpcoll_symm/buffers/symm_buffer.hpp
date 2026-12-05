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

#include <torch/extension.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

#include "../comm/context.hpp"
#include "../plan/plan.hpp"
#include "kernel_barrier.cuh"

namespace magi_attn_comm::grpcoll_symm {

class SymmBuffer;

// Opaque handle to immutable [chunk_tasks, reduce_splits, reduce_src_entries]
// uploaded asynchronously onto the producing SymmBuffer's comm_stream(buf_idx_).
// Bound to (buffer_instance_id, plan_id) so first-use GPU stream ordering on
// comm_stream(buf_idx_) (-> ev_reduce_ready_ -> reduce_stream) and descriptor layout
// integrity are enforced before window sizing or epoch advancement.
class PreStagedDescriptors {
 public:
  uint64_t buffer_instance_id() const noexcept {
    return buffer_instance_id_;
  }

  uint64_t plan_id() const noexcept {
    return plan_id_;
  }

  int device_id() const noexcept {
    return device_id_;
  }

  TransferPlanKind kind() const noexcept {
    return kind_;
  }

  size_t tasks_bytes() const noexcept {
    return tasks_bytes_;
  }

  size_t splits_bytes() const noexcept {
    return splits_bytes_;
  }

  size_t entries_bytes() const noexcept {
    return entries_bytes_;
  }

  size_t total_bytes() const noexcept {
    return tasks_bytes_ + splits_bytes_ + entries_bytes_;
  }

 private:
  friend class SymmBuffer;

  const at::Tensor& buffer() const noexcept {
    return buffer_;
  }

  PreStagedDescriptors(
      at::Tensor buffer,
      uint64_t buffer_instance_id,
      uint64_t plan_id,
      int device_id,
      TransferPlanKind kind,
      size_t tasks_bytes,
      size_t splits_bytes,
      size_t entries_bytes)
      : buffer_(std::move(buffer)),
        buffer_instance_id_(buffer_instance_id),
        plan_id_(plan_id),
        device_id_(device_id),
        kind_(kind),
        tasks_bytes_(tasks_bytes),
        splits_bytes_(splits_bytes),
        entries_bytes_(entries_bytes) {}

  at::Tensor buffer_;
  uint64_t buffer_instance_id_ = 0;
  uint64_t plan_id_ = 0;
  int device_id_ = -1;
  TransferPlanKind kind_ = TransferPlanKind::kCast;
  size_t tasks_bytes_ = 0;
  size_t splits_bytes_ = 0;
  size_t entries_bytes_ = 0;
};

// Owns per-named-buffer multi-slot state (epoch progression, zero-copy slot occupancy,
// stream-0-safe release signaling, race-free pinned/device descriptor staging, and
// monotonic symmetric data window sizing) on top of a shared SymmContext.
class SymmBuffer {
 public:
  using CastReturnTuple = std::tuple<std::vector<at::Tensor>, std::optional<at::Tensor>, int, uint64_t, std::shared_ptr<PooledCudaEvent>>;
  using ReduceReturnTuple = std::tuple<std::vector<at::Tensor>, std::optional<at::Tensor>, std::shared_ptr<PooledCudaEvent>>;

  SymmBuffer(std::shared_ptr<SymmContext> ctx, int buf_idx, int num_slots);

  SymmBuffer(const SymmBuffer&) = delete;
  SymmBuffer& operator=(const SymmBuffer&) = delete;

  ~SymmBuffer() noexcept;

  void destroy();

  bool is_destroyed() const noexcept {
    return destroyed_;
  }

  int buf_idx() const noexcept {
    return buf_idx_;
  }

  uint64_t buffer_instance_id() const noexcept {
    return buffer_instance_id_;
  }

  int num_slots() const noexcept {
    return num_slots_;
  }

  uint64_t epoch() const noexcept {
    return epoch_;
  }

  size_t slot_stride_bytes() const noexcept {
    return slot_stride_bytes_;
  }

  bool is_slot_in_use(int slot_idx) const;
  uint64_t slot_active_epoch(int slot_idx) const;

  const std::shared_ptr<SymmContext>& context() const {
    check_alive();
    return ctx_;
  }

  // Ensures the underlying symmetric data window holds at least
  // max(kWinAlignBytes, num_slots * align_up(min_slot_bytes, kSlotAlignBytes)) bytes,
  // rejecting growth if any zero-copy slot is currently active.
  size_t ensure_capacity(size_t min_slot_bytes);

  // Packs immutable [chunk_tasks, reduce_splits, reduce_src_entries] into a pinned host
  // buffer and asynchronously copies them into a 16B-aligned CUDA uint8 tensor on this
  // SymmBuffer's comm_stream(buf_idx_). First-use stream ordering relies on consuming the
  // returned PreStagedDescriptors on this same SymmBuffer instance.
  PreStagedDescriptors upload_plan_descriptors(const TransferPlan& plan);

  // Executes Phases A-I of symmetric group_cast and returns
  // (outputs, output_lse, slot_idx, epoch, done_event). When pre_staged_descriptors is
  // supplied, it must originate from upload_plan_descriptors(plan) on this SymmBuffer so
  // first-use H2D ordering on comm_stream(buf_idx_) holds without extra cross-stream waits.
  CastReturnTuple group_cast(
      const std::vector<at::Tensor>& inputs,
      const TransferPlan& plan,
      const std::optional<std::vector<at::Tensor>>& outputs = std::nullopt,
      const std::optional<at::Tensor>& input_lse = std::nullopt,
      const std::optional<at::Tensor>& output_lse = std::nullopt,
      bool zero_copy = false,
      bool async_op = false,
      bool force_sm_send = false,
      std::optional<magi_attn_ext::KernelBarrier> kernel_barrier = std::nullopt,
      int64_t debug_wait_timeout_ms = 0,
      const std::optional<PreStagedDescriptors>& pre_staged_descriptors = std::nullopt);

  // Executes pipelined dual-stream symmetric group_reduce across comm_stream and
  // reduce_stream bridged by ev_reduce_ready_ and ev_sent_, returning (outputs, output_lse,
  // done_event). When pre_staged_descriptors is supplied, it must originate from
  // upload_plan_descriptors(plan) on this SymmBuffer so comm_stream(buf_idx_) ->
  // ev_reduce_ready_ -> reduce_stream orders H2D upload before owner reduction.
  ReduceReturnTuple group_reduce(
      const std::vector<at::Tensor>& inputs,
      const TransferPlan& plan,
      const std::optional<std::vector<at::Tensor>>& outputs = std::nullopt,
      const std::string& reduce_op = "sum",
      bool acc_reduce = true,
      std::optional<at::ScalarType> comm_dtype = std::nullopt,
      const std::optional<at::Tensor>& input_lse = std::nullopt,
      const std::optional<at::Tensor>& output_lse = std::nullopt,
      bool async_op = false,
      bool force_sm_send = false,
      std::optional<magi_attn_ext::KernelBarrier> kernel_barrier = std::nullopt,
      int64_t debug_wait_timeout_ms = 0,
      const std::optional<PreStagedDescriptors>& pre_staged_descriptors = std::nullopt);

  // Releases a zero-copy receive slot on release_stream (including legacy NULL stream 0)
  // and pushes released_from = expected_epoch to all world_size - 1 remote peers.
  void release_slot(int slot_idx, uint64_t expected_epoch, cudaStream_t release_stream = nullptr);

 private:
  struct SlotDeviceStaging {
    void* dev_ptr = nullptr;
    size_t capacity_bytes = 0;
  };

  struct PinnedStagingBuffer {
    void* pinned_ptr = nullptr;
    size_t capacity_bytes = 0;
    PooledCudaEvent h2d_done_event;
  };

  struct StagedReduceDescriptors {
    const ChunkTask* d_tasks = nullptr;
    const ReduceSplitDesc* d_splits = nullptr;
    const ReduceSrcEntry* d_entries = nullptr;
  };

  void check_alive() const {
    SYMM_HOST_ASSERT(!destroyed_ && ctx_ != nullptr && !ctx_->is_closed(), "SymmBuffer is destroyed or its SymmContext is closed");
  }

  void check_slot_idx(int slot_idx) const {
    SYMM_HOST_ASSERT(slot_idx >= 0 && slot_idx < num_slots_, "slot_idx out of range [0, num_slots)");
  }

  void destroy_impl(bool from_dtor);
  size_t acquire_pinned_staging(size_t nbytes);
  void reserve_descriptor_staging(int slot_idx, size_t nbytes, cudaStream_t stream);
  void* stage_descriptors(int slot_idx, size_t pinned_idx, const void* host_src, size_t nbytes, cudaStream_t stream);
  StagedReduceDescriptors stage_reduce_descriptors(
      int slot_idx,
      size_t pinned_idx,
      const ChunkTask* host_tasks,
      size_t tasks_bytes,
      const ReduceSplitDesc* host_splits,
      size_t splits_bytes,
      const ReduceSrcEntry* host_entries,
      size_t entries_bytes,
      cudaStream_t stream);
  void release_slot_on_stream(int slot_idx, uint64_t epoch_val, cudaStream_t release_stream);

  std::shared_ptr<SymmContext> ctx_;
  uint64_t buffer_instance_id_ = 0;
  int buf_idx_ = -1;
  int num_slots_ = 0;
  uint64_t epoch_ = 0;
  size_t slot_stride_bytes_ = 0;
  bool destroyed_ = true;

  PooledCudaEvent ev_in_;
  PooledCudaEvent ev_reduce_ready_;
  PooledCudaEvent ev_sent_;
  LsaPeerAddrs peer_ws_addrs_{};
  std::array<bool, kMaxSlots> slot_in_use_{};
  std::array<uint64_t, kMaxSlots> slot_active_epoch_{};
  std::array<PooledCudaEvent, kMaxSlots> release_event_{};
  std::array<PooledCudaEvent, kMaxSlots> recv_ready_event_{};
  std::array<SlotDeviceStaging, kMaxSlots> slot_staging_{};
  std::vector<PinnedStagingBuffer> pinned_staging_pool_;

  // Reusable host scratch vectors for Copy Engine batch assembly without per-step heap churn.
  std::vector<void*> ce_dsts_;
  std::vector<const void*> ce_srcs_;
  std::vector<size_t> ce_sizes_;
};

} // namespace magi_attn_comm::grpcoll_symm
