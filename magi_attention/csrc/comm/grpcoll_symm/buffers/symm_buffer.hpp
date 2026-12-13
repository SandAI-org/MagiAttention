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
#include "../kernels/api.hpp"
#include "../plan/plan.hpp"
#include "kernel_barrier.cuh"

namespace magi_attn_comm::grpcoll_symm {

class SymmBuffer;

struct PlanDescriptorBytes {
  size_t tasks = 0;
  size_t macro_chunks = 0;
  size_t splits = 0;
  size_t entries = 0;
  size_t mm_tasks = 0;
  size_t mm_splits = 0;
  size_t direct_tasks = 0;

  bool operator==(const PlanDescriptorBytes&) const noexcept = default;
  size_t det_total() const noexcept {
    return tasks + macro_chunks + splits + entries;
  }
  size_t mm_total() const noexcept {
    return mm_tasks + mm_splits;
  }
  size_t total() const noexcept {
    return det_total() + mm_total() + direct_tasks;
  }
};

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
    return bytes_.tasks;
  }
  size_t macro_chunks_bytes() const noexcept {
    return bytes_.macro_chunks;
  }
  size_t splits_bytes() const noexcept {
    return bytes_.splits;
  }
  size_t entries_bytes() const noexcept {
    return bytes_.entries;
  }
  size_t mm_tasks_bytes() const noexcept {
    return bytes_.mm_tasks;
  }
  size_t mm_splits_bytes() const noexcept {
    return bytes_.mm_splits;
  }
  size_t direct_tasks_bytes() const noexcept {
    return bytes_.direct_tasks;
  }
  size_t total_bytes() const noexcept {
    return bytes_.total();
  }

 private:
  friend class SymmBuffer;

  const at::Tensor& buffer() const noexcept {
    return buffer_;
  }
  const PlanDescriptorBytes& section_bytes() const noexcept {
    return bytes_;
  }

  void ensure_ready_on_stream(cudaStream_t exec_stream) const {
    if (upload_done_event_ == nullptr || !upload_done_event_->valid()) {
      return;
    }
    if (upload_done_event_->query()) {
      upload_done_event_->release();
      return;
    }
    upload_done_event_->wait_if_different_stream(exec_stream);
  }

  PreStagedDescriptors(
      at::Tensor buffer,
      std::shared_ptr<PooledCudaEvent> upload_done_event,
      uint64_t buffer_instance_id,
      uint64_t plan_id,
      int device_id,
      TransferPlanKind kind,
      const PlanDescriptorBytes& bytes = {})
      : buffer_(std::move(buffer)),
        upload_done_event_(std::move(upload_done_event)),
        buffer_instance_id_(buffer_instance_id),
        plan_id_(plan_id),
        device_id_(device_id),
        kind_(kind),
        bytes_(bytes) {}

  at::Tensor buffer_;
  std::shared_ptr<PooledCudaEvent> upload_done_event_;
  uint64_t buffer_instance_id_ = 0;
  uint64_t plan_id_ = 0;
  int device_id_ = -1;
  TransferPlanKind kind_ = TransferPlanKind::kCast;
  PlanDescriptorBytes bytes_{};
};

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

  size_t ensure_capacity(size_t min_slot_bytes);
  at::Tensor ensure_direct_output_pool(size_t min_bytes);
  void mark_direct_output_pool_consumed(std::optional<cudaStream_t> stream = std::nullopt);
  PreStagedDescriptors upload_plan_descriptors(const TransferPlan& plan);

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
      const std::optional<PreStagedDescriptors>& pre_staged_descriptors = std::nullopt,
      cudaEvent_t input_ready_event = nullptr);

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
      const std::optional<PreStagedDescriptors>& pre_staged_descriptors = std::nullopt,
      bool defer_epilogue = false,
      bool deterministic = false);

  void release_slot(int slot_idx, uint64_t expected_epoch, cudaStream_t release_stream = nullptr);

 private:
  using TensorVec = std::vector<at::Tensor>;
  using OptTensor = std::optional<at::Tensor>;
  using OptPreStaged = std::optional<PreStagedDescriptors>;
  using OptKernelBarrier = std::optional<magi_attn_ext::KernelBarrier>;
  using CeSegList = std::vector<CeSegment>;
  using DataConstPtrs = std::array<const void*, kMaxDataGroups>;
  using SharedEvent = std::shared_ptr<PooledCudaEvent>;

  struct SlotDeviceStaging {
    void* dev_ptr = nullptr;
    size_t capacity_bytes = 0;
  };

  struct PinnedStagingBuffer {
    void* pinned_ptr = nullptr;
    size_t capacity_bytes = 0;
    PooledCudaEvent h2d_done_event;
  };

  struct DescriptorSection {
    const void* host_ptr = nullptr;
    size_t nbytes = 0;
    const char* null_err_msg = nullptr;
  };

  struct SlotStepCtx {
    int slot_idx = 0;
    uint64_t epoch = 0;
    const TransferPlan& plan;
    int64_t timeout_ms = 0;
    OptKernelBarrier& kb;
  };

  struct ReduceEpilogueParams {
    int slot_idx = 0;
    uint64_t epoch = 0;
    bool use_multimem = false;
    bool use_direct_symm_out = false;
    const ReduceSplitDesc* d_splits = nullptr;
    size_t num_splits = 0;
    const ReduceSrcEntry* d_entries = nullptr;
    size_t num_entries = 0;
    const MultimemReduceSplitDesc* d_mm_splits = nullptr;
    size_t num_mm_splits = 0;
    const uint8_t* mc_slot_base = nullptr;
    uint8_t* local_slot_base = nullptr;
    int num_groups = 0;
    size_t out_num_tokens = 0;
    std::array<size_t, kMaxDataGroups> elems_per_token{};
    size_t num_heads = 0;
    size_t head_dim = 0;
    std::array<uint32_t, kMaxDataGroups> group_base_units{};
    std::array<uint32_t, kMaxDataGroups> mm_group_base_units{};
    std::array<uint32_t, kMaxDataGroups> mm_unicast_group_base_units{};
    uint32_t macro_chunk_tokens = 0;
    SymmDType out_symm_dtype = SymmDType::kBFloat16;
    SymmDType comm_symm_dtype = SymmDType::kBFloat16;
    SymmDType lse_symm_dtype = SymmDType::kFloat32;
    SymmReduceOp symm_op = SymmReduceOp::kSum;
    bool acc_reduce = false;
    bool deterministic = false;
    int rank = 0;
    int64_t debug_wait_timeout_ms = 0;
    std::array<int, kMaxLsaRanks> remote_wait_ranks{};
    size_t num_remote_wait_ranks = 0;
  };

  struct DeferredReduceState {
    bool pending = false;
    std::weak_ptr<PooledCudaEvent> done_ev_weak;
    std::optional<at::cuda::CUDAStream> caller_cuda_stream;
    cudaStream_t caller_raw_stream = nullptr;
    TensorVec result_outputs;
    OptTensor result_output_lse;
    OptTensor keepalive_pre_staged;
    ReduceEpilogueParams ep;
  };

  void check_alive() const {
    SYMM_HOST_ASSERT(!destroyed_ && ctx_ != nullptr && !ctx_->is_closed(), "SymmBuffer is destroyed or its SymmContext is closed");
  }
  void check_slot_idx(int slot_idx) const {
    SYMM_HOST_ASSERT(slot_idx >= 0 && slot_idx < num_slots_, "slot_idx out of range [0, num_slots)");
  }

  at::cuda::CUDAStream enter_collective_stream(const TransferPlan& plan, TransferPlanKind kind, const char* op_name, int64_t timeout_ms, size_t num_inputs) const;
  void assert_no_active_zero_copy_slots(const char* action_prefix, const char* suffix = "") const;
  void validate_pre_staged_descriptors(const PreStagedDescriptors& staged, const TransferPlan& plan, const PlanDescriptorBytes& expected, int dev_id) const;
  int prepare_next_slot();
  LsaPeerAddrs make_slot_peer_addrs(int world_size, size_t slot_byte_base) const;
  size_t append_pinned_staging(size_t cap_bytes);
  size_t prepare_descriptor_staging(int slot, const OptPreStaged& pre, size_t dyn_bytes, const at::cuda::CUDAStream& s0, const at::cuda::CUDAStream* s1 = nullptr);
  void stage_sections(int slot, size_t pin, const DescriptorSection* secs, const void** out, size_t n, cudaStream_t s, const char* tag = nullptr);
  void* stage_descriptors(int slot_idx, size_t pinned_idx, const void* host_src, size_t nbytes, cudaStream_t stream);
  void emit_wait_epoch(cudaStream_t s, uint64_t* const* addrs, const int* peers, size_t n, const SlotStepCtx& step, const char* phase, uint64_t target) const;
  void emit_phase_d_credit_wait(cudaStream_t s, const SlotStepCtx& step, uint8_t wait_mask, bool fuse_in_kernel, bool wait_epilogue, const char* phase_name);
  void emit_ce_send(const at::cuda::CUDAStream& s, const SlotStepCtx& step, uint8_t mask, const CeSegList& segs, const DataConstPtrs& ins, const void* lse);
  SendControlArgs make_send_ctrl(const SlotStepCtx& step, uint8_t notify, uint8_t wait_rel, uint8_t wait, uint8_t is_reduce, bool mc_notify = false) const;
  void run_reduce_epilogue(cudaStream_t s, const ReduceEpilogueParams& ep, const TensorVec& outs, const OptTensor& out_lse, bool wait_chunk, bool wait_empty, int ctas);
  ReduceReturnTuple commit_deferred(
      const at::cuda::CUDAStream& cs,
      const OptPreStaged& pre,
      const ReduceEpilogueParams& ep,
      TensorVec outs,
      OptTensor lse,
      SharedEvent ev);

  void release_buffer_resources(bool strict);
  void destroy_impl(bool from_dtor);
  bool flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool from_release);
  bool flush_deferred_reduce_up_to(uint64_t target_epoch, cudaStream_t target_wait_stream, bool prefer_wait_stream_for_target, bool from_release);
  void flush_all_deferred_reduces(bool from_release);
  size_t acquire_pinned_staging(size_t nbytes);
  void reserve_descriptor_staging(int slot_idx, size_t nbytes, cudaStream_t stream);
  void release_slot_on_stream(int slot_idx, uint64_t epoch_val, cudaStream_t release_stream);

  std::shared_ptr<SymmContext> ctx_;
  std::shared_ptr<bool> alive_token_;
  uint64_t buffer_instance_id_ = 0;
  int buf_idx_ = -1;
  int num_slots_ = 0;
  int device_num_sms_ = 0;
  uint64_t epoch_ = 0;
  size_t slot_stride_bytes_ = 0;
  bool destroyed_ = true;

  PooledCudaEvent last_reduce_epilogue_event_;
  PooledCudaEvent direct_pool_consumed_event_;
  LsaPeerAddrs peer_ws_addrs_{};
  std::array<bool, kMaxSlots> slot_in_use_{};
  std::array<bool, kMaxSlots> slot_prev_used_multimem_{};
  std::array<bool, kMaxSlots> slot_prev_used_direct_symm_out_{};
  std::array<uint64_t, kMaxSlots> slot_active_epoch_{};
  std::array<PooledCudaEvent, kMaxSlots> slot_ev_in_{};
  std::array<PooledCudaEvent, kMaxSlots> slot_ev_reduce_ready_{};
  std::array<PooledCudaEvent, kMaxSlots> slot_ev_sent_{};
  std::array<PooledCudaEvent, kMaxSlots> release_event_{};
  std::array<PooledCudaEvent, kMaxSlots> recv_ready_event_{};
  std::array<SlotDeviceStaging, kMaxSlots> slot_staging_{};
  std::array<DeferredReduceState, kMaxSlots> deferred_reduce_{};
  std::vector<PinnedStagingBuffer> pinned_staging_pool_;

  std::vector<void*> ce_dsts_;
  std::vector<const void*> ce_srcs_;
  std::vector<size_t> ce_sizes_;
};

} // namespace magi_attn_comm::grpcoll_symm
