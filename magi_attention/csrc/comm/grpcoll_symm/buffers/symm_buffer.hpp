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

enum class SendBackend : uint8_t {
  kCopyEngine = 0,
  kTma = 1,
  kTmaCast = 2,
};

class PreparedPlan {
 public:
  PreparedPlan(const PreparedPlan&) = delete;
  PreparedPlan& operator=(const PreparedPlan&) = delete;

  const TransferPlan& plan() const noexcept {
    return plan_;
  }
  uint64_t buffer_instance_id() const noexcept {
    return buffer_instance_id_;
  }
  int device_id() const noexcept {
    return device_id_;
  }

 private:
  friend class SymmBuffer;

  const ChunkTask* chunk_tasks() const noexcept {
    return chunk_tasks_;
  }
  const ReduceSplitDesc* reduce_splits() const noexcept {
    return reduce_splits_;
  }
  const ReduceSrcEntry* reduce_src_entries() const noexcept {
    return reduce_src_entries_;
  }
  const std::array<uint32_t, kMaxDataGroups>& reduce_group_base_units() const noexcept {
    return reduce_group_base_units_;
  }

  void ensure_ready_on_stream(const at::cuda::CUDAStream& exec_stream) const {
    if (descriptors_.numel() == 0) {
      return;
    }
    if (upload_done_event_.valid()) {
      if (upload_done_event_.query()) {
        upload_done_event_.release();
      } else {
        upload_done_event_.wait_if_different_stream(exec_stream.stream());
      }
    }
    descriptors_.record_stream(exec_stream);
  }

  PreparedPlan(
      TransferPlan plan,
      at::Tensor descriptors,
      PooledCudaEvent upload_done_event,
      uint64_t buffer_instance_id,
      int device_id,
      const ChunkTask* chunk_tasks,
      const ReduceSplitDesc* reduce_splits,
      const ReduceSrcEntry* reduce_src_entries,
      std::array<uint32_t, kMaxDataGroups> reduce_group_base_units)
      : plan_(std::move(plan)),
        descriptors_(std::move(descriptors)),
        upload_done_event_(std::move(upload_done_event)),
        buffer_instance_id_(buffer_instance_id),
        device_id_(device_id),
        chunk_tasks_(chunk_tasks),
        reduce_splits_(reduce_splits),
        reduce_src_entries_(reduce_src_entries),
        reduce_group_base_units_(reduce_group_base_units) {}

  TransferPlan plan_;
  at::Tensor descriptors_;
  mutable PooledCudaEvent upload_done_event_;
  uint64_t buffer_instance_id_ = 0;
  int device_id_ = -1;
  const ChunkTask* chunk_tasks_ = nullptr;
  const ReduceSplitDesc* reduce_splits_ = nullptr;
  const ReduceSrcEntry* reduce_src_entries_ = nullptr;
  std::array<uint32_t, kMaxDataGroups> reduce_group_base_units_{};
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

  uint64_t epoch() const noexcept {
    return epoch_;
  }
  size_t slot_stride_bytes() const noexcept {
    return slot_stride_bytes_;
  }

  bool is_slot_in_use(int slot_idx) const;

  size_t ensure_capacity(size_t min_slot_bytes);
  std::shared_ptr<PreparedPlan> prepare_plan(const TransferPlan& plan);

  CastReturnTuple group_cast(
      const std::vector<at::Tensor>& inputs,
      const std::shared_ptr<PreparedPlan>& prepared_plan,
      const std::optional<std::vector<at::Tensor>>& outputs = std::nullopt,
      const std::optional<at::Tensor>& input_lse = std::nullopt,
      const std::optional<at::Tensor>& output_lse = std::nullopt,
      bool zero_copy = false,
      std::optional<magi_attn_ext::KernelBarrier> kernel_barrier = std::nullopt,
      int64_t debug_wait_timeout_ms = 0,
      cudaEvent_t input_ready_event = nullptr);

  ReduceReturnTuple group_reduce(
      const std::vector<at::Tensor>& inputs,
      const std::shared_ptr<PreparedPlan>& prepared_plan,
      const std::optional<std::vector<at::Tensor>>& outputs = std::nullopt,
      const std::string& reduce_op = "sum",
      bool acc_reduce = true,
      std::optional<at::ScalarType> comm_dtype = std::nullopt,
      const std::optional<at::Tensor>& input_lse = std::nullopt,
      const std::optional<at::Tensor>& output_lse = std::nullopt,
      std::optional<magi_attn_ext::KernelBarrier> kernel_barrier = std::nullopt,
      int64_t debug_wait_timeout_ms = 0,
      bool deterministic = false);

  void release_slot(int slot_idx, uint64_t expected_epoch, cudaStream_t release_stream = nullptr);

 private:
  using TensorVec = std::vector<at::Tensor>;
  using OptTensor = std::optional<at::Tensor>;
  using SharedPreparedPlan = std::shared_ptr<PreparedPlan>;
  using OptKernelBarrier = std::optional<magi_attn_ext::KernelBarrier>;
  using CeSegList = std::vector<CeSegment>;
  using DataConstPtrs = std::array<const void*, kMaxDataGroups>;
  using SharedEvent = std::shared_ptr<PooledCudaEvent>;
  using SharedKernel = std::shared_ptr<JitKernel>;

  struct SlotStepCtx {
    int slot_idx = 0;
    uint64_t epoch = 0;
    const TransferPlan& plan;
    int64_t timeout_ms = 0;
    OptKernelBarrier& kb;
    SharedKernel send_kernel;
    SharedKernel debug_wait_kernel;
  };

  struct DeferredReduceState {
    uint64_t epoch = 0;
    uint8_t* local_slot_base = nullptr;
    std::array<size_t, kMaxDataGroups> elems_per_token{};
    size_t head_dim = 0;
    SymmDType out_symm_dtype = SymmDType::kBFloat16;
    SymmDType comm_symm_dtype = SymmDType::kBFloat16;
    SymmDType lse_symm_dtype = SymmDType::kFloat32;
    SymmReduceOp symm_op = SymmReduceOp::kSum;
    bool acc_reduce = false;
    bool deterministic = false;
    int64_t debug_wait_timeout_ms = 0;

    at::cuda::CUDAStream caller_stream;
    std::weak_ptr<PooledCudaEvent> done_ev_weak;
    TensorVec result_outputs;
    OptTensor result_output_lse;
    SharedPreparedPlan plan;
    SharedKernel wait_kernel;
    SharedKernel reduce_kernel;
  };

  struct SlotState {
    uint64_t zero_copy_epoch = 0; // 0 means idle (epochs start at 1)
    PooledCudaEvent ev_in;
    PooledCudaEvent ev_sent;
    PooledCudaEvent ev_release;
    PooledCudaEvent ev_recv_ready;
    std::optional<DeferredReduceState> deferred_reduce;
  };

  void check_alive() const {
    SYMM_HOST_ASSERT(!destroyed_ && ctx_ != nullptr && !ctx_->is_closed(), "SymmBuffer is destroyed or its SymmContext is closed");
  }
  void check_slot_idx(int slot_idx) const {
    SYMM_HOST_ASSERT(slot_idx >= 0 && slot_idx < num_slots_, "slot_idx out of range [0, num_slots)");
  }

  at::cuda::CUDAStream enter_collective_stream(const SharedPreparedPlan& prepared, TransferPlanKind kind, const char* op_name, int64_t timeout_ms, size_t num_inputs)
      const;
  void assert_no_active_zero_copy_slots(const char* action_prefix, const char* suffix = "") const;
  int prepare_next_slot();
  LsaPeerAddrs make_slot_peer_addrs(int world_size, size_t slot_byte_base) const;
  void emit_wait_epoch(cudaStream_t s, PeerMask mask, const SlotStepCtx& step, const char* phase, uint64_t target, bool wait_released_from) const;
  void emit_phase_d_credit_wait(cudaStream_t s, const SlotStepCtx& step, bool fuse_in_kernel, const char* phase_name);
  void emit_ce_send(const at::cuda::CUDAStream& s, const SlotStepCtx& step, PeerMask mask, const CeSegList& segs, const DataConstPtrs& ins, const void* lse);
  SendControlArgs make_send_ctrl(const SlotStepCtx& step) const;
  void emit_send(
      const at::cuda::CUDAStream& exec_s,
      const SlotStepCtx& step,
      SendBackend send_backend,
      const SharedPreparedPlan& prepared,
      size_t slot_byte_base,
      const DataConstPtrs& in_ptrs,
      const void* in_lse_ptr,
      SymmDType in_dt = SymmDType::kBFloat16,
      SymmDType comm_dt = SymmDType::kBFloat16);
  void emit_reduce_data_ready_wait(cudaStream_t s, int slot_idx, const DeferredReduceState& st, const char* phase_name) const;
  void run_reduce_epilogue(cudaStream_t s, int slot_idx, const DeferredReduceState& st, int ctas);
  ReduceReturnTuple commit_deferred(int slot_idx, DeferredReduceState st, SharedEvent ev);

  void release_buffer_resources();
  void destroy_impl(bool from_dtor);
  bool flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool skip_done_record);
  bool flush_deferred_reduce_up_to(uint64_t target_epoch, cudaStream_t target_wait_stream, bool prefer_wait_stream_for_target, bool from_release);
  void flush_all_deferred_reduces(bool from_release);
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
  LsaPeerAddrs peer_ws_addrs_{};
  std::array<SlotState, kMaxSlots> slots_{};
};

} // namespace magi_attn_comm::grpcoll_symm
