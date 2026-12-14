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

enum class ReduceBackend : uint8_t {
  kOwner = 0,
  kMultimem = 1,
  kDirectAtomic = 2,
};

enum class SendBackend : uint8_t {
  kCopyEngine = 0,
  kTma = 1,
  kTmaCast = 2,
  kTmaAtomic = 3,
};

struct ReduceExecution {
  ReduceBackend reduce = ReduceBackend::kOwner;
  SendBackend send = SendBackend::kTma;
  int send_max_ctas = 0;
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
  TransferPlanKind kind() const noexcept {
    return plan_.kind;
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
  const ChunkTask* mm_chunk_tasks() const noexcept {
    return mm_chunk_tasks_;
  }
  const MultimemReduceSplitDesc* mm_reduce_splits() const noexcept {
    return mm_reduce_splits_;
  }
  const ChunkTask* direct_chunk_tasks() const noexcept {
    return direct_chunk_tasks_;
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
      const ChunkTask* mm_chunk_tasks,
      const MultimemReduceSplitDesc* mm_reduce_splits,
      const ChunkTask* direct_chunk_tasks)
      : plan_(std::move(plan)),
        descriptors_(std::move(descriptors)),
        upload_done_event_(std::move(upload_done_event)),
        buffer_instance_id_(buffer_instance_id),
        device_id_(device_id),
        chunk_tasks_(chunk_tasks),
        reduce_splits_(reduce_splits),
        reduce_src_entries_(reduce_src_entries),
        mm_chunk_tasks_(mm_chunk_tasks),
        mm_reduce_splits_(mm_reduce_splits),
        direct_chunk_tasks_(direct_chunk_tasks) {}

  TransferPlan plan_;
  at::Tensor descriptors_;
  mutable PooledCudaEvent upload_done_event_;
  uint64_t buffer_instance_id_ = 0;
  int device_id_ = -1;
  const ChunkTask* chunk_tasks_ = nullptr;
  const ReduceSplitDesc* reduce_splits_ = nullptr;
  const ReduceSrcEntry* reduce_src_entries_ = nullptr;
  const ChunkTask* mm_chunk_tasks_ = nullptr;
  const MultimemReduceSplitDesc* mm_reduce_splits_ = nullptr;
  const ChunkTask* direct_chunk_tasks_ = nullptr;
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
  std::shared_ptr<PreparedPlan> prepare_plan(const TransferPlan& plan);

  CastReturnTuple group_cast(
      const std::vector<at::Tensor>& inputs,
      const std::shared_ptr<PreparedPlan>& prepared_plan,
      const std::optional<std::vector<at::Tensor>>& outputs = std::nullopt,
      const std::optional<at::Tensor>& input_lse = std::nullopt,
      const std::optional<at::Tensor>& output_lse = std::nullopt,
      bool zero_copy = false,
      bool async_op = false,
      bool force_sm_send = false,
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
      bool async_op = false,
      bool force_sm_send = false,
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
    ReduceBackend backend = ReduceBackend::kOwner;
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
    SymmDType out_symm_dtype = SymmDType::kBFloat16;
    SymmDType comm_symm_dtype = SymmDType::kBFloat16;
    SymmDType lse_symm_dtype = SymmDType::kFloat32;
    SymmReduceOp symm_op = SymmReduceOp::kSum;
    bool acc_reduce = false;
    bool deterministic = false;
    int rank = 0;
    int64_t debug_wait_timeout_ms = 0;
    PeerMask remote_wait_mask = 0;
  };

  struct DeferredReduceState {
    bool pending = false;
    std::weak_ptr<PooledCudaEvent> done_ev_weak;
    std::optional<at::cuda::CUDAStream> caller_cuda_stream;
    cudaStream_t caller_raw_stream = nullptr;
    TensorVec result_outputs;
    OptTensor result_output_lse;
    SharedPreparedPlan keepalive_plan;
    ReduceEpilogueParams ep;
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
  bool resolve_direct_symm_outputs(
      const TransferPlan& plan,
      const TensorVec& outputs,
      const std::array<size_t, kMaxDataGroups>& out_tb,
      size_t out_elem_bytes,
      DirectOutputPeerAddrs& out_peer_addrs) const;
  int prepare_next_slot();
  LsaPeerAddrs make_slot_peer_addrs(int world_size, size_t slot_byte_base) const;
  void emit_wait_epoch(cudaStream_t s, uint64_t* const* addrs, const int* peers, size_t n, const SlotStepCtx& step, const char* phase, uint64_t target) const;
  void emit_phase_d_credit_wait(cudaStream_t s, const SlotStepCtx& step, PeerMask wait_mask, bool fuse_in_kernel, bool wait_epilogue, const char* phase_name);
  void emit_ce_send(const at::cuda::CUDAStream& s, const SlotStepCtx& step, PeerMask mask, const CeSegList& segs, const DataConstPtrs& ins, const void* lse);
  SendControlArgs make_send_ctrl(const SlotStepCtx& step, PeerMask notify, PeerMask wait_rel, PeerMask wait, uint8_t is_reduce) const;
  void emit_reduce_data_ready_wait(cudaStream_t s, const ReduceEpilogueParams& ep, const char* phase_name) const;
  void run_reduce_epilogue(cudaStream_t s, const ReduceEpilogueParams& ep, const TensorVec& outs, const OptTensor& out_lse, int ctas);
  ReduceReturnTuple commit_deferred(
      const at::cuda::CUDAStream& cs,
      const SharedPreparedPlan& prepared,
      const ReduceEpilogueParams& ep,
      TensorVec outs,
      OptTensor lse,
      SharedEvent ev);

  void release_buffer_resources(bool strict);
  void destroy_impl(bool from_dtor);
  bool flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool from_release);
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
  PooledCudaEvent direct_pool_consumed_event_;
  LsaPeerAddrs peer_ws_addrs_{};
  std::array<bool, kMaxSlots> slot_in_use_{};
  std::array<bool, kMaxSlots> slot_prev_used_multimem_{};
  std::array<bool, kMaxSlots> slot_prev_used_direct_symm_out_{};
  std::array<uint64_t, kMaxSlots> slot_active_epoch_{};
  std::array<PooledCudaEvent, kMaxSlots> slot_ev_in_{};
  std::array<PooledCudaEvent, kMaxSlots> slot_ev_sent_{};
  std::array<PooledCudaEvent, kMaxSlots> release_event_{};
  std::array<PooledCudaEvent, kMaxSlots> recv_ready_event_{};
  std::array<DeferredReduceState, kMaxSlots> deferred_reduce_{};

  std::vector<void*> ce_dsts_;
  std::vector<const void*> ce_srcs_;
  std::vector<size_t> ce_sizes_;
};

} // namespace magi_attn_comm::grpcoll_symm
