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

#include "symm_buffer.hpp"

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

#include "../driver/api.hpp"
#include "../kernels/api.hpp"

namespace magi_attn_comm::grpcoll_symm {

namespace {

// Pre-allocated per-slot descriptor staging capacity (64 KiB = 4096 ChunkTasks)
// so steady-state TMA/SM operations never invoke cudaHostAlloc or cudaMalloc on the hot path.
constexpr size_t kInitialDescriptorStagingBytes = 64 * 1024;
constexpr size_t kMaxSlotAlignableSize = std::numeric_limits<size_t>::max() - (kSlotAlignBytes - 1);

bool is_supported_cast_data_dtype(at::ScalarType dtype) noexcept {
  return dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat || dtype == at::kDouble;
}

SymmDType to_symm_dtype(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16:
      return SymmDType::kBFloat16;
    case at::kHalf:
      return SymmDType::kFloat16;
    case at::kFloat:
      return SymmDType::kFloat32;
    case at::kDouble:
      return SymmDType::kFloat64;
    default:
      SYMM_HOST_ASSERT(false, "Unsupported ScalarType in grpcoll_symm");
  }
}

SymmReduceOp parse_symm_reduce_op(const std::string& reduce_op) {
  if (reduce_op == "sum") {
    return SymmReduceOp::kSum;
  }
  if (reduce_op == "avg") {
    return SymmReduceOp::kAvg;
  }
  if (reduce_op == "lse") {
    return SymmReduceOp::kLse;
  }
  SYMM_HOST_ASSERT(false, "Unsupported reduce_op in SymmBuffer::group_reduce: " + reduce_op);
}

size_t compute_tensor_token_bytes(const at::Tensor& t) {
  SYMM_HOST_ASSERT(t.dim() >= 2, "Data tensor must have at least 2 dimensions [tokens, ...]");
  size_t trailing_numel = 1;
  for (int64_t d = 1; d < t.dim(); ++d) {
    const int64_t dim_sz = t.size(d);
    SYMM_HOST_ASSERT(dim_sz > 0, "Data tensor trailing dimensions must be strictly positive");
    const size_t dim_u = static_cast<size_t>(dim_sz);
    SYMM_HOST_ASSERT(trailing_numel <= std::numeric_limits<size_t>::max() / dim_u, "Data tensor trailing element count overflow");
    trailing_numel *= dim_u;
  }
  const size_t elem_bytes = static_cast<size_t>(t.element_size());
  SYMM_HOST_ASSERT(trailing_numel <= std::numeric_limits<size_t>::max() / elem_bytes, "Data tensor per-token byte size overflow");
  return trailing_numel * elem_bytes;
}

uint64_t next_symm_buffer_instance_id() noexcept {
  static std::atomic<uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

int select_sync_cast_send_max_ctas(const TransferPlan& plan, int device_num_sms) noexcept {
  if (plan.remote_notify_ranks.size() <= 1) {
    return std::min(device_num_sms, kSyncSinglePeerCastSendMaxCtas);
  }
  if (!plan.chunk_tasks.empty()) {
    uint64_t bytes_per_tok = plan.has_lse ? static_cast<uint64_t>(plan.num_heads * plan.lse_elem_bytes) : 0ULL;
    for (int g = 0; g < plan.num_groups; ++g) {
      bytes_per_tok += static_cast<uint64_t>(plan.comm_tb[static_cast<size_t>(g)]);
    }
    const uint64_t total_send_bytes = static_cast<uint64_t>(plan.total_send_tokens) * bytes_per_tok;
    const uint64_t num_tasks_u64 = static_cast<uint64_t>(plan.chunk_tasks.size());
    if (total_send_bytes <= num_tasks_u64 * static_cast<uint64_t>(kMaxTmaChunkBytes / 2)) {
      return std::min(device_num_sms, kSyncSinglePeerCastSendMaxCtas);
    }
  }
  return std::min(device_num_sms, kSyncCastSendMaxCtas);
}

std::vector<at::Tensor> allocate_reduce_outputs(const std::vector<at::Tensor>& inputs, size_t out_num_tokens, at::ScalarType out_dtype) {
  std::vector<at::Tensor> allocated_outputs;
  allocated_outputs.reserve(inputs.size());
  for (const at::Tensor& in_g : inputs) {
    std::vector<int64_t> out_sizes;
    out_sizes.reserve(static_cast<size_t>(in_g.dim()));
    out_sizes.push_back(static_cast<int64_t>(out_num_tokens));
    for (int64_t d = 1; d < in_g.dim(); ++d) {
      out_sizes.push_back(in_g.size(d));
    }
    at::Tensor allocated = at::empty(out_sizes, in_g.options().dtype(out_dtype));
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(allocated.data_ptr()) % kDataUnitBytes == 0, "Internally allocated output tensor is not 16-byte aligned");
    allocated_outputs.push_back(std::move(allocated));
  }
  return allocated_outputs;
}

std::array<uint32_t, kMaxDataGroups> extract_reduce_group_base_units(const ReduceSlotLayout& layout, int num_groups) {
  std::array<uint32_t, kMaxDataGroups> base_units = {0, 0, 0};
  for (int g = 0; g < num_groups; ++g) {
    const size_t off_bytes = layout.group_offset[g];
    SYMM_HOST_ASSERT(
        off_bytes % kDataUnitBytes == 0 && (off_bytes / kDataUnitBytes) <= std::numeric_limits<uint32_t>::max(),
        "Reduce group_offset overflows uint32_t 16-byte units");
    base_units[static_cast<size_t>(g)] = static_cast<uint32_t>(off_bytes / kDataUnitBytes);
  }
  return base_units;
}

} // namespace

SymmBuffer::SymmBuffer(std::shared_ptr<SymmContext> ctx, int buf_idx, int num_slots)
    : ctx_(std::move(ctx)), alive_token_(std::make_shared<bool>(true)), buffer_instance_id_(next_symm_buffer_instance_id()), buf_idx_(buf_idx), num_slots_(num_slots) {
  SYMM_HOST_ASSERT(ctx_ != nullptr && !ctx_->is_closed(), "SymmBuffer requires an open non-null SymmContext");
  SYMM_HOST_ASSERT(buf_idx_ >= 0 && buf_idx_ < kNumBuffers, "buf_idx out of range [0, kNumBuffers)");
  SYMM_HOST_ASSERT(num_slots_ >= 1 && num_slots_ <= kMaxSlots, "num_slots out of range [1, kMaxSlots]");

  device_num_sms_ = get_device_sm_count(ctx_->device_id());
  epoch_ = ctx_->attach_buffer(buf_idx_, num_slots_);
  for (int r = 0; r < ctx_->group_size(); ++r) {
    peer_ws_addrs_.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_workspace(r));
  }
  if (ctx_->has_data_window(buf_idx_)) {
    const size_t registered_win = ctx_->data_window_size(buf_idx_);
    slot_stride_bytes_ = (registered_win / static_cast<size_t>(num_slots_)) & ~(kSlotAlignBytes - 1);
  }

  try {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx_->device_id()));
    last_reduce_epilogue_event_ = ctx_->acquire_event();
    direct_pool_consumed_event_ = ctx_->acquire_event();

    pinned_staging_pool_.reserve(static_cast<size_t>(num_slots_) * 2);
    for (int s = 0; s < num_slots_; ++s) {
      const size_t idx = static_cast<size_t>(s);
      slot_ev_in_[idx] = ctx_->acquire_event();
      slot_ev_reduce_ready_[idx] = ctx_->acquire_event();
      slot_ev_sent_[idx] = ctx_->acquire_event();
      release_event_[idx] = ctx_->acquire_event();
      recv_ready_event_[idx] = ctx_->acquire_event();

      auto& staging = slot_staging_[idx];
      CUDA_RUNTIME_CHECK(cudaMalloc(&staging.dev_ptr, kInitialDescriptorStagingBytes));
      staging.capacity_bytes = kInitialDescriptorStagingBytes;

      PinnedStagingBuffer pinned_entry{};
      pinned_entry.h2d_done_event = ctx_->acquire_event();
      try {
        CUDA_RUNTIME_CHECK(cudaHostAlloc(&pinned_entry.pinned_ptr, kInitialDescriptorStagingBytes, cudaHostAllocDefault));
      } catch (...) {
        pinned_entry.h2d_done_event.release();
        throw;
      }
      pinned_entry.capacity_bytes = kInitialDescriptorStagingBytes;
      pinned_staging_pool_.push_back(std::move(pinned_entry));
    }

    ce_dsts_.reserve(64);
    ce_srcs_.reserve(64);
    ce_sizes_.reserve(64);
  } catch (...) {
    if (alive_token_ != nullptr) {
      *alive_token_ = false;
    }
    for (auto& pinned_entry : pinned_staging_pool_) {
      pinned_entry.h2d_done_event.release();
      if (pinned_entry.pinned_ptr != nullptr) {
        (void)cudaFreeHost(pinned_entry.pinned_ptr);
        pinned_entry.pinned_ptr = nullptr;
      }
      pinned_entry.capacity_bytes = 0;
    }
    pinned_staging_pool_.clear();
    for (int s = 0; s < num_slots_; ++s) {
      const size_t idx = static_cast<size_t>(s);
      auto& staging = slot_staging_[idx];
      slot_ev_sent_[idx].release();
      slot_ev_reduce_ready_[idx].release();
      slot_ev_in_[idx].release();
      release_event_[idx].release();
      recv_ready_event_[idx].release();
      if (staging.dev_ptr != nullptr) {
        (void)cudaFree(staging.dev_ptr);
        staging.dev_ptr = nullptr;
      }
      staging.capacity_bytes = 0;
    }
    direct_pool_consumed_event_.release();
    last_reduce_epilogue_event_.release();
    ctx_->detach_buffer(buf_idx_, num_slots_, epoch_);
    throw;
  }

  destroyed_ = false;
}

SymmBuffer::~SymmBuffer() noexcept {
  if (!destroyed_) {
    try {
      destroy_impl(true);
    } catch (...) {
    }
  }
}

void SymmBuffer::destroy() {
  destroy_impl(false);
}

void SymmBuffer::destroy_impl(bool from_dtor) {
  if (destroyed_) {
    return;
  }

  if (!from_dtor) {
    for (int s = 0; s < num_slots_; ++s) {
      const size_t idx = static_cast<size_t>(s);
      SYMM_HOST_ASSERT(
          !slot_in_use_[idx],
          "Cannot destroy SymmBuffer (buf_idx=" + std::to_string(buf_idx_) + ") while zero-copy slot " + std::to_string(s) +
              " (epoch=" + std::to_string(slot_active_epoch_[idx]) + ") is still in use; call work.release() before releasing buffer");
    }
  }

  const int dev_id = ctx_ != nullptr ? ctx_->device_id() : -1;
  int prev_dev = -1;
  const bool has_cuda_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (has_cuda_ctx && dev_id >= 0 && prev_dev != dev_id) {
    (void)cudaSetDevice(dev_id);
  }

  if (ctx_ != nullptr && !ctx_->is_closed()) {
    if (!from_dtor) {
      flush_all_deferred_reduces(/*from_release=*/false);
      CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    } else {
      try {
        flush_all_deferred_reduces(/*from_release=*/true);
      } catch (...) {
      }
      const cudaError_t sync_err = cudaDeviceSynchronize();
      if (sync_err != cudaSuccess && sync_err != cudaErrorCudartUnloading) {
        (void)cudaGetLastError();
      }
    }
  }

  if (alive_token_ != nullptr) {
    *alive_token_ = false;
  }

  last_reduce_epilogue_event_.release();
  direct_pool_consumed_event_.release();
  for (auto& pinned_entry : pinned_staging_pool_) {
    if (!from_dtor && pinned_entry.h2d_done_event.valid() && pinned_entry.h2d_done_event.is_recorded()) {
      pinned_entry.h2d_done_event.synchronize();
    }
    pinned_entry.h2d_done_event.release();
    if (pinned_entry.pinned_ptr != nullptr) {
      if (!from_dtor) {
        CUDA_RUNTIME_CHECK(cudaFreeHost(pinned_entry.pinned_ptr));
      } else {
        const cudaError_t err = cudaFreeHost(pinned_entry.pinned_ptr);
        if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
          (void)cudaGetLastError();
        }
      }
      pinned_entry.pinned_ptr = nullptr;
    }
    pinned_entry.capacity_bytes = 0;
  }
  pinned_staging_pool_.clear();

  for (int s = 0; s < num_slots_; ++s) {
    const size_t idx = static_cast<size_t>(s);
    auto& staging = slot_staging_[idx];
    slot_ev_sent_[idx].release();
    slot_ev_reduce_ready_[idx].release();
    slot_ev_in_[idx].release();
    release_event_[idx].release();
    recv_ready_event_[idx].release();
    deferred_reduce_[idx] = DeferredReduceState{};

    if (staging.dev_ptr != nullptr) {
      if (!from_dtor) {
        CUDA_RUNTIME_CHECK(cudaFree(staging.dev_ptr));
      } else {
        const cudaError_t err = cudaFree(staging.dev_ptr);
        if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
          (void)cudaGetLastError();
        }
      }
      staging.dev_ptr = nullptr;
    }
    staging.capacity_bytes = 0;
    slot_in_use_[idx] = false;
    slot_prev_used_multimem_[idx] = false;
    slot_prev_used_direct_symm_out_[idx] = false;
    slot_active_epoch_[idx] = 0;
  }

  if (ctx_ != nullptr) {
    ctx_->detach_buffer(buf_idx_, num_slots_, epoch_);
  }

  if (has_cuda_ctx && dev_id >= 0 && prev_dev != dev_id) {
    (void)cudaSetDevice(prev_dev);
  }

  ctx_.reset();
  destroyed_ = true;
}

bool SymmBuffer::is_slot_in_use(int slot_idx) const {
  check_alive();
  check_slot_idx(slot_idx);
  return slot_in_use_[static_cast<size_t>(slot_idx)];
}

uint64_t SymmBuffer::slot_active_epoch(int slot_idx) const {
  check_alive();
  check_slot_idx(slot_idx);
  return slot_active_epoch_[static_cast<size_t>(slot_idx)];
}

size_t SymmBuffer::ensure_capacity(size_t min_slot_bytes) {
  check_alive();
  SYMM_HOST_ASSERT(min_slot_bytes <= kMaxSlotAlignableSize, "min_slot_bytes overflows kSlotAlignBytes alignment");

  const size_t aligned_slot = align_up(min_slot_bytes, kSlotAlignBytes);
  const size_t slots_u = static_cast<size_t>(num_slots_);
  SYMM_HOST_ASSERT(aligned_slot <= kMaxSlotAlignableSize / slots_u, "num_slots * min_slot_bytes overflows size_t");

  const size_t min_win = std::max<size_t>(kWinAlignBytes, slots_u * aligned_slot);
  const size_t target_win = align_up(min_win, kSlotAlignBytes);

  if (target_win > ctx_->data_window_size(buf_idx_)) {
    for (int s = 0; s < num_slots_; ++s) {
      SYMM_HOST_ASSERT(
          !slot_in_use_[static_cast<size_t>(s)],
          "Cannot grow symmetric data window (buf_idx=" + std::to_string(buf_idx_) + ") while zero-copy slot " + std::to_string(s) +
              " (epoch=" + std::to_string(slot_active_epoch_[static_cast<size_t>(s)]) + ") is still in use");
    }
    flush_all_deferred_reduces(/*from_release=*/false);
    ctx_->ensure_data_window(buf_idx_, target_win);
  }

  const size_t registered_win = ctx_->data_window_size(buf_idx_);
  slot_stride_bytes_ = (registered_win / slots_u) & ~(kSlotAlignBytes - 1);
  SYMM_HOST_ASSERT(slot_stride_bytes_ >= aligned_slot, "Computed slot_stride_bytes is smaller than aligned_slot");
  return registered_win;
}

at::Tensor SymmBuffer::ensure_direct_output_pool(size_t min_bytes) {
  check_alive();
  SYMM_HOST_ASSERT(min_bytes > 0 && min_bytes <= kMaxSlotAlignableSize, "min_bytes overflows kSlotAlignBytes alignment");

  const size_t target_bytes = align_up(min_bytes, kSlotAlignBytes);
  if (target_bytes > ctx_->direct_output_pool_size(buf_idx_)) {
    for (int s = 0; s < num_slots_; ++s) {
      SYMM_HOST_ASSERT(
          !slot_in_use_[static_cast<size_t>(s)],
          "Cannot grow symmetric direct output pool (buf_idx=" + std::to_string(buf_idx_) + ") while zero-copy slot " + std::to_string(s) +
              " (epoch=" + std::to_string(slot_active_epoch_[static_cast<size_t>(s)]) + ") is still in use");
    }
    flush_all_deferred_reduces(/*from_release=*/false);
  }
  at::Tensor pool = ctx_->ensure_direct_output_pool(buf_idx_, min_bytes);
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  const at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  direct_pool_consumed_event_.wait_if_different_stream(caller_stream.stream());
  return pool;
}

void SymmBuffer::mark_direct_output_pool_consumed(std::optional<cudaStream_t> stream) {
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t target_stream = nullptr;
  if (!stream.has_value()) {
    target_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id)).stream();
  } else {
    target_stream = *stream;
    int stream_dev = -1;
    if (target_stream == nullptr || target_stream == cudaStreamLegacy || target_stream == cudaStreamPerThread) {
      CUDA_RUNTIME_CHECK(cudaGetDevice(&stream_dev));
    } else {
      CUDA_RUNTIME_CHECK(cudaStreamGetDevice(target_stream, &stream_dev));
    }
    SYMM_HOST_ASSERT(
        stream_dev == dev_id,
        "mark_direct_output_pool_consumed stream device (" + std::to_string(stream_dev) + ") does not match SymmContext device_id (" + std::to_string(dev_id) + ")");
  }
  direct_pool_consumed_event_.record(target_stream);
}

bool SymmBuffer::flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool from_release) {
  const size_t s_idx = static_cast<size_t>(slot_idx);
  DeferredReduceState& st = deferred_reduce_[s_idx];
  if (!st.pending || destroyed_ || ctx_ == nullptr || ctx_->is_closed()) {
    return false;
  }

  const int dev_id = ctx_->device_id();
  bool use_wait_stream = false;
  if (prefer_wait_stream) {
    int stream_dev = -1;
    if (wait_stream == nullptr || wait_stream == cudaStreamLegacy || wait_stream == cudaStreamPerThread) {
      CUDA_RUNTIME_CHECK(cudaGetDevice(&stream_dev));
    } else {
      CUDA_RUNTIME_CHECK(cudaStreamGetDevice(wait_stream, &stream_dev));
    }
    if (stream_dev == dev_id) {
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(wait_stream, &capture_status));
      SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, "grpcoll_symm deferred group_reduce wait does not support CUDA Graph stream capture");
      use_wait_stream = true;
    }
  }

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t exec_stream = use_wait_stream ? wait_stream : ctx_->reduce_stream().stream();
  const int reduce_max_ctas = use_wait_stream ? device_num_sms_ : kDefaultReduceOwnerMaxCtas;

  if (exec_stream != st.caller_raw_stream) {
    slot_ev_in_[s_idx].wait(exec_stream);
  }
  slot_ev_sent_[s_idx].wait_if_different_stream(exec_stream);
  last_reduce_epilogue_event_.wait_if_different_stream(exec_stream);

  SymmWorkspace* local_ws = ctx_->local_workspace();
  if (!st.use_multimem && st.num_remote_wait_ranks > 0) {
    const uint64_t* wait_addrs_const[kMaxLsaRanks];
    int wait_peers[kMaxLsaRanks];
    for (size_t i = 0; i < st.num_remote_wait_ranks; ++i) {
      const int src_r = st.remote_wait_ranks[i];
      wait_addrs_const[i] = local_ws->data_ready_epoch_ptr(buf_idx_, slot_idx, src_r);
      wait_peers[i] = src_r;
    }
    launch_signal_wait_gate(
        exec_stream,
        wait_addrs_const,
        wait_peers,
        static_cast<int>(st.num_remote_wait_ranks),
        st.rank,
        buf_idx_,
        slot_idx,
        "reduce_deferred_data_ready",
        st.epoch,
        static_cast<uint64_t>(st.debug_wait_timeout_ms));
  }

  at::cuda::CUDAStream exec_cuda_stream = !use_wait_stream
      ? ctx_->reduce_stream()
      : ((exec_stream == st.caller_raw_stream && st.caller_cuda_stream.has_value())
             ? *st.caller_cuda_stream
             : (exec_stream == nullptr ? at::cuda::getDefaultCUDAStream(static_cast<c10::DeviceIndex>(dev_id))
                                       : at::cuda::getStreamFromExternal(exec_stream, static_cast<c10::DeviceIndex>(dev_id))));

  if (st.keepalive_pre_staged.has_value()) {
    st.keepalive_pre_staged->record_stream(exec_cuda_stream);
  }
  if (!use_wait_stream || exec_stream != st.caller_raw_stream) {
    for (const at::Tensor& out_g : st.result_outputs) {
      out_g.record_stream(exec_cuda_stream);
    }
    if (st.result_output_lse.has_value()) {
      st.result_output_lse->record_stream(exec_cuda_stream);
    }
  }

  const int ws = ctx_->group_size();
  if (st.use_direct_symm_out) {
    release_slot_on_stream(slot_idx, st.epoch, exec_stream);
  } else if (st.use_multimem) {
    if (st.num_mm_splits > 0 && st.out_num_tokens > 0) {
      release_event_[s_idx].wait_if_different_stream(exec_stream);

      std::array<void*, kMaxDataGroups> output_ptrs = {nullptr, nullptr, nullptr};
      for (int g = 0; g < st.num_groups; ++g) {
        output_ptrs[static_cast<size_t>(g)] = st.result_outputs[static_cast<size_t>(g)].data_ptr();
      }
      uint8_t mm_wait_mask = 0u;
      for (size_t i = 0; i < st.num_remote_wait_ranks; ++i) {
        mm_wait_mask |= static_cast<uint8_t>(1u << st.remote_wait_ranks[i]);
      }
      const int mm_max_ctas = use_wait_stream ? device_num_sms_ : kDefaultReduceMultimemMaxCtas;
      uint32_t* reduce_done_ctr = (ws > 1) ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, slot_idx) : nullptr;

      launch_reduce_multimem(
          exec_stream,
          st.d_mm_splits,
          st.num_mm_splits,
          st.mc_slot_base,
          st.local_slot_base,
          local_ws,
          peer_ws_addrs_,
          reduce_done_ctr,
          output_ptrs,
          st.num_groups,
          st.out_num_tokens,
          st.elems_per_token,
          st.mm_group_base_units,
          st.mm_unicast_group_base_units,
          st.out_symm_dtype,
          st.comm_symm_dtype,
          st.acc_reduce,
          mm_wait_mask,
          buf_idx_,
          slot_idx,
          st.rank,
          ws,
          st.epoch,
          static_cast<uint64_t>(st.debug_wait_timeout_ms),
          mm_max_ctas);
      last_reduce_epilogue_event_.record(exec_stream);
      if (ws > 1) {
        release_event_[s_idx].record(exec_stream);
      }
    } else {
      SYMM_HOST_ASSERT(st.num_remote_wait_ranks == 0, "Empty deferred multimem reduce cannot have remote wait ranks");
      release_slot_on_stream(slot_idx, st.epoch, exec_stream);
    }
  } else if (st.num_splits > 0 && st.out_num_tokens > 0) {
    release_event_[s_idx].wait_if_different_stream(exec_stream);

    std::array<void*, kMaxDataGroups> output_ptrs = {nullptr, nullptr, nullptr};
    for (int g = 0; g < st.num_groups; ++g) {
      output_ptrs[static_cast<size_t>(g)] = st.result_outputs[static_cast<size_t>(g)].data_ptr();
    }
    void* output_lse_ptr = st.result_output_lse.has_value() ? st.result_output_lse->data_ptr() : nullptr;
    uint32_t* reduce_done_ctr = (ws > 1) ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, slot_idx) : nullptr;

    launch_reduce_owner(
        exec_stream,
        st.d_splits,
        st.num_splits,
        st.d_entries,
        st.num_entries,
        st.local_slot_base,
        local_ws,
        peer_ws_addrs_,
        reduce_done_ctr,
        output_ptrs,
        output_lse_ptr,
        st.num_groups,
        st.out_num_tokens,
        st.elems_per_token,
        st.num_heads,
        st.head_dim,
        st.group_base_units,
        st.macro_chunk_tokens,
        st.out_symm_dtype,
        st.comm_symm_dtype,
        st.lse_symm_dtype,
        st.symm_op,
        st.acc_reduce,
        /*wait_per_chunk=*/false,
        st.deterministic,
        buf_idx_,
        slot_idx,
        st.rank,
        ws,
        st.epoch,
        static_cast<uint64_t>(st.debug_wait_timeout_ms),
        reduce_max_ctas);
    last_reduce_epilogue_event_.record(exec_stream);
    if (ws > 1) {
      release_event_[s_idx].record(exec_stream);
    }
  } else {
    release_slot_on_stream(slot_idx, st.epoch, exec_stream);
  }
  last_reduce_epilogue_event_.record(exec_stream);
  if (auto locked_done = st.done_ev_weak.lock()) {
    locked_done->clear_deferred_wait_hook();
    if (!from_release) {
      locked_done->record(exec_stream);
    }
  }

  st.pending = false;
  st.use_multimem = false;
  st.use_direct_symm_out = false;
  st.done_ev_weak.reset();
  st.caller_cuda_stream.reset();
  st.result_outputs.clear();
  st.result_output_lse.reset();
  st.keepalive_pre_staged.reset();
  ctx_->release_slot_lease(buf_idx_);
  return use_wait_stream;
}

bool SymmBuffer::flush_deferred_reduce_up_to(uint64_t target_epoch, cudaStream_t target_wait_stream, bool prefer_wait_stream_for_target, bool from_release) {
  std::array<std::pair<uint64_t, int>, kMaxSlots> pending_list{};
  size_t count = 0;
  for (int s = 0; s < num_slots_; ++s) {
    const auto& st = deferred_reduce_[static_cast<size_t>(s)];
    if (st.pending && st.epoch <= target_epoch) {
      pending_list[count++] = {st.epoch, s};
    }
  }
  if (count == 0) {
    return false;
  }
  for (size_t i = 1; i < count; ++i) {
    const auto item = pending_list[i];
    size_t j = i;
    while (j > 0 && item < pending_list[j - 1]) {
      pending_list[j] = pending_list[j - 1];
      --j;
    }
    pending_list[j] = item;
  }

  bool target_ran_on_wait_stream = false;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t ep = pending_list[i].first;
    const int slot = pending_list[i].second;
    const bool is_target = (ep == target_epoch);
    const bool ran_on_wait = flush_deferred_reduce_slot(slot, is_target ? target_wait_stream : nullptr, is_target && prefer_wait_stream_for_target, from_release);
    if (is_target) {
      target_ran_on_wait_stream = ran_on_wait;
    }
  }
  return target_ran_on_wait_stream;
}

void SymmBuffer::flush_all_deferred_reduces(bool from_release) {
  (void)flush_deferred_reduce_up_to(std::numeric_limits<uint64_t>::max(), nullptr, /*prefer_wait_stream_for_target=*/false, from_release);
}

PreStagedDescriptors SymmBuffer::upload_plan_descriptors(const TransferPlan& plan) {
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));

  at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(caller_stream.stream(), &capture_status));
  SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, "grpcoll_symm upload_plan_descriptors does not support CUDA Graph stream capture");

  SYMM_HOST_ASSERT(plan.plan_id != 0, "TransferPlan must be produced by compile_group_cast_plan or compile_group_reduce_plan");
  SYMM_HOST_ASSERT(plan.rank == ctx_->group_rank() && plan.world_size == ctx_->group_size(), "TransferPlan (rank, world_size) does not match SymmContext");
  SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "chunk_tasks byte size overflow");
  SYMM_HOST_ASSERT(plan.send_macro_chunks.size() <= std::numeric_limits<size_t>::max() / sizeof(SendMacroChunkDesc), "send_macro_chunks byte size overflow");
  SYMM_HOST_ASSERT(plan.reduce_splits.size() <= std::numeric_limits<size_t>::max() / sizeof(ReduceSplitDesc), "reduce_splits byte size overflow");
  SYMM_HOST_ASSERT(plan.reduce_src_entries.size() <= std::numeric_limits<size_t>::max() / sizeof(ReduceSrcEntry), "reduce_src_entries byte size overflow");
  SYMM_HOST_ASSERT(plan.mm_chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "mm_chunk_tasks byte size overflow");
  SYMM_HOST_ASSERT(plan.mm_reduce_splits.size() <= std::numeric_limits<size_t>::max() / sizeof(MultimemReduceSplitDesc), "mm_reduce_splits byte size overflow");
  SYMM_HOST_ASSERT(plan.direct_chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "direct_chunk_tasks byte size overflow");

  const size_t tasks_bytes = plan.chunk_tasks.size() * sizeof(ChunkTask);
  const size_t macro_chunks_bytes = plan.send_macro_chunks.size() * sizeof(SendMacroChunkDesc);
  const size_t splits_bytes = plan.reduce_splits.size() * sizeof(ReduceSplitDesc);
  const size_t entries_bytes = plan.reduce_src_entries.size() * sizeof(ReduceSrcEntry);
  const size_t mm_tasks_bytes = plan.mm_chunk_tasks.size() * sizeof(ChunkTask);
  const size_t mm_splits_bytes = plan.mm_reduce_splits.size() * sizeof(MultimemReduceSplitDesc);
  const size_t direct_tasks_bytes = plan.direct_chunk_tasks.size() * sizeof(ChunkTask);
  SYMM_HOST_ASSERT(
      tasks_bytes <= std::numeric_limits<size_t>::max() - macro_chunks_bytes &&
          (tasks_bytes + macro_chunks_bytes) <= std::numeric_limits<size_t>::max() - splits_bytes &&
          (tasks_bytes + macro_chunks_bytes + splits_bytes) <= std::numeric_limits<size_t>::max() - entries_bytes &&
          (tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes) <= std::numeric_limits<size_t>::max() - mm_tasks_bytes &&
          (tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes + mm_tasks_bytes) <= std::numeric_limits<size_t>::max() - mm_splits_bytes &&
          (tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes + mm_tasks_bytes + mm_splits_bytes) <=
              std::numeric_limits<size_t>::max() - direct_tasks_bytes,
      "Total plan descriptor byte size overflow");
  SYMM_HOST_ASSERT(
      (tasks_bytes % 16 == 0) && (macro_chunks_bytes % 16 == 0) && (splits_bytes % 16 == 0) && (entries_bytes % 16 == 0) && (mm_tasks_bytes % 16 == 0) &&
          (mm_splits_bytes % 16 == 0) && (direct_tasks_bytes % 16 == 0),
      "Packed plan descriptor sections must be 16-byte aligned");

  const size_t total_bytes = tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes + mm_tasks_bytes + mm_splits_bytes + direct_tasks_bytes;
  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  c10::cuda::CUDAStreamGuard stream_guard(comm_stream);

  const auto dev_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, dev_id);
  if (total_bytes == 0) {
    return PreStagedDescriptors(
        at::empty({0}, dev_opts),
        nullptr,
        buffer_instance_id_,
        plan.plan_id,
        dev_id,
        plan.kind,
        tasks_bytes,
        macro_chunks_bytes,
        splits_bytes,
        entries_bytes,
        mm_tasks_bytes,
        mm_splits_bytes,
        direct_tasks_bytes);
  }

  const auto host_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCPU).pinned_memory(true);
  at::Tensor host_pinned = at::empty({static_cast<int64_t>(total_bytes)}, host_opts);
  auto* dst_host = static_cast<uint8_t*>(host_pinned.data_ptr());

  size_t cursor = 0;
  if (tasks_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.chunk_tasks.data(), tasks_bytes);
    cursor += tasks_bytes;
  }
  if (macro_chunks_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.send_macro_chunks.data(), macro_chunks_bytes);
    cursor += macro_chunks_bytes;
  }
  if (splits_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.reduce_splits.data(), splits_bytes);
    cursor += splits_bytes;
  }
  if (entries_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.reduce_src_entries.data(), entries_bytes);
    cursor += entries_bytes;
  }
  if (mm_tasks_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.mm_chunk_tasks.data(), mm_tasks_bytes);
    cursor += mm_tasks_bytes;
  }
  if (mm_splits_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.mm_reduce_splits.data(), mm_splits_bytes);
    cursor += mm_splits_bytes;
  }
  if (direct_tasks_bytes > 0) {
    std::memcpy(dst_host + cursor, plan.direct_chunk_tasks.data(), direct_tasks_bytes);
    cursor += direct_tasks_bytes;
  }

  at::Tensor dev_buf = at::empty({static_cast<int64_t>(total_bytes)}, dev_opts);
  SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(dev_buf.data_ptr()) % kDataUnitBytes == 0, "Uploaded plan descriptor tensor must be 16-byte aligned");
  dev_buf.copy_(host_pinned, /*non_blocking=*/true);
  auto upload_done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  upload_done_ev->record(comm_stream.stream());
  return PreStagedDescriptors(
      std::move(dev_buf),
      std::move(upload_done_ev),
      buffer_instance_id_,
      plan.plan_id,
      dev_id,
      plan.kind,
      tasks_bytes,
      macro_chunks_bytes,
      splits_bytes,
      entries_bytes,
      mm_tasks_bytes,
      mm_splits_bytes,
      direct_tasks_bytes);
}

size_t SymmBuffer::acquire_pinned_staging(size_t nbytes) {
  SYMM_HOST_ASSERT(nbytes > 0, "acquire_pinned_staging requires nbytes > 0");

  std::optional<size_t> first_idle_idx;
  for (size_t i = 0; i < pinned_staging_pool_.size(); ++i) {
    auto& entry = pinned_staging_pool_[i];
    if (!entry.h2d_done_event.is_recorded() || entry.h2d_done_event.query()) {
      if (entry.capacity_bytes >= nbytes) {
        return i;
      }
      if (!first_idle_idx.has_value()) {
        first_idle_idx = i;
      }
    }
  }

  if (first_idle_idx.has_value()) {
    auto& entry = pinned_staging_pool_[*first_idle_idx];
    const size_t doubled = entry.capacity_bytes <= (std::numeric_limits<size_t>::max() / 2) ? entry.capacity_bytes * 2 : std::numeric_limits<size_t>::max();
    const size_t new_cap = std::max(doubled, align_up(nbytes, kSlotAlignBytes));
    void* raw_pinned = nullptr;
    CUDA_RUNTIME_CHECK(cudaHostAlloc(&raw_pinned, new_cap, cudaHostAllocDefault));
    auto pinned_guard = std::unique_ptr<void, void (*)(void*)>(raw_pinned, [](void* p) {
      if (p != nullptr) {
        (void)cudaFreeHost(p);
      }
    });
    if (entry.pinned_ptr != nullptr) {
      CUDA_RUNTIME_CHECK(cudaFreeHost(entry.pinned_ptr));
    }
    entry.pinned_ptr = pinned_guard.release();
    entry.capacity_bytes = new_cap;
    return *first_idle_idx;
  }

  // All existing pinned staging buffers have an H2D DMA in flight; reserve vector
  // capacity up front so push_back is noexcept and cannot leak fresh.pinned_ptr.
  pinned_staging_pool_.reserve(pinned_staging_pool_.size() + 1);
  const size_t new_cap = align_up(nbytes, kSlotAlignBytes);
  PinnedStagingBuffer fresh{};
  fresh.h2d_done_event = ctx_->acquire_event();
  try {
    CUDA_RUNTIME_CHECK(cudaHostAlloc(&fresh.pinned_ptr, new_cap, cudaHostAllocDefault));
  } catch (...) {
    fresh.h2d_done_event.release();
    throw;
  }
  fresh.capacity_bytes = new_cap;
  pinned_staging_pool_.push_back(std::move(fresh));
  return pinned_staging_pool_.size() - 1;
}

void SymmBuffer::reserve_descriptor_staging(int slot_idx, size_t nbytes, cudaStream_t stream) {
  if (nbytes == 0) {
    return;
  }
  const size_t idx = static_cast<size_t>(slot_idx);
  auto& staging = slot_staging_[idx];
  if (nbytes <= staging.capacity_bytes) {
    return;
  }
  // Cold geometric capacity growth for the uncached C++ fallback (bypassed completely when
  // SymmGrpCollBuffer caches pre_staged_descriptors): raw cudaFree of the superseded slot
  // buffer requires draining prior comm_stream / reduce_stream readers at most O(log N) times.
  if (staging.dev_ptr != nullptr) {
    if (!release_event_[idx].query()) {
      release_event_[idx].synchronize();
    }
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream));
  }
  const size_t doubled = staging.capacity_bytes <= (std::numeric_limits<size_t>::max() / 2) ? staging.capacity_bytes * 2 : std::numeric_limits<size_t>::max();
  const size_t new_cap = std::max(doubled, align_up(nbytes, kSlotAlignBytes));

  void* raw_dev = nullptr;
  CUDA_RUNTIME_CHECK(cudaMalloc(&raw_dev, new_cap));
  auto dev_guard = std::unique_ptr<void, void (*)(void*)>(raw_dev, [](void* p) {
    if (p != nullptr) {
      (void)cudaFree(p);
    }
  });
  if (staging.dev_ptr != nullptr) {
    CUDA_RUNTIME_CHECK(cudaFree(staging.dev_ptr));
  }
  staging.dev_ptr = dev_guard.release();
  staging.capacity_bytes = new_cap;
}

void* SymmBuffer::stage_descriptors(int slot_idx, size_t pinned_idx, const void* host_src, size_t nbytes, cudaStream_t stream) {
  if (nbytes == 0) {
    return nullptr;
  }
  SYMM_HOST_ASSERT(host_src != nullptr, "stage_descriptors requires non-null host_src when nbytes > 0");
  auto& staging = slot_staging_[static_cast<size_t>(slot_idx)];
  auto& pinned_entry = pinned_staging_pool_[pinned_idx];
  SYMM_HOST_ASSERT(nbytes <= staging.capacity_bytes && nbytes <= pinned_entry.capacity_bytes, "Descriptor staging capacity insufficient");

  std::memcpy(pinned_entry.pinned_ptr, host_src, nbytes);
  CUDA_RUNTIME_CHECK(cudaMemcpyAsync(staging.dev_ptr, pinned_entry.pinned_ptr, nbytes, cudaMemcpyHostToDevice, stream));
  pinned_entry.h2d_done_event.record(stream);
  return staging.dev_ptr;
}

SymmBuffer::StagedReduceDescriptors SymmBuffer::stage_reduce_descriptors(
    int slot_idx,
    size_t pinned_idx,
    const ChunkTask* host_tasks,
    size_t tasks_bytes,
    const SendMacroChunkDesc* host_macro_chunks,
    size_t macro_chunks_bytes,
    const ReduceSplitDesc* host_splits,
    size_t splits_bytes,
    const ReduceSrcEntry* host_entries,
    size_t entries_bytes,
    cudaStream_t stream) {
  SYMM_HOST_ASSERT(
      (tasks_bytes % 16 == 0) && (macro_chunks_bytes % 16 == 0) && (splits_bytes % 16 == 0) && (entries_bytes % 16 == 0),
      "Packed reduce descriptor sections must all be 16-byte aligned");
  const size_t total_bytes = tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes;
  if (total_bytes == 0) {
    return {};
  }

  auto& staging = slot_staging_[static_cast<size_t>(slot_idx)];
  auto& pinned_entry = pinned_staging_pool_[pinned_idx];
  SYMM_HOST_ASSERT(total_bytes <= staging.capacity_bytes && total_bytes <= pinned_entry.capacity_bytes, "Reduce descriptor staging capacity insufficient");

  auto* dst_pinned = static_cast<uint8_t*>(pinned_entry.pinned_ptr);
  auto* dst_dev = static_cast<uint8_t*>(staging.dev_ptr);

  StagedReduceDescriptors out{};
  size_t cursor = 0;
  if (tasks_bytes > 0) {
    SYMM_HOST_ASSERT(host_tasks != nullptr, "host_tasks must not be null when tasks_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_tasks, tasks_bytes);
    out.d_tasks = reinterpret_cast<const ChunkTask*>(dst_dev + cursor);
    cursor += tasks_bytes;
  }
  if (macro_chunks_bytes > 0) {
    SYMM_HOST_ASSERT(host_macro_chunks != nullptr, "host_macro_chunks must not be null when macro_chunks_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_macro_chunks, macro_chunks_bytes);
    out.d_macro_chunks = reinterpret_cast<const SendMacroChunkDesc*>(dst_dev + cursor);
    cursor += macro_chunks_bytes;
  }
  if (splits_bytes > 0) {
    SYMM_HOST_ASSERT(host_splits != nullptr, "host_splits must not be null when splits_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_splits, splits_bytes);
    out.d_splits = reinterpret_cast<const ReduceSplitDesc*>(dst_dev + cursor);
    cursor += splits_bytes;
  }
  if (entries_bytes > 0) {
    SYMM_HOST_ASSERT(host_entries != nullptr, "host_entries must not be null when entries_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_entries, entries_bytes);
    out.d_entries = reinterpret_cast<const ReduceSrcEntry*>(dst_dev + cursor);
    cursor += entries_bytes;
  }

  CUDA_RUNTIME_CHECK(cudaMemcpyAsync(staging.dev_ptr, pinned_entry.pinned_ptr, total_bytes, cudaMemcpyHostToDevice, stream));
  pinned_entry.h2d_done_event.record(stream);
  return out;
}

SymmBuffer::StagedReduceDescriptors SymmBuffer::stage_multimem_descriptors(
    int slot_idx,
    size_t pinned_idx,
    const ChunkTask* host_mm_tasks,
    size_t mm_tasks_bytes,
    const MultimemReduceSplitDesc* host_mm_splits,
    size_t mm_splits_bytes,
    cudaStream_t stream) {
  SYMM_HOST_ASSERT((mm_tasks_bytes % 16 == 0) && (mm_splits_bytes % 16 == 0), "Packed multimem descriptor sections must all be 16-byte aligned");
  const size_t total_bytes = mm_tasks_bytes + mm_splits_bytes;
  if (total_bytes == 0) {
    return {};
  }

  auto& staging = slot_staging_[static_cast<size_t>(slot_idx)];
  auto& pinned_entry = pinned_staging_pool_[pinned_idx];
  SYMM_HOST_ASSERT(total_bytes <= staging.capacity_bytes && total_bytes <= pinned_entry.capacity_bytes, "Multimem descriptor staging capacity insufficient");

  auto* dst_pinned = static_cast<uint8_t*>(pinned_entry.pinned_ptr);
  auto* dst_dev = static_cast<uint8_t*>(staging.dev_ptr);

  StagedReduceDescriptors out{};
  size_t cursor = 0;
  if (mm_tasks_bytes > 0) {
    SYMM_HOST_ASSERT(host_mm_tasks != nullptr, "host_mm_tasks must not be null when mm_tasks_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_mm_tasks, mm_tasks_bytes);
    out.d_mm_tasks = reinterpret_cast<const ChunkTask*>(dst_dev + cursor);
    cursor += mm_tasks_bytes;
  }
  if (mm_splits_bytes > 0) {
    SYMM_HOST_ASSERT(host_mm_splits != nullptr, "host_mm_splits must not be null when mm_splits_bytes > 0");
    std::memcpy(dst_pinned + cursor, host_mm_splits, mm_splits_bytes);
    out.d_mm_splits = reinterpret_cast<const MultimemReduceSplitDesc*>(dst_dev + cursor);
    cursor += mm_splits_bytes;
  }

  CUDA_RUNTIME_CHECK(cudaMemcpyAsync(staging.dev_ptr, pinned_entry.pinned_ptr, total_bytes, cudaMemcpyHostToDevice, stream));
  pinned_entry.h2d_done_event.record(stream);
  return out;
}

void SymmBuffer::release_slot_on_stream(int slot_idx, uint64_t epoch_val, cudaStream_t release_stream) {
  const int ws = ctx_->group_size();
  if (ws <= 1) {
    return;
  }
  const size_t s_idx = static_cast<size_t>(slot_idx);
  release_event_[s_idx].wait_if_different_stream(release_stream);

  const int self_rank = ctx_->group_rank();
  uint64_t* rel_dsts[kMaxLsaRanks];
  size_t dst_count = 0;
  for (int r = 0; r < ws; ++r) {
    if (r == self_rank) {
      continue;
    }
    rel_dsts[dst_count++] = SymmWorkspace::released_from_ptr(ctx_->peer_workspace(r), buf_idx_, slot_idx, self_rank);
  }
  stream_write_value64_batch(reinterpret_cast<CUstream>(release_stream), rel_dsts, dst_count, epoch_val);
  release_event_[s_idx].record(release_stream);
}

void SymmBuffer::release_slot(int slot_idx, uint64_t expected_epoch, cudaStream_t release_stream) {
  check_alive();
  check_slot_idx(slot_idx);

  const size_t s_idx = static_cast<size_t>(slot_idx);
  SYMM_HOST_ASSERT(
      slot_in_use_[s_idx],
      "Invalid or duplicate release_slot on slot " + std::to_string(slot_idx) + " (buf_idx=" + std::to_string(buf_idx_) + "): slot is not currently in use");
  SYMM_HOST_ASSERT(
      slot_active_epoch_[s_idx] == expected_epoch,
      "release_slot epoch mismatch on slot " + std::to_string(slot_idx) + ": expected " + std::to_string(slot_active_epoch_[s_idx]) + ", got " +
          std::to_string(expected_epoch));

  int stream_dev = -1;
  if (release_stream == nullptr || release_stream == cudaStreamLegacy || release_stream == cudaStreamPerThread) {
    CUDA_RUNTIME_CHECK(cudaGetDevice(&stream_dev));
  } else {
    CUDA_RUNTIME_CHECK(cudaStreamGetDevice(release_stream, &stream_dev));
  }
  SYMM_HOST_ASSERT(
      stream_dev == ctx_->device_id(),
      "release_slot stream device (" + std::to_string(stream_dev) + ") does not match SymmContext device_id (" + std::to_string(ctx_->device_id()) + ")");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx_->device_id()));
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(release_stream, &capture_status));
  SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, "grpcoll_symm release_slot does not support CUDA Graph stream capture");

  // Wait for the current epoch's receive completion when release_stream differs from the
  // producing stream before publishing credit, and clear slot occupancy after stream enqueue.
  recv_ready_event_[s_idx].wait_if_different_stream(release_stream);
  release_slot_on_stream(slot_idx, expected_epoch, release_stream);
  slot_in_use_[s_idx] = false;
  ctx_->release_slot_lease(buf_idx_);
}

SymmBuffer::CastReturnTuple SymmBuffer::group_cast(
    const std::vector<at::Tensor>& inputs,
    const TransferPlan& plan,
    const std::optional<std::vector<at::Tensor>>& outputs,
    const std::optional<at::Tensor>& input_lse,
    const std::optional<at::Tensor>& output_lse,
    bool zero_copy,
    bool async_op,
    bool force_sm_send,
    std::optional<magi_attn_ext::KernelBarrier> kernel_barrier,
    int64_t debug_wait_timeout_ms,
    const std::optional<PreStagedDescriptors>& pre_staged_descriptors,
    cudaEvent_t input_ready_event) {
  // ---------------------------------------------------------------------------
  // Phase A: Stream capture check & input/output/LSE/plan validation
  // ---------------------------------------------------------------------------
  check_alive();
  const int dev_id = ctx_->device_id();
  int current_dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&current_dev));
  SYMM_HOST_ASSERT(
      current_dev == dev_id, "Current CUDA device (" + std::to_string(current_dev) + ") does not match SymmContext device_id (" + std::to_string(dev_id) + ")");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(caller_stream.stream(), &capture_status));
  SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, "grpcoll_symm group_cast does not support CUDA Graph stream capture");

  SYMM_HOST_ASSERT(plan.kind == TransferPlanKind::kCast, "SymmBuffer::group_cast requires TransferPlanKind::kCast");
  SYMM_HOST_ASSERT(plan.rank == ctx_->group_rank() && plan.world_size == ctx_->group_size(), "TransferPlan (rank, world_size) does not match SymmContext");
  SYMM_HOST_ASSERT(
      debug_wait_timeout_ms >= 0 && static_cast<uint64_t>(debug_wait_timeout_ms) <= kMaxDebugWaitTimeoutMs,
      "debug_wait_timeout_ms must be within [0, " + std::to_string(kMaxDebugWaitTimeoutMs) + "], got " + std::to_string(debug_wait_timeout_ms));

  const int num_groups = static_cast<int>(inputs.size());
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups && num_groups == plan.num_groups, "inputs group count must be in [1, 3] and match plan.num_groups");

  for (int g = 0; g < num_groups; ++g) {
    const at::Tensor& x = inputs[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(x.defined() && x.is_cuda() && x.get_device() == dev_id, "input[" + std::to_string(g) + "] must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(is_supported_cast_data_dtype(x.scalar_type()), "input[" + std::to_string(g) + "] dtype must be one of bf16, fp16, fp32, fp64");
    SYMM_HOST_ASSERT(x.is_contiguous(), "input[" + std::to_string(g) + "] must be contiguous");

    const size_t tb = compute_tensor_token_bytes(x);
    SYMM_HOST_ASSERT(tb > 0 && tb % kDataUnitBytes == 0, "input[" + std::to_string(g) + "] per-token byte size (" + std::to_string(tb) + ") must be divisible by 16");
    SYMM_HOST_ASSERT(tb == plan.input_tb[static_cast<size_t>(g)], "input[" + std::to_string(g) + "] per-token byte size does not match plan.input_tb");
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(x.data_ptr()) % kDataUnitBytes == 0, "input[" + std::to_string(g) + "] data_ptr must be 16-byte aligned");
    SYMM_HOST_ASSERT(
        static_cast<size_t>(x.size(0)) == plan.in_num_tokens,
        "input[" + std::to_string(g) + "] token count (" + std::to_string(x.size(0)) + ") does not match plan.in_num_tokens (" + std::to_string(plan.in_num_tokens) +
            ")");
  }

  SYMM_HOST_ASSERT(input_lse.has_value() == plan.has_lse, "input_lse presence must match plan.has_lse");
  if (plan.has_lse) {
    const at::Tensor& lse = *input_lse;
    SYMM_HOST_ASSERT(lse.defined() && lse.is_cuda() && lse.get_device() == dev_id, "input_lse must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(lse.dim() == 2 && lse.is_contiguous(), "input_lse must be a 2D contiguous tensor [in_tokens, num_heads]");
    SYMM_HOST_ASSERT(lse.scalar_type() == at::kFloat || lse.scalar_type() == at::kDouble, "input_lse dtype must be float32 or float64");
    const size_t lse_elem = static_cast<size_t>(lse.element_size());
    SYMM_HOST_ASSERT(lse_elem == plan.lse_elem_bytes, "input_lse element size does not match plan.lse_elem_bytes");
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(lse.data_ptr()) % lse_elem == 0, "input_lse data_ptr must be aligned to sizeof(LseT)");
    SYMM_HOST_ASSERT(
        static_cast<size_t>(lse.size(0)) == plan.in_num_tokens && static_cast<size_t>(lse.size(1)) == plan.num_heads,
        "input_lse shape must equal [plan.in_num_tokens, plan.num_heads]");
  } else {
    SYMM_HOST_ASSERT(!output_lse.has_value(), "output_lse must be None when cast_lse is disabled");
  }

  if (zero_copy) {
    SYMM_HOST_ASSERT(!outputs.has_value(), "zero_copy=True requires outputs=None");
    SYMM_HOST_ASSERT(!output_lse.has_value(), "zero_copy=True requires output_lse=None");
  } else {
    if (outputs.has_value()) {
      SYMM_HOST_ASSERT(static_cast<int>(outputs->size()) == num_groups, "outputs group count must equal inputs group count");
      for (int g = 0; g < num_groups; ++g) {
        const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
        const at::Tensor& out_g = (*outputs)[static_cast<size_t>(g)];
        SYMM_HOST_ASSERT(
            out_g.defined() && out_g.is_cuda() && out_g.get_device() == dev_id,
            "output[" + std::to_string(g) + "] must be a defined CUDA tensor on SymmContext device");
        SYMM_HOST_ASSERT(out_g.scalar_type() == in_g.scalar_type(), "output[" + std::to_string(g) + "] dtype must match input dtype");
        SYMM_HOST_ASSERT(out_g.dim() == in_g.dim() && out_g.is_contiguous(), "output[" + std::to_string(g) + "] must be contiguous with same rank as input");
        SYMM_HOST_ASSERT(out_g.sizes().slice(1) == in_g.sizes().slice(1), "output[" + std::to_string(g) + "] trailing shape must match input trailing shape");
        SYMM_HOST_ASSERT(out_g.size(0) >= static_cast<int64_t>(plan.out_num_tokens), "output[" + std::to_string(g) + "].size(0) must be >= plan.out_num_tokens");
        SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(out_g.data_ptr()) % kDataUnitBytes == 0, "output[" + std::to_string(g) + "] data_ptr must be 16-byte aligned");
      }
    }
    if (plan.has_lse && output_lse.has_value()) {
      const at::Tensor& out_lse = *output_lse;
      SYMM_HOST_ASSERT(out_lse.defined() && out_lse.is_cuda() && out_lse.get_device() == dev_id, "output_lse must be a defined CUDA tensor on SymmContext device");
      SYMM_HOST_ASSERT(out_lse.scalar_type() == input_lse->scalar_type(), "output_lse dtype must match input_lse dtype");
      SYMM_HOST_ASSERT(out_lse.dim() == 2 && out_lse.is_contiguous(), "output_lse must be a 2D contiguous tensor");
      SYMM_HOST_ASSERT(
          out_lse.size(0) >= static_cast<int64_t>(plan.out_num_tokens) && static_cast<size_t>(out_lse.size(1)) == plan.num_heads,
          "output_lse shape must be [>= plan.out_num_tokens, plan.num_heads]");
      SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(out_lse.data_ptr()) % plan.lse_elem_bytes == 0, "output_lse data_ptr must be aligned to sizeof(LseT)");
    }
  }

  if (kernel_barrier.has_value()) {
    SYMM_HOST_ASSERT(
        kernel_barrier->buffer.defined() && kernel_barrier->buffer.is_cuda() && kernel_barrier->buffer.get_device() == dev_id,
        "kernel_barrier buffer must reside on SymmContext device");
  }

  SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "chunk_tasks byte size overflow");
  const size_t full_tasks_bytes = plan.chunk_tasks.size() * sizeof(ChunkTask);
  if (pre_staged_descriptors.has_value()) {
    const PreStagedDescriptors& staged = *pre_staged_descriptors;
    SYMM_HOST_ASSERT(
        staged.buffer_instance_id() == buffer_instance_id_,
        "pre_staged_descriptors belongs to SymmBuffer instance " + std::to_string(staged.buffer_instance_id()) + ", expected " + std::to_string(buffer_instance_id_));
    SYMM_HOST_ASSERT(
        staged.plan_id() != 0 && staged.plan_id() == plan.plan_id,
        "pre_staged_descriptors plan_id (" + std::to_string(staged.plan_id()) + ") does not match TransferPlan plan_id (" + std::to_string(plan.plan_id) + ")");
    SYMM_HOST_ASSERT(staged.kind() == plan.kind && staged.device_id() == dev_id, "pre_staged_descriptors kind or device_id does not match SymmBuffer::group_cast");
    SYMM_HOST_ASSERT(
        staged.tasks_bytes() == full_tasks_bytes && staged.macro_chunks_bytes() == 0 && staged.splits_bytes() == 0 && staged.entries_bytes() == 0 &&
            staged.mm_tasks_bytes() == 0 && staged.mm_splits_bytes() == 0 && staged.direct_tasks_bytes() == 0,
        "pre_staged_descriptors section sizes do not match cast TransferPlan");
    const at::Tensor& desc = staged.buffer();
    SYMM_HOST_ASSERT(desc.defined() && desc.is_cuda() && desc.get_device() == dev_id, "pre_staged_descriptors must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(desc.dim() == 1 && desc.scalar_type() == at::kByte && desc.is_contiguous(), "pre_staged_descriptors must be a 1D contiguous uint8 tensor");
    SYMM_HOST_ASSERT(
        static_cast<size_t>(desc.numel()) == full_tasks_bytes,
        "pre_staged_descriptors byte size (" + std::to_string(desc.numel()) + ") does not match cast TransferPlan (" + std::to_string(full_tasks_bytes) + ")");
    if (full_tasks_bytes > 0) {
      SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(desc.data_ptr()) % kDataUnitBytes == 0, "pre_staged_descriptors data_ptr must be 16-byte aligned");
    }
  }

  // ---------------------------------------------------------------------------
  // Phase B: Slot selection, pre-commit stream/staging/event reservation, epoch commit
  // ---------------------------------------------------------------------------
  const uint64_t next_e = epoch_ + 1;
  const int s = static_cast<int>((next_e - 1) % static_cast<uint64_t>(num_slots_));
  const size_t s_idx = static_cast<size_t>(s);
  if (deferred_reduce_[s_idx].pending) {
    (void)flush_deferred_reduce_up_to(deferred_reduce_[s_idx].epoch, nullptr, /*prefer_wait_stream_for_target=*/false, /*from_release=*/false);
  }
  SYMM_HOST_ASSERT(
      !slot_in_use_[s_idx],
      "Symmetric buffer slot " + std::to_string(s) + " (buf_idx=" + std::to_string(buf_idx_) + ") is still held by an unreleased zero-copy result from epoch " +
          std::to_string(slot_active_epoch_[s_idx]) + "; call work.release() before reusing slot");

  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;

  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  const bool use_ce_send = plan.can_use_ce && !force_sm_send;
  const bool sync_caller_fast_path = !async_op && !use_ce_send;
  at::cuda::CUDAStream exec_cuda_stream = sync_caller_fast_path ? caller_stream : comm_stream;
  cudaStream_t raw_exec_stream = exec_cuda_stream.stream();

  size_t pinned_idx = 0;
  if (use_ce_send) {
    const size_t seg_count = plan.ce_segments.size();
    ce_dsts_.reserve(seg_count);
    ce_srcs_.reserve(seg_count);
    ce_sizes_.reserve(seg_count);
  } else if (!pre_staged_descriptors.has_value()) {
    reserve_descriptor_staging(s, full_tasks_bytes, raw_exec_stream);
    if (full_tasks_bytes > 0) {
      pinned_idx = acquire_pinned_staging(full_tasks_bytes);
    }
  }
  if (pre_staged_descriptors.has_value() && full_tasks_bytes > 0) {
    pre_staged_descriptors->ensure_ready_on_stream(raw_exec_stream);
    if (raw_exec_stream != comm_stream.stream()) {
      pre_staged_descriptors->buffer().record_stream(exec_cuda_stream);
    } else {
      pre_staged_descriptors->buffer().record_stream(comm_stream);
    }
  }

  std::vector<at::Tensor> result_outputs;
  std::optional<at::Tensor> result_output_lse;
  if (zero_copy) {
    result_outputs.reserve(static_cast<size_t>(num_groups));
    for (int g = 0; g < num_groups; ++g) {
      const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
      std::vector<int64_t> view_sizes;
      view_sizes.reserve(static_cast<size_t>(in_g.dim()));
      view_sizes.push_back(static_cast<int64_t>(plan.out_num_tokens));
      for (int64_t d = 1; d < in_g.dim(); ++d) {
        view_sizes.push_back(in_g.size(d));
      }
      void* group_ptr = local_slot_base + plan.local_cast_layout.group_offset[g];
      const auto opts = torch::TensorOptions().dtype(in_g.scalar_type()).device(torch::kCUDA, dev_id);
      result_outputs.push_back(torch::from_blob(group_ptr, view_sizes, opts));
    }

    if (plan.has_lse) {
      void* lse_ptr = local_slot_base + plan.local_cast_layout.lse_offset;
      const auto lse_opts = torch::TensorOptions().dtype(input_lse->scalar_type()).device(torch::kCUDA, dev_id);
      result_output_lse = torch::from_blob(lse_ptr, {static_cast<int64_t>(plan.out_num_tokens), static_cast<int64_t>(plan.num_heads)}, lse_opts);
    }
  } else {
    if (outputs.has_value()) {
      result_outputs = *outputs;
    } else {
      result_outputs.reserve(static_cast<size_t>(num_groups));
      for (int g = 0; g < num_groups; ++g) {
        const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
        std::vector<int64_t> out_sizes;
        out_sizes.reserve(static_cast<size_t>(in_g.dim()));
        out_sizes.push_back(static_cast<int64_t>(plan.out_num_tokens));
        for (int64_t d = 1; d < in_g.dim(); ++d) {
          out_sizes.push_back(in_g.size(d));
        }
        at::Tensor allocated = at::empty(out_sizes, in_g.options());
        SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(allocated.data_ptr()) % kDataUnitBytes == 0, "Internally allocated output tensor is not 16-byte aligned");
        result_outputs.push_back(std::move(allocated));
      }
    }
    if (plan.has_lse) {
      if (output_lse.has_value()) {
        result_output_lse = *output_lse;
      } else {
        result_output_lse = at::empty({static_cast<int64_t>(plan.out_num_tokens), static_cast<int64_t>(plan.num_heads)}, input_lse->options());
      }
    }
  }

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const bool prev_used_multimem = slot_prev_used_multimem_[s_idx];
  const uint64_t e = ++epoch_;
  slot_prev_used_multimem_[s_idx] = false;
  slot_prev_used_direct_symm_out_[s_idx] = false;

  // ---------------------------------------------------------------------------
  // Phase C: Input stream fence & CUDACachingAllocator record_stream lifetimes
  // ---------------------------------------------------------------------------
  if (caller_stream.stream() != raw_exec_stream) {
    if (input_ready_event != nullptr) {
      CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
    }
    // Non-zero-copy destination tensors come from caller_stream's CUDACachingAllocator pool
    // (or caller-provided buffers on caller_stream) and require fencing caller_stream before
    // cast_recv_copy writes into result_outputs / result_output_lse.
    if (input_ready_event == nullptr || !zero_copy) {
      slot_ev_in_[s_idx].record(caller_stream.stream());
      slot_ev_in_[s_idx].wait(raw_exec_stream);
    }

    for (const at::Tensor& in_g : inputs) {
      in_g.record_stream(exec_cuda_stream);
    }
    if (plan.has_lse) {
      input_lse->record_stream(exec_cuda_stream);
    }
    if (kernel_barrier.has_value()) {
      kernel_barrier->buffer.record_stream(exec_cuda_stream);
    }
    if (!zero_copy) {
      for (const at::Tensor& out_g : result_outputs) {
        out_g.record_stream(exec_cuda_stream);
      }
      if (result_output_lse.has_value()) {
        result_output_lse->record_stream(exec_cuda_stream);
      }
    }
  } else if (input_ready_event != nullptr) {
    CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
  }

  SymmWorkspace* local_ws = ctx_->local_workspace();
  uint8_t remote_notify_mask = 0u;
  for (int dst_r : plan.remote_notify_ranks) {
    remote_notify_mask |= static_cast<uint8_t>(1u << dst_r);
  }
  uint8_t all_remote_peers_mask = 0u;
  for (int r = 0; r < plan.world_size; ++r) {
    if (r != plan.rank) {
      all_remote_peers_mask |= static_cast<uint8_t>(1u << r);
    }
  }
  // When the prior epoch on this slot executed NVSwitch multimem.ld_reduce, every remote
  // multimem owner read all world_size ranks' slot memory, so any subsequent reuse of this
  // slot must wait for all remote peers to finish their prior epoch before overwriting it.
  const uint8_t cast_phase_d_wait_mask = prev_used_multimem ? all_remote_peers_mask : remote_notify_mask;

  // ---------------------------------------------------------------------------
  // Phase D: Slot credit wait (prev_e = e - num_slots when e > num_slots)
  // ---------------------------------------------------------------------------
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  const bool fuse_cast_phases_in_kernel = !use_ce_send;
  if (e > num_slots_u64) {
    const uint64_t prev_e = e - num_slots_u64;
    slot_ev_sent_[s_idx].wait_if_different_stream(raw_exec_stream);
    release_event_[s_idx].wait_if_different_stream(raw_exec_stream);
    if (!fuse_cast_phases_in_kernel && cast_phase_d_wait_mask != 0u) {
      uint64_t* rel_addrs[kMaxLsaRanks];
      const uint64_t* rel_addrs_const[kMaxLsaRanks];
      int rel_peers[kMaxLsaRanks];
      size_t rel_count = 0;
      for (int r = 0; r < plan.world_size; ++r) {
        if ((cast_phase_d_wait_mask & static_cast<uint8_t>(1u << r)) == 0u) {
          continue;
        }
        rel_addrs[rel_count] = local_ws->released_from_ptr(buf_idx_, s, r);
        rel_addrs_const[rel_count] = rel_addrs[rel_count];
        rel_peers[rel_count] = r;
        ++rel_count;
      }
      if (debug_wait_timeout_ms > 0) {
        launch_debug_wait(
            raw_exec_stream,
            rel_addrs_const,
            rel_peers,
            static_cast<int>(rel_count),
            plan.rank,
            buf_idx_,
            s,
            "cast_phase_d_released_from",
            prev_e,
            static_cast<uint64_t>(debug_wait_timeout_ms));
      }
      stream_wait_value64_batch(reinterpret_cast<CUstream>(raw_exec_stream), rel_addrs, rel_count, prev_e);
    }
  }

  // ---------------------------------------------------------------------------
  // Phase E: Send payload + publish data_ready_epoch = e
  // ---------------------------------------------------------------------------
  LsaPeerAddrs slot_peer_addrs{};
  for (int r = 0; r < plan.world_size; ++r) {
    slot_peer_addrs.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_data_ptr(buf_idx_, r)) + slot_byte_base;
  }
  const LsaPeerAddrs& peer_ws_addrs = peer_ws_addrs_;

  if (use_ce_send) {
    if (kernel_barrier.has_value()) {
      c10::cuda::CUDAStreamGuard stream_guard(exec_cuda_stream);
      magi_attn_ext::produce(kernel_barrier);
    }

    if (!plan.ce_segments.empty()) {
      const size_t seg_count = plan.ce_segments.size();
      ce_dsts_.resize(seg_count);
      ce_srcs_.resize(seg_count);
      ce_sizes_.resize(seg_count);

      for (size_t i = 0; i < seg_count; ++i) {
        const CeSegment& seg = plan.ce_segments[i];
        const uint8_t* src_base =
            (seg.group_idx < kMaxDataGroups) ? static_cast<const uint8_t*>(inputs[seg.group_idx].data_ptr()) : static_cast<const uint8_t*>(input_lse->data_ptr());
        ce_srcs_[i] = src_base + seg.src_byte_off;
        ce_dsts_[i] = reinterpret_cast<void*>(slot_peer_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off);
        ce_sizes_[i] = static_cast<size_t>(seg.nbytes);
      }
      copy_engine_push(raw_exec_stream, ce_dsts_.data(), ce_srcs_.data(), ce_sizes_.data(), seg_count);
    }

    if (!plan.remote_notify_ranks.empty()) {
      uint64_t* local_epoch_staging = local_ws->epoch_staging_ptr(buf_idx_, s);
      stream_write_value64(reinterpret_cast<CUstream>(raw_exec_stream), local_epoch_staging, e);

      void* sig_dsts[kMaxLsaRanks];
      const void* sig_srcs[kMaxLsaRanks];
      size_t sig_sizes[kMaxLsaRanks];
      size_t notify_count = 0;
      for (int dst_step = 0; dst_step < plan.world_size - 1; ++dst_step) {
        const int dst_r = (plan.rank + 1 + dst_step) % plan.world_size;
        if ((remote_notify_mask & static_cast<uint8_t>(1u << dst_r)) == 0u) {
          continue;
        }
        sig_dsts[notify_count] = SymmWorkspace::data_ready_epoch_ptr(ctx_->peer_workspace(dst_r), buf_idx_, s, plan.rank);
        sig_srcs[notify_count] = local_epoch_staging;
        sig_sizes[notify_count] = sizeof(uint64_t);
        ++notify_count;
      }
      copy_engine_push(raw_exec_stream, sig_dsts, sig_srcs, sig_sizes, notify_count);
    }
  } else {
    const ChunkTask* d_tasks = nullptr;
    if (pre_staged_descriptors.has_value()) {
      d_tasks = full_tasks_bytes > 0 ? reinterpret_cast<const ChunkTask*>(pre_staged_descriptors->buffer().data_ptr()) : nullptr;
    } else {
      d_tasks = static_cast<const ChunkTask*>(stage_descriptors(s, pinned_idx, plan.chunk_tasks.data(), full_tasks_bytes, raw_exec_stream));
    }

    std::array<const void*, kMaxDataGroups> input_ptrs = {nullptr, nullptr, nullptr};
    for (int g = 0; g < num_groups; ++g) {
      input_ptrs[static_cast<size_t>(g)] = inputs[static_cast<size_t>(g)].data_ptr();
    }
    const void* input_lse_ptr = plan.has_lse ? input_lse->data_ptr() : nullptr;
    int* kb_d_val = kernel_barrier.has_value() ? kernel_barrier->view().d_val : nullptr;

    uint8_t remote_wait_mask = 0u;
    for (int src_r : plan.remote_wait_ranks) {
      remote_wait_mask |= static_cast<uint8_t>(1u << src_r);
    }

    SendControlArgs ctrl{};
    ctrl.local_ws = local_ws;
    ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, s);
    ctrl.macro_chunk_cta_count = nullptr;
    ctrl.kernel_barrier_d_val = kb_d_val;
    ctrl.epoch = e;
    ctrl.prev_epoch = (e > num_slots_u64) ? (e - num_slots_u64) : 0ULL;
    ctrl.timeout_ms = static_cast<uint64_t>(debug_wait_timeout_ms);
    ctrl.buf_idx = buf_idx_;
    ctrl.slot_idx = s;
    ctrl.self_rank = plan.rank;
    ctrl.remote_notify_mask = remote_notify_mask;
    ctrl.wait_release_mask = (e > num_slots_u64) ? cast_phase_d_wait_mask : 0u;
    ctrl.remote_wait_mask = remote_wait_mask;
    ctrl.is_reduce_phase = 0u;

    const int send_max_ctas = async_op ? kDefaultCastSendMaxCtas : select_sync_cast_send_max_ctas(plan, device_num_sms_);
    launch_cast_tma_send(
        raw_exec_stream,
        d_tasks,
        plan.chunk_tasks.size(),
        nullptr,
        0,
        input_ptrs,
        input_lse_ptr,
        slot_peer_addrs,
        peer_ws_addrs,
        ctrl,
        /*macro_chunk_notify=*/false,
        send_max_ctas);
  }
  slot_ev_sent_[s_idx].record(raw_exec_stream);

  // ---------------------------------------------------------------------------
  // Phase F: Receive wait on local data_ready_epoch >= e + BARRIER(SYS)
  // ---------------------------------------------------------------------------
  if (!fuse_cast_phases_in_kernel && !plan.remote_wait_ranks.empty()) {
    uint64_t* wait_addrs[kMaxLsaRanks];
    const uint64_t* wait_addrs_const[kMaxLsaRanks];
    int wait_peers[kMaxLsaRanks];
    const size_t wait_count = plan.remote_wait_ranks.size();
    for (size_t i = 0; i < wait_count; ++i) {
      const int src_r = plan.remote_wait_ranks[i];
      wait_addrs[i] = local_ws->data_ready_epoch_ptr(buf_idx_, s, src_r);
      wait_addrs_const[i] = wait_addrs[i];
      wait_peers[i] = src_r;
    }
    if (debug_wait_timeout_ms > 0) {
      launch_debug_wait(
          raw_exec_stream,
          wait_addrs_const,
          wait_peers,
          static_cast<int>(wait_count),
          plan.rank,
          buf_idx_,
          s,
          "cast_phase_f_data_ready",
          e,
          static_cast<uint64_t>(debug_wait_timeout_ms));
    }
    stream_wait_value64_batch(reinterpret_cast<CUstream>(raw_exec_stream), wait_addrs, wait_count, e);
  }

  // ---------------------------------------------------------------------------
  // Phase G & H: Commit zero-copy lease OR copy out & release slot
  // ---------------------------------------------------------------------------
  if (zero_copy) {
    recv_ready_event_[s_idx].record(raw_exec_stream);
    ctx_->acquire_slot_lease(buf_idx_);
    slot_in_use_[s_idx] = true;
    slot_active_epoch_[s_idx] = e;
  } else {
    for (int g = 0; g < num_groups; ++g) {
      const size_t copy_bytes = plan.local_cast_layout.group_bytes[g];
      if (copy_bytes > 0) {
        const void* src_g = local_slot_base + plan.local_cast_layout.group_offset[g];
        CUDA_RUNTIME_CHECK(cudaMemcpyAsync(result_outputs[static_cast<size_t>(g)].data_ptr(), src_g, copy_bytes, cudaMemcpyDeviceToDevice, raw_exec_stream));
      }
    }
    if (plan.has_lse && plan.local_cast_layout.lse_bytes > 0) {
      const void* src_lse = local_slot_base + plan.local_cast_layout.lse_offset;
      CUDA_RUNTIME_CHECK(cudaMemcpyAsync(result_output_lse->data_ptr(), src_lse, plan.local_cast_layout.lse_bytes, cudaMemcpyDeviceToDevice, raw_exec_stream));
    }

    release_slot_on_stream(s, e, raw_exec_stream);
  }

  // ---------------------------------------------------------------------------
  // Phase I: Record completion event on execution stream
  // ---------------------------------------------------------------------------
  done_ev->record(raw_exec_stream);
  if (!async_op && caller_stream.stream() != raw_exec_stream) {
    done_ev->wait(caller_stream.stream());
  }

  return std::make_tuple(std::move(result_outputs), std::move(result_output_lse), s, e, std::move(done_ev));
}

SymmBuffer::ReduceReturnTuple SymmBuffer::group_reduce(
    const std::vector<at::Tensor>& inputs,
    const TransferPlan& plan,
    const std::optional<std::vector<at::Tensor>>& outputs,
    const std::string& reduce_op,
    bool acc_reduce,
    std::optional<at::ScalarType> comm_dtype,
    const std::optional<at::Tensor>& input_lse,
    const std::optional<at::Tensor>& output_lse,
    bool async_op,
    bool force_sm_send,
    std::optional<magi_attn_ext::KernelBarrier> kernel_barrier,
    int64_t debug_wait_timeout_ms,
    const std::optional<PreStagedDescriptors>& pre_staged_descriptors,
    bool defer_epilogue,
    bool deterministic) {
  // ---------------------------------------------------------------------------
  // Phase A: Stream capture check & input/output/LSE/comm_dtype/plan validation
  // ---------------------------------------------------------------------------
  check_alive();
  SYMM_HOST_ASSERT(!defer_epilogue || async_op, "SymmBuffer::group_reduce with defer_epilogue=true requires async_op=true");
  const int dev_id = ctx_->device_id();
  int current_dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&current_dev));
  SYMM_HOST_ASSERT(
      current_dev == dev_id, "Current CUDA device (" + std::to_string(current_dev) + ") does not match SymmContext device_id (" + std::to_string(dev_id) + ")");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(caller_stream.stream(), &capture_status));
  SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, "grpcoll_symm group_reduce does not support CUDA Graph stream capture");

  SYMM_HOST_ASSERT(plan.kind == TransferPlanKind::kReduce, "SymmBuffer::group_reduce requires TransferPlanKind::kReduce");
  SYMM_HOST_ASSERT(plan.rank == ctx_->group_rank() && plan.world_size == ctx_->group_size(), "TransferPlan (rank, world_size) does not match SymmContext");
  SYMM_HOST_ASSERT(
      debug_wait_timeout_ms >= 0 && static_cast<uint64_t>(debug_wait_timeout_ms) <= kMaxDebugWaitTimeoutMs,
      "debug_wait_timeout_ms must be within [0, " + std::to_string(kMaxDebugWaitTimeoutMs) + "], got " + std::to_string(debug_wait_timeout_ms));

  const SymmReduceOp symm_op = parse_symm_reduce_op(reduce_op);
  const bool is_lse = (symm_op == SymmReduceOp::kLse);
  SYMM_HOST_ASSERT(plan.has_lse == is_lse, "TransferPlan has_lse must match (reduce_op == 'lse')");

  const int num_groups = static_cast<int>(inputs.size());
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups && num_groups == plan.num_groups, "inputs group count must be in [1, 3] and match plan.num_groups");

  const at::Tensor& in0 = inputs[0];
  SYMM_HOST_ASSERT(in0.defined() && in0.is_cuda() && in0.get_device() == dev_id, "input[0] must be a defined CUDA tensor on SymmContext device");
  const at::ScalarType in_sc = in0.scalar_type();
  SYMM_HOST_ASSERT(is_supported_cast_data_dtype(in_sc), "input dtype must be one of bf16, fp16, fp32, fp64");

  std::array<size_t, kMaxDataGroups> elems_per_token = {0, 0, 0};
  for (int g = 0; g < num_groups; ++g) {
    const at::Tensor& x = inputs[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(x.defined() && x.is_cuda() && x.get_device() == dev_id, "input[" + std::to_string(g) + "] must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(x.scalar_type() == in_sc, "group_reduce requires identical dtype across all input groups");
    if (is_lse) {
      SYMM_HOST_ASSERT(x.sizes() == in0.sizes(), "group_reduce with reduce_op='lse' requires identical shape across all input groups");
    } else {
      SYMM_HOST_ASSERT(x.size(0) == in0.size(0), "group_reduce requires identical token dimension size(0) across all input groups");
    }
    SYMM_HOST_ASSERT(x.is_contiguous(), "input[" + std::to_string(g) + "] must be contiguous");

    const size_t tb = compute_tensor_token_bytes(x);
    SYMM_HOST_ASSERT(tb > 0 && tb % kDataUnitBytes == 0, "input[" + std::to_string(g) + "] per-token byte size (" + std::to_string(tb) + ") must be divisible by 16");
    SYMM_HOST_ASSERT(tb == plan.input_tb[static_cast<size_t>(g)], "input[" + std::to_string(g) + "] per-token byte size does not match plan.input_tb");
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(x.data_ptr()) % kDataUnitBytes == 0, "input[" + std::to_string(g) + "] data_ptr must be 16-byte aligned");
    SYMM_HOST_ASSERT(
        x.size(0) >= static_cast<int64_t>(plan.in_num_tokens),
        "input[" + std::to_string(g) + "].size(0) (" + std::to_string(x.size(0)) + ") must be >= plan.in_num_tokens (" + std::to_string(plan.in_num_tokens) + ")");
    elems_per_token[static_cast<size_t>(g)] = tb / static_cast<size_t>(x.element_size());
  }

  size_t head_dim = 0;
  if (is_lse) {
    SYMM_HOST_ASSERT(in0.dim() == 3, "reduce_op='lse' requires 3D data tensors [tokens, num_heads, head_dim]");
    SYMM_HOST_ASSERT(in0.size(1) >= 1 && static_cast<size_t>(in0.size(1)) == plan.num_heads, "reduce_op='lse' requires input.size(1) == plan.num_heads");
    SYMM_HOST_ASSERT(in0.size(2) >= 1, "reduce_op='lse' requires head_dim >= 1");
    head_dim = static_cast<size_t>(in0.size(2));
  }

  const at::ScalarType eff_comm_sc = comm_dtype.value_or(in_sc);
  SYMM_HOST_ASSERT(is_supported_cast_data_dtype(eff_comm_sc), "comm_dtype must be one of bf16, fp16, fp32, fp64");
  const size_t comm_elem_bytes = static_cast<size_t>(c10::elementSize(eff_comm_sc));
  for (int g = 0; g < num_groups; ++g) {
    const size_t elems_g = elems_per_token[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(elems_g <= std::numeric_limits<size_t>::max() / comm_elem_bytes, "comm_tb byte size overflow");
    const size_t computed_comm_tb_g = elems_g * comm_elem_bytes;
    SYMM_HOST_ASSERT(
        computed_comm_tb_g > 0 && computed_comm_tb_g % kDataUnitBytes == 0,
        "comm_tb[" + std::to_string(g) + "] (" + std::to_string(computed_comm_tb_g) + ") must be > 0 and divisible by 16");
    SYMM_HOST_ASSERT(computed_comm_tb_g == plan.comm_tb[static_cast<size_t>(g)], "comm_tb[" + std::to_string(g) + "] does not match plan.comm_tb");
  }
  if (eff_comm_sc != in_sc) {
    SYMM_HOST_ASSERT(!plan.can_use_ce && plan.requires_dtype_cast, "TransferPlan must be compiled with requires_dtype_cast=true when comm_dtype != input_dtype");
  }

  if (acc_reduce) {
    SYMM_HOST_ASSERT(outputs.has_value(), "acc_reduce=True requires outputs to be provided");
    if (is_lse) {
      SYMM_HOST_ASSERT(output_lse.has_value(), "acc_reduce=True with reduce_op='lse' requires output_lse to be provided");
    }
  }

  at::ScalarType eff_out_sc = in_sc;
  if (outputs.has_value()) {
    SYMM_HOST_ASSERT(static_cast<int>(outputs->size()) == num_groups, "outputs group count must equal inputs group count");
    eff_out_sc = (*outputs)[0].scalar_type();
    SYMM_HOST_ASSERT(is_supported_cast_data_dtype(eff_out_sc), "output dtype must be one of bf16, fp16, fp32, fp64");
    const int64_t out0_tokens = (*outputs)[0].size(0);
    for (int g = 0; g < num_groups; ++g) {
      const at::Tensor& out_g = (*outputs)[static_cast<size_t>(g)];
      const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
      SYMM_HOST_ASSERT(
          out_g.defined() && out_g.is_cuda() && out_g.get_device() == dev_id, "output[" + std::to_string(g) + "] must be a defined CUDA tensor on SymmContext device");
      SYMM_HOST_ASSERT(out_g.scalar_type() == eff_out_sc, "group_reduce requires identical dtype across all output groups");
      SYMM_HOST_ASSERT(out_g.dim() == in_g.dim() && out_g.is_contiguous(), "output[" + std::to_string(g) + "] must be contiguous with same rank as input");
      SYMM_HOST_ASSERT(out_g.sizes().slice(1) == in_g.sizes().slice(1), "output[" + std::to_string(g) + "] trailing shape must match input trailing shape");
      SYMM_HOST_ASSERT(out_g.size(0) == out0_tokens, "group_reduce requires identical token count across all output groups");
      SYMM_HOST_ASSERT(
          out_g.size(0) >= static_cast<int64_t>(plan.out_num_tokens),
          "output[" + std::to_string(g) + "].size(0) (" + std::to_string(out_g.size(0)) + ") must be >= plan.out_num_tokens (" + std::to_string(plan.out_num_tokens) +
              ")");
      SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(out_g.data_ptr()) % kDataUnitBytes == 0, "output[" + std::to_string(g) + "] data_ptr must be 16-byte aligned");
    }
  }

  std::array<size_t, kMaxDataGroups> computed_out_tb = {0, 0, 0};
  const size_t out_elem_bytes = static_cast<size_t>(c10::elementSize(eff_out_sc));
  for (int g = 0; g < num_groups; ++g) {
    const size_t elems_g = elems_per_token[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(elems_g <= std::numeric_limits<size_t>::max() / out_elem_bytes, "output_tb byte size overflow");
    const size_t computed_out_tb_g = elems_g * out_elem_bytes;
    SYMM_HOST_ASSERT(
        computed_out_tb_g > 0 && computed_out_tb_g % kDataUnitBytes == 0,
        "output_tb[" + std::to_string(g) + "] (" + std::to_string(computed_out_tb_g) + ") must be > 0 and divisible by 16");
    SYMM_HOST_ASSERT(computed_out_tb_g == plan.output_tb[static_cast<size_t>(g)], "output_tb[" + std::to_string(g) + "] does not match plan.output_tb");
    computed_out_tb[static_cast<size_t>(g)] = computed_out_tb_g;
  }

  SymmDType lse_symm_dtype = SymmDType::kFloat32;
  if (is_lse) {
    SYMM_HOST_ASSERT(input_lse.has_value(), "reduce_op='lse' requires input_lse");
    const at::Tensor& in_lse = *input_lse;
    SYMM_HOST_ASSERT(in_lse.defined() && in_lse.is_cuda() && in_lse.get_device() == dev_id, "input_lse must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(in_lse.dim() == 2 && in_lse.is_contiguous(), "input_lse must be a 2D contiguous tensor [tokens, num_heads]");
    SYMM_HOST_ASSERT(in_lse.scalar_type() == at::kFloat || in_lse.scalar_type() == at::kDouble, "input_lse dtype must be float32 or float64");
    const size_t lse_elem = static_cast<size_t>(in_lse.element_size());
    SYMM_HOST_ASSERT(lse_elem == plan.lse_elem_bytes, "input_lse element size does not match plan.lse_elem_bytes");
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(in_lse.data_ptr()) % lse_elem == 0, "input_lse data_ptr must be aligned to sizeof(LseT)");
    SYMM_HOST_ASSERT(
        in_lse.size(0) >= static_cast<int64_t>(plan.in_num_tokens) && static_cast<size_t>(in_lse.size(1)) == plan.num_heads,
        "input_lse shape must satisfy [>= plan.in_num_tokens, plan.num_heads]");
    lse_symm_dtype = to_symm_dtype(in_lse.scalar_type());

    if (output_lse.has_value()) {
      const at::Tensor& out_lse = *output_lse;
      SYMM_HOST_ASSERT(out_lse.defined() && out_lse.is_cuda() && out_lse.get_device() == dev_id, "output_lse must be a defined CUDA tensor on SymmContext device");
      SYMM_HOST_ASSERT(out_lse.scalar_type() == in_lse.scalar_type(), "output_lse dtype must match input_lse dtype");
      SYMM_HOST_ASSERT(out_lse.dim() == 2 && out_lse.is_contiguous(), "output_lse must be a 2D contiguous tensor");
      SYMM_HOST_ASSERT(
          out_lse.size(0) >= static_cast<int64_t>(plan.out_num_tokens) && static_cast<size_t>(out_lse.size(1)) == plan.num_heads,
          "output_lse shape must satisfy [>= plan.out_num_tokens, plan.num_heads]");
      SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(out_lse.data_ptr()) % plan.lse_elem_bytes == 0, "output_lse data_ptr must be aligned to sizeof(LseT)");
    }
  } else {
    SYMM_HOST_ASSERT(!input_lse.has_value() && !output_lse.has_value(), "input_lse and output_lse must be None when reduce_op != 'lse'");
  }

  if (kernel_barrier.has_value()) {
    SYMM_HOST_ASSERT(
        kernel_barrier->buffer.defined() && kernel_barrier->buffer.is_cuda() && kernel_barrier->buffer.get_device() == dev_id,
        "kernel_barrier buffer must reside on SymmContext device");
  }

  SYMM_HOST_ASSERT(plan.chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "chunk_tasks byte size overflow");
  SYMM_HOST_ASSERT(plan.send_macro_chunks.size() <= std::numeric_limits<size_t>::max() / sizeof(SendMacroChunkDesc), "send_macro_chunks byte size overflow");
  SYMM_HOST_ASSERT(plan.reduce_splits.size() <= std::numeric_limits<size_t>::max() / sizeof(ReduceSplitDesc), "reduce_splits byte size overflow");
  SYMM_HOST_ASSERT(plan.reduce_src_entries.size() <= std::numeric_limits<size_t>::max() / sizeof(ReduceSrcEntry), "reduce_src_entries byte size overflow");
  SYMM_HOST_ASSERT(plan.mm_chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "mm_chunk_tasks byte size overflow");
  SYMM_HOST_ASSERT(plan.mm_reduce_splits.size() <= std::numeric_limits<size_t>::max() / sizeof(MultimemReduceSplitDesc), "mm_reduce_splits byte size overflow");
  SYMM_HOST_ASSERT(plan.direct_chunk_tasks.size() <= std::numeric_limits<size_t>::max() / sizeof(ChunkTask), "direct_chunk_tasks byte size overflow");
  const size_t full_tasks_bytes = plan.chunk_tasks.size() * sizeof(ChunkTask);
  const size_t full_macro_chunks_bytes = plan.send_macro_chunks.size() * sizeof(SendMacroChunkDesc);
  const size_t splits_bytes = plan.reduce_splits.size() * sizeof(ReduceSplitDesc);
  const size_t entries_bytes = plan.reduce_src_entries.size() * sizeof(ReduceSrcEntry);
  const size_t full_mm_tasks_bytes = plan.mm_chunk_tasks.size() * sizeof(ChunkTask);
  const size_t mm_splits_bytes = plan.mm_reduce_splits.size() * sizeof(MultimemReduceSplitDesc);
  const size_t full_direct_tasks_bytes = plan.direct_chunk_tasks.size() * sizeof(ChunkTask);
  SYMM_HOST_ASSERT(
      full_tasks_bytes <= std::numeric_limits<size_t>::max() - full_macro_chunks_bytes &&
          (full_tasks_bytes + full_macro_chunks_bytes) <= std::numeric_limits<size_t>::max() - splits_bytes &&
          (full_tasks_bytes + full_macro_chunks_bytes + splits_bytes) <= std::numeric_limits<size_t>::max() - entries_bytes &&
          (full_tasks_bytes + full_macro_chunks_bytes + splits_bytes + entries_bytes) <= std::numeric_limits<size_t>::max() - full_mm_tasks_bytes &&
          (full_tasks_bytes + full_macro_chunks_bytes + splits_bytes + entries_bytes + full_mm_tasks_bytes) <= std::numeric_limits<size_t>::max() - mm_splits_bytes &&
          (full_tasks_bytes + full_macro_chunks_bytes + splits_bytes + entries_bytes + full_mm_tasks_bytes + mm_splits_bytes) <=
              std::numeric_limits<size_t>::max() - full_direct_tasks_bytes,
      "Total reduce descriptor byte size overflow");
  const size_t det_pre_staged_bytes = full_tasks_bytes + full_macro_chunks_bytes + splits_bytes + entries_bytes;
  const size_t mm_pre_staged_bytes = full_mm_tasks_bytes + mm_splits_bytes;
  const size_t expected_pre_staged_bytes = det_pre_staged_bytes + mm_pre_staged_bytes + full_direct_tasks_bytes;

  if (pre_staged_descriptors.has_value()) {
    const PreStagedDescriptors& staged = *pre_staged_descriptors;
    SYMM_HOST_ASSERT(
        staged.buffer_instance_id() == buffer_instance_id_,
        "pre_staged_descriptors belongs to SymmBuffer instance " + std::to_string(staged.buffer_instance_id()) + ", expected " + std::to_string(buffer_instance_id_));
    SYMM_HOST_ASSERT(
        staged.plan_id() != 0 && staged.plan_id() == plan.plan_id,
        "pre_staged_descriptors plan_id (" + std::to_string(staged.plan_id()) + ") does not match TransferPlan plan_id (" + std::to_string(plan.plan_id) + ")");
    SYMM_HOST_ASSERT(staged.kind() == plan.kind && staged.device_id() == dev_id, "pre_staged_descriptors kind or device_id does not match SymmBuffer::group_reduce");
    SYMM_HOST_ASSERT(
        staged.tasks_bytes() == full_tasks_bytes && staged.macro_chunks_bytes() == full_macro_chunks_bytes && staged.splits_bytes() == splits_bytes &&
            staged.entries_bytes() == entries_bytes && staged.mm_tasks_bytes() == full_mm_tasks_bytes && staged.mm_splits_bytes() == mm_splits_bytes &&
            staged.direct_tasks_bytes() == full_direct_tasks_bytes,
        "pre_staged_descriptors section sizes do not match reduce TransferPlan");
    const at::Tensor& desc = staged.buffer();
    SYMM_HOST_ASSERT(desc.defined() && desc.is_cuda() && desc.get_device() == dev_id, "pre_staged_descriptors must be a defined CUDA tensor on SymmContext device");
    SYMM_HOST_ASSERT(desc.dim() == 1 && desc.scalar_type() == at::kByte && desc.is_contiguous(), "pre_staged_descriptors must be a 1D contiguous uint8 tensor");
    SYMM_HOST_ASSERT(
        static_cast<size_t>(desc.numel()) == expected_pre_staged_bytes,
        "pre_staged_descriptors byte size (" + std::to_string(desc.numel()) + ") does not match reduce TransferPlan (" + std::to_string(expected_pre_staged_bytes) +
            ")");
    if (expected_pre_staged_bytes > 0) {
      SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(desc.data_ptr()) % kDataUnitBytes == 0, "pre_staged_descriptors data_ptr must be 16-byte aligned");
    }
  }

  // ---------------------------------------------------------------------------
  // Phase B: Slot check, pre-commit stream/staging/output/event reservation, epoch commit
  // ---------------------------------------------------------------------------
  if (!defer_epilogue) {
    flush_all_deferred_reduces(/*from_release=*/false);
  }
  const uint64_t next_e = epoch_ + 1;
  const int s = static_cast<int>((next_e - 1) % static_cast<uint64_t>(num_slots_));
  const size_t s_idx = static_cast<size_t>(s);
  if (deferred_reduce_[s_idx].pending) {
    (void)flush_deferred_reduce_up_to(deferred_reduce_[s_idx].epoch, nullptr, /*prefer_wait_stream_for_target=*/false, /*from_release=*/false);
  }
  SYMM_HOST_ASSERT(
      !slot_in_use_[s_idx],
      "Symmetric buffer slot " + std::to_string(s) + " (buf_idx=" + std::to_string(buf_idx_) + ") is still held by an unreleased zero-copy result from epoch " +
          std::to_string(slot_active_epoch_[s_idx]) + "; call work.release() before reusing slot");

  SYMM_HOST_ASSERT(!plan.reduce_splits.empty() || (plan.remote_wait_ranks.empty() && !plan.has_self_source), "Empty reduce_splits cannot have active incoming sources");

  DirectOutputPeerAddrs direct_out_peer_addrs{};
  bool all_outputs_symm = false;
  if (!deterministic && acc_reduce && (symm_op == SymmReduceOp::kSum) && !is_lse && (eff_comm_sc == eff_out_sc) &&
      (eff_out_sc == at::kBFloat16 || eff_out_sc == at::kHalf || eff_out_sc == at::kFloat) && outputs.has_value()) {
    all_outputs_symm = true;
    for (int g = 0; g < num_groups; ++g) {
      const size_t out_tb_g = computed_out_tb[static_cast<size_t>(g)];
      SYMM_HOST_ASSERT(plan.out_num_tokens <= std::numeric_limits<size_t>::max() / out_tb_g, "Direct symmetric output byte size overflow");
      const size_t min_out_bytes_g = plan.out_num_tokens * out_tb_g;
      const at::Tensor& out_g = (*outputs)[static_cast<size_t>(g)];
      const void* out_ptr = out_g.numel() > 0
          ? out_g.data_ptr()
          : ((out_g.has_storage() && out_g.storage().data() != nullptr)
                 ? static_cast<const uint8_t*>(out_g.storage().data()) + static_cast<size_t>(out_g.storage_offset()) * out_elem_bytes
                 : nullptr);
      if (!ctx_->resolve_symm_tensor(
              out_ptr, min_out_bytes_g, direct_out_peer_addrs.group[static_cast<size_t>(g)], direct_out_peer_addrs.self_byte_off[static_cast<size_t>(g)])) {
        all_outputs_symm = false;
        break;
      }
    }
  }

  // Select single-hop NVSwitch LSA multimem, single-hop direct symmetric output TMA atomic reduction,
  // or 0-SM Copy Engine bulk unicast + deferred local TMA reduction using rank-uniform plan predicates.
  constexpr size_t kSyncDirectSymmMaxSlotBytes = 64ULL * 1024ULL * 1024ULL;
  const bool can_exec_mm = !deterministic && (symm_op == SymmReduceOp::kSum) && ctx_->supports_multimem() && plan.can_use_multimem;
  const bool mm_outperformed_by_pt2pt = plan.mm_prefer_direct_symm_out && (all_outputs_symm || (plan.total_mm_bytes > kMinNonSymmDirectCostBytes));
  const bool same_dtype_bulk_ce = !force_sm_send && !plan.requires_dtype_cast && (in_sc == eff_comm_sc) && plan.all_senders_prefer_bulk_ce;
  const bool use_mm_path = can_exec_mm && !mm_outperformed_by_pt2pt && !(defer_epilogue && same_dtype_bulk_ce && plan.mm_defer_prefer_unicast_ce);
  const bool defer_prefers_unicast_ce = defer_epilogue && same_dtype_bulk_ce && !use_mm_path;
  const bool sync_multi_peer_bulk_ce = !async_op && same_dtype_bulk_ce && !use_mm_path && (plan.max_slot_bytes > kSyncDirectSymmMaxSlotBytes);
  const bool use_direct_symm_out = all_outputs_symm && !use_mm_path && !defer_prefers_unicast_ce && !sync_multi_peer_bulk_ce;

  if (use_direct_symm_out) {
    at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
    at::cuda::CUDAStream send_cuda_stream = async_op ? comm_stream : caller_stream;
    cudaStream_t raw_send_stream = send_cuda_stream.stream();

    size_t pinned_idx = 0;
    if (pre_staged_descriptors.has_value()) {
      if (expected_pre_staged_bytes > 0) {
        pre_staged_descriptors->ensure_ready_on_stream(raw_send_stream);
        pre_staged_descriptors->buffer().record_stream(send_cuda_stream);
      }
    } else {
      reserve_descriptor_staging(s, full_direct_tasks_bytes, raw_send_stream);
      if (full_direct_tasks_bytes > 0) {
        pinned_idx = acquire_pinned_staging(full_direct_tasks_bytes);
      }
    }

    std::vector<at::Tensor> result_outputs = *outputs;
    auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
    const bool prev_used_multimem = slot_prev_used_multimem_[s_idx];
    const bool prev_used_direct_symm_out = slot_prev_used_direct_symm_out_[s_idx];
    const uint64_t e = ++epoch_;
    slot_prev_used_multimem_[s_idx] = false;
    slot_prev_used_direct_symm_out_[s_idx] = true;

    const bool need_caller_fence = defer_epilogue || (caller_stream.stream() != raw_send_stream);
    if (need_caller_fence) {
      slot_ev_in_[s_idx].record(caller_stream.stream());
      if (caller_stream.stream() != raw_send_stream) {
        slot_ev_in_[s_idx].wait(raw_send_stream);
      }
    }
    if (caller_stream.stream() != raw_send_stream) {
      for (const at::Tensor& in_g : inputs) {
        in_g.record_stream(send_cuda_stream);
      }
      for (const at::Tensor& out_g : result_outputs) {
        out_g.record_stream(send_cuda_stream);
      }
      if (kernel_barrier.has_value()) {
        kernel_barrier->buffer.record_stream(send_cuda_stream);
      }
    }

    uint8_t remote_notify_mask = 0u;
    for (int dst_r : plan.remote_notify_ranks) {
      remote_notify_mask |= static_cast<uint8_t>(1u << dst_r);
    }
    uint8_t incoming_peers_mask = 0u;
    for (int src_r : plan.remote_wait_ranks) {
      incoming_peers_mask |= static_cast<uint8_t>(1u << src_r);
    }
    uint8_t all_remote_peers_mask = 0u;
    for (int r = 0; r < plan.world_size; ++r) {
      if (r != plan.rank) {
        all_remote_peers_mask |= static_cast<uint8_t>(1u << r);
      }
    }

    SymmWorkspace* local_ws = ctx_->local_workspace();
    const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
    uint8_t phase_d_wait_mask = 0u;
    if (e > num_slots_u64) {
      slot_ev_sent_[s_idx].wait_if_different_stream(raw_send_stream);
      release_event_[s_idx].wait_if_different_stream(raw_send_stream);
      last_reduce_epilogue_event_.wait_if_different_stream(raw_send_stream);
      phase_d_wait_mask = (prev_used_multimem || prev_used_direct_symm_out) ? all_remote_peers_mask : static_cast<uint8_t>(remote_notify_mask | incoming_peers_mask);
    }

    const ChunkTask* d_direct_tasks = nullptr;
    if (pre_staged_descriptors.has_value()) {
      if (full_direct_tasks_bytes > 0) {
        const auto* base = static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr()) + det_pre_staged_bytes + mm_pre_staged_bytes;
        d_direct_tasks = reinterpret_cast<const ChunkTask*>(base);
      }
    } else if (full_direct_tasks_bytes > 0) {
      d_direct_tasks = static_cast<const ChunkTask*>(stage_descriptors(s, pinned_idx, plan.direct_chunk_tasks.data(), full_direct_tasks_bytes, raw_send_stream));
    }

    std::array<const void*, kMaxDataGroups> input_ptrs = {nullptr, nullptr, nullptr};
    for (int g = 0; g < num_groups; ++g) {
      input_ptrs[static_cast<size_t>(g)] = inputs[static_cast<size_t>(g)].data_ptr();
    }
    int* kb_d_val = kernel_barrier.has_value() ? kernel_barrier->view().d_val : nullptr;

    SendControlArgs ctrl{};
    ctrl.local_ws = local_ws;
    ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, s);
    ctrl.macro_chunk_cta_count = nullptr;
    ctrl.kernel_barrier_d_val = kb_d_val;
    ctrl.epoch = e;
    ctrl.prev_epoch = (e > num_slots_u64) ? (e - num_slots_u64) : 0ULL;
    ctrl.timeout_ms = static_cast<uint64_t>(debug_wait_timeout_ms);
    ctrl.buf_idx = buf_idx_;
    ctrl.slot_idx = s;
    ctrl.self_rank = plan.rank;
    ctrl.remote_notify_mask = remote_notify_mask;
    ctrl.wait_release_mask = (e > num_slots_u64) ? phase_d_wait_mask : 0u;
    ctrl.remote_wait_mask = defer_epilogue ? 0u : incoming_peers_mask;
    ctrl.is_reduce_phase = 1u;
    ctrl.direct_out_notify_mask = incoming_peers_mask;
    ctrl.direct_out_wait_mask = remote_notify_mask;
    ctrl.publish_release_world_size = (!defer_epilogue && plan.world_size > 1) ? static_cast<uint8_t>(plan.world_size) : 0u;

    const int async_direct_ctas = (in_sc == eff_out_sc) ? kDefaultDirectReduceSendMaxCtas : kDefaultDirectCastReduceSendMaxCtas;
    const int direct_max_ctas = async_op ? async_direct_ctas : std::min(device_num_sms_, kSyncDirectReduceSendMaxCtas);
    launch_direct_reduce_send(
        raw_send_stream,
        d_direct_tasks,
        plan.direct_chunk_tasks.size(),
        input_ptrs,
        to_symm_dtype(in_sc),
        to_symm_dtype(eff_out_sc),
        direct_out_peer_addrs,
        peer_ws_addrs_,
        ctrl,
        direct_max_ctas);
    slot_ev_sent_[s_idx].record(raw_send_stream);

    if (defer_epilogue) {
      DeferredReduceState& st = deferred_reduce_[s_idx];
      st.pending = true;
      st.use_multimem = false;
      st.use_direct_symm_out = true;
      st.epoch = e;
      st.done_ev_weak = done_ev;
      st.caller_cuda_stream = caller_stream;
      st.caller_raw_stream = caller_stream.stream();
      st.result_outputs = result_outputs;
      st.result_output_lse = std::nullopt;
      if (pre_staged_descriptors.has_value() && expected_pre_staged_bytes > 0) {
        st.keepalive_pre_staged = pre_staged_descriptors->buffer();
      } else {
        st.keepalive_pre_staged.reset();
      }
      st.rank = plan.rank;
      st.debug_wait_timeout_ms = debug_wait_timeout_ms;
      st.num_remote_wait_ranks = plan.remote_wait_ranks.size();
      for (size_t i = 0; i < st.num_remote_wait_ranks; ++i) {
        st.remote_wait_ranks[i] = plan.remote_wait_ranks[i];
      }

      ctx_->acquire_slot_lease(buf_idx_);
      std::weak_ptr<bool> weak_alive = alive_token_;
      done_ev->set_deferred_wait_hook([this, weak_alive, target_epoch = e](cudaStream_t wait_stream, bool from_release) -> bool {
        auto locked_alive = weak_alive.lock();
        if (locked_alive == nullptr || !(*locked_alive)) {
          return false;
        }
        return this->flush_deferred_reduce_up_to(target_epoch, wait_stream, /*prefer_wait_stream_for_target=*/!from_release, from_release);
      });

      return std::make_tuple(std::move(result_outputs), std::nullopt, std::move(done_ev));
    }

    last_reduce_epilogue_event_.wait_if_different_stream(raw_send_stream);
    last_reduce_epilogue_event_.record(raw_send_stream);
    if (plan.world_size > 1) {
      release_event_[s_idx].record(raw_send_stream);
    }

    done_ev->record(raw_send_stream);
    if (!async_op && caller_stream.stream() != raw_send_stream) {
      done_ev->wait(caller_stream.stream());
    }
    return std::make_tuple(std::move(result_outputs), std::nullopt, std::move(done_ev));
  }

  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;

  if (use_mm_path) {
    SYMM_HOST_ASSERT(!plan.mm_reduce_splits.empty() || plan.mm_remote_wait_ranks.empty(), "Empty mm_reduce_splits cannot have remote wait peers");
    const uint8_t* mc_slot_base = static_cast<const uint8_t*>(ctx_->multimem_data_ptr(buf_idx_)) + slot_byte_base;
    const bool use_mm_ce_send = async_op && plan.mm_can_use_ce && !force_sm_send && (in_sc == eff_comm_sc);

    at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
    at::cuda::CUDAStream send_cuda_stream = async_op ? comm_stream : caller_stream;
    cudaStream_t raw_send_stream = send_cuda_stream.stream();
    std::optional<at::cuda::CUDAStream> reduce_exec_cuda_stream;
    cudaStream_t raw_reduce_exec_stream = nullptr;
    if (!defer_epilogue) {
      reduce_exec_cuda_stream = send_cuda_stream;
      raw_reduce_exec_stream = raw_send_stream;
    }

    if (use_mm_ce_send) {
      const size_t seg_count = plan.mm_ce_segments.size();
      ce_dsts_.reserve(seg_count);
      ce_srcs_.reserve(seg_count);
      ce_sizes_.reserve(seg_count);
    }

    const size_t mm_stage_tasks_bytes = use_mm_ce_send ? 0 : full_mm_tasks_bytes;
    const size_t mm_total_desc_bytes = mm_stage_tasks_bytes + mm_splits_bytes;
    size_t pinned_idx = 0;
    if (pre_staged_descriptors.has_value()) {
      if (expected_pre_staged_bytes > 0) {
        pre_staged_descriptors->ensure_ready_on_stream(raw_send_stream);
        pre_staged_descriptors->buffer().record_stream(send_cuda_stream);
      }
    } else {
      reserve_descriptor_staging(s, mm_total_desc_bytes, raw_send_stream);
      if (mm_total_desc_bytes > 0) {
        pinned_idx = acquire_pinned_staging(mm_total_desc_bytes);
      }
    }

    std::vector<at::Tensor> result_outputs = outputs.has_value() ? *outputs : allocate_reduce_outputs(inputs, plan.out_num_tokens, eff_out_sc);

    auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
    const uint64_t e = ++epoch_;
    slot_prev_used_multimem_[s_idx] = true;
    slot_prev_used_direct_symm_out_[s_idx] = false;

    const bool need_caller_fence = defer_epilogue || (caller_stream.stream() != raw_send_stream);
    if (need_caller_fence) {
      slot_ev_in_[s_idx].record(caller_stream.stream());
      if (caller_stream.stream() != raw_send_stream) {
        slot_ev_in_[s_idx].wait(raw_send_stream);
      }
    }
    if (caller_stream.stream() != raw_send_stream) {
      for (const at::Tensor& in_g : inputs) {
        in_g.record_stream(send_cuda_stream);
      }
      if (kernel_barrier.has_value()) {
        kernel_barrier->buffer.record_stream(send_cuda_stream);
      }
    }
    if (!defer_epilogue && caller_stream.stream() != raw_reduce_exec_stream) {
      for (const at::Tensor& out_g : result_outputs) {
        out_g.record_stream(*reduce_exec_cuda_stream);
      }
    }

    SymmWorkspace* local_ws = ctx_->local_workspace();
    uint8_t all_remote_peers_mask = 0u;
    for (int r = 0; r < plan.world_size; ++r) {
      if (r != plan.rank) {
        all_remote_peers_mask |= static_cast<uint8_t>(1u << r);
      }
    }

    const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
    const bool fuse_mm_phase_d_in_kernel = !use_mm_ce_send;
    if (e > num_slots_u64) {
      const uint64_t prev_e = e - num_slots_u64;
      slot_ev_sent_[s_idx].wait_if_different_stream(raw_send_stream);
      release_event_[s_idx].wait_if_different_stream(raw_send_stream);
      if (!fuse_mm_phase_d_in_kernel && plan.world_size > 1) {
        uint64_t* rel_addrs[kMaxLsaRanks];
        const uint64_t* rel_addrs_const[kMaxLsaRanks];
        int rel_peers[kMaxLsaRanks];
        size_t rel_count = 0;
        for (int r = 0; r < plan.world_size; ++r) {
          if (r == plan.rank) {
            continue;
          }
          rel_addrs[rel_count] = local_ws->released_from_ptr(buf_idx_, s, r);
          rel_addrs_const[rel_count] = rel_addrs[rel_count];
          rel_peers[rel_count] = r;
          ++rel_count;
        }
        if (debug_wait_timeout_ms > 0) {
          launch_debug_wait(
              raw_send_stream,
              rel_addrs_const,
              rel_peers,
              static_cast<int>(rel_count),
              plan.rank,
              buf_idx_,
              s,
              "reduce_mm_phase_d_released_from",
              prev_e,
              static_cast<uint64_t>(debug_wait_timeout_ms));
        }
        stream_wait_value64_batch(reinterpret_cast<CUstream>(raw_send_stream), rel_addrs, rel_count, prev_e);
      }
    }

    StagedReduceDescriptors staged_mm{};
    if (pre_staged_descriptors.has_value()) {
      const auto* base = static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr()) + det_pre_staged_bytes;
      staged_mm.d_mm_tasks = full_mm_tasks_bytes > 0 ? reinterpret_cast<const ChunkTask*>(base) : nullptr;
      staged_mm.d_mm_splits = mm_splits_bytes > 0 ? reinterpret_cast<const MultimemReduceSplitDesc*>(base + full_mm_tasks_bytes) : nullptr;
    } else {
      staged_mm = stage_multimem_descriptors(
          s,
          pinned_idx,
          mm_stage_tasks_bytes > 0 ? plan.mm_chunk_tasks.data() : nullptr,
          mm_stage_tasks_bytes,
          plan.mm_reduce_splits.data(),
          mm_splits_bytes,
          raw_send_stream);
    }

    LsaPeerAddrs slot_peer_addrs{};
    for (int r = 0; r < plan.world_size; ++r) {
      slot_peer_addrs.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_data_ptr(buf_idx_, r)) + slot_byte_base;
    }

    uint8_t mm_notify_mask = 0u;
    for (int dst_r : plan.mm_remote_notify_ranks) {
      mm_notify_mask |= static_cast<uint8_t>(1u << dst_r);
    }

    if (use_mm_ce_send) {
      if (kernel_barrier.has_value()) {
        c10::cuda::CUDAStreamGuard stream_guard(send_cuda_stream);
        magi_attn_ext::produce(kernel_barrier);
      }

      ce_dsts_.clear();
      ce_srcs_.clear();
      ce_sizes_.clear();
      for (const CeSegment& seg : plan.mm_ce_segments) {
        if ((seg.flags & kChunkTaskFlagZeroFill) != 0u) {
          continue;
        }
        const auto* src_base = static_cast<const uint8_t*>(inputs[seg.group_idx].data_ptr());
        ce_srcs_.push_back(src_base + seg.src_byte_off);
        ce_dsts_.push_back(reinterpret_cast<void*>(slot_peer_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off));
        ce_sizes_.push_back(static_cast<size_t>(seg.nbytes));
      }
      if (!ce_dsts_.empty()) {
        copy_engine_push(raw_send_stream, ce_dsts_.data(), ce_srcs_.data(), ce_sizes_.data(), ce_dsts_.size());
      }
      for (const CeSegment& seg : plan.mm_ce_segments) {
        if ((seg.flags & kChunkTaskFlagZeroFill) == 0u) {
          continue;
        }
        void* zero_dst = reinterpret_cast<void*>(slot_peer_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off);
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(zero_dst, 0, static_cast<size_t>(seg.nbytes), raw_send_stream));
      }

      if (!plan.mm_remote_notify_ranks.empty()) {
        uint64_t* local_epoch_staging = local_ws->epoch_staging_ptr(buf_idx_, s);
        stream_write_value64(reinterpret_cast<CUstream>(raw_send_stream), local_epoch_staging, e);

        void* sig_dsts[kMaxLsaRanks];
        const void* sig_srcs[kMaxLsaRanks];
        size_t sig_sizes[kMaxLsaRanks];
        size_t notify_count = 0;
        for (int dst_step = 0; dst_step < plan.world_size - 1; ++dst_step) {
          const int dst_r = (plan.rank + 1 + dst_step) % plan.world_size;
          if ((mm_notify_mask & static_cast<uint8_t>(1u << dst_r)) == 0u) {
            continue;
          }
          sig_dsts[notify_count] = SymmWorkspace::data_ready_epoch_ptr(ctx_->peer_workspace(dst_r), buf_idx_, s, plan.rank);
          sig_srcs[notify_count] = local_epoch_staging;
          sig_sizes[notify_count] = sizeof(uint64_t);
          ++notify_count;
        }
        copy_engine_push(raw_send_stream, sig_dsts, sig_srcs, sig_sizes, notify_count);
      }
    } else {
      std::array<const void*, kMaxDataGroups> input_ptrs = {nullptr, nullptr, nullptr};
      for (int g = 0; g < num_groups; ++g) {
        input_ptrs[static_cast<size_t>(g)] = inputs[static_cast<size_t>(g)].data_ptr();
      }
      int* kb_d_val = kernel_barrier.has_value() ? kernel_barrier->view().d_val : nullptr;

      SendControlArgs ctrl{};
      ctrl.local_ws = local_ws;
      ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, s);
      ctrl.macro_chunk_cta_count = nullptr;
      ctrl.kernel_barrier_d_val = kb_d_val;
      ctrl.epoch = e;
      ctrl.prev_epoch = (e > num_slots_u64) ? (e - num_slots_u64) : 0ULL;
      ctrl.timeout_ms = static_cast<uint64_t>(debug_wait_timeout_ms);
      ctrl.buf_idx = buf_idx_;
      ctrl.slot_idx = s;
      ctrl.self_rank = plan.rank;
      ctrl.remote_notify_mask = mm_notify_mask;
      ctrl.wait_release_mask = (fuse_mm_phase_d_in_kernel && e > num_slots_u64) ? all_remote_peers_mask : 0u;
      ctrl.remote_wait_mask = 0u;
      ctrl.is_reduce_phase = 1u;

      const int stage_max_ctas = async_op ? kDefaultReduceSendMaxCtas : std::min(device_num_sms_, kSyncMultimemStageMaxCtas);
      if (in_sc == eff_comm_sc) {
        launch_cast_tma_send(
            raw_send_stream,
            staged_mm.d_mm_tasks,
            plan.mm_chunk_tasks.size(),
            nullptr,
            0,
            input_ptrs,
            nullptr,
            slot_peer_addrs,
            peer_ws_addrs_,
            ctrl,
            /*macro_chunk_notify=*/false,
            stage_max_ctas);
      } else {
        launch_reduce_cast_send(
            raw_send_stream,
            staged_mm.d_mm_tasks,
            plan.mm_chunk_tasks.size(),
            nullptr,
            0,
            input_ptrs,
            nullptr,
            to_symm_dtype(in_sc),
            to_symm_dtype(eff_comm_sc),
            slot_peer_addrs,
            peer_ws_addrs_,
            ctrl,
            /*macro_chunk_notify=*/false,
            stage_max_ctas);
      }
    }

    slot_ev_sent_[s_idx].record(raw_send_stream);

    if (defer_epilogue) {
      DeferredReduceState& st = deferred_reduce_[s_idx];
      st.pending = true;
      st.use_multimem = true;
      st.epoch = e;
      st.done_ev_weak = done_ev;
      st.caller_cuda_stream = caller_stream;
      st.caller_raw_stream = caller_stream.stream();
      st.result_outputs = result_outputs;
      st.result_output_lse = std::nullopt;
      if (pre_staged_descriptors.has_value() && expected_pre_staged_bytes > 0) {
        st.keepalive_pre_staged = pre_staged_descriptors->buffer();
      } else {
        st.keepalive_pre_staged.reset();
      }
      st.d_splits = nullptr;
      st.num_splits = 0;
      st.d_entries = nullptr;
      st.num_entries = 0;
      st.d_mm_splits = staged_mm.d_mm_splits;
      st.num_mm_splits = plan.mm_reduce_splits.size();
      st.mc_slot_base = mc_slot_base;
      st.local_slot_base = local_slot_base;
      st.num_groups = num_groups;
      st.out_num_tokens = plan.out_num_tokens;
      st.elems_per_token = elems_per_token;
      st.num_heads = 0;
      st.head_dim = 0;
      st.group_base_units = {};
      st.mm_group_base_units = plan.mm_group_base_units;
      st.mm_unicast_group_base_units = plan.mm_unicast_group_base_units;
      st.macro_chunk_tokens = 0;
      st.out_symm_dtype = to_symm_dtype(eff_out_sc);
      st.comm_symm_dtype = to_symm_dtype(eff_comm_sc);
      st.lse_symm_dtype = SymmDType::kFloat32;
      st.symm_op = symm_op;
      st.acc_reduce = acc_reduce;
      st.deterministic = false;
      st.rank = plan.rank;
      st.debug_wait_timeout_ms = debug_wait_timeout_ms;
      st.num_remote_wait_ranks = plan.mm_remote_wait_ranks.size();
      for (size_t i = 0; i < st.num_remote_wait_ranks; ++i) {
        st.remote_wait_ranks[i] = plan.mm_remote_wait_ranks[i];
      }

      ctx_->acquire_slot_lease(buf_idx_);
      std::weak_ptr<bool> weak_alive = alive_token_;
      done_ev->set_deferred_wait_hook([this, weak_alive, target_epoch = e](cudaStream_t wait_stream, bool from_release) -> bool {
        auto locked_alive = weak_alive.lock();
        if (locked_alive == nullptr || !(*locked_alive)) {
          return false;
        }
        return this->flush_deferred_reduce_up_to(target_epoch, wait_stream, /*prefer_wait_stream_for_target=*/!from_release, from_release);
      });

      return std::make_tuple(std::move(result_outputs), std::nullopt, std::move(done_ev));
    }

    last_reduce_epilogue_event_.wait_if_different_stream(raw_reduce_exec_stream);

    if (!plan.mm_reduce_splits.empty() && plan.out_num_tokens > 0) {
      release_event_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);

      std::array<void*, kMaxDataGroups> output_ptrs = {nullptr, nullptr, nullptr};
      for (int g = 0; g < num_groups; ++g) {
        output_ptrs[static_cast<size_t>(g)] = result_outputs[static_cast<size_t>(g)].data_ptr();
      }
      uint8_t mm_wait_mask = 0u;
      for (int src_r : plan.mm_remote_wait_ranks) {
        mm_wait_mask |= static_cast<uint8_t>(1u << src_r);
      }
      const int mm_reduce_max_ctas = async_op ? kDefaultReduceMultimemMaxCtas : device_num_sms_;
      uint32_t* reduce_done_ctr = (plan.world_size > 1) ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, s) : nullptr;

      launch_reduce_multimem(
          raw_reduce_exec_stream,
          staged_mm.d_mm_splits,
          plan.mm_reduce_splits.size(),
          mc_slot_base,
          local_slot_base,
          local_ws,
          peer_ws_addrs_,
          reduce_done_ctr,
          output_ptrs,
          num_groups,
          plan.out_num_tokens,
          elems_per_token,
          plan.mm_group_base_units,
          plan.mm_unicast_group_base_units,
          to_symm_dtype(eff_out_sc),
          to_symm_dtype(eff_comm_sc),
          acc_reduce,
          mm_wait_mask,
          buf_idx_,
          s,
          plan.rank,
          plan.world_size,
          e,
          static_cast<uint64_t>(debug_wait_timeout_ms),
          mm_reduce_max_ctas);
      last_reduce_epilogue_event_.record(raw_reduce_exec_stream);
      if (plan.world_size > 1) {
        release_event_[s_idx].record(raw_reduce_exec_stream);
      }
    } else {
      release_slot_on_stream(s, e, raw_reduce_exec_stream);
    }

    done_ev->record(raw_reduce_exec_stream);
    if (!async_op && caller_stream.stream() != raw_reduce_exec_stream) {
      done_ev->wait(caller_stream.stream());
    }
    return std::make_tuple(std::move(result_outputs), std::nullopt, std::move(done_ev));
  }

  const bool use_ce_send = defer_epilogue && plan.can_use_ce && !force_sm_send && (in_sc == eff_comm_sc);
  const bool sync_single_stream = !async_op && plan.can_use_sync_single_stream;
  const bool macro_chunk_notify = !defer_epilogue && !sync_single_stream;

  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  std::optional<at::cuda::CUDAStream> opt_reduce_stream;
  if (!defer_epilogue) {
    opt_reduce_stream = ctx_->reduce_stream();
  }

  at::cuda::CUDAStream send_cuda_stream = sync_single_stream ? caller_stream : comm_stream;
  cudaStream_t raw_send_stream = send_cuda_stream.stream();
  std::optional<at::cuda::CUDAStream> reduce_exec_cuda_stream;
  cudaStream_t raw_reduce_exec_stream = nullptr;
  if (!defer_epilogue) {
    reduce_exec_cuda_stream = sync_single_stream ? caller_stream : *opt_reduce_stream;
    raw_reduce_exec_stream = reduce_exec_cuda_stream->stream();
  }

  if (use_ce_send) {
    const size_t seg_count = plan.ce_segments.size();
    ce_dsts_.reserve(seg_count);
    ce_srcs_.reserve(seg_count);
    ce_sizes_.reserve(seg_count);
  }

  const size_t tasks_bytes = use_ce_send ? 0 : full_tasks_bytes;
  const size_t macro_chunks_bytes = macro_chunk_notify ? full_macro_chunks_bytes : 0;
  const size_t total_desc_bytes = tasks_bytes + macro_chunks_bytes + splits_bytes + entries_bytes;
  size_t pinned_idx = 0;
  if (pre_staged_descriptors.has_value()) {
    if (expected_pre_staged_bytes > 0) {
      pre_staged_descriptors->ensure_ready_on_stream(raw_send_stream);
      pre_staged_descriptors->buffer().record_stream(send_cuda_stream);
      if (!defer_epilogue && raw_reduce_exec_stream != raw_send_stream) {
        pre_staged_descriptors->ensure_ready_on_stream(raw_reduce_exec_stream);
        pre_staged_descriptors->buffer().record_stream(*reduce_exec_cuda_stream);
      }
    }
  } else {
    reserve_descriptor_staging(s, total_desc_bytes, raw_send_stream);
    if (total_desc_bytes > 0) {
      pinned_idx = acquire_pinned_staging(total_desc_bytes);
    }
  }

  std::vector<at::Tensor> result_outputs = outputs.has_value() ? *outputs : allocate_reduce_outputs(inputs, plan.out_num_tokens, eff_out_sc);
  std::optional<at::Tensor> result_output_lse;
  if (is_lse) {
    if (output_lse.has_value()) {
      result_output_lse = *output_lse;
    } else {
      result_output_lse = at::empty({static_cast<int64_t>(plan.out_num_tokens), static_cast<int64_t>(plan.num_heads)}, input_lse->options());
    }
  }

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const bool prev_used_multimem = slot_prev_used_multimem_[s_idx];
  const bool prev_used_direct_symm_out = slot_prev_used_direct_symm_out_[s_idx];
  const uint64_t e = ++epoch_;
  slot_prev_used_multimem_[s_idx] = false;
  slot_prev_used_direct_symm_out_[s_idx] = false;

  // ---------------------------------------------------------------------------
  // Phase C: Input stream fence & CUDACachingAllocator record_stream lifetimes
  // ---------------------------------------------------------------------------
  const bool need_caller_fence = defer_epilogue || (caller_stream.stream() != raw_send_stream) || (!defer_epilogue && caller_stream.stream() != raw_reduce_exec_stream);
  if (need_caller_fence) {
    slot_ev_in_[s_idx].record(caller_stream.stream());
    if (caller_stream.stream() != raw_send_stream) {
      slot_ev_in_[s_idx].wait(raw_send_stream);
    }
  }

  if (caller_stream.stream() != raw_send_stream) {
    for (const at::Tensor& in_g : inputs) {
      in_g.record_stream(send_cuda_stream);
    }
    if (is_lse) {
      input_lse->record_stream(send_cuda_stream);
    }
    if (kernel_barrier.has_value()) {
      kernel_barrier->buffer.record_stream(send_cuda_stream);
    }
  }
  if (!defer_epilogue && caller_stream.stream() != raw_reduce_exec_stream) {
    for (const at::Tensor& out_g : result_outputs) {
      out_g.record_stream(*reduce_exec_cuda_stream);
    }
    if (result_output_lse.has_value()) {
      result_output_lse->record_stream(*reduce_exec_cuda_stream);
    }
  }

  SymmWorkspace* local_ws = ctx_->local_workspace();
  uint8_t remote_notify_mask = 0u;
  for (int dst_r : plan.remote_notify_ranks) {
    remote_notify_mask |= static_cast<uint8_t>(1u << dst_r);
  }
  uint8_t all_remote_peers_mask = 0u;
  for (int r = 0; r < plan.world_size; ++r) {
    if (r != plan.rank) {
      all_remote_peers_mask |= static_cast<uint8_t>(1u << r);
    }
  }
  const uint8_t reduce_phase_d_wait_mask = (prev_used_multimem || prev_used_direct_symm_out) ? all_remote_peers_mask : remote_notify_mask;

  // ---------------------------------------------------------------------------
  // Phase D (on send stream): Slot credit wait (prev_e = e - num_slots)
  // ---------------------------------------------------------------------------
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  const bool fuse_phase_d_in_kernel = !use_ce_send;
  if (e > num_slots_u64) {
    const uint64_t prev_e = e - num_slots_u64;
    slot_ev_sent_[s_idx].wait_if_different_stream(raw_send_stream);
    release_event_[s_idx].wait_if_different_stream(raw_send_stream);
    if (!fuse_phase_d_in_kernel && reduce_phase_d_wait_mask != 0u) {
      uint64_t* rel_addrs[kMaxLsaRanks];
      const uint64_t* rel_addrs_const[kMaxLsaRanks];
      int rel_peers[kMaxLsaRanks];
      size_t rel_count = 0;
      for (int r = 0; r < plan.world_size; ++r) {
        if ((reduce_phase_d_wait_mask & static_cast<uint8_t>(1u << r)) == 0u) {
          continue;
        }
        rel_addrs[rel_count] = local_ws->released_from_ptr(buf_idx_, s, r);
        rel_addrs_const[rel_count] = rel_addrs[rel_count];
        rel_peers[rel_count] = r;
        ++rel_count;
      }
      if (debug_wait_timeout_ms > 0) {
        launch_debug_wait(
            raw_send_stream,
            rel_addrs_const,
            rel_peers,
            static_cast<int>(rel_count),
            plan.rank,
            buf_idx_,
            s,
            "reduce_phase_d_released_from",
            prev_e,
            static_cast<uint64_t>(debug_wait_timeout_ms));
      }
      stream_wait_value64_batch(reinterpret_cast<CUstream>(raw_send_stream), rel_addrs, rel_count, prev_e);
    }
  }

  // ---------------------------------------------------------------------------
  // Phase E (on send stream): Descriptor H2D + Send
  // ---------------------------------------------------------------------------
  StagedReduceDescriptors staged_descs{};
  if (pre_staged_descriptors.has_value()) {
    const auto* base = static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr());
    staged_descs.d_tasks = full_tasks_bytes > 0 ? reinterpret_cast<const ChunkTask*>(base) : nullptr;
    staged_descs.d_macro_chunks = full_macro_chunks_bytes > 0 ? reinterpret_cast<const SendMacroChunkDesc*>(base + full_tasks_bytes) : nullptr;
    staged_descs.d_splits = splits_bytes > 0 ? reinterpret_cast<const ReduceSplitDesc*>(base + full_tasks_bytes + full_macro_chunks_bytes) : nullptr;
    staged_descs.d_entries = entries_bytes > 0 ? reinterpret_cast<const ReduceSrcEntry*>(base + full_tasks_bytes + full_macro_chunks_bytes + splits_bytes) : nullptr;
  } else {
    staged_descs = stage_reduce_descriptors(
        s,
        pinned_idx,
        tasks_bytes > 0 ? plan.chunk_tasks.data() : nullptr,
        tasks_bytes,
        macro_chunks_bytes > 0 ? plan.send_macro_chunks.data() : nullptr,
        macro_chunks_bytes,
        plan.reduce_splits.data(),
        splits_bytes,
        plan.reduce_src_entries.data(),
        entries_bytes,
        raw_send_stream);
    if (!defer_epilogue && raw_reduce_exec_stream != raw_send_stream) {
      slot_ev_reduce_ready_[s_idx].record(raw_send_stream);
    }
  }

  LsaPeerAddrs slot_peer_addrs{};
  for (int r = 0; r < plan.world_size; ++r) {
    slot_peer_addrs.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_data_ptr(buf_idx_, r)) + slot_byte_base;
  }
  const LsaPeerAddrs& peer_ws_addrs = peer_ws_addrs_;

  if (use_ce_send) {
    if (kernel_barrier.has_value()) {
      c10::cuda::CUDAStreamGuard stream_guard(send_cuda_stream);
      magi_attn_ext::produce(kernel_barrier);
    }

    if (!plan.ce_segments.empty()) {
      const size_t seg_count = plan.ce_segments.size();
      ce_dsts_.resize(seg_count);
      ce_srcs_.resize(seg_count);
      ce_sizes_.resize(seg_count);

      for (size_t i = 0; i < seg_count; ++i) {
        const CeSegment& seg = plan.ce_segments[i];
        const auto* src_base = static_cast<const uint8_t*>(inputs[seg.group_idx].data_ptr());
        ce_srcs_[i] = src_base + seg.src_byte_off;
        ce_dsts_[i] = reinterpret_cast<void*>(slot_peer_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off);
        ce_sizes_[i] = static_cast<size_t>(seg.nbytes);
      }
      copy_engine_push(raw_send_stream, ce_dsts_.data(), ce_srcs_.data(), ce_sizes_.data(), seg_count);
    }

    if (!plan.remote_notify_ranks.empty()) {
      uint64_t* local_epoch_staging = local_ws->epoch_staging_ptr(buf_idx_, s);
      stream_write_value64(reinterpret_cast<CUstream>(raw_send_stream), local_epoch_staging, e);

      void* sig_dsts[kMaxLsaRanks];
      const void* sig_srcs[kMaxLsaRanks];
      size_t sig_sizes[kMaxLsaRanks];
      size_t notify_count = 0;
      for (int dst_step = 0; dst_step < plan.world_size - 1; ++dst_step) {
        const int dst_r = (plan.rank + 1 + dst_step) % plan.world_size;
        if ((remote_notify_mask & static_cast<uint8_t>(1u << dst_r)) == 0u) {
          continue;
        }
        sig_dsts[notify_count] = SymmWorkspace::data_ready_epoch_ptr(ctx_->peer_workspace(dst_r), buf_idx_, s, plan.rank);
        sig_srcs[notify_count] = local_epoch_staging;
        sig_sizes[notify_count] = sizeof(uint64_t);
        ++notify_count;
      }
      copy_engine_push(raw_send_stream, sig_dsts, sig_srcs, sig_sizes, notify_count);
    }
  } else {
    std::array<const void*, kMaxDataGroups> input_ptrs = {nullptr, nullptr, nullptr};
    for (int g = 0; g < num_groups; ++g) {
      input_ptrs[static_cast<size_t>(g)] = inputs[static_cast<size_t>(g)].data_ptr();
    }
    const void* input_lse_ptr = is_lse ? input_lse->data_ptr() : nullptr;
    int* kb_d_val = kernel_barrier.has_value() ? kernel_barrier->view().d_val : nullptr;

    uint8_t remote_wait_mask = 0u;
    if (sync_single_stream) {
      for (int src_r : plan.remote_wait_ranks) {
        remote_wait_mask |= static_cast<uint8_t>(1u << src_r);
      }
    }

    SendControlArgs ctrl{};
    ctrl.local_ws = local_ws;
    ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, s);
    ctrl.macro_chunk_cta_count = macro_chunk_notify ? local_ws->macro_chunk_cta_count_base_ptr(buf_idx_, s) : nullptr;
    ctrl.kernel_barrier_d_val = kb_d_val;
    ctrl.epoch = e;
    ctrl.prev_epoch = (e > num_slots_u64) ? (e - num_slots_u64) : 0ULL;
    ctrl.timeout_ms = static_cast<uint64_t>(debug_wait_timeout_ms);
    ctrl.buf_idx = buf_idx_;
    ctrl.slot_idx = s;
    ctrl.self_rank = plan.rank;
    ctrl.remote_notify_mask = remote_notify_mask;
    ctrl.wait_release_mask = (fuse_phase_d_in_kernel && e > num_slots_u64) ? reduce_phase_d_wait_mask : 0u;
    ctrl.remote_wait_mask = remote_wait_mask;
    ctrl.is_reduce_phase = 1u;

    if (in_sc == eff_comm_sc) {
      const int send_max_ctas = async_op ? kDefaultCastSendMaxCtas : select_sync_cast_send_max_ctas(plan, device_num_sms_);
      launch_cast_tma_send(
          raw_send_stream,
          staged_descs.d_tasks,
          plan.chunk_tasks.size(),
          macro_chunk_notify ? staged_descs.d_macro_chunks : nullptr,
          macro_chunk_notify ? plan.send_macro_chunks.size() : 0,
          input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify,
          send_max_ctas);
    } else {
      const int send_max_ctas = async_op ? kDefaultReduceSendMaxCtas : std::min(device_num_sms_, kSyncReduceSendMaxCtas);
      launch_reduce_cast_send(
          raw_send_stream,
          staged_descs.d_tasks,
          plan.chunk_tasks.size(),
          macro_chunk_notify ? staged_descs.d_macro_chunks : nullptr,
          macro_chunk_notify ? plan.send_macro_chunks.size() : 0,
          input_ptrs,
          input_lse_ptr,
          to_symm_dtype(in_sc),
          to_symm_dtype(eff_comm_sc),
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify,
          send_max_ctas);
    }
  }

  slot_ev_sent_[s_idx].record(raw_send_stream);

  // ---------------------------------------------------------------------------
  // Phase F-I: Deferred Full-SM Epilogue, Single-Stream Fast Path, OR Streaming Dual-Stream Overlap
  // ---------------------------------------------------------------------------
  if (defer_epilogue) {
    DeferredReduceState& st = deferred_reduce_[s_idx];
    st.pending = true;
    st.epoch = e;
    st.done_ev_weak = done_ev;
    st.caller_cuda_stream = caller_stream;
    st.caller_raw_stream = caller_stream.stream();
    st.result_outputs = result_outputs;
    st.result_output_lse = result_output_lse;
    if (pre_staged_descriptors.has_value() && expected_pre_staged_bytes > 0) {
      st.keepalive_pre_staged = pre_staged_descriptors->buffer();
    } else {
      st.keepalive_pre_staged.reset();
    }
    st.d_splits = staged_descs.d_splits;
    st.num_splits = plan.reduce_splits.size();
    st.d_entries = staged_descs.d_entries;
    st.num_entries = plan.reduce_src_entries.size();
    st.local_slot_base = local_slot_base;
    st.num_groups = num_groups;
    st.out_num_tokens = plan.out_num_tokens;
    st.elems_per_token = elems_per_token;
    st.num_heads = plan.num_heads;
    st.head_dim = head_dim;
    st.group_base_units = extract_reduce_group_base_units(plan.local_reduce_layout, num_groups);
    st.macro_chunk_tokens = plan.reduce_macro_chunk_tokens;
    st.out_symm_dtype = to_symm_dtype(eff_out_sc);
    st.comm_symm_dtype = to_symm_dtype(eff_comm_sc);
    st.lse_symm_dtype = lse_symm_dtype;
    st.symm_op = symm_op;
    st.acc_reduce = acc_reduce;
    st.deterministic = deterministic;
    st.rank = plan.rank;
    st.debug_wait_timeout_ms = debug_wait_timeout_ms;
    st.num_remote_wait_ranks = plan.remote_wait_ranks.size();
    for (size_t i = 0; i < st.num_remote_wait_ranks; ++i) {
      st.remote_wait_ranks[i] = plan.remote_wait_ranks[i];
    }

    ctx_->acquire_slot_lease(buf_idx_);
    std::weak_ptr<bool> weak_alive = alive_token_;
    done_ev->set_deferred_wait_hook([this, weak_alive, target_epoch = e](cudaStream_t wait_stream, bool from_release) -> bool {
      auto locked_alive = weak_alive.lock();
      if (locked_alive == nullptr || !(*locked_alive)) {
        return false;
      }
      return this->flush_deferred_reduce_up_to(target_epoch, wait_stream, /*prefer_wait_stream_for_target=*/!from_release, from_release);
    });

    return std::make_tuple(std::move(result_outputs), std::move(result_output_lse), std::move(done_ev));
  }

  if (raw_reduce_exec_stream != raw_send_stream) {
    if (pre_staged_descriptors.has_value()) {
      slot_ev_in_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);
    } else {
      slot_ev_reduce_ready_[s_idx].wait(raw_reduce_exec_stream);
    }
  }
  last_reduce_epilogue_event_.wait_if_different_stream(raw_reduce_exec_stream);

  if (!plan.reduce_splits.empty() && plan.out_num_tokens > 0) {
    release_event_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);

    std::array<void*, kMaxDataGroups> output_ptrs = {nullptr, nullptr, nullptr};
    for (int g = 0; g < num_groups; ++g) {
      output_ptrs[static_cast<size_t>(g)] = result_outputs[static_cast<size_t>(g)].data_ptr();
    }
    void* output_lse_ptr = is_lse ? result_output_lse->data_ptr() : nullptr;
    const int reduce_max_ctas = async_op ? kDefaultReduceOwnerMaxCtas : (sync_single_stream ? device_num_sms_ : std::min(device_num_sms_, kSyncReduceOwnerMaxCtas));
    uint32_t* reduce_done_ctr = (plan.world_size > 1) ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, s) : nullptr;

    const std::array<uint32_t, kMaxDataGroups> reduce_group_base_units = extract_reduce_group_base_units(plan.local_reduce_layout, num_groups);
    launch_reduce_owner(
        raw_reduce_exec_stream,
        staged_descs.d_splits,
        plan.reduce_splits.size(),
        staged_descs.d_entries,
        plan.reduce_src_entries.size(),
        local_slot_base,
        local_ws,
        peer_ws_addrs_,
        reduce_done_ctr,
        output_ptrs,
        output_lse_ptr,
        num_groups,
        plan.out_num_tokens,
        elems_per_token,
        plan.num_heads,
        head_dim,
        reduce_group_base_units,
        plan.reduce_macro_chunk_tokens,
        to_symm_dtype(eff_out_sc),
        to_symm_dtype(eff_comm_sc),
        lse_symm_dtype,
        symm_op,
        acc_reduce,
        /*wait_per_chunk=*/!sync_single_stream,
        deterministic,
        buf_idx_,
        s,
        plan.rank,
        plan.world_size,
        e,
        static_cast<uint64_t>(debug_wait_timeout_ms),
        reduce_max_ctas);
    last_reduce_epilogue_event_.record(raw_reduce_exec_stream);
    if (plan.world_size > 1) {
      release_event_[s_idx].record(raw_reduce_exec_stream);
    }
  } else {
    slot_ev_sent_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);
    release_slot_on_stream(s, e, raw_reduce_exec_stream);
  }

  slot_ev_sent_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);

  done_ev->record(raw_reduce_exec_stream);
  if (!async_op && caller_stream.stream() != raw_reduce_exec_stream) {
    done_ev->wait(caller_stream.stream());
  }

  return std::make_tuple(std::move(result_outputs), std::move(result_output_lse), std::move(done_ev));
}

} // namespace magi_attn_comm::grpcoll_symm
