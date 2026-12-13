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

uint8_t make_peer_mask(const int* ranks, size_t count) noexcept {
  uint8_t mask = 0u;
  for (size_t i = 0; i < count; ++i) {
    mask |= static_cast<uint8_t>(1u << ranks[i]);
  }
  return mask;
}

uint8_t make_peer_mask(const std::vector<int>& ranks) noexcept {
  return make_peer_mask(ranks.data(), ranks.size());
}

uint8_t make_all_remote_peers_mask(int world_size, int self_rank) noexcept {
  return world_size <= 1 ? 0u : static_cast<uint8_t>(((1u << world_size) - 1u) & ~(1u << self_rank));
}

int get_stream_device(cudaStream_t stream) {
  int stream_dev = -1;
  if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread) {
    CUDA_RUNTIME_CHECK(cudaGetDevice(&stream_dev));
  } else {
    CUDA_RUNTIME_CHECK(cudaStreamGetDevice(stream, &stream_dev));
  }
  return stream_dev;
}

void assert_stream_not_capturing(cudaStream_t stream, const char* op_name) {
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RUNTIME_CHECK(cudaStreamIsCapturing(stream, &capture_status));
  SYMM_HOST_ASSERT(capture_status == cudaStreamCaptureStatusNone, std::string("grpcoll_symm ") + op_name + " does not support CUDA Graph stream capture");
}

void assert_current_device_matches(int dev_id) {
  int current_dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&current_dev));
  SYMM_HOST_ASSERT(
      current_dev == dev_id, "Current CUDA device (" + std::to_string(current_dev) + ") does not match SymmContext device_id (" + std::to_string(dev_id) + ")");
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

size_t validate_input_group_tensor(const at::Tensor& x, int g, int dev_id, size_t expected_tb) {
  const std::string prefix = "input[" + std::to_string(g) + "]";
  SYMM_HOST_ASSERT(x.defined() && x.is_cuda() && x.get_device() == dev_id, prefix + " must be a defined CUDA tensor on SymmContext device");
  SYMM_HOST_ASSERT(is_supported_cast_data_dtype(x.scalar_type()), prefix + " dtype must be one of bf16, fp16, fp32, fp64");
  SYMM_HOST_ASSERT(x.is_contiguous(), prefix + " must be contiguous");

  const size_t tb = compute_tensor_token_bytes(x);
  SYMM_HOST_ASSERT(tb > 0 && tb % kDataUnitBytes == 0, prefix + " per-token byte size (" + std::to_string(tb) + ") must be divisible by 16");
  SYMM_HOST_ASSERT(tb == expected_tb, prefix + " per-token byte size does not match plan.input_tb");
  SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(x.data_ptr()) % kDataUnitBytes == 0, prefix + " data_ptr must be 16-byte aligned");
  return tb;
}

at::ScalarType validate_output_groups(const std::vector<at::Tensor>& outs, const std::vector<at::Tensor>& ins, int dev_id, size_t min_out_tokens, bool is_reduce) {
  SYMM_HOST_ASSERT(outs.size() == ins.size(), "outputs group count must equal inputs group count");
  const at::ScalarType eff_out_sc = is_reduce ? outs[0].scalar_type() : ins[0].scalar_type();
  if (is_reduce) {
    SYMM_HOST_ASSERT(is_supported_cast_data_dtype(eff_out_sc), "output dtype must be one of bf16, fp16, fp32, fp64");
  }
  for (size_t g = 0; g < outs.size(); ++g) {
    const at::Tensor& out_g = outs[g];
    const at::Tensor& in_g = ins[g];
    const std::string prefix = "output[" + std::to_string(g) + "]";
    SYMM_HOST_ASSERT(out_g.defined() && out_g.is_cuda() && out_g.get_device() == dev_id, prefix + " must be a defined CUDA tensor on SymmContext device");
    if (is_reduce) {
      SYMM_HOST_ASSERT(out_g.scalar_type() == eff_out_sc, "group_reduce requires identical dtype across all output groups");
    } else {
      SYMM_HOST_ASSERT(out_g.scalar_type() == in_g.scalar_type(), prefix + " dtype must match input dtype");
    }
    SYMM_HOST_ASSERT(out_g.dim() == in_g.dim() && out_g.is_contiguous(), prefix + " must be contiguous with same rank as input");
    SYMM_HOST_ASSERT(out_g.sizes().slice(1) == in_g.sizes().slice(1), prefix + " trailing shape must match input trailing shape");
    if (is_reduce) {
      SYMM_HOST_ASSERT(out_g.size(0) == outs[0].size(0), "group_reduce requires identical token count across all output groups");
    }
    SYMM_HOST_ASSERT(
        out_g.size(0) >= static_cast<int64_t>(min_out_tokens),
        prefix + ".size(0) (" + std::to_string(out_g.size(0)) + ") must be >= plan.out_num_tokens (" + std::to_string(min_out_tokens) + ")");
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(out_g.data_ptr()) % kDataUnitBytes == 0, prefix + " data_ptr must be 16-byte aligned");
  }
  return eff_out_sc;
}

void validate_lse_tensor(const at::Tensor& lse, const TransferPlan& plan, int dev_id, std::optional<at::ScalarType> match_input_dtype = std::nullopt) {
  const bool is_out = match_input_dtype.has_value();
  const bool exact_tokens = !is_out && (plan.kind == TransferPlanKind::kCast);
  const size_t expected_tokens = is_out ? plan.out_num_tokens : plan.in_num_tokens;
  const std::string label(is_out ? "output_lse" : "input_lse");
  SYMM_HOST_ASSERT(lse.defined() && lse.is_cuda() && lse.get_device() == dev_id, label + " must be a defined CUDA tensor on SymmContext device");
  if (is_out) {
    SYMM_HOST_ASSERT(lse.scalar_type() == *match_input_dtype, label + " dtype must match input_lse dtype");
  }
  SYMM_HOST_ASSERT(lse.dim() == 2 && lse.is_contiguous(), label + " must be a 2D contiguous tensor");
  if (!is_out) {
    SYMM_HOST_ASSERT(lse.scalar_type() == at::kFloat || lse.scalar_type() == at::kDouble, label + " dtype must be float32 or float64");
    SYMM_HOST_ASSERT(static_cast<size_t>(lse.element_size()) == plan.lse_elem_bytes, label + " element size does not match plan.lse_elem_bytes");
  }
  const bool rows_ok = exact_tokens ? (static_cast<size_t>(lse.size(0)) == expected_tokens) : (lse.size(0) >= static_cast<int64_t>(expected_tokens));
  SYMM_HOST_ASSERT(
      rows_ok && static_cast<size_t>(lse.size(1)) == plan.num_heads,
      label + (exact_tokens ? " shape must equal [" : " shape must satisfy [>= ") + (is_out ? "plan.out_num_tokens" : "plan.in_num_tokens") + ", plan.num_heads]");
  SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(lse.data_ptr()) % plan.lse_elem_bytes == 0, label + " data_ptr must be aligned to sizeof(LseT)");
}

using GroupSizes = std::array<size_t, kMaxDataGroups>;
using OptKb = std::optional<magi_attn_ext::KernelBarrier>;

void validate_kernel_barrier(const OptKb& kernel_barrier, int dev_id) {
  if (kernel_barrier.has_value()) {
    SYMM_HOST_ASSERT(
        kernel_barrier->buffer.defined() && kernel_barrier->buffer.is_cuda() && kernel_barrier->buffer.get_device() == dev_id,
        "kernel_barrier buffer must reside on SymmContext device");
  }
}

void validate_plan_and_timeout(const TransferPlan& plan, TransferPlanKind expected_kind, const char* op_name, const SymmContext& ctx, int64_t timeout_ms, size_t n_in) {
  SYMM_HOST_ASSERT(
      plan.kind == expected_kind,
      std::string("SymmBuffer::") + op_name + " requires TransferPlanKind::" + (expected_kind == TransferPlanKind::kCast ? "kCast" : "kReduce"));
  SYMM_HOST_ASSERT(plan.rank == ctx.group_rank() && plan.world_size == ctx.group_size(), "TransferPlan (rank, world_size) does not match SymmContext");
  SYMM_HOST_ASSERT(
      timeout_ms >= 0 && static_cast<uint64_t>(timeout_ms) <= kMaxDebugWaitTimeoutMs,
      "debug_wait_timeout_ms must be within [0, " + std::to_string(kMaxDebugWaitTimeoutMs) + "], got " + std::to_string(timeout_ms));
  const int num_groups = static_cast<int>(n_in);
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups && num_groups == plan.num_groups, "inputs group count must be in [1, 3] and match plan.num_groups");
}

GroupSizes compute_and_validate_group_tb(const GroupSizes& elems_per_token, int num_groups, size_t elem_bytes, const GroupSizes& plan_tb, const char* field_name) {
  std::array<size_t, kMaxDataGroups> out = {0, 0, 0};
  const std::string label(field_name);
  for (int g = 0; g < num_groups; ++g) {
    const size_t elems_g = elems_per_token[static_cast<size_t>(g)];
    SYMM_HOST_ASSERT(elems_g <= std::numeric_limits<size_t>::max() / elem_bytes, label + " byte size overflow");
    const size_t tb_g = elems_g * elem_bytes;
    const std::string idx_label = label + "[" + std::to_string(g) + "]";
    SYMM_HOST_ASSERT(tb_g > 0 && tb_g % kDataUnitBytes == 0, idx_label + " (" + std::to_string(tb_g) + ") must be > 0 and divisible by 16");
    SYMM_HOST_ASSERT(tb_g == plan_tb[static_cast<size_t>(g)], idx_label + " does not match plan." + label);
    out[static_cast<size_t>(g)] = tb_g;
  }
  return out;
}

template <typename T>
size_t checked_vec_bytes(const std::vector<T>& vec, const char* overflow_msg) {
  SYMM_HOST_ASSERT(vec.size() <= std::numeric_limits<size_t>::max() / sizeof(T), overflow_msg);
  return vec.size() * sizeof(T);
}

PlanDescriptorBytes compute_plan_descriptor_bytes(const TransferPlan& plan, const char* total_overflow_msg) {
  const PlanDescriptorBytes b{
      checked_vec_bytes(plan.chunk_tasks, "chunk_tasks byte size overflow"),
      checked_vec_bytes(plan.send_macro_chunks, "send_macro_chunks byte size overflow"),
      checked_vec_bytes(plan.reduce_splits, "reduce_splits byte size overflow"),
      checked_vec_bytes(plan.reduce_src_entries, "reduce_src_entries byte size overflow"),
      checked_vec_bytes(plan.mm_chunk_tasks, "mm_chunk_tasks byte size overflow"),
      checked_vec_bytes(plan.mm_reduce_splits, "mm_reduce_splits byte size overflow"),
      checked_vec_bytes(plan.direct_chunk_tasks, "direct_chunk_tasks byte size overflow")};
  size_t acc = 0;
  for (size_t sz : {b.tasks, b.macro_chunks, b.splits, b.entries, b.mm_tasks, b.mm_splits, b.direct_tasks}) {
    SYMM_HOST_ASSERT(sz <= std::numeric_limits<size_t>::max() - acc, total_overflow_msg);
    acc += sz;
  }
  return b;
}

size_t grow_staging_capacity(size_t cur_cap, size_t nbytes) noexcept {
  const size_t doubled = cur_cap <= (std::numeric_limits<size_t>::max() / 2) ? cur_cap * 2 : std::numeric_limits<size_t>::max();
  return std::max(doubled, align_up(nbytes, kSlotAlignBytes));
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
    if (static_cast<uint64_t>(plan.total_send_tokens) * bytes_per_tok <= static_cast<uint64_t>(plan.chunk_tasks.size()) * (kMaxTmaChunkBytes / 2)) {
      return std::min(device_num_sms, kSyncSinglePeerCastSendMaxCtas);
    }
  }
  return std::min(device_num_sms, kSyncCastSendMaxCtas);
}

std::vector<int64_t> make_token_replaced_shape(const at::Tensor& proto, size_t num_tokens) {
  std::vector<int64_t> sizes(proto.sizes().begin(), proto.sizes().end());
  sizes[0] = static_cast<int64_t>(num_tokens);
  return sizes;
}

std::vector<at::Tensor> allocate_group_outputs(const std::vector<at::Tensor>& inputs, size_t out_num_tokens, std::optional<at::ScalarType> override_dt = std::nullopt) {
  std::vector<at::Tensor> allocated_outputs;
  allocated_outputs.reserve(inputs.size());
  for (const at::Tensor& in_g : inputs) {
    const auto opts = override_dt.has_value() ? in_g.options().dtype(*override_dt) : in_g.options();
    at::Tensor allocated = at::empty(make_token_replaced_shape(in_g, out_num_tokens), opts);
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(allocated.data_ptr()) % kDataUnitBytes == 0, "Internally allocated output tensor is not 16-byte aligned");
    allocated_outputs.push_back(std::move(allocated));
  }
  return allocated_outputs;
}

void record_tensors_on_stream(
    const std::vector<at::Tensor>& tensors,
    const std::optional<at::Tensor>& opt_lse,
    const at::cuda::CUDAStream& stream,
    const OptKb& opt_kb = std::nullopt) {
  for (const at::Tensor& t : tensors) {
    t.record_stream(stream);
  }
  if (opt_lse.has_value()) {
    opt_lse->record_stream(stream);
  }
  if (opt_kb.has_value()) {
    opt_kb->buffer.record_stream(stream);
  }
}

std::array<const void*, kMaxDataGroups> extract_const_data_ptrs(const std::vector<at::Tensor>& tensors) {
  std::array<const void*, kMaxDataGroups> ptrs = {nullptr, nullptr, nullptr};
  for (size_t g = 0; g < tensors.size(); ++g) {
    ptrs[g] = tensors[g].data_ptr();
  }
  return ptrs;
}

std::array<void*, kMaxDataGroups> extract_mutable_data_ptrs(const std::vector<at::Tensor>& tensors, int num_groups) {
  std::array<void*, kMaxDataGroups> ptrs = {nullptr, nullptr, nullptr};
  for (int g = 0; g < num_groups; ++g) {
    ptrs[static_cast<size_t>(g)] = tensors[static_cast<size_t>(g)].data_ptr();
  }
  return ptrs;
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

std::optional<at::Tensor> resolve_output_lse(bool has_lse, const std::optional<at::Tensor>& out_lse, const std::optional<at::Tensor>& in_lse, const TransferPlan& p) {
  if (!has_lse) {
    return std::nullopt;
  }
  return out_lse.has_value() ? *out_lse : at::empty({static_cast<int64_t>(p.out_num_tokens), static_cast<int64_t>(p.num_heads)}, in_lse->options());
}

void finalize_done_event(const std::shared_ptr<PooledCudaEvent>& done_ev, cudaStream_t exec_stream, cudaStream_t caller_raw_stream, bool async_op) {
  done_ev->record(exec_stream);
  if (!async_op && caller_raw_stream != exec_stream) {
    done_ev->wait(caller_raw_stream);
  }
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
    slot_stride_bytes_ = (ctx_->data_window_size(buf_idx_) / static_cast<size_t>(num_slots_)) & ~(kSlotAlignBytes - 1);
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

      CUDA_RUNTIME_CHECK(cudaMalloc(&slot_staging_[idx].dev_ptr, kInitialDescriptorStagingBytes));
      slot_staging_[idx].capacity_bytes = kInitialDescriptorStagingBytes;
      (void)append_pinned_staging(kInitialDescriptorStagingBytes);
    }

    ce_dsts_.reserve(64);
    ce_srcs_.reserve(64);
    ce_sizes_.reserve(64);
  } catch (...) {
    release_buffer_resources(/*strict=*/false);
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

void SymmBuffer::assert_no_active_zero_copy_slots(const char* action_prefix, const char* suffix) const {
  for (int s = 0; s < num_slots_; ++s) {
    const size_t idx = static_cast<size_t>(s);
    SYMM_HOST_ASSERT(
        !slot_in_use_[idx],
        std::string(action_prefix) + " (buf_idx=" + std::to_string(buf_idx_) + ") while zero-copy slot " + std::to_string(s) +
            " (epoch=" + std::to_string(slot_active_epoch_[idx]) + ") is still in use" + suffix);
  }
}

void SymmBuffer::release_buffer_resources(bool strict) {
  const auto check_or_ignore = [strict](cudaError_t err) {
    if (strict) {
      CUDA_RUNTIME_CHECK(err);
    } else if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
      (void)cudaGetLastError();
    }
  };
  if (alive_token_ != nullptr) {
    *alive_token_ = false;
  }
  last_reduce_epilogue_event_.release();
  direct_pool_consumed_event_.release();
  for (auto& pinned_entry : pinned_staging_pool_) {
    if (strict && pinned_entry.h2d_done_event.valid() && pinned_entry.h2d_done_event.is_recorded()) {
      pinned_entry.h2d_done_event.synchronize();
    }
    pinned_entry.h2d_done_event.release();
    if (pinned_entry.pinned_ptr != nullptr) {
      check_or_ignore(cudaFreeHost(pinned_entry.pinned_ptr));
      pinned_entry.pinned_ptr = nullptr;
    }
    pinned_entry.capacity_bytes = 0;
  }
  pinned_staging_pool_.clear();

  for (int s = 0; s < num_slots_; ++s) {
    const size_t idx = static_cast<size_t>(s);
    slot_ev_sent_[idx].release();
    slot_ev_reduce_ready_[idx].release();
    slot_ev_in_[idx].release();
    release_event_[idx].release();
    recv_ready_event_[idx].release();
    deferred_reduce_[idx] = DeferredReduceState{};
    if (slot_staging_[idx].dev_ptr != nullptr) {
      check_or_ignore(cudaFree(slot_staging_[idx].dev_ptr));
      slot_staging_[idx] = {};
    }
    slot_in_use_[idx] = false;
    slot_prev_used_multimem_[idx] = false;
    slot_prev_used_direct_symm_out_[idx] = false;
    slot_active_epoch_[idx] = 0;
  }
  if (ctx_ != nullptr) {
    ctx_->detach_buffer(buf_idx_, num_slots_, epoch_);
  }
}

void SymmBuffer::destroy_impl(bool from_dtor) {
  if (destroyed_) {
    return;
  }
  if (!from_dtor) {
    assert_no_active_zero_copy_slots("Cannot destroy SymmBuffer", "; call work.release() before releasing buffer");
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

  release_buffer_resources(/*strict=*/!from_dtor);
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

  const size_t target_win = align_up(std::max<size_t>(kWinAlignBytes, slots_u * aligned_slot), kSlotAlignBytes);
  if (target_win > ctx_->data_window_size(buf_idx_)) {
    assert_no_active_zero_copy_slots("Cannot grow symmetric data window");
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

  if (align_up(min_bytes, kSlotAlignBytes) > ctx_->direct_output_pool_size(buf_idx_)) {
    assert_no_active_zero_copy_slots("Cannot grow symmetric direct output pool");
    flush_all_deferred_reduces(/*from_release=*/false);
  }
  at::Tensor pool = ctx_->ensure_direct_output_pool(buf_idx_, min_bytes);
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  direct_pool_consumed_event_.wait_if_different_stream(at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id)).stream());
  return pool;
}

void SymmBuffer::mark_direct_output_pool_consumed(std::optional<cudaStream_t> stream) {
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t target_stream = stream.has_value() ? *stream : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id)).stream();
  if (stream.has_value()) {
    const int stream_dev = get_stream_device(target_stream);
    SYMM_HOST_ASSERT(
        stream_dev == dev_id,
        "mark_direct_output_pool_consumed stream device (" + std::to_string(stream_dev) + ") does not match SymmContext device_id (" + std::to_string(dev_id) + ")");
  }
  direct_pool_consumed_event_.record(target_stream);
}

at::cuda::CUDAStream SymmBuffer::enter_collective_stream(const TransferPlan& p, TransferPlanKind kind, const char* op, int64_t timeout_ms, size_t n_in) const {
  const int dev_id = ctx_->device_id();
  assert_current_device_matches(dev_id);
  at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  assert_stream_not_capturing(caller_stream.stream(), op);
  validate_plan_and_timeout(p, kind, op, *ctx_, timeout_ms, n_in);
  return caller_stream;
}

void SymmBuffer::run_reduce_epilogue(
    cudaStream_t s,
    const ReduceEpilogueParams& ep,
    const TensorVec& outs,
    const OptTensor& lse,
    bool wait_chunk,
    bool wait_empty,
    int ctas) {
  if (ep.use_direct_symm_out) {
    release_slot_on_stream(ep.slot_idx, ep.epoch, s);
    return;
  }

  const size_t s_idx = static_cast<size_t>(ep.slot_idx);
  const bool has_work = ep.out_num_tokens > 0 && (ep.use_multimem ? ep.num_mm_splits > 0 : ep.num_splits > 0);
  if (!has_work) {
    if (ep.use_multimem) {
      SYMM_HOST_ASSERT(ep.num_remote_wait_ranks == 0, "Empty deferred multimem reduce cannot have remote wait ranks");
    } else if (wait_empty) {
      slot_ev_sent_[s_idx].wait_if_different_stream(s);
    }
    release_slot_on_stream(ep.slot_idx, ep.epoch, s);
    return;
  }

  const int ws = ctx_->group_size();
  SymmWorkspace* local_ws = ctx_->local_workspace();
  uint32_t* cta_done = ws > 1 ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, ep.slot_idx) : nullptr;
  const auto out_ptrs = extract_mutable_data_ptrs(outs, ep.num_groups);
  const uint64_t timeout_u64 = static_cast<uint64_t>(ep.debug_wait_timeout_ms);
  release_event_[s_idx].wait_if_different_stream(s);

  if (ep.use_multimem) {
    launch_reduce_multimem(
        s,
        ep.d_mm_splits,
        ep.num_mm_splits,
        ep.mc_slot_base,
        ep.local_slot_base,
        local_ws,
        peer_ws_addrs_,
        cta_done,
        out_ptrs,
        ep.num_groups,
        ep.out_num_tokens,
        ep.elems_per_token,
        ep.mm_group_base_units,
        ep.mm_unicast_group_base_units,
        ep.out_symm_dtype,
        ep.comm_symm_dtype,
        ep.acc_reduce,
        make_peer_mask(ep.remote_wait_ranks.data(), ep.num_remote_wait_ranks),
        buf_idx_,
        ep.slot_idx,
        ep.rank,
        ws,
        ep.epoch,
        timeout_u64,
        ctas);
  } else {
    launch_reduce_owner(
        s,
        ep.d_splits,
        ep.num_splits,
        ep.d_entries,
        ep.num_entries,
        ep.local_slot_base,
        local_ws,
        peer_ws_addrs_,
        cta_done,
        out_ptrs,
        lse.has_value() ? lse->data_ptr() : nullptr,
        ep.num_groups,
        ep.out_num_tokens,
        ep.elems_per_token,
        ep.num_heads,
        ep.head_dim,
        ep.group_base_units,
        ep.macro_chunk_tokens,
        ep.out_symm_dtype,
        ep.comm_symm_dtype,
        ep.lse_symm_dtype,
        ep.symm_op,
        ep.acc_reduce,
        wait_chunk,
        ep.deterministic,
        buf_idx_,
        ep.slot_idx,
        ep.rank,
        ws,
        ep.epoch,
        timeout_u64,
        ctas);
  }
  last_reduce_epilogue_event_.record(s);
  if (ws > 1) {
    release_event_[s_idx].record(s);
  }
}

SymmBuffer::ReduceReturnTuple SymmBuffer::commit_deferred(
    const at::cuda::CUDAStream& cs,
    const OptPreStaged& pre,
    const ReduceEpilogueParams& ep,
    TensorVec outs,
    OptTensor lse,
    SharedEvent ev) {
  DeferredReduceState& st = deferred_reduce_[static_cast<size_t>(ep.slot_idx)];
  st.pending = true;
  st.done_ev_weak = ev;
  st.caller_cuda_stream = cs;
  st.caller_raw_stream = cs.stream();
  st.result_outputs = outs;
  st.result_output_lse = lse;
  st.keepalive_pre_staged = (pre.has_value() && pre->total_bytes() > 0) ? OptTensor(pre->buffer()) : std::nullopt;
  st.ep = ep;

  ctx_->acquire_slot_lease(buf_idx_);
  std::weak_ptr<bool> weak_alive = alive_token_;
  ev->set_deferred_wait_hook([this, weak_alive, target_epoch = ep.epoch](cudaStream_t wait_stream, bool from_release) -> bool {
    auto locked_alive = weak_alive.lock();
    return locked_alive != nullptr && *locked_alive &&
        this->flush_deferred_reduce_up_to(target_epoch, wait_stream, /*prefer_wait_stream_for_target=*/!from_release, from_release);
  });
  return std::make_tuple(std::move(outs), std::move(lse), std::move(ev));
}

bool SymmBuffer::flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool from_release) {
  const size_t s_idx = static_cast<size_t>(slot_idx);
  DeferredReduceState& st = deferred_reduce_[s_idx];
  if (!st.pending || destroyed_ || ctx_ == nullptr || ctx_->is_closed()) {
    return false;
  }

  const int dev_id = ctx_->device_id();
  bool use_wait_stream = false;
  if (prefer_wait_stream && get_stream_device(wait_stream) == dev_id) {
    assert_stream_not_capturing(wait_stream, "deferred group_reduce wait");
    use_wait_stream = true;
  }

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t exec_stream = use_wait_stream ? wait_stream : ctx_->reduce_stream().stream();

  if (exec_stream != st.caller_raw_stream) {
    slot_ev_in_[s_idx].wait(exec_stream);
  }
  slot_ev_sent_[s_idx].wait_if_different_stream(exec_stream);
  last_reduce_epilogue_event_.wait_if_different_stream(exec_stream);

  SymmWorkspace* local_ws = ctx_->local_workspace();
  if (!st.ep.use_multimem && st.ep.num_remote_wait_ranks > 0) {
    const size_t n_wait = st.ep.num_remote_wait_ranks;
    const uint64_t* wait_addrs[kMaxLsaRanks];
    int wait_peers[kMaxLsaRanks];
    for (size_t i = 0; i < n_wait; ++i) {
      wait_peers[i] = st.ep.remote_wait_ranks[i];
      wait_addrs[i] = local_ws->data_ready_epoch_ptr(buf_idx_, slot_idx, wait_peers[i]);
    }
    const uint64_t t_ms = static_cast<uint64_t>(st.ep.debug_wait_timeout_ms);
    launch_signal_wait_gate(
        exec_stream, wait_addrs, wait_peers, static_cast<int>(n_wait), st.ep.rank, buf_idx_, slot_idx, "reduce_deferred_data_ready", st.ep.epoch, t_ms);
  }

  const auto c10_dev = static_cast<c10::DeviceIndex>(dev_id);
  at::cuda::CUDAStream exec_cuda_stream = !use_wait_stream
      ? ctx_->reduce_stream()
      : ((exec_stream == st.caller_raw_stream && st.caller_cuda_stream.has_value())
             ? *st.caller_cuda_stream
             : (exec_stream == nullptr ? at::cuda::getDefaultCUDAStream(c10_dev) : at::cuda::getStreamFromExternal(exec_stream, c10_dev)));

  if (st.keepalive_pre_staged.has_value()) {
    st.keepalive_pre_staged->record_stream(exec_cuda_stream);
  }
  if (!use_wait_stream || exec_stream != st.caller_raw_stream) {
    record_tensors_on_stream(st.result_outputs, st.result_output_lse, exec_cuda_stream);
  }

  const int max_ctas = use_wait_stream ? device_num_sms_ : (st.ep.use_multimem ? kDefaultReduceMultimemMaxCtas : kDefaultReduceOwnerMaxCtas);
  run_reduce_epilogue(exec_stream, st.ep, st.result_outputs, st.result_output_lse, false, false, max_ctas);
  const bool ran_kernel =
      !st.ep.use_direct_symm_out && (st.ep.use_multimem ? (st.ep.num_mm_splits > 0 && st.ep.out_num_tokens > 0) : (st.ep.num_splits > 0 && st.ep.out_num_tokens > 0));
  if (!ran_kernel) {
    last_reduce_epilogue_event_.record(exec_stream);
  }
  if (auto locked_done = st.done_ev_weak.lock()) {
    locked_done->clear_deferred_wait_hook();
    if (!from_release) {
      locked_done->record(exec_stream);
    }
  }

  st = DeferredReduceState{};
  ctx_->release_slot_lease(buf_idx_);
  return use_wait_stream;
}

bool SymmBuffer::flush_deferred_reduce_up_to(uint64_t target_epoch, cudaStream_t target_wait_stream, bool prefer_wait_stream_for_target, bool from_release) {
  std::array<std::pair<uint64_t, int>, kMaxSlots> pending_list{};
  size_t count = 0;
  for (int s = 0; s < num_slots_; ++s) {
    const auto& st = deferred_reduce_[static_cast<size_t>(s)];
    if (st.pending && st.ep.epoch <= target_epoch) {
      pending_list[count++] = {st.ep.epoch, s};
    }
  }
  if (count == 0) {
    return false;
  }
  for (size_t i = 1; i < count; ++i) {
    const auto item = pending_list[i];
    size_t j = i;
    for (; j > 0 && item < pending_list[j - 1]; --j) {
      pending_list[j] = pending_list[j - 1];
    }
    pending_list[j] = item;
  }

  bool target_ran_on_wait_stream = false;
  for (size_t i = 0; i < count; ++i) {
    const bool is_target = (pending_list[i].first == target_epoch);
    const bool ran_on_wait =
        flush_deferred_reduce_slot(pending_list[i].second, is_target ? target_wait_stream : nullptr, is_target && prefer_wait_stream_for_target, from_release);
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
  assert_stream_not_capturing(at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id)).stream(), "upload_plan_descriptors");

  SYMM_HOST_ASSERT(plan.plan_id != 0, "TransferPlan must be produced by compile_group_cast_plan or compile_group_reduce_plan");
  SYMM_HOST_ASSERT(plan.rank == ctx_->group_rank() && plan.world_size == ctx_->group_size(), "TransferPlan (rank, world_size) does not match SymmContext");

  const PlanDescriptorBytes b = compute_plan_descriptor_bytes(plan, "Total plan descriptor byte size overflow");
  const std::array<std::pair<const void*, size_t>, 7> sections = {
      {{plan.chunk_tasks.data(), b.tasks},
       {plan.send_macro_chunks.data(), b.macro_chunks},
       {plan.reduce_splits.data(), b.splits},
       {plan.reduce_src_entries.data(), b.entries},
       {plan.mm_chunk_tasks.data(), b.mm_tasks},
       {plan.mm_reduce_splits.data(), b.mm_splits},
       {plan.direct_chunk_tasks.data(), b.direct_tasks}}};
  for (const auto& [ptr, nbytes] : sections) {
    (void)ptr;
    SYMM_HOST_ASSERT(nbytes % 16 == 0, "Packed plan descriptor sections must be 16-byte aligned");
  }

  const size_t total_bytes = b.total();
  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  c10::cuda::CUDAStreamGuard stream_guard(comm_stream);

  const auto dev_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, dev_id);
  at::Tensor dev_buf = at::empty({static_cast<int64_t>(total_bytes)}, dev_opts);
  std::shared_ptr<PooledCudaEvent> upload_done_ev = nullptr;
  if (total_bytes > 0) {
    const auto host_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCPU).pinned_memory(true);
    at::Tensor host_pinned = at::empty({static_cast<int64_t>(total_bytes)}, host_opts);
    auto* dst_host = static_cast<uint8_t*>(host_pinned.data_ptr());
    size_t cursor = 0;
    for (const auto& [src_ptr, nbytes] : sections) {
      if (nbytes > 0) {
        std::memcpy(dst_host + cursor, src_ptr, nbytes);
        cursor += nbytes;
      }
    }
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(dev_buf.data_ptr()) % kDataUnitBytes == 0, "Uploaded plan descriptor tensor must be 16-byte aligned");
    dev_buf.copy_(host_pinned, /*non_blocking=*/true);
    upload_done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
    upload_done_ev->record(comm_stream.stream());
  }
  return PreStagedDescriptors(std::move(dev_buf), std::move(upload_done_ev), buffer_instance_id_, plan.plan_id, dev_id, plan.kind, b);
}

void SymmBuffer::validate_pre_staged_descriptors(const PreStagedDescriptors& staged, const TransferPlan& plan, const PlanDescriptorBytes& expected, int dev_id) const {
  const bool is_reduce = (plan.kind == TransferPlanKind::kReduce);
  const char* op_name = is_reduce ? "group_reduce" : "group_cast";
  const char* kind_label = is_reduce ? "reduce" : "cast";
  SYMM_HOST_ASSERT(
      staged.buffer_instance_id() == buffer_instance_id_,
      "pre_staged_descriptors belongs to SymmBuffer instance " + std::to_string(staged.buffer_instance_id()) + ", expected " + std::to_string(buffer_instance_id_));
  SYMM_HOST_ASSERT(
      staged.plan_id() != 0 && staged.plan_id() == plan.plan_id,
      "pre_staged_descriptors plan_id (" + std::to_string(staged.plan_id()) + ") does not match TransferPlan plan_id (" + std::to_string(plan.plan_id) + ")");
  SYMM_HOST_ASSERT(
      staged.kind() == plan.kind && staged.device_id() == dev_id, std::string("pre_staged_descriptors kind or device_id does not match SymmBuffer::") + op_name);
  SYMM_HOST_ASSERT(staged.section_bytes() == expected, std::string("pre_staged_descriptors section sizes do not match ") + kind_label + " TransferPlan");
  const at::Tensor& desc = staged.buffer();
  SYMM_HOST_ASSERT(desc.defined() && desc.is_cuda() && desc.get_device() == dev_id, "pre_staged_descriptors must be a defined CUDA tensor on SymmContext device");
  SYMM_HOST_ASSERT(desc.dim() == 1 && desc.scalar_type() == at::kByte && desc.is_contiguous(), "pre_staged_descriptors must be a 1D contiguous uint8 tensor");
  const size_t total_expected = expected.total();
  SYMM_HOST_ASSERT(
      static_cast<size_t>(desc.numel()) == total_expected,
      "pre_staged_descriptors byte size (" + std::to_string(desc.numel()) + ") does not match " + kind_label + " TransferPlan (" + std::to_string(total_expected) +
          ")");
  if (total_expected > 0) {
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(desc.data_ptr()) % kDataUnitBytes == 0, "pre_staged_descriptors data_ptr must be 16-byte aligned");
  }
}

int SymmBuffer::prepare_next_slot() {
  const int s = static_cast<int>(epoch_ % static_cast<uint64_t>(num_slots_));
  const size_t s_idx = static_cast<size_t>(s);
  if (deferred_reduce_[s_idx].pending) {
    (void)flush_deferred_reduce_up_to(deferred_reduce_[s_idx].ep.epoch, nullptr, /*prefer_wait_stream_for_target=*/false, /*from_release=*/false);
  }
  SYMM_HOST_ASSERT(
      !slot_in_use_[s_idx],
      "Symmetric buffer slot " + std::to_string(s) + " (buf_idx=" + std::to_string(buf_idx_) + ") is still held by an unreleased zero-copy result from epoch " +
          std::to_string(slot_active_epoch_[s_idx]) + "; call work.release() before reusing slot");
  return s;
}

LsaPeerAddrs SymmBuffer::make_slot_peer_addrs(int world_size, size_t slot_byte_base) const {
  LsaPeerAddrs slot_peer_addrs{};
  for (int r = 0; r < world_size; ++r) {
    slot_peer_addrs.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_data_ptr(buf_idx_, r)) + slot_byte_base;
  }
  return slot_peer_addrs;
}

size_t SymmBuffer::append_pinned_staging(size_t cap_bytes) {
  PinnedStagingBuffer entry{};
  entry.h2d_done_event = ctx_->acquire_event();
  try {
    CUDA_RUNTIME_CHECK(cudaHostAlloc(&entry.pinned_ptr, cap_bytes, cudaHostAllocDefault));
  } catch (...) {
    entry.h2d_done_event.release();
    throw;
  }
  entry.capacity_bytes = cap_bytes;
  pinned_staging_pool_.push_back(std::move(entry));
  return pinned_staging_pool_.size() - 1;
}

size_t SymmBuffer::prepare_descriptor_staging(int slot, const OptPreStaged& pre, size_t dyn_bytes, const at::cuda::CUDAStream& s0, const at::cuda::CUDAStream* s1) {
  if (pre.has_value()) {
    if (pre->total_bytes() > 0) {
      pre->ensure_ready_on_stream(s0.stream());
      pre->buffer().record_stream(s0);
      if (s1 != nullptr && s1->stream() != s0.stream()) {
        pre->ensure_ready_on_stream(s1->stream());
        pre->buffer().record_stream(*s1);
      }
    }
    return 0;
  }
  reserve_descriptor_staging(slot, dyn_bytes, s0.stream());
  return dyn_bytes > 0 ? acquire_pinned_staging(dyn_bytes) : 0;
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
    const size_t new_cap = grow_staging_capacity(entry.capacity_bytes, nbytes);
    void* raw_pinned = nullptr;
    CUDA_RUNTIME_CHECK(cudaHostAlloc(&raw_pinned, new_cap, cudaHostAllocDefault));
    if (entry.pinned_ptr != nullptr) {
      const cudaError_t err = cudaFreeHost(entry.pinned_ptr);
      if (err != cudaSuccess) {
        (void)cudaFreeHost(raw_pinned);
        CUDA_RUNTIME_CHECK(err);
      }
    }
    entry.pinned_ptr = raw_pinned;
    entry.capacity_bytes = new_cap;
    return *first_idle_idx;
  }

  pinned_staging_pool_.reserve(pinned_staging_pool_.size() + 1);
  return append_pinned_staging(align_up(nbytes, kSlotAlignBytes));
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
  if (staging.dev_ptr != nullptr) {
    if (!release_event_[idx].query()) {
      release_event_[idx].synchronize();
    }
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(stream));
  }
  const size_t new_cap = grow_staging_capacity(staging.capacity_bytes, nbytes);
  void* raw_dev = nullptr;
  CUDA_RUNTIME_CHECK(cudaMalloc(&raw_dev, new_cap));
  if (staging.dev_ptr != nullptr) {
    const cudaError_t err = cudaFree(staging.dev_ptr);
    if (err != cudaSuccess) {
      (void)cudaFree(raw_dev);
      CUDA_RUNTIME_CHECK(err);
    }
  }
  staging.dev_ptr = raw_dev;
  staging.capacity_bytes = new_cap;
}

void SymmBuffer::stage_sections(
    int slot_idx,
    size_t pinned_idx,
    const DescriptorSection* secs,
    const void** out_ptrs,
    size_t count,
    cudaStream_t stream,
    const char* tag) {
  size_t total_bytes = 0;
  for (size_t i = 0; i < count; ++i) {
    out_ptrs[i] = nullptr;
    if (tag != nullptr) {
      SYMM_HOST_ASSERT(secs[i].nbytes % 16 == 0, std::string("Packed ") + tag + " descriptor sections must all be 16-byte aligned");
    }
    total_bytes += secs[i].nbytes;
  }
  if (total_bytes == 0) {
    return;
  }

  auto& staging = slot_staging_[static_cast<size_t>(slot_idx)];
  auto& pinned_entry = pinned_staging_pool_[pinned_idx];
  SYMM_HOST_ASSERT(total_bytes <= staging.capacity_bytes && total_bytes <= pinned_entry.capacity_bytes, "Descriptor staging capacity insufficient");

  auto* dst_pinned = static_cast<uint8_t*>(pinned_entry.pinned_ptr);
  auto* dst_dev = static_cast<uint8_t*>(staging.dev_ptr);
  size_t cursor = 0;
  for (size_t i = 0; i < count; ++i) {
    if (secs[i].nbytes > 0) {
      SYMM_HOST_ASSERT(secs[i].host_ptr != nullptr, secs[i].null_err_msg);
      std::memcpy(dst_pinned + cursor, secs[i].host_ptr, secs[i].nbytes);
      out_ptrs[i] = dst_dev + cursor;
      cursor += secs[i].nbytes;
    }
  }
  CUDA_RUNTIME_CHECK(cudaMemcpyAsync(staging.dev_ptr, pinned_entry.pinned_ptr, total_bytes, cudaMemcpyHostToDevice, stream));
  pinned_entry.h2d_done_event.record(stream);
}

void* SymmBuffer::stage_descriptors(int slot_idx, size_t pinned_idx, const void* host_src, size_t nbytes, cudaStream_t stream) {
  const DescriptorSection sec{host_src, nbytes, "stage_descriptors requires non-null host_src when nbytes > 0"};
  const void* out_ptr = nullptr;
  stage_sections(slot_idx, pinned_idx, &sec, &out_ptr, 1, stream);
  return const_cast<void*>(out_ptr);
}

void SymmBuffer::emit_wait_epoch(cudaStream_t s, uint64_t* const* addrs, const int* peers, size_t count, const SlotStepCtx& step, const char* phase, uint64_t target)
    const {
  if (count == 0) {
    return;
  }
  if (step.timeout_ms > 0) {
    const uint64_t* addrs_const[kMaxLsaRanks];
    for (size_t i = 0; i < count; ++i) {
      addrs_const[i] = addrs[i];
    }
    launch_debug_wait(s, addrs_const, peers, static_cast<int>(count), step.plan.rank, buf_idx_, step.slot_idx, phase, target, static_cast<uint64_t>(step.timeout_ms));
  }
  stream_wait_value64_batch(reinterpret_cast<CUstream>(s), addrs, count, target);
}

void SymmBuffer::emit_phase_d_credit_wait(cudaStream_t s, const SlotStepCtx& step, uint8_t wait_mask, bool fuse_in_kernel, bool wait_epilogue, const char* phase_name) {
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  if (step.epoch <= num_slots_u64) {
    return;
  }
  const size_t s_idx = static_cast<size_t>(step.slot_idx);
  slot_ev_sent_[s_idx].wait_if_different_stream(s);
  release_event_[s_idx].wait_if_different_stream(s);
  if (wait_epilogue) {
    last_reduce_epilogue_event_.wait_if_different_stream(s);
  }
  if (!fuse_in_kernel && wait_mask != 0u) {
    SymmWorkspace* local_ws = ctx_->local_workspace();
    uint64_t* rel_addrs[kMaxLsaRanks];
    int rel_peers[kMaxLsaRanks];
    size_t rel_count = 0;
    for (int r = 0; r < step.plan.world_size; ++r) {
      if ((wait_mask & static_cast<uint8_t>(1u << r)) != 0u) {
        rel_addrs[rel_count] = local_ws->released_from_ptr(buf_idx_, step.slot_idx, r);
        rel_peers[rel_count] = r;
        ++rel_count;
      }
    }
    emit_wait_epoch(s, rel_addrs, rel_peers, rel_count, step, phase_name, step.epoch - num_slots_u64);
  }
}

void SymmBuffer::emit_ce_send(
    const at::cuda::CUDAStream& exec_s,
    const SlotStepCtx& step,
    uint8_t mask,
    const CeSegList& segs,
    const DataConstPtrs& in_ptrs,
    const void* lse) {
  cudaStream_t raw_stream = exec_s.stream();
  if (step.kb.has_value()) {
    c10::cuda::CUDAStreamGuard stream_guard(exec_s);
    magi_attn_ext::produce(step.kb);
  }

  if (!segs.empty()) {
    const LsaPeerAddrs slot_addrs = make_slot_peer_addrs(step.plan.world_size, static_cast<size_t>(step.slot_idx) * slot_stride_bytes_);
    ce_dsts_.clear();
    ce_srcs_.clear();
    ce_sizes_.clear();
    bool has_zero_fill = false;
    for (const CeSegment& seg : segs) {
      if ((seg.flags & kChunkTaskFlagZeroFill) != 0u) {
        has_zero_fill = true;
        continue;
      }
      const auto* src_base = static_cast<const uint8_t*>(seg.group_idx < kMaxDataGroups ? in_ptrs[seg.group_idx] : lse);
      ce_srcs_.push_back(src_base + seg.src_byte_off);
      ce_dsts_.push_back(reinterpret_cast<void*>(slot_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off));
      ce_sizes_.push_back(static_cast<size_t>(seg.nbytes));
    }
    if (!ce_dsts_.empty()) {
      copy_engine_push(raw_stream, ce_dsts_.data(), ce_srcs_.data(), ce_sizes_.data(), ce_dsts_.size());
    }
    if (has_zero_fill) {
      for (const CeSegment& seg : segs) {
        if ((seg.flags & kChunkTaskFlagZeroFill) != 0u) {
          CUDA_RUNTIME_CHECK(
              cudaMemsetAsync(reinterpret_cast<void*>(slot_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off), 0, static_cast<size_t>(seg.nbytes), raw_stream));
        }
      }
    }
  }

  if (mask != 0u) {
    uint64_t* local_epoch_staging = ctx_->local_workspace()->epoch_staging_ptr(buf_idx_, step.slot_idx);
    stream_write_value64(reinterpret_cast<CUstream>(raw_stream), local_epoch_staging, step.epoch);

    void* sig_dsts[kMaxLsaRanks];
    const void* sig_srcs[kMaxLsaRanks];
    size_t sig_sizes[kMaxLsaRanks];
    size_t notify_count = 0;
    for (int dst_step = 0; dst_step < step.plan.world_size - 1; ++dst_step) {
      const int dst_r = (step.plan.rank + 1 + dst_step) % step.plan.world_size;
      if ((mask & static_cast<uint8_t>(1u << dst_r)) != 0u) {
        sig_dsts[notify_count] = SymmWorkspace::data_ready_epoch_ptr(ctx_->peer_workspace(dst_r), buf_idx_, step.slot_idx, step.plan.rank);
        sig_srcs[notify_count] = local_epoch_staging;
        sig_sizes[notify_count] = sizeof(uint64_t);
        ++notify_count;
      }
    }
    copy_engine_push(raw_stream, sig_dsts, sig_srcs, sig_sizes, notify_count);
  }
}

SendControlArgs SymmBuffer::make_send_ctrl(const SlotStepCtx& step, uint8_t notify, uint8_t wait_rel, uint8_t wait, uint8_t is_reduce, bool mc_notify) const {
  SymmWorkspace* local_ws = ctx_->local_workspace();
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  SendControlArgs ctrl{};
  ctrl.local_ws = local_ws;
  ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, step.slot_idx);
  ctrl.macro_chunk_cta_count = mc_notify ? local_ws->macro_chunk_cta_count_base_ptr(buf_idx_, step.slot_idx) : nullptr;
  ctrl.kernel_barrier_d_val = step.kb.has_value() ? step.kb->view().d_val : nullptr;
  ctrl.epoch = step.epoch;
  ctrl.prev_epoch = (step.epoch > num_slots_u64) ? (step.epoch - num_slots_u64) : 0ULL;
  ctrl.timeout_ms = static_cast<uint64_t>(step.timeout_ms);
  ctrl.buf_idx = buf_idx_;
  ctrl.slot_idx = step.slot_idx;
  ctrl.self_rank = step.plan.rank;
  ctrl.remote_notify_mask = notify;
  ctrl.wait_release_mask = (step.epoch > num_slots_u64) ? wait_rel : 0u;
  ctrl.remote_wait_mask = wait;
  ctrl.is_reduce_phase = is_reduce;
  return ctrl;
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
    if (r != self_rank) {
      rel_dsts[dst_count++] = SymmWorkspace::released_from_ptr(ctx_->peer_workspace(r), buf_idx_, slot_idx, self_rank);
    }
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

  const int stream_dev = get_stream_device(release_stream);
  SYMM_HOST_ASSERT(
      stream_dev == ctx_->device_id(),
      "release_slot stream device (" + std::to_string(stream_dev) + ") does not match SymmContext device_id (" + std::to_string(ctx_->device_id()) + ")");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx_->device_id()));
  assert_stream_not_capturing(release_stream, "release_slot");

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
  // Phase A: Stream capture check & input/output/LSE/plan validation.
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = enter_collective_stream(plan, TransferPlanKind::kCast, "group_cast", debug_wait_timeout_ms, inputs.size());

  const int num_groups = plan.num_groups;
  for (int g = 0; g < num_groups; ++g) {
    const at::Tensor& x = inputs[static_cast<size_t>(g)];
    (void)validate_input_group_tensor(x, g, dev_id, plan.input_tb[static_cast<size_t>(g)]);
    SYMM_HOST_ASSERT(
        static_cast<size_t>(x.size(0)) == plan.in_num_tokens,
        "input[" + std::to_string(g) + "] token count (" + std::to_string(x.size(0)) + ") does not match plan.in_num_tokens (" + std::to_string(plan.in_num_tokens) +
            ")");
  }

  SYMM_HOST_ASSERT(input_lse.has_value() == plan.has_lse, "input_lse presence must match plan.has_lse");
  if (plan.has_lse) {
    validate_lse_tensor(*input_lse, plan, dev_id);
  } else {
    SYMM_HOST_ASSERT(!output_lse.has_value(), "output_lse must be None when cast_lse is disabled");
  }

  if (zero_copy) {
    SYMM_HOST_ASSERT(!outputs.has_value(), "zero_copy=True requires outputs=None");
    SYMM_HOST_ASSERT(!output_lse.has_value(), "zero_copy=True requires output_lse=None");
  } else {
    if (outputs.has_value()) {
      (void)validate_output_groups(*outputs, inputs, dev_id, plan.out_num_tokens, /*is_reduce=*/false);
    }
    if (plan.has_lse && output_lse.has_value()) {
      validate_lse_tensor(*output_lse, plan, dev_id, input_lse->scalar_type());
    }
  }

  validate_kernel_barrier(kernel_barrier, dev_id);
  const size_t full_tasks_bytes = checked_vec_bytes(plan.chunk_tasks, "chunk_tasks byte size overflow");
  if (pre_staged_descriptors.has_value()) {
    PlanDescriptorBytes expected{};
    expected.tasks = full_tasks_bytes;
    validate_pre_staged_descriptors(*pre_staged_descriptors, plan, expected, dev_id);
  }

  // Phase B: Slot selection, pre-commit stream/staging/event reservation, epoch commit.
  const int s = prepare_next_slot();
  const size_t s_idx = static_cast<size_t>(s);
  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;

  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  const bool use_ce_send = plan.can_use_ce && !force_sm_send;
  at::cuda::CUDAStream exec_cuda_stream = (!async_op && !use_ce_send) ? caller_stream : comm_stream;
  cudaStream_t raw_exec_stream = exec_cuda_stream.stream();

  if (use_ce_send) {
    ce_dsts_.reserve(plan.ce_segments.size());
    ce_srcs_.reserve(plan.ce_segments.size());
    ce_sizes_.reserve(plan.ce_segments.size());
  }
  const size_t pinned_idx = prepare_descriptor_staging(s, pre_staged_descriptors, use_ce_send ? 0 : full_tasks_bytes, exec_cuda_stream);

  std::vector<at::Tensor> result_outputs;
  std::optional<at::Tensor> result_output_lse;
  if (zero_copy) {
    result_outputs.reserve(static_cast<size_t>(num_groups));
    for (int g = 0; g < num_groups; ++g) {
      const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
      const auto opts = torch::TensorOptions().dtype(in_g.scalar_type()).device(torch::kCUDA, dev_id);
      result_outputs.push_back(torch::from_blob(local_slot_base + plan.local_cast_layout.group_offset[g], make_token_replaced_shape(in_g, plan.out_num_tokens), opts));
    }
    if (plan.has_lse) {
      const auto lse_opts = torch::TensorOptions().dtype(input_lse->scalar_type()).device(torch::kCUDA, dev_id);
      result_output_lse = torch::from_blob(
          local_slot_base + plan.local_cast_layout.lse_offset, {static_cast<int64_t>(plan.out_num_tokens), static_cast<int64_t>(plan.num_heads)}, lse_opts);
    }
  } else {
    result_outputs = outputs.has_value() ? *outputs : allocate_group_outputs(inputs, plan.out_num_tokens);
    result_output_lse = resolve_output_lse(plan.has_lse, output_lse, input_lse, plan);
  }

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const bool prev_used_multimem = slot_prev_used_multimem_[s_idx];
  const uint64_t e = ++epoch_;
  slot_prev_used_multimem_[s_idx] = false;
  slot_prev_used_direct_symm_out_[s_idx] = false;
  const SlotStepCtx step{s, e, plan, debug_wait_timeout_ms, kernel_barrier};

  // Phase C: Input stream fence & CUDACachingAllocator record_stream lifetimes.
  if (caller_stream.stream() != raw_exec_stream) {
    if (input_ready_event != nullptr) {
      CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
    }
    if (input_ready_event == nullptr || !zero_copy) {
      slot_ev_in_[s_idx].record(caller_stream.stream());
      slot_ev_in_[s_idx].wait(raw_exec_stream);
    }
    record_tensors_on_stream(inputs, plan.has_lse ? input_lse : std::nullopt, exec_cuda_stream, kernel_barrier);
    if (!zero_copy) {
      record_tensors_on_stream(result_outputs, result_output_lse, exec_cuda_stream);
    }
  } else if (input_ready_event != nullptr) {
    CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
  }

  const uint8_t remote_notify_mask = make_peer_mask(plan.remote_notify_ranks);
  const uint8_t cast_phase_d_wait_mask = prev_used_multimem ? make_all_remote_peers_mask(plan.world_size, plan.rank) : remote_notify_mask;
  const bool fuse_cast_phases_in_kernel = !use_ce_send;

  // Phase D & E: Slot credit wait, send payload, and publish data_ready_epoch = e.
  emit_phase_d_credit_wait(raw_exec_stream, step, cast_phase_d_wait_mask, fuse_cast_phases_in_kernel, false, "cast_phase_d_released_from");

  const DataConstPtrs in_ptrs = extract_const_data_ptrs(inputs);
  const void* in_lse_ptr = plan.has_lse ? input_lse->data_ptr() : nullptr;
  if (use_ce_send) {
    emit_ce_send(exec_cuda_stream, step, remote_notify_mask, plan.ce_segments, in_ptrs, in_lse_ptr);
  } else {
    const ChunkTask* d_tasks = pre_staged_descriptors.has_value()
        ? (full_tasks_bytes > 0 ? reinterpret_cast<const ChunkTask*>(pre_staged_descriptors->buffer().data_ptr()) : nullptr)
        : static_cast<const ChunkTask*>(stage_descriptors(s, pinned_idx, plan.chunk_tasks.data(), full_tasks_bytes, raw_exec_stream));
    const SendControlArgs ctrl = make_send_ctrl(step, remote_notify_mask, cast_phase_d_wait_mask, make_peer_mask(plan.remote_wait_ranks), 0u);
    const int max_ctas = async_op ? kDefaultCastSendMaxCtas : select_sync_cast_send_max_ctas(plan, device_num_sms_);
    const LsaPeerAddrs slot_addrs = make_slot_peer_addrs(plan.world_size, slot_byte_base);
    launch_cast_tma_send(raw_exec_stream, d_tasks, plan.chunk_tasks.size(), nullptr, 0, in_ptrs, in_lse_ptr, slot_addrs, peer_ws_addrs_, ctrl, false, max_ctas);
  }
  slot_ev_sent_[s_idx].record(raw_exec_stream);

  // Phase F: Receive wait on local data_ready_epoch >= e + BARRIER(SYS).
  if (!fuse_cast_phases_in_kernel && !plan.remote_wait_ranks.empty()) {
    SymmWorkspace* local_ws = ctx_->local_workspace();
    uint64_t* wait_addrs[kMaxLsaRanks];
    int wait_peers[kMaxLsaRanks];
    const size_t wait_count = plan.remote_wait_ranks.size();
    for (size_t i = 0; i < wait_count; ++i) {
      wait_peers[i] = plan.remote_wait_ranks[i];
      wait_addrs[i] = local_ws->data_ready_epoch_ptr(buf_idx_, s, wait_peers[i]);
    }
    emit_wait_epoch(raw_exec_stream, wait_addrs, wait_peers, wait_count, step, "cast_phase_f_data_ready", e);
  }

  // Phase G, H & I: Commit zero-copy lease OR copy out & release slot, then record completion event.
  if (zero_copy) {
    recv_ready_event_[s_idx].record(raw_exec_stream);
    ctx_->acquire_slot_lease(buf_idx_);
    slot_in_use_[s_idx] = true;
    slot_active_epoch_[s_idx] = e;
  } else {
    for (int g = 0; g < num_groups; ++g) {
      if (plan.local_cast_layout.group_bytes[g] > 0) {
        CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
            result_outputs[static_cast<size_t>(g)].data_ptr(),
            local_slot_base + plan.local_cast_layout.group_offset[g],
            plan.local_cast_layout.group_bytes[g],
            cudaMemcpyDeviceToDevice,
            raw_exec_stream));
      }
    }
    if (plan.has_lse && plan.local_cast_layout.lse_bytes > 0) {
      CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
          result_output_lse->data_ptr(),
          local_slot_base + plan.local_cast_layout.lse_offset,
          plan.local_cast_layout.lse_bytes,
          cudaMemcpyDeviceToDevice,
          raw_exec_stream));
    }
    release_slot_on_stream(s, e, raw_exec_stream);
  }

  finalize_done_event(done_ev, raw_exec_stream, caller_stream.stream(), async_op);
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
  // Phase A: Stream capture check & input/output/LSE/comm_dtype/plan validation.
  check_alive();
  SYMM_HOST_ASSERT(!defer_epilogue || async_op, "SymmBuffer::group_reduce with defer_epilogue=true requires async_op=true");
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = enter_collective_stream(plan, TransferPlanKind::kReduce, "group_reduce", debug_wait_timeout_ms, inputs.size());

  const SymmReduceOp symm_op = parse_symm_reduce_op(reduce_op);
  const bool is_lse = (symm_op == SymmReduceOp::kLse);
  SYMM_HOST_ASSERT(plan.has_lse == is_lse, "TransferPlan has_lse must match (reduce_op == 'lse')");

  const int num_groups = plan.num_groups;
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
    const size_t tb = validate_input_group_tensor(x, g, dev_id, plan.input_tb[static_cast<size_t>(g)]);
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
  (void)compute_and_validate_group_tb(elems_per_token, num_groups, static_cast<size_t>(c10::elementSize(eff_comm_sc)), plan.comm_tb, "comm_tb");
  if (eff_comm_sc != in_sc) {
    SYMM_HOST_ASSERT(!plan.can_use_ce && plan.requires_dtype_cast, "TransferPlan must be compiled with requires_dtype_cast=true when comm_dtype != input_dtype");
  }

  if (acc_reduce) {
    SYMM_HOST_ASSERT(outputs.has_value(), "acc_reduce=True requires outputs to be provided");
    if (is_lse) {
      SYMM_HOST_ASSERT(output_lse.has_value(), "acc_reduce=True with reduce_op='lse' requires output_lse to be provided");
    }
  }

  const at::ScalarType eff_out_sc = outputs.has_value() ? validate_output_groups(*outputs, inputs, dev_id, plan.out_num_tokens, /*is_reduce=*/true) : in_sc;
  const size_t out_elem_bytes = static_cast<size_t>(c10::elementSize(eff_out_sc));
  const auto computed_out_tb = compute_and_validate_group_tb(elems_per_token, num_groups, out_elem_bytes, plan.output_tb, "output_tb");

  SymmDType lse_symm_dtype = SymmDType::kFloat32;
  if (is_lse) {
    SYMM_HOST_ASSERT(input_lse.has_value(), "reduce_op='lse' requires input_lse");
    validate_lse_tensor(*input_lse, plan, dev_id);
    lse_symm_dtype = to_symm_dtype(input_lse->scalar_type());
    if (output_lse.has_value()) {
      validate_lse_tensor(*output_lse, plan, dev_id, input_lse->scalar_type());
    }
  } else {
    SYMM_HOST_ASSERT(!input_lse.has_value() && !output_lse.has_value(), "input_lse and output_lse must be None when reduce_op != 'lse'");
  }

  validate_kernel_barrier(kernel_barrier, dev_id);
  const PlanDescriptorBytes desc_bytes = compute_plan_descriptor_bytes(plan, "Total reduce descriptor byte size overflow");
  const size_t det_pre_staged_bytes = desc_bytes.det_total();
  const size_t mm_pre_staged_bytes = desc_bytes.mm_total();
  if (pre_staged_descriptors.has_value()) {
    validate_pre_staged_descriptors(*pre_staged_descriptors, plan, desc_bytes, dev_id);
  }

  // Phase B: Slot check, protocol selection, pre-commit stream/staging/output/event reservation, epoch commit.
  if (!defer_epilogue) {
    flush_all_deferred_reduces(/*from_release=*/false);
  }
  const int s = prepare_next_slot();
  const size_t s_idx = static_cast<size_t>(s);
  SYMM_HOST_ASSERT(!plan.reduce_splits.empty() || (plan.remote_wait_ranks.empty() && !plan.has_self_source), "Empty reduce_splits cannot have active incoming sources");

  DirectOutputPeerAddrs direct_out_peer_addrs{};
  bool all_outputs_symm = false;
  if (!deterministic && acc_reduce && (symm_op == SymmReduceOp::kSum) && !is_lse && (eff_comm_sc == eff_out_sc) &&
      (eff_out_sc == at::kBFloat16 || eff_out_sc == at::kHalf || eff_out_sc == at::kFloat) && outputs.has_value()) {
    all_outputs_symm = true;
    for (int g = 0; g < num_groups; ++g) {
      const size_t out_tb_g = computed_out_tb[static_cast<size_t>(g)];
      SYMM_HOST_ASSERT(plan.out_num_tokens <= std::numeric_limits<size_t>::max() / out_tb_g, "Direct symmetric output byte size overflow");
      const at::Tensor& out_g = (*outputs)[static_cast<size_t>(g)];
      const void* out_ptr = out_g.numel() > 0
          ? out_g.data_ptr()
          : ((out_g.has_storage() && out_g.storage().data() != nullptr)
                 ? static_cast<const uint8_t*>(out_g.storage().data()) + static_cast<size_t>(out_g.storage_offset()) * out_elem_bytes
                 : nullptr);
      if (!ctx_->resolve_symm_tensor(
              out_ptr,
              plan.out_num_tokens * out_tb_g,
              direct_out_peer_addrs.group[static_cast<size_t>(g)],
              direct_out_peer_addrs.self_byte_off[static_cast<size_t>(g)])) {
        all_outputs_symm = false;
        break;
      }
    }
  }

  constexpr size_t kSyncDirectSymmMaxSlotBytes = 64ULL * 1024ULL * 1024ULL;
  const bool can_exec_mm = !deterministic && (symm_op == SymmReduceOp::kSum) && ctx_->supports_multimem() && plan.can_use_multimem;
  const bool mm_outperformed_by_pt2pt = plan.mm_prefer_direct_symm_out && (all_outputs_symm || (plan.total_mm_bytes > kMinNonSymmDirectCostBytes));
  const bool same_dtype_bulk_ce = !force_sm_send && !plan.requires_dtype_cast && (in_sc == eff_comm_sc) && plan.all_senders_prefer_bulk_ce;
  const bool use_mm_path = can_exec_mm && !mm_outperformed_by_pt2pt && !(defer_epilogue && same_dtype_bulk_ce && plan.mm_defer_prefer_unicast_ce);
  const bool use_direct_symm_out = all_outputs_symm && !use_mm_path && !(defer_epilogue && same_dtype_bulk_ce) &&
      !(!async_op && same_dtype_bulk_ce && plan.max_slot_bytes > kSyncDirectSymmMaxSlotBytes);

  const uint8_t remote_notify_mask = make_peer_mask(plan.remote_notify_ranks);
  const uint8_t incoming_peers_mask = make_peer_mask(plan.remote_wait_ranks);
  const uint8_t all_remote_peers_mask = make_all_remote_peers_mask(plan.world_size, plan.rank);
  const auto fill_wait_ranks = [](ReduceEpilogueParams& ep, const std::vector<int>& ranks) {
    ep.num_remote_wait_ranks = ranks.size();
    for (size_t i = 0; i < ep.num_remote_wait_ranks; ++i) {
      ep.remote_wait_ranks[i] = ranks[i];
    }
  };
  const auto fence_reduce_streams =
      [&](const at::cuda::CUDAStream& send_s, const std::optional<at::cuda::CUDAStream>& out_s, const TensorVec& outs, const OptTensor& lse) {
        const cudaStream_t raw_caller = caller_stream.stream(), raw_send = send_s.stream();
        if (defer_epilogue || (raw_caller != raw_send) || (out_s.has_value() && raw_caller != out_s->stream())) {
          slot_ev_in_[s_idx].record(raw_caller);
          if (raw_caller != raw_send) {
            slot_ev_in_[s_idx].wait(raw_send);
          }
        }
        if (raw_caller != raw_send) {
          record_tensors_on_stream(inputs, is_lse ? input_lse : std::nullopt, send_s, kernel_barrier);
        }
        if (out_s.has_value() && raw_caller != out_s->stream()) {
          record_tensors_on_stream(outs, lse, *out_s);
        }
      };

  const SymmDType in_dt = to_symm_dtype(in_sc), comm_dt = to_symm_dtype(eff_comm_sc), out_dt = to_symm_dtype(eff_out_sc);
  const DataConstPtrs in_ptrs = extract_const_data_ptrs(inputs);

  if (use_direct_symm_out) {
    at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
    at::cuda::CUDAStream send_cuda_stream = async_op ? comm_stream : caller_stream;
    cudaStream_t raw_send_stream = send_cuda_stream.stream();
    const size_t pinned_idx = prepare_descriptor_staging(s, pre_staged_descriptors, desc_bytes.direct_tasks, send_cuda_stream);

    std::vector<at::Tensor> result_outputs = *outputs;
    auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
    const bool prev_used_all_peers = slot_prev_used_multimem_[s_idx] || slot_prev_used_direct_symm_out_[s_idx];
    const uint64_t e = ++epoch_;
    slot_prev_used_multimem_[s_idx] = false;
    slot_prev_used_direct_symm_out_[s_idx] = true;
    const SlotStepCtx step{s, e, plan, debug_wait_timeout_ms, kernel_barrier};

    fence_reduce_streams(send_cuda_stream, send_cuda_stream, result_outputs, std::nullopt);

    const uint8_t phase_d_wait_mask = prev_used_all_peers ? all_remote_peers_mask : static_cast<uint8_t>(remote_notify_mask | incoming_peers_mask);
    emit_phase_d_credit_wait(raw_send_stream, step, phase_d_wait_mask, true, true, "reduce_direct_phase_d");

    const ChunkTask* d_direct_tasks = nullptr;
    if (desc_bytes.direct_tasks > 0) {
      d_direct_tasks = pre_staged_descriptors.has_value()
          ? reinterpret_cast<const ChunkTask*>(static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr()) + det_pre_staged_bytes + mm_pre_staged_bytes)
          : static_cast<const ChunkTask*>(stage_descriptors(s, pinned_idx, plan.direct_chunk_tasks.data(), desc_bytes.direct_tasks, raw_send_stream));
    }

    SendControlArgs ctrl = make_send_ctrl(step, remote_notify_mask, phase_d_wait_mask, defer_epilogue ? 0u : incoming_peers_mask, 1u);
    ctrl.direct_out_notify_mask = incoming_peers_mask;
    ctrl.direct_out_wait_mask = remote_notify_mask;
    ctrl.publish_release_world_size = (!defer_epilogue && plan.world_size > 1) ? static_cast<uint8_t>(plan.world_size) : 0u;
    const int max_ctas = async_op ? ((in_sc == eff_out_sc) ? kDefaultDirectReduceSendMaxCtas : kDefaultDirectCastReduceSendMaxCtas)
                                  : std::min(device_num_sms_, kSyncDirectReduceSendMaxCtas);
    launch_direct_reduce_send(
        raw_send_stream, d_direct_tasks, plan.direct_chunk_tasks.size(), in_ptrs, in_dt, out_dt, direct_out_peer_addrs, peer_ws_addrs_, ctrl, max_ctas);
    slot_ev_sent_[s_idx].record(raw_send_stream);

    if (defer_epilogue) {
      ReduceEpilogueParams ep{.slot_idx = s, .epoch = e, .use_direct_symm_out = true, .rank = plan.rank, .debug_wait_timeout_ms = debug_wait_timeout_ms};
      fill_wait_ranks(ep, plan.remote_wait_ranks);
      return commit_deferred(caller_stream, pre_staged_descriptors, ep, std::move(result_outputs), std::nullopt, std::move(done_ev));
    }

    last_reduce_epilogue_event_.wait_if_different_stream(raw_send_stream);
    last_reduce_epilogue_event_.record(raw_send_stream);
    if (plan.world_size > 1) {
      release_event_[s_idx].record(raw_send_stream);
    }
    finalize_done_event(done_ev, raw_send_stream, caller_stream.stream(), async_op);
    return std::make_tuple(std::move(result_outputs), std::nullopt, std::move(done_ev));
  }

  // Unified staged-slot reduction pipeline (NVSwitch LSA multimem OR two-hop owner reduction).
  if (use_mm_path) {
    SYMM_HOST_ASSERT(!plan.mm_reduce_splits.empty() || plan.mm_remote_wait_ranks.empty(), "Empty mm_reduce_splits cannot have remote wait peers");
  }
  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;
  const uint8_t* mc_slot_base = use_mm_path ? (static_cast<const uint8_t*>(ctx_->multimem_data_ptr(buf_idx_)) + slot_byte_base) : nullptr;

  const bool use_ce_send = !force_sm_send && (in_sc == eff_comm_sc) && (use_mm_path ? (async_op && plan.mm_can_use_ce) : (defer_epilogue && plan.can_use_ce));
  const bool sync_single_stream = !async_op && (use_mm_path || plan.can_use_sync_single_stream);
  const bool macro_chunk_notify = !use_mm_path && !defer_epilogue && !sync_single_stream;

  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  std::optional<at::cuda::CUDAStream> opt_reduce_stream;
  if (!use_mm_path && !defer_epilogue) {
    opt_reduce_stream = ctx_->reduce_stream();
  }
  at::cuda::CUDAStream send_cuda_stream = sync_single_stream ? caller_stream : comm_stream;
  cudaStream_t raw_send_stream = send_cuda_stream.stream();
  std::optional<at::cuda::CUDAStream> reduce_exec_cuda_stream;
  if (!defer_epilogue) {
    reduce_exec_cuda_stream = (use_mm_path || sync_single_stream) ? send_cuda_stream : *opt_reduce_stream;
  }
  cudaStream_t raw_reduce_exec_stream = reduce_exec_cuda_stream.has_value() ? reduce_exec_cuda_stream->stream() : nullptr;

  const auto& ce_segments = use_mm_path ? plan.mm_ce_segments : plan.ce_segments;
  if (use_ce_send) {
    ce_dsts_.reserve(ce_segments.size());
    ce_srcs_.reserve(ce_segments.size());
    ce_sizes_.reserve(ce_segments.size());
  }
  const size_t stage_tasks_bytes = use_ce_send ? 0 : (use_mm_path ? desc_bytes.mm_tasks : desc_bytes.tasks);
  const size_t stage_mc_bytes = macro_chunk_notify ? desc_bytes.macro_chunks : 0;
  const size_t dynamic_desc_bytes =
      use_mm_path ? (stage_tasks_bytes + desc_bytes.mm_splits) : (stage_tasks_bytes + stage_mc_bytes + desc_bytes.splits + desc_bytes.entries);
  const size_t pinned_idx = prepare_descriptor_staging(
      s, pre_staged_descriptors, dynamic_desc_bytes, send_cuda_stream, reduce_exec_cuda_stream.has_value() ? &(*reduce_exec_cuda_stream) : nullptr);

  std::vector<at::Tensor> result_outputs = outputs.has_value() ? *outputs : allocate_group_outputs(inputs, plan.out_num_tokens, eff_out_sc);
  std::optional<at::Tensor> result_output_lse = resolve_output_lse(is_lse, output_lse, input_lse, plan);

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const bool prev_used_all_peers = slot_prev_used_multimem_[s_idx] || slot_prev_used_direct_symm_out_[s_idx];
  const uint64_t e = ++epoch_;
  slot_prev_used_multimem_[s_idx] = use_mm_path;
  slot_prev_used_direct_symm_out_[s_idx] = false;
  const SlotStepCtx step{s, e, plan, debug_wait_timeout_ms, kernel_barrier};

  // Phase C & D: Stream fences, lifetime registrations, and slot credit wait.
  fence_reduce_streams(send_cuda_stream, reduce_exec_cuda_stream, result_outputs, result_output_lse);

  const uint8_t eff_notify_mask = use_mm_path ? make_peer_mask(plan.mm_remote_notify_ranks) : remote_notify_mask;
  const uint8_t phase_d_wait_mask = (use_mm_path || prev_used_all_peers) ? all_remote_peers_mask : remote_notify_mask;
  const bool fuse_phase_d_in_kernel = !use_ce_send;
  emit_phase_d_credit_wait(
      raw_send_stream, step, phase_d_wait_mask, fuse_phase_d_in_kernel, false, use_mm_path ? "reduce_mm_phase_d_released_from" : "reduce_phase_d_released_from");

  // Phase E: Descriptor H2D staging + first-hop send.
  const ChunkTask* d_send_tasks = nullptr;
  const SendMacroChunkDesc* d_send_mc = nullptr;
  ReduceEpilogueParams ep{};
  ep.slot_idx = s;
  ep.epoch = e;
  ep.use_multimem = use_mm_path;
  ep.mc_slot_base = mc_slot_base;
  ep.local_slot_base = local_slot_base;
  ep.num_groups = num_groups;
  ep.out_num_tokens = plan.out_num_tokens;
  ep.elems_per_token = elems_per_token;
  ep.out_symm_dtype = out_dt;
  ep.comm_symm_dtype = comm_dt;
  ep.lse_symm_dtype = lse_symm_dtype;
  ep.symm_op = symm_op;
  ep.acc_reduce = acc_reduce;
  ep.deterministic = deterministic;
  ep.rank = plan.rank;
  ep.debug_wait_timeout_ms = debug_wait_timeout_ms;

  if (use_mm_path) {
    if (pre_staged_descriptors.has_value()) {
      const auto* base = static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr()) + det_pre_staged_bytes;
      d_send_tasks = desc_bytes.mm_tasks > 0 ? reinterpret_cast<const ChunkTask*>(base) : nullptr;
      ep.d_mm_splits = desc_bytes.mm_splits > 0 ? reinterpret_cast<const MultimemReduceSplitDesc*>(base + desc_bytes.mm_tasks) : nullptr;
    } else {
      const DescriptorSection secs[2] = {
          {stage_tasks_bytes > 0 ? plan.mm_chunk_tasks.data() : nullptr, stage_tasks_bytes, "host_mm_tasks must not be null when mm_tasks_bytes > 0"},
          {plan.mm_reduce_splits.data(), desc_bytes.mm_splits, "host_mm_splits must not be null when mm_splits_bytes > 0"}};
      const void* dev_ptrs[2] = {};
      stage_sections(s, pinned_idx, secs, dev_ptrs, 2, raw_send_stream, "multimem");
      d_send_tasks = static_cast<const ChunkTask*>(dev_ptrs[0]);
      ep.d_mm_splits = static_cast<const MultimemReduceSplitDesc*>(dev_ptrs[1]);
    }
    ep.num_mm_splits = plan.mm_reduce_splits.size();
    ep.mm_group_base_units = plan.mm_group_base_units;
    ep.mm_unicast_group_base_units = plan.mm_unicast_group_base_units;
    fill_wait_ranks(ep, plan.mm_remote_wait_ranks);
  } else {
    if (pre_staged_descriptors.has_value()) {
      const auto* base = static_cast<const uint8_t*>(pre_staged_descriptors->buffer().data_ptr());
      d_send_tasks = desc_bytes.tasks > 0 ? reinterpret_cast<const ChunkTask*>(base) : nullptr;
      d_send_mc = desc_bytes.macro_chunks > 0 ? reinterpret_cast<const SendMacroChunkDesc*>(base + desc_bytes.tasks) : nullptr;
      ep.d_splits = desc_bytes.splits > 0 ? reinterpret_cast<const ReduceSplitDesc*>(base + desc_bytes.tasks + desc_bytes.macro_chunks) : nullptr;
      ep.d_entries = desc_bytes.entries > 0 ? reinterpret_cast<const ReduceSrcEntry*>(base + desc_bytes.tasks + desc_bytes.macro_chunks + desc_bytes.splits) : nullptr;
    } else {
      const DescriptorSection secs[4] = {
          {stage_tasks_bytes > 0 ? plan.chunk_tasks.data() : nullptr, stage_tasks_bytes, "host_tasks must not be null when tasks_bytes > 0"},
          {stage_mc_bytes > 0 ? plan.send_macro_chunks.data() : nullptr, stage_mc_bytes, "host_macro_chunks must not be null when macro_chunks_bytes > 0"},
          {plan.reduce_splits.data(), desc_bytes.splits, "host_splits must not be null when splits_bytes > 0"},
          {plan.reduce_src_entries.data(), desc_bytes.entries, "host_entries must not be null when entries_bytes > 0"}};
      const void* dev_ptrs[4] = {};
      stage_sections(s, pinned_idx, secs, dev_ptrs, 4, raw_send_stream, "reduce");
      d_send_tasks = static_cast<const ChunkTask*>(dev_ptrs[0]);
      d_send_mc = static_cast<const SendMacroChunkDesc*>(dev_ptrs[1]);
      ep.d_splits = static_cast<const ReduceSplitDesc*>(dev_ptrs[2]);
      ep.d_entries = static_cast<const ReduceSrcEntry*>(dev_ptrs[3]);
      if (!defer_epilogue && raw_reduce_exec_stream != raw_send_stream) {
        slot_ev_reduce_ready_[s_idx].record(raw_send_stream);
      }
    }
    ep.num_splits = plan.reduce_splits.size();
    ep.num_entries = plan.reduce_src_entries.size();
    ep.num_heads = plan.num_heads;
    ep.head_dim = head_dim;
    ep.group_base_units = extract_reduce_group_base_units(plan.local_reduce_layout, num_groups);
    ep.macro_chunk_tokens = plan.reduce_macro_chunk_tokens;
    fill_wait_ranks(ep, plan.remote_wait_ranks);
  }

  if (use_ce_send) {
    emit_ce_send(send_cuda_stream, step, eff_notify_mask, ce_segments, in_ptrs, nullptr);
  } else {
    const uint8_t wait_rel = fuse_phase_d_in_kernel ? phase_d_wait_mask : 0u;
    const uint8_t wait_in = (!use_mm_path && sync_single_stream) ? incoming_peers_mask : 0u;
    const SendControlArgs ctrl = make_send_ctrl(step, eff_notify_mask, wait_rel, wait_in, 1u, macro_chunk_notify);
    const int max_ctas = use_mm_path ? (async_op ? kDefaultReduceSendMaxCtas : std::min(device_num_sms_, kSyncMultimemStageMaxCtas))
                                     : ((in_sc == eff_comm_sc) ? (async_op ? kDefaultCastSendMaxCtas : select_sync_cast_send_max_ctas(plan, device_num_sms_))
                                                               : (async_op ? kDefaultReduceSendMaxCtas : std::min(device_num_sms_, kSyncReduceSendMaxCtas)));
    const LsaPeerAddrs slot_addrs = make_slot_peer_addrs(plan.world_size, slot_byte_base);
    const size_t n_tasks = use_mm_path ? plan.mm_chunk_tasks.size() : plan.chunk_tasks.size();
    const SendMacroChunkDesc* eff_mc = macro_chunk_notify ? d_send_mc : nullptr;
    const size_t n_mc = macro_chunk_notify ? plan.send_macro_chunks.size() : 0;
    const void* lse_ptr = is_lse ? input_lse->data_ptr() : nullptr;
    if (in_sc == eff_comm_sc) {
      launch_cast_tma_send(raw_send_stream, d_send_tasks, n_tasks, eff_mc, n_mc, in_ptrs, lse_ptr, slot_addrs, peer_ws_addrs_, ctrl, macro_chunk_notify, max_ctas);
    } else {
      launch_reduce_cast_send(
          raw_send_stream, d_send_tasks, n_tasks, eff_mc, n_mc, in_ptrs, lse_ptr, in_dt, comm_dt, slot_addrs, peer_ws_addrs_, ctrl, macro_chunk_notify, max_ctas);
    }
  }
  slot_ev_sent_[s_idx].record(raw_send_stream);

  // Phase F-I: Deferred Full-SM Epilogue, Single-Stream Fast Path, OR Streaming Dual-Stream Overlap.
  if (defer_epilogue) {
    return commit_deferred(caller_stream, pre_staged_descriptors, ep, std::move(result_outputs), std::move(result_output_lse), std::move(done_ev));
  }

  if (raw_reduce_exec_stream != raw_send_stream) {
    if (pre_staged_descriptors.has_value()) {
      slot_ev_in_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);
    } else {
      slot_ev_reduce_ready_[s_idx].wait(raw_reduce_exec_stream);
    }
  }
  last_reduce_epilogue_event_.wait_if_different_stream(raw_reduce_exec_stream);

  const int reduce_max_ctas = use_mm_path
      ? (async_op ? kDefaultReduceMultimemMaxCtas : device_num_sms_)
      : (async_op ? kDefaultReduceOwnerMaxCtas : (sync_single_stream ? device_num_sms_ : std::min(device_num_sms_, kSyncReduceOwnerMaxCtas)));
  run_reduce_epilogue(raw_reduce_exec_stream, ep, result_outputs, result_output_lse, !sync_single_stream, true, reduce_max_ctas);
  slot_ev_sent_[s_idx].wait_if_different_stream(raw_reduce_exec_stream);

  finalize_done_event(done_ev, raw_reduce_exec_stream, caller_stream.stream(), async_op);
  return std::make_tuple(std::move(result_outputs), std::move(result_output_lse), std::move(done_ev));
}

} // namespace magi_attn_comm::grpcoll_symm
