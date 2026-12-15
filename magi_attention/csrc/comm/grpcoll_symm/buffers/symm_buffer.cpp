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
#include <bit>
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

template <typename Fn>
void for_each_peer_in_mask(PeerMask mask, Fn&& fn) noexcept {
  while (mask != 0u) {
    const int peer = std::countr_zero(mask);
    mask &= static_cast<PeerMask>(mask - 1u);
    fn(peer);
  }
}

template <typename AddrT, typename AddrFn>
size_t collect_peer_signals(PeerMask mask, AddrT* addrs, int* peers, AddrFn&& addr_fn) noexcept {
  size_t count = 0;
  for_each_peer_in_mask(mask, [&](int peer) {
    peers[count] = peer;
    addrs[count] = addr_fn(peer);
    ++count;
  });
  return count;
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

size_t validate_input_group_tensor(const at::Tensor& x, int g, int dev_id, size_t expected_tb, std::optional<at::ScalarType> expected_dtype = std::nullopt) {
  const std::string prefix = "input[" + std::to_string(g) + "]";
  SYMM_HOST_ASSERT(x.defined() && x.is_cuda() && x.get_device() == dev_id, prefix + " must be a defined CUDA tensor on SymmContext device");
  SYMM_HOST_ASSERT(is_supported_cast_data_dtype(x.scalar_type()), prefix + " dtype must be one of bf16, fp16, fp32, fp64");
  if (expected_dtype.has_value()) {
    SYMM_HOST_ASSERT(x.scalar_type() == *expected_dtype, "group_reduce requires identical dtype across all input groups");
  }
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

uint64_t next_symm_buffer_instance_id() noexcept {
  static std::atomic<uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Single authoritative selector for the 3 legal group_reduce send backends:
// CopyEngine, Tma, or TmaCast (all paired with deferred Owner reduction).
SendBackend select_reduce_send_backend(const TransferPlan& plan, bool same_in_comm_dtype) noexcept {
  if (same_in_comm_dtype && plan.can_use_ce) {
    return SendBackend::kCopyEngine;
  }
  return same_in_comm_dtype ? SendBackend::kTma : SendBackend::kTmaCast;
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

std::array<uint32_t, kMaxDataGroups> extract_reduce_group_base_units(const SlotLayout& layout, int num_groups) {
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
  if (const size_t win_bytes = ctx_->data_window_size(buf_idx_); win_bytes > 0) {
    slot_stride_bytes_ = (win_bytes / static_cast<size_t>(num_slots_)) & ~(kSlotAlignBytes - 1);
  }

  try {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx_->device_id()));
    last_reduce_epilogue_event_ = ctx_->acquire_event();

    for (int s = 0; s < num_slots_; ++s) {
      SlotState& slot = slots_[static_cast<size_t>(s)];
      slot.ev_in = ctx_->acquire_event();
      slot.ev_sent = ctx_->acquire_event();
      slot.ev_release = ctx_->acquire_event();
      slot.ev_recv_ready = ctx_->acquire_event();
    }
  } catch (...) {
    release_buffer_resources();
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
    const uint64_t active_epoch = slots_[static_cast<size_t>(s)].zero_copy_epoch;
    SYMM_HOST_ASSERT(
        active_epoch == 0,
        std::string(action_prefix) + " (buf_idx=" + std::to_string(buf_idx_) + ") while zero-copy slot " + std::to_string(s) +
            " (epoch=" + std::to_string(active_epoch) + ") is still in use" + suffix);
  }
}

void SymmBuffer::release_buffer_resources() {
  if (alive_token_ != nullptr) {
    *alive_token_ = false;
  }
  last_reduce_epilogue_event_.release();

  for (int s = 0; s < num_slots_; ++s) {
    SlotState& slot = slots_[static_cast<size_t>(s)];
    slot.ev_sent.release();
    slot.ev_in.release();
    slot.ev_release.release();
    slot.ev_recv_ready.release();
    slot.deferred_reduce.reset();
    slot.zero_copy_epoch = 0;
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

  release_buffer_resources();
  if (has_cuda_ctx && dev_id >= 0 && prev_dev != dev_id) {
    (void)cudaSetDevice(prev_dev);
  }
  ctx_.reset();
  destroyed_ = true;
}

bool SymmBuffer::is_slot_in_use(int slot_idx) const {
  check_alive();
  check_slot_idx(slot_idx);
  return slots_[static_cast<size_t>(slot_idx)].zero_copy_epoch != 0;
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

at::cuda::CUDAStream SymmBuffer::enter_collective_stream(const SharedPreparedPlan& prepared, TransferPlanKind kind, const char* op, int64_t timeout_ms, size_t n_in)
    const {
  const int dev_id = ctx_->device_id();
  assert_current_device_matches(dev_id);
  at::cuda::CUDAStream caller_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id));
  assert_stream_not_capturing(caller_stream.stream(), op);
  SYMM_HOST_ASSERT(prepared != nullptr, std::string("SymmBuffer::") + op + " requires a non-null PreparedPlan");
  SYMM_HOST_ASSERT(
      prepared->buffer_instance_id() == buffer_instance_id_,
      "PreparedPlan belongs to SymmBuffer instance " + std::to_string(prepared->buffer_instance_id()) + ", expected " + std::to_string(buffer_instance_id_));
  SYMM_HOST_ASSERT(prepared->device_id() == dev_id, std::string("PreparedPlan device_id does not match SymmBuffer::") + op);
  validate_plan_and_timeout(prepared->plan(), kind, op, *ctx_, timeout_ms, n_in);
  return caller_stream;
}

void SymmBuffer::emit_reduce_data_ready_wait(cudaStream_t s, int slot_idx, const DeferredReduceState& st, const char* phase_name) const {
  const TransferPlan& plan = st.plan->plan();
  if (plan.peers.wait_mask == 0u) {
    return;
  }
  SymmWorkspace* local_ws = ctx_->local_workspace();
  const uint64_t* wait_addrs[kMaxLsaRanks];
  int wait_peers[kMaxLsaRanks];
  const size_t wait_count =
      collect_peer_signals(plan.peers.wait_mask, wait_addrs, wait_peers, [&](int peer) { return local_ws->data_ready_epoch_ptr(buf_idx_, slot_idx, peer); });
  launch_signal_wait_gate(
      s,
      wait_addrs,
      wait_peers,
      static_cast<int>(wait_count),
      plan.rank,
      buf_idx_,
      slot_idx,
      phase_name,
      st.epoch,
      static_cast<uint64_t>(st.debug_wait_timeout_ms),
      st.wait_kernel);
}

void SymmBuffer::run_reduce_epilogue(cudaStream_t s, int slot_idx, const DeferredReduceState& st, int ctas) {
  const TransferPlan& plan = st.plan->plan();
  if (plan.out_num_tokens == 0 || plan.reduce_splits.empty()) {
    release_slot_on_stream(slot_idx, st.epoch, s);
    last_reduce_epilogue_event_.record(s);
    return;
  }

  const int ws = ctx_->group_size();
  SymmWorkspace* local_ws = ctx_->local_workspace();
  uint32_t* cta_done = ws > 1 ? local_ws->reduce_cta_done_counter_ptr(buf_idx_, slot_idx) : nullptr;
  const auto out_ptrs = extract_mutable_data_ptrs(st.result_outputs, plan.num_groups);
  SlotState& slot = slots_[static_cast<size_t>(slot_idx)];
  slot.ev_release.wait_if_different_stream(s);

  launch_reduce_owner(
      s,
      st.plan->reduce_splits(),
      plan.reduce_splits.size(),
      st.plan->reduce_src_entries(),
      plan.reduce_src_entries.size(),
      st.local_slot_base,
      peer_ws_addrs_,
      cta_done,
      out_ptrs,
      st.result_output_lse.has_value() ? st.result_output_lse->data_ptr() : nullptr,
      plan.num_groups,
      plan.out_num_tokens,
      st.elems_per_token,
      plan.num_heads,
      st.head_dim,
      st.plan->reduce_group_base_units(),
      st.out_symm_dtype,
      st.comm_symm_dtype,
      st.lse_symm_dtype,
      st.symm_op,
      st.acc_reduce,
      st.deterministic,
      buf_idx_,
      slot_idx,
      plan.rank,
      ws,
      st.epoch,
      ctas,
      st.reduce_kernel);
  last_reduce_epilogue_event_.record(s);
  if (ws > 1) {
    slot.ev_release.record(s);
  }
}

SymmBuffer::ReduceReturnTuple SymmBuffer::commit_deferred(int slot_idx, DeferredReduceState st, SharedEvent ev) {
  TensorVec outs = st.result_outputs;
  OptTensor lse = st.result_output_lse;
  const uint64_t target_epoch = st.epoch;
  st.done_ev_weak = ev;
  slots_[static_cast<size_t>(slot_idx)].deferred_reduce.emplace(std::move(st));

  ctx_->acquire_slot_lease(buf_idx_);
  std::weak_ptr<bool> weak_alive = alive_token_;
  ev->set_deferred_wait_hook([this, weak_alive, target_epoch](cudaStream_t wait_stream, bool from_release) -> bool {
    auto locked_alive = weak_alive.lock();
    return locked_alive != nullptr && *locked_alive &&
        this->flush_deferred_reduce_up_to(target_epoch, wait_stream, /*prefer_wait_stream_for_target=*/!from_release, from_release);
  });
  return std::make_tuple(std::move(outs), std::move(lse), std::move(ev));
}

bool SymmBuffer::flush_deferred_reduce_slot(int slot_idx, cudaStream_t wait_stream, bool prefer_wait_stream, bool skip_done_record) {
  SlotState& slot = slots_[static_cast<size_t>(slot_idx)];
  if (!slot.deferred_reduce.has_value() || destroyed_ || ctx_ == nullptr || ctx_->is_closed()) {
    return false;
  }

  const int dev_id = ctx_->device_id();
  bool use_wait_stream = false;
  if (prefer_wait_stream && get_stream_device(wait_stream) == dev_id) {
    assert_stream_not_capturing(wait_stream, "deferred group_reduce wait");
    use_wait_stream = true;
  }

  DeferredReduceState& st = *slot.deferred_reduce;
  const cudaStream_t caller_raw = st.caller_stream.stream();

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t exec_stream = use_wait_stream ? wait_stream : ctx_->reduce_stream().stream();

  if (exec_stream != caller_raw) {
    slot.ev_in.wait(exec_stream);
  }
  slot.ev_sent.wait_if_different_stream(exec_stream);
  last_reduce_epilogue_event_.wait_if_different_stream(exec_stream);
  emit_reduce_data_ready_wait(exec_stream, slot_idx, st, "reduce_deferred_data_ready");

  const auto c10_dev = static_cast<c10::DeviceIndex>(dev_id);
  at::cuda::CUDAStream exec_cuda_stream = !use_wait_stream
      ? ctx_->reduce_stream()
      : (exec_stream == caller_raw ? st.caller_stream
                                   : (exec_stream == nullptr ? at::cuda::getDefaultCUDAStream(c10_dev) : at::cuda::getStreamFromExternal(exec_stream, c10_dev)));

  st.plan->ensure_ready_on_stream(exec_cuda_stream);
  if (!use_wait_stream || exec_stream != caller_raw) {
    record_tensors_on_stream(st.result_outputs, st.result_output_lse, exec_cuda_stream);
  }

  const int max_ctas = use_wait_stream ? device_num_sms_ : kDefaultReduceOwnerMaxCtas;
  run_reduce_epilogue(exec_stream, slot_idx, st, max_ctas);
  if (auto locked_done = st.done_ev_weak.lock()) {
    locked_done->clear_deferred_wait_hook();
    if (!skip_done_record) {
      locked_done->record(exec_stream);
    }
  }

  slot.deferred_reduce.reset();
  ctx_->release_slot_lease(buf_idx_);
  return use_wait_stream;
}

bool SymmBuffer::flush_deferred_reduce_up_to(uint64_t target_epoch, cudaStream_t target_wait_stream, bool prefer_wait_stream_for_target, bool from_release) {
  const bool flush_all = (target_epoch == std::numeric_limits<uint64_t>::max());
  const int start = static_cast<int>(epoch_ % static_cast<uint64_t>(num_slots_));
  bool target_ran_on_wait_stream = false;
  for (int i = 0; i < num_slots_; ++i) {
    const int s = (start + i) % num_slots_;
    const auto& deferred = slots_[static_cast<size_t>(s)].deferred_reduce;
    if (!deferred.has_value() || deferred->epoch > target_epoch) {
      continue;
    }
    const bool is_target = (deferred->epoch == target_epoch);
    const bool skip_done_record = from_release && (is_target || flush_all);
    const bool ran_on_wait = flush_deferred_reduce_slot(s, is_target ? target_wait_stream : nullptr, is_target && prefer_wait_stream_for_target, skip_done_record);
    if (is_target) {
      target_ran_on_wait_stream = ran_on_wait;
    }
  }
  return target_ran_on_wait_stream;
}

void SymmBuffer::flush_all_deferred_reduces(bool from_release) {
  (void)flush_deferred_reduce_up_to(std::numeric_limits<uint64_t>::max(), nullptr, /*prefer_wait_stream_for_target=*/false, from_release);
}

std::shared_ptr<PreparedPlan> SymmBuffer::prepare_plan(const TransferPlan& plan) {
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  assert_stream_not_capturing(at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_id)).stream(), "prepare_plan");

  SYMM_HOST_ASSERT(plan.num_groups >= 1 && plan.num_groups <= kMaxDataGroups, "TransferPlan num_groups must be in [1, 3]");
  SYMM_HOST_ASSERT(plan.rank == ctx_->group_rank() && plan.world_size == ctx_->group_size(), "TransferPlan (rank, world_size) does not match SymmContext");

  struct PackedSection {
    const void* src = nullptr;
    size_t nbytes = 0;
    size_t offset = 0;
  };
  std::array<PackedSection, 3> sections = {
      {{plan.chunk_tasks.data(), plan.can_use_ce ? 0 : checked_vec_bytes(plan.chunk_tasks, "chunk_tasks byte size overflow"), 0},
       {plan.reduce_splits.data(), checked_vec_bytes(plan.reduce_splits, "reduce_splits byte size overflow"), 0},
       {plan.reduce_src_entries.data(), checked_vec_bytes(plan.reduce_src_entries, "reduce_src_entries byte size overflow"), 0}}};

  size_t total_bytes = 0;
  for (auto& sec : sections) {
    if (sec.nbytes == 0) {
      continue;
    }
    SYMM_HOST_ASSERT(total_bytes <= std::numeric_limits<size_t>::max() - (kDataUnitBytes - 1), "Total plan descriptor byte size overflow");
    total_bytes = align_up(total_bytes, kDataUnitBytes);
    SYMM_HOST_ASSERT(sec.nbytes <= std::numeric_limits<size_t>::max() - total_bytes, "Total plan descriptor byte size overflow");
    sec.offset = total_bytes;
    total_bytes += sec.nbytes;
  }

  at::cuda::CUDAStream comm_stream = ctx_->comm_stream(buf_idx_);
  c10::cuda::CUDAStreamGuard stream_guard(comm_stream);

  const auto dev_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, dev_id);
  at::Tensor dev_buf = at::empty({static_cast<int64_t>(total_bytes)}, dev_opts);
  PooledCudaEvent upload_done_ev{};
  const uint8_t* dev_base = nullptr;
  if (total_bytes > 0) {
    const auto host_opts = torch::TensorOptions().dtype(torch::kByte).device(torch::kCPU).pinned_memory(true);
    at::Tensor host_pinned = at::empty({static_cast<int64_t>(total_bytes)}, host_opts);
    auto* dst_host = static_cast<uint8_t*>(host_pinned.data_ptr());
    for (const auto& sec : sections) {
      if (sec.nbytes > 0) {
        std::memcpy(dst_host + sec.offset, sec.src, sec.nbytes);
      }
    }
    SYMM_HOST_ASSERT(reinterpret_cast<uintptr_t>(dev_buf.data_ptr()) % kDataUnitBytes == 0, "Uploaded plan descriptor tensor must be 16-byte aligned");
    dev_buf.copy_(host_pinned, /*non_blocking=*/true);
    upload_done_ev = ctx_->acquire_event();
    upload_done_ev.record(comm_stream.stream());
    dev_base = static_cast<const uint8_t*>(dev_buf.data_ptr());
  }

  const std::array<uint32_t, kMaxDataGroups> reduce_group_base_units = (plan.kind == TransferPlanKind::kReduce)
      ? extract_reduce_group_base_units(plan.local_slot_layout, plan.num_groups)
      : std::array<uint32_t, kMaxDataGroups>{0, 0, 0};

  const auto section_ptr = [dev_base](const PackedSection& sec) -> const void* { return sec.nbytes > 0 ? static_cast<const void*>(dev_base + sec.offset) : nullptr; };
  return std::shared_ptr<PreparedPlan>(new PreparedPlan(
      plan,
      std::move(dev_buf),
      std::move(upload_done_ev),
      buffer_instance_id_,
      dev_id,
      static_cast<const ChunkTask*>(section_ptr(sections[0])),
      static_cast<const ReduceSplitDesc*>(section_ptr(sections[1])),
      static_cast<const ReduceSrcEntry*>(section_ptr(sections[2])),
      reduce_group_base_units));
}

int SymmBuffer::prepare_next_slot() {
  const int s = static_cast<int>(epoch_ % static_cast<uint64_t>(num_slots_));
  SlotState& slot = slots_[static_cast<size_t>(s)];
  if (slot.deferred_reduce.has_value()) {
    (void)flush_deferred_reduce_up_to(slot.deferred_reduce->epoch, nullptr, /*prefer_wait_stream_for_target=*/false, /*from_release=*/false);
  }
  SYMM_HOST_ASSERT(
      slot.zero_copy_epoch == 0,
      "Symmetric buffer slot " + std::to_string(s) + " (buf_idx=" + std::to_string(buf_idx_) + ") is still held by an unreleased zero-copy result from epoch " +
          std::to_string(slot.zero_copy_epoch) + "; call work.release() before reusing slot");
  return s;
}

LsaPeerAddrs SymmBuffer::make_slot_peer_addrs(int world_size, size_t slot_byte_base) const {
  LsaPeerAddrs slot_peer_addrs{};
  for (int r = 0; r < world_size; ++r) {
    slot_peer_addrs.addr[r] = reinterpret_cast<uintptr_t>(ctx_->peer_data_ptr(buf_idx_, r)) + slot_byte_base;
  }
  return slot_peer_addrs;
}

void SymmBuffer::emit_wait_epoch(cudaStream_t s, PeerMask mask, const SlotStepCtx& step, const char* phase, uint64_t target, bool wait_released_from) const {
  if (mask == 0u) {
    return;
  }
  SymmWorkspace* local_ws = ctx_->local_workspace();
  uint64_t* addrs[kMaxLsaRanks];
  int peers[kMaxLsaRanks];
  const size_t count = collect_peer_signals(mask, addrs, peers, [&](int peer) {
    return wait_released_from ? local_ws->released_from_ptr(buf_idx_, step.slot_idx, peer) : local_ws->data_ready_epoch_ptr(buf_idx_, step.slot_idx, peer);
  });
  if (step.timeout_ms > 0) {
    const uint64_t* addrs_const[kMaxLsaRanks];
    for (size_t i = 0; i < count; ++i) {
      addrs_const[i] = addrs[i];
    }
    launch_debug_wait(
        s,
        addrs_const,
        peers,
        static_cast<int>(count),
        step.plan.rank,
        buf_idx_,
        step.slot_idx,
        phase,
        target,
        static_cast<uint64_t>(step.timeout_ms),
        step.debug_wait_kernel);
  }
  stream_wait_value64_batch(reinterpret_cast<CUstream>(s), addrs, count, target);
}

void SymmBuffer::emit_phase_d_credit_wait(cudaStream_t s, const SlotStepCtx& step, bool fuse_in_kernel, const char* phase_name) {
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  if (step.epoch <= num_slots_u64) {
    return;
  }
  slots_[static_cast<size_t>(step.slot_idx)].ev_release.wait_if_different_stream(s);
  if (!fuse_in_kernel) {
    emit_wait_epoch(s, step.plan.peers.notify_mask, step, phase_name, step.epoch - num_slots_u64, /*wait_released_from=*/true);
  }
}

void SymmBuffer::emit_ce_send(
    const at::cuda::CUDAStream& exec_s,
    const SlotStepCtx& step,
    PeerMask mask,
    const CeSegList& segs,
    const DataConstPtrs& in_ptrs,
    const void* lse) {
  cudaStream_t raw_stream = exec_s.stream();
  if (step.kb.has_value()) {
    c10::cuda::CUDAStreamGuard stream_guard(exec_s);
    magi_attn_ext::produce(step.kb);
  }

  if (!segs.empty()) {
    SYMM_HOST_ASSERT(segs.size() <= kMaxCeSegments, "CE segment count exceeds kMaxCeSegments");
    const LsaPeerAddrs slot_addrs = make_slot_peer_addrs(step.plan.world_size, static_cast<size_t>(step.slot_idx) * slot_stride_bytes_);
    void* ce_dsts[kMaxCeSegments];
    const void* ce_srcs[kMaxCeSegments];
    size_t ce_sizes[kMaxCeSegments];
    for (size_t i = 0; i < segs.size(); ++i) {
      const CeSegment& seg = segs[i];
      const auto* src_base = static_cast<const uint8_t*>(seg.group_idx < kMaxDataGroups ? in_ptrs[seg.group_idx] : lse);
      ce_srcs[i] = src_base + seg.src_byte_off;
      ce_dsts[i] = reinterpret_cast<void*>(slot_addrs.addr[seg.dst_lsa_rank] + seg.dst_byte_off);
      ce_sizes[i] = static_cast<size_t>(seg.nbytes);
    }
    copy_engine_push(raw_stream, ce_dsts, ce_srcs, ce_sizes, segs.size());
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

SendControlArgs SymmBuffer::make_send_ctrl(const SlotStepCtx& step) const {
  SymmWorkspace* local_ws = ctx_->local_workspace();
  const uint64_t num_slots_u64 = static_cast<uint64_t>(num_slots_);
  const bool is_reduce = (step.plan.kind == TransferPlanKind::kReduce);
  const PeerMask notify = step.plan.peers.notify_mask;
  SendControlArgs ctrl{};
  ctrl.local_ws = local_ws;
  ctrl.cta_done_counter = local_ws->cta_done_counter_ptr(buf_idx_, step.slot_idx);
  ctrl.kernel_barrier_d_val = step.kb.has_value() ? step.kb->view().d_val : nullptr;
  ctrl.epoch = step.epoch;
  ctrl.prev_epoch = (step.epoch > num_slots_u64) ? (step.epoch - num_slots_u64) : 0ULL;
  ctrl.timeout_ms = static_cast<uint64_t>(step.timeout_ms);
  ctrl.buf_idx = buf_idx_;
  ctrl.slot_idx = step.slot_idx;
  ctrl.self_rank = step.plan.rank;
  ctrl.remote_notify_mask = notify;
  ctrl.wait_release_mask = (step.epoch > num_slots_u64) ? notify : 0u;
  ctrl.remote_wait_mask = is_reduce ? 0u : step.plan.peers.wait_mask;
  ctrl.is_reduce_phase = is_reduce ? 1u : 0u;
  return ctrl;
}

void SymmBuffer::emit_send(
    const at::cuda::CUDAStream& exec_s,
    const SlotStepCtx& step,
    SendBackend send_backend,
    const SharedPreparedPlan& prepared,
    size_t slot_byte_base,
    const DataConstPtrs& in_ptrs,
    const void* in_lse_ptr,
    SymmDType in_dt,
    SymmDType comm_dt) {
  const TransferPlan& plan = step.plan;
  const bool is_reduce = (plan.kind == TransferPlanKind::kReduce);
  const cudaStream_t raw_stream = exec_s.stream();
  emit_phase_d_credit_wait(raw_stream, step, send_backend != SendBackend::kCopyEngine, is_reduce ? "reduce_phase_d_released_from" : "cast_phase_d_released_from");

  if (send_backend == SendBackend::kCopyEngine) {
    emit_ce_send(exec_s, step, plan.peers.notify_mask, plan.ce_segments, in_ptrs, is_reduce ? nullptr : in_lse_ptr);
    return;
  }

  const SendControlArgs ctrl = make_send_ctrl(step);
  const LsaPeerAddrs slot_addrs = make_slot_peer_addrs(plan.world_size, slot_byte_base);
  const ChunkTask* d_tasks = prepared->chunk_tasks();
  const size_t n_tasks = plan.chunk_tasks.size();
  if (send_backend == SendBackend::kTma) {
    launch_cast_tma_send(raw_stream, d_tasks, n_tasks, in_ptrs, in_lse_ptr, slot_addrs, peer_ws_addrs_, ctrl, step.send_kernel);
  } else {
    launch_reduce_cast_send(raw_stream, d_tasks, n_tasks, in_ptrs, in_lse_ptr, in_dt, comm_dt, slot_addrs, peer_ws_addrs_, ctrl, step.send_kernel);
  }
}

void SymmBuffer::release_slot_on_stream(int slot_idx, uint64_t epoch_val, cudaStream_t release_stream) {
  const int ws = ctx_->group_size();
  if (ws <= 1) {
    return;
  }
  SlotState& slot = slots_[static_cast<size_t>(slot_idx)];
  slot.ev_release.wait_if_different_stream(release_stream);

  const int self_rank = ctx_->group_rank();
  uint64_t* rel_dsts[kMaxLsaRanks];
  size_t dst_count = 0;
  for (int r = 0; r < ws; ++r) {
    if (r != self_rank) {
      rel_dsts[dst_count++] = SymmWorkspace::released_from_ptr(ctx_->peer_workspace(r), buf_idx_, slot_idx, self_rank);
    }
  }
  stream_write_value64_batch(reinterpret_cast<CUstream>(release_stream), rel_dsts, dst_count, epoch_val);
  slot.ev_release.record(release_stream);
}

void SymmBuffer::release_slot(int slot_idx, uint64_t expected_epoch, cudaStream_t release_stream) {
  check_alive();
  check_slot_idx(slot_idx);

  SlotState& slot = slots_[static_cast<size_t>(slot_idx)];
  SYMM_HOST_ASSERT(
      slot.zero_copy_epoch != 0,
      "Invalid or duplicate release_slot on slot " + std::to_string(slot_idx) + " (buf_idx=" + std::to_string(buf_idx_) + "): slot is not currently in use");
  SYMM_HOST_ASSERT(
      slot.zero_copy_epoch == expected_epoch,
      "release_slot epoch mismatch on slot " + std::to_string(slot_idx) + ": expected " + std::to_string(slot.zero_copy_epoch) + ", got " +
          std::to_string(expected_epoch));

  const int stream_dev = get_stream_device(release_stream);
  SYMM_HOST_ASSERT(
      stream_dev == ctx_->device_id(),
      "release_slot stream device (" + std::to_string(stream_dev) + ") does not match SymmContext device_id (" + std::to_string(ctx_->device_id()) + ")");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx_->device_id()));
  assert_stream_not_capturing(release_stream, "release_slot");

  slot.ev_recv_ready.wait_if_different_stream(release_stream);
  release_slot_on_stream(slot_idx, expected_epoch, release_stream);
  slot.zero_copy_epoch = 0;
  ctx_->release_slot_lease(buf_idx_);
}

SymmBuffer::CastReturnTuple SymmBuffer::group_cast(
    const std::vector<at::Tensor>& inputs,
    const std::shared_ptr<PreparedPlan>& prepared_plan,
    const std::optional<std::vector<at::Tensor>>& outputs,
    const std::optional<at::Tensor>& input_lse,
    const std::optional<at::Tensor>& output_lse,
    bool zero_copy,
    std::optional<magi_attn_ext::KernelBarrier> kernel_barrier,
    int64_t debug_wait_timeout_ms,
    cudaEvent_t input_ready_event) {
  // Phase A: Stream capture check & input/output/LSE/plan validation.
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = enter_collective_stream(prepared_plan, TransferPlanKind::kCast, "group_cast", debug_wait_timeout_ms, inputs.size());
  const TransferPlan& plan = prepared_plan->plan();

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

  // Phase B: Pre-resolve JIT kernels before touching epoch_, slots, or stream state so
  // compilation failures never advance epoch_ or leave peers waiting on missing signals.
  const SendBackend send_backend = plan.can_use_ce ? SendBackend::kCopyEngine : SendBackend::kTma;
  const uint64_t next_epoch = epoch_ + 1;
  const bool ce_needs_debug_wait = (send_backend == SendBackend::kCopyEngine) && (debug_wait_timeout_ms > 0) &&
      (((next_epoch > static_cast<uint64_t>(num_slots_)) && (plan.peers.notify_mask != 0u)) || (plan.peers.wait_mask != 0u));
  SharedKernel send_kernel = (send_backend == SendBackend::kTma) ? resolve_cast_tma_send_kernel() : nullptr;
  SharedKernel debug_wait_kernel = ce_needs_debug_wait ? resolve_debug_wait_kernel() : nullptr;

  const int s = prepare_next_slot();
  const size_t s_idx = static_cast<size_t>(s);
  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;

  at::cuda::CUDAStream exec_cuda_stream = ctx_->comm_stream(buf_idx_);
  cudaStream_t raw_exec_stream = exec_cuda_stream.stream();

  if (send_backend != SendBackend::kCopyEngine) {
    prepared_plan->ensure_ready_on_stream(exec_cuda_stream);
  }

  std::vector<at::Tensor> result_outputs;
  std::optional<at::Tensor> result_output_lse;
  if (zero_copy) {
    result_outputs.reserve(static_cast<size_t>(num_groups));
    for (int g = 0; g < num_groups; ++g) {
      const at::Tensor& in_g = inputs[static_cast<size_t>(g)];
      const auto opts = torch::TensorOptions().dtype(in_g.scalar_type()).device(torch::kCUDA, dev_id);
      result_outputs.push_back(torch::from_blob(local_slot_base + plan.local_slot_layout.group_offset[g], make_token_replaced_shape(in_g, plan.out_num_tokens), opts));
    }
    if (plan.has_lse) {
      const auto lse_opts = torch::TensorOptions().dtype(input_lse->scalar_type()).device(torch::kCUDA, dev_id);
      result_output_lse = torch::from_blob(local_slot_base, {static_cast<int64_t>(plan.out_num_tokens), static_cast<int64_t>(plan.num_heads)}, lse_opts);
    }
  } else {
    result_outputs = outputs.has_value() ? *outputs : allocate_group_outputs(inputs, plan.out_num_tokens);
    result_output_lse = resolve_output_lse(plan.has_lse, output_lse, input_lse, plan);
  }

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const uint64_t e = ++epoch_;
  const SlotStepCtx step{s, e, plan, debug_wait_timeout_ms, kernel_barrier, std::move(send_kernel), std::move(debug_wait_kernel)};
  SlotState& slot = slots_[s_idx];

  // Phase C: Input stream fence & CUDACachingAllocator record_stream lifetimes.
  if (caller_stream.stream() != raw_exec_stream) {
    if (input_ready_event != nullptr) {
      CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
    }
    if (input_ready_event == nullptr || !zero_copy) {
      slot.ev_in.record(caller_stream.stream());
      slot.ev_in.wait(raw_exec_stream);
    }
    record_tensors_on_stream(inputs, plan.has_lse ? input_lse : std::nullopt, exec_cuda_stream, kernel_barrier);
    if (!zero_copy) {
      record_tensors_on_stream(result_outputs, result_output_lse, exec_cuda_stream);
    }
  } else if (input_ready_event != nullptr) {
    CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(raw_exec_stream, input_ready_event, 0));
  }

  // Phase D & E: Slot credit wait, send payload, and publish data_ready_epoch = e.
  const DataConstPtrs in_ptrs = extract_const_data_ptrs(inputs);
  const void* in_lse_ptr = plan.has_lse ? input_lse->data_ptr() : nullptr;
  emit_send(exec_cuda_stream, step, send_backend, prepared_plan, slot_byte_base, in_ptrs, in_lse_ptr);

  // Phase F: Receive wait on local data_ready_epoch >= e + BARRIER(SYS).
  if (send_backend == SendBackend::kCopyEngine) {
    emit_wait_epoch(raw_exec_stream, plan.peers.wait_mask, step, "cast_phase_f_data_ready", e, /*wait_released_from=*/false);
  }

  // Phase G, H & I: Commit zero-copy lease OR copy out & release slot, then record completion event.
  if (zero_copy) {
    slot.ev_recv_ready.record(raw_exec_stream);
    ctx_->acquire_slot_lease(buf_idx_);
    slot.zero_copy_epoch = e;
  } else {
    for (int g = 0; g < num_groups; ++g) {
      if (plan.local_slot_layout.group_bytes[g] > 0) {
        CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
            result_outputs[static_cast<size_t>(g)].data_ptr(),
            local_slot_base + plan.local_slot_layout.group_offset[g],
            plan.local_slot_layout.group_bytes[g],
            cudaMemcpyDeviceToDevice,
            raw_exec_stream));
      }
    }
    if (plan.has_lse && plan.local_slot_layout.lse_bytes > 0) {
      CUDA_RUNTIME_CHECK(cudaMemcpyAsync(result_output_lse->data_ptr(), local_slot_base, plan.local_slot_layout.lse_bytes, cudaMemcpyDeviceToDevice, raw_exec_stream));
    }
    release_slot_on_stream(s, e, raw_exec_stream);
  }

  done_ev->record(raw_exec_stream);
  return std::make_tuple(std::move(result_outputs), std::move(result_output_lse), s, e, std::move(done_ev));
}

SymmBuffer::ReduceReturnTuple SymmBuffer::group_reduce(
    const std::vector<at::Tensor>& inputs,
    const std::shared_ptr<PreparedPlan>& prepared_plan,
    const std::optional<std::vector<at::Tensor>>& outputs,
    const std::string& reduce_op,
    bool acc_reduce,
    std::optional<at::ScalarType> comm_dtype,
    const std::optional<at::Tensor>& input_lse,
    const std::optional<at::Tensor>& output_lse,
    std::optional<magi_attn_ext::KernelBarrier> kernel_barrier,
    int64_t debug_wait_timeout_ms,
    bool deterministic) {
  // Phase A: Stream capture check & input/output/LSE/comm_dtype/plan validation.
  check_alive();
  const int dev_id = ctx_->device_id();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_id));
  at::cuda::CUDAStream caller_stream = enter_collective_stream(prepared_plan, TransferPlanKind::kReduce, "group_reduce", debug_wait_timeout_ms, inputs.size());
  const TransferPlan& plan = prepared_plan->plan();

  const SymmReduceOp symm_op = parse_symm_reduce_op(reduce_op);
  const bool is_lse = (symm_op == SymmReduceOp::kLse);
  SYMM_HOST_ASSERT(plan.has_lse == is_lse, "TransferPlan has_lse must match (reduce_op == 'lse')");

  const int num_groups = plan.num_groups;
  std::array<size_t, kMaxDataGroups> elems_per_token = {0, 0, 0};
  at::ScalarType in_sc = at::ScalarType::Undefined;
  for (int g = 0; g < num_groups; ++g) {
    const at::Tensor& x = inputs[static_cast<size_t>(g)];
    const size_t tb = validate_input_group_tensor(x, g, dev_id, plan.input_tb[static_cast<size_t>(g)], g > 0 ? std::optional<at::ScalarType>(in_sc) : std::nullopt);
    if (g == 0) {
      in_sc = x.scalar_type();
    } else if (is_lse) {
      SYMM_HOST_ASSERT(x.sizes() == inputs[0].sizes(), "group_reduce with reduce_op='lse' requires identical shape across all input groups");
    } else {
      SYMM_HOST_ASSERT(x.size(0) == inputs[0].size(0), "group_reduce requires identical token dimension size(0) across all input groups");
    }
    SYMM_HOST_ASSERT(
        x.size(0) >= static_cast<int64_t>(plan.in_num_tokens),
        "input[" + std::to_string(g) + "].size(0) (" + std::to_string(x.size(0)) + ") must be >= plan.in_num_tokens (" + std::to_string(plan.in_num_tokens) + ")");
    elems_per_token[static_cast<size_t>(g)] = tb / static_cast<size_t>(x.element_size());
  }

  size_t head_dim = 0;
  if (is_lse) {
    const at::Tensor& in0 = inputs[0];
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
  (void)compute_and_validate_group_tb(elems_per_token, num_groups, static_cast<size_t>(c10::elementSize(eff_out_sc)), plan.output_tb, "output_tb");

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

  // Phase B: Pre-resolve both send and deferred-epilogue JIT kernels before touching
  // epoch_, slots, or stream state so compilation failures never advance epoch_ or
  // strand peers waiting on unpublished released_from signals.
  SYMM_HOST_ASSERT(!plan.reduce_splits.empty() || (plan.peers.wait_mask == 0u && !plan.has_self_source), "Empty reduce_splits cannot have active incoming sources");
  const SendBackend send_backend = select_reduce_send_backend(plan, in_sc == eff_comm_sc);
  const SymmDType in_dt = to_symm_dtype(in_sc), comm_dt = to_symm_dtype(eff_comm_sc), out_dt = to_symm_dtype(eff_out_sc);
  const uint64_t next_epoch = epoch_ + 1;
  const bool ce_needs_phase_d_debug =
      (send_backend == SendBackend::kCopyEngine) && (debug_wait_timeout_ms > 0) && (next_epoch > static_cast<uint64_t>(num_slots_)) && (plan.peers.notify_mask != 0u);
  const bool epilogue_needs_wait = (plan.peers.wait_mask != 0u);
  const bool epilogue_needs_reduce = (plan.out_num_tokens > 0 && !plan.reduce_splits.empty());

  SharedKernel send_kernel;
  if (send_backend == SendBackend::kTma) {
    send_kernel = resolve_cast_tma_send_kernel();
  } else if (send_backend == SendBackend::kTmaCast) {
    send_kernel = resolve_reduce_cast_send_kernel(in_dt, comm_dt);
  }
  SharedKernel debug_wait_kernel = (ce_needs_phase_d_debug || (epilogue_needs_wait && debug_wait_timeout_ms > 0)) ? resolve_debug_wait_kernel() : nullptr;
  SharedKernel epilogue_wait_kernel = epilogue_needs_wait ? (debug_wait_timeout_ms > 0 ? debug_wait_kernel : resolve_signal_wait_gate_kernel()) : nullptr;
  SharedKernel epilogue_reduce_kernel =
      epilogue_needs_reduce ? resolve_reduce_owner_kernel(out_dt, comm_dt, lse_symm_dtype, symm_op, num_groups, acc_reduce, deterministic) : nullptr;

  const int s = prepare_next_slot();
  const size_t s_idx = static_cast<size_t>(s);

  ensure_capacity(plan.max_slot_bytes);
  const size_t slot_byte_base = s_idx * slot_stride_bytes_;
  uint8_t* local_slot_base = static_cast<uint8_t*>(ctx_->local_data_ptr(buf_idx_)) + slot_byte_base;

  at::cuda::CUDAStream send_cuda_stream = ctx_->comm_stream(buf_idx_);
  cudaStream_t raw_send_stream = send_cuda_stream.stream();

  if (send_backend != SendBackend::kCopyEngine) {
    prepared_plan->ensure_ready_on_stream(send_cuda_stream);
  }

  std::vector<at::Tensor> result_outputs = outputs.has_value() ? *outputs : allocate_group_outputs(inputs, plan.out_num_tokens, eff_out_sc);
  std::optional<at::Tensor> result_output_lse = resolve_output_lse(is_lse, output_lse, input_lse, plan);

  auto done_ev = std::make_shared<PooledCudaEvent>(ctx_->acquire_event());
  const uint64_t e = ++epoch_;
  const SlotStepCtx step{s, e, plan, debug_wait_timeout_ms, kernel_barrier, std::move(send_kernel), std::move(debug_wait_kernel)};
  SlotState& slot = slots_[s_idx];

  // Phase C: Input/output stream fences and allocator lifetime registrations.
  const cudaStream_t raw_caller = caller_stream.stream();
  slot.ev_in.record(raw_caller);
  if (raw_caller != raw_send_stream) {
    slot.ev_in.wait(raw_send_stream);
    record_tensors_on_stream(inputs, is_lse ? input_lse : std::nullopt, send_cuda_stream, kernel_barrier);
  }

  // Phase D & E: Slot credit wait, first-hop send dispatch, and deferred epilogue state setup.
  const DataConstPtrs in_ptrs = extract_const_data_ptrs(inputs);
  const void* in_lse_ptr = is_lse ? input_lse->data_ptr() : nullptr;
  emit_send(send_cuda_stream, step, send_backend, prepared_plan, slot_byte_base, in_ptrs, in_lse_ptr, in_dt, comm_dt);
  slot.ev_sent.record(raw_send_stream);

  DeferredReduceState deferred{
      e,
      local_slot_base,
      elems_per_token,
      head_dim,
      out_dt,
      comm_dt,
      lse_symm_dtype,
      symm_op,
      acc_reduce,
      deterministic,
      debug_wait_timeout_ms,
      caller_stream,
      {},
      std::move(result_outputs),
      std::move(result_output_lse),
      prepared_plan,
      std::move(epilogue_wait_kernel),
      std::move(epilogue_reduce_kernel)};

  // Phase F-I: Defer full-SM epilogue to wait() on the consumer stream.
  return commit_deferred(s, std::move(deferred), std::move(done_ev));
}

} // namespace magi_attn_comm::grpcoll_symm
