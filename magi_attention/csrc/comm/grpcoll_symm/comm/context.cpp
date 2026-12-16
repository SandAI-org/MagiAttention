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

// Sole translation unit in magi_attn_comm_symm permitted to include <nccl.h> and <nccl_device/core.h>.
#include <nccl.h>
#include <nccl_device/core.h>

#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>

#include <grpcoll_symm/common/math.cuh>

#include "../driver/cuda_driver.hpp"
#include "context.hpp"

#ifndef MAGI_SYMM_TORCH_NCCL_VERSION_CODE
#error "MAGI_SYMM_TORCH_NCCL_VERSION_CODE must be defined by setup.py"
#endif

SYMM_STATIC_ASSERT(
    NCCL_VERSION_CODE == MAGI_SYMM_TORCH_NCCL_VERSION_CODE && NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 4),
    "Compile-time NCCL headers must match torch.cuda.nccl.version() and be >= 2.30.4");

namespace magi_attn_comm::grpcoll_symm {

// ---------------------------------------------------------------------------
// SymmAllocation and SymmWindow implementations
// ---------------------------------------------------------------------------

namespace {

constexpr size_t kMaxSlotAlignableSize = std::numeric_limits<size_t>::max() - (kSlotAlignBytes - 1);

// Polls ncclCommGetAsyncError until any nonblocking communicator worker thread finishes
// (config.blocking == 0), ensuring &win_ and backing memory are no longer accessed asynchronously.
void complete_nccl_comm_op(ncclComm_t comm, ncclResult_t op_result) {
  ncclResult_t async_state = ncclSuccess;
  do {
    const ncclResult_t query_res = ncclCommGetAsyncError(comm, &async_state);
    if (query_res != ncclSuccess) {
      NCCL_CHECK(query_res);
    }
    if (async_state == ncclInProgress) {
      std::this_thread::yield();
    }
  } while (async_state == ncclInProgress);

  if (op_result != ncclSuccess && op_result != ncclInProgress) {
    NCCL_CHECK(op_result);
  }
  NCCL_CHECK(async_state);
}

void drain_nccl_comm_noexcept(ncclComm_t comm) noexcept {
  if (comm == nullptr) {
    return;
  }
  ncclResult_t async_state = ncclSuccess;
  do {
    if (ncclCommGetAsyncError(comm, &async_state) != ncclSuccess) {
      break;
    }
    if (async_state == ncclInProgress) {
      std::this_thread::yield();
    }
  } while (async_state == ncclInProgress);
}

size_t grow_or_register_data_window(SymmWindow& win, ncclComm* comm, size_t min_bytes, int group_size, int device_id, int buf_idx, int active_leases) {
  SYMM_HOST_ASSERT(min_bytes > 0 && min_bytes <= kMaxSlotAlignableSize, "ensure_data_window requires min_bytes in (0, SIZE_MAX - (kSlotAlignBytes - 1)]");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id));
  const size_t target_bytes = align_up(min_bytes, kSlotAlignBytes);
  if (!win.is_registered() || win.size() < target_bytes) {
    SYMM_HOST_ASSERT(
        active_leases == 0,
        "Cannot grow or register symmetric data window for buf_idx=" + std::to_string(buf_idx) + " while " + std::to_string(active_leases) +
            " zero-copy slot lease(s) are active");
    if (win.is_registered()) {
      CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
      SymmWindow new_win(comm, target_bytes, group_size, device_id);
      win.deregister();
      win = std::move(new_win);
    } else {
      win = SymmWindow(comm, target_bytes, group_size, device_id);
    }
  }
  return win.size();
}

} // namespace

SymmAllocation::SymmAllocation(size_t size, int device_id, cudaStream_t init_stream) : device_id_(device_id) {
  SYMM_HOST_ASSERT(size > 0 && size <= kMaxSlotAlignableSize, "SymmAllocation requires size in (0, SIZE_MAX - (kSlotAlignBytes - 1)]");
  SYMM_HOST_ASSERT(device_id >= 0, "SymmAllocation requires a valid non-negative CUDA device_id");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  size_ = align_up(size, kSlotAlignBytes);
  NCCL_CHECK(ncclMemAlloc(&ptr_, size_));
  try {
    SYMM_HOST_ASSERT(ptr_ != nullptr && reinterpret_cast<uintptr_t>(ptr_) % kSlotAlignBytes == 0, "ncclMemAlloc returned a null or non-4096B-aligned pointer");
    cudaStream_t zero_stream = init_stream != nullptr ? init_stream : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_id_)).stream();
    CUDA_RUNTIME_CHECK(cudaMemsetAsync(ptr_, 0, size_, zero_stream));
    CUDA_RUNTIME_CHECK(cudaStreamSynchronize(zero_stream));
  } catch (...) {
    (void)ncclMemFree(ptr_);
    ptr_ = nullptr;
    size_ = 0;
    throw;
  }
}

SymmAllocation::SymmAllocation(SymmAllocation&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), size_(std::exchange(other.size_, 0)), device_id_(std::exchange(other.device_id_, -1)) {}

SymmAllocation& SymmAllocation::operator=(SymmAllocation&& other) noexcept {
  if (this != &other) {
    if (ptr_ != nullptr) {
      with_cuda_device_noexcept(device_id_, [&](bool) { (void)ncclMemFree(ptr_); });
    }
    ptr_ = std::exchange(other.ptr_, nullptr);
    size_ = std::exchange(other.size_, 0);
    device_id_ = std::exchange(other.device_id_, -1);
  }
  return *this;
}

SymmAllocation::~SymmAllocation() noexcept {
  if (ptr_ != nullptr) {
    with_cuda_device_noexcept(device_id_, [&](bool) { (void)ncclMemFree(ptr_); });
    ptr_ = nullptr;
    size_ = 0;
  }
}

void SymmAllocation::reset() {
  if (ptr_ == nullptr) {
    return;
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  void* old_ptr = std::exchange(ptr_, nullptr);
  size_ = 0;
  NCCL_CHECK(ncclMemFree(old_ptr));
}

SymmWindow::SymmWindow(ncclComm* comm, size_t size, int n_ranks, int device_id, cudaStream_t init_stream)
    : allocation_(size, device_id, init_stream), comm_(comm), n_ranks_(n_ranks), device_id_(device_id) {
  SYMM_HOST_ASSERT(comm_ != nullptr, "SymmWindow requires a non-null ncclComm_t");
  SYMM_HOST_ASSERT(n_ranks_ >= 1 && n_ranks_ <= kMaxLsaRanks, "SymmWindow n_ranks must be within [1, kMaxLsaRanks]");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  complete_nccl_comm_op(comm_, ncclSuccess);
  const ncclResult_t reg_res = ncclCommWindowRegister(comm_, allocation_.ptr(), allocation_.size(), &win_, NCCL_WIN_COLL_SYMMETRIC);
  complete_nccl_comm_op(comm_, reg_res);
  try {
    SYMM_HOST_ASSERT(win_ != nullptr, "ncclCommWindowRegister returned a null ncclWindow_t");
    for (int r = 0; r < n_ranks_; ++r) {
      void* peer_ptr = nullptr;
      NCCL_CHECK(ncclGetLsaDevicePointer(win_, 0, r, &peer_ptr));
      SYMM_HOST_ASSERT(
          peer_ptr != nullptr && reinterpret_cast<uintptr_t>(peer_ptr) % kSlotAlignBytes == 0,
          "ncclGetLsaDevicePointer returned a null or misaligned pointer for rank " + std::to_string(r));
      lsa_peer_ptrs_[static_cast<size_t>(r)] = peer_ptr;
    }
  } catch (...) {
    if (win_ != nullptr) {
      (void)ncclCommWindowDeregister(comm_, win_);
      drain_nccl_comm_noexcept(comm_);
      win_ = nullptr;
    }
    throw;
  }
}

SymmWindow::SymmWindow(SymmWindow&& other) noexcept
    : allocation_(std::move(other.allocation_)),
      comm_(std::exchange(other.comm_, nullptr)),
      win_(std::exchange(other.win_, nullptr)),
      n_ranks_(std::exchange(other.n_ranks_, 0)),
      device_id_(std::exchange(other.device_id_, -1)),
      lsa_peer_ptrs_(std::exchange(other.lsa_peer_ptrs_, std::array<void*, kMaxLsaRanks>{})) {}

SymmWindow& SymmWindow::operator=(SymmWindow&& other) noexcept {
  if (this != &other) {
    if (win_ != nullptr) {
      with_cuda_device_noexcept(device_id_, [&](bool) {
        (void)ncclCommWindowDeregister(comm_, win_);
        drain_nccl_comm_noexcept(comm_);
      });
      win_ = nullptr;
    }
    allocation_ = std::move(other.allocation_);
    comm_ = std::exchange(other.comm_, nullptr);
    win_ = std::exchange(other.win_, nullptr);
    n_ranks_ = std::exchange(other.n_ranks_, 0);
    device_id_ = std::exchange(other.device_id_, -1);
    lsa_peer_ptrs_ = std::exchange(other.lsa_peer_ptrs_, std::array<void*, kMaxLsaRanks>{});
  }
  return *this;
}

SymmWindow::~SymmWindow() noexcept {
  if (win_ != nullptr) {
    with_cuda_device_noexcept(device_id_, [&](bool) {
      (void)ncclCommWindowDeregister(comm_, win_);
      drain_nccl_comm_noexcept(comm_);
    });
    win_ = nullptr;
    comm_ = nullptr;
    n_ranks_ = 0;
    lsa_peer_ptrs_.fill(nullptr);
  }
}

void SymmWindow::deregister() {
  if (win_ == nullptr) {
    allocation_.reset();
    return;
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  ncclWindow_t old_win = std::exchange(win_, nullptr);
  ncclComm_t old_comm = std::exchange(comm_, nullptr);
  n_ranks_ = 0;
  lsa_peer_ptrs_.fill(nullptr);

  // Deregister window handle and drain any async communicator worker prior to releasing physical memory.
  const ncclResult_t dereg_res = ncclCommWindowDeregister(old_comm, old_win);
  complete_nccl_comm_op(old_comm, dereg_res);
  allocation_.reset();
}

// ---------------------------------------------------------------------------
// SymmContext implementation
// ---------------------------------------------------------------------------

SymmContext::SymmContext(uintptr_t comm_ptr, int group_rank, int group_size, const std::vector<int>& group_ranks, int device_id)
    : comm_(reinterpret_cast<ncclComm*>(comm_ptr)), group_rank_(group_rank), group_size_(group_size) {
  SYMM_HOST_ASSERT(
      comm_ != nullptr,
      "SymmContext requires a non-null NCCL communicator pointer; run "
      "dist.barrier(group, device_ids=[torch.cuda.current_device()]) before querying _comm_ptr()");
  SYMM_HOST_ASSERT(
      group_size_ >= 1 && group_size_ <= kMaxLsaRanks,
      "SymmContext group_size (" + std::to_string(group_size_) + ") must be within [1, " + std::to_string(kMaxLsaRanks) + "]");
  SYMM_HOST_ASSERT(
      group_rank_ >= 0 && group_rank_ < group_size_,
      "SymmContext group_rank (" + std::to_string(group_rank_) + ") out of bounds for group_size " + std::to_string(group_size_));
  SYMM_HOST_ASSERT(static_cast<int>(group_ranks.size()) == group_size_, "SymmContext group_ranks length must equal group_size");

  std::unordered_set<int> seen_ranks;
  seen_ranks.reserve(group_ranks.size());
  for (int global_r : group_ranks) {
    SYMM_HOST_ASSERT(global_r >= 0, "SymmContext group_ranks entries must be non-negative");
    SYMM_HOST_ASSERT(seen_ranks.insert(global_r).second, "SymmContext group_ranks must not contain duplicates");
  }

  int current_device = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&current_device));
  if (device_id >= 0) {
    SYMM_HOST_ASSERT(
        current_device == device_id,
        "Current CUDA device (" + std::to_string(current_device) + ") does not match requested device_id (" + std::to_string(device_id) + ")");
  }
  device_id_ = current_device;

  int runtime_nccl_ver = 0;
  NCCL_CHECK(ncclGetVersion(&runtime_nccl_ver));
  SYMM_HOST_ASSERT(
      runtime_nccl_ver >= NCCL_VERSION_CODE,
      "Runtime libnccl.so.2 version (" + std::to_string(runtime_nccl_ver) +
          ") is older than compile-time "
          "NCCL_VERSION_CODE (" +
          std::to_string(NCCL_VERSION_CODE) + ")");

  SYMM_HOST_ASSERT(
      can_use_64_bit_stream_mem_ops(device_id_),
      "CUDA device " + std::to_string(device_id_) + " does not support 64-bit stream memory operations (CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS != 1)");

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_CHECK(ncclCommQueryProperties(comm_, &props));
  SYMM_HOST_ASSERT(props.deviceApiSupport, "NCCL communicator does not support Symmetric Memory Device API (props.deviceApiSupport == 0)");
  SYMM_HOST_ASSERT(
      props.cudaDev == device_id_,
      "NCCL communicator cudaDev (" + std::to_string(props.cudaDev) + ") does not match current CUDA device (" + std::to_string(device_id_) + ")");
  SYMM_HOST_ASSERT(
      props.nRanks == group_size_ && props.rank == group_rank_,
      "NCCL communicator (rank=" + std::to_string(props.rank) + ", nRanks=" + std::to_string(props.nRanks) +
          ") does not match ProcessGroup (rank=" + std::to_string(group_rank_) + ", size=" + std::to_string(group_size_) + ")");

  // Validate hardware stream-connection headroom before checking LSA team rank order or
  // issuing collective NCCL window registration.
  DeviceStreamPool::instance(device_id_).validate_connection_headroom();

  const ncclTeam_t lsa_team = ncclTeamLsa(comm_);
  SYMM_HOST_ASSERT(
      lsa_team.nRanks == group_size_ && lsa_team.rank == group_rank_,
      "ProcessGroup is not a single intra-node LSA team with matching rank order (lsa.nRanks=" + std::to_string(lsa_team.nRanks) +
          ", lsa.rank=" + std::to_string(lsa_team.rank) + ", group_size=" + std::to_string(group_size_) + ", group_rank=" + std::to_string(group_rank_) + ")");

  workspace_window_ = SymmWindow(comm_, sizeof(SymmWorkspace), group_size_, device_id_);
  closed_ = false;
}

SymmContext::~SymmContext() noexcept {
  if (!closed_) {
    try {
      close_impl(true);
    } catch (...) {
    }
  }
}

void SymmContext::close() {
  close_impl(false);
}

void SymmContext::close_impl(bool from_dtor) {
  if (closed_) {
    return;
  }
  if (!from_dtor) {
    for (int b = 0; b < kNumBuffers; ++b) {
      const int leases = active_slot_leases_[static_cast<size_t>(b)];
      SYMM_HOST_ASSERT(
          leases == 0,
          "Cannot close SymmContext while buf_idx=" + std::to_string(b) + " still holds " + std::to_string(leases) + " unreleased zero-copy slot lease(s)");
    }
  }

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

  for (int b = 0; b < kNumBuffers; ++b) {
    if (data_windows_[static_cast<size_t>(b)].is_registered()) {
      data_windows_[static_cast<size_t>(b)].deregister();
    }
  }
  if (workspace_window_.is_registered()) {
    workspace_window_.deregister();
  }
  retired_epoch_.fill(0);
  retired_num_slots_.fill(0);
  buffer_attached_.fill(false);
  active_slot_leases_.fill(0);
  comm_ = nullptr;
  closed_ = true;
}

size_t SymmContext::ensure_data_window(int buf_idx, size_t min_bytes) {
  check_open();
  check_buf_idx(buf_idx);
  const size_t idx = static_cast<size_t>(buf_idx);
  return grow_or_register_data_window(data_windows_[idx], comm_, min_bytes, group_size_, device_id_, buf_idx, active_slot_leases_[idx]);
}

size_t SymmContext::data_window_size(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return data_windows_[static_cast<size_t>(buf_idx)].size();
}

const SymmWindow& SymmContext::checked_data_window(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  const SymmWindow& win = data_windows_[static_cast<size_t>(buf_idx)];
  SYMM_HOST_ASSERT(win.is_registered(), "Data SymmWindow is not registered for buf_idx=" + std::to_string(buf_idx));
  return win;
}

void* SymmContext::local_data_ptr(int buf_idx) const {
  return checked_data_window(buf_idx).local_ptr();
}

void* SymmContext::peer_data_ptr(int buf_idx, int lsa_rank) const {
  return checked_data_window(buf_idx).lsa_peer_ptr(lsa_rank);
}

uint64_t SymmContext::attach_buffer(int buf_idx, int num_slots) {
  check_open();
  check_buf_idx(buf_idx);
  const size_t idx = static_cast<size_t>(buf_idx);
  SYMM_HOST_ASSERT(!buffer_attached_[idx], "A SymmBuffer is already attached to SymmContext for buf_idx=" + std::to_string(buf_idx));
  if (retired_epoch_[idx] > 0) {
    SYMM_HOST_ASSERT(
        retired_num_slots_[idx] == num_slots,
        "Cannot re-attach SymmBuffer on buf_idx=" + std::to_string(buf_idx) + " with num_slots=" + std::to_string(num_slots) + " after prior buffer retired at epoch " +
            std::to_string(retired_epoch_[idx]) + " with num_slots=" + std::to_string(retired_num_slots_[idx]));
  }
  buffer_attached_[idx] = true;
  return retired_epoch_[idx];
}

void SymmContext::detach_buffer(int buf_idx, int num_slots, uint64_t last_epoch) noexcept {
  if (buf_idx < 0 || buf_idx >= kNumBuffers) {
    return;
  }
  const size_t idx = static_cast<size_t>(buf_idx);
  retired_epoch_[idx] = last_epoch;
  if (last_epoch > 0) {
    retired_num_slots_[idx] = num_slots;
  }
  buffer_attached_[idx] = false;
  active_slot_leases_[idx] = 0;
}

void SymmContext::acquire_slot_lease(int buf_idx) {
  check_open();
  check_buf_idx(buf_idx);
  ++active_slot_leases_[static_cast<size_t>(buf_idx)];
}

void SymmContext::release_slot_lease(int buf_idx) noexcept {
  if (buf_idx < 0 || buf_idx >= kNumBuffers) {
    return;
  }
  const size_t idx = static_cast<size_t>(buf_idx);
  if (active_slot_leases_[idx] > 0) {
    --active_slot_leases_[idx];
  }
}

} // namespace magi_attn_comm::grpcoll_symm
