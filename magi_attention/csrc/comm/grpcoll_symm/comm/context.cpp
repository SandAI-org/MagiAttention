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

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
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
// Environment and EventPool / DeviceStreamPool implementations
// ---------------------------------------------------------------------------

int read_cuda_device_max_connections() {
  const char* raw = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
  if (raw == nullptr) {
    return 8;
  }

  const std::string str(raw);
  size_t first = 0;
  while (first < str.size() && std::isspace(static_cast<unsigned char>(str[first]))) {
    ++first;
  }
  size_t last = str.size();
  while (last > first && std::isspace(static_cast<unsigned char>(str[last - 1]))) {
    --last;
  }
  SYMM_HOST_ASSERT(first < last, "Invalid CUDA_DEVICE_MAX_CONNECTIONS='" + str + "': expected a positive integer");

  const std::string trimmed = str.substr(first, last - first);
  size_t parsed_len = 0;
  long long parsed_val = 0;
  try {
    parsed_val = std::stoll(trimmed, &parsed_len, 10);
  } catch (const std::exception&) {
    SYMM_HOST_ASSERT(false, "Invalid CUDA_DEVICE_MAX_CONNECTIONS='" + str + "': expected a positive integer");
  }
  SYMM_HOST_ASSERT(
      parsed_len == trimmed.size() && parsed_val >= 1 && parsed_val <= std::numeric_limits<int>::max(),
      "CUDA_DEVICE_MAX_CONNECTIONS must be a positive integer, got '" + str + "'");
  return static_cast<int>(parsed_val);
}

namespace {

void check_connection_headroom(int next_active) {
  const int max_connections = read_cuda_device_max_connections();
  SYMM_HOST_ASSERT(
      max_connections > 1,
      "CUDA_DEVICE_MAX_CONNECTIONS=1 is unsupported by grpcoll_symm because stream memop waits deadlock "
      "single-connection hardware queues");
  SYMM_HOST_ASSERT(
      max_connections > next_active + 1,
      "CUDA_DEVICE_MAX_CONNECTIONS (" + std::to_string(max_connections) + ") must exceed active_device_symm_streams + 1 (" + std::to_string(next_active + 1) + ")");
}

} // namespace

PooledCudaEvent::PooledCudaEvent(PooledCudaEvent&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)),
      device_id_(std::exchange(other.device_id_, -1)),
      pool_(std::move(other.pool_)),
      recorded_(std::exchange(other.recorded_, false)),
      recorded_stream_(std::exchange(other.recorded_stream_, nullptr)),
      deferred_wait_hook_(std::exchange(other.deferred_wait_hook_, nullptr)) {}

PooledCudaEvent& PooledCudaEvent::operator=(PooledCudaEvent&& other) noexcept {
  if (this != &other) {
    release();
    event_ = std::exchange(other.event_, nullptr);
    device_id_ = std::exchange(other.device_id_, -1);
    pool_ = std::move(other.pool_);
    recorded_ = std::exchange(other.recorded_, false);
    recorded_stream_ = std::exchange(other.recorded_stream_, nullptr);
    deferred_wait_hook_ = std::exchange(other.deferred_wait_hook_, nullptr);
  }
  return *this;
}

PooledCudaEvent::~PooledCudaEvent() noexcept {
  release();
}

void PooledCudaEvent::record(cudaStream_t stream) const {
  SYMM_HOST_ASSERT(event_ != nullptr, "Cannot record on an empty PooledCudaEvent");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  CUDA_RUNTIME_CHECK(cudaEventRecord(event_, stream));
  recorded_ = true;
  recorded_stream_ = stream;
}

void PooledCudaEvent::wait(cudaStream_t stream) const {
  SYMM_HOST_ASSERT(event_ != nullptr, "Cannot wait on an empty PooledCudaEvent");
  if (deferred_wait_hook_) {
    DeferredWaitHook hook = std::exchange(deferred_wait_hook_, nullptr);
    const bool ran_on_caller_stream = hook(stream, /*from_release=*/false);
    if (ran_on_caller_stream) {
      return;
    }
  }
  if (!recorded_) {
    return;
  }
  CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(stream, event_, 0));
}

void PooledCudaEvent::wait_if_different_stream(cudaStream_t stream) const {
  SYMM_HOST_ASSERT(event_ != nullptr, "Cannot wait on an empty PooledCudaEvent");
  if (deferred_wait_hook_) {
    wait(stream);
    return;
  }
  if (!recorded_ || (recorded_stream_ == stream && stream != cudaStreamPerThread)) {
    return;
  }
  CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(stream, event_, 0));
}

void PooledCudaEvent::synchronize() const {
  SYMM_HOST_ASSERT(event_ != nullptr, "Cannot synchronize an empty PooledCudaEvent");
  if (deferred_wait_hook_) {
    DeferredWaitHook hook = std::exchange(deferred_wait_hook_, nullptr);
    (void)hook(nullptr, /*from_release=*/false);
  }
  if (!recorded_) {
    return;
  }
  CUDA_RUNTIME_CHECK(cudaEventSynchronize(event_));
}

bool PooledCudaEvent::query() const {
  SYMM_HOST_ASSERT(event_ != nullptr, "Cannot query an empty PooledCudaEvent");
  if (deferred_wait_hook_) {
    return false;
  }
  if (!recorded_) {
    return true;
  }
  const cudaError_t status = cudaEventQuery(event_);
  if (status == cudaSuccess) {
    return true;
  }
  if (status == cudaErrorNotReady) {
    // Clear thread-local runtime error so subsequent kernel launch checks do not observe NotReady.
    (void)cudaGetLastError();
    return false;
  }
  CUDA_RUNTIME_CHECK(status);
  return false;
}

void PooledCudaEvent::release() noexcept {
  if (deferred_wait_hook_) {
    DeferredWaitHook hook = std::exchange(deferred_wait_hook_, nullptr);
    try {
      (void)hook(nullptr, /*from_release=*/true);
    } catch (...) {
    }
  }
  recorded_ = false;
  recorded_stream_ = nullptr;
  if (event_ == nullptr) {
    return;
  }
  cudaEvent_t ev = std::exchange(event_, nullptr);
  const int dev = std::exchange(device_id_, -1);
  if (auto locked_pool = pool_.lock()) {
    locked_pool->recycle(ev);
  } else {
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) == cudaSuccess) {
      if (dev >= 0 && prev_dev != dev) {
        (void)cudaSetDevice(dev);
      }
      const cudaError_t err = cudaEventDestroy(ev);
      if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
        (void)cudaGetLastError();
      }
      if (dev >= 0 && prev_dev != dev) {
        (void)cudaSetDevice(prev_dev);
      }
    }
  }
  pool_.reset();
}

EventPool::~EventPool() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (free_events_.empty()) {
    return;
  }
  int prev_dev = -1;
  const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
    (void)cudaSetDevice(device_id_);
  }
  for (cudaEvent_t ev : free_events_) {
    if (ev != nullptr) {
      const cudaError_t err = cudaEventDestroy(ev);
      if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
        (void)cudaGetLastError();
      }
    }
  }
  free_events_.clear();
  if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
    (void)cudaSetDevice(prev_dev);
  }
}

PooledCudaEvent EventPool::acquire() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!free_events_.empty()) {
      cudaEvent_t ev = free_events_.back();
      free_events_.pop_back();
      return PooledCudaEvent(ev, device_id_, weak_from_this());
    }
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  cudaEvent_t ev = nullptr;
  CUDA_RUNTIME_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  return PooledCudaEvent(ev, device_id_, weak_from_this());
}

void EventPool::recycle(cudaEvent_t event) noexcept {
  if (event == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  free_events_.push_back(event);
}

size_t EventPool::free_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return free_events_.size();
}

DeviceStreamPool::DeviceStreamPool(int device_id) : device_id_(device_id), event_pool_(std::make_shared<EventPool>(device_id)) {}

DeviceStreamPool& DeviceStreamPool::instance(int device_id) {
  SYMM_HOST_ASSERT(device_id >= 0, "DeviceStreamPool requires a non-negative CUDA device_id");
  static std::mutex registry_mutex;
  static std::unordered_map<int, std::unique_ptr<DeviceStreamPool>> pools;
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto it = pools.find(device_id);
  if (it == pools.end()) {
    it = pools.emplace(device_id, std::unique_ptr<DeviceStreamPool>(new DeviceStreamPool(device_id))).first;
  }
  return *it->second;
}

void DeviceStreamPool::validate_group(const std::vector<int>& group_ranks) const {
  std::lock_guard<std::mutex> lock(mutex_);
  SYMM_HOST_ASSERT(!group_ranks.empty() && group_ranks.size() <= static_cast<size_t>(kMaxLsaRanks), "group_ranks size must be within [1, kMaxLsaRanks]");

  check_connection_headroom(std::max(active_streams_, 1));
}

void DeviceStreamPool::bind_group(const std::vector<int>& group_ranks) {
  std::lock_guard<std::mutex> lock(mutex_);
  SYMM_HOST_ASSERT(!group_ranks.empty() && group_ranks.size() <= static_cast<size_t>(kMaxLsaRanks), "group_ranks size must be within [1, kMaxLsaRanks]");
  ++bound_contexts_;
}

void DeviceStreamPool::unbind_group() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (bound_contexts_ > 0) {
    --bound_contexts_;
  }
}

bool DeviceStreamPool::is_stream_held_locked(cudaStream_t raw_stream) const noexcept {
  for (int i = 0; i < kNumBuffers; ++i) {
    if (comm_streams_[static_cast<size_t>(i)].has_value() && comm_streams_[static_cast<size_t>(i)]->stream() == raw_stream) {
      return true;
    }
  }
  if (reduce_stream_.has_value() && reduce_stream_->stream() == raw_stream) {
    return true;
  }
  return false;
}

at::cuda::CUDAStream DeviceStreamPool::acquire_unique_pool_stream_locked() const {
  // PyTorch's high-priority CUDA stream pool has 32 entries per device and advances round-robin;
  // probe up to 32 times so intervening external callers cannot wrap onto an already-held stream.
  constexpr int kMaxPoolProbeCount = 32;
  for (int attempt = 0; attempt < kMaxPoolProbeCount; ++attempt) {
    at::cuda::CUDAStream candidate = at::cuda::getStreamFromPool(true, static_cast<c10::DeviceIndex>(device_id_));
    SYMM_HOST_ASSERT(candidate.stream() != nullptr, "getStreamFromPool returned NULL stream");
    if (!is_stream_held_locked(candidate.stream())) {
      return candidate;
    }
  }
  SYMM_HOST_ASSERT(false, "Failed to acquire a distinct high-priority CUDA stream from PyTorch stream pool");
}

at::cuda::CUDAStream DeviceStreamPool::comm_stream(int buf_idx) {
  SYMM_HOST_ASSERT(buf_idx >= 0 && buf_idx < kNumBuffers, "comm_stream buf_idx out of range [0, kNumBuffers)");
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = comm_streams_[static_cast<size_t>(buf_idx)];
  if (!slot.has_value()) {
    const int next_active = active_streams_ + 1;
    check_connection_headroom(next_active);

    at::cuda::CUDAStream stream = acquire_unique_pool_stream_locked();
    slot.emplace(stream);
    active_streams_ = next_active;
  }
  return *slot;
}

at::cuda::CUDAStream DeviceStreamPool::reduce_stream() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!reduce_stream_.has_value()) {
    const int next_active = active_streams_ + 1;
    check_connection_headroom(next_active);

    at::cuda::CUDAStream stream = acquire_unique_pool_stream_locked();
    reduce_stream_.emplace(stream);
    active_streams_ = next_active;
  }
  return *reduce_stream_;
}

int DeviceStreamPool::active_symm_streams() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_streams_;
}

bool DeviceStreamPool::has_bound_group() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return bound_contexts_ > 0;
}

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

void deregister_buffer_window(SymmWindow& win, int buf_idx, int active_leases, int device_id, const char* window_label) {
  SYMM_HOST_ASSERT(
      active_leases == 0,
      "Cannot deregister " + std::string(window_label) + " for buf_idx=" + std::to_string(buf_idx) + " while " + std::to_string(active_leases) +
          " zero-copy slot lease(s) are active");
  if (!win.is_registered()) {
    return;
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id));
  CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
  win.deregister();
}

bool try_resolve_window_ptr(
    const SymmWindow& win,
    uintptr_t ptr,
    size_t min_bytes,
    int group_size,
    LsaPeerAddrs& out_peer_bases,
    uint64_t& out_self_byte_off,
    bool& out_matched_address) noexcept {
  if (!win.is_registered()) {
    return false;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(win.local_ptr());
  const size_t win_sz = win.size();
  const bool in_window = (min_bytes == 0) ? (ptr >= base && (ptr - base) <= win_sz) : (ptr >= base && (ptr - base) < win_sz);
  if (!in_window) {
    return false;
  }
  out_matched_address = true;
  const size_t byte_off = static_cast<size_t>(ptr - base);
  if (min_bytes > win_sz - byte_off) {
    return false;
  }
  const auto& peer_bases = win.lsa_peer_addrs();
  for (int r = 0; r < group_size; ++r) {
    out_peer_bases.addr[r] = static_cast<uintptr_t>(peer_bases[static_cast<size_t>(r)]);
  }
  out_self_byte_off = static_cast<uint64_t>(byte_off);
  return true;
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
      int prev_dev = -1;
      const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
      if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
        (void)cudaSetDevice(device_id_);
      }
      (void)ncclMemFree(ptr_);
      if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
        (void)cudaSetDevice(prev_dev);
      }
    }
    ptr_ = std::exchange(other.ptr_, nullptr);
    size_ = std::exchange(other.size_, 0);
    device_id_ = std::exchange(other.device_id_, -1);
  }
  return *this;
}

SymmAllocation::~SymmAllocation() noexcept {
  if (ptr_ != nullptr) {
    int prev_dev = -1;
    const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
      (void)cudaSetDevice(device_id_);
    }
    (void)ncclMemFree(ptr_);
    if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
      (void)cudaSetDevice(prev_dev);
    }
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

SymmWindow::SymmWindow(ncclComm* comm, size_t size, int n_ranks, int device_id, cudaStream_t init_stream, bool enable_multimem)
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
      lsa_peer_addrs_[static_cast<size_t>(r)] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer_ptr));
    }
    if (enable_multimem && n_ranks_ >= 2) {
      void* mc_ptr = nullptr;
      NCCL_CHECK(ncclGetLsaMultimemDevicePointer(win_, 0, &mc_ptr));
      SYMM_HOST_ASSERT(
          mc_ptr != nullptr && reinterpret_cast<uintptr_t>(mc_ptr) % kSlotAlignBytes == 0, "ncclGetLsaMultimemDevicePointer returned a null or misaligned pointer");
      lsa_multimem_ptr_ = mc_ptr;
    }
  } catch (...) {
    lsa_multimem_ptr_ = nullptr;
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
      lsa_peer_ptrs_(std::exchange(other.lsa_peer_ptrs_, std::array<void*, kMaxLsaRanks>{})),
      lsa_peer_addrs_(std::exchange(other.lsa_peer_addrs_, std::array<uint64_t, kMaxLsaRanks>{})),
      lsa_multimem_ptr_(std::exchange(other.lsa_multimem_ptr_, nullptr)) {}

SymmWindow& SymmWindow::operator=(SymmWindow&& other) noexcept {
  if (this != &other) {
    if (win_ != nullptr) {
      int prev_dev = -1;
      const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
      if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
        (void)cudaSetDevice(device_id_);
      }
      (void)ncclCommWindowDeregister(comm_, win_);
      drain_nccl_comm_noexcept(comm_);
      if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
        (void)cudaSetDevice(prev_dev);
      }
      win_ = nullptr;
    }
    allocation_ = std::move(other.allocation_);
    comm_ = std::exchange(other.comm_, nullptr);
    win_ = std::exchange(other.win_, nullptr);
    n_ranks_ = std::exchange(other.n_ranks_, 0);
    device_id_ = std::exchange(other.device_id_, -1);
    lsa_peer_ptrs_ = std::exchange(other.lsa_peer_ptrs_, std::array<void*, kMaxLsaRanks>{});
    lsa_peer_addrs_ = std::exchange(other.lsa_peer_addrs_, std::array<uint64_t, kMaxLsaRanks>{});
    lsa_multimem_ptr_ = std::exchange(other.lsa_multimem_ptr_, nullptr);
  }
  return *this;
}

SymmWindow::~SymmWindow() noexcept {
  if (win_ != nullptr) {
    int prev_dev = -1;
    const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
      (void)cudaSetDevice(device_id_);
    }
    (void)ncclCommWindowDeregister(comm_, win_);
    drain_nccl_comm_noexcept(comm_);
    if (has_ctx && device_id_ >= 0 && prev_dev != device_id_) {
      (void)cudaSetDevice(prev_dev);
    }
    win_ = nullptr;
    comm_ = nullptr;
    n_ranks_ = 0;
    lsa_peer_ptrs_.fill(nullptr);
    lsa_peer_addrs_.fill(0);
    lsa_multimem_ptr_ = nullptr;
  }
}

void SymmWindow::deregister() {
  if (win_ == nullptr) {
    lsa_multimem_ptr_ = nullptr;
    allocation_.reset();
    return;
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  ncclWindow_t old_win = std::exchange(win_, nullptr);
  ncclComm_t old_comm = std::exchange(comm_, nullptr);
  n_ranks_ = 0;
  lsa_peer_ptrs_.fill(nullptr);
  lsa_peer_addrs_.fill(0);
  lsa_multimem_ptr_ = nullptr;

  // Deregister window handle and drain any async communicator worker prior to releasing physical memory.
  const ncclResult_t dereg_res = ncclCommWindowDeregister(old_comm, old_win);
  complete_nccl_comm_op(old_comm, dereg_res);
  allocation_.reset();
}

// ---------------------------------------------------------------------------
// SymmContext implementation
// ---------------------------------------------------------------------------

SymmContext::SymmContext(uintptr_t comm_ptr, int group_rank, int group_size, std::vector<int> group_ranks, int device_id)
    : comm_(reinterpret_cast<ncclComm*>(comm_ptr)), group_rank_(group_rank), group_size_(group_size), group_ranks_(std::move(group_ranks)) {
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
  SYMM_HOST_ASSERT(static_cast<int>(group_ranks_.size()) == group_size_, "SymmContext group_ranks length must equal group_size");

  std::unordered_set<int> seen_ranks;
  seen_ranks.reserve(group_ranks_.size());
  for (int global_r : group_ranks_) {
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

  const int cc_major = get_cuda_device_attribute(device_id_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  multimem_enabled_ = (props.multimemSupport != 0) && (cc_major >= 9) && (group_size_ >= 2);

  // Validate hardware stream-connection headroom and group bounds before checking LSA team
  // rank order or issuing collective NCCL window registration, and register context lifetime
  // on DeviceStreamPool only after workspace_window_ registration succeeds.
  auto& stream_pool = DeviceStreamPool::instance(device_id_);
  stream_pool.validate_group(group_ranks_);

  const ncclTeam_t lsa_team = ncclTeamLsa(comm_);
  SYMM_HOST_ASSERT(
      lsa_team.nRanks == group_size_ && lsa_team.rank == group_rank_,
      "ProcessGroup is not a single intra-node LSA team with matching rank order (lsa.nRanks=" + std::to_string(lsa_team.nRanks) +
          ", lsa.rank=" + std::to_string(lsa_team.rank) + ", group_size=" + std::to_string(group_size_) + ", group_rank=" + std::to_string(group_rank_) + ")");

  workspace_window_ = SymmWindow(comm_, sizeof(SymmWorkspace), group_size_, device_id_);
  try {
    stream_pool.bind_group(group_ranks_);
  } catch (...) {
    workspace_window_.deregister();
    throw;
  }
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

  while (!user_windows_.empty()) {
    std::shared_ptr<SymmWindow> user_win = std::move(user_windows_.back());
    user_windows_.pop_back();
    if (user_win != nullptr && user_win->is_registered()) {
      user_win->deregister();
    }
  }
  for (int b = 0; b < kNumBuffers; ++b) {
    if (direct_out_windows_[static_cast<size_t>(b)].is_registered()) {
      direct_out_windows_[static_cast<size_t>(b)].deregister();
    }
    if (data_windows_[static_cast<size_t>(b)].is_registered()) {
      data_windows_[static_cast<size_t>(b)].deregister();
    }
  }
  if (workspace_window_.is_registered()) {
    workspace_window_.deregister();
  }
  DeviceStreamPool::instance(device_id_).unbind_group();
  retired_epoch_.fill(0);
  retired_num_slots_.fill(0);
  buffer_attached_.fill(false);
  active_slot_leases_.fill(0);
  multimem_enabled_ = false;
  comm_ = nullptr;
  closed_ = true;
}

size_t SymmContext::ensure_data_window(int buf_idx, size_t min_bytes) {
  check_open();
  check_buf_idx(buf_idx);
  SYMM_HOST_ASSERT(min_bytes > 0 && min_bytes <= kMaxSlotAlignableSize, "ensure_data_window requires min_bytes in (0, SIZE_MAX - (kSlotAlignBytes - 1)]");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  const size_t target_bytes = align_up(min_bytes, kSlotAlignBytes);
  SymmWindow& slot_win = data_windows_[static_cast<size_t>(buf_idx)];

  if (slot_win.is_registered() && slot_win.size() >= target_bytes) {
    return slot_win.size();
  }

  const int leases = active_slot_leases_[static_cast<size_t>(buf_idx)];
  SYMM_HOST_ASSERT(
      leases == 0,
      "Cannot grow or register symmetric data window for buf_idx=" + std::to_string(buf_idx) + " while " + std::to_string(leases) +
          " zero-copy slot lease(s) are active");

  if (slot_win.is_registered()) {
    // Synchronize local device work before collective registration of the enlarged window;
    // the collective ncclCommWindowRegister barrier ensures all peers have drained old-window
    // operations before any rank deregisters and frees its previous window.
    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
    SymmWindow new_win(comm_, target_bytes, group_size_, device_id_, /*init_stream=*/nullptr, /*enable_multimem=*/multimem_enabled_);
    slot_win.deregister();
    slot_win = std::move(new_win);
  } else {
    slot_win = SymmWindow(comm_, target_bytes, group_size_, device_id_, /*init_stream=*/nullptr, /*enable_multimem=*/multimem_enabled_);
  }
  return slot_win.size();
}

bool SymmContext::has_data_window(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return data_windows_[static_cast<size_t>(buf_idx)].is_registered();
}

size_t SymmContext::data_window_size(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return data_windows_[static_cast<size_t>(buf_idx)].size();
}

const SymmWindow& SymmContext::data_window(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  const SymmWindow& win = data_windows_[static_cast<size_t>(buf_idx)];
  SYMM_HOST_ASSERT(win.is_registered(), "Data SymmWindow is not registered for buf_idx=" + std::to_string(buf_idx));
  return win;
}

void* SymmContext::local_data_ptr(int buf_idx) const {
  return data_window(buf_idx).local_ptr();
}

void* SymmContext::peer_data_ptr(int buf_idx, int lsa_rank) const {
  return data_window(buf_idx).lsa_peer_ptr(lsa_rank);
}

void* SymmContext::multimem_data_ptr(int buf_idx) const {
  void* mc_ptr = data_window(buf_idx).lsa_multimem_ptr();
  SYMM_HOST_ASSERT(mc_ptr != nullptr, "Multimem pointer is unavailable on data SymmWindow for buf_idx=" + std::to_string(buf_idx));
  return mc_ptr;
}

void SymmContext::deregister_data_window(int buf_idx) {
  check_open();
  check_buf_idx(buf_idx);
  const size_t idx = static_cast<size_t>(buf_idx);
  deregister_buffer_window(data_windows_[idx], buf_idx, active_slot_leases_[idx], device_id_, "symmetric data window");
}

at::Tensor SymmContext::ensure_direct_output_pool(int buf_idx, size_t min_bytes) {
  check_open();
  check_buf_idx(buf_idx);
  SYMM_HOST_ASSERT(min_bytes > 0 && min_bytes <= kMaxSlotAlignableSize, "ensure_direct_output_pool requires min_bytes in (0, SIZE_MAX - (kSlotAlignBytes - 1)]");

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  const size_t target_bytes = align_up(min_bytes, kSlotAlignBytes);
  SymmWindow& pool_win = direct_out_windows_[static_cast<size_t>(buf_idx)];

  if (!pool_win.is_registered() || pool_win.size() < target_bytes) {
    const int leases = active_slot_leases_[static_cast<size_t>(buf_idx)];
    SYMM_HOST_ASSERT(
        leases == 0,
        "Cannot grow or register symmetric direct output pool for buf_idx=" + std::to_string(buf_idx) + " while " + std::to_string(leases) +
            " zero-copy slot lease(s) are active");

    if (pool_win.is_registered()) {
      // Synchronize local device work before collective registration of the enlarged pool;
      // the collective ncclCommWindowRegister barrier ensures all peers have drained old-pool
      // operations before any rank deregisters and frees its previous window.
      CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
      SymmWindow new_win(comm_, target_bytes, group_size_, device_id_, /*init_stream=*/nullptr, /*enable_multimem=*/false);
      pool_win.deregister();
      pool_win = std::move(new_win);
    } else {
      pool_win = SymmWindow(comm_, target_bytes, group_size_, device_id_, /*init_stream=*/nullptr, /*enable_multimem=*/false);
    }
  }

  // Growing the pool deregisters and frees the previous window, invalidating any tensor views
  // returned by earlier smaller ensure_direct_output_pool calls.
  SYMM_HOST_ASSERT(pool_win.size() <= static_cast<size_t>(std::numeric_limits<int64_t>::max()), "ensure_direct_output_pool window size exceeds int64_t");
  const auto opts = torch::TensorOptions().dtype(at::kByte).device(torch::kCUDA, device_id_);
  return torch::from_blob(pool_win.local_ptr(), {static_cast<int64_t>(pool_win.size())}, opts);
}

bool SymmContext::has_direct_output_pool(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return direct_out_windows_[static_cast<size_t>(buf_idx)].is_registered();
}

size_t SymmContext::direct_output_pool_size(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return direct_out_windows_[static_cast<size_t>(buf_idx)].size();
}

void SymmContext::deregister_direct_output_pool(int buf_idx) {
  check_open();
  check_buf_idx(buf_idx);
  const size_t idx = static_cast<size_t>(buf_idx);
  deregister_buffer_window(direct_out_windows_[idx], buf_idx, active_slot_leases_[idx], device_id_, "symmetric direct output pool");
}

at::Tensor SymmContext::allocate_symm_tensor(const std::vector<int64_t>& sizes, at::ScalarType dtype) {
  check_open();
  SYMM_HOST_ASSERT(!sizes.empty(), "allocate_symm_tensor requires at least 1 dimension");
  SYMM_HOST_ASSERT(
      dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat || dtype == at::kDouble, "allocate_symm_tensor dtype must be bf16, fp16, fp32, or fp64");

  size_t numel = 1;
  for (int64_t dim_sz : sizes) {
    SYMM_HOST_ASSERT(dim_sz >= 0, "allocate_symm_tensor dimensions must be non-negative");
    const size_t d_u = static_cast<size_t>(dim_sz);
    if (d_u == 0) {
      numel = 0;
    } else if (numel > 0) {
      SYMM_HOST_ASSERT(numel <= std::numeric_limits<size_t>::max() / d_u, "allocate_symm_tensor element count overflow");
      numel *= d_u;
    }
  }

  const size_t elem_bytes = static_cast<size_t>(c10::elementSize(dtype));
  SYMM_HOST_ASSERT(numel == 0 || numel <= kMaxSlotAlignableSize / elem_bytes, "allocate_symm_tensor byte size overflow");
  const size_t raw_bytes = numel * elem_bytes;
  const size_t alloc_bytes = align_up(std::max<size_t>(kSlotAlignBytes, raw_bytes), kSlotAlignBytes);

  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  auto user_win = std::make_shared<SymmWindow>(comm_, alloc_bytes, group_size_, device_id_, /*init_stream=*/nullptr, /*enable_multimem=*/false);
  void* local_ptr = user_win->local_ptr();
  user_windows_.push_back(std::move(user_win));

  const auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, device_id_);
  return torch::from_blob(local_ptr, sizes, opts);
}

void SymmContext::clear_symm_tensors() {
  check_open();
  if (user_windows_.empty()) {
    return;
  }
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_id_));
  CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());
  while (!user_windows_.empty()) {
    std::shared_ptr<SymmWindow> user_win = std::move(user_windows_.back());
    user_windows_.pop_back();
    if (user_win != nullptr && user_win->is_registered()) {
      user_win->deregister();
    }
  }
}

bool SymmContext::resolve_symm_tensor(const void* ptr, size_t min_bytes, LsaPeerAddrs& out_peer_bases, uint64_t& out_self_byte_off) const noexcept {
  if (closed_ || ptr == nullptr || (reinterpret_cast<uintptr_t>(ptr) % kDataUnitBytes) != 0) {
    return false;
  }
  const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
  bool matched_address = false;
  for (int b = 0; b < kNumBuffers; ++b) {
    if (try_resolve_window_ptr(direct_out_windows_[static_cast<size_t>(b)], p, min_bytes, group_size_, out_peer_bases, out_self_byte_off, matched_address)) {
      return true;
    }
    if (matched_address) {
      return false;
    }
  }
  for (const auto& user_win : user_windows_) {
    if (user_win == nullptr) {
      continue;
    }
    if (try_resolve_window_ptr(*user_win, p, min_bytes, group_size_, out_peer_bases, out_self_byte_off, matched_address)) {
      return true;
    }
    if (matched_address) {
      return false;
    }
  }
  return false;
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

uint64_t SymmContext::retired_epoch(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return retired_epoch_[static_cast<size_t>(buf_idx)];
}

int SymmContext::retired_num_slots(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return retired_num_slots_[static_cast<size_t>(buf_idx)];
}

bool SymmContext::is_buffer_attached(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return buffer_attached_[static_cast<size_t>(buf_idx)];
}

int SymmContext::active_slot_leases(int buf_idx) const {
  check_open();
  check_buf_idx(buf_idx);
  return active_slot_leases_[static_cast<size_t>(buf_idx)];
}

} // namespace magi_attn_comm::grpcoll_symm
