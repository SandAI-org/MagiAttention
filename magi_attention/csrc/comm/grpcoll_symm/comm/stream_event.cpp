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

#include "stream_event.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>

namespace magi_attn_comm::grpcoll_symm {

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

void destroy_cuda_event_noexcept(cudaEvent_t ev) noexcept {
  if (ev == nullptr) {
    return;
  }
  const cudaError_t err = cudaEventDestroy(ev);
  if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
    (void)cudaGetLastError();
  }
}

template <typename AcquireFn>
at::cuda::CUDAStream ensure_pool_stream_slot(std::optional<at::cuda::CUDAStream>& slot, int& active_streams, AcquireFn&& acquire_fn) {
  if (!slot.has_value()) {
    const int next_active = active_streams + 1;
    check_connection_headroom(next_active);
    slot.emplace(acquire_fn());
    active_streams = next_active;
  }
  return *slot;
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
    with_cuda_device_noexcept(dev, [&](bool has_ctx) {
      if (has_ctx) {
        destroy_cuda_event_noexcept(ev);
      }
    });
  }
  pool_.reset();
}

EventPool::~EventPool() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (free_events_.empty()) {
    return;
  }
  with_cuda_device_noexcept(device_id_, [&](bool) {
    for (cudaEvent_t ev : free_events_) {
      destroy_cuda_event_noexcept(ev);
    }
    free_events_.clear();
  });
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

void DeviceStreamPool::validate_connection_headroom() const {
  std::lock_guard<std::mutex> lock(mutex_);
  check_connection_headroom(std::max(active_streams_, 1));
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
  return ensure_pool_stream_slot(comm_streams_[static_cast<size_t>(buf_idx)], active_streams_, [this]() { return acquire_unique_pool_stream_locked(); });
}

at::cuda::CUDAStream DeviceStreamPool::reduce_stream() {
  std::lock_guard<std::mutex> lock(mutex_);
  return ensure_pool_stream_slot(reduce_stream_, active_streams_, [this]() { return acquire_unique_pool_stream_locked(); });
}

} // namespace magi_attn_comm::grpcoll_symm
