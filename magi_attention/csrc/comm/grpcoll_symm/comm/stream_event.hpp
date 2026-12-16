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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Reads and validates CUDA_DEVICE_MAX_CONNECTIONS (defaults to 8 when unset).
int read_cuda_device_max_connections();

// Runs fn(has_ctx) with target_dev temporarily selected when a CUDA context exists,
// restoring the previous device before returning without throwing.
template <typename Fn>
inline void with_cuda_device_noexcept(int target_dev, Fn&& fn) noexcept {
  int prev_dev = -1;
  const bool has_ctx = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (has_ctx && target_dev >= 0 && prev_dev != target_dev) {
    (void)cudaSetDevice(target_dev);
  }
  fn(has_ctx);
  if (has_ctx && target_dev >= 0 && prev_dev != target_dev) {
    (void)cudaSetDevice(prev_dev);
  }
}

class EventPool;

// Move-only RAII handle for a timing-disabled CUDA event leased from EventPool.
class PooledCudaEvent {
 public:
  using DeferredWaitHook = std::function<bool(cudaStream_t, bool)>;

  PooledCudaEvent() noexcept = default;
  PooledCudaEvent(cudaEvent_t event, int device_id, std::weak_ptr<EventPool> pool) noexcept : event_(event), device_id_(device_id), pool_(std::move(pool)) {}

  PooledCudaEvent(const PooledCudaEvent&) = delete;
  PooledCudaEvent& operator=(const PooledCudaEvent&) = delete;

  PooledCudaEvent(PooledCudaEvent&& other) noexcept;
  PooledCudaEvent& operator=(PooledCudaEvent&& other) noexcept;

  ~PooledCudaEvent() noexcept;

  void record(cudaStream_t stream = nullptr) const;
  void wait(cudaStream_t stream = nullptr) const;
  void wait_if_different_stream(cudaStream_t stream = nullptr) const;
  void wait_and_reset(cudaStream_t stream) {
    wait_if_different_stream(stream);
    recorded_ = false;
    recorded_stream_ = nullptr;
  }
  void release() noexcept;

  void set_deferred_wait_hook(DeferredWaitHook hook) const {
    deferred_wait_hook_ = std::move(hook);
  }

  void clear_deferred_wait_hook() const noexcept {
    deferred_wait_hook_ = nullptr;
  }

  bool valid() const noexcept {
    return event_ != nullptr;
  }

 private:
  cudaEvent_t event_ = nullptr;
  int device_id_ = -1;
  std::weak_ptr<EventPool> pool_;
  mutable bool recorded_ = false;
  mutable cudaStream_t recorded_stream_ = nullptr;
  mutable DeferredWaitHook deferred_wait_hook_{};
};

// Per-device pool of reusable cudaEventDisableTiming events to avoid per-step event creation.
class EventPool : public std::enable_shared_from_this<EventPool> {
 public:
  explicit EventPool(int device_id) : device_id_(device_id) {}

  EventPool(const EventPool&) = delete;
  EventPool& operator=(const EventPool&) = delete;

  ~EventPool() noexcept;

  PooledCudaEvent acquire();
  void recycle(cudaEvent_t event) noexcept;

 private:
  int device_id_ = -1;
  mutable std::mutex mutex_;
  std::vector<cudaEvent_t> free_events_;
};

// Singleton per physical CUDA device managing at most kNumBuffers (4) comm streams and
// 1 reduce stream from PyTorch's high-priority CUDA stream pool, enforcing hardware queue
// connection headroom while allowing multiple heterogeneous SymmContext instances to coexist.
class DeviceStreamPool {
 public:
  static DeviceStreamPool& instance(int device_id);

  DeviceStreamPool(const DeviceStreamPool&) = delete;
  DeviceStreamPool& operator=(const DeviceStreamPool&) = delete;

  // Validates CUDA_DEVICE_MAX_CONNECTIONS headroom (> 1 and > max(active_streams, 1) + 1).
  void validate_connection_headroom() const;

  at::cuda::CUDAStream comm_stream(int buf_idx);
  at::cuda::CUDAStream reduce_stream();

  EventPool& event_pool() noexcept {
    return *event_pool_;
  }

 private:
  explicit DeviceStreamPool(int device_id);

  bool is_stream_held_locked(cudaStream_t raw_stream) const noexcept;
  at::cuda::CUDAStream acquire_unique_pool_stream_locked() const;

  int device_id_ = -1;
  mutable std::mutex mutex_;
  std::array<std::optional<at::cuda::CUDAStream>, kNumBuffers> comm_streams_{};
  std::optional<at::cuda::CUDAStream> reduce_stream_{};
  int active_streams_ = 0;
  std::shared_ptr<EventPool> event_pool_;
};

} // namespace magi_attn_comm::grpcoll_symm
