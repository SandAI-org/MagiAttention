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
  void synchronize() const;
  bool query() const;
  void release() noexcept;

  void set_deferred_wait_hook(DeferredWaitHook hook) const {
    deferred_wait_hook_ = std::move(hook);
  }

  void clear_deferred_wait_hook() const noexcept {
    deferred_wait_hook_ = nullptr;
  }

  cudaEvent_t event() const noexcept {
    return event_;
  }

  int device_id() const noexcept {
    return device_id_;
  }

  bool valid() const noexcept {
    return event_ != nullptr;
  }

  bool is_recorded() const noexcept {
    return recorded_;
  }

  cudaStream_t recorded_stream() const noexcept {
    return recorded_stream_;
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
  size_t free_count() const;

  int device_id() const noexcept {
    return device_id_;
  }

 private:
  int device_id_ = -1;
  mutable std::mutex mutex_;
  std::vector<cudaEvent_t> free_events_;
};

// Singleton per physical CUDA device managing at most kNumBuffers (4) comm streams and
// 1 reduce stream from PyTorch's high-priority CUDA stream pool, enforcing hardware queue
// connection headroom and identical ProcessGroup global-rank membership across contexts.
class DeviceStreamPool {
 public:
  static DeviceStreamPool& instance(int device_id);

  DeviceStreamPool(const DeviceStreamPool&) = delete;
  DeviceStreamPool& operator=(const DeviceStreamPool&) = delete;

  // Validates CUDA_DEVICE_MAX_CONNECTIONS (> 1 and > max(active_symm_streams, 1) + 1) and checks
  // group_ranks compatibility without mutating bound state if subsequent registration fails.
  void validate_group(const std::vector<int>& group_ranks) const;

  // Latches group_ranks on first successful SymmContext registration (or verifies exact match).
  void bind_group(const std::vector<int>& group_ranks);
  void unbind_group() noexcept;

  at::cuda::CUDAStream comm_stream(int buf_idx);
  at::cuda::CUDAStream reduce_stream();

  cudaStream_t raw_comm_stream(int buf_idx) {
    return comm_stream(buf_idx).stream();
  }

  cudaStream_t raw_reduce_stream() {
    return reduce_stream().stream();
  }

  int active_symm_streams() const;
  bool has_bound_group() const;
  std::vector<int> bound_group_ranks() const;

  int device_id() const noexcept {
    return device_id_;
  }

  EventPool& event_pool() noexcept {
    return *event_pool_;
  }

  const std::shared_ptr<EventPool>& event_pool_ptr() const noexcept {
    return event_pool_;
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
  std::optional<std::vector<int>> bound_group_ranks_{};
  int bound_contexts_ = 0;
  std::shared_ptr<EventPool> event_pool_;
};

} // namespace magi_attn_comm::grpcoll_symm
