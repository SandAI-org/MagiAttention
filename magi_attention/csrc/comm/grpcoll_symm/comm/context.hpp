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
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/workspace.cuh>

#include "stream_event.hpp"
#include "symmetric.hpp"

namespace magi_attn_comm::grpcoll_symm {

// Owns per-ProcessGroup symmetric communication state on a single intra-node LSA team:
// validates NCCL 2.30.4+ version/device/LSA invariants, registers the control SymmWorkspace,
// manages monotonically growing per-buffer data SymmWindows, and provides access to the
// per-device DeviceStreamPool and EventPool.
class SymmContext {
 public:
  SymmContext(uintptr_t comm_ptr, int group_rank, int group_size, std::vector<int> group_ranks, int device_id = -1);

  SymmContext(const SymmContext&) = delete;
  SymmContext& operator=(const SymmContext&) = delete;

  SymmContext(SymmContext&&) = delete;
  SymmContext& operator=(SymmContext&&) = delete;

  ~SymmContext() noexcept;

  // Synchronizes the local device and deregisters all data windows followed by the workspace window.
  void close();

  bool is_closed() const noexcept {
    return closed_;
  }

  int device_id() const noexcept {
    return device_id_;
  }

  int group_rank() const noexcept {
    return group_rank_;
  }

  int group_size() const noexcept {
    return group_size_;
  }

  const std::vector<int>& group_ranks() const noexcept {
    return group_ranks_;
  }

  uintptr_t comm_ptr() const noexcept {
    return reinterpret_cast<uintptr_t>(comm_);
  }

  bool supports_multimem() const noexcept {
    return !closed_ && multimem_enabled_;
  }

  // Control SymmWorkspace accessors.
  const SymmWindow& workspace_window() const {
    check_open();
    return workspace_window_;
  }

  SymmWorkspace* local_workspace() const {
    check_open();
    return static_cast<SymmWorkspace*>(workspace_window_.local_ptr());
  }

  SymmWorkspace* peer_workspace(int lsa_rank) const {
    check_open();
    return static_cast<SymmWorkspace*>(workspace_window_.lsa_peer_ptr(lsa_rank));
  }

  // Per-buffer data SymmWindow management (buf_idx in [0, kNumBuffers)).
  // Monotonic capacity policy: when the registered window already has size() >= min_bytes,
  // ensure_data_window keeps the existing window untouched without host/collective overhead.
  size_t ensure_data_window(int buf_idx, size_t min_bytes);
  bool has_data_window(int buf_idx) const;
  size_t data_window_size(int buf_idx) const;
  const SymmWindow& data_window(int buf_idx) const;
  void* local_data_ptr(int buf_idx) const;
  void* peer_data_ptr(int buf_idx, int lsa_rank) const;
  void* multimem_data_ptr(int buf_idx) const;
  void deregister_data_window(int buf_idx);

  // Per-buffer monotonic direct-output symmetric pool (buf_idx in [0, kNumBuffers))
  // for 1-hop direct remote TMA atomic group_reduce without leaking user_windows_.
  // Growing the pool deregisters the previous window and invalidates tensor views returned by
  // earlier smaller calls.
  at::Tensor ensure_direct_output_pool(int buf_idx, size_t min_bytes);
  bool has_direct_output_pool(int buf_idx) const;
  size_t direct_output_pool_size(int buf_idx) const;
  void deregister_direct_output_pool(int buf_idx);

  // Collective symmetric user tensor allocation and LSA peer pointer resolution for
  // single-hop direct remote TMA atomic group_reduce accumulation.
  at::Tensor allocate_symm_tensor(const std::vector<int64_t>& sizes, at::ScalarType dtype);
  void clear_symm_tensors();
  bool resolve_symm_tensor(const void* ptr, size_t min_bytes, LsaPeerAddrs& out_peer_bases, uint64_t& out_self_byte_off) const noexcept;

  // Per-buffer epoch continuity and active zero-copy slot lease tracking across SymmBuffer lifetimes.
  uint64_t attach_buffer(int buf_idx, int num_slots);
  void detach_buffer(int buf_idx, int num_slots, uint64_t last_epoch) noexcept;
  void acquire_slot_lease(int buf_idx);
  void release_slot_lease(int buf_idx) noexcept;
  uint64_t retired_epoch(int buf_idx) const;
  int retired_num_slots(int buf_idx) const;
  bool is_buffer_attached(int buf_idx) const;
  int active_slot_leases(int buf_idx) const;

  // Per-device stream and event pool helpers.
  DeviceStreamPool& stream_pool() const {
    check_open();
    return DeviceStreamPool::instance(device_id_);
  }

  EventPool& event_pool() const {
    return stream_pool().event_pool();
  }

  at::cuda::CUDAStream comm_stream(int buf_idx) const {
    return stream_pool().comm_stream(buf_idx);
  }

  at::cuda::CUDAStream reduce_stream() const {
    return stream_pool().reduce_stream();
  }

  PooledCudaEvent acquire_event() const {
    return event_pool().acquire();
  }

 private:
  void close_impl(bool from_dtor);

  void check_open() const {
    SYMM_HOST_ASSERT(!closed_, "SymmContext has already been closed");
  }

  static void check_buf_idx(int buf_idx) {
    SYMM_HOST_ASSERT(buf_idx >= 0 && buf_idx < kNumBuffers, "buf_idx out of range [0, kNumBuffers)");
  }

  ncclComm* comm_ = nullptr;
  int device_id_ = -1;
  int group_rank_ = -1;
  int group_size_ = 0;
  std::vector<int> group_ranks_;
  SymmWindow workspace_window_;
  std::array<SymmWindow, kNumBuffers> data_windows_{};
  std::array<SymmWindow, kNumBuffers> direct_out_windows_{};
  std::vector<std::shared_ptr<SymmWindow>> user_windows_;
  std::array<uint64_t, kNumBuffers> retired_epoch_{};
  std::array<int, kNumBuffers> retired_num_slots_{};
  std::array<bool, kNumBuffers> buffer_attached_{};
  std::array<int, kNumBuffers> active_slot_leases_{};
  bool multimem_enabled_ = false;
  bool closed_ = true;
};

} // namespace magi_attn_comm::grpcoll_symm
