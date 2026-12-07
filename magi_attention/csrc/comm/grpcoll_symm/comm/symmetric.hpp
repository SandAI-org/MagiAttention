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

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>

// Opaque forward declarations matching <nccl.h>; comm/context.cpp is the sole translation
// unit permitted to include <nccl.h> and <nccl_device/core.h>.
struct ncclComm;
struct ncclWindow_vidmem;

namespace magi_attn_comm::grpcoll_symm {

// Owns a local symmetric-capable GPU memory allocation backed by ncclMemAlloc and
// zero-initialized on the GPU before collective window registration.
class SymmAllocation {
 public:
  SymmAllocation() noexcept = default;
  SymmAllocation(size_t size, int device_id, cudaStream_t init_stream = nullptr);

  SymmAllocation(const SymmAllocation&) = delete;
  SymmAllocation& operator=(const SymmAllocation&) = delete;

  SymmAllocation(SymmAllocation&& other) noexcept;
  SymmAllocation& operator=(SymmAllocation&& other) noexcept;

  ~SymmAllocation() noexcept;

  // Explicitly releases the allocation via ncclMemFree, throwing SymmException on failure.
  void reset();

  void* ptr() const noexcept {
    return ptr_;
  }

  size_t size() const noexcept {
    return size_;
  }

  int device_id() const noexcept {
    return device_id_;
  }

  bool empty() const noexcept {
    return ptr_ == nullptr;
  }

 private:
  void* ptr_ = nullptr;
  size_t size_ = 0;
  int device_id_ = -1;
};

// Owns a SymmAllocation together with its collective NCCL symmetric window registration
// (NCCL_WIN_COLL_SYMMETRIC) and pre-resolved intra-node LSA peer base pointers.
// Deregistration always executes ncclCommWindowDeregister prior to ncclMemFree.
class SymmWindow {
 public:
  SymmWindow() noexcept = default;
  SymmWindow(ncclComm* comm, size_t size, int n_ranks, int device_id, cudaStream_t init_stream = nullptr, bool enable_multimem = false);

  SymmWindow(const SymmWindow&) = delete;
  SymmWindow& operator=(const SymmWindow&) = delete;

  SymmWindow(SymmWindow&& other) noexcept;
  SymmWindow& operator=(SymmWindow&& other) noexcept;

  ~SymmWindow() noexcept;

  // Collective / host teardown: deregisters the NCCL window first, then frees the backing allocation.
  void deregister();

  bool is_registered() const noexcept {
    return win_ != nullptr;
  }

  size_t size() const noexcept {
    return allocation_.size();
  }

  int n_ranks() const noexcept {
    return n_ranks_;
  }

  int device_id() const noexcept {
    return device_id_;
  }

  // Raw local pointer returned by ncclMemAlloc (used by local reads, zero-copy views, and stream memops).
  void* local_ptr() const noexcept {
    return allocation_.ptr();
  }

  // LSA-mapped base pointer for peer `lsa_rank` in [0, n_ranks) (used by remote and self writes).
  void* lsa_peer_ptr(int lsa_rank) const {
    SYMM_HOST_ASSERT(is_registered(), "SymmWindow is not registered");
    SYMM_HOST_ASSERT(lsa_rank >= 0 && lsa_rank < n_ranks_, "lsa_rank out of bounds");
    return lsa_peer_ptrs_[static_cast<size_t>(lsa_rank)];
  }

  const std::array<void*, kMaxLsaRanks>& lsa_peer_ptrs() const noexcept {
    return lsa_peer_ptrs_;
  }

  const std::array<uint64_t, kMaxLsaRanks>& lsa_peer_addrs() const noexcept {
    return lsa_peer_addrs_;
  }

  // NVSwitch multicast base pointer returned by ncclGetLsaMultimemDevicePointer when enable_multimem is true.
  void* lsa_multimem_ptr() const noexcept {
    return lsa_multimem_ptr_;
  }

  ncclWindow_vidmem* raw_window() const noexcept {
    return win_;
  }

 private:
  SymmAllocation allocation_;
  ncclComm* comm_ = nullptr;
  ncclWindow_vidmem* win_ = nullptr;
  int n_ranks_ = 0;
  int device_id_ = -1;
  std::array<void*, kMaxLsaRanks> lsa_peer_ptrs_{};
  std::array<uint64_t, kMaxLsaRanks> lsa_peer_addrs_{};
  void* lsa_multimem_ptr_ = nullptr;
};

} // namespace magi_attn_comm::grpcoll_symm
