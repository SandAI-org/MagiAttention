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

// Host-callable non-RDC kernel launch interfaces for grpcoll_symm.

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
#include <mutex>
#include <string>
#include <type_traits>
#endif

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/impls/reduce_owner.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

#ifndef CUDA_KERNEL_LAUNCH_CHECK
#define CUDA_KERNEL_LAUNCH_CHECK() CUDA_RUNTIME_CHECK(cudaGetLastError())
#endif

namespace magi_attn_comm::grpcoll_symm {

#ifdef __CUDACC__
namespace kernel_launch_detail {

constexpr size_t kMaxTrackedCudaDevices = 64;

template <auto KernelPtr, size_t kSmemBytes>
inline void ensure_kernel_max_dynamic_smem(const char* caller) {
  if constexpr (kSmemBytes > 48 * 1024) {
    int dev = -1;
    CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
    SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, std::string("Invalid CUDA device ordinal in ") + caller);

    static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
    std::call_once(once_flags[static_cast<size_t>(dev)], []() {
      CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(KernelPtr, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes)));
    });
  }
}

template <typename Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
  if (flag) {
    fn(std::true_type{});
  } else {
    fn(std::false_type{});
  }
}

template <bool kAllowFloat64 = true, typename Fn>
inline void dispatch_symm_dtype(SymmDType dtype, const char* err_msg, Fn&& fn) {
  if (dtype == SymmDType::kBFloat16) {
    fn(std::type_identity<__nv_bfloat16>{});
    return;
  }
  if (dtype == SymmDType::kFloat16) {
    fn(std::type_identity<__half>{});
    return;
  }
  if (dtype == SymmDType::kFloat32) {
    fn(std::type_identity<float>{});
    return;
  }
  if constexpr (kAllowFloat64) {
    if (dtype == SymmDType::kFloat64) {
      fn(std::type_identity<double>{});
      return;
    }
  }
  SYMM_HOST_ASSERT(false, err_msg);
}

template <typename Fn>
inline void dispatch_symm_lse_dtype(SymmDType dtype, const char* err_msg, Fn&& fn) {
  if (dtype == SymmDType::kFloat32) {
    fn(std::type_identity<float>{});
    return;
  }
  if (dtype == SymmDType::kFloat64) {
    fn(std::type_identity<double>{});
    return;
  }
  SYMM_HOST_ASSERT(false, err_msg);
}

inline ReduceSendInputPtrs make_reduce_send_input_ptrs(const std::array<const void*, kMaxDataGroups>& input_ptrs) noexcept {
  ReduceSendInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }
  return dev_input_ptrs;
}

inline ReduceOutputPtrs make_reduce_output_ptrs(const std::array<void*, kMaxDataGroups>& output_ptrs, int num_groups, const char* null_err_msg) {
  ReduceOutputPtrs dev_output_ptrs{};
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(output_ptrs[static_cast<size_t>(g)] != nullptr, null_err_msg);
    dev_output_ptrs.ptr[g] = output_ptrs[static_cast<size_t>(g)];
  }
  return dev_output_ptrs;
}

} // namespace kernel_launch_detail
#endif

constexpr int kDefaultCastSendMaxCtas = 8;
constexpr int kSyncCastSendMaxCtas = 8;
constexpr int kSyncSinglePeerCastSendMaxCtas = 16;
constexpr int kDefaultReduceSendMaxCtas = 8;
constexpr int kSyncReduceSendMaxCtas = 16;
constexpr int kDefaultReduceOwnerMaxCtas = 24;
constexpr int kSyncReduceOwnerMaxCtas = 48;
constexpr int kDefaultReduceMultimemMaxCtas = 8;
constexpr int kSyncMultimemStageMaxCtas = 32;
constexpr int kDefaultDirectReduceSendMaxCtas = 8;
constexpr int kDefaultDirectCastReduceSendMaxCtas = 16;
constexpr int kSyncDirectReduceSendMaxCtas = 32;

void launch_publish_release(cudaStream_t stream, const LsaPeerAddrs& peer_ws_addrs, int buf_idx, int slot_idx, int self_rank, int world_size, uint64_t epoch_val);

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* d_macro_chunks,
    size_t num_macro_chunks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    bool macro_chunk_notify = false,
    int max_ctas = kDefaultCastSendMaxCtas);

void launch_reduce_cast_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* d_macro_chunks,
    size_t num_macro_chunks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    SymmDType input_dtype,
    SymmDType comm_dtype,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    bool macro_chunk_notify = false,
    int max_ctas = kDefaultReduceSendMaxCtas);

void launch_direct_reduce_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    SymmDType input_dtype,
    SymmDType output_dtype,
    const DirectOutputPeerAddrs& out_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    int max_ctas = kDefaultDirectReduceSendMaxCtas);

void launch_reduce_owner(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    size_t num_entries,
    const void* local_slot_base,
    const SymmWorkspace* local_ws,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    const std::array<size_t, kMaxDataGroups>& elems_per_token,
    size_t num_heads,
    size_t head_dim,
    const std::array<uint32_t, kMaxDataGroups>& group_base_units,
    uint32_t macro_chunk_tokens,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    bool wait_per_chunk,
    bool deterministic,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms = 0,
    int max_ctas = kDefaultReduceOwnerMaxCtas);

void launch_reduce_multimem(
    cudaStream_t stream,
    const MultimemReduceSplitDesc* d_splits,
    size_t num_splits,
    const void* mc_slot_base,
    const void* local_slot_base,
    const SymmWorkspace* local_ws,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    int num_groups,
    size_t out_num_tokens,
    const std::array<size_t, kMaxDataGroups>& elems_per_token,
    const std::array<uint32_t, kMaxDataGroups>& mm_group_base_units,
    const std::array<uint32_t, kMaxDataGroups>& uni_group_base_units,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    bool acc_reduce,
    uint8_t remote_wait_mask,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    uint64_t timeout_ms = 0,
    int max_ctas = kDefaultReduceMultimemMaxCtas);

void launch_signal_wait_gate(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms = 0);

void launch_debug_wait(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms);

} // namespace magi_attn_comm::grpcoll_symm
