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

#include "api.hpp"

#include <algorithm>
#include <array>
#include <mutex>

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>

namespace magi_attn_comm::grpcoll_symm {

namespace {

constexpr size_t kMaxTrackedCudaDevices = 64;

template <typename SrcT, typename CommT>
void ensure_reduce_cast_tma_smem_attribute() {
  int dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
  SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, "Invalid CUDA device ordinal in launch_reduce_cast_send");

  static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
  std::call_once(once_flags[static_cast<size_t>(dev)], []() {
    CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(
        reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ReduceCastTmaSmem))));
    CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(
        reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ReduceCastTmaSmem))));
  });
}

template <typename SrcT, typename CommT>
void dispatch_reduce_cast_send_typed(
    uint32_t grid_x,
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* d_macro_chunks,
    size_t num_macro_chunks,
    const ReduceSendInputPtrs& dev_input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    bool macro_chunk_notify) {
  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(ReduceCastTmaSmem) : 0;
  if (dynamic_smem_bytes > 0) {
    ensure_reduce_cast_tma_smem_attribute<SrcT, CommT>();
  }

  if (macro_chunk_notify) {
    reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, true><<<grid_x, kReduceCastSendThreads, dynamic_smem_bytes, stream>>>(
        d_tasks, num_tasks, d_macro_chunks, num_macro_chunks, dev_input_ptrs, input_lse_ptr, slot_peer_addrs, peer_ws_addrs, ctrl);
  } else {
    reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, false><<<grid_x, kReduceCastSendThreads, dynamic_smem_bytes, stream>>>(
        d_tasks, num_tasks, nullptr, 0, dev_input_ptrs, input_lse_ptr, slot_peer_addrs, peer_ws_addrs, ctrl);
  }
  CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename SrcT>
void dispatch_reduce_cast_send_comm(
    SymmDType comm_dtype,
    uint32_t grid_x,
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* d_macro_chunks,
    size_t num_macro_chunks,
    const ReduceSendInputPtrs& dev_input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    bool macro_chunk_notify) {
  switch (comm_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_cast_send_typed<SrcT, __nv_bfloat16>(
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_cast_send_typed<SrcT, __half>(
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_cast_send_typed<SrcT, float>(
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_cast_send_typed<SrcT, double>(
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported comm_dtype in launch_reduce_cast_send");
}

} // namespace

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
    bool macro_chunk_notify,
    int max_ctas) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_cast_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");
  SYMM_HOST_ASSERT(
      !macro_chunk_notify || num_macro_chunks == 0 || (d_macro_chunks != nullptr && ctrl.macro_chunk_cta_count != nullptr),
      "d_macro_chunks and ctrl.macro_chunk_cta_count must not be null when num_macro_chunks > 0");
  SYMM_HOST_ASSERT(!macro_chunk_notify || num_macro_chunks <= kMaxReduceMacroChunks, "num_macro_chunks exceeds kMaxReduceMacroChunks");

  const uint32_t grid_x = num_tasks == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(num_tasks, static_cast<size_t>(max_ctas)));

  ReduceSendInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  switch (input_dtype) {
    case SymmDType::kBFloat16:
      dispatch_reduce_cast_send_comm<__nv_bfloat16>(
          comm_dtype,
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat16:
      dispatch_reduce_cast_send_comm<__half>(
          comm_dtype,
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat32:
      dispatch_reduce_cast_send_comm<float>(
          comm_dtype,
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
    case SymmDType::kFloat64:
      dispatch_reduce_cast_send_comm<double>(
          comm_dtype,
          grid_x,
          stream,
          d_tasks,
          num_tasks,
          d_macro_chunks,
          num_macro_chunks,
          dev_input_ptrs,
          input_lse_ptr,
          slot_peer_addrs,
          peer_ws_addrs,
          ctrl,
          macro_chunk_notify);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported input_dtype in launch_reduce_cast_send");
}

namespace {

template <typename OutT>
void ensure_direct_tma_atomic_smem_attribute() {
  int dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
  SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, "Invalid CUDA device ordinal in launch_direct_reduce_send");

  static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
  std::call_once(once_flags[static_cast<size_t>(dev)], []() {
    CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(
        direct_tma_atomic_send_kernel<OutT, kDirectTmaAtomicThreads>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(DirectTmaAtomicSmem))));
  });
}

template <typename SrcT, typename OutT>
void ensure_direct_cast_atomic_smem_attribute() {
  int dev = -1;
  CUDA_RUNTIME_CHECK(cudaGetDevice(&dev));
  SYMM_HOST_ASSERT(dev >= 0 && static_cast<size_t>(dev) < kMaxTrackedCudaDevices, "Invalid CUDA device ordinal in launch_direct_reduce_send");

  static std::array<std::once_flag, kMaxTrackedCudaDevices> once_flags{};
  std::call_once(once_flags[static_cast<size_t>(dev)], []() {
    CUDA_RUNTIME_CHECK(cudaFuncSetAttribute(
        direct_cast_atomic_send_kernel<SrcT, OutT, kReduceCastSendThreads>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ReduceCastTmaSmem))));
  });
}

template <typename SrcT, typename OutT>
void dispatch_direct_reduce_send_typed(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const ReduceSendInputPtrs& dev_input_ptrs,
    const DirectOutputPeerAddrs& out_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    int max_ctas) {
  if constexpr (std::is_same_v<SrcT, OutT>) {
    const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(DirectTmaAtomicSmem) : 0;
    if (dynamic_smem_bytes > 0) {
      ensure_direct_tma_atomic_smem_attribute<OutT>();
    }
    const size_t needed_ctas = num_tasks == 0 ? 1u : ceil_div(num_tasks, static_cast<size_t>(kDirectTmaAtomicWarps));
    const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(needed_ctas, static_cast<size_t>(max_ctas)));
    direct_tma_atomic_send_kernel<OutT, kDirectTmaAtomicThreads>
        <<<grid_x, kDirectTmaAtomicThreads, dynamic_smem_bytes, stream>>>(d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl);
  } else {
    const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(ReduceCastTmaSmem) : 0;
    if (dynamic_smem_bytes > 0) {
      ensure_direct_cast_atomic_smem_attribute<SrcT, OutT>();
    }
    const uint32_t grid_x = num_tasks == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(num_tasks, static_cast<size_t>(max_ctas)));
    direct_cast_atomic_send_kernel<SrcT, OutT, kReduceCastSendThreads>
        <<<grid_x, kReduceCastSendThreads, dynamic_smem_bytes, stream>>>(d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl);
  }
  CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename SrcT>
void dispatch_direct_reduce_send_out(
    SymmDType output_dtype,
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const ReduceSendInputPtrs& dev_input_ptrs,
    const DirectOutputPeerAddrs& out_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    int max_ctas) {
  switch (output_dtype) {
    case SymmDType::kBFloat16:
      dispatch_direct_reduce_send_typed<SrcT, __nv_bfloat16>(stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat16:
      dispatch_direct_reduce_send_typed<SrcT, __half>(stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat32:
      dispatch_direct_reduce_send_typed<SrcT, float>(stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat64:
      break;
  }
  SYMM_HOST_ASSERT(false, "launch_direct_reduce_send supports only bf16, fp16, and fp32 output_dtype");
}

} // namespace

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
    int max_ctas) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_direct_reduce_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");

  ReduceSendInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  switch (input_dtype) {
    case SymmDType::kBFloat16:
      dispatch_direct_reduce_send_out<__nv_bfloat16>(output_dtype, stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat16:
      dispatch_direct_reduce_send_out<__half>(output_dtype, stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat32:
      dispatch_direct_reduce_send_out<float>(output_dtype, stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
    case SymmDType::kFloat64:
      dispatch_direct_reduce_send_out<double>(output_dtype, stream, d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl, max_ctas);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported input_dtype in launch_direct_reduce_send");
}

} // namespace magi_attn_comm::grpcoll_symm
