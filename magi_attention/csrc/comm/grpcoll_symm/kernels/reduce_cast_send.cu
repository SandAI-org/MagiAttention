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

#include <grpcoll_symm/impls/reduce_cast_send.cuh>

namespace magi_attn_comm::grpcoll_symm {

namespace {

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
    uint32_t* cta_done_counter,
    int* kernel_barrier_d_val,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch,
    bool macro_chunk_notify) {
  if (macro_chunk_notify) {
    reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, true><<<grid_x, kReduceCastSendThreads, 0, stream>>>(
        d_tasks,
        num_tasks,
        d_macro_chunks,
        num_macro_chunks,
        dev_input_ptrs,
        input_lse_ptr,
        slot_peer_addrs,
        peer_ws_addrs,
        cta_done_counter,
        kernel_barrier_d_val,
        buf_idx,
        slot_idx,
        self_rank,
        remote_notify_mask,
        epoch);
  } else {
    reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, false><<<grid_x, kReduceCastSendThreads, 0, stream>>>(
        d_tasks,
        num_tasks,
        nullptr,
        0,
        dev_input_ptrs,
        input_lse_ptr,
        slot_peer_addrs,
        peer_ws_addrs,
        cta_done_counter,
        kernel_barrier_d_val,
        buf_idx,
        slot_idx,
        self_rank,
        remote_notify_mask,
        epoch);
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
    uint32_t* cta_done_counter,
    int* kernel_barrier_d_val,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
    uint32_t* cta_done_counter,
    int* kernel_barrier_d_val,
    int buf_idx,
    int slot_idx,
    int self_rank,
    uint8_t remote_notify_mask,
    uint64_t epoch,
    bool macro_chunk_notify,
    int max_ctas) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_cast_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");
  SYMM_HOST_ASSERT(!macro_chunk_notify || num_macro_chunks == 0 || d_macro_chunks != nullptr, "d_macro_chunks must not be null when num_macro_chunks > 0");

  const size_t work_units = macro_chunk_notify ? num_macro_chunks : num_tasks;
  const uint32_t grid_x = work_units == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(work_units, static_cast<size_t>(max_ctas)));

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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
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
          cta_done_counter,
          kernel_barrier_d_val,
          buf_idx,
          slot_idx,
          self_rank,
          remote_notify_mask,
          epoch,
          macro_chunk_notify);
      return;
  }
  SYMM_HOST_ASSERT(false, "Unsupported input_dtype in launch_reduce_cast_send");
}

} // namespace magi_attn_comm::grpcoll_symm
