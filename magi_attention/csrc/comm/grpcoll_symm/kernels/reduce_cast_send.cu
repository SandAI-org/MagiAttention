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

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>

namespace magi_attn_comm::grpcoll_symm {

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
  using namespace kernel_launch_detail;
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_cast_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");
  SYMM_HOST_ASSERT(
      !macro_chunk_notify || num_macro_chunks == 0 || (d_macro_chunks != nullptr && ctrl.macro_chunk_cta_count != nullptr),
      "d_macro_chunks and ctrl.macro_chunk_cta_count must not be null when num_macro_chunks > 0");
  SYMM_HOST_ASSERT(!macro_chunk_notify || num_macro_chunks <= kMaxReduceMacroChunks, "num_macro_chunks exceeds kMaxReduceMacroChunks");

  const uint32_t grid_x = num_tasks == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(num_tasks, static_cast<size_t>(max_ctas)));
  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(ReduceCastTmaSmem) : 0;
  const ReduceSendInputPtrs dev_input_ptrs = make_reduce_send_input_ptrs(input_ptrs);

  dispatch_symm_dtype(input_dtype, "Unsupported input_dtype in launch_reduce_cast_send", [&](auto src_tag) {
    using SrcT = typename decltype(src_tag)::type;
    dispatch_symm_dtype(comm_dtype, "Unsupported comm_dtype in launch_reduce_cast_send", [&](auto comm_tag) {
      using CommT = typename decltype(comm_tag)::type;
      dispatch_bool(macro_chunk_notify, [&](auto notify_tag) {
        constexpr bool kNotify = decltype(notify_tag)::value;
        if (dynamic_smem_bytes > 0) {
          ensure_kernel_max_dynamic_smem<&reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, kNotify>, sizeof(ReduceCastTmaSmem)>("launch_reduce_cast_send");
        }
        reduce_cast_send_kernel<SrcT, CommT, kReduceCastSendThreads, kNotify><<<grid_x, kReduceCastSendThreads, dynamic_smem_bytes, stream>>>(
            d_tasks,
            num_tasks,
            kNotify ? d_macro_chunks : nullptr,
            kNotify ? num_macro_chunks : 0,
            dev_input_ptrs,
            input_lse_ptr,
            slot_peer_addrs,
            peer_ws_addrs,
            ctrl);
      });
    });
  });
  CUDA_KERNEL_LAUNCH_CHECK();
}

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
  using namespace kernel_launch_detail;
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_direct_reduce_send requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");

  const ReduceSendInputPtrs dev_input_ptrs = make_reduce_send_input_ptrs(input_ptrs);

  dispatch_symm_dtype(input_dtype, "Unsupported input_dtype in launch_direct_reduce_send", [&](auto src_tag) {
    using SrcT = typename decltype(src_tag)::type;
    dispatch_symm_dtype</*kAllowFloat64=*/false>(output_dtype, "launch_direct_reduce_send supports only bf16, fp16, and fp32 output_dtype", [&](auto out_tag) {
      using OutT = typename decltype(out_tag)::type;
      if constexpr (std::is_same_v<SrcT, OutT>) {
        const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(DirectTmaAtomicSmem) : 0;
        if (dynamic_smem_bytes > 0) {
          ensure_kernel_max_dynamic_smem<&direct_tma_atomic_send_kernel<OutT, kDirectTmaAtomicThreads>, sizeof(DirectTmaAtomicSmem)>("launch_direct_reduce_send");
        }
        const size_t needed_ctas = num_tasks == 0 ? 1u : ceil_div(num_tasks, static_cast<size_t>(kDirectTmaAtomicWarps));
        const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(needed_ctas, static_cast<size_t>(max_ctas)));
        direct_tma_atomic_send_kernel<OutT, kDirectTmaAtomicThreads>
            <<<grid_x, kDirectTmaAtomicThreads, dynamic_smem_bytes, stream>>>(d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl);
      } else {
        const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(ReduceCastTmaSmem) : 0;
        if (dynamic_smem_bytes > 0) {
          ensure_kernel_max_dynamic_smem<&direct_cast_atomic_send_kernel<SrcT, OutT, kReduceCastSendThreads>, sizeof(ReduceCastTmaSmem)>("launch_direct_reduce_send");
        }
        const uint32_t grid_x = num_tasks == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(num_tasks, static_cast<size_t>(max_ctas)));
        direct_cast_atomic_send_kernel<SrcT, OutT, kReduceCastSendThreads>
            <<<grid_x, kReduceCastSendThreads, dynamic_smem_bytes, stream>>>(d_tasks, num_tasks, dev_input_ptrs, out_peer_addrs, peer_ws_addrs, ctrl);
      }
    });
  });
  CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace magi_attn_comm::grpcoll_symm
