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

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

#ifndef CUDA_KERNEL_LAUNCH_CHECK
#define CUDA_KERNEL_LAUNCH_CHECK() CUDA_RUNTIME_CHECK(cudaGetLastError())
#endif

namespace magi_attn_comm::grpcoll_symm {

constexpr int kDefaultCastSendMaxCtas = 16;

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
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
    int max_ctas = kDefaultCastSendMaxCtas);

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
