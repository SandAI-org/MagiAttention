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

// Host-callable JIT kernel launch interfaces for grpcoll_symm.

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/impls/reduce_owner.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

namespace magi_attn_comm::grpcoll_symm {

class JitKernel;

constexpr int kSendMaxCtas = 8;
constexpr int kDefaultReduceOwnerMaxCtas = 24;

std::shared_ptr<JitKernel> resolve_cast_tma_send_kernel();
std::shared_ptr<JitKernel> resolve_reduce_cast_send_kernel(SymmDType input_dtype, SymmDType comm_dtype);
std::shared_ptr<JitKernel> resolve_reduce_owner_kernel(
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    int num_groups,
    bool acc_reduce,
    bool deterministic);
std::shared_ptr<JitKernel> resolve_signal_wait_gate_kernel();
std::shared_ptr<JitKernel> resolve_debug_wait_kernel();

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    const std::shared_ptr<JitKernel>& pre_resolved = nullptr);

void launch_reduce_cast_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    SymmDType input_dtype,
    SymmDType comm_dtype,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    const std::shared_ptr<JitKernel>& pre_resolved = nullptr);

void launch_reduce_owner(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    size_t num_entries,
    const void* local_slot_base,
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
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    bool deterministic,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    int max_ctas = kDefaultReduceOwnerMaxCtas,
    const std::shared_ptr<JitKernel>& pre_resolved = nullptr);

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
    uint64_t timeout_ms = 0,
    const std::shared_ptr<JitKernel>& pre_resolved = nullptr);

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
    uint64_t timeout_ms,
    const std::shared_ptr<JitKernel>& pre_resolved = nullptr);

} // namespace magi_attn_comm::grpcoll_symm
