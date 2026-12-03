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

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace magi_attn_comm::grpcoll_symm {

// Enqueues a batch of device-to-device copies on an explicit non-NULL CUDA stream via
// cudaMemcpyBatchAsync with cudaMemcpySrcAccessOrderStream and cudaMemcpyFlagPreferOverlapWithCompute.
// Rejects the legacy NULL stream (nullptr / cudaStreamLegacy) unconditionally.
void copy_engine_push(cudaStream_t stream, void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count);

void copy_engine_push(cudaStream_t stream, const std::vector<void*>& dsts, const std::vector<const void*>& srcs, const std::vector<size_t>& sizes);

// Pushes an 8-byte release epoch from local_release_staging into each remote peer's
// released_from cell via individual cudaMemcpyAsync(D2D) calls so release_slot works on
// any stream including the legacy NULL stream (torch.cuda.default_stream(), stream == 0).
void release_signal_push(cudaStream_t stream, const uint64_t* local_release_staging, void* const* peer_released_cells, size_t count);

void release_signal_push(cudaStream_t stream, const uint64_t* local_release_staging, const std::vector<void*>& peer_released_cells);

// Enqueues local CU_STREAM_MEM_OP_WAIT_VALUE_64 (CU_STREAM_WAIT_VALUE_GEQ) operations
// chunked into at most kMaxWaitOpsPerBatch (254) waits per batch and appends
// CU_STREAM_MEM_OP_BARRIER (CU_STREAM_MEMORY_BARRIER_TYPE_SYS) to the final batch
// (<= 255 ops per cuStreamBatchMemOp call). No-op when count == 0.
void stream_wait_value64_batch(CUstream stream, uint64_t* const* local_addrs, size_t count, uint64_t target);

void stream_wait_value64_batch(CUstream stream, const std::vector<uint64_t*>& local_addrs, uint64_t target);

// Enqueues a single CU_STREAM_MEM_OP_WRITE_VALUE_64 (CU_STREAM_WRITE_VALUE_DEFAULT) on stream.
void stream_write_value64(CUstream stream, uint64_t* local_addr, uint64_t value);

} // namespace magi_attn_comm::grpcoll_symm
