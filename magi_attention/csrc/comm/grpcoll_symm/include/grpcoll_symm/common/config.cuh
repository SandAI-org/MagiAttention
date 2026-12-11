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

// Common compile-time constants for symmetric-memory group collectives.
// Pure header layer: must not include ATen, pybind11, or NCCL headers.

#ifdef __CUDACC__
#ifdef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#endif
#ifdef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_OPERATORS__
#endif
#ifdef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_HALF2_OPERATORS__
#endif
#ifdef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __CUDA_NO_BFLOAT162_OPERATORS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

#include <cstddef>
#include <cstdint>

namespace magi_attn_comm::grpcoll_symm {

static_assert(sizeof(size_t) == 8, "grpcoll_symm requires a 64-bit platform");

constexpr int kWarpSize = 32;

// Four named group-collective buffers per process group:
// GroupCastDefault (0), GroupReduceDefault (1), GroupCastQO (2), GroupReduceQO (3).
constexpr int kNumBuffers = 4;

// Maximum concurrent pipeline slots per named buffer.
constexpr int kMaxSlots = 8;

// Maximum intra-node LSA peer count (supports world_size = 1..8).
constexpr int kMaxLsaRanks = 8;

// cuStreamBatchMemOp enforces count < 256 per call; 254 WAIT_VALUE_64 ops
// plus 1 trailing CU_STREAM_MEM_OP_BARRIER(SYS) keeps the batch size <= 255.
constexpr int kMaxWaitOpsPerBatch = 254;
static_assert(kMaxWaitOpsPerBatch + 1 < 256, "cuStreamBatchMemOp requires fewer than 256 operations per batch");
static_assert(kMaxLsaRanks - 1 <= kMaxWaitOpsPerBatch, "single-node LSA peer waits must fit in one cuStreamBatchMemOp batch");

// Groups 0..2 carry tensor payload addressed in 16-byte units (up to 64 GiB via uint32_t);
// group 3 carries LSE addressed in 4-byte units (up to 16 GiB via uint32_t).
constexpr int kMaxDataGroups = 3;
constexpr uint8_t kLseGroupIdx = 3;
constexpr size_t kDataUnitBytes = 16;
constexpr size_t kLseUnitBytes = 4;

// Per-stage TMA 1D bulk copy chunk upper bound (32 KiB) so 3 warps x 2 stages = 192 KiB
// fits within SM90+ dynamic shared memory capacity (< 228 KiB per CTA).
constexpr size_t kMaxTmaChunkBytes = 32768;

// Copy Engine bulk-path selection bounds for group_cast and deferred group_reduce:
// 0-SM cudaMemcpyBatchAsync is enabled only when coalesced segment count is bounded and
// average contiguous segment size is large enough to amortize launch and signal overhead.
constexpr size_t kMaxCeSegments = 64;
constexpr uint64_t kMinAvgCeSegmentBytes = 8ULL * 1024ULL * 1024ULL;

// Per-slot macro-chunk signaling bounds for cooperative all-CTA group_reduce streaming:
// per-peer chunks stay <= kMaxReduceMacroChunksPerPeer so both sender and receiver chunk tables
// remain bounded by kMaxReduceMacroChunks across any fan-in or fan-out routing topology.
constexpr size_t kMaxReduceMacroChunks = 2048;
constexpr size_t kMaxReduceMacroChunksPerPeer = kMaxReduceMacroChunks / static_cast<size_t>(kMaxLsaRanks);
constexpr uint64_t kMultiPeerReduceMacroChunkBytes = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMinPairReduceMacroChunkBytes = 2ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxPairReduceMacroChunkBytes = 16ULL * 1024ULL * 1024ULL;

// Synchronous single-stream group_reduce base threshold on caller_stream:
// payloads up to max(kSyncSingleStreamReduceMaxBytes, num_remote_wait_ranks * kMultiPeerReduceMacroChunkBytes)
// execute send and full-SM owner reduction back-to-back on caller_stream without cross-stream events
// or per-chunk TMA drains.
constexpr uint64_t kSyncSingleStreamReduceMaxBytes = 32ULL * 1024ULL * 1024ULL;

// Minimum total multimem payload size above which non-symmetric 2-hop point-to-point reduction
// overrides NVSwitch multimem when per-rank bottleneck traffic favors point-to-point routing.
constexpr uint64_t kMinNonSymmDirectCostBytes = 256ULL * 1024ULL;

// Slot base alignment matches NCCL symmetric window alignment (4096 B).
constexpr size_t kSlotAlignBytes = 4096;

// Intra-slot data group start alignment (256 B).
constexpr size_t kGroupAlignBytes = 256;

// Symmetric memory allocation granularity (2 MiB).
constexpr size_t kWinAlignBytes = 2 * 1024 * 1024;

// Maximum watchdog timeout in milliseconds representable in 64-bit nanoseconds.
inline constexpr uint64_t kMaxDebugWaitTimeoutMs = UINT64_MAX / 1000000ULL;

static_assert(kGroupAlignBytes % kDataUnitBytes == 0, "kGroupAlignBytes must be a multiple of kDataUnitBytes");
static_assert(kGroupAlignBytes % kLseUnitBytes == 0, "kGroupAlignBytes must be a multiple of kLseUnitBytes");
static_assert(kSlotAlignBytes % kGroupAlignBytes == 0, "kSlotAlignBytes must be a multiple of kGroupAlignBytes");
static_assert(kWinAlignBytes % kSlotAlignBytes == 0, "kWinAlignBytes must be a multiple of kSlotAlignBytes");
static_assert(kMaxTmaChunkBytes % kDataUnitBytes == 0, "kMaxTmaChunkBytes must be a multiple of kDataUnitBytes");
static_assert(kMaxReduceMacroChunks > static_cast<size_t>(kMaxLsaRanks), "kMaxReduceMacroChunks must exceed kMaxLsaRanks");
static_assert((kMaxReduceMacroChunks % static_cast<size_t>(kMaxLsaRanks)) == 0, "kMaxReduceMacroChunks must be divisible by kMaxLsaRanks");
static_assert((kMaxReduceMacroChunks % 32) == 0, "kMaxReduceMacroChunks must be divisible by 32 for warp bitset caching");

} // namespace magi_attn_comm::grpcoll_symm
