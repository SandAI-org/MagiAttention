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

// First-hop double-buffered TMA dtype-conversion and staging send kernel for symmetric group_reduce.
// Loads data groups 0..2 via bulk TMA G2S into shared memory, vector-converts SrcT to CommT in shared
// memory, pushes coalesced bulk TMA S2G chunks over NVLink/LSA, copies LSE group 3 without dtype
// conversion (TMA G2S/S2G when 16B-aligned with 4B fallback), arrives at KernelBarrier at entry,
// and publishes data_ready_epoch via send_epilogue.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/ptx.cuh>
#include <grpcoll_symm/impls/send_epilogue.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>

namespace magi_attn_comm::grpcoll_symm {

enum class SymmDType : uint8_t {
  kBFloat16 = 0,
  kFloat16 = 1,
  kFloat32 = 2,
  kFloat64 = 3,
};

__host__ __device__ __forceinline__ constexpr size_t symm_dtype_bytes(SymmDType dt) noexcept {
  switch (dt) {
    case SymmDType::kBFloat16:
    case SymmDType::kFloat16:
      return 2;
    case SymmDType::kFloat32:
      return 4;
    case SymmDType::kFloat64:
      return 8;
  }
  return 0;
}

constexpr int kReduceCastSendThreads = 256;
constexpr int kReduceCastStages = 2;
constexpr size_t kReduceCastStageBytes = kMaxTmaChunkBytes;

struct alignas(8) ReduceSendInputPtrs {
  const void* ptr[kMaxDataGroups];
};

SYMM_STATIC_ASSERT(sizeof(ReduceSendInputPtrs) == 24 && alignof(ReduceSendInputPtrs) == 8, "ReduceSendInputPtrs must be 24 bytes and 8-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceSendInputPtrs>&& std::is_trivially_copyable_v<ReduceSendInputPtrs>,
    "ReduceSendInputPtrs must be standard-layout and trivially copyable");

struct alignas(128) ReduceCastTmaSmem {
  alignas(128) uint8_t src_buf[kReduceCastStages][kReduceCastStageBytes];
  alignas(128) uint8_t dst_buf[kReduceCastStages][kReduceCastStageBytes];
  alignas(8) uint64_t mbar[kReduceCastStages];
};

SYMM_STATIC_ASSERT(alignof(ReduceCastTmaSmem) == 128, "ReduceCastTmaSmem must be 128-byte aligned");
SYMM_STATIC_ASSERT(sizeof(ReduceCastTmaSmem) <= 227 * 1024, "ReduceCastTmaSmem must fit within SM90+ per-CTA dynamic shared memory limit");

#ifdef __CUDACC__

template <typename DstT, typename SrcT>
__device__ __forceinline__ DstT symm_cast_scalar(SrcT val) {
  if constexpr (std::is_same_v<DstT, SrcT>) {
    return val;
  } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __nv_bfloat16>) {
    return __float2bfloat16_rn(val);
  } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, __half>) {
    return __float2half_rn(val);
  } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, double>) {
    return static_cast<double>(val);
  } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, float>) {
    return __bfloat162float(val);
  } else if constexpr (std::is_same_v<SrcT, __half> && std::is_same_v<DstT, float>) {
    return __half2float(val);
  } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, __half>) {
    return __float2half_rn(__bfloat162float(val));
  } else if constexpr (std::is_same_v<SrcT, __half> && std::is_same_v<DstT, __nv_bfloat16>) {
    return __float2bfloat16_rn(__half2float(val));
  } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16> && std::is_same_v<DstT, double>) {
    return static_cast<double>(__bfloat162float(val));
  } else if constexpr (std::is_same_v<SrcT, __half> && std::is_same_v<DstT, double>) {
    return static_cast<double>(__half2float(val));
  } else if constexpr (std::is_same_v<SrcT, double> && std::is_same_v<DstT, float>) {
    return __double2float_rn(val);
  } else if constexpr (std::is_same_v<SrcT, double> && std::is_same_v<DstT, __nv_bfloat16>) {
    return __double2bfloat16(val);
  } else if constexpr (std::is_same_v<SrcT, double> && std::is_same_v<DstT, __half>) {
    return __double2half(val);
  } else {
    static_assert(sizeof(SrcT) == 0, "Unsupported (SrcT, DstT) conversion pair");
  }
}

template <typename T, int kElems>
struct alignas(16) AlignedVec {
  static_assert((sizeof(T) * static_cast<size_t>(kElems)) % 16 == 0, "AlignedVec byte size must be a multiple of 16 bytes");
  static constexpr int kNumUint4 = static_cast<int>((sizeof(T) * static_cast<size_t>(kElems)) / sizeof(uint4));

  union Storage {
    uint4 words[kNumUint4];
    T elems[kElems];
  } data;

  __device__ __forceinline__ void load(const T* ptr) {
    const auto* src_u4 = reinterpret_cast<const uint4*>(ptr);
#pragma unroll
    for (int i = 0; i < kNumUint4; ++i) {
      data.words[i] = src_u4[i];
    }
  }

  __device__ __forceinline__ void load_cs(const T* ptr) {
    const auto* src_u4 = reinterpret_cast<const uint4*>(ptr);
#pragma unroll
    for (int i = 0; i < kNumUint4; ++i) {
      data.words[i] = ld_global_cs_u4(&src_u4[i]);
    }
  }

  __device__ __forceinline__ void store(T* ptr) const {
    auto* dst_u4 = reinterpret_cast<uint4*>(ptr);
#pragma unroll
    for (int i = 0; i < kNumUint4; ++i) {
      dst_u4[i] = data.words[i];
    }
  }
};

template <typename SrcT, typename CommT, int kVec>
__device__ __forceinline__ void convert_aligned_vec(AlignedVec<CommT, kVec>& dst_vec, const AlignedVec<SrcT, kVec>& src_vec) {
  if constexpr (std::is_same_v<SrcT, CommT>) {
#pragma unroll
    for (int i = 0; i < AlignedVec<CommT, kVec>::kNumUint4; ++i) {
      dst_vec.data.words[i] = src_vec.data.words[i];
    }
  } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<CommT, __nv_bfloat16>) {
    static_assert(kVec % 2 == 0, "Packed bf16x2 conversion requires even kVec");
    auto* dst_bf162 = reinterpret_cast<__nv_bfloat162*>(dst_vec.data.elems);
#pragma unroll
    for (int i = 0; i < kVec; i += 2) {
      dst_bf162[i >> 1] = __float22bfloat162_rn(make_float2(src_vec.data.elems[i], src_vec.data.elems[i + 1]));
    }
  } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<CommT, __half>) {
    static_assert(kVec % 2 == 0, "Packed half2 conversion requires even kVec");
    auto* dst_h2 = reinterpret_cast<__half2*>(dst_vec.data.elems);
#pragma unroll
    for (int i = 0; i < kVec; i += 2) {
      dst_h2[i >> 1] = __float22half2_rn(make_float2(src_vec.data.elems[i], src_vec.data.elems[i + 1]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dst_vec.data.elems[i] = symm_cast_scalar<CommT>(src_vec.data.elems[i]);
    }
  }
}

enum class ReduceCastSubMode : uint8_t {
  kTmaDataCast = 0,
  kTmaRawCopy = 1,
  kLseWordCopy = 2,
};

struct ReduceCastSubChunk {
  const void* src_ptr;
  void* dst_ptr;
  uint32_t src_bytes;
  uint32_t dst_bytes;
  uint32_t count;
  ReduceCastSubMode mode;
};

__device__ __forceinline__ bool reduce_cast_uses_tma(ReduceCastSubMode mode) {
  return mode == ReduceCastSubMode::kTmaDataCast || mode == ReduceCastSubMode::kTmaRawCopy;
}

template <typename SrcT, typename CommT>
__device__ __forceinline__ bool fetch_next_reduce_cast_subchunk(
    const ChunkTask* __restrict__ tasks,
    size_t task_end,
    size_t task_stride,
    size_t& io_task_idx,
    size_t& io_elem_off,
    const ReduceSendInputPtrs& input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    ReduceCastSubChunk& out) {
  if (io_task_idx >= task_end) {
    return false;
  }

  constexpr size_t kMinElemBytes = sizeof(SrcT) < sizeof(CommT) ? sizeof(SrcT) : sizeof(CommT);
  constexpr int kVec = static_cast<int>(kDataUnitBytes / kMinElemBytes);
  constexpr size_t kMaxSrcElems = kReduceCastStageBytes / sizeof(SrcT);
  constexpr size_t kMaxDstElems = kReduceCastStageBytes / sizeof(CommT);
  constexpr size_t kMaxSubElems = kMaxSrcElems < kMaxDstElems ? kMaxSrcElems : kMaxDstElems;

  const ChunkTask task = tasks[io_task_idx];
  SYMM_DEVICE_ASSERT(task.nbytes > 0 && task.nbytes <= kMaxTmaChunkBytes, "Invalid ChunkTask nbytes=%u", task.nbytes);
  SYMM_DEVICE_ASSERT(
      task.dst_lsa_rank < kMaxLsaRanks && slot_peer_addrs.addr[task.dst_lsa_rank] != 0, "Invalid dst_lsa_rank=%u", static_cast<unsigned>(task.dst_lsa_rank));

  uint8_t* dst_base = reinterpret_cast<uint8_t*>(slot_peer_addrs.addr[task.dst_lsa_rank] + task.dst_byte_offset());

  if (task.group_idx == kLseGroupIdx) {
    SYMM_DEVICE_ASSERT(input_lse_ptr != nullptr, "Null input_lse_ptr for LSE ChunkTask");
    const uint8_t* src_raw = static_cast<const uint8_t*>(input_lse_ptr) + task.src_byte_offset();
    const bool is_16b_aligned = ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_base) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u;
    if (is_16b_aligned) {
      out = ReduceCastSubChunk{src_raw, dst_base, task.nbytes, task.nbytes, task.nbytes >> 4, ReduceCastSubMode::kTmaRawCopy};
    } else {
      SYMM_DEVICE_ASSERT(
          (task.nbytes & 0x3u) == 0u && ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_base)) & 0x3u) == 0u,
          "Unaligned LSE ChunkTask requires 4-byte alignment");
      out = ReduceCastSubChunk{src_raw, dst_base, task.nbytes, task.nbytes, task.nbytes >> 2, ReduceCastSubMode::kLseWordCopy};
    }
    io_task_idx += task_stride;
    io_elem_off = 0;
    return true;
  }

  SYMM_DEVICE_ASSERT(task.group_idx < kMaxDataGroups, "Invalid ChunkTask group_idx=%u", static_cast<unsigned>(task.group_idx));
  const auto* src_group_base = static_cast<const uint8_t*>(input_ptrs.ptr[task.group_idx]);
  SYMM_DEVICE_ASSERT(src_group_base != nullptr, "Null data input_ptr for group %u", static_cast<unsigned>(task.group_idx));
  const uint8_t* src_base = src_group_base + task.src_byte_offset();

  SYMM_DEVICE_ASSERT(
      ((reinterpret_cast<uintptr_t>(src_base) | reinterpret_cast<uintptr_t>(dst_base) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u,
      "Data ChunkTask requires 16-byte alignment on src, dst, and nbytes");
  const size_t total_elems = static_cast<size_t>(task.nbytes) / sizeof(CommT);
  SYMM_DEVICE_ASSERT(
      io_elem_off < total_elems && (total_elems % static_cast<size_t>(kVec)) == 0,
      "Data ChunkTask total_elems=%llu invalid for kVec=%d",
      static_cast<unsigned long long>(total_elems),
      kVec);

  const size_t rem_elems = total_elems - io_elem_off;
  const size_t sub_elems = rem_elems < kMaxSubElems ? rem_elems : kMaxSubElems;
  const uint32_t sub_src_bytes = static_cast<uint32_t>(sub_elems * sizeof(SrcT));
  const uint32_t sub_dst_bytes = static_cast<uint32_t>(sub_elems * sizeof(CommT));

  out = ReduceCastSubChunk{
      src_base + io_elem_off * sizeof(SrcT),
      dst_base + io_elem_off * sizeof(CommT),
      sub_src_bytes,
      sub_dst_bytes,
      static_cast<uint32_t>(sub_elems / static_cast<size_t>(kVec)),
      ReduceCastSubMode::kTmaDataCast,
  };

  if (io_elem_off + sub_elems >= total_elems) {
    io_task_idx += task_stride;
    io_elem_off = 0;
  } else {
    io_elem_off += sub_elems;
  }
  return true;
}

template <typename SrcT, typename CommT, int kBlockThreads>
__device__ __forceinline__ void reduce_cast_process_task_range(
    const ChunkTask* __restrict__ tasks,
    size_t task_begin,
    size_t task_end,
    const ReduceSendInputPtrs& input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    ReduceCastTmaSmem* smem,
    uint32_t (&parity)[kReduceCastStages]) {
  constexpr size_t kMinElemBytes = sizeof(SrcT) < sizeof(CommT) ? sizeof(SrcT) : sizeof(CommT);
  constexpr int kVec = static_cast<int>(kDataUnitBytes / kMinElemBytes);

  const size_t task_stride = static_cast<size_t>(gridDim.x);
  size_t cursor_task_idx = task_begin + static_cast<size_t>(blockIdx.x);
  size_t cursor_elem_off = 0;

  ReduceCastSubChunk cur{};
  bool has_cur =
      fetch_next_reduce_cast_subchunk<SrcT, CommT>(tasks, task_end, task_stride, cursor_task_idx, cursor_elem_off, input_ptrs, input_lse_ptr, slot_peer_addrs, cur);

  int stage = 0;
  int s2g_in_flight = 0;
  bool issued_s2g = false;
  bool prefetched_g2s = false;

  if (has_cur && reduce_cast_uses_tma(cur.mode)) {
    if (threadIdx.x == 0) {
      mbarrier_arrive_expect_tx(&smem->mbar[0], cur.src_bytes);
      cp_async_bulk_g2s_evict_first(smem->src_buf[0], cur.src_ptr, cur.src_bytes, &smem->mbar[0]);
    }
    prefetched_g2s = true;
  }

  while (has_cur) {
    ReduceCastSubChunk next{};
    const bool has_next =
        fetch_next_reduce_cast_subchunk<SrcT, CommT>(tasks, task_end, task_stride, cursor_task_idx, cursor_elem_off, input_ptrs, input_lse_ptr, slot_peer_addrs, next);

    if (reduce_cast_uses_tma(cur.mode)) {
      const int next_stage = stage ^ 1;
      const bool prefetch_next = has_next && reduce_cast_uses_tma(next.mode);

      if (threadIdx.x == 0) {
        if (!prefetched_g2s) {
          mbarrier_arrive_expect_tx(&smem->mbar[stage], cur.src_bytes);
          cp_async_bulk_g2s_evict_first(smem->src_buf[stage], cur.src_ptr, cur.src_bytes, &smem->mbar[stage]);
        }
        if (prefetch_next) {
          mbarrier_arrive_expect_tx(&smem->mbar[next_stage], next.src_bytes);
          cp_async_bulk_g2s_evict_first(smem->src_buf[next_stage], next.src_ptr, next.src_bytes, &smem->mbar[next_stage]);
        }
        mbarrier_wait_parity(&smem->mbar[stage], parity[stage]);
        if (s2g_in_flight >= 2) {
          cp_async_bulk_wait_group_read_1();
        }
      }
      parity[stage] ^= 1u;
      __syncthreads();

      if (cur.mode == ReduceCastSubMode::kTmaDataCast) {
        const auto* smem_src = reinterpret_cast<const SrcT*>(smem->src_buf[stage]);
        auto* smem_dst = reinterpret_cast<CommT*>(smem->dst_buf[stage]);
        for (uint32_t v = threadIdx.x; v < cur.count; v += static_cast<uint32_t>(kBlockThreads)) {
          const size_t elem_off = static_cast<size_t>(v) * static_cast<size_t>(kVec);
          AlignedVec<SrcT, kVec> src_vec;
          AlignedVec<CommT, kVec> dst_vec;
          src_vec.load(smem_src + elem_off);
          convert_aligned_vec<SrcT, CommT, kVec>(dst_vec, src_vec);
          dst_vec.store(smem_dst + elem_off);
        }
      } else {
        const auto* smem_src_u4 = reinterpret_cast<const uint4*>(smem->src_buf[stage]);
        auto* smem_dst_u4 = reinterpret_cast<uint4*>(smem->dst_buf[stage]);
        for (uint32_t idx = threadIdx.x; idx < cur.count; idx += static_cast<uint32_t>(kBlockThreads)) {
          smem_dst_u4[idx] = smem_src_u4[idx];
        }
      }
      __syncthreads();

      if (threadIdx.x == 0) {
        fence_proxy_async_shared_cta();
        cp_async_bulk_s2g(cur.dst_ptr, smem->dst_buf[stage], cur.dst_bytes);
        cp_async_bulk_commit_group();
      }
      issued_s2g = true;
      if (s2g_in_flight < 2) {
        ++s2g_in_flight;
      }
      stage = next_stage;
      prefetched_g2s = prefetch_next;
    } else {
      const auto* src_u32 = static_cast<const uint32_t*>(cur.src_ptr);
      auto* dst_u32 = static_cast<uint32_t*>(cur.dst_ptr);
      for (uint32_t w = threadIdx.x; w < cur.count; w += static_cast<uint32_t>(kBlockThreads)) {
        dst_u32[w] = src_u32[w];
      }
      if (has_next && reduce_cast_uses_tma(next.mode)) {
        if (threadIdx.x == 0) {
          mbarrier_arrive_expect_tx(&smem->mbar[stage], next.src_bytes);
          cp_async_bulk_g2s_evict_first(smem->src_buf[stage], next.src_ptr, next.src_bytes, &smem->mbar[stage]);
        }
        prefetched_g2s = true;
      } else {
        prefetched_g2s = false;
      }
    }

    has_cur = has_next;
    cur = next;
  }

  if (threadIdx.x == 0 && issued_s2g) {
    cp_async_bulk_wait_group_0();
  }
  __syncthreads();
}

// Launched with gridDim.x >= 1 even when num_tasks == 0 so CTA 0 thread 0 unconditionally
// arrives at kernel_barrier_d_val at entry and executes send_epilogue.
template <typename SrcT, typename CommT, int kBlockThreads = kReduceCastSendThreads>
__global__ __launch_bounds__(kBlockThreads, 1) void reduce_cast_send_kernel(
    const ChunkTask* __restrict__ tasks,
    size_t num_tasks,
    const __grid_constant__ ReduceSendInputPtrs input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const __grid_constant__ LsaPeerAddrs slot_peer_addrs,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    const __grid_constant__ SendControlArgs ctrl) {
  kernel_barrier_arrive(ctrl.kernel_barrier_d_val);
  send_prologue_wait_release(ctrl);

  if (num_tasks > 0) {
    SYMM_DEVICE_ASSERT(tasks != nullptr, "tasks must not be null when num_tasks > 0");
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto* smem = reinterpret_cast<ReduceCastTmaSmem*>(smem_raw);

    if (threadIdx.x == 0) {
#pragma unroll
      for (int st = 0; st < kReduceCastStages; ++st) {
        mbarrier_init(&smem->mbar[st], 1u);
      }
    }
    __syncthreads();

    uint32_t parity[kReduceCastStages] = {0u, 0u};
    reduce_cast_process_task_range<SrcT, CommT, kBlockThreads>(tasks, 0, num_tasks, input_ptrs, input_lse_ptr, slot_peer_addrs, smem, parity);

    if (threadIdx.x == 0) {
#pragma unroll
      for (int st = 0; st < kReduceCastStages; ++st) {
        mbarrier_inval(&smem->mbar[st]);
      }
    }
    __syncthreads();
  }

  send_epilogue(peer_ws_addrs, ctrl);
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
