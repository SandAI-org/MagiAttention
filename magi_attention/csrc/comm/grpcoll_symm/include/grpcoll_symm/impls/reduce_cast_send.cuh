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

// First-hop SM dtype-conversion and staging send kernel for symmetric group_reduce.
// Converts data groups 0..2 from SrcT to CommT via 128-bit vectorized loads/stores,
// copies LSE group 3 without dtype conversion (16B vectorized with 4B fallback),
// arrives at KernelBarrier at entry, and publishes data_ready_epoch via send_epilogue.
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

constexpr int kReduceCastSendThreads = 256;

struct alignas(8) ReduceSendInputPtrs {
  const void* ptr[kMaxDataGroups];
};

SYMM_STATIC_ASSERT(sizeof(ReduceSendInputPtrs) == 24 && alignof(ReduceSendInputPtrs) == 8, "ReduceSendInputPtrs must be 24 bytes and 8-byte aligned");
SYMM_STATIC_ASSERT(
    std::is_standard_layout_v<ReduceSendInputPtrs>&& std::is_trivially_copyable_v<ReduceSendInputPtrs>,
    "ReduceSendInputPtrs must be standard-layout and trivially copyable");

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

template <typename SrcT, typename CommT, int kBlockThreads>
__device__ __forceinline__ void reduce_cast_process_task_range(
    const ChunkTask* __restrict__ tasks,
    size_t task_begin,
    size_t task_end,
    const ReduceSendInputPtrs& input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs) {
  constexpr size_t kMinElemBytes = sizeof(SrcT) < sizeof(CommT) ? sizeof(SrcT) : sizeof(CommT);
  constexpr int kVec = static_cast<int>(kDataUnitBytes / kMinElemBytes);

  const size_t task_init = task_begin + static_cast<size_t>(blockIdx.x);
  const size_t task_stride = static_cast<size_t>(gridDim.x);

  for (size_t task_idx = task_init; task_idx < task_end; task_idx += task_stride) {
    const ChunkTask task = tasks[task_idx];
    SYMM_DEVICE_ASSERT(task.nbytes > 0 && task.nbytes <= kMaxTmaChunkBytes, "Invalid ChunkTask nbytes=%u", task.nbytes);
    SYMM_DEVICE_ASSERT(
        task.dst_lsa_rank < kMaxLsaRanks && slot_peer_addrs.addr[task.dst_lsa_rank] != 0, "Invalid dst_lsa_rank=%u", static_cast<unsigned>(task.dst_lsa_rank));

    void* dst_raw = reinterpret_cast<void*>(slot_peer_addrs.addr[task.dst_lsa_rank] + task.dst_byte_offset());

    if ((task.flags & kChunkTaskFlagZeroFill) != 0u) {
      SYMM_DEVICE_ASSERT(
          ((reinterpret_cast<uintptr_t>(dst_raw) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u,
          "Zero-fill ChunkTask requires 16-byte alignment on dst and nbytes");
      auto* dst_u4 = static_cast<uint4*>(dst_raw);
      const uint32_t num_u4 = task.nbytes >> 4;
      for (uint32_t idx = threadIdx.x; idx < num_u4; idx += static_cast<uint32_t>(kBlockThreads)) {
        dst_u4[idx] = uint4{0u, 0u, 0u, 0u};
      }
      continue;
    }

    if (task.group_idx == kLseGroupIdx) {
      SYMM_DEVICE_ASSERT(input_lse_ptr != nullptr, "Null input_lse_ptr for LSE ChunkTask");
      const void* src_raw = static_cast<const uint8_t*>(input_lse_ptr) + task.src_byte_offset();
      const bool is_16b_aligned = ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_raw) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u;
      if (is_16b_aligned) {
        const auto* src_u4 = static_cast<const uint4*>(src_raw);
        auto* dst_u4 = static_cast<uint4*>(dst_raw);
        const uint32_t num_u4 = task.nbytes >> 4;
        for (uint32_t idx = threadIdx.x; idx < num_u4; idx += static_cast<uint32_t>(kBlockThreads)) {
          dst_u4[idx] = ld_global_cs_u4(&src_u4[idx]);
        }
      } else {
        SYMM_DEVICE_ASSERT(
            (task.nbytes & 0x3u) == 0u && ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_raw)) & 0x3u) == 0u,
            "Unaligned LSE ChunkTask requires 4-byte alignment");
        const auto* src_u32 = static_cast<const uint32_t*>(src_raw);
        auto* dst_u32 = static_cast<uint32_t*>(dst_raw);
        const uint32_t num_words = task.nbytes >> 2;
        for (uint32_t w = threadIdx.x; w < num_words; w += static_cast<uint32_t>(kBlockThreads)) {
          dst_u32[w] = src_u32[w];
        }
      }
    } else {
      SYMM_DEVICE_ASSERT(task.group_idx < kMaxDataGroups, "Invalid ChunkTask group_idx=%u", static_cast<unsigned>(task.group_idx));
      const auto* src_base = static_cast<const uint8_t*>(input_ptrs.ptr[task.group_idx]);
      SYMM_DEVICE_ASSERT(src_base != nullptr, "Null data input_ptr for group %u", static_cast<unsigned>(task.group_idx));
      const void* src_raw = src_base + task.src_byte_offset();

      SYMM_DEVICE_ASSERT(
          ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_raw) | static_cast<uintptr_t>(task.nbytes)) & 0xFu) == 0u,
          "Data ChunkTask requires 16-byte alignment on src, dst, and nbytes");
      const size_t num_elems = static_cast<size_t>(task.nbytes) / sizeof(CommT);
      SYMM_DEVICE_ASSERT(
          (num_elems % static_cast<size_t>(kVec)) == 0, "Data ChunkTask num_elems=%llu not divisible by kVec=%d", static_cast<unsigned long long>(num_elems), kVec);

      const auto* src_typed = static_cast<const SrcT*>(src_raw);
      auto* dst_typed = static_cast<CommT*>(dst_raw);
      const size_t num_vecs = num_elems / static_cast<size_t>(kVec);

      for (size_t v = static_cast<size_t>(threadIdx.x); v < num_vecs; v += static_cast<size_t>(kBlockThreads)) {
        const size_t elem_off = v * static_cast<size_t>(kVec);
        AlignedVec<SrcT, kVec> src_vec;
        AlignedVec<CommT, kVec> dst_vec;
        src_vec.load_cs(src_typed + elem_off);
        convert_aligned_vec<SrcT, CommT, kVec>(dst_vec, src_vec);
        dst_vec.store(dst_typed + elem_off);
      }
    }
  }
}

// Launched with gridDim.x >= 1 even when num_tasks == 0 so CTA 0 thread 0 unconditionally
// arrives at kernel_barrier_d_val at entry and executes cooperative macro-chunk notify or send_epilogue.
template <typename SrcT, typename CommT, int kBlockThreads = kReduceCastSendThreads, bool kMacroChunkNotify = false>
__global__ __launch_bounds__(kBlockThreads, 2) void reduce_cast_send_kernel(
    const ChunkTask* __restrict__ tasks,
    size_t num_tasks,
    const SendMacroChunkDesc* __restrict__ macro_chunks,
    size_t num_macro_chunks,
    const __grid_constant__ ReduceSendInputPtrs input_ptrs,
    const void* __restrict__ input_lse_ptr,
    const __grid_constant__ LsaPeerAddrs slot_peer_addrs,
    const __grid_constant__ LsaPeerAddrs peer_ws_addrs,
    const __grid_constant__ SendControlArgs ctrl) {
  kernel_barrier_arrive(ctrl.kernel_barrier_d_val);
  send_prologue_wait_release(ctrl);

  if (num_tasks > 0) {
    SYMM_DEVICE_ASSERT(tasks != nullptr, "tasks must not be null when num_tasks > 0");
    if constexpr (kMacroChunkNotify) {
      SYMM_DEVICE_ASSERT(macro_chunks != nullptr || num_macro_chunks == 0, "macro_chunks must not be null when num_macro_chunks > 0");
      SYMM_DEVICE_ASSERT(
          num_macro_chunks == 0 || (ctrl.macro_chunk_cta_count != nullptr && num_macro_chunks <= kMaxReduceMacroChunks),
          "Invalid macro_chunk_cta_count or num_macro_chunks=%llu",
          static_cast<unsigned long long>(num_macro_chunks));
      for (size_t mc_idx = 0; mc_idx < num_macro_chunks; ++mc_idx) {
        const SendMacroChunkDesc mc = macro_chunks[mc_idx];
        reduce_cast_process_task_range<SrcT, CommT, kBlockThreads>(
            tasks, static_cast<size_t>(mc.task_begin), static_cast<size_t>(mc.task_end), input_ptrs, input_lse_ptr, slot_peer_addrs);
        complete_macro_chunk_and_notify(peer_ws_addrs, &ctrl.macro_chunk_cta_count[mc_idx], ctrl.buf_idx, ctrl.slot_idx, mc.dst_lsa_rank, mc.dst_chunk_idx, ctrl.epoch);
      }
    } else {
      (void)macro_chunks;
      (void)num_macro_chunks;
      reduce_cast_process_task_range<SrcT, CommT, kBlockThreads>(tasks, 0, num_tasks, input_ptrs, input_lse_ptr, slot_peer_addrs);
    }
  }

  if constexpr (!kMacroChunkNotify) {
    send_epilogue(peer_ws_addrs, ctrl);
  } else {
    SYMM_DEVICE_ASSERT(ctrl.remote_wait_mask == 0u, "kMacroChunkNotify mode must not request send_epilogue Phase F wait");
  }
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
