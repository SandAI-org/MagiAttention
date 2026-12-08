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

// SM90 PTX intrinsics for system-scope memory ordering, 1D bulk TMA transfers,
// shared-memory parity mbarriers, timers, and KernelBarrier arrival.
// Pure header layer: must not include ATen, pybind11, CUDA driver, or NCCL headers.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <grpcoll_symm/common/config.cuh>

namespace magi_attn_comm::grpcoll_symm {

#ifdef __CUDACC__

__device__ __forceinline__ void trap() {
  asm volatile("trap;");
}

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t ret = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ret));
  return ret;
}

__device__ __forceinline__ void nanosleep_u32(uint32_t ns) {
  asm volatile("nanosleep.u32 %0;" ::"r"(ns));
}

__device__ __forceinline__ uint32_t cast_smem_ptr_to_uint(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ bool elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t pred = 0;
  asm volatile(
      "{\n\t"
      ".reg .pred px;\n\t"
      "elect.sync _|px, %1;\n\t"
      "@px mov.s32 %0, 1;\n\t"
      "}"
      : "+r"(pred)
      : "r"(0xffffffffu));
  return pred != 0;
#else
  return (threadIdx.x % kWarpSize) == 0;
#endif
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 ret;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(ptr));
  return ret;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_volatile_global_u64(const uint64_t* ptr) {
  uint64_t ret = 0;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
  return ret;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t ret = 0;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
  return ret;
}

__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* addr, uint32_t val) {
  uint32_t ret = 0;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(ret) : "l"(addr), "r"(val) : "memory");
  return ret;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

template <typename T>
__device__ __forceinline__ T warp_bcast_lane0(T val) {
  return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#else
  trap();
#endif
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
  const uint32_t smem_addr = cast_smem_ptr_to_uint(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr), "r"(arrive_count) : "memory");
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_addr = cast_smem_ptr_to_uint(mbar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr), "r"(tx_bytes) : "memory");
#else
  (void)mbar;
  (void)tx_bytes;
  trap();
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_addr = cast_smem_ptr_to_uint(mbar);
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
      "@P1 bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}"
      :
      : "r"(smem_addr), "r"(parity), "r"(0x989680u)
      : "memory");
#else
  (void)mbar;
  (void)parity;
  trap();
#endif
}

__device__ __forceinline__ void mbarrier_inval(uint64_t* mbar) {
  const uint32_t smem_addr = cast_smem_ptr_to_uint(mbar);
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(smem_addr) : "memory");
}

__device__ __forceinline__ void cp_async_bulk_g2s(void* smem_dst, const void* gmem_src, uint32_t nbytes, uint64_t* mbar) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_dst_addr = cast_smem_ptr_to_uint(smem_dst);
  const uint32_t smem_mbar_addr = cast_smem_ptr_to_uint(mbar);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :
               : "r"(smem_dst_addr), "l"(gmem_src), "r"(nbytes), "r"(smem_mbar_addr)
               : "memory");
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)nbytes;
  (void)mbar;
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_g2s_evict_first(void* smem_dst, const void* gmem_src, uint32_t nbytes, uint64_t* mbar) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_dst_addr = cast_smem_ptr_to_uint(smem_dst);
  const uint32_t smem_mbar_addr = cast_smem_ptr_to_uint(mbar);
  uint64_t cache_policy = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cache_policy));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :
               : "r"(smem_dst_addr), "l"(gmem_src), "r"(nbytes), "r"(smem_mbar_addr), "l"(cache_policy)
               : "memory");
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)nbytes;
  (void)mbar;
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_s2g(void* gmem_dst, const void* smem_src, uint32_t nbytes) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_src_addr = cast_smem_ptr_to_uint(smem_src);
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" : : "l"(gmem_dst), "r"(smem_src_addr), "r"(nbytes) : "memory");
#else
  (void)gmem_dst;
  (void)smem_src;
  (void)nbytes;
  trap();
#endif
}

__device__ __forceinline__ void cp_reduce_async_bulk_add_f32(float* gmem_dst, const void* smem_src, uint32_t nbytes) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_src_addr = cast_smem_ptr_to_uint(smem_src);
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" : : "l"(gmem_dst), "r"(smem_src_addr), "r"(nbytes) : "memory");
#else
  (void)gmem_dst;
  (void)smem_src;
  (void)nbytes;
  trap();
#endif
}

__device__ __forceinline__ void cp_reduce_async_bulk_add_bf16(__nv_bfloat16* gmem_dst, const void* smem_src, uint32_t nbytes) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_src_addr = cast_smem_ptr_to_uint(smem_src);
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" : : "l"(gmem_dst), "r"(smem_src_addr), "r"(nbytes) : "memory");
#else
  (void)gmem_dst;
  (void)smem_src;
  (void)nbytes;
  trap();
#endif
}

__device__ __forceinline__ void cp_reduce_async_bulk_add_f16(__half* gmem_dst, const void* smem_src, uint32_t nbytes) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  const uint32_t smem_src_addr = cast_smem_ptr_to_uint(smem_src);
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%1], %2;" : : "l"(gmem_dst), "r"(smem_src_addr), "r"(nbytes) : "memory");
#else
  (void)gmem_dst;
  (void)smem_src;
  (void)nbytes;
  trap();
#endif
}

template <typename OutT>
__device__ __forceinline__ void cp_reduce_async_bulk_add_typed(OutT* gmem_dst, const void* smem_src, uint32_t nbytes) {
  if constexpr (std::is_same_v<OutT, float>) {
    cp_reduce_async_bulk_add_f32(gmem_dst, smem_src, nbytes);
  } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    cp_reduce_async_bulk_add_bf16(gmem_dst, smem_src, nbytes);
  } else if constexpr (std::is_same_v<OutT, __half>) {
    cp_reduce_async_bulk_add_f16(gmem_dst, smem_src, nbytes);
  } else {
    static_assert(sizeof(OutT) == 0, "cp_reduce_async_bulk_add_typed supports only float, __nv_bfloat16, and __half");
  }
}

__device__ __forceinline__ uint4 multimem_ld_reduce_add_bf16x8(const void* mc_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 ret;
  const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(mc_addr));
  asm volatile("multimem.ld_reduce.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];" : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(gaddr) : "memory");
  return ret;
#else
  (void)mc_addr;
  trap();
  return uint4{0u, 0u, 0u, 0u};
#endif
}

__device__ __forceinline__ uint4 multimem_ld_reduce_add_f16x8(const void* mc_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 ret;
  const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(mc_addr));
  asm volatile("multimem.ld_reduce.global.add.acc::f32.v4.f16x2 {%0, %1, %2, %3}, [%4];" : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(gaddr) : "memory");
  return ret;
#else
  (void)mc_addr;
  trap();
  return uint4{0u, 0u, 0u, 0u};
#endif
}

__device__ __forceinline__ float4 multimem_ld_reduce_add_f32x4(const void* mc_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float4 ret;
  const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(mc_addr));
  asm volatile("multimem.ld_reduce.global.add.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w) : "l"(gaddr) : "memory");
  return ret;
#else
  (void)mc_addr;
  trap();
  return float4{0.0f, 0.0f, 0.0f, 0.0f};
#endif
}

__device__ __forceinline__ void multimem_ld_reduce_add_f64x2(const void* mc_addr, double& d0, double& d1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint64_t gaddr0 = static_cast<uint64_t>(__cvta_generic_to_global(mc_addr));
  const uint64_t gaddr1 = gaddr0 + sizeof(double);
  asm volatile("multimem.ld_reduce.global.add.f64 %0, [%1];" : "=d"(d0) : "l"(gaddr0) : "memory");
  asm volatile("multimem.ld_reduce.global.add.f64 %0, [%1];" : "=d"(d1) : "l"(gaddr1) : "memory");
#else
  (void)mc_addr;
  d0 = 0.0;
  d1 = 0.0;
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_commit_group() {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#else
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_wait_group_0() {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#else
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_wait_group_read_0() {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#else
  trap();
#endif
}

__device__ __forceinline__ void cp_async_bulk_wait_group_read_1() {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
#else
  trap();
#endif
}

// Mirrors magi_attn_ext::KernelBarrierView::arrive() without pulling torch/ATen headers into L0.
__device__ __forceinline__ void kernel_barrier_arrive(int* d_val) {
  if (d_val != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    __threadfence();
    atomicAdd(d_val, 1);
  }
}

#endif // __CUDACC__

} // namespace magi_attn_comm::grpcoll_symm
