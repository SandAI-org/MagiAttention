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

#include <cstddef>
#include <cstdint>
#include <utility>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Dynamically resolved CUDA Driver entry points obtained via libcudart's
// cudaGetDriverEntryPointByVersion(..., 12000/12040, cudaEnableDefault) so the extension
// carries zero -lcuda link-time dependency while accessing the CUDA 12.4+ ABI
// (required for CU_STREAM_MEM_OP_BARRIER and CUlibrary kernel enumeration / cuLaunchKernelEx).
struct CudaDriverApi {
  using CuStreamBatchMemOpFn = CUresult(CUDAAPI*)(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* param_array, unsigned int flags);
  using CuDeviceGetFn = CUresult(CUDAAPI*)(CUdevice* device, int ordinal);
  using CuDeviceGetAttributeFn = CUresult(CUDAAPI*)(int* pi, CUdevice_attribute attrib, CUdevice dev);
  using CuLibraryLoadFromFileFn = CUresult(CUDAAPI*)(
      CUlibrary* library,
      const char* file_name,
      CUjit_option* jit_options,
      void** jit_options_values,
      unsigned int num_jit_options,
      CUlibraryOption* library_options,
      void** library_option_values,
      unsigned int num_library_options);
  using CuLibraryUnloadFn = CUresult(CUDAAPI*)(CUlibrary library);
  using CuLibraryGetKernelCountFn = CUresult(CUDAAPI*)(unsigned int* count, CUlibrary lib);
  using CuLibraryEnumerateKernelsFn = CUresult(CUDAAPI*)(CUkernel* kernels, unsigned int num_kernels, CUlibrary lib);
  using CuKernelGetFunctionFn = CUresult(CUDAAPI*)(CUfunction* p_func, CUkernel kernel);
  using CuFuncSetAttributeFn = CUresult(CUDAAPI*)(CUfunction hfunc, CUfunction_attribute attrib, int value);
  using CuLaunchKernelExFn = CUresult(CUDAAPI*)(const CUlaunchConfig* config, CUfunction f, void** kernel_params, void** extra);

  CuStreamBatchMemOpFn cu_stream_batch_mem_op = nullptr;
  CuDeviceGetFn cu_device_get = nullptr;
  CuDeviceGetAttributeFn cu_device_get_attribute = nullptr;
  CuLibraryLoadFromFileFn cu_library_load_from_file = nullptr;
  CuLibraryUnloadFn cu_library_unload = nullptr;
  CuLibraryGetKernelCountFn cu_library_get_kernel_count = nullptr;
  CuLibraryEnumerateKernelsFn cu_library_enumerate_kernels = nullptr;
  CuKernelGetFunctionFn cu_kernel_get_function = nullptr;
  CuFuncSetAttributeFn cu_func_set_attribute = nullptr;
  CuLaunchKernelExFn cu_launch_kernel_ex = nullptr;

  static const CudaDriverApi& instance();

 private:
  CudaDriverApi();
};

int get_cuda_device_attribute(int device_ordinal, CUdevice_attribute attrib);

std::pair<int, int> get_cuda_compute_capability(int device_ordinal);

bool can_use_64_bit_stream_mem_ops(int device_ordinal);

// Returns the cached hardware SM count (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) for device_ordinal.
int get_device_sm_count(int device_ordinal);

// Enqueues a batch of device-to-device copies on an explicit non-NULL CUDA stream via
// cudaMemcpyBatchAsync with cudaMemcpySrcAccessOrderStream and cudaMemcpyFlagPreferOverlapWithCompute.
// Rejects the legacy NULL stream (nullptr / cudaStreamLegacy) unconditionally.
void copy_engine_push(cudaStream_t stream, void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count);

// Enqueues up to kMaxLsaRanks local CU_STREAM_MEM_OP_WAIT_VALUE_64 (CU_STREAM_WAIT_VALUE_GEQ)
// operations followed by a trailing CU_STREAM_MEM_OP_BARRIER (CU_STREAM_MEMORY_BARRIER_TYPE_SYS)
// in a single cuStreamBatchMemOp call. No-op when count == 0.
void stream_wait_value64_batch(CUstream stream, uint64_t* const* local_addrs, size_t count, uint64_t target);

// Enqueues a single CU_STREAM_MEM_OP_WRITE_VALUE_64 (CU_STREAM_WRITE_VALUE_DEFAULT) on stream.
void stream_write_value64(CUstream stream, uint64_t* local_addr, uint64_t value);

// Enqueues a leading CU_STREAM_MEM_OP_BARRIER (CU_STREAM_MEMORY_BARRIER_TYPE_SYS) followed by
// up to kMaxLsaRanks batched CU_STREAM_MEM_OP_WRITE_VALUE_64 operations to 8B-aligned local or
// LSA-mapped peer addresses in a single cuStreamBatchMemOp call. No-op when count == 0.
void stream_write_value64_batch(CUstream stream, uint64_t* const* addrs, size_t count, uint64_t value);

} // namespace magi_attn_comm::grpcoll_symm
