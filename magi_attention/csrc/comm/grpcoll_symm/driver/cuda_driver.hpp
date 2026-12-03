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

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Dynamically resolved CUDA Driver entry points obtained via libcudart's
// cudaGetDriverEntryPointByVersion(..., 12000, cudaEnableDefault) so the extension
// carries zero -lcuda link-time dependency while accessing the CUDA 12+ _v2 ABI
// (required for CU_STREAM_MEM_OP_BARRIER).
struct CudaDriverApi {
  using CuStreamBatchMemOpFn = CUresult(CUDAAPI*)(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* param_array, unsigned int flags);
  using CuDeviceGetFn = CUresult(CUDAAPI*)(CUdevice* device, int ordinal);
  using CuDeviceGetAttributeFn = CUresult(CUDAAPI*)(int* pi, CUdevice_attribute attrib, CUdevice dev);

  CuStreamBatchMemOpFn cu_stream_batch_mem_op = nullptr;
  CuDeviceGetFn cu_device_get = nullptr;
  CuDeviceGetAttributeFn cu_device_get_attribute = nullptr;

  static const CudaDriverApi& instance();

 private:
  CudaDriverApi();
};

int get_cuda_device_attribute(int device_ordinal, CUdevice_attribute attrib);

bool can_use_64_bit_stream_mem_ops(int device_ordinal);

} // namespace magi_attn_comm::grpcoll_symm
