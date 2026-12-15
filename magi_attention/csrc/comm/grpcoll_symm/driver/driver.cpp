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

#include <array>
#include <atomic>
#include <cstring>
#include <string>

#include "api.hpp"
#include "cuda_driver.hpp"

namespace magi_attn_comm::grpcoll_symm {

namespace {

template <typename FnT>
FnT resolve_driver_entry_point(const char* base_symbol, unsigned int cuda_version = 12000) {
  void* fn_ptr = nullptr;
  cudaDriverEntryPointQueryResult query_status = cudaDriverEntryPointSymbolNotFound;
  CUDA_RUNTIME_CHECK(cudaGetDriverEntryPointByVersion(base_symbol, &fn_ptr, cuda_version, cudaEnableDefault, &query_status));
  SYMM_HOST_ASSERT(
      query_status == cudaDriverEntryPointSuccess && fn_ptr != nullptr,
      std::string("Failed to resolve CUDA driver entry point '") + base_symbol + "' at version " + std::to_string(cuda_version) +
          " (query_status=" + std::to_string(static_cast<int>(query_status)) + ")");
  return reinterpret_cast<FnT>(fn_ptr);
}

} // namespace

CudaDriverApi::CudaDriverApi() {
  int device_count = 0;
  CUDA_RUNTIME_CHECK(cudaGetDeviceCount(&device_count));
  SYMM_HOST_ASSERT(device_count > 0, "grpcoll_symm requires at least one visible CUDA device");

  cu_stream_batch_mem_op = resolve_driver_entry_point<CuStreamBatchMemOpFn>("cuStreamBatchMemOp", 12000);
  cu_device_get = resolve_driver_entry_point<CuDeviceGetFn>("cuDeviceGet", 12000);
  cu_device_get_attribute = resolve_driver_entry_point<CuDeviceGetAttributeFn>("cuDeviceGetAttribute", 12000);
  cu_library_load_from_file = resolve_driver_entry_point<CuLibraryLoadFromFileFn>("cuLibraryLoadFromFile", 12000);
  cu_library_unload = resolve_driver_entry_point<CuLibraryUnloadFn>("cuLibraryUnload", 12000);
  cu_library_get_kernel_count = resolve_driver_entry_point<CuLibraryGetKernelCountFn>("cuLibraryGetKernelCount", 12040);
  cu_library_enumerate_kernels = resolve_driver_entry_point<CuLibraryEnumerateKernelsFn>("cuLibraryEnumerateKernels", 12040);
  cu_kernel_get_function = resolve_driver_entry_point<CuKernelGetFunctionFn>("cuKernelGetFunction", 12000);
  cu_func_set_attribute = resolve_driver_entry_point<CuFuncSetAttributeFn>("cuFuncSetAttribute", 12000);
  cu_launch_kernel_ex = resolve_driver_entry_point<CuLaunchKernelExFn>("cuLaunchKernelEx", 12000);
}

const CudaDriverApi& CudaDriverApi::instance() {
  static const CudaDriverApi api;
  return api;
}

int get_cuda_device_attribute(int device_ordinal, CUdevice_attribute attrib) {
  const auto& api = CudaDriverApi::instance();
  CUdevice dev{};
  CUDA_DRIVER_CHECK(api.cu_device_get(&dev, device_ordinal));
  int value = 0;
  CUDA_DRIVER_CHECK(api.cu_device_get_attribute(&value, attrib, dev));
  return value;
}

std::pair<int, int> get_cuda_compute_capability(int device_ordinal) {
  const int major = get_cuda_device_attribute(device_ordinal, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  const int minor = get_cuda_device_attribute(device_ordinal, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
  return {major, minor};
}

bool can_use_64_bit_stream_mem_ops(int device_ordinal) {
  return get_cuda_device_attribute(device_ordinal, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS) == 1;
}

int get_device_sm_count(int device_ordinal) {
  constexpr size_t kMaxCachedDevices = 64;
  if (device_ordinal >= 0 && static_cast<size_t>(device_ordinal) < kMaxCachedDevices) {
    static std::array<std::atomic<int>, kMaxCachedDevices> cached_sm_counts{};
    const int cached = cached_sm_counts[static_cast<size_t>(device_ordinal)].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
    const int queried = get_cuda_device_attribute(device_ordinal, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    SYMM_HOST_ASSERT(queried >= 1, "Invalid multiprocessor count queried for CUDA device " + std::to_string(device_ordinal));
    cached_sm_counts[static_cast<size_t>(device_ordinal)].store(queried, std::memory_order_relaxed);
    return queried;
  }
  const int queried = get_cuda_device_attribute(device_ordinal, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
  SYMM_HOST_ASSERT(queried >= 1, "Invalid multiprocessor count queried for CUDA device " + std::to_string(device_ordinal));
  return queried;
}

void copy_engine_push(cudaStream_t stream, void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count) {
  // cudaMemcpyBatchAsync forbids the legacy NULL stream; enforce this unconditionally
  // even when count == 0 so callers never mask NULL-stream misuse at world_size == 1.
  SYMM_HOST_ASSERT(stream != nullptr && stream != cudaStreamLegacy, "copy_engine_push requires an explicit non-NULL CUDA stream (legacy NULL stream is forbidden)");
  if (count == 0) {
    return;
  }

  SYMM_HOST_ASSERT(dsts != nullptr && srcs != nullptr && sizes != nullptr, "copy_engine_push requires non-null dsts, srcs, and sizes arrays when count > 0");
  for (size_t i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(dsts[i] != nullptr && srcs[i] != nullptr && sizes[i] > 0, "copy_engine_push requires non-null pointers and positive copy byte counts");
  }

  cudaMemcpyAttributes attrs{};
  attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attrs.flags = cudaMemcpyFlagPreferOverlapWithCompute;
  size_t attr_idx = 0;
  CUDA_RUNTIME_CHECK(cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attrs, &attr_idx, 1, stream));
}

void stream_wait_value64_batch(CUstream stream, uint64_t* const* local_addrs, size_t count, uint64_t target) {
  if (count == 0) {
    return;
  }

  static_assert(kMaxLsaRanks + 1 < 256, "cuStreamBatchMemOp requires fewer than 256 operations per batch");
  SYMM_HOST_ASSERT(count <= static_cast<size_t>(kMaxLsaRanks), "stream_wait_value64_batch supports at most kMaxLsaRanks (" + std::to_string(kMaxLsaRanks) + ") waits");
  SYMM_HOST_ASSERT(local_addrs != nullptr, "stream_wait_value64_batch requires non-null local_addrs when count > 0");
  for (size_t i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(
        local_addrs[i] != nullptr && reinterpret_cast<uintptr_t>(local_addrs[i]) % alignof(uint64_t) == 0,
        "stream_wait_value64_batch requires every wait address to be non-null and 8-byte aligned");
  }

  const size_t total_ops = count + 1;
  CUstreamBatchMemOpParams params[kMaxLsaRanks + 1];
  std::memset(params, 0, sizeof(CUstreamBatchMemOpParams) * total_ops);
  for (size_t i = 0; i < count; ++i) {
    params[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
    params[i].waitValue.address = reinterpret_cast<CUdeviceptr>(local_addrs[i]);
    params[i].waitValue.value64 = static_cast<cuuint64_t>(target);
    params[i].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
  }
  params[count].memoryBarrier.operation = CU_STREAM_MEM_OP_BARRIER;
  params[count].memoryBarrier.flags = CU_STREAM_MEMORY_BARRIER_TYPE_SYS;
  CUDA_DRIVER_CHECK(CudaDriverApi::instance().cu_stream_batch_mem_op(stream, static_cast<unsigned int>(total_ops), params, 0));
}

void stream_write_value64(CUstream stream, uint64_t* local_addr, uint64_t value) {
  SYMM_HOST_ASSERT(
      local_addr != nullptr && reinterpret_cast<uintptr_t>(local_addr) % alignof(uint64_t) == 0, "stream_write_value64 requires a non-null 8-byte-aligned local_addr");

  CUstreamBatchMemOpParams param{};
  param.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
  param.writeValue.address = reinterpret_cast<CUdeviceptr>(local_addr);
  param.writeValue.value64 = static_cast<cuuint64_t>(value);
  param.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
  CUDA_DRIVER_CHECK(CudaDriverApi::instance().cu_stream_batch_mem_op(stream, 1, &param, 0));
}

void stream_write_value64_batch(CUstream stream, uint64_t* const* addrs, size_t count, uint64_t value) {
  if (count == 0) {
    return;
  }

  static_assert(kMaxLsaRanks + 1 < 256, "cuStreamBatchMemOp requires fewer than 256 operations per batch");
  SYMM_HOST_ASSERT(
      count <= static_cast<size_t>(kMaxLsaRanks), "stream_write_value64_batch supports at most kMaxLsaRanks (" + std::to_string(kMaxLsaRanks) + ") writes");
  SYMM_HOST_ASSERT(addrs != nullptr, "stream_write_value64_batch requires non-null addrs when count > 0");
  for (size_t i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(
        addrs[i] != nullptr && reinterpret_cast<uintptr_t>(addrs[i]) % alignof(uint64_t) == 0,
        "stream_write_value64_batch requires every target address to be non-null and 8-byte aligned");
  }

  const size_t total_ops = count + 1;
  CUstreamBatchMemOpParams params[kMaxLsaRanks + 1];
  std::memset(params, 0, sizeof(CUstreamBatchMemOpParams) * total_ops);
  params[0].memoryBarrier.operation = CU_STREAM_MEM_OP_BARRIER;
  params[0].memoryBarrier.flags = CU_STREAM_MEMORY_BARRIER_TYPE_SYS;
  for (size_t i = 0; i < count; ++i) {
    auto& wr = params[i + 1].writeValue;
    wr.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
    wr.address = reinterpret_cast<CUdeviceptr>(addrs[i]);
    wr.value64 = static_cast<cuuint64_t>(value);
    wr.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
  }
  CUDA_DRIVER_CHECK(CudaDriverApi::instance().cu_stream_batch_mem_op(stream, static_cast<unsigned int>(total_ops), params, 0));
}

} // namespace magi_attn_comm::grpcoll_symm
