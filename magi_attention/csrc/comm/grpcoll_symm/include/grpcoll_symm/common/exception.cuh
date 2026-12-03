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

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

#include <grpcoll_symm/common/config.cuh>

namespace magi_attn_comm::grpcoll_symm {

// Inherits std::runtime_error so pybind11 translates failures directly to Python RuntimeError.
class SymmException : public std::runtime_error {
 public:
  explicit SymmException(const char* name, const char* file, const int line, const std::string& error)
      : std::runtime_error(std::string("Failed: ") + name + " error at " + file + ":" + std::to_string(line) + " - " + error) {}
};

namespace detail {

[[noreturn]] inline void throw_host_assert(const char* file, const int line, const char* cond_str) {
  throw SymmException("Assertion", file, line, std::string("condition: ") + cond_str);
}

[[noreturn]] inline void throw_host_assert(const char* file, const int line, const char* cond_str, const std::string& msg) {
  throw SymmException("Assertion", file, line, std::string("condition: ") + cond_str + ", message: " + msg);
}

#if defined(__CUDACC__) || __has_include(<cuda_runtime_api.h>)
// Resolves cuGetErrorName / cuGetErrorString dynamically via libcudart so no -lcuda link dependency is needed.
template <typename CUresultT>
inline std::string format_cuda_driver_error(CUresultT err) {
  using GetErrorFn = CUresultT (*)(CUresultT, const char**);
  const char* name = "UNKNOWN";
  const char* info = "UNKNOWN";
  void* name_fn = nullptr;
  void* info_fn = nullptr;
  if (cudaGetDriverEntryPointByVersion("cuGetErrorName", &name_fn, 12000, cudaEnableDefault) == cudaSuccess && name_fn != nullptr) {
    reinterpret_cast<GetErrorFn>(name_fn)(err, &name);
  }
  if (cudaGetDriverEntryPointByVersion("cuGetErrorString", &info_fn, 12000, cudaEnableDefault) == cudaSuccess && info_fn != nullptr) {
    reinterpret_cast<GetErrorFn>(info_fn)(err, &info);
  }
  std::ostringstream oss;
  oss << static_cast<int>(err) << " (" << (name != nullptr ? name : "UNKNOWN") << ": " << (info != nullptr ? info : "UNKNOWN") << ")";
  return oss.str();
}
#endif

#ifdef __CUDACC__
__device__ __forceinline__ void device_assert_fail(const char* file, const int line, const char* cond_str) {
  printf("Assertion failed: %s:%d, condition: %s\n", file, line, cond_str);
  asm volatile("trap;");
}

__device__ __forceinline__ void device_assert_fail(const char* file, const int line, const char* cond_str, const char* msg) {
  printf("Assertion failed: %s:%d, condition: %s, message: %s\n", file, line, cond_str, msg);
  asm volatile("trap;");
}

template <typename Arg0, typename... Args>
__device__ __forceinline__ void device_assert_fail(const char* file, const int line, const char* cond_str, const char* fmt, Arg0 arg0, Args... args) {
  printf("Assertion failed: %s:%d, condition: %s, message: ", file, line, cond_str);
  printf(fmt, arg0, args...);
  printf("\n");
  asm volatile("trap;");
}
#endif

} // namespace detail

} // namespace magi_attn_comm::grpcoll_symm

#ifndef SYMM_STATIC_ASSERT
#define SYMM_STATIC_ASSERT(...) static_assert(__VA_ARGS__)
#endif

#ifndef SYMM_HOST_ASSERT
#define SYMM_HOST_ASSERT(cond, ...)                                                                        \
  do {                                                                                                     \
    if (!(cond)) {                                                                                         \
      ::magi_attn_comm::grpcoll_symm::detail::throw_host_assert(__FILE__, __LINE__, #cond, ##__VA_ARGS__); \
    }                                                                                                      \
  } while (0)
#endif

#ifndef SYMM_DEVICE_ASSERT
#ifdef __CUDACC__
#define SYMM_DEVICE_ASSERT(cond, ...)                                                                       \
  do {                                                                                                      \
    if (!(cond)) {                                                                                          \
      ::magi_attn_comm::grpcoll_symm::detail::device_assert_fail(__FILE__, __LINE__, #cond, ##__VA_ARGS__); \
    }                                                                                                       \
  } while (0)
#else
#define SYMM_DEVICE_ASSERT(cond, ...) \
  do {                                \
    (void)(cond);                     \
  } while (0)
#endif
#endif

#ifndef CUDA_RUNTIME_CHECK
#define CUDA_RUNTIME_CHECK(cmd)                                                                                                                           \
  do {                                                                                                                                                    \
    const cudaError_t __symm_cuda_err = (cmd);                                                                                                            \
    if (__symm_cuda_err != cudaSuccess) {                                                                                                                 \
      (void)cudaGetLastError();                                                                                                                           \
      std::ostringstream __symm_oss;                                                                                                                      \
      __symm_oss << static_cast<int>(__symm_cuda_err) << " (" << cudaGetErrorName(__symm_cuda_err) << ": " << cudaGetErrorString(__symm_cuda_err) << ")"; \
      throw ::magi_attn_comm::grpcoll_symm::SymmException("CUDA runtime", __FILE__, __LINE__, __symm_oss.str());                                          \
    }                                                                                                                                                     \
  } while (0)
#endif

#ifndef CUDA_DRIVER_CHECK
#define CUDA_DRIVER_CHECK(cmd)                                                                                                  \
  do {                                                                                                                          \
    const auto __symm_drv_err = (cmd);                                                                                          \
    if (__symm_drv_err != CUDA_SUCCESS) {                                                                                       \
      throw ::magi_attn_comm::grpcoll_symm::SymmException(                                                                      \
          "CUDA driver", __FILE__, __LINE__, ::magi_attn_comm::grpcoll_symm::detail::format_cuda_driver_error(__symm_drv_err)); \
    }                                                                                                                           \
  } while (0)
#endif

// Expanded only in translation units that include <nccl.h>.
#ifndef NCCL_CHECK
#define NCCL_CHECK(cmd)                                                                                                      \
  do {                                                                                                                       \
    const auto __symm_nccl_err = (cmd);                                                                                      \
    if (__symm_nccl_err != ncclSuccess) {                                                                                    \
      const char* __symm_nccl_str = ncclGetErrorString(__symm_nccl_err);                                                     \
      const char* __symm_nccl_last = ncclGetLastError(nullptr);                                                              \
      std::ostringstream __symm_oss;                                                                                         \
      __symm_oss << static_cast<int>(__symm_nccl_err) << " (" << (__symm_nccl_str != nullptr ? __symm_nccl_str : "unknown"); \
      if (__symm_nccl_last != nullptr && __symm_nccl_last[0] != '\0') {                                                      \
        __symm_oss << ": " << __symm_nccl_last;                                                                              \
      }                                                                                                                      \
      __symm_oss << ")";                                                                                                     \
      throw ::magi_attn_comm::grpcoll_symm::SymmException("NCCL", __FILE__, __LINE__, __symm_oss.str());                     \
    }                                                                                                                        \
  } while (0)
#endif
