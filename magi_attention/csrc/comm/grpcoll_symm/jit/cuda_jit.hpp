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

// Lightweight, self-contained C++ cubin JIT runtime for grpcoll_symm:
// - Compiles specialized per-variant kernel.cubin via nvcc --cubin (non-RDC, IEEE-754).
// - Hashes source + transitive <grpcoll_symm/...> header contents + nvcc version + flags.
// - Publishes entries atomically via temp-dir + fsync + directory rename (NFS/Lustre safe).
// - Loads and launches via dynamically resolved CUDA 12+ Driver API (zero -lcuda link dep).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <grpcoll_symm/common/exception.cuh>

namespace magi_attn_comm::grpcoll_symm {

class JitKernel {
 public:
  JitKernel(CUlibrary library, CUfunction function, std::string cache_dir) noexcept;
  ~JitKernel() noexcept;

  JitKernel(const JitKernel&) = delete;
  JitKernel& operator=(const JitKernel&) = delete;
  JitKernel(JitKernel&&) = delete;
  JitKernel& operator=(JitKernel&&) = delete;

  template <typename... Args>
  void launch(cudaStream_t stream, uint32_t grid_x, uint32_t block_x, size_t dynamic_smem_bytes, const Args&... args) const {
    if constexpr (sizeof...(Args) == 0) {
      launch_raw(stream, grid_x, block_x, dynamic_smem_bytes, nullptr);
    } else {
      void* arg_ptrs[sizeof...(Args)] = {const_cast<void*>(static_cast<const void*>(&args))...};
      launch_raw(stream, grid_x, block_x, dynamic_smem_bytes, arg_ptrs);
    }
  }

  const std::string& cache_dir() const noexcept {
    return cache_dir_;
  }

 private:
  void launch_raw(cudaStream_t stream, uint32_t grid_x, uint32_t block_x, size_t dynamic_smem_bytes, void** kernel_params) const;

  CUlibrary library_ = nullptr;
  CUfunction function_ = nullptr;
  mutable std::atomic<int> max_configured_smem_{48 * 1024};
  mutable std::mutex smem_mu_;
  std::string cache_dir_;
};

class JitRuntime {
 public:
  static JitRuntime& instance();

  std::shared_ptr<JitKernel> get_or_compile(const std::string& cache_key, const std::string& tag, const std::string& source);

  // Override include and/or cache root paths (passing std::nullopt restores auto-detected / env defaults)
  // and flush the in-memory kernel cache.
  void configure(std::optional<std::string> include_dir, std::optional<std::string> cache_dir);

  // Flush the in-memory kernel cache and refresh fast-path flags from the environment.
  void clear_cache();

  // Return the active primary writable disk cache root path.
  std::string primary_cache_dir() const;

 private:
  struct ToolkitInfo {
    std::filesystem::path cuda_home;
    std::filesystem::path nvcc;
    std::optional<std::filesystem::path> cuobjdump;
    std::string nvcc_version_str;
    int nvcc_major = 0;
    int nvcc_minor = 0;
  };

  JitRuntime();

  void refresh_fast_flags_locked();
  const ToolkitInfo& ensure_toolkit() const;
  std::filesystem::path resolve_include_dir() const;
  std::vector<std::filesystem::path> resolve_cache_dirs() const;

  mutable std::shared_mutex cache_mu_;
  std::unordered_map<std::string, std::shared_ptr<JitKernel>> mem_cache_;
  std::optional<std::filesystem::path> include_dir_override_;
  std::optional<std::vector<std::filesystem::path>> cache_dirs_override_;
  bool bypass_mem_cache_ = false;

  mutable std::mutex toolkit_mu_;
  mutable std::optional<ToolkitInfo> toolkit_;
};

} // namespace magi_attn_comm::grpcoll_symm
