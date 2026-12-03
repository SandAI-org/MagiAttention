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

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <grpcoll_symm/common/exception.cuh>

#include "../bindings.hpp"
#include "api.hpp"
#include "cuda_driver.hpp"

namespace py = pybind11;

namespace magi_attn_comm::grpcoll_symm {

void register_driver(pybind11::module_& m) {
  m.def(
      "can_use_64_bit_stream_mem_ops",
      &can_use_64_bit_stream_mem_ops,
      py::arg("device_id"),
      "Return True if the specified CUDA device supports 64-bit stream memory operations.");

  m.def(
      "get_cuda_device_attribute",
      [](int device_id, int attr) -> int { return get_cuda_device_attribute(device_id, static_cast<CUdevice_attribute>(attr)); },
      py::arg("device_id"),
      py::arg("attr"),
      "Query a CUDA driver CUdevice_attribute integer value via dynamically resolved driver entry points.");

  m.def(
      "copy_engine_push",
      [](uintptr_t stream, const std::vector<uintptr_t>& dsts, const std::vector<uintptr_t>& srcs, const std::vector<size_t>& sizes) {
        SYMM_HOST_ASSERT(dsts.size() == srcs.size() && srcs.size() == sizes.size(), "copy_engine_push requires dsts, srcs, and sizes to have equal length");
        std::vector<void*> dst_ptrs(dsts.size());
        std::vector<const void*> src_ptrs(srcs.size());
        for (size_t i = 0; i < dsts.size(); ++i) {
          dst_ptrs[i] = reinterpret_cast<void*>(dsts[i]);
          src_ptrs[i] = reinterpret_cast<const void*>(srcs[i]);
        }
        copy_engine_push(reinterpret_cast<cudaStream_t>(stream), dst_ptrs, src_ptrs, sizes);
      },
      py::arg("stream"),
      py::arg("dsts"),
      py::arg("srcs"),
      py::arg("sizes"),
      "Enqueue batched D2D Copy Engine transfers via cudaMemcpyBatchAsync on a non-NULL CUDA stream.");

  m.def(
      "release_signal_push",
      [](uintptr_t stream, uintptr_t local_release_staging, const std::vector<uintptr_t>& peer_released_cells) {
        std::vector<void*> peer_ptrs(peer_released_cells.size());
        for (size_t i = 0; i < peer_released_cells.size(); ++i) {
          peer_ptrs[i] = reinterpret_cast<void*>(peer_released_cells[i]);
        }
        release_signal_push(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<const uint64_t*>(local_release_staging), peer_ptrs);
      },
      py::arg("stream"),
      py::arg("local_release_staging"),
      py::arg("peer_released_cells"),
      "Push 8-byte release epoch from local_release_staging to peer cells via cudaMemcpyAsync (NULL-stream safe).");

  m.def(
      "stream_wait_value64_batch",
      [](uintptr_t stream, const std::vector<uintptr_t>& local_addrs, uint64_t target) {
        std::vector<uint64_t*> addr_ptrs(local_addrs.size());
        for (size_t i = 0; i < local_addrs.size(); ++i) {
          addr_ptrs[i] = reinterpret_cast<uint64_t*>(local_addrs[i]);
        }
        stream_wait_value64_batch(reinterpret_cast<CUstream>(stream), addr_ptrs, target);
      },
      py::arg("stream"),
      py::arg("local_addrs"),
      py::arg("target"),
      "Enqueue chunked WAIT_VALUE_64(GEQ) operations with a trailing CU_STREAM_MEM_OP_BARRIER(SYS).");

  m.def(
      "stream_write_value64",
      [](uintptr_t stream, uintptr_t local_addr, uint64_t value) {
        stream_write_value64(reinterpret_cast<CUstream>(stream), reinterpret_cast<uint64_t*>(local_addr), value);
      },
      py::arg("stream"),
      py::arg("local_addr"),
      py::arg("value"),
      "Enqueue a single WRITE_VALUE_64(DEFAULT) operation on the given CUDA stream.");
}

} // namespace magi_attn_comm::grpcoll_symm
