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

#include <torch/extension.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../bindings.hpp"
#include "context.hpp"

namespace py = pybind11;

namespace magi_attn_comm::grpcoll_symm {

namespace {

void check_slot_and_rank(int buf_idx, int slot_idx, int lsa_rank, int group_size) {
  SYMM_HOST_ASSERT(buf_idx >= 0 && buf_idx < kNumBuffers, "buf_idx out of range [0, kNumBuffers)");
  SYMM_HOST_ASSERT(slot_idx >= 0 && slot_idx < kMaxSlots, "slot_idx out of range [0, kMaxSlots)");
  SYMM_HOST_ASSERT(lsa_rank >= 0 && lsa_rank < group_size, "lsa_rank out of range [0, group_size)");
}

void check_buf_and_slot(int buf_idx, int slot_idx) {
  SYMM_HOST_ASSERT(buf_idx >= 0 && buf_idx < kNumBuffers, "buf_idx out of range [0, kNumBuffers)");
  SYMM_HOST_ASSERT(slot_idx >= 0 && slot_idx < kMaxSlots, "slot_idx out of range [0, kMaxSlots)");
}

} // namespace

void register_comm(pybind11::module_& m) {
  m.attr("kSymmWorkspaceBytes") = sizeof(SymmWorkspace);
  m.attr("kSymmWorkspaceCellBytes") = kSymmWorkspaceCellBytes;

  m.def(
      "read_cuda_device_max_connections",
      &read_cuda_device_max_connections,
      "Parse and validate CUDA_DEVICE_MAX_CONNECTIONS from the process environment (default 8).");

  py::class_<PooledCudaEvent, std::shared_ptr<PooledCudaEvent>>(m, "PooledCudaEvent")
      .def(
          "record", [](const PooledCudaEvent& ev, uintptr_t stream) { ev.record(reinterpret_cast<cudaStream_t>(stream)); }, py::arg("stream") = 0)
      .def(
          "wait", [](const PooledCudaEvent& ev, uintptr_t stream) { ev.wait(reinterpret_cast<cudaStream_t>(stream)); }, py::arg("stream") = 0)
      .def("synchronize", &PooledCudaEvent::synchronize)
      .def("query", &PooledCudaEvent::query)
      .def("release", &PooledCudaEvent::release)
      .def_property_readonly("valid", &PooledCudaEvent::valid)
      .def_property_readonly("is_recorded", &PooledCudaEvent::is_recorded)
      .def_property_readonly("device_id", &PooledCudaEvent::device_id);

  py::class_<SymmContext, std::shared_ptr<SymmContext>>(m, "SymmContext")
      .def(
          py::init<uintptr_t, int, int, std::vector<int>, int>(),
          py::arg("comm_ptr"),
          py::arg("group_rank"),
          py::arg("group_size"),
          py::arg("group_ranks"),
          py::arg("device_id") = -1)
      .def("close", &SymmContext::close)
      .def_property_readonly("is_closed", &SymmContext::is_closed)
      .def_property_readonly("device_id", &SymmContext::device_id)
      .def_property_readonly("group_rank", &SymmContext::group_rank)
      .def_property_readonly("group_size", &SymmContext::group_size)
      .def_property_readonly("group_ranks", &SymmContext::group_ranks)
      .def_property_readonly("comm_ptr", &SymmContext::comm_ptr)
      .def("workspace_size", [](const SymmContext&) -> size_t { return sizeof(SymmWorkspace); })
      .def("local_workspace_ptr", [](const SymmContext& ctx) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.local_workspace()); })
      .def(
          "peer_workspace_ptr",
          [](const SymmContext& ctx, int lsa_rank) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.peer_workspace(lsa_rank)); },
          py::arg("lsa_rank"))
      .def(
          "peer_workspace_addrs",
          [](const SymmContext& ctx) -> std::vector<uintptr_t> {
            std::vector<uintptr_t> out(static_cast<size_t>(ctx.group_size()));
            for (int r = 0; r < ctx.group_size(); ++r) {
              out[static_cast<size_t>(r)] = reinterpret_cast<uintptr_t>(ctx.peer_workspace(r));
            }
            return out;
          })
      .def(
          "local_data_ready_addr",
          [](const SymmContext& ctx, int buf_idx, int slot_idx, int src_rank) -> uintptr_t {
            check_slot_and_rank(buf_idx, slot_idx, src_rank, ctx.group_size());
            return reinterpret_cast<uintptr_t>(ctx.local_workspace()->data_ready_epoch_ptr(buf_idx, slot_idx, src_rank));
          },
          py::arg("buf_idx"),
          py::arg("slot_idx"),
          py::arg("src_rank"))
      .def(
          "peer_data_ready_addr",
          [](const SymmContext& ctx, int dst_rank, int buf_idx, int slot_idx, int src_rank) -> uintptr_t {
            check_slot_and_rank(buf_idx, slot_idx, dst_rank, ctx.group_size());
            SYMM_HOST_ASSERT(src_rank >= 0 && src_rank < ctx.group_size(), "src_rank out of range");
            return reinterpret_cast<uintptr_t>(SymmWorkspace::data_ready_epoch_ptr(ctx.peer_workspace(dst_rank), buf_idx, slot_idx, src_rank));
          },
          py::arg("dst_rank"),
          py::arg("buf_idx"),
          py::arg("slot_idx"),
          py::arg("src_rank"))
      .def(
          "local_released_from_addr",
          [](const SymmContext& ctx, int buf_idx, int slot_idx, int dst_rank) -> uintptr_t {
            check_slot_and_rank(buf_idx, slot_idx, dst_rank, ctx.group_size());
            return reinterpret_cast<uintptr_t>(ctx.local_workspace()->released_from_ptr(buf_idx, slot_idx, dst_rank));
          },
          py::arg("buf_idx"),
          py::arg("slot_idx"),
          py::arg("dst_rank"))
      .def(
          "peer_released_from_addr",
          [](const SymmContext& ctx, int peer_rank, int buf_idx, int slot_idx, int releaser_rank) -> uintptr_t {
            check_slot_and_rank(buf_idx, slot_idx, peer_rank, ctx.group_size());
            SYMM_HOST_ASSERT(releaser_rank >= 0 && releaser_rank < ctx.group_size(), "releaser_rank out of range");
            return reinterpret_cast<uintptr_t>(SymmWorkspace::released_from_ptr(ctx.peer_workspace(peer_rank), buf_idx, slot_idx, releaser_rank));
          },
          py::arg("peer_rank"),
          py::arg("buf_idx"),
          py::arg("slot_idx"),
          py::arg("releaser_rank"))
      .def(
          "local_epoch_staging_addr",
          [](const SymmContext& ctx, int buf_idx, int slot_idx) -> uintptr_t {
            check_buf_and_slot(buf_idx, slot_idx);
            return reinterpret_cast<uintptr_t>(ctx.local_workspace()->epoch_staging_ptr(buf_idx, slot_idx));
          },
          py::arg("buf_idx"),
          py::arg("slot_idx"))
      .def(
          "local_release_staging_addr",
          [](const SymmContext& ctx, int buf_idx, int slot_idx) -> uintptr_t {
            check_buf_and_slot(buf_idx, slot_idx);
            return reinterpret_cast<uintptr_t>(ctx.local_workspace()->release_staging_ptr(buf_idx, slot_idx));
          },
          py::arg("buf_idx"),
          py::arg("slot_idx"))
      .def(
          "local_cta_done_counter_addr",
          [](const SymmContext& ctx, int buf_idx) -> uintptr_t {
            SYMM_HOST_ASSERT(buf_idx >= 0 && buf_idx < kNumBuffers, "buf_idx out of range [0, kNumBuffers)");
            return reinterpret_cast<uintptr_t>(ctx.local_workspace()->cta_done_counter_ptr(buf_idx));
          },
          py::arg("buf_idx"))
      .def("ensure_data_window", &SymmContext::ensure_data_window, py::arg("buf_idx"), py::arg("min_bytes"))
      .def("has_data_window", &SymmContext::has_data_window, py::arg("buf_idx"))
      .def("data_window_size", &SymmContext::data_window_size, py::arg("buf_idx"))
      .def(
          "local_data_ptr",
          [](const SymmContext& ctx, int buf_idx) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.local_data_ptr(buf_idx)); },
          py::arg("buf_idx"))
      .def(
          "peer_data_ptr",
          [](const SymmContext& ctx, int buf_idx, int lsa_rank) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.peer_data_ptr(buf_idx, lsa_rank)); },
          py::arg("buf_idx"),
          py::arg("lsa_rank"))
      .def(
          "peer_data_addrs",
          [](const SymmContext& ctx, int buf_idx) -> std::vector<uintptr_t> {
            std::vector<uintptr_t> out(static_cast<size_t>(ctx.group_size()));
            for (int r = 0; r < ctx.group_size(); ++r) {
              out[static_cast<size_t>(r)] = reinterpret_cast<uintptr_t>(ctx.peer_data_ptr(buf_idx, r));
            }
            return out;
          },
          py::arg("buf_idx"))
      .def(
          "data_window_tensor",
          [](const SymmContext& ctx, int buf_idx) -> torch::Tensor {
            void* ptr = ctx.local_data_ptr(buf_idx);
            const size_t nbytes = ctx.data_window_size(buf_idx);
            const auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, ctx.device_id());
            return torch::from_blob(ptr, {static_cast<int64_t>(nbytes / sizeof(int64_t))}, options);
          },
          py::arg("buf_idx"),
          "Return a non-owning 1D int64 CUDA tensor view over the local symmetric data window.")
      .def(
          "workspace_tensor",
          [](const SymmContext& ctx) -> torch::Tensor {
            void* ptr = ctx.local_workspace();
            const auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, ctx.device_id());
            return torch::from_blob(ptr, {static_cast<int64_t>(sizeof(SymmWorkspace) / sizeof(int64_t))}, options);
          },
          "Return a non-owning 1D int64 CUDA tensor view over the local SymmWorkspace.")
      .def("deregister_data_window", &SymmContext::deregister_data_window, py::arg("buf_idx"))
      .def("retired_epoch", &SymmContext::retired_epoch, py::arg("buf_idx"))
      .def("retired_num_slots", &SymmContext::retired_num_slots, py::arg("buf_idx"))
      .def("is_buffer_attached", &SymmContext::is_buffer_attached, py::arg("buf_idx"))
      .def("active_slot_leases", &SymmContext::active_slot_leases, py::arg("buf_idx"))
      .def(
          "comm_stream_ptr",
          [](const SymmContext& ctx, int buf_idx) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.comm_stream(buf_idx).stream()); },
          py::arg("buf_idx"))
      .def("reduce_stream_ptr", [](const SymmContext& ctx) -> uintptr_t { return reinterpret_cast<uintptr_t>(ctx.reduce_stream().stream()); })
      .def("active_symm_streams", [](const SymmContext& ctx) -> int { return ctx.stream_pool().active_symm_streams(); })
      .def("bound_group_ranks", [](const SymmContext& ctx) -> std::vector<int> { return ctx.stream_pool().bound_group_ranks(); })
      .def("acquire_event", [](const SymmContext& ctx) -> std::shared_ptr<PooledCudaEvent> { return std::make_shared<PooledCudaEvent>(ctx.acquire_event()); })
      .def("event_pool_free_count", [](const SymmContext& ctx) -> size_t { return ctx.event_pool().free_count(); });
}

} // namespace magi_attn_comm::grpcoll_symm
