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
#include <optional>
#include <vector>

#include <grpcoll_symm/common/config.cuh>

#include "buffers/symm_buffer.hpp"
#include "comm/context.hpp"
#include "plan/plan.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME magi_attn_comm_symm
#endif

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace magi_attn_comm::grpcoll_symm;

  m.doc() = "Symmetric-memory group-collective communication extension for MagiAttention";

  m.attr("kNumBuffers") = kNumBuffers;
  m.attr("kMaxSlots") = kMaxSlots;
  m.attr("kDataUnitBytes") = kDataUnitBytes;
  m.attr("kMaxDebugWaitTimeoutMs") = kMaxDebugWaitTimeoutMs;

  py::class_<TransferPlan>(m, "TransferPlan")
      .def_readonly("max_slot_bytes", &TransferPlan::max_slot_bytes)
      .def_readonly("requires_dtype_cast", &TransferPlan::requires_dtype_cast)
      .def_readonly("can_use_multimem", &TransferPlan::can_use_multimem)
      .def_readonly("mm_can_use_ce", &TransferPlan::mm_can_use_ce)
      .def_readonly("mm_defer_prefer_unicast_ce", &TransferPlan::mm_defer_prefer_unicast_ce)
      .def_readonly("mm_prefer_direct_symm_out", &TransferPlan::mm_prefer_direct_symm_out)
      .def_readonly("mm_prefer_two_hop_pt2pt", &TransferPlan::mm_prefer_two_hop_pt2pt)
      .def_readonly("total_mm_tokens", &TransferPlan::total_mm_tokens)
      .def_property_readonly("num_chunk_tasks", [](const TransferPlan& p) { return p.chunk_tasks.size(); })
      .def_property_readonly("num_direct_chunk_tasks", [](const TransferPlan& p) { return p.direct_chunk_tasks.size(); });

  m.def(
      "compile_group_cast_plan",
      [](int rank,
         int world_size,
         const std::vector<std::vector<int64_t>>& input_split_sizes_per_rank,
         const std::vector<std::vector<int64_t>>& output_split_sizes_per_rank,
         const std::vector<std::vector<std::vector<int>>>& dst_indices_per_rank,
         const std::vector<std::vector<int>>& src_index_per_rank,
         const std::vector<size_t>& input_tb,
         std::optional<std::vector<size_t>> comm_tb,
         std::optional<std::vector<size_t>> output_tb,
         size_t num_heads,
         size_t lse_elem_bytes) {
        const std::vector<size_t>& resolved_comm_tb = comm_tb.has_value() ? *comm_tb : input_tb;
        const std::vector<size_t>& resolved_output_tb = output_tb.has_value() ? *output_tb : input_tb;
        return compile_group_cast_plan(
            rank,
            world_size,
            input_split_sizes_per_rank,
            output_split_sizes_per_rank,
            dst_indices_per_rank,
            src_index_per_rank,
            input_tb,
            resolved_comm_tb,
            resolved_output_tb,
            num_heads,
            lse_elem_bytes);
      },
      py::arg("rank"),
      py::arg("world_size"),
      py::arg("input_split_sizes_per_rank"),
      py::arg("output_split_sizes_per_rank"),
      py::arg("dst_indices_per_rank"),
      py::arg("src_index_per_rank"),
      py::arg("input_tb"),
      py::arg("comm_tb") = py::none(),
      py::arg("output_tb") = py::none(),
      py::arg("num_heads") = 0,
      py::arg("lse_elem_bytes") = 0);

  m.def(
      "compile_group_reduce_plan",
      [](int rank,
         int world_size,
         const std::vector<std::vector<int64_t>>& input_split_sizes_per_rank,
         const std::vector<std::vector<int64_t>>& output_split_sizes_per_rank,
         const std::vector<std::vector<int>>& dst_index_per_rank,
         const std::vector<std::vector<std::vector<int>>>& src_indices_per_rank,
         const std::vector<size_t>& input_tb,
         std::optional<std::vector<size_t>> comm_tb,
         std::optional<std::vector<size_t>> output_tb,
         size_t num_heads,
         size_t lse_elem_bytes,
         bool requires_dtype_cast) {
        const std::vector<size_t>& resolved_comm_tb = comm_tb.has_value() ? *comm_tb : input_tb;
        const std::vector<size_t>& resolved_output_tb = output_tb.has_value() ? *output_tb : input_tb;
        return compile_group_reduce_plan(
            rank,
            world_size,
            input_split_sizes_per_rank,
            output_split_sizes_per_rank,
            dst_index_per_rank,
            src_indices_per_rank,
            input_tb,
            resolved_comm_tb,
            resolved_output_tb,
            num_heads,
            lse_elem_bytes,
            requires_dtype_cast);
      },
      py::arg("rank"),
      py::arg("world_size"),
      py::arg("input_split_sizes_per_rank"),
      py::arg("output_split_sizes_per_rank"),
      py::arg("dst_index_per_rank"),
      py::arg("src_indices_per_rank"),
      py::arg("input_tb"),
      py::arg("comm_tb") = py::none(),
      py::arg("output_tb") = py::none(),
      py::arg("num_heads") = 0,
      py::arg("lse_elem_bytes") = 0,
      py::arg("requires_dtype_cast") = false);

  py::class_<PreStagedDescriptors>(m, "PreStagedDescriptors");

  py::class_<PooledCudaEvent, std::shared_ptr<PooledCudaEvent>>(m, "PooledCudaEvent")
      .def(
          "wait", [](const PooledCudaEvent& ev, uintptr_t stream) { ev.wait(reinterpret_cast<cudaStream_t>(stream)); }, py::arg("stream") = 0)
      .def("release", &PooledCudaEvent::release);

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
      .def_property_readonly("supports_multimem", &SymmContext::supports_multimem)
      .def("allocate_symm_tensor", &SymmContext::allocate_symm_tensor, py::arg("sizes"), py::arg("dtype"))
      .def("clear_symm_tensors", &SymmContext::clear_symm_tensors);

  py::class_<SymmBuffer, std::shared_ptr<SymmBuffer>>(m, "SymmBuffer")
      .def(py::init<std::shared_ptr<SymmContext>, int, int>(), py::arg("ctx"), py::arg("buf_idx"), py::arg("num_slots"))
      .def("destroy", &SymmBuffer::destroy)
      .def_property_readonly("epoch", &SymmBuffer::epoch)
      .def_property_readonly("slot_stride_bytes", &SymmBuffer::slot_stride_bytes)
      .def("is_slot_in_use", &SymmBuffer::is_slot_in_use, py::arg("slot_idx"))
      .def("ensure_capacity", &SymmBuffer::ensure_capacity, py::arg("min_slot_bytes"))
      .def("ensure_direct_output_pool", &SymmBuffer::ensure_direct_output_pool, py::arg("min_bytes"))
      .def(
          "mark_direct_output_pool_consumed",
          [](SymmBuffer& self, std::optional<uintptr_t> stream) {
            std::optional<cudaStream_t> target_stream = std::nullopt;
            if (stream.has_value()) {
              target_stream = reinterpret_cast<cudaStream_t>(*stream);
            }
            self.mark_direct_output_pool_consumed(target_stream);
          },
          py::arg("stream") = py::none())
      .def("upload_plan_descriptors", &SymmBuffer::upload_plan_descriptors, py::arg("plan"))
      .def(
          "group_cast",
          [](SymmBuffer& self,
             const std::vector<at::Tensor>& inputs,
             const TransferPlan& plan,
             const std::optional<std::vector<at::Tensor>>& outputs,
             const std::optional<at::Tensor>& input_lse,
             const std::optional<at::Tensor>& output_lse,
             bool zero_copy,
             bool async_op,
             bool force_sm_send,
             std::optional<magi_attn_ext::KernelBarrier> kernel_barrier,
             int64_t debug_wait_timeout_ms,
             const std::optional<PreStagedDescriptors>& pre_staged_descriptors,
             uintptr_t input_ready_event) {
            return self.group_cast(
                inputs,
                plan,
                outputs,
                input_lse,
                output_lse,
                zero_copy,
                async_op,
                force_sm_send,
                std::move(kernel_barrier),
                debug_wait_timeout_ms,
                pre_staged_descriptors,
                reinterpret_cast<cudaEvent_t>(input_ready_event));
          },
          py::arg("inputs"),
          py::arg("plan"),
          py::arg("outputs") = py::none(),
          py::arg("input_lse") = py::none(),
          py::arg("output_lse") = py::none(),
          py::arg("zero_copy") = false,
          py::arg("async_op") = false,
          py::arg("force_sm_send") = false,
          py::arg("kernel_barrier") = py::none(),
          py::arg("debug_wait_timeout_ms") = 0,
          py::arg("pre_staged_descriptors") = py::none(),
          py::arg("input_ready_event") = 0)
      .def(
          "group_reduce",
          &SymmBuffer::group_reduce,
          py::arg("inputs"),
          py::arg("plan"),
          py::arg("outputs") = py::none(),
          py::arg("reduce_op") = "sum",
          py::arg("acc_reduce") = true,
          py::arg("comm_dtype") = py::none(),
          py::arg("input_lse") = py::none(),
          py::arg("output_lse") = py::none(),
          py::arg("async_op") = false,
          py::arg("force_sm_send") = false,
          py::arg("kernel_barrier") = py::none(),
          py::arg("debug_wait_timeout_ms") = 0,
          py::arg("pre_staged_descriptors") = py::none(),
          py::arg("deterministic") = false)
      .def(
          "release_slot",
          [](SymmBuffer& self, int slot_idx, uint64_t expected_epoch, uintptr_t release_stream) {
            self.release_slot(slot_idx, expected_epoch, reinterpret_cast<cudaStream_t>(release_stream));
          },
          py::arg("slot_idx"),
          py::arg("expected_epoch"),
          py::arg("release_stream") = 0);
}
