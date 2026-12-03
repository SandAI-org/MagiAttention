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

#include <cstdint>
#include <memory>

#include "../bindings.hpp"
#include "symm_buffer.hpp"

namespace py = pybind11;

namespace magi_attn_comm::grpcoll_symm {

void register_buffers(py::module_& m) {
  py::class_<PreStagedDescriptors>(m, "PreStagedDescriptors")
      .def_property_readonly("buffer_instance_id", &PreStagedDescriptors::buffer_instance_id)
      .def_property_readonly("plan_id", &PreStagedDescriptors::plan_id)
      .def_property_readonly("device_id", &PreStagedDescriptors::device_id)
      .def_property_readonly("kind", &PreStagedDescriptors::kind)
      .def_property_readonly("total_bytes", &PreStagedDescriptors::total_bytes);

  py::class_<SymmBuffer, std::shared_ptr<SymmBuffer>>(m, "SymmBuffer")
      .def(py::init<std::shared_ptr<SymmContext>, int, int>(), py::arg("ctx"), py::arg("buf_idx"), py::arg("num_slots"))
      .def("destroy", &SymmBuffer::destroy)
      .def_property_readonly("is_destroyed", &SymmBuffer::is_destroyed)
      .def_property_readonly("buffer_instance_id", &SymmBuffer::buffer_instance_id)
      .def_property_readonly("buf_idx", &SymmBuffer::buf_idx)
      .def_property_readonly("num_slots", &SymmBuffer::num_slots)
      .def_property_readonly("epoch", &SymmBuffer::epoch)
      .def_property_readonly("slot_stride_bytes", &SymmBuffer::slot_stride_bytes)
      .def_property_readonly("context", &SymmBuffer::context)
      .def("is_slot_in_use", &SymmBuffer::is_slot_in_use, py::arg("slot_idx"))
      .def("slot_active_epoch", &SymmBuffer::slot_active_epoch, py::arg("slot_idx"))
      .def("ensure_capacity", &SymmBuffer::ensure_capacity, py::arg("min_slot_bytes"))
      .def("upload_plan_descriptors", &SymmBuffer::upload_plan_descriptors, py::arg("plan"))
      .def(
          "group_cast",
          &SymmBuffer::group_cast,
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
          py::arg("pre_staged_descriptors") = py::none())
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
          py::arg("pre_staged_descriptors") = py::none())
      .def(
          "release_slot",
          [](SymmBuffer& self, int slot_idx, uint64_t expected_epoch, uintptr_t release_stream) {
            self.release_slot(slot_idx, expected_epoch, reinterpret_cast<cudaStream_t>(release_stream));
          },
          py::arg("slot_idx"),
          py::arg("expected_epoch"),
          py::arg("release_stream") = 0);
}

} // namespace magi_attn_comm::grpcoll_symm
