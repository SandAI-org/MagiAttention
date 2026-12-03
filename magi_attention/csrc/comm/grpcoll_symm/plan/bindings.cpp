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

#include <array>
#include <optional>
#include <sstream>
#include <vector>

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/layout/descriptors.cuh>
#include <grpcoll_symm/layout/slot_layout.cuh>

#include "../bindings.hpp"
#include "plan.hpp"

namespace py = pybind11;

namespace magi_attn_comm::grpcoll_symm {

void register_plan(py::module_& m) {
  m.attr("kMaxDataGroups") = kMaxDataGroups;
  m.attr("kLseGroupIdx") = kLseGroupIdx;
  m.attr("kMaxDataOffsetBytes") = kMaxDataOffsetBytes;
  m.attr("kMaxLseOffsetBytes") = kMaxLseOffsetBytes;
  m.attr("kMaxLseHeads") = kMaxLseHeads;

  m.attr("kChunkTaskBytes") = sizeof(ChunkTask);
  m.attr("kChunkTaskAlign") = alignof(ChunkTask);
  m.attr("kReduceSplitDescBytes") = sizeof(ReduceSplitDesc);
  m.attr("kReduceSplitDescAlign") = alignof(ReduceSplitDesc);
  m.attr("kReduceSrcEntryBytes") = sizeof(ReduceSrcEntry);
  m.attr("kReduceSrcEntryAlign") = alignof(ReduceSrcEntry);
  m.attr("kLsaPeerAddrsBytes") = sizeof(LsaPeerAddrs);
  m.attr("kLsaPeerAddrsAlign") = alignof(LsaPeerAddrs);

  py::enum_<TransferPlanKind>(m, "TransferPlanKind").value("Cast", TransferPlanKind::kCast).value("Reduce", TransferPlanKind::kReduce);

  py::class_<ChunkTask>(m, "ChunkTask")
      .def_readonly("src_off_units", &ChunkTask::src_off_units)
      .def_readonly("dst_off_units", &ChunkTask::dst_off_units)
      .def_readonly("nbytes", &ChunkTask::nbytes)
      .def_readonly("dst_lsa_rank", &ChunkTask::dst_lsa_rank)
      .def_readonly("group_idx", &ChunkTask::group_idx)
      .def_readonly("flags", &ChunkTask::flags)
      .def("src_byte_offset", &ChunkTask::src_byte_offset)
      .def("dst_byte_offset", &ChunkTask::dst_byte_offset)
      .def("__repr__", [](const ChunkTask& t) {
        std::ostringstream oss;
        oss << "ChunkTask(src_off_units=" << t.src_off_units << ", dst_off_units=" << t.dst_off_units << ", nbytes=" << t.nbytes << ", dst_lsa_rank=" << t.dst_lsa_rank
            << ", group_idx=" << static_cast<int>(t.group_idx) << ", flags=" << static_cast<int>(t.flags) << ")";
        return oss.str();
      });

  py::class_<CeSegment>(m, "CeSegment")
      .def_readonly("src_byte_off", &CeSegment::src_byte_off)
      .def_readonly("dst_byte_off", &CeSegment::dst_byte_off)
      .def_readonly("nbytes", &CeSegment::nbytes)
      .def_readonly("dst_lsa_rank", &CeSegment::dst_lsa_rank)
      .def_readonly("group_idx", &CeSegment::group_idx)
      .def_readonly("flags", &CeSegment::flags)
      .def("__repr__", [](const CeSegment& s) {
        std::ostringstream oss;
        oss << "CeSegment(src_byte_off=" << s.src_byte_off << ", dst_byte_off=" << s.dst_byte_off << ", nbytes=" << s.nbytes << ", dst_lsa_rank=" << s.dst_lsa_rank
            << ", group_idx=" << static_cast<int>(s.group_idx) << ", flags=" << static_cast<int>(s.flags) << ")";
        return oss.str();
      });

  py::class_<ReduceSplitDesc>(m, "ReduceSplitDesc")
      .def_readonly("out_token_off", &ReduceSplitDesc::out_token_off)
      .def_readonly("num_tokens", &ReduceSplitDesc::num_tokens)
      .def_readonly("src_entry_off", &ReduceSplitDesc::src_entry_off)
      .def_readonly("num_srcs", &ReduceSplitDesc::num_srcs)
      .def("__repr__", [](const ReduceSplitDesc& d) {
        std::ostringstream oss;
        oss << "ReduceSplitDesc(out_token_off=" << d.out_token_off << ", num_tokens=" << d.num_tokens << ", src_entry_off=" << d.src_entry_off
            << ", num_srcs=" << d.num_srcs << ")";
        return oss.str();
      });

  py::class_<ReduceSrcEntry>(m, "ReduceSrcEntry")
      .def_readonly("staging_off16", &ReduceSrcEntry::staging_off16)
      .def_readonly("lse_staging_off4", &ReduceSrcEntry::lse_staging_off4)
      .def_readonly("group_stride_units", &ReduceSrcEntry::group_stride_units)
      .def_readonly("src_rank", &ReduceSrcEntry::src_rank)
      .def(
          "group_byte_offset",
          [](const ReduceSrcEntry& e, int group_idx) {
            SYMM_HOST_ASSERT(group_idx >= 0 && group_idx < kMaxDataGroups, "group_idx must be in [0, 3)");
            return e.group_byte_offset(group_idx);
          },
          py::arg("group_idx"))
      .def("lse_byte_offset", &ReduceSrcEntry::lse_byte_offset)
      .def("__repr__", [](const ReduceSrcEntry& e) {
        std::ostringstream oss;
        oss << "ReduceSrcEntry(staging_off16=" << e.staging_off16 << ", lse_staging_off4=" << e.lse_staging_off4 << ", group_stride_units=" << e.group_stride_units
            << ", src_rank=" << e.src_rank << ")";
        return oss.str();
      });

  py::class_<CastSlotLayout>(m, "CastSlotLayout")
      .def(
          py::init([](size_t num_tokens, const std::vector<size_t>& group_tb, bool has_lse, size_t num_heads, size_t lse_elem_bytes) {
            const int num_groups = static_cast<int>(group_tb.size());
            SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "CastSlotLayout requires 1..3 group_tb entries");
            return CastSlotLayout::make(num_tokens, num_groups, group_tb.data(), has_lse, num_heads, lse_elem_bytes);
          }),
          py::arg("num_tokens"),
          py::arg("group_tb"),
          py::arg("has_lse") = false,
          py::arg("num_heads") = 0,
          py::arg("lse_elem_bytes") = 0)
      .def_readonly("num_tokens", &CastSlotLayout::num_tokens)
      .def_readonly("num_groups", &CastSlotLayout::num_groups)
      .def_readonly("has_lse", &CastSlotLayout::has_lse)
      .def_readonly("num_heads", &CastSlotLayout::num_heads)
      .def_readonly("lse_elem_bytes", &CastSlotLayout::lse_elem_bytes)
      .def_readonly("lse_row_bytes", &CastSlotLayout::lse_row_bytes)
      .def_readonly("lse_offset", &CastSlotLayout::lse_offset)
      .def_readonly("lse_bytes", &CastSlotLayout::lse_bytes)
      .def_readonly("lse_aligned_bytes", &CastSlotLayout::lse_aligned_bytes)
      .def_property_readonly("group_tb", [](const CastSlotLayout& l) { return std::array<size_t, kMaxDataGroups>{l.group_tb[0], l.group_tb[1], l.group_tb[2]}; })
      .def_property_readonly(
          "group_offset", [](const CastSlotLayout& l) { return std::array<size_t, kMaxDataGroups>{l.group_offset[0], l.group_offset[1], l.group_offset[2]}; })
      .def_property_readonly(
          "group_bytes", [](const CastSlotLayout& l) { return std::array<size_t, kMaxDataGroups>{l.group_bytes[0], l.group_bytes[1], l.group_bytes[2]}; })
      .def_readonly("slot_bytes", &CastSlotLayout::slot_bytes)
      .def("token_lse_byte_offset", &CastSlotLayout::token_lse_byte_offset, py::arg("token_idx"))
      .def(
          "token_group_byte_offset",
          [](const CastSlotLayout& l, int group_idx, size_t token_idx) {
            SYMM_HOST_ASSERT(group_idx >= 0 && group_idx < l.num_groups, "group_idx out of range");
            return l.token_group_byte_offset(group_idx, token_idx);
          },
          py::arg("group_idx"),
          py::arg("token_idx"));

  py::class_<ReduceSlotLayout>(m, "ReduceSlotLayout")
      .def(
          py::init([](size_t staging_tokens, const std::vector<size_t>& group_tb, bool has_lse, size_t num_heads, size_t lse_elem_bytes) {
            const int num_groups = static_cast<int>(group_tb.size());
            SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "ReduceSlotLayout requires 1..3 group_tb entries");
            return ReduceSlotLayout::make(staging_tokens, num_groups, group_tb.data(), has_lse, num_heads, lse_elem_bytes);
          }),
          py::arg("staging_tokens"),
          py::arg("group_tb"),
          py::arg("has_lse") = false,
          py::arg("num_heads") = 0,
          py::arg("lse_elem_bytes") = 0)
      .def_readonly("staging_tokens", &ReduceSlotLayout::staging_tokens)
      .def_readonly("num_groups", &ReduceSlotLayout::num_groups)
      .def_readonly("has_lse", &ReduceSlotLayout::has_lse)
      .def_readonly("num_heads", &ReduceSlotLayout::num_heads)
      .def_readonly("lse_elem_bytes", &ReduceSlotLayout::lse_elem_bytes)
      .def_readonly("lse_row_bytes", &ReduceSlotLayout::lse_row_bytes)
      .def_readonly("lse_offset", &ReduceSlotLayout::lse_offset)
      .def_readonly("lse_bytes", &ReduceSlotLayout::lse_bytes)
      .def_readonly("lse_aligned_bytes", &ReduceSlotLayout::lse_aligned_bytes)
      .def_readonly("comm_tb", &ReduceSlotLayout::comm_tb)
      .def_readonly("group_bytes", &ReduceSlotLayout::group_bytes)
      .def_readonly("group_aligned_bytes", &ReduceSlotLayout::group_aligned_bytes)
      .def_readonly("group_stride", &ReduceSlotLayout::group_stride)
      .def_readonly("group_stride_units", &ReduceSlotLayout::group_stride_units)
      .def_property_readonly(
          "group_offset", [](const ReduceSlotLayout& l) { return std::array<size_t, kMaxDataGroups>{l.group_offset[0], l.group_offset[1], l.group_offset[2]}; })
      .def_readonly("slot_bytes", &ReduceSlotLayout::slot_bytes)
      .def("token_lse_byte_offset", &ReduceSlotLayout::token_lse_byte_offset, py::arg("staging_token_idx"))
      .def(
          "token_group_byte_offset",
          [](const ReduceSlotLayout& l, int group_idx, size_t staging_token_idx) {
            SYMM_HOST_ASSERT(group_idx >= 0 && group_idx < l.num_groups, "group_idx out of range");
            return l.token_group_byte_offset(group_idx, staging_token_idx);
          },
          py::arg("group_idx"),
          py::arg("staging_token_idx"));

  py::class_<TransferPlan>(m, "TransferPlan")
      .def_readonly("kind", &TransferPlan::kind)
      .def_readonly("plan_id", &TransferPlan::plan_id)
      .def_readonly("rank", &TransferPlan::rank)
      .def_readonly("world_size", &TransferPlan::world_size)
      .def_readonly("num_groups", &TransferPlan::num_groups)
      .def_readonly("has_lse", &TransferPlan::has_lse)
      .def_readonly("num_heads", &TransferPlan::num_heads)
      .def_readonly("lse_elem_bytes", &TransferPlan::lse_elem_bytes)
      .def_readonly("input_tb", &TransferPlan::input_tb)
      .def_readonly("comm_tb", &TransferPlan::comm_tb)
      .def_readonly("output_tb", &TransferPlan::output_tb)
      .def_readonly("in_num_tokens", &TransferPlan::in_num_tokens)
      .def_readonly("out_num_tokens", &TransferPlan::out_num_tokens)
      .def_readonly("staging_num_tokens", &TransferPlan::staging_num_tokens)
      .def_readonly("total_send_tokens", &TransferPlan::total_send_tokens)
      .def_readonly("total_recv_tokens", &TransferPlan::total_recv_tokens)
      .def_readonly("local_cast_layout", &TransferPlan::local_cast_layout)
      .def_readonly("local_reduce_layout", &TransferPlan::local_reduce_layout)
      .def_readonly("local_slot_bytes", &TransferPlan::local_slot_bytes)
      .def_readonly("slot_bytes_per_rank", &TransferPlan::slot_bytes_per_rank)
      .def_readonly("max_slot_bytes", &TransferPlan::max_slot_bytes)
      .def_readonly("can_use_ce", &TransferPlan::can_use_ce)
      .def_readonly("has_self_target", &TransferPlan::has_self_target)
      .def_readonly("has_self_source", &TransferPlan::has_self_source)
      .def_readonly("remote_notify_ranks", &TransferPlan::remote_notify_ranks)
      .def_readonly("remote_wait_ranks", &TransferPlan::remote_wait_ranks)
      .def_readonly("ce_segments", &TransferPlan::ce_segments)
      .def_readonly("chunk_tasks", &TransferPlan::chunk_tasks)
      .def_readonly("reduce_splits", &TransferPlan::reduce_splits)
      .def_readonly("reduce_src_entries", &TransferPlan::reduce_src_entries);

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
}

} // namespace magi_attn_comm::grpcoll_symm
