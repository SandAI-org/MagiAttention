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

#include <grpcoll_symm/common/config.cuh>
#include <grpcoll_symm/common/exception.cuh>
#include <grpcoll_symm/common/math.cuh>

#include "bindings.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME magi_attn_comm_symm
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Symmetric-memory group-collective communication extension for MagiAttention";

  m.attr("kNumBuffers") = magi_attn_comm::grpcoll_symm::kNumBuffers;
  m.attr("kMaxSlots") = magi_attn_comm::grpcoll_symm::kMaxSlots;
  m.attr("kMaxLsaRanks") = magi_attn_comm::grpcoll_symm::kMaxLsaRanks;
  m.attr("kMaxWaitOpsPerBatch") = magi_attn_comm::grpcoll_symm::kMaxWaitOpsPerBatch;
  m.attr("kDataUnitBytes") = magi_attn_comm::grpcoll_symm::kDataUnitBytes;
  m.attr("kLseUnitBytes") = magi_attn_comm::grpcoll_symm::kLseUnitBytes;
  m.attr("kMaxTmaChunkBytes") = magi_attn_comm::grpcoll_symm::kMaxTmaChunkBytes;
  m.attr("kSlotAlignBytes") = magi_attn_comm::grpcoll_symm::kSlotAlignBytes;
  m.attr("kGroupAlignBytes") = magi_attn_comm::grpcoll_symm::kGroupAlignBytes;
  m.attr("kWinAlignBytes") = magi_attn_comm::grpcoll_symm::kWinAlignBytes;
  m.attr("kMaxDebugWaitTimeoutMs") = magi_attn_comm::grpcoll_symm::kMaxDebugWaitTimeoutMs;

  magi_attn_comm::grpcoll_symm::register_driver(m);
  magi_attn_comm::grpcoll_symm::register_comm(m);
  magi_attn_comm::grpcoll_symm::register_plan(m);
  magi_attn_comm::grpcoll_symm::register_buffers(m);
}
