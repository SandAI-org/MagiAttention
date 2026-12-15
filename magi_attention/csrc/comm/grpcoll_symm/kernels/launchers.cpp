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

#include "api.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <string>

#include <grpcoll_symm/common/math.cuh>
#include <grpcoll_symm/impls/cast_tma_send.cuh>
#include <grpcoll_symm/impls/debug_wait.cuh>
#include <grpcoll_symm/impls/reduce_cast_send.cuh>
#include <grpcoll_symm/impls/reduce_owner.cuh>

#include "../jit/cuda_jit.hpp"

namespace magi_attn_comm::grpcoll_symm {

namespace {

const char* symm_dtype_cuda_name(SymmDType dtype, const char* err_msg) {
  switch (dtype) {
    case SymmDType::kBFloat16:
      return "__nv_bfloat16";
    case SymmDType::kFloat16:
      return "__half";
    case SymmDType::kFloat32:
      return "float";
    case SymmDType::kFloat64:
      return "double";
  }
  SYMM_HOST_ASSERT(false, err_msg);
}

const char* symm_dtype_short_tag(SymmDType dtype, const char* err_msg) {
  switch (dtype) {
    case SymmDType::kBFloat16:
      return "bf16";
    case SymmDType::kFloat16:
      return "fp16";
    case SymmDType::kFloat32:
      return "fp32";
    case SymmDType::kFloat64:
      return "fp64";
  }
  SYMM_HOST_ASSERT(false, err_msg);
}

const char* symm_lse_dtype_cuda_name(SymmDType dtype, const char* err_msg) {
  switch (dtype) {
    case SymmDType::kFloat32:
      return "float";
    case SymmDType::kFloat64:
      return "double";
    default:
      SYMM_HOST_ASSERT(false, err_msg);
  }
}

const char* symm_lse_dtype_short_tag(SymmDType dtype, const char* err_msg) {
  switch (dtype) {
    case SymmDType::kFloat32:
      return "fp32";
    case SymmDType::kFloat64:
      return "fp64";
    default:
      SYMM_HOST_ASSERT(false, err_msg);
  }
}

std::string make_kernel_wrapper_source(const char* header_include, const std::string& symbol_expr) {
  std::ostringstream oss;
  oss << "#include <" << header_include << ">\n\n"
      << "[[maybe_unused]] static void* __instantiate_kernel() {\n"
      << "  return reinterpret_cast<void*>(&" << symbol_expr << ");\n"
      << "}\n";
  return oss.str();
}

} // namespace

std::shared_ptr<JitKernel> resolve_cast_tma_send_kernel() {
  const std::string tag = "cast_tma_send";
  return JitRuntime::instance().get_or_compile(
      tag,
      tag,
      make_kernel_wrapper_source(
          "grpcoll_symm/impls/cast_tma_send.cuh", "magi_attn_comm::grpcoll_symm::cast_tma_send_kernel<" + std::to_string(kCastTmaSendThreads) + ">"));
}

std::shared_ptr<JitKernel> resolve_reduce_cast_send_kernel(SymmDType input_dtype, SymmDType comm_dtype) {
  SYMM_HOST_ASSERT(input_dtype != comm_dtype, "launch_reduce_cast_send requires input_dtype != comm_dtype");
  const char* src_t = symm_dtype_cuda_name(input_dtype, "Unsupported input_dtype in launch_reduce_cast_send");
  const char* comm_t = symm_dtype_cuda_name(comm_dtype, "Unsupported comm_dtype in launch_reduce_cast_send");
  const char* src_tag = symm_dtype_short_tag(input_dtype, "Unsupported input_dtype in launch_reduce_cast_send");
  const char* comm_tag = symm_dtype_short_tag(comm_dtype, "Unsupported comm_dtype in launch_reduce_cast_send");
  const std::string tag = std::string("reduce_cast_send_") + src_tag + "_" + comm_tag;
  const std::string sym =
      std::string("magi_attn_comm::grpcoll_symm::reduce_cast_send_kernel<") + src_t + ", " + comm_t + ", " + std::to_string(kReduceCastSendThreads) + ">";
  return JitRuntime::instance().get_or_compile(tag, tag, make_kernel_wrapper_source("grpcoll_symm/impls/reduce_cast_send.cuh", sym));
}

std::shared_ptr<JitKernel> resolve_reduce_owner_kernel(
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    int num_groups,
    bool acc_reduce,
    bool deterministic) {
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_owner requires num_groups in [1, 3]");
  const char* out_t = symm_dtype_cuda_name(output_dtype, "Unsupported output_dtype in launch_reduce_owner");
  const char* comm_t = symm_dtype_cuda_name(comm_dtype, "Unsupported comm_dtype in launch_reduce_owner");
  const char* out_tag = symm_dtype_short_tag(output_dtype, "Unsupported output_dtype in launch_reduce_owner");
  const char* comm_tag = symm_dtype_short_tag(comm_dtype, "Unsupported comm_dtype in launch_reduce_owner");

  if (reduce_op == SymmReduceOp::kSum || reduce_op == SymmReduceOp::kAvg) {
    const bool is_avg = (reduce_op == SymmReduceOp::kAvg);
    const bool out_supports_atomic = (output_dtype == SymmDType::kFloat32 || output_dtype == SymmDType::kBFloat16 || output_dtype == SymmDType::kFloat16);
    const bool use_bulk_atomic = out_supports_atomic && !deterministic && acc_reduce && !is_avg;

    std::ostringstream tag_oss;
    tag_oss << "reduce_owner_" << (is_avg ? "avg" : "sum") << "_" << out_tag << "_" << comm_tag << "_a" << (use_bulk_atomic ? 1 : 0) << "_g" << num_groups << "_acc"
            << (acc_reduce ? 1 : 0);
    std::ostringstream sym_oss;
    sym_oss << "magi_attn_comm::grpcoll_symm::reduce_owner_sum_avg_kernel<" << out_t << ", " << comm_t << ", " << (use_bulk_atomic ? "true" : "false") << ", "
            << num_groups << ", " << (is_avg ? "true" : "false") << ", " << (acc_reduce ? "true" : "false") << ", " << kReduceOwnerThreads << ">";
    const std::string tag = tag_oss.str();
    return JitRuntime::instance().get_or_compile(tag, tag, make_kernel_wrapper_source("grpcoll_symm/impls/reduce_owner.cuh", sym_oss.str()));
  }

  SYMM_HOST_ASSERT(reduce_op == SymmReduceOp::kLse, "Unsupported SymmReduceOp in launch_reduce_owner");
  const char* lse_t = symm_lse_dtype_cuda_name(lse_dtype, "launch_reduce_owner LSE requires float32 or float64 lse_dtype");
  const char* lse_tag = symm_lse_dtype_short_tag(lse_dtype, "launch_reduce_owner LSE requires float32 or float64 lse_dtype");

  std::ostringstream tag_oss;
  tag_oss << "reduce_owner_lse_" << out_tag << "_" << comm_tag << "_" << lse_tag << "_g" << num_groups << "_acc" << (acc_reduce ? 1 : 0);
  std::ostringstream sym_oss;
  sym_oss << "magi_attn_comm::grpcoll_symm::reduce_owner_lse_kernel<" << out_t << ", " << comm_t << ", " << lse_t << ", " << num_groups << ", "
          << (acc_reduce ? "true" : "false") << ", " << kReduceOwnerThreads << ">";
  const std::string tag = tag_oss.str();
  return JitRuntime::instance().get_or_compile(tag, tag, make_kernel_wrapper_source("grpcoll_symm/impls/reduce_owner.cuh", sym_oss.str()));
}

std::shared_ptr<JitKernel> resolve_debug_wait_kernel() {
  const std::string tag = "debug_wait";
  return JitRuntime::instance().get_or_compile(
      tag,
      tag,
      make_kernel_wrapper_source("grpcoll_symm/impls/debug_wait.cuh", "magi_attn_comm::grpcoll_symm::debug_wait_kernel<" + std::to_string(kDebugWaitThreads) + ">"));
}

std::shared_ptr<JitKernel> resolve_signal_wait_gate_kernel() {
  const std::string tag = "signal_wait_gate";
  return JitRuntime::instance().get_or_compile(
      tag,
      tag,
      make_kernel_wrapper_source(
          "grpcoll_symm/impls/debug_wait.cuh", "magi_attn_comm::grpcoll_symm::signal_wait_gate_kernel<" + std::to_string(kDebugWaitThreads) + ">"));
}

void launch_cast_tma_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    const std::shared_ptr<JitKernel>& pre_resolved) {
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");

  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(CastTmaSmem) : 0;
  const size_t needed_ctas = num_tasks == 0 ? 1u : ceil_div(num_tasks, static_cast<size_t>(kCastTmaWarps));
  const uint32_t grid_x = static_cast<uint32_t>(std::min<size_t>(needed_ctas, static_cast<size_t>(kSendMaxCtas)));

  CastInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  const auto kernel = pre_resolved != nullptr ? pre_resolved : resolve_cast_tma_send_kernel();
  kernel->launch(stream, grid_x, kCastTmaSendThreads, dynamic_smem_bytes, d_tasks, num_tasks, dev_input_ptrs, input_lse_ptr, slot_peer_addrs, peer_ws_addrs, ctrl);
}

void launch_reduce_cast_send(
    cudaStream_t stream,
    const ChunkTask* d_tasks,
    size_t num_tasks,
    const std::array<const void*, kMaxDataGroups>& input_ptrs,
    const void* input_lse_ptr,
    SymmDType input_dtype,
    SymmDType comm_dtype,
    const LsaPeerAddrs& slot_peer_addrs,
    const LsaPeerAddrs& peer_ws_addrs,
    const SendControlArgs& ctrl,
    const std::shared_ptr<JitKernel>& pre_resolved) {
  SYMM_HOST_ASSERT(num_tasks == 0 || d_tasks != nullptr, "d_tasks must not be null when num_tasks > 0");
  SYMM_HOST_ASSERT(input_dtype != comm_dtype, "launch_reduce_cast_send requires input_dtype != comm_dtype");

  const uint32_t grid_x = num_tasks == 0 ? 1u : static_cast<uint32_t>(std::min<size_t>(num_tasks, static_cast<size_t>(kSendMaxCtas)));
  const size_t dynamic_smem_bytes = num_tasks > 0 ? sizeof(ReduceCastTmaSmem) : 0;

  ReduceSendInputPtrs dev_input_ptrs{};
  for (int g = 0; g < kMaxDataGroups; ++g) {
    dev_input_ptrs.ptr[g] = input_ptrs[static_cast<size_t>(g)];
  }

  const auto kernel = pre_resolved != nullptr ? pre_resolved : resolve_reduce_cast_send_kernel(input_dtype, comm_dtype);
  kernel->launch(stream, grid_x, kReduceCastSendThreads, dynamic_smem_bytes, d_tasks, num_tasks, dev_input_ptrs, input_lse_ptr, slot_peer_addrs, peer_ws_addrs, ctrl);
}

void launch_reduce_owner(
    cudaStream_t stream,
    const ReduceSplitDesc* d_splits,
    size_t num_splits,
    const ReduceSrcEntry* d_entries,
    size_t num_entries,
    const void* local_slot_base,
    const LsaPeerAddrs& peer_ws_addrs,
    uint32_t* reduce_cta_done_counter,
    const std::array<void*, kMaxDataGroups>& output_ptrs,
    void* output_lse_ptr,
    int num_groups,
    size_t out_num_tokens,
    const std::array<size_t, kMaxDataGroups>& elems_per_token,
    size_t num_heads,
    size_t head_dim,
    const std::array<uint32_t, kMaxDataGroups>& group_base_units,
    SymmDType output_dtype,
    SymmDType comm_dtype,
    SymmDType lse_dtype,
    SymmReduceOp reduce_op,
    bool acc_reduce,
    bool deterministic,
    int buf_idx,
    int slot_idx,
    int self_rank,
    int world_size,
    uint64_t epoch,
    int max_ctas,
    const std::shared_ptr<JitKernel>& pre_resolved) {
  SYMM_HOST_ASSERT(max_ctas >= 1, "launch_reduce_owner requires max_ctas >= 1");
  SYMM_HOST_ASSERT(num_groups >= 1 && num_groups <= kMaxDataGroups, "launch_reduce_owner requires num_groups in [1, 3]");
  if (num_splits == 0 || out_num_tokens == 0) {
    return;
  }

  SYMM_HOST_ASSERT(d_splits != nullptr, "d_splits must not be null when num_splits > 0");
  SYMM_HOST_ASSERT(num_entries == 0 || d_entries != nullptr, "d_entries must not be null when num_entries > 0");
  SYMM_HOST_ASSERT(local_slot_base != nullptr, "local_slot_base must not be null");
  SYMM_HOST_ASSERT(world_size <= 1 || reduce_cta_done_counter != nullptr, "reduce_cta_done_counter must not be null when world_size > 1");

  const size_t out_elem_bytes = symm_dtype_bytes(output_dtype);
  const size_t comm_elem_bytes = symm_dtype_bytes(comm_dtype);
  SYMM_HOST_ASSERT(out_elem_bytes > 0, "Unsupported output_dtype in launch_reduce_owner");
  SYMM_HOST_ASSERT(comm_elem_bytes > 0, "Unsupported comm_dtype in launch_reduce_owner");

  ReduceOutputPtrs dev_output_ptrs{};
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(output_ptrs[static_cast<size_t>(g)] != nullptr, "Null output_ptr for group in launch_reduce_owner");
    dev_output_ptrs.ptr[g] = output_ptrs[static_cast<size_t>(g)];
  }
  const auto* slot_base_u8 = static_cast<const uint8_t*>(local_slot_base);

  const auto compute_grid_x = [&](size_t total_warps) -> uint32_t {
    const size_t needed_ctas = ceil_div(total_warps, static_cast<size_t>(kReduceOwnerWarpsPerBlock));
    return static_cast<uint32_t>(std::min<size_t>(std::max<size_t>(1, needed_ctas), static_cast<size_t>(max_ctas)));
  };

  ReduceOwnerGroupHints hints{};
  hints.tile_prefix[0] = 0;

  const auto kernel =
      pre_resolved != nullptr ? pre_resolved : resolve_reduce_owner_kernel(output_dtype, comm_dtype, lse_dtype, reduce_op, num_groups, acc_reduce, deterministic);

  if (reduce_op == SymmReduceOp::kSum || reduce_op == SymmReduceOp::kAvg) {
    const size_t vec_elems = static_cast<size_t>(reduce_owner_vec_elems_for_bytes(out_elem_bytes, comm_elem_bytes));
    const size_t warp_tile_vecs = reduce_owner_warp_tile_vecs_for_bytes(out_elem_bytes, comm_elem_bytes);
    for (int g = 0; g < num_groups; ++g) {
      const size_t ep = elems_per_token[static_cast<size_t>(g)];
      SYMM_HOST_ASSERT(ep > 0 && (ep % vec_elems) == 0, "elems_per_token[g] must be > 0 and divisible by 16-byte vector width");
      const size_t vecs = ep / vec_elems;
      hints.elems_per_token[g] = ep;
      hints.vecs_per_token[g] = vecs;
      hints.tile_prefix[g + 1] = hints.tile_prefix[g] + ceil_div(vecs, warp_tile_vecs);
      hints.group_base_units[g] = group_base_units[static_cast<size_t>(g)];
    }

    const uint32_t grid_x = compute_grid_x(out_num_tokens * hints.tile_prefix[num_groups]);
    constexpr size_t kSmemBytes = sizeof(ReduceOwnerSumAvgSmem<kReduceOwnerWarpsPerBlock>);
    static_assert(kSmemBytes <= 48 * 1024, "ReduceOwnerSumAvgSmem must fit within default 48 KiB dynamic shared memory");

    kernel->launch(
        stream,
        grid_x,
        kReduceOwnerThreads,
        kSmemBytes,
        d_splits,
        num_splits,
        d_entries,
        slot_base_u8,
        peer_ws_addrs,
        reduce_cta_done_counter,
        dev_output_ptrs,
        hints,
        out_num_tokens,
        buf_idx,
        slot_idx,
        self_rank,
        world_size,
        epoch);
    return;
  }

  SYMM_HOST_ASSERT(reduce_op == SymmReduceOp::kLse, "Unsupported SymmReduceOp in launch_reduce_owner");
  SYMM_HOST_ASSERT(output_lse_ptr != nullptr, "launch_reduce_owner LSE requires non-null output_lse_ptr");
  SYMM_HOST_ASSERT(num_heads >= 1 && num_heads <= kMaxLseHeads, "launch_reduce_owner LSE requires num_heads in [1, 128]");
  for (int g = 0; g < num_groups; ++g) {
    SYMM_HOST_ASSERT(
        head_dim >= 1 && elems_per_token[static_cast<size_t>(g)] == num_heads * head_dim, "launch_reduce_owner LSE requires elems_per_token == num_heads * head_dim");
    hints.elems_per_token[g] = elems_per_token[static_cast<size_t>(g)];
    hints.group_base_units[g] = group_base_units[static_cast<size_t>(g)];
  }

  const uint32_t grid_x = compute_grid_x(out_num_tokens * num_heads);
  const size_t smem_bytes = reduce_owner_lse_smem_bytes(out_elem_bytes);
  SYMM_HOST_ASSERT(smem_bytes <= 48 * 1024, "ReduceOwnerLseSmem must fit within default 48 KiB dynamic shared memory");

  kernel->launch(
      stream,
      grid_x,
      kReduceOwnerThreads,
      smem_bytes,
      d_splits,
      num_splits,
      d_entries,
      slot_base_u8,
      peer_ws_addrs,
      reduce_cta_done_counter,
      dev_output_ptrs,
      hints,
      output_lse_ptr,
      out_num_tokens,
      num_heads,
      head_dim,
      buf_idx,
      slot_idx,
      self_rank,
      world_size,
      epoch);
}

void launch_debug_wait(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms,
    const std::shared_ptr<JitKernel>& pre_resolved) {
  SYMM_HOST_ASSERT(count >= 0 && count <= kMaxLsaRanks, "launch_debug_wait requires count in [0, kMaxLsaRanks]");
  if (count == 0 || timeout_ms == 0) {
    return;
  }
  SYMM_HOST_ASSERT(addrs != nullptr && peer_ranks != nullptr, "launch_debug_wait requires non-null addrs and peer_ranks when count > 0");

  DebugWaitArgs args{};
  args.count = count;
  args.self_rank = self_rank;
  args.buf_idx = buf_idx;
  args.slot_idx = slot_idx;
  args.target_epoch = target_epoch;
  args.timeout_ms = timeout_ms;
  if (phase_name != nullptr) {
    std::strncpy(args.phase_name, phase_name, kDebugPhaseNameMaxBytes - 1);
    args.phase_name[kDebugPhaseNameMaxBytes - 1] = '\0';
  } else {
    std::strncpy(args.phase_name, "unknown", kDebugPhaseNameMaxBytes - 1);
  }

  for (int i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(addrs[i] != nullptr, "launch_debug_wait requires non-null signal address");
    args.addrs[i] = addrs[i];
    args.peer_ranks[i] = peer_ranks[i];
  }

  const auto kernel = pre_resolved != nullptr ? pre_resolved : resolve_debug_wait_kernel();
  kernel->launch(stream, 1u, kDebugWaitThreads, 0, args);
}

void launch_signal_wait_gate(
    cudaStream_t stream,
    const uint64_t* const* addrs,
    const int* peer_ranks,
    int count,
    int self_rank,
    int buf_idx,
    int slot_idx,
    const char* phase_name,
    uint64_t target_epoch,
    uint64_t timeout_ms,
    const std::shared_ptr<JitKernel>& pre_resolved) {
  SYMM_HOST_ASSERT(count >= 0 && count <= kMaxLsaRanks, "launch_signal_wait_gate requires count in [0, kMaxLsaRanks]");
  if (count == 0) {
    return;
  }
  if (timeout_ms > 0) {
    launch_debug_wait(stream, addrs, peer_ranks, count, self_rank, buf_idx, slot_idx, phase_name, target_epoch, timeout_ms, pre_resolved);
    return;
  }
  SYMM_HOST_ASSERT(addrs != nullptr, "launch_signal_wait_gate requires non-null addrs when count > 0");

  SignalWaitGateArgs gate_args{};
  gate_args.target_epoch = target_epoch;
  gate_args.count = count;
  for (int i = 0; i < count; ++i) {
    SYMM_HOST_ASSERT(addrs[i] != nullptr, "launch_signal_wait_gate requires non-null signal address");
    gate_args.addrs[i] = addrs[i];
  }

  const auto kernel = pre_resolved != nullptr ? pre_resolved : resolve_signal_wait_gate_kernel();
  kernel->launch(stream, 1u, kDebugWaitThreads, 0, gate_args);
}

} // namespace magi_attn_comm::grpcoll_symm
