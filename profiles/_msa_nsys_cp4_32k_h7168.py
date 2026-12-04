# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from magi_attn_extensions.MSA import (
    MsaConfig,
    MsaV2ScheduleOps,
    calc_msa_scheduled,
    get_position_ids,
    make_magi_msa_key,
)

from magi_attention.env.comm import is_zero_cta_comm_enable
from magi_attention.meta.solver.dispatch_solver import (
    DispatchConfig,
    MinHeapDispatchAlg,
)

DOC_LENGTHS = (3584, 5120, 6144, 7680, 10240)
HIDDEN_SIZE = 7168
NUM_HEADS = 128
HEAD_DIM = 256
VALUE_DIM = 192
NUM_INDEX_HEADS = 16
INDEX_DIM = 128
ROTARY_PERCENT = 0.25
ROTARY_BASE = 10_000.0
RMS_NORM_EPS = 1e-5
WARMUP_ITERS = 2
PROFILE_ITERS = int(os.environ.get("MSA_PROFILE_ITERS", "5"))
USE_CUDA_PROFILER_API = os.environ.get(
    "MSA_USE_CUDA_PROFILER_API", "1"
).lower() not in {"", "0", "false", "no", "off"}


def _rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        rotary_dim = int(x.shape[-1] * ROTARY_PERCENT)
        half_rotary_dim = rotary_dim // 2
        inv_freq = 1.0 / (
            ROTARY_BASE
            ** (
                torch.arange(
                    half_rotary_dim,
                    device=x.device,
                    dtype=torch.float32,
                )
                / half_rotary_dim
            )
        )
        angles = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1).unsqueeze(1)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1).unsqueeze(1)

        x_rotary = x[..., :rotary_dim]
        x_rotated_half = torch.cat(
            (
                -x_rotary[..., half_rotary_dim:],
                x_rotary[..., :half_rotary_dim],
            ),
            dim=-1,
        )
        rotated = (x_rotary.float() * cos + x_rotated_half.float() * sin).to(x.dtype)
        return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)

    q = F.rms_norm(
        q.float(),
        (q.shape[-1],),
        q_norm_weight.float(),
        eps=RMS_NORM_EPS,
    ).to(q.dtype)
    k = F.rms_norm(
        k.float(),
        (k.shape[-1],),
        k_norm_weight.float(),
        eps=RMS_NORM_EPS,
    ).to(k.dtype)
    return apply_rope(q), apply_rope(k)


class _QkProjection(torch.nn.Module):
    def __init__(
        self,
        weight: torch.nn.Parameter,
        q_norm_weight: torch.nn.Parameter,
        k_norm_weight: torch.nn.Parameter,
        num_q_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.q_norm_weight = q_norm_weight
        self.k_norm_weight = k_norm_weight
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim

    def forward(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected = hidden @ self.weight
        q_width = self.num_q_heads * self.head_dim
        q = (
            projected[:, :q_width]
            .contiguous()
            .view(
                -1,
                self.num_q_heads,
                self.head_dim,
            )
        )
        k = projected[:, q_width:].contiguous().view(-1, 1, self.head_dim)
        return _rmsnorm_rope(
            q,
            k,
            position_ids,
            self.q_norm_weight,
            self.k_norm_weight,
        )


def main() -> None:
    zero_cta_enabled = is_zero_cta_comm_enable()
    if zero_cta_enabled:
        options = dist.ProcessGroupNCCL.Options()
        options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        dist.init_process_group("nccl", pg_options=options)
    else:
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    group = dist.group.WORLD

    cu_seqlens = [0]
    for length in DOC_LENGTHS:
        cu_seqlens.append(cu_seqlens[-1] + length)

    key = make_magi_msa_key(
        cu_seqlens,
        group,
        config=MsaConfig(
            softmax_scale=HEAD_DIM**-0.5,
            indexer_softmax_scale=INDEX_DIM**-0.5,
            init_blocks=1,
            local_blocks=8,
            kl_loss_coeff=0.01,
            lse_loss_coeff=1.0,
            deterministic=False,
        ),
        dispatch_config=DispatchConfig(
            chunk_size=512,
            uneven_shard=False,
            alg=MinHeapDispatchAlg(),
        ),
    )
    local_tokens = get_position_ids(key).numel()

    def make_parameter(*shape: int) -> torch.nn.Parameter:
        parameter = torch.nn.Parameter(
            torch.empty(shape, dtype=torch.bfloat16, device=device)
        )
        torch.nn.init.normal_(parameter, mean=0.0, std=0.02)
        return parameter

    index_qk_weight = make_parameter(
        HIDDEN_SIZE,
        (NUM_INDEX_HEADS + 1) * INDEX_DIM,
    )
    sparse_qk_weight = make_parameter(
        HIDDEN_SIZE,
        NUM_HEADS * HEAD_DIM + HEAD_DIM,
    )
    output_weight = make_parameter(NUM_HEADS * VALUE_DIM, HIDDEN_SIZE)
    index_q_norm_weight = make_parameter(INDEX_DIM)
    index_k_norm_weight = make_parameter(INDEX_DIM)
    sparse_q_norm_weight = make_parameter(HEAD_DIM)
    sparse_k_norm_weight = make_parameter(HEAD_DIM)
    parameters = (
        index_qk_weight,
        sparse_qk_weight,
        output_weight,
        index_q_norm_weight,
        index_k_norm_weight,
        sparse_q_norm_weight,
        sparse_k_norm_weight,
    )

    alpha = torch.nn.Parameter(
        torch.zeros(NUM_INDEX_HEADS, dtype=torch.float32, device=device)
    )
    beta = torch.nn.Parameter(
        torch.ones(NUM_INDEX_HEADS, dtype=torch.float32, device=device)
    )

    project_index_qk = torch.compile(
        _QkProjection(
            index_qk_weight,
            index_q_norm_weight,
            index_k_norm_weight,
            NUM_INDEX_HEADS,
            INDEX_DIM,
        ),
        fullgraph=True,
        dynamic=False,
    )
    project_qk = torch.compile(
        _QkProjection(
            sparse_qk_weight,
            sparse_q_norm_weight,
            sparse_k_norm_weight,
            NUM_HEADS,
            HEAD_DIM,
        ),
        fullgraph=True,
        dynamic=False,
    )

    def output(attention_output: torch.Tensor) -> torch.Tensor:
        return attention_output.reshape(local_tokens, -1) @ output_weight

    hidden_base = torch.randn(
        local_tokens,
        HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )
    dout = torch.randn_like(hidden_base)
    position_ids = get_position_ids(key)

    # MSA detaches the index hidden input without enabling its dgrad, while the
    # sparse projection must return hidden dgrad.  The capture samples must use
    # the same requires_grad states as the live scheduled callbacks.
    index_hidden_sample = hidden_base.detach()
    sparse_hidden_sample = hidden_base.detach().requires_grad_(True)
    project_index_qk, project_qk = torch.cuda.make_graphed_callables(
        (project_index_qk, project_qk),
        (
            (index_hidden_sample, position_ids),
            (sparse_hidden_sample, position_ids),
        ),
        num_warmup_iters=3,
    )
    del index_hidden_sample, sparse_hidden_sample

    schedule_ops = MsaV2ScheduleOps(
        index_qk=project_index_qk,
        sparse_qk=project_qk,
        output=output,
    )

    def run_iteration() -> None:
        hidden = hidden_base.detach().requires_grad_(True)
        result = calc_msa_scheduled(
            hidden,
            key,
            schedule_ops=schedule_ops,
            alpha=alpha,
            beta=beta,
        )
        result.output.backward(dout)

    # Warm both the first grad allocation and the steady-state accumulation
    # path before cudaProfilerStart(), so neither iteration enters the report.
    for _ in range(WARMUP_ITERS):
        run_iteration()
    for parameter in (*parameters, alpha, beta):
        assert parameter.grad is not None
        parameter.grad.zero_()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    if USE_CUDA_PROFILER_API:
        torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push(
        f"rank{rank}:msa_cp4_seq32768_docs5_h7168_iters{PROFILE_ITERS}"
    )
    torch.cuda.nvtx.range_push(f"rank{rank}:profile:forward_backward")
    for iteration in range(PROFILE_ITERS):
        torch.cuda.nvtx.range_push(f"rank{rank}:iteration:{iteration}")
        run_iteration()
        torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    if USE_CUDA_PROFILER_API:
        torch.cuda.cudart().cudaProfilerStop()

    dist.barrier(group=group)
    if rank == 0:
        print(
            {
                "total_tokens": cu_seqlens[-1],
                "doc_lengths": DOC_LENGTHS,
                "hidden_size": HIDDEN_SIZE,
                "local_tokens": local_tokens,
                "projection_cudagraphs": True,
                "comm_backend": "zero_cta" if zero_cta_enabled else "a2av",
                "cuda_profiler_api": USE_CUDA_PROFILER_API,
                "warmup_iterations": WARMUP_ITERS,
                "profile_iterations": PROFILE_ITERS,
            },
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
