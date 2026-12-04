# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Cross-node CP16 coverage for scheduled MSA with BF16 and optional Megatron QAT.

Run with ``RUN_MSA_CP16_TESTS=1`` under a 16-rank NCCL ``torchrun``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
import torch
import torch.distributed as dist
from magi_attn_extensions.MSA import (
    DEFAULT_MSA_PRECISION_ADAPTER,
    MsaConfig,
    MsaKernelBackend,
    MsaV1ScheduleOps,
    MsaV2ScheduleOps,
    calc_msa_scheduled,
    clear_cache,
    dispatch,
    make_magi_msa_key,
    undispatch,
)

from magi_attention.meta.solver.dispatch_solver import (
    DispatchConfig,
    MinHeapDispatchAlg,
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((32768, None), id="default"),
        pytest.param(
            (4096, DispatchConfig(chunk_size=256, alg=MinHeapDispatchAlg())),
            id="minheap",
        ),
    ],
)
def dispatch_case(request):
    return request.param


@pytest.fixture(scope="module")
def cp16_context() -> Iterator[tuple[int, torch.device, dist.ProcessGroup]]:
    if os.environ.get("RUN_MSA_CP16_TESTS") != "1":
        pytest.skip("set RUN_MSA_CP16_TESTS=1 and launch with torchrun")
    if int(os.environ.get("WORLD_SIZE", "1")) != 16:
        pytest.skip("the MSA CP16 test requires exactly 16 ranks")

    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    cp1_group, _ = dist.new_subgroups_by_enumeration(
        [[rank] for rank in range(16)],
        backend="nccl",
        group_desc="msa_qat_cp1_reference",
    )
    try:
        yield dist.get_rank(), device, cp1_group
    finally:
        clear_cache(cp1_group)
        dist.destroy_process_group(cp1_group)
        if initialized_here:
            dist.destroy_process_group()


def _basis(shape: tuple[int, ...], device: torch.device, offset: int) -> torch.Tensor:
    values = torch.arange(torch.tensor(shape).prod().item(), device=device)
    return (
        (((values + offset) % 31).float() - 15).div_(32).to(torch.bfloat16).view(shape)
    )


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.detach().float().reshape(-1)
    expected = expected.detach().float().reshape(-1)
    denominator = torch.linalg.vector_norm(actual) * torch.linalg.vector_norm(expected)
    return float((torch.dot(actual, expected) / denominator.clamp_min(1e-20)).item())


def _precision_adapter(backend: MsaKernelBackend, probability_mode: str):
    if probability_mode == "bf16":
        return DEFAULT_MSA_PRECISION_ADAPTER
    modes = (
        ("fp8", "nvfp4", "fp8", "nvfp4")
        if backend is MsaKernelBackend.MSAV1
        else ("fp8", "fp8", "fp8", "nvfp4")
    )
    qat = pytest.importorskip("megatron.core.qat.fp8_attention")
    return qat.MagiMsaQATPrecisionAdapter(modes, probability_mode=probability_mode)


def _keys(
    backend: MsaKernelBackend,
    group: dist.ProcessGroup,
    cp1_group: dist.ProcessGroup,
    total_tokens: int,
    dispatch_config: DispatchConfig | None,
):
    host_cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.int32)
    dispatch_kwargs = (
        {} if dispatch_config is None else {"dispatch_config": dispatch_config}
    )
    common = dict(
        kernel_backend=backend,
        softmax_scale=(128 if backend is MsaKernelBackend.MSAV1 else 256) ** -0.5,
        indexer_softmax_scale=128**-0.5,
        init_blocks=0 if backend is MsaKernelBackend.MSAV1 else 1,
        local_blocks=1 if backend is MsaKernelBackend.MSAV1 else 8,
        kl_loss_coeff=0.001,
        high_precision_reduce=True,
    )
    if backend is MsaKernelBackend.MSAV1:
        common.update(topk_blocks=16, kl_temperature=2.0, use_fp16_score=False)
    config = MsaConfig(**common)
    return (
        make_magi_msa_key(
            host_cu_seqlens,
            group,
            config=config,
            **dispatch_kwargs,
        ),
        make_magi_msa_key(
            host_cu_seqlens,
            cp1_group,
            config=config,
            **dispatch_kwargs,
        ),
    )


def _projection_ops(
    backend: MsaKernelBackend,
    device: torch.device,
    precision_adapter,
    recompute_qkv_rope: bool,
    recompute_sparse_attn: bool,
):
    if backend is MsaKernelBackend.MSAV1:
        index_q_basis = _basis((1, 4, 128), device, 1)
        index_k_basis = _basis((1, 1, 128), device, 2)
        q_basis = _basis((1, 64, 128), device, 3)
        k_basis = _basis((1, 4, 128), device, 4)
        v_basis = _basis((1, 4, 128), device, 5)

        def index_qk(hidden, _position_ids):
            scale = hidden.view(-1, 1, 1)
            return (scale * index_q_basis).contiguous(), (
                scale * index_k_basis
            ).contiguous()

        def sparse_qkv(hidden, _position_ids):
            scale = hidden.view(-1, 1, 1)
            return (
                (scale * q_basis).contiguous(),
                (scale * k_basis).contiguous(),
                (scale * v_basis).contiguous(),
            )

        return MsaV1ScheduleOps(
            index_qk=index_qk,
            sparse_qkv=sparse_qkv,
            output=lambda output: output.mean(dim=(1, 2)).unsqueeze(-1),
            recompute_qkv_rope=recompute_qkv_rope,
            recompute_sparse_attn=recompute_sparse_attn,
            precision_adapter=precision_adapter,
        )

    index_q_basis = _basis((1, 16, 128), device, 11)
    index_k_basis = _basis((1, 1, 128), device, 12)
    q_basis = _basis((1, 128, 256), device, 13)
    kv_basis = _basis((1, 1, 256), device, 14)

    def index_qk_v2(hidden, _position_ids):
        scale = hidden.view(-1, 1, 1)
        return (scale * index_q_basis).contiguous(), (
            scale * index_k_basis
        ).contiguous()

    def sparse_qk(hidden, _position_ids):
        scale = hidden.view(-1, 1, 1)
        return (scale * q_basis).contiguous(), (scale * kv_basis).contiguous()

    return MsaV2ScheduleOps(
        index_qk=index_qk_v2,
        sparse_qk=sparse_qk,
        output=lambda output: output.mean(dim=(1, 2)).unsqueeze(-1),
        recompute_qkv_rope=recompute_qkv_rope,
        recompute_sparse_attn=recompute_sparse_attn,
        precision_adapter=precision_adapter,
    )


_CASES = [
    pytest.param("bf16", False, False, id="bf16-retain"),
    pytest.param("bf16", True, False, id="bf16-recompute-qkv"),
    pytest.param("bf16", False, True, id="bf16-recompute-attn"),
    pytest.param("bf16", True, True, id="bf16-recompute-all"),
    pytest.param("", False, False, id="qat-bf16-p-retain"),
    pytest.param("fp8", False, False, id="qat-fp8-p-retain"),
    pytest.param("fp8", True, False, id="qat-fp8-p-recompute-qkv"),
    pytest.param("fp8", False, True, id="qat-fp8-p-recompute-attn"),
    pytest.param("fp8", True, True, id="qat-fp8-p-recompute-all"),
]


@pytest.fixture(scope="module", params=[MsaKernelBackend.MSAV1, MsaKernelBackend.MSAV2])
def backend_group(request, cp16_context, msa_nccl_options, dispatch_case):
    # A model's zero-CTA workspace capacity is fixed for the lifetime of its CP group.
    group = dist.new_group(backend="nccl", pg_options=msa_nccl_options)
    try:
        yield request.param, group, dispatch_case
    finally:
        clear_cache(group)
        dist.destroy_process_group(group)


@pytest.mark.parametrize(
    ("probability_mode", "recompute_qkv_rope", "recompute_sparse_attn"),
    _CASES,
)
def test_scheduled_qat_cp16_matches_cp1(
    cp16_context,
    backend_group,
    probability_mode,
    recompute_qkv_rope,
    recompute_sparse_attn,
):
    rank, device, cp1_group = cp16_context
    backend, group, (total_tokens, dispatch_config) = backend_group
    precision_adapter = _precision_adapter(backend, probability_mode)
    cp_key, reference_key = _keys(
        backend, group, cp1_group, total_tokens, dispatch_config
    )
    schedule_ops = _projection_ops(
        backend,
        device,
        precision_adapter,
        recompute_qkv_rope,
        recompute_sparse_attn,
    )

    global_hidden = (
        torch.linspace(-1.0, 1.0, total_tokens, device=device, dtype=torch.bfloat16)
        .unsqueeze(-1)
        .requires_grad_(True)
    )
    local_hidden = dispatch(global_hidden.detach(), cp_key).clone().requires_grad_(True)

    try:
        if backend is MsaKernelBackend.MSAV1:
            reference = calc_msa_scheduled(
                global_hidden, reference_key, schedule_ops=schedule_ops
            )
            local = calc_msa_scheduled(local_hidden, cp_key, schedule_ops=schedule_ops)
        else:
            reference = calc_msa_scheduled(
                global_hidden,
                reference_key,
                schedule_ops=schedule_ops,
            )
            local = calc_msa_scheduled(
                local_hidden,
                cp_key,
                schedule_ops=schedule_ops,
            )

        gathered_output = undispatch(local.output.detach(), cp_key)
        output_cosine = _cosine(gathered_output, reference.output)
        assert output_cosine >= 0.999, f"output cosine={output_cosine:.8f}"

        dout = _basis((total_tokens, 1), device, 21)
        reference.output.backward(dout)
        local.output.backward(dispatch(dout, cp_key))
        assert global_hidden.grad is not None and local_hidden.grad is not None
        gathered_hidden_grad = undispatch(local_hidden.grad, cp_key)
        hidden_cosine = _cosine(gathered_hidden_grad, global_hidden.grad)
        assert hidden_cosine >= 0.999, f"hidden cosine={hidden_cosine:.8f}"

        if rank == 0:
            print(
                "MSA QAT CP16/CP1",
                {
                    "backend": backend.value,
                    "probability_mode": probability_mode,
                    "recompute_qkv_rope": recompute_qkv_rope,
                    "recompute_sparse_attn": recompute_sparse_attn,
                    "output_cosine": output_cosine,
                    "hidden_cosine": hidden_cosine,
                },
                flush=True,
            )
    finally:
        dist.barrier(group=group)
