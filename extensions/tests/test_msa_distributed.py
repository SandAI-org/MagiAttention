# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from magi_attn_extensions.MSA import (
    MsaBackwardHandle,
    MsaConfig,
    MsaKernelBackend,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    calc_msa,
    calc_msa_scheduled,
    clear_cache,
    dispatch,
    get_position_ids,
    make_magi_msa_key,
    undispatch,
)
from magi_attn_extensions.MSA.comm import (
    group_cast_required_k,
    launch_group_cast_required_k,
    launch_group_reduce_required_dk,
    wait_group_cast_required_k,
    wait_group_reduce_required_dk,
)
from magi_attn_extensions.MSA.runtime import get_runtime_mgr

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.meta.solver.dispatch_solver import (
    DispatchConfig,
    MinHeapDispatchAlg,
)

_MIN_COSINE_SIMILARITY = 0.99999
_RMS_NORM_EPS = 1e-5
_ROTARY_PERCENT = 0.25
_ROTARY_BASE = 10_000.0


def _torch_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the model's Q/K RMSNorm and non-interleaved RoPE in PyTorch."""

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        rotary_dim = int(x.shape[-1] * _ROTARY_PERCENT)
        assert rotary_dim % 2 == 0
        half_rotary_dim = rotary_dim // 2
        inv_freq = 1.0 / (
            _ROTARY_BASE
            ** (
                torch.arange(half_rotary_dim, device=x.device, dtype=torch.float32)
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
        eps=_RMS_NORM_EPS,
    ).to(q.dtype)
    k = F.rms_norm(
        k.float(),
        (k.shape[-1],),
        k_norm_weight.float(),
        eps=_RMS_NORM_EPS,
    ).to(k.dtype)
    return apply_rope(q), apply_rope(k)


_torch_compiled_rmsnorm_rope = torch.compile(
    _torch_rmsnorm_rope,
    fullgraph=True,
    dynamic=False,
)


def _cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual_float = actual.detach().float().reshape(-1)
    expected_float = expected.detach().float().reshape(-1)
    numerator = torch.dot(actual_float, expected_float)
    denominator = torch.linalg.vector_norm(actual_float) * torch.linalg.vector_norm(
        expected_float
    )
    return float((numerator / denominator.clamp_min(1e-20)).item())


def _has_noncontiguous_same_doc_fragment(key) -> bool:
    slices = get_runtime_mgr(key).attn_solver.bucket_this_rank.attn_slices
    by_doc: dict[int, list] = {}
    for attn_slice in slices:
        assert attn_slice.q_range is not None and attn_slice.k_range is not None
        by_doc.setdefault(attn_slice.k_range.start, []).append(attn_slice.q_range)
    return any(
        left.end < right.start
        for ranges in by_doc.values()
        for left, right in zip(ranges, ranges[1:])
    )


def _has_shared_doc_fragments(key) -> bool:
    """True when some document contributes more than one local Q fragment
    (the layout that activates MSA v1's shared-K fragment machinery)."""
    slices = get_runtime_mgr(key).attn_solver.bucket_this_rank.attn_slices
    docs: dict[int, int] = {}
    for attn_slice in slices:
        assert attn_slice.k_range is not None
        docs[attn_slice.k_range.start] = docs.get(attn_slice.k_range.start, 0) + 1
    return any(count > 1 for count in docs.values())


def _make_prefix_tree_mask(host_cu_seqlens: torch.Tensor) -> dict:
    # Every response sees the shared first document and its own causal suffix,
    # but never a sibling response.
    boundaries = host_cu_seqlens.tolist()
    doc_ranges = list(zip(boundaries, boundaries[1:]))
    return dict(
        q_ranges=AttnRanges.from_ranges(doc_ranges + doc_ranges[1:]),
        k_ranges=AttnRanges.from_ranges(
            doc_ranges + [doc_ranges[0]] * (len(doc_ranges) - 1)
        ),
        attn_mask_type=(AttnMaskType.CAUSAL,) * len(doc_ranges)
        + (AttnMaskType.FULL,) * (len(doc_ranges) - 1),
    )


@pytest.fixture
def msa_a2av(monkeypatch):
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "0")


@pytest.fixture(scope="module")
def msa_deterministic_context() -> Iterator[tuple[torch.device, dist.ProcessGroup]]:
    """Own a CUDA communicator, including a file rendezvous outside torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2, 4):
        pytest.skip("MSA deterministic training supports test world sizes 1, 2, and 4")
    if world_size > 1 and os.environ.get("RUN_MSA_DISTRIBUTED_TESTS") != "1":
        pytest.skip("set RUN_MSA_DISTRIBUTED_TESTS=1 and launch with torchrun")
    if not torch.cuda.is_available():
        pytest.skip("MSA deterministic training requires CUDA")

    previous_device = torch.cuda.current_device()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    initialized_here = not dist.is_initialized()
    with tempfile.TemporaryDirectory(prefix="msa_deterministic_") as rendezvous:
        group = None
        try:
            if initialized_here:
                if world_size == 1:
                    dist.init_process_group(
                        "nccl",
                        init_method=f"file://{rendezvous}/rendezvous",
                        rank=0,
                        world_size=1,
                    )
                else:
                    dist.init_process_group("nccl")
            assert dist.get_world_size() == world_size
            # A dedicated group lets cleanup leave any preexisting runtimes intact.
            group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
            yield device, group
        finally:
            if group is not None:
                clear_cache(group)
                dist.destroy_process_group(group)
            if initialized_here and dist.is_initialized():
                dist.destroy_process_group()
            torch.cuda.set_device(previous_device)


@pytest.mark.parametrize(
    "high_precision_reduce", [False, True], ids=["bf16_reduce", "fp32_reduce"]
)
@pytest.mark.parametrize(
    "execution", ["serial", "normal", "prefetch", "core_recompute"]
)
@pytest.mark.usefixtures("msa_a2av")
def test_msav1_deterministic_training_repeatable(
    msa_deterministic_context: tuple[torch.device, dist.ProcessGroup],
    high_precision_reduce: bool,
    execution: str,
) -> None:
    """Real BF16 V1 kernels must repeat O and all five KL-enabled gradients exactly.

    Run directly with pytest on one GPU, or with torchrun on two/four GPUs and
    RUN_MSA_DISTRIBUTED_TESTS=1. Equality is within a fixed CP configuration,
    not between different CP sizes or reduction precisions.
    """
    device, group = msa_deterministic_context
    total_tokens = 4096  # 32 sparse blocks: causal queries eventually exceed TopK=16.
    key = make_magi_msa_key(
        (0, total_tokens),
        group,
        config=MsaConfig(
            kernel_backend=MsaKernelBackend.MSAV1,
            deterministic=True,
            high_precision_reduce=high_precision_reduce,
            softmax_scale=128**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            topk_blocks=16,
            kl_loss_coeff=0.01,
            kl_temperature=2.0,
            use_fp16_score=False,
        ),
        dispatch_config=DispatchConfig(
            chunk_size=256,
            uneven_shard=False,
            alg=MinHeapDispatchAlg(),
        ),
    )
    if dist.get_world_size(group) > 1:
        has_fragments = torch.tensor(
            int(_has_shared_doc_fragments(key)), dtype=torch.int32, device=device
        )
        dist.all_reduce(has_fragments, op=dist.ReduceOp.MIN, group=group)
        assert (
            has_fragments.item() == 1
        ), "each CP rank must exercise shared-K fragments"

    generator = torch.Generator(device=device).manual_seed(4321)
    # Correlated projections expose cancellation-sensitive KL dindex_k changes
    # from nondeterministically ordered shared-document CSR fragments.
    global_hidden = torch.randn(
        total_tokens, 32, dtype=torch.bfloat16, device=device, generator=generator
    )
    operands = {}
    for name, heads in (
        ("q", 64),
        ("k", 4),
        ("v", 4),
        ("index_q", 4),
        ("index_k", 1),
    ):
        weight = (
            torch.randn(
                32,
                heads * 128,
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.05
        )
        projected = (global_hidden @ weight).view(total_tokens, heads, 128)
        operands[name] = dispatch(projected, key).clone()
    dout = dispatch(
        0.1
        * torch.randn(
            total_tokens,
            64,
            128,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        ),
        key,
    )
    reference = None
    for repeat in range(6):
        leaves = {
            name: tensor.detach().clone().requires_grad_()
            for name, tensor in operands.items()
        }
        handles: list[MsaBackwardHandle] = []
        core_callbacks: list[Callable[[], torch.Tensor]] = []
        if execution == "serial":
            output = calc_msa(MsaV1Inputs(**leaves), key).output
        else:
            # Unit activations make these real differentiable projections expose
            # all five operand gradients, without adding unrelated GEMM reductions.
            hidden = torch.ones(
                leaves["q"].shape[0],
                1,
                1,
                dtype=torch.bfloat16,
                device=device,
                requires_grad=True,
            )
            recompute = execution == "core_recompute"
            output = calc_msa_scheduled(
                hidden,
                key,
                schedule_ops=MsaV1ScheduleOps(
                    index_qk=lambda h, p: (
                        leaves["index_q"] * h,
                        leaves["index_k"] * h,
                    ),
                    sparse_qkv=lambda h, p: tuple(
                        leaves[name] * h for name in ("q", "k", "v")
                    ),
                    output=lambda attention_output: attention_output,
                    recompute_qkv_rope=recompute,
                    recompute_sparse_attn=recompute,
                    backward_handle_callback=(
                        handles.append
                        if execution in ("prefetch", "core_recompute")
                        else None
                    ),
                    register_core_recompute=(
                        core_callbacks.append if recompute else None
                    ),
                ),
            ).output
            if recompute:
                (replay_core,) = core_callbacks
                replayed = replay_core()
                assert torch.equal(
                    replayed.contiguous().view(torch.uint8),
                    output.detach().contiguous().view(torch.uint8),
                ), "core replay changed O"
                assert replay_core() is replayed
            if handles:
                (handle,) = handles
                handle.prefetch_stage_recompute()
                handle.prefetch_stage_kl_backward()
                assert all(tensor.grad is None for tensor in leaves.values())
        output.backward(dout)
        actual = {"output": output.detach().clone()}
        for name, tensor in leaves.items():
            assert tensor.grad is not None, f"missing {name} gradient"
            actual[f"d{name}"] = tensor.grad.detach().clone()
        for name, tensor in actual.items():
            assert torch.isfinite(tensor).all(), f"nonfinite {name}"
            assert torch.count_nonzero(tensor).item() > 0, f"vacuous zero {name}"
            if reference is not None:
                assert torch.equal(
                    tensor.contiguous().view(torch.uint8),
                    reference[name].contiguous().view(torch.uint8),
                ), (
                    f"{name} changed on repeat {repeat}: {execution=}, "
                    f"{high_precision_reduce=}, cp={dist.get_world_size(group)}"
                )
        if reference is None:
            reference = actual


@pytest.fixture(scope="module")
def msa_cp4_context() -> (
    Iterator[tuple[int, torch.device, dist.ProcessGroup, dist.ProcessGroup]]
):
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("the MSA distributed tests require exactly four ranks")

    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    group = dist.group.WORLD
    cp1_group, _ = dist.new_subgroups_by_enumeration(
        [[rank] for rank in range(dist.get_world_size())],
        backend="nccl",
        group_desc="msa_cp1_reference",
    )
    assert isinstance(cp1_group, dist.ProcessGroup)

    try:
        yield local_rank, device, group, cp1_group
    finally:
        if initialized_here:
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def msa_cp4_zero_cta_group(
    msa_cp4_context: tuple[
        int,
        torch.device,
        dist.ProcessGroup,
        dist.ProcessGroup,
    ],
) -> Iterator[dist.ProcessGroup]:
    """Provide a dedicated ZERO-policy communicator for MSA regression tests."""

    _, _, coordination_group, _ = msa_cp4_context
    options = dist.ProcessGroupNCCL.Options()
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    zero_cta_group = dist.new_group(
        ranks=list(range(dist.get_world_size(coordination_group))),
        backend="nccl",
        pg_options=options,
    )
    try:
        yield zero_cta_group
    finally:
        clear_cache(zero_cta_group)
        dist.destroy_process_group(zero_cta_group)


@pytest.mark.skipif(
    os.environ.get("RUN_MSA_DISTRIBUTED_TESTS") != "1",
    reason="set RUN_MSA_DISTRIBUTED_TESTS=1 and launch with torchrun",
)
@pytest.mark.usefixtures("msa_a2av")
def test_msa_group_collective_full_layout_and_symmetric_reduce_cp4(
    msa_cp4_context: tuple[
        int,
        torch.device,
        dist.ProcessGroup,
        dist.ProcessGroup,
    ],
) -> None:
    local_rank, device, group, _ = msa_cp4_context

    try:
        cu_seqlens = (0, 1536, 3328, 4608, 6656, 8192)
        key = make_magi_msa_key(
            cu_seqlens,
            group,
            config=MsaConfig(
                softmax_scale=256**-0.5,
                indexer_softmax_scale=128**-0.5,
                init_blocks=0,
                local_blocks=1,
                kl_loss_coeff=0.0,
                kernel_backend=MsaKernelBackend.MSAV1,
            ),
            dispatch_config=DispatchConfig(
                chunk_size=512,
                uneven_shard=False,
                alg=MinHeapDispatchAlg(),
            ),
        )
        runtime_mgr = get_runtime_mgr(key)
        runtime = runtime_mgr.msa_attn_runtime

        global_ids = torch.arange(cu_seqlens[-1], device=device)
        local_ids = dispatch(global_ids, key)
        required_ids = group_cast_required_k(
            local_ids,
            runtime.comm_meta,
            runtime.index_k_collective_arg,
            group,
        )
        expected_ids = torch.tensor(
            [
                token
                for required_range in runtime_mgr.attn_solver.required_k_ranges_this_rank
                for token in range(required_range.start, required_range.end)
            ],
            dtype=required_ids.dtype,
            device=device,
        )
        assert torch.equal(required_ids, expected_ids)

        global_bf16 = torch.stack(
            (global_ids.to(torch.bfloat16), global_ids.neg().to(torch.bfloat16)),
            dim=-1,
        )
        required_bf16 = group_cast_required_k(
            dispatch(global_bf16, key),
            runtime.comm_meta,
            runtime.index_k_collective_arg,
            group,
        )
        assert required_bf16.dtype == torch.bfloat16
        assert torch.equal(required_bf16, global_bf16[expected_ids])

        global_fp8 = (
            global_ids.remainder(31).to(torch.bfloat16).sub_(15).to(torch.float8_e4m3fn)
        )
        required_fp8 = group_cast_required_k(
            dispatch(global_fp8, key),
            runtime.comm_meta,
            runtime.index_k_collective_arg,
            group,
        )
        assert required_fp8.dtype == torch.float8_e4m3fn
        assert required_fp8.untyped_storage().nbytes() == required_fp8.numel()
        assert torch.equal(
            required_fp8.view(torch.uint8),
            global_fp8[expected_ids].view(torch.uint8),
        )

        packed_collective_arg = runtime.kv_collective_arg
        assert packed_collective_arg is not None
        packed_required_ids = wait_group_cast_required_k(
            launch_group_cast_required_k(
                torch.cat((local_ids, local_ids + cu_seqlens[-1])),
                runtime.comm_meta,
                packed_collective_arg,
                group,
                packed_times=2,
            )
        )
        packed_k_ids, packed_v_ids = packed_required_ids.chunk(2)
        assert torch.equal(packed_k_ids, expected_ids)
        assert torch.equal(packed_v_ids, expected_ids + cu_seqlens[-1])

        required_grad = torch.full(
            (runtime.comm_meta.calc_kv_tokens, 1),
            float(local_rank + 1),
            dtype=torch.bfloat16,
            device=device,
        )
        reduce_work = launch_group_reduce_required_dk(
            required_grad,
            runtime.comm_meta,
            runtime.index_k_collective_arg,
            group,
        )
        assert reduce_work.output.dtype == torch.bfloat16
        local_grad = wait_group_reduce_required_dk(reduce_work)
        assert local_grad.dtype == torch.bfloat16
        local_global_ids = [
            token
            for token_range in runtime_mgr.dispatch_meta_k.host_ranges_per_rank[
                local_rank
            ]
            for token in range(token_range.start, token_range.end)
        ]
        # Derive consumer prefixes directly from the shared native buckets.
        required_per_consumer = []
        for bucket in runtime_mgr.attn_solver.bucket_per_rank:
            max_end_per_doc: dict[int, int] = {}
            for attn_slice in bucket.attn_slices:
                assert attn_slice.k_range is not None
                max_end_per_doc[attn_slice.k_range.start] = max(
                    max_end_per_doc.get(
                        attn_slice.k_range.start,
                        attn_slice.k_range.start,
                    ),
                    attn_slice.k_range.end,
                )
            required_per_consumer.append(tuple(sorted(max_end_per_doc.items())))
        expected_grad = torch.tensor(
            [
                sum(
                    consumer + 1
                    for consumer, required_docs in enumerate(required_per_consumer)
                    if any(
                        doc_begin <= token < doc_end
                        for doc_begin, doc_end in required_docs
                    )
                )
                for token in local_global_ids
            ],
            dtype=torch.bfloat16,
            device=device,
        ).unsqueeze(1)
        assert torch.equal(local_grad, expected_grad)

        packed_local_grad = wait_group_reduce_required_dk(
            launch_group_reduce_required_dk(
                torch.cat((required_grad, required_grad * 2)),
                runtime.comm_meta,
                packed_collective_arg,
                group,
                packed_times=2,
            )
        )
        packed_dk, packed_dv = packed_local_grad.chunk(2)
        assert torch.equal(packed_dk, expected_grad)
        assert torch.equal(packed_dv, expected_grad * 2)
    finally:
        dist.barrier(group=group)


@pytest.mark.skipif(
    os.environ.get("RUN_MSA_DISTRIBUTED_TESTS") != "1",
    reason="set RUN_MSA_DISTRIBUTED_TESTS=1 and launch with torchrun",
)
@pytest.mark.parametrize(
    ("tree_mask", "compression"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["causal", "tree", "causal-softmax_pool", "tree-softmax_pool"],
)
@pytest.mark.usefixtures("msa_a2av")
def test_msav2_deterministic_cp4_8k_native_dispatch_matches_cp1(
    msa_cp4_context: tuple[
        int,
        torch.device,
        dist.ProcessGroup,
        dist.ProcessGroup,
    ],
    tree_mask: bool,
    compression: bool,
) -> None:
    local_rank, device, group, cp1_group = msa_cp4_context

    try:
        doc_lengths = (1280, 3584, 1792, 512, 1024)
        total_tokens = sum(doc_lengths)
        host_cu_seqlens = torch.tensor(
            [0, *torch.tensor(doc_lengths).cumsum(0).tolist()],
            dtype=torch.int32,
        )
        used_q = (1152, 3456, 1664, 384, 896)
        seqused_q = torch.tensor(used_q, dtype=torch.int32)
        dispatch_config = DispatchConfig(
            chunk_size=512,
            uneven_shard=False,
            alg=MinHeapDispatchAlg(),
        )
        config = MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=1,
            local_blocks=9,
            kl_loss_coeff=0.01,
            deterministic=True,
        )
        mask_kwargs = _make_prefix_tree_mask(host_cu_seqlens) if tree_mask else {}
        cp_key = make_magi_msa_key(
            host_cu_seqlens,
            group,
            config=config,
            dispatch_config=dispatch_config,
            seqused_q=seqused_q,
            **mask_kwargs,
        )
        reference_key = make_magi_msa_key(
            host_cu_seqlens,
            cp1_group,
            config=config,
            dispatch_config=dispatch_config,
            seqused_q=seqused_q,
            **mask_kwargs,
        )
        for key in (cp_key, reference_key):
            runtime = get_runtime_mgr(key).msa_attn_runtime
            assert (runtime.backend_state.tree_indexer_plan is not None) == tree_mask

        local_has_noncontiguous = torch.tensor(
            int(_has_noncontiguous_same_doc_fragment(cp_key)),
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(local_has_noncontiguous, op=dist.ReduceOp.MAX, group=group)
        assert local_has_noncontiguous.item() == 1

        global_token_ids = torch.arange(total_tokens, device=device)
        global_position_ids = torch.cat(
            [
                torch.arange(length, device=device)
                + (doc_lengths[0] if tree_mask and i > 0 else 0)
                for i, length in enumerate(doc_lengths)
            ]
        )
        global_valid_q_mask = torch.cat(
            [
                torch.arange(length, device=device) < used
                for length, used in zip(doc_lengths, used_q)
            ]
        )
        local_token_ids = dispatch(global_token_ids, cp_key)
        assert local_token_ids.numel() == total_tokens // 4
        assert torch.equal(
            get_position_ids(cp_key),
            dispatch(global_position_ids, cp_key),
        )
        assert torch.equal(undispatch(local_token_ids, cp_key), global_token_ids)

        torch.manual_seed(100)
        global_q = torch.randn(
            total_tokens,
            128,
            256,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        global_shared_kv = torch.randn(
            total_tokens,
            1,
            256,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        global_index_q = torch.randn(
            total_tokens,
            16,
            128,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        global_index_k = torch.randn(
            total_tokens,
            1,
            128,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        q = dispatch(global_q.detach(), cp_key).clone().requires_grad_(True)
        shared_kv = (
            dispatch(global_shared_kv.detach(), cp_key).clone().requires_grad_(True)
        )
        index_q = dispatch(global_index_q.detach(), cp_key).clone().requires_grad_(True)
        index_k = dispatch(global_index_k.detach(), cp_key).clone().requires_grad_(True)

        if compression:
            key_compress = pytest.importorskip(
                "megatron.core.transformer.experimental_attention_variant.sparse_ops.key_compress"
            )
            softmax_pool_compact = key_compress.softmax_pool_compact
            torch_softmax_pool_compact = key_compress.torch_softmax_pool_compact

            global_pool_query = torch.nn.Parameter(
                torch.randn(1, 128, device=device, dtype=torch.float32) * 0.02
            )
            pool_query = torch.nn.Parameter(global_pool_query.detach().clone())

            def scheduled_output(key, qi, ki, sparse_q, kv, compress):
                hidden = torch.zeros(
                    qi.shape[0],
                    1,
                    device=device,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                return calc_msa_scheduled(
                    hidden,
                    key,
                    schedule_ops=MsaV2ScheduleOps(
                        index_qk=lambda x, p: (qi.clone(), ki.clone()),
                        sparse_qk=lambda x, p: (sparse_q.clone(), kv.clone()),
                        output=lambda x: x.clone(),
                        index_k_compress=compress,
                        recompute_sparse_attn=True,
                    ),
                ).output

            # The CP1 reference pools with the eager kernel over the original
            # document boundaries; the CP run pools each rank's gathered
            # required-K with the Triton one.
            reference_output = scheduled_output(
                reference_key,
                global_index_q,
                global_index_k,
                global_q,
                global_shared_kv,
                lambda keys, context: torch_softmax_pool_compact(
                    keys,
                    global_pool_query,
                    4,
                    block_size=16,
                    layout=context,
                ),
            )
            local_output = scheduled_output(
                cp_key,
                index_q,
                index_k,
                q,
                shared_kv,
                lambda keys, context: softmax_pool_compact(
                    keys, pool_query, 4, block_size=16, layout=context
                ),
            )
        else:
            reference_output = calc_msa(
                MsaV2Inputs(
                    q=global_q,
                    shared_kv=global_shared_kv,
                    index_q=global_index_q,
                    index_k=global_index_k,
                ),
                reference_key,
            ).output
            local_output = calc_msa(
                MsaV2Inputs(
                    q=q,
                    shared_kv=shared_kv,
                    index_q=index_q,
                    index_k=index_k,
                ),
                cp_key,
            ).output
        assert local_output.shape == (total_tokens // 4, 128, 192)
        cp4_output = undispatch(local_output.detach(), cp_key)
        output_cosine = _cosine_similarity(
            cp4_output[global_valid_q_mask],
            reference_output[global_valid_q_mask],
        )
        assert (
            output_cosine >= _MIN_COSINE_SIMILARITY
        ), f"output cosine={output_cosine:.8f}"

        torch.manual_seed(200)
        global_dout = torch.randn_like(reference_output)
        global_dout.masked_fill_(~global_valid_q_mask[:, None, None], 0)
        reference_output.backward(global_dout)
        local_output.backward(dispatch(global_dout, cp_key))

        gradient_cosines = {}
        for name, local_tensor, reference_tensor in (
            ("dq", q, global_q),
            ("dshared_kv", shared_kv, global_shared_kv),
            ("dindex_q", index_q, global_index_q),
            ("dindex_k", index_k, global_index_k),
        ):
            assert local_tensor.grad is not None and reference_tensor.grad is not None
            expected_local = dispatch(reference_tensor.grad, cp_key)
            gradient_cosines[name] = _cosine_similarity(
                local_tensor.grad,
                expected_local,
            )
            assert (
                gradient_cosines[name] >= _MIN_COSINE_SIMILARITY
            ), f"{name} cosine={gradient_cosines[name]:.8f}"

        if compression:
            dist.all_reduce(pool_query.grad, group=group)
            gradient_cosines["dpool_query"] = _cosine_similarity(
                pool_query.grad, global_pool_query.grad
            )
            assert gradient_cosines["dpool_query"] >= _MIN_COSINE_SIMILARITY

        if local_rank == 0:
            print(
                "MSA CP4/CP1 cosine:",
                {
                    "output": output_cosine,
                    **gradient_cosines,
                },
                flush=True,
            )
    finally:
        dist.barrier(group=group)


@pytest.mark.skipif(
    os.environ.get("RUN_MSA_DISTRIBUTED_TESTS") != "1",
    reason="set RUN_MSA_DISTRIBUTED_TESTS=1 and launch with torchrun",
)
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("tree_mask", [False, True], ids=["causal", "tree"])
@pytest.mark.usefixtures("msa_a2av")
def test_msav1_cp4_8k_native_dispatch_matches_cp1(
    msa_cp4_context: tuple[
        int,
        torch.device,
        dist.ProcessGroup,
        dist.ProcessGroup,
    ],
    deterministic: bool,
    tree_mask: bool,
) -> None:
    """MSA v1 CP4 vs CP1 with balanced shared-K fragments and prefix trees."""
    local_rank, device, group, cp1_group = msa_cp4_context

    try:
        doc_lengths = (1280, 3584, 1792, 512, 1024)
        total_tokens = sum(doc_lengths)
        host_cu_seqlens = torch.tensor(
            [0, *torch.tensor(doc_lengths).cumsum(0).tolist()],
            dtype=torch.int32,
        )
        used_q = (1152, 3456, 1664, 384, 896)
        seqused_q = torch.tensor(used_q, dtype=torch.int32)
        dispatch_config = DispatchConfig(
            chunk_size=512,
            uneven_shard=False,
            alg=MinHeapDispatchAlg(),
        )
        config = MsaConfig(
            softmax_scale=128**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.01,
            kernel_backend=MsaKernelBackend.MSAV1,
            topk_blocks=16,
            kl_temperature=2.0,
            use_fp16_score=False,
            deterministic=deterministic,
        )
        mask_kwargs = _make_prefix_tree_mask(host_cu_seqlens) if tree_mask else {}
        cp_key = make_magi_msa_key(
            host_cu_seqlens,
            group,
            config=config,
            dispatch_config=dispatch_config,
            seqused_q=seqused_q,
            **mask_kwargs,
        )
        reference_key = make_magi_msa_key(
            host_cu_seqlens,
            cp1_group,
            config=config,
            dispatch_config=dispatch_config,
            seqused_q=seqused_q,
            **mask_kwargs,
        )
        for key in (cp_key, reference_key):
            runtime = get_runtime_mgr(key).msa_attn_runtime
            assert (runtime.backend_state.tree_indexer_plan is not None) == tree_mask

        local_has_fragments = torch.tensor(
            int(_has_shared_doc_fragments(cp_key)),
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(local_has_fragments, op=dist.ReduceOp.MAX, group=group)
        assert local_has_fragments.item() == 1

        torch.manual_seed(101)
        num_kv_heads, qhead_per_kv = 4, 16
        num_q_heads = num_kv_heads * qhead_per_kv

        def _mk(heads, dim=128):
            return (
                0.1
                * torch.randn(
                    total_tokens, heads, dim, dtype=torch.bfloat16, device=device
                )
            ).requires_grad_()

        global_q = _mk(num_q_heads)
        global_k = _mk(num_kv_heads)
        global_v = _mk(num_kv_heads)
        global_index_q = _mk(num_kv_heads)
        global_index_k = _mk(1)

        locals_ = {
            name: dispatch(tensor.detach(), cp_key).clone().requires_grad_(True)
            for name, tensor in (
                ("q", global_q),
                ("k", global_k),
                ("v", global_v),
                ("index_q", global_index_q),
                ("index_k", global_index_k),
            )
        }

        reference_result = calc_msa(
            MsaV1Inputs(
                q=global_q,
                k=global_k,
                v=global_v,
                index_q=global_index_q,
                index_k=global_index_k,
            ),
            reference_key,
        )
        local_result = calc_msa(
            MsaV1Inputs(
                q=locals_["q"],
                k=locals_["k"],
                v=locals_["v"],
                index_q=locals_["index_q"],
                index_k=locals_["index_k"],
            ),
            cp_key,
        )
        local_output = local_result.output
        assert local_output.shape == (total_tokens // 4, num_q_heads, 128)

        global_valid_q_mask = torch.cat(
            [
                torch.arange(length, device=device) < used
                for length, used in zip(doc_lengths, used_q)
            ]
        )
        cp4_output = undispatch(local_output.detach(), cp_key)
        output_cosine = _cosine_similarity(
            cp4_output[global_valid_q_mask],
            reference_result.output[global_valid_q_mask],
        )
        assert (
            output_cosine >= _MIN_COSINE_SIMILARITY
        ), f"output cosine={output_cosine:.8f}"

        torch.manual_seed(201)
        global_dout = 0.1 * torch.randn_like(reference_result.output)
        global_dout.masked_fill_(~global_valid_q_mask[:, None, None], 0)
        reference_result.output.backward(global_dout)
        local_output.backward(dispatch(global_dout, cp_key))

        gradient_cosines = {}
        for name, global_tensor in (
            ("dq", global_q),
            ("dk", global_k),
            ("dv", global_v),
            ("dindex_q", global_index_q),
            ("dindex_k", global_index_k),
        ):
            local_tensor = locals_[name[1:]]
            assert local_tensor.grad is not None and global_tensor.grad is not None
            expected_local = dispatch(global_tensor.grad, cp_key)
            gradient_cosines[name] = _cosine_similarity(
                local_tensor.grad,
                expected_local,
            )
            assert (
                gradient_cosines[name] >= _MIN_COSINE_SIMILARITY
            ), f"{name} cosine={gradient_cosines[name]:.8f}"

        if local_rank == 0:
            print(
                "MSAV1 CP4/CP1 cosine:",
                {"output": output_cosine, **gradient_cosines},
                flush=True,
            )
    finally:
        dist.barrier(group=group)


@pytest.mark.skipif(
    os.environ.get("RUN_MSA_DISTRIBUTED_TESTS") != "1",
    reason="set RUN_MSA_DISTRIBUTED_TESTS=1 and launch with torchrun",
)
@pytest.mark.parametrize(
    ("recompute_qkv_rope", "recompute_sparse_attn"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["retain_all", "recompute_qkv_rope", "recompute_sparse_attn", "recompute_all"],
)
@pytest.mark.parametrize(
    "zero_cta_enabled",
    [False, True],
    ids=["a2av", "zero_cta"],
)
@pytest.mark.parametrize("backward_schedule", ["normal", "prefetch"])
def test_msav2_scheduled_linear_norm_rope_cp4_32k_matches_full_autograd_cp1(
    msa_cp4_context: tuple[
        int,
        torch.device,
        dist.ProcessGroup,
        dist.ProcessGroup,
    ],
    msa_cp4_zero_cta_group: dist.ProcessGroup,
    monkeypatch: pytest.MonkeyPatch,
    recompute_qkv_rope: bool,
    recompute_sparse_attn: bool,
    zero_cta_enabled: bool,
    backward_schedule: str,
) -> None:
    if zero_cta_enabled:
        monkeypatch.delenv("MAGI_ATTENTION_ZERO_CTA_COMM", raising=False)
    else:
        monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "0")
    local_rank, device, coordination_group, cp1_group = msa_cp4_context
    cp_group = msa_cp4_zero_cta_group if zero_cta_enabled else coordination_group

    try:
        doc_lengths = (3584, 5120, 6144, 7680, 10240)
        total_tokens = sum(doc_lengths)
        hidden_size = 7168
        host_cu_seqlens = torch.tensor(
            [0, *torch.tensor(doc_lengths).cumsum(0).tolist()],
            dtype=torch.int32,
        )
        dispatch_config = DispatchConfig(
            chunk_size=512,
            uneven_shard=False,
            alg=MinHeapDispatchAlg(),
        )
        config = MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=1,
            local_blocks=8,
            kl_loss_coeff=0.01,
            deterministic=False,
            high_precision_reduce=True,
        )
        cp_key = make_magi_msa_key(
            host_cu_seqlens,
            cp_group,
            config=config,
            dispatch_config=dispatch_config,
        )
        reference_key = make_magi_msa_key(
            host_cu_seqlens,
            cp1_group,
            config=config,
            dispatch_config=dispatch_config,
        )

        torch.manual_seed(300)
        global_hidden = torch.randn(
            total_tokens,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        projection_shapes = {
            "index_q": (hidden_size, 16 * 128),
            "index_k": (hidden_size, 128),
            "sparse_q": (hidden_size, 128 * 256),
            "sparse_k": (hidden_size, 256),
            "output": (128 * 192, hidden_size),
        }
        reference_weights = {
            name: torch.nn.Parameter(
                torch.randn(shape, dtype=torch.bfloat16, device=device) * 0.02
            )
            for name, shape in projection_shapes.items()
        }
        reference_weights.update(
            {
                name: torch.nn.Parameter(
                    torch.ones(shape, dtype=torch.bfloat16, device=device)
                )
                for name, shape in {
                    "index_q_norm": (128,),
                    "index_k_norm": (128,),
                    "sparse_q_norm": (256,),
                    "sparse_k_norm": (256,),
                }.items()
            }
        )
        local_weights = {
            name: torch.nn.Parameter(weight.detach().clone())
            for name, weight in reference_weights.items()
        }
        local_hidden = (
            dispatch(global_hidden.detach(), cp_key).clone().requires_grad_(True)
        )

        def project_qk(hidden, position_ids, weights, norm_rope_func):
            q = (hidden @ weights["sparse_q"]).view(-1, 128, 256)
            k = (hidden @ weights["sparse_k"]).view(-1, 1, 256)
            return norm_rope_func(
                q,
                k,
                position_ids,
                weights["sparse_q_norm"],
                weights["sparse_k_norm"],
            )

        def project_index_qk(hidden, position_ids, weights, norm_rope_func):
            q = (hidden @ weights["index_q"]).view(-1, 16, 128)
            k = (hidden @ weights["index_k"]).view(-1, 1, 128)
            return norm_rope_func(
                q,
                k,
                position_ids,
                weights["index_q_norm"],
                weights["index_k_norm"],
            )

        reference_position_ids = get_position_ids(reference_key)

        reference_index_q, reference_index_k = project_index_qk(
            global_hidden.detach(),
            reference_position_ids,
            reference_weights,
            _torch_compiled_rmsnorm_rope,
        )
        reference_q, reference_shared_kv = project_qk(
            global_hidden,
            reference_position_ids,
            reference_weights,
            _torch_compiled_rmsnorm_rope,
        )
        result = calc_msa(
            MsaV2Inputs(
                q=reference_q,
                shared_kv=reference_shared_kv,
                index_q=reference_index_q,
                index_k=reference_index_k,
            ),
            reference_key,
        )
        reference_attention = result.output
        reference_output = (
            reference_attention.reshape(total_tokens, -1) @ reference_weights["output"]
        )

        backward_handles: list[MsaBackwardHandle] = []
        schedule_ops = MsaV2ScheduleOps(
            index_qk=lambda hidden, position_ids: project_index_qk(
                hidden,
                position_ids,
                local_weights,
                _torch_compiled_rmsnorm_rope,
            ),
            sparse_qk=lambda hidden, position_ids: project_qk(
                hidden,
                position_ids,
                local_weights,
                _torch_compiled_rmsnorm_rope,
            ),
            output=lambda attention_output: (
                attention_output.reshape(attention_output.shape[0], -1)
                @ local_weights["output"]
            ),
            recompute_qkv_rope=recompute_qkv_rope,
            recompute_sparse_attn=recompute_sparse_attn,
            backward_handle_callback=(
                backward_handles.append if backward_schedule != "normal" else None
            ),
        )
        scheduled_result = calc_msa_scheduled(
            local_hidden,
            cp_key,
            schedule_ops=schedule_ops,
        )
        local_output = scheduled_result.output
        cp4_output = undispatch(local_output.detach(), cp_key)
        output_cosine = _cosine_similarity(cp4_output, reference_output)
        assert output_cosine >= _MIN_COSINE_SIMILARITY

        torch.manual_seed(400)
        global_dout = torch.randn_like(reference_output)
        reference_output.backward(global_dout)
        if backward_schedule != "normal":
            (handle,) = backward_handles
            handle.prefetch_stage_recompute()
            handle.prefetch_stage_kl_backward()
            assert local_hidden.grad is None
            assert all(weight.grad is None for weight in local_weights.values())
        local_output.backward(dispatch(global_dout, cp_key))
        assert local_hidden.grad is not None and global_hidden.grad is not None
        hidden_cosine = _cosine_similarity(
            local_hidden.grad,
            dispatch(global_hidden.grad, cp_key),
        )
        assert hidden_cosine >= _MIN_COSINE_SIMILARITY

        parameter_cosines = {}
        # CP4 forms each BF16 wgrad from a different token shard before the
        # all-reduce, while CP1 uses one large GEMM. Their reduction orders are
        # therefore slightly different even when the scheduled gradients are
        # semantically identical.
        for name in reference_weights:
            local_grad = local_weights[name].grad
            reference_grad = reference_weights[name].grad
            assert local_grad is not None and reference_grad is not None
            dist.all_reduce(local_grad, group=coordination_group)
            parameter_cosines[name] = _cosine_similarity(
                local_grad,
                reference_grad,
            )
            assert (
                parameter_cosines[name] >= 0.99998
            ), f"{name} cosine={parameter_cosines[name]:.8f}"

        if local_rank == 0:
            print(
                "Scheduled MSA CP4/CP1 cosine "
                f"(backend={'zero_cta' if zero_cta_enabled else 'a2av'}, "
                f"backward_schedule={backward_schedule}, "
                f"recompute_qkv_rope={recompute_qkv_rope}, "
                f"recompute_sparse_attn={recompute_sparse_attn}):",
                {
                    "output": output_cosine,
                    "hidden": hidden_cosine,
                    **parameter_cosines,
                },
                flush=True,
            )
    finally:
        dist.barrier(group=coordination_group)
