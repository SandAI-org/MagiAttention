# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

import gc
import weakref
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import magi_attn_extensions as extensions_module
import pytest
import torch
import torch.distributed as dist
from magi_attn_extensions import MSA as msa_module
from magi_attn_extensions.MSA import (
    DEFAULT_MSA_CHUNK_SIZE,
    DEFAULT_MSA_DISPATCH_CONFIG,
    IndexerResult,
    MsaAttnRuntime,
    MsaAttnSolver,
    MsaBackend,
    MsaBackendState,
    MsaConfig,
    MsaIndexKCompressionContext,
    MsaIndexKLayout,
    MsaKernelBackend,
    MsaPrecisionAdapter,
    MsaPrecisionTensor,
    MsaRuntimeKey,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    SparseForwardResult,
    calc_msa,
    calc_msa_scheduled,
    clear_cache,
)
from magi_attn_extensions.MSA import comm as msa_comm_module
from magi_attn_extensions.MSA import (
    dispatch,
    get_position_ids,
    make_magi_msa_key,
    register_msa_backend,
)
from magi_attn_extensions.MSA import runtime as msa_runtime_module
from magi_attn_extensions.MSA import solver as msa_solver_module
from magi_attn_extensions.MSA import undispatch
from magi_attn_extensions.MSA.backends import base as msa_backend_module
from magi_attn_extensions.MSA.backends import msa_v1 as msa_v1_module
from magi_attn_extensions.MSA.backends import msa_v2 as msa_v2_module
from magi_attn_extensions.MSA.runtime import ScheduleNode, get_runtime_mgr
from magi_attn_extensions.MSA.utils import (
    RecomputeState,
    make_causal_self_attn_ranges,
    make_msa_dispatch_meta,
    resolve_chunk_size,
)
from torch.autograd import Variable

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.meta._make_dispatch_meta import make_dispatch_meta_from_qk_ranges
from magi_attention.meta.collection import DispatchMeta
from magi_attention.meta.solver.dispatch_solver import (
    DEFAULT_DISPATCH_CHUNK_SIZE,
    DispatchConfig,
    HierarchicalDispatchAlg,
    MinHeapDispatchAlg,
)

_CP4_CU_SEQLENS = (0, 1536, 3328, 4608, 6656, 8192)
_CP4_DISPATCH_CONFIG = DispatchConfig(
    chunk_size=512,
    uneven_shard=False,
    alg=MinHeapDispatchAlg(),
)
_CP2_MULTIDOC_CU_SEQLENS = (0, 2560, 4352, 5888, 7168, 8192)
_CP2_MULTIDOC_DISPATCH_CONFIG = DispatchConfig(
    chunk_size=512,
    uneven_shard=False,
    alg=MinHeapDispatchAlg(),
)
_TEST_MSA_CONFIG = MsaConfig(
    softmax_scale=256**-0.5,
    indexer_softmax_scale=128**-0.5,
    init_blocks=0,
    local_blocks=1,
    kl_loss_coeff=1.0,
)
_TREE_CU_SEQLENS = (0, 256, 512, 768, 1024)
_TREE_MASK = dict(
    q_ranges=AttnRanges.from_ranges(
        (
            (0, 256),
            (256, 512),
            (256, 512),
            (512, 768),
            (512, 768),
            (768, 1024),
            (768, 1024),
        )
    ),
    k_ranges=AttnRanges.from_ranges(
        (
            (0, 256),
            (0, 256),
            (256, 512),
            (0, 512),
            (512, 768),
            (0, 256),
            (768, 1024),
        )
    ),
    attn_mask_type=(
        AttnMaskType.CAUSAL,
        AttnMaskType.FULL,
        AttnMaskType.CAUSAL,
        AttnMaskType.FULL,
        AttnMaskType.CAUSAL,
        AttnMaskType.FULL,
        AttnMaskType.CAUSAL,
    ),
)
_TREE_DISPATCH_CONFIG = DispatchConfig(chunk_size=256)
_TREE_MSA_CONFIG = replace(
    _TEST_MSA_CONFIG,
    kernel_backend=MsaKernelBackend.MSAV1,
    topk_blocks=16,
    use_fp16_score=False,
    kl_loss_coeff=0.0,
)


@pytest.fixture(autouse=True)
def _restore_msa_backend_registry():
    """Undo the fake-backend registrations below.

    ``register_msa_backend(..., replace=True)`` mutates a module-level
    registry, so without this the fake MSAV1 backend leaks into every later
    test in the session (e.g. the real-kernel CP1 suite).
    """

    from magi_attn_extensions.MSA.backends import base as backends_base

    saved = dict(backends_base._BACKEND_FACTORIES)
    yield
    backends_base._BACKEND_FACTORIES.clear()
    backends_base._BACKEND_FACTORIES.update(saved)
    backends_base.get_msa_backend.cache_clear()


@pytest.fixture(scope="module")
def cp1_group():
    """Provide the real world-size-one group required by the public MSA API."""

    if dist.is_initialized():
        if dist.get_world_size() != 1:
            pytest.skip("standalone MSA interface tests require a size-one world")
        yield dist.group.WORLD
        return

    with TemporaryDirectory() as temp_dir:
        rendezvous = Path(temp_dir) / "dist_init"
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=0,
            world_size=1,
        )
        try:
            yield dist.group.WORLD
        finally:
            dist.destroy_process_group()


def _make_test_solver(
    cu_seqlens: tuple[int, ...],
    cp_size: int,
    rank: int,
    dispatch_config: DispatchConfig,
    config: MsaConfig = _TEST_MSA_CONFIG,
    comm_capacity_tokens: int | None = None,
) -> tuple[DispatchMeta, DispatchMeta, MsaAttnSolver]:
    q_ranges, k_ranges, mask_types = make_causal_self_attn_ranges(cu_seqlens)
    dispatch_meta_q, dispatch_meta_k = make_msa_dispatch_meta(
        cu_seqlens,
        cp_size=cp_size,
        cp_rank=rank,
        dispatch_config=dispatch_config,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=mask_types,
    )
    key = MsaRuntimeKey(
        cu_seqlens=cu_seqlens,
        cp_group=dist.ProcessGroup(rank, cp_size),
        cp_size=cp_size,
        config=config,
        dispatch_config=replace(
            dispatch_config,
            chunk_size=dispatch_meta_q.chunk_size,
        ),
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=tuple(mask_types),
        comm_capacity_tokens=comm_capacity_tokens,
    )
    solver = MsaAttnSolver(
        key=key,
        rank=rank,
        dispatch_meta_q=dispatch_meta_q,
        dispatch_meta_k=dispatch_meta_k,
    )
    solver.solve()
    return dispatch_meta_q, dispatch_meta_k, solver


def _make_tree_solver(
    rank: int,
    seqused_q: tuple[int, ...] | None = None,
    backend: MsaKernelBackend = MsaKernelBackend.MSAV1,
    **mask_kwargs,
) -> MsaAttnSolver:
    if not mask_kwargs:
        mask_kwargs = _TREE_MASK
    dispatch_meta_q, dispatch_meta_k = make_msa_dispatch_meta(
        _TREE_CU_SEQLENS,
        cp_size=2,
        cp_rank=rank,
        dispatch_config=_TREE_DISPATCH_CONFIG,
        **mask_kwargs,
    )
    key = MsaRuntimeKey(
        cu_seqlens=_TREE_CU_SEQLENS,
        cp_group=dist.ProcessGroup(rank, 2),
        cp_size=2,
        config=(
            _TREE_MSA_CONFIG if backend == MsaKernelBackend.MSAV1 else _TEST_MSA_CONFIG
        ),
        dispatch_config=_TREE_DISPATCH_CONFIG,
        **mask_kwargs,
        seqused_q=seqused_q,
    )
    solver = MsaAttnSolver(
        key=key,
        rank=rank,
        dispatch_meta_q=dispatch_meta_q,
        dispatch_meta_k=dispatch_meta_k,
    )
    solver.solve()
    return solver


def _patch_host_calc_meta(monkeypatch) -> tuple[object, list[tuple]]:
    import magi_to_hstu_cuda
    import tvm_ffi

    plan = object()
    plan_calls = []

    def compile_plan(func, total_q, total_k, local_block_positions):
        plan_calls.append((func, total_q, total_k, local_block_positions))
        return plan

    def magi_to_hstu(q_ranges, k_ranges, mask_types, seqlen_q, seqlen_k, n_max_func):
        func = torch.zeros((2 * len(q_ranges) + 1, seqlen_q), dtype=torch.int32)
        for i, (q_range, k_range, mask_type) in enumerate(
            zip(q_ranges, k_ranges, mask_types)
        ):
            q_start, q_end = q_range.tolist()
            k_start, k_end = k_range.tolist()
            func[2 * i + 1, q_start:q_end] = k_start
            func[2 * i + 2, q_start:q_end] = k_end
            if mask_type == 1:
                func[2 * i + 2, q_start:q_end] -= torch.arange(
                    q_end - q_start - 1, -1, -1
                )
        return func

    monkeypatch.setattr(tvm_ffi, "use_torch_stream", nullcontext)
    monkeypatch.setattr(magi_to_hstu_cuda, "magi_to_hstu", magi_to_hstu)
    monkeypatch.setattr(
        msa_backend_module,
        "_make_device_tensor",
        lambda values, dtype=None: torch.as_tensor(values, dtype=dtype),
    )
    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(compile_tree_plan=compile_plan),
    )
    monkeypatch.setattr(
        msa_v2_module,
        "_load_msa_kernel_ops",
        lambda: SimpleNamespace(compile_tree_plan=compile_plan),
    )
    monkeypatch.setattr(
        msa_solver_module,
        "_make_device_tensor",
        lambda values, dtype=None: torch.as_tensor(values, dtype=dtype),
    )
    return plan, plan_calls


def test_clear_runtime_cache_closes_cpp_before_dropping_python_cache(
    monkeypatch,
) -> None:
    from magi_attention.comm.primitive.grpcoll import _zero_cta_rma_grpcoll_impl

    group = object()
    calls = []
    monkeypatch.setattr(
        _zero_cta_rma_grpcoll_impl,
        "clear_zero_cta_cpp_state",
        lambda actual_group: calls.append(("cpp", actual_group)),
    )
    monkeypatch.setattr(
        msa_runtime_module._RUNTIME_CACHES,
        "clear",
        lambda actual_group: calls.append(("python", actual_group)),
    )

    msa_runtime_module.clear_runtime_cache(group)

    assert calls == [("cpp", group), ("python", group)]


def test_clear_runtime_cache_preserves_python_cache_when_cpp_close_fails(
    monkeypatch,
) -> None:
    from magi_attention.comm.primitive.grpcoll import _zero_cta_rma_grpcoll_impl

    group = object()
    python_clear_calls = []

    def fail_close(_group) -> None:
        raise RuntimeError("pending work")

    monkeypatch.setattr(
        _zero_cta_rma_grpcoll_impl,
        "clear_zero_cta_cpp_state",
        fail_close,
    )
    monkeypatch.setattr(
        msa_runtime_module._RUNTIME_CACHES,
        "clear",
        lambda actual_group: python_clear_calls.append(actual_group),
    )

    with pytest.raises(RuntimeError, match="pending work"):
        msa_runtime_module.clear_runtime_cache(group)

    assert python_clear_calls == []


def _local_global_token_ids(dispatch_meta, rank: int) -> torch.Tensor:
    ids = [
        token
        for token_range in dispatch_meta.host_ranges_per_rank[rank]
        for token in range(token_range.start, token_range.end)
    ]
    return torch.tensor(ids, dtype=torch.int64)


def _simulate_group_cast(local_tensors, comm_metas, consumer: int) -> torch.Tensor:
    """CPU model of stable split-ordered group-cast semantics."""

    streams_per_owner: list[torch.Tensor] = []
    for owner, (local_tensor, meta) in enumerate(zip(local_tensors, comm_metas)):
        arg = meta.group_collective_arg
        assert arg is not None and arg.rank == owner
        offset = 0
        stream: list[torch.Tensor] = []
        for split_size, destinations in zip(
            arg.input_split_size_list,
            arg.dst_indices_list,
        ):
            split = local_tensor[offset : offset + split_size]
            if consumer in destinations:
                stream.append(split)
            offset += split_size
        assert offset == local_tensor.shape[0]
        streams_per_owner.append(torch.cat(stream) if stream else local_tensor[:0])

    consumer_arg = comm_metas[consumer].group_collective_arg
    assert consumer_arg is not None
    next_token_per_owner = [0] * len(local_tensors)
    output_splits: list[torch.Tensor] = []
    for split_size, owner in zip(
        consumer_arg.output_split_size_list,
        consumer_arg.src_index_list,
    ):
        start = next_token_per_owner[owner]
        split = streams_per_owner[owner][start : start + split_size]
        next_token_per_owner[owner] += split_size
        assert split.shape[0] == split_size
        output_splits.append(split)
    return torch.cat(output_splits)


def test_tree_solver_gathers_only_visible_k_ranges() -> None:
    solvers = [_make_tree_solver(rank) for rank in range(2)]
    assert [
        [
            (required.start, required.end)
            for required in solver.required_k_ranges_this_rank
        ]
        for solver in solvers
    ] == [[(0, 768)], [(0, 512), (768, 1024)]]

    dispatch_meta_k = solvers[0].dispatch_meta_k
    local_tensors = [
        _local_global_token_ids(dispatch_meta_k, rank) for rank in range(2)
    ]
    comm_metas = [solver.make_comm_meta() for solver in solvers]
    required_k = _simulate_group_cast(local_tensors, comm_metas, consumer=1)
    expected = torch.cat((torch.arange(0, 512), torch.arange(768, 1024)))
    assert torch.equal(required_k, expected)


@pytest.mark.parametrize("backend", [MsaKernelBackend.MSAV1, MsaKernelBackend.MSAV2])
@pytest.mark.parametrize("cross_sequence", [False, True])
def test_indexer_plan_selection_uses_ranges_not_full_type(
    backend, cross_sequence, monkeypatch
):
    plan, plan_calls = _patch_host_calc_meta(monkeypatch)
    _, _, solver = _make_test_solver(
        (0, 128, 256),
        1,
        0,
        DispatchConfig(chunk_size=128),
        config=(
            _TREE_MSA_CONFIG if backend == MsaKernelBackend.MSAV1 else _TEST_MSA_CONFIG
        ),
    )
    # Reordering canonical regions must not require a plan.
    solver.key = replace(
        solver.key,
        q_ranges=AttnRanges.from_ranges(
            [(128, 256), (0, 128)] + ([(128, 256)] if cross_sequence else [])
        ),
        k_ranges=AttnRanges.from_ranges(
            [(128, 256), (0, 128)] + ([(0, 128)] if cross_sequence else [])
        ),
        attn_mask_type=(AttnMaskType.CAUSAL,) * (3 if cross_sequence else 2),
    )
    solver.solve()
    local_mask = Mock(wraps=solver.make_local_mask)
    result = msa_runtime_module.get_msa_backend(backend).create_state(
        key=solver.key,
        meta=solver.make_calc_meta(),
        make_local_mask=local_mask,
        total_k=solver.calc_kv_tokens,
    )
    assert result.tree_indexer_plan is (plan if cross_sequence else None)
    assert local_mask.call_count == len(plan_calls) == int(cross_sequence)


def test_normalize_group_flattens_device_mesh(cp1_group, monkeypatch):
    flattened_mesh = SimpleNamespace(get_group=lambda: cp1_group)

    class FakeMesh:
        ndim = 2

        def _flatten(self):
            return flattened_mesh

    monkeypatch.setattr(msa_runtime_module, "DeviceMesh", FakeMesh)
    device_mesh = FakeMesh()

    group, normalized_mesh, world_size, rank = msa_runtime_module._normalize_group(
        device_mesh
    )

    assert group is cp1_group
    assert normalized_mesh is flattened_mesh
    assert world_size == 1
    assert rank == 0


def test_native_dispatch_metadata_matches_native_helper_and_covers_q_once():
    resolved_chunk_size = resolve_chunk_size(
        _CP4_CU_SEQLENS[-1],
        4,
        _CP4_DISPATCH_CONFIG,
    )
    dispatch_meta_q, dispatch_meta_k, solver = _make_test_solver(
        _CP4_CU_SEQLENS,
        cp_size=4,
        rank=0,
        dispatch_config=_CP4_DISPATCH_CONFIG,
    )
    buckets = solver.bucket_per_rank

    doc_ranges = list(zip(_CP4_CU_SEQLENS, _CP4_CU_SEQLENS[1:]))
    q_ranges = AttnRanges.from_ranges(doc_ranges)
    k_ranges = AttnRanges.from_ranges(doc_ranges)
    native_q, native_k = make_dispatch_meta_from_qk_ranges(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=[AttnMaskType.CAUSAL] * len(doc_ranges),
        total_seqlen_q=_CP4_CU_SEQLENS[-1],
        total_seqlen_k=_CP4_CU_SEQLENS[-1],
        chunk_size=resolved_chunk_size,
        cp_size=4,
        cp_rank=0,
        dispatch_config=_CP4_DISPATCH_CONFIG,
        is_same_source=True,
        is_q_permutable=True,
        is_k_permutable=True,
        uneven_shard=False,
    )
    assert dispatch_meta_q == native_q
    assert dispatch_meta_k == native_k

    covered: list[int] = []
    for bucket in buckets:
        assert bucket.attn_slices
        for attn_slice in bucket.attn_slices:
            assert attn_slice.mask_type is AttnMaskType.CAUSAL
            assert attn_slice.q_range is not None
            assert attn_slice.k_range is not None
            assert attn_slice.q_range.end == attn_slice.k_range.end
            assert (
                attn_slice.k_range.seqlen - attn_slice.q_range.seqlen
                == attn_slice.q_range.start - attn_slice.k_range.start
            )
            covered.extend(range(attn_slice.q_range.start, attn_slice.q_range.end))
    assert sorted(covered) == list(range(_CP4_CU_SEQLENS[-1]))


@pytest.mark.parametrize(
    ("configured_chunk_size", "expected_chunk_size"),
    [
        (None, 2048),
        (512, 512),
        (768, 768),
        (1024, 1024),
        (4096, 4096),
    ],
)
def test_msa_chunk_size_default_and_explicit_override(
    configured_chunk_size,
    expected_chunk_size,
):
    assert DEFAULT_MSA_CHUNK_SIZE == 2048
    assert DEFAULT_MSA_CHUNK_SIZE == DEFAULT_DISPATCH_CHUNK_SIZE
    assert DEFAULT_MSA_DISPATCH_CONFIG.chunk_size == 2048
    assert isinstance(DEFAULT_MSA_DISPATCH_CONFIG.alg, HierarchicalDispatchAlg)
    assert (
        resolve_chunk_size(
            total_tokens=196608,
            cp_size=32,
            dispatch_config=DispatchConfig(chunk_size=configured_chunk_size),
        )
        == expected_chunk_size
    )


@pytest.mark.parametrize(
    ("cp_size", "nvl_size", "expected"),
    [(1, 8, 1), (4, 8, 4), (16, 8, 8), (16, 4, 4), (12, 8, 4)],
)
def test_msa_default_domain_width(monkeypatch, cp_size, nvl_size, expected):
    monkeypatch.setenv("NVL_DOMAIN_SIZE", str(nvl_size))
    assert DEFAULT_MSA_DISPATCH_CONFIG.alg.for_cp_size(cp_size).domain_size == expected
    explicit = HierarchicalDispatchAlg(domain_size=2)
    assert explicit.for_cp_size(cp_size) is explicit


@pytest.mark.parametrize("configured_chunk_size", [0, -1])
def test_msa_chunk_size_rejects_non_positive_values(configured_chunk_size):
    with pytest.raises(ValueError, match="must be positive"):
        resolve_chunk_size(
            total_tokens=196608,
            cp_size=32,
            dispatch_config=DispatchConfig(chunk_size=configured_chunk_size),
        )


def test_msa_chunk_size_rejects_too_few_chunks():
    with pytest.raises(ValueError, match="at least one chunk per CP rank"):
        resolve_chunk_size(
            total_tokens=196608,
            cp_size=32,
            dispatch_config=DispatchConfig(chunk_size=8192),
        )


def test_msa_runtime_key_accepts_uneven_sharding():
    key = MsaRuntimeKey(
        cu_seqlens=(0, 32),
        cp_group=dist.ProcessGroup(0, 1),
        cp_size=1,
        config=_TEST_MSA_CONFIG,
        dispatch_config=DispatchConfig(
            chunk_size=4,
            uneven_shard=True,
            alg=MinHeapDispatchAlg(),
        ),
        q_ranges=AttnRanges.from_ranges(((0, 32),)),
        k_ranges=AttnRanges.from_ranges(((0, 32),)),
        attn_mask_type=(AttnMaskType.CAUSAL,),
    )
    assert key.dispatch_config.uneven_shard


@pytest.mark.parametrize("comm_capacity_tokens", [7, 9])
def test_msa_runtime_key_rejects_invalid_communication_capacity(
    comm_capacity_tokens,
):
    with pytest.raises(ValueError, match="comm_capacity_tokens"):
        MsaRuntimeKey(
            cu_seqlens=(0, 8),
            cp_group=dist.ProcessGroup(0, 2),
            cp_size=2,
            config=_TEST_MSA_CONFIG,
            dispatch_config=DispatchConfig(
                chunk_size=2,
                uneven_shard=False,
                alg=MinHeapDispatchAlg(),
            ),
            comm_capacity_tokens=comm_capacity_tokens,
            q_ranges=AttnRanges.from_ranges(((0, 8),)),
            k_ranges=AttnRanges.from_ranges(((0, 8),)),
            attn_mask_type=(AttnMaskType.CAUSAL,),
        )


def test_msa_comm_meta_uses_fixed_communication_capacity():
    solver = _make_test_solver(
        _CP4_CU_SEQLENS,
        cp_size=4,
        rank=0,
        dispatch_config=_CP4_DISPATCH_CONFIG,
        comm_capacity_tokens=16384,
    )[2]

    assert solver.make_comm_meta().max_total_seq_len == 16384


def test_seqused_q_normalization_accepts_host_integer_metadata():
    noncontiguous = torch.tensor([3, 99, 2, 99], dtype=torch.int64)[::2]

    assert msa_runtime_module._normalize_seqused_q(
        noncontiguous,
        (0, 4, 8),
    ) == (3, 2)
    assert msa_runtime_module._normalize_seqused_q(
        [4, 4],
        (0, 4, 8),
    ) == (4, 4)


def test_explicit_mask_rejects_mismatched_columns(cp1_group):
    with pytest.raises(ValueError, match="equal lengths"):
        msa_runtime_module.init_msa_runtime_key(
            (0, 256),
            cp1_group,
            _TREE_MSA_CONFIG,
            _TREE_DISPATCH_CONFIG,
            q_ranges=AttnRanges.from_ranges(((0, 256),)),
            k_ranges=AttnRanges.from_ranges(((0, 256),)),
            attn_mask_type=(),
        )


def test_native_mask_key_reuses_cached_runtime(cp1_group):
    cu_seqlens = (0, 128, 384)

    def make_key(**kwargs):
        return msa_runtime_module.init_msa_runtime_key(
            cu_seqlens,
            cp1_group,
            _TREE_MSA_CONFIG,
            _TREE_DISPATCH_CONFIG,
            **kwargs,
        )

    cache = msa_runtime_module._MsaRuntimeCacheManager()
    runtime = object()
    cache.insert(make_key(), runtime)
    ranges = AttnRanges.from_cu_seqlens(list(cu_seqlens), cu_seqlens[-1])
    for mask_type in (AttnMaskType.CAUSAL, "causal", ["causal", "causal"]):
        assert (
            cache.get(
                make_key(q_ranges=ranges, k_ranges=ranges, attn_mask_type=mask_type)
            )
            is runtime
        )
    assert cache.get(make_key(comm_capacity_tokens=cu_seqlens[-1])) is runtime
    assert cache.get(make_key(comm_capacity_tokens=512)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_runtime_expands_seqused_q_once_and_scales_losses(cp1_group):
    clear_cache(cp1_group)
    key = make_magi_msa_key(
        [0, 4, 8],
        cp1_group,
        config=_TEST_MSA_CONFIG,
        seqused_q=[3, 2],
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime

    assert key.seqused_q == (3, 2)
    assert key.comm_capacity_tokens == 8
    assert torch.equal(
        runtime.calc_meta.valid_q_mask,
        torch.tensor(
            [True, True, True, False, True, True, False, False],
            device="cuda",
        ),
    )
    assert runtime.calc_meta.kl_loss_coeff == pytest.approx(8 / 5)
    torch.testing.assert_close(
        runtime.calc_meta.q_block_bases,
        torch.zeros(8, dtype=torch.int32, device="cuda"),
    )


def test_msa_q_layout_coalesces_ownership_without_merging_mask_buckets(monkeypatch):
    make_bucket = Mock(wraps=msa_solver_module.make_bucket_per_rank_from_qk_ranges)
    monkeypatch.setattr(
        msa_solver_module, "make_bucket_per_rank_from_qk_ranges", make_bucket
    )
    cu_seqlens = (0, 32)
    dispatch_config = DispatchConfig(
        chunk_size=4,
        uneven_shard=False,
        alg=MinHeapDispatchAlg(),
    )
    dispatch_meta_q, _, solver = _make_test_solver(
        cu_seqlens,
        cp_size=2,
        rank=0,
        dispatch_config=dispatch_config,
    )
    assert make_bucket.call_count == 1
    q_ranges = solver.q_ranges_this_rank
    assert [(q.start, q.end) for q in q_ranges] == [(0, 4), (12, 20), (28, 32)]
    assert sum(q.seqlen for q in q_ranges) == dispatch_meta_q.shard_seqlen
    assert all(
        q.seqlen <= dispatch_config.chunk_size for q in solver.bucket_this_rank.q_ranges
    )


def test_native_fragments_share_one_unique_required_k_prefix_per_doc():
    _, dispatch_meta_k, solver = _make_test_solver(
        _CP2_MULTIDOC_CU_SEQLENS,
        cp_size=2,
        rank=0,
        dispatch_config=_CP2_MULTIDOC_DISPATCH_CONFIG,
    )
    buckets = solver.bucket_per_rank
    repeated_noncontiguous_doc_found = False
    comm_metas = []
    for rank, bucket in enumerate(buckets):
        slices_per_doc = defaultdict(list)
        for attn_slice in bucket.attn_slices:
            assert attn_slice.q_range is not None
            assert attn_slice.k_range is not None
            slices_per_doc[attn_slice.k_range.start].append(attn_slice)
        for slices in slices_per_doc.values():
            repeated_noncontiguous_doc_found |= any(
                left.q_range.end < right.q_range.start
                for left, right in zip(slices, slices[1:])
            )

        rank_solver = _make_test_solver(
            _CP2_MULTIDOC_CU_SEQLENS,
            cp_size=2,
            rank=rank,
            dispatch_config=_CP2_MULTIDOC_DISPATCH_CONFIG,
        )[2]
        comm_meta = rank_solver.make_comm_meta()
        comm_metas.append(comm_meta)
        expected_required_k_tokens = sum(
            max(
                attn_slice.k_range.end
                for attn_slice in slices
                if attn_slice.k_range is not None
            )
            - doc_begin
            for doc_begin, slices in slices_per_doc.items()
        )
        assert comm_meta.calc_kv_tokens == expected_required_k_tokens
        collective_arg = comm_meta.group_collective_arg
        assert collective_arg is not None
        expected_local_tokens = (
            dispatch_meta_k.split_sizes[rank]
            if dispatch_meta_k.split_sizes is not None
            else dispatch_meta_k.shard_seqlen
        )
        assert sum(collective_arg.input_split_size_list) == expected_local_tokens
        assert sum(collective_arg.output_split_size_list) == comm_meta.calc_kv_tokens
        # The final required-K layout includes locally-owned portions through
        # the same collective route instead of a separate copy map.
        assert rank in collective_arg.src_index_list

    assert repeated_noncontiguous_doc_found
    max_tokens_per_peer = 0
    for owner in range(2):
        for consumer in range(2):
            owner_arg = comm_metas[owner].group_collective_arg
            consumer_arg = comm_metas[consumer].group_collective_arg
            assert owner_arg is not None and consumer_arg is not None
            send_tokens = sum(
                split_size
                for split_size, destinations in zip(
                    owner_arg.input_split_size_list,
                    owner_arg.dst_indices_list,
                )
                if consumer in destinations
            )
            recv_tokens = sum(
                split_size
                for split_size, source in zip(
                    consumer_arg.output_split_size_list,
                    consumer_arg.src_index_list,
                )
                if source == owner
            )
            assert send_tokens == recv_tokens
            max_tokens_per_peer = max(max_tokens_per_peer, send_tokens)
    expected_slot = dispatch_meta_k.shard_seqlen
    assert max_tokens_per_peer <= expected_slot
    assert all(meta.max_total_seq_len == expected_slot * 2 for meta in comm_metas)


def test_group_cast_plan_assembles_exact_required_global_tokens(monkeypatch):
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "0")
    solvers = [
        _make_test_solver(
            _CP4_CU_SEQLENS,
            cp_size=4,
            rank=rank,
            dispatch_config=_CP4_DISPATCH_CONFIG,
        )[2]
        for rank in range(4)
    ]
    dispatch_meta_k = solvers[0].dispatch_meta_k
    local_tensors = [
        _local_global_token_ids(dispatch_meta_k, rank) for rank in range(4)
    ]
    metas = [solver.make_comm_meta() for solver in solvers]
    assert all(
        meta.group_collective_arg is not None
        and meta.group_collective_arg.hierarchy_meta is None
        for meta in metas
    )

    for consumer, meta in enumerate(metas):
        required_k = _simulate_group_cast(local_tensors, metas, consumer)
        expected = torch.tensor(
            [
                token
                for required_range in solvers[consumer].required_k_ranges_this_rank
                for token in range(required_range.start, required_range.end)
            ],
            dtype=torch.int64,
        )
        assert torch.equal(required_k, expected)


def test_each_rank_owns_one_local_arg_with_shared_hierarchy_meta(monkeypatch):
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "1")
    monkeypatch.setenv("NVL_DOMAIN_SIZE", "2")
    metas = [
        _make_test_solver(
            _CP4_CU_SEQLENS,
            cp_size=4,
            rank=rank,
            dispatch_config=_CP4_DISPATCH_CONFIG,
        )[2].make_comm_meta()
        for rank in range(4)
    ]
    args = [meta.group_collective_arg for meta in metas]

    assert all(arg is not None for arg in args)
    assert [arg.rank for arg in args if arg is not None] == list(range(4))
    hierarchy_metas = [arg.hierarchy_meta for arg in args if arg is not None]
    assert hierarchy_metas[0]
    assert all(meta == hierarchy_metas[0] for meta in hierarchy_metas)
    assert (
        len(
            {
                (
                    tuple(arg.input_split_size_list),
                    tuple(tuple(ranks) for ranks in arg.dst_indices_list),
                )
                for arg in args
                if arg is not None
            }
        )
        > 1
    )
    assert all(not hasattr(meta, "zero_cta_route") for meta in metas)


def test_hierarchy_meta_preserves_merged_consumer_offsets():
    hierarchy_meta = MsaAttnSolver._make_hierarchy_meta(
        owner_ranges=[
            AttnRanges.from_ranges([(0, 120)]),
            AttnRanges.from_ranges([]),
            AttnRanges.from_ranges([]),
            AttnRanges.from_ranges([]),
        ],
        calc_ranges_per_rank=[
            AttnRanges.from_ranges([]),
            AttnRanges.from_ranges([(60, 80)]),
            AttnRanges.from_ranges([]),
            AttnRanges.from_ranges([(0, 60), (80, 120)]),
        ],
    )

    assert [
        (
            entry.owner,
            entry.input_start,
            entry.n_tokens,
            entry.output_rank_starts,
        )
        for entry in hierarchy_meta
    ] == [
        (0, 0, 60, ((3, 0),)),
        (0, 60, 20, ((1, 0),)),
        (0, 80, 40, ((3, 60),)),
    ]
    assert (
        MsaAttnSolver._make_hierarchy_meta(
            owner_ranges=[AttnRanges.from_ranges([]) for _ in range(4)],
            calc_ranges_per_rank=[AttnRanges.from_ranges([]) for _ in range(4)],
        )
        == ()
    )


@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize(
    "cu_seqlens,dispatch_config",
    [
        (_CP2_MULTIDOC_CU_SEQLENS, _CP2_MULTIDOC_DISPATCH_CONFIG),
        ((0, 4096), _TREE_DISPATCH_CONFIG),
        (_TREE_CU_SEQLENS, _TREE_DISPATCH_CONFIG),
    ],
)
def test_calc_meta_uses_native_slices_for_shared_required_k(
    rank, cu_seqlens, dispatch_config, monkeypatch
):
    _patch_host_calc_meta(monkeypatch)
    config = replace(
        _TEST_MSA_CONFIG,
        kernel_backend=MsaKernelBackend.MSAV1,
        topk_blocks=16,
        use_fp16_score=False,
    )
    _, _, solver = _make_test_solver(
        cu_seqlens,
        cp_size=2,
        rank=rank,
        dispatch_config=dispatch_config,
        config=config,
    )
    comm_meta = solver.make_comm_meta()
    calc_meta = solver.make_calc_meta()
    assert calc_meta.cu_seqlens_q.dtype == torch.int32
    assert calc_meta.index_k_layout.cu_seqlens_k.dtype == torch.int32
    assert calc_meta.position_ids.dtype == torch.int64
    assert calc_meta.fragment_indices is not None
    assert calc_meta.fragment_indices.dtype == torch.int32
    assert calc_meta.q_block_bases.dtype == torch.int32
    assert calc_meta.q_block_bases.shape == (comm_meta.local_q_tokens,)
    fragment_indices = calc_meta.fragment_indices.tolist()
    q_cu = calc_meta.cu_seqlens_q.tolist()
    k_cu = calc_meta.index_k_layout.cu_seqlens_k.tolist()
    assert q_cu[-1] == comm_meta.local_q_tokens
    assert k_cu[-1] == comm_meta.calc_kv_tokens

    first_batch_per_doc: dict[int, int] = {}
    expected_total_k_rows = 0
    for batch_id, q_range in enumerate(solver.q_ranges_this_rank):
        doc_begin = solver.key.cu_seqlens[
            bisect_right(solver.key.cu_seqlens, q_range.start) - 1
        ]
        k_length = q_range.end - doc_begin
        expected_total_k_rows += (k_length + 127) // 128
        first_batch = first_batch_per_doc.setdefault(doc_begin, batch_id)
        assert fragment_indices[batch_id] == first_batch
        assert q_cu[batch_id + 1] - q_cu[batch_id] == q_range.seqlen
        assert k_cu[batch_id + 1] - k_cu[fragment_indices[batch_id]] == k_length
        torch.testing.assert_close(
            calc_meta.position_ids[q_cu[batch_id] : q_cu[batch_id + 1]],
            torch.arange(q_range.start - doc_begin, q_range.end - doc_begin),
        )
        assert (
            calc_meta.q_block_bases[q_cu[batch_id] : q_cu[batch_id + 1]]
            == k_cu[fragment_indices[batch_id]] // 128
        ).all()
    assert calc_meta.total_k_rows == expected_total_k_rows


@pytest.mark.parametrize("cp_size,rank", ((1, 0), (2, 0), (2, 1)))
@pytest.mark.parametrize("split", (384, 512))
def test_position_ids_accept_split_causal_regions(cp_size, rank, split, monkeypatch):
    _patch_host_calc_meta(monkeypatch)
    cu_seqlens = (0, 1024)
    mask = dict(
        q_ranges=AttnRanges.from_ranges(((0, split), (split, 1024))),
        k_ranges=AttnRanges.from_ranges(((0, split), (0, 1024))),
        attn_mask_type=(AttnMaskType.CAUSAL, AttnMaskType.CAUSAL),
    )
    dispatch_q, dispatch_k = make_msa_dispatch_meta(
        cu_seqlens,
        cp_size=cp_size,
        cp_rank=rank,
        dispatch_config=_TREE_DISPATCH_CONFIG,
        **mask,
    )
    key = MsaRuntimeKey(
        cu_seqlens=cu_seqlens,
        cp_group=dist.ProcessGroup(rank, cp_size),
        cp_size=cp_size,
        config=_TREE_MSA_CONFIG,
        dispatch_config=_TREE_DISPATCH_CONFIG,
        **mask,
    )
    solver = MsaAttnSolver(key, rank, dispatch_q, dispatch_k)
    solver.solve()
    meta = solver.make_calc_meta()
    expected = torch.cat(
        [torch.arange(q.start, q.end) for q in solver.q_ranges_this_rank]
    )
    torch.testing.assert_close(meta.position_ids, expected)


@pytest.mark.parametrize(
    ("rank", "cu_seqlens_k", "packed_position_starts", "packed_k", "causal_starts"),
    (
        (0, [0, 256, 768], ([0, 1], [512, 513]), ((0,), (0,)), [1, 513]),
        (
            1,
            [0, 512, 768],
            ([256, 257], [512, 513]),
            ((0,), (0, 256, 512)),
            [257, 513],
        ),
    ),
)
@pytest.mark.parametrize("reverse_regions", [False, True])
@pytest.mark.parametrize("split_causal", [False, True])
@pytest.mark.parametrize("backend", [MsaKernelBackend.MSAV1, MsaKernelBackend.MSAV2])
def test_tree_runtime_builds_and_caches_plan_from_native_mask(
    rank,
    cu_seqlens_k,
    packed_position_starts,
    packed_k,
    causal_starts,
    monkeypatch,
    reverse_regions,
    split_causal,
    backend,
):
    make_bucket = Mock(wraps=msa_solver_module.make_bucket_per_rank_from_qk_ranges)
    monkeypatch.setattr(
        msa_solver_module, "make_bucket_per_rank_from_qk_ranges", make_bucket
    )
    plan, plan_calls = _patch_host_calc_meta(monkeypatch)
    seqused_q = (192, 128, 224, 64)
    global_valid_q = tuple(
        position < used
        for start, end, used in zip(
            _TREE_CU_SEQLENS,
            _TREE_CU_SEQLENS[1:],
            seqused_q,
        )
        for position in range(end - start)
    )
    mask = _TREE_MASK
    if split_causal:
        regions = []
        for q, k, kind in zip(
            mask["q_ranges"], mask["k_ranges"], mask["attn_mask_type"]
        ):
            if kind == AttnMaskType.CAUSAL:
                middle = (q.start + q.end) // 2
                regions.extend(
                    (
                        ((q.start, middle), (k.start, k.end - q.end + middle), kind),
                        ((middle, q.end), (k.start, k.end), kind),
                    )
                )
            else:
                regions.append(((q.start, q.end), (k.start, k.end), kind))
        mask = dict(
            q_ranges=AttnRanges.from_ranges([q for q, _, _ in regions]),
            k_ranges=AttnRanges.from_ranges([k for _, k, _ in regions]),
            attn_mask_type=tuple(kind for _, _, kind in regions),
        )
    if reverse_regions:
        mask = dict(
            q_ranges=AttnRanges.from_ranges(list(mask["q_ranges"])[::-1]),
            k_ranges=AttnRanges.from_ranges(list(mask["k_ranges"])[::-1]),
            attn_mask_type=mask["attn_mask_type"][::-1],
        )
    solver = _make_tree_solver(rank, seqused_q=seqused_q, backend=backend, **mask)
    assert make_bucket.call_count == 1

    monkeypatch.setattr(msa_runtime_module, "MsaAttnRuntime", SimpleNamespace)
    monkeypatch.setattr(
        msa_runtime_module,
        "dist",
        SimpleNamespace(
            get_rank=lambda group: group.rank(),
            get_process_group_ranks=lambda group: list(range(group.size())),
        ),
    )
    monkeypatch.setattr(
        msa_runtime_module,
        "_RUNTIME_CACHES",
        msa_runtime_module._MsaRuntimeCacheManager(),
    )
    monkeypatch.setattr(
        msa_runtime_module,
        "_make_device_tensor",
        lambda values, dtype=None: torch.as_tensor(values, dtype=dtype),
    )
    runtime = msa_runtime_module.init_msa_runtime_mgr(solver.key)
    assert msa_runtime_module.init_msa_runtime_mgr(solver.key) is runtime
    state = runtime.msa_attn_runtime.backend_state
    assert (
        msa_runtime_module.init_msa_runtime_mgr(
            solver.key
        ).msa_attn_runtime.backend_state
        is state
    )
    other_key = replace(
        solver.key, config=replace(solver.key.config, use_fp16_score=True)
    )
    other_runtime = msa_runtime_module.init_msa_runtime_mgr(other_key)
    assert other_runtime.msa_attn_runtime.backend_state is not state
    calc_meta = runtime.msa_attn_runtime.calc_meta
    assert runtime.msa_attn_runtime.backend_state.tree_indexer_plan is plan
    assert len(plan_calls) == 2
    func, total_q, total_k, local_block_positions = plan_calls[0]
    assert total_q == solver.local_q_tokens
    assert total_k == solver.calc_kv_tokens
    assert calc_meta.index_k_layout.cu_seqlens_k.tolist() == cu_seqlens_k
    assert [
        local_block_positions[:2].tolist(),
        local_block_positions[256:258].tolist(),
    ] == list(packed_position_starts)
    global_positions = torch.cat(
        [torch.arange(256) + offset for offset in (0, 256, 512, 256)]
    )
    expected_positions = torch.cat(
        [global_positions[q.start : q.end] for q in solver.q_ranges_this_rank]
    )
    torch.testing.assert_close(calc_meta.position_ids, expected_positions)
    torch.testing.assert_close(get_position_ids(solver.key), expected_positions)
    n_func = func.shape[2]

    def visible(rows):
        starts = torch.cat((torch.zeros_like(rows[:1]), rows[1::2]))
        keys = torch.arange(total_k)
        return ((keys >= starts[..., None]) & (keys < rows[::2, :, None])).any(dim=0)

    for i, (endpoints, causal_start) in enumerate(zip(packed_k, causal_starts)):
        expected = torch.tensor(
            (0, *endpoints, *((causal_start,) * (n_func - len(endpoints) - 1))),
            dtype=torch.int32,
        )[:, None].repeat(1, 256)
        expected[len(endpoints) + 1 :] += torch.arange(256)
        torch.testing.assert_close(
            visible(func[0, 0, :, i * 256 : (i + 1) * 256]), visible(expected)
        )
    assert not func[..., total_q:].any()
    expected_valid_q = torch.tensor(
        [
            bool(global_valid_q[position])
            for q_range in solver.q_ranges_this_rank
            for position in range(q_range.start, q_range.end)
        ]
    )
    torch.testing.assert_close(calc_meta.valid_q_mask, expected_valid_q)
    fragment_bases = calc_meta.index_k_layout.cu_seqlens_k[
        calc_meta.fragment_indices.to(torch.int64)
    ]
    q_lengths = calc_meta.cu_seqlens_q[1:] - calc_meta.cu_seqlens_q[:-1]
    fragment_bases = torch.repeat_interleave(
        fragment_bases,
        q_lengths,
        output_size=total_q,
    )
    torch.testing.assert_close(
        local_block_positions,
        torch.cat(
            [
                torch.arange(start[0], start[0] + 256, dtype=torch.int32)
                for start in packed_position_starts
            ]
        ),
    )
    torch.testing.assert_close(
        calc_meta.q_block_bases,
        fragment_bases // (128 if backend == MsaKernelBackend.MSAV1 else 16),
    )


def test_msa_config_requires_and_propagates_kernel_parameters(monkeypatch):
    monkeypatch.delenv("MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE", raising=False)
    with pytest.raises(TypeError):
        MsaConfig()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MsaConfig(  # type: ignore[call-arg]
            softmax_scale=0.125,
            indexer_softmax_scale=0.25,
            init_blocks=0,
            local_blocks=1,
        )

    config = MsaConfig(
        softmax_scale=0.125,
        indexer_softmax_scale=0.25,
        init_blocks=2,
        local_blocks=3,
        kl_loss_coeff=0.01,
    )
    assert config.high_precision_reduce is False
    assert config.use_fp16_score is False
    assert replace(config, use_fp16_score=True).use_fp16_score is True
    with pytest.raises(TypeError, match="use_fp16_score"):
        replace(config, use_fp16_score=1)  # type: ignore[arg-type]
    config = replace(config, high_precision_reduce=True)
    _, _, solver = _make_test_solver(
        (0, 4),
        cp_size=1,
        rank=0,
        dispatch_config=DispatchConfig(chunk_size=4),
        config=config,
    )
    calc_meta = solver.make_calc_meta()
    assert calc_meta.softmax_scale == config.softmax_scale
    assert calc_meta.indexer_softmax_scale == config.indexer_softmax_scale
    assert calc_meta.init_blocks == config.init_blocks
    assert calc_meta.local_blocks == config.local_blocks
    assert calc_meta.kl_loss_coeff == config.kl_loss_coeff
    assert calc_meta.high_precision_reduce is True
    assert calc_meta.total_k_rows == 1
    assert config.kernel_backend is MsaKernelBackend.MSAV2
    assert tuple(MsaKernelBackend) == (
        MsaKernelBackend.MSAV1,
        MsaKernelBackend.MSAV2,
    )
    with pytest.raises(TypeError, match="high_precision_reduce"):
        replace(config, high_precision_reduce=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MsaKernelBackend"):
        MsaConfig(
            softmax_scale=0.125,
            indexer_softmax_scale=0.25,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.01,
            kernel_backend="msav2",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="init_blocks"):
        replace(config, init_blocks=-1)
    with pytest.raises(ValueError, match="local_blocks"):
        replace(config, local_blocks=0)


def test_msa_config_high_precision_reduce_follows_environment(monkeypatch):
    kwargs = dict(
        softmax_scale=0.125,
        indexer_softmax_scale=0.25,
        init_blocks=2,
        local_blocks=3,
        kl_loss_coeff=0.01,
    )

    monkeypatch.setenv("MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE", "1")
    assert MsaConfig(**kwargs).high_precision_reduce is True

    monkeypatch.setenv("MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE", "0")
    assert MsaConfig(**kwargs).high_precision_reduce is False

    # An explicit per-config value takes precedence over the environment.
    assert MsaConfig(**kwargs, high_precision_reduce=True).high_precision_reduce is True


@pytest.mark.parametrize("high_precision_reduce, element_size", [(False, 2), (True, 4)])
def test_zero_cta_init_calculates_max_per_token_bytes(
    monkeypatch,
    high_precision_reduce,
    element_size,
):
    calls = []
    collective_args = [object(), object()]

    def fake_zero_cta_arg(**kwargs):
        calls.append(kwargs)
        return collective_args[len(calls) - 1]

    monkeypatch.setattr(
        msa_runtime_module,
        "get_msa_backend",
        lambda _kind: SimpleNamespace(input_type=MsaV2Inputs),
    )
    monkeypatch.setattr(msa_comm_module, "_base_arg_kwargs", lambda _arg: {})
    monkeypatch.setattr(
        msa_comm_module,
        "ZeroCTACollectiveArg",
        fake_zero_cta_arg,
    )
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "1")
    runtime = MsaAttnRuntime(
        SimpleNamespace(
            cp_size=2,
            group_collective_arg=object(),
            max_total_seq_len=246,
        ),
        SimpleNamespace(
            kernel_backend=MsaKernelBackend.MSAV2,
            high_precision_reduce=high_precision_reduce,
        ),
        SimpleNamespace(size=lambda: 2),
        SimpleNamespace(),
        backend_state=MsaBackendState(),
    )

    assert runtime.index_k_collective_arg is collective_args[0]
    assert runtime.kv_collective_arg is collective_args[1]
    assert calls == [
        {
            "max_per_peer_slot": 123,
            "max_per_token_bytes": (
                msa_comm_module.MSAv2Property.NUM_KV_HEADS
                * msa_comm_module.MSAv2Property.HEAD_DIM_QK
                * element_size
            ),
            "runtime_slot": 0,
        },
        {
            "max_per_peer_slot": 123,
            "max_per_token_bytes": (
                msa_comm_module.MSAv2Property.NUM_KV_HEADS
                * msa_comm_module.MSAv2Property.HEAD_DIM_QK
                * element_size
            ),
            "runtime_slot": 0,
        },
    ]


def test_a2av_collective_arg_is_initialized_once(monkeypatch):
    host_arg = object()
    collective_arg = object()
    calls = []

    def fake_init(arg, *, packed_times=1):
        calls.append((arg, packed_times))
        return collective_arg

    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "0")
    monkeypatch.setattr(msa_comm_module, "_init_a2av_arg", fake_init)
    monkeypatch.setattr(
        msa_runtime_module,
        "get_msa_backend",
        lambda _kind: SimpleNamespace(input_type=MsaV2Inputs),
    )
    runtime = MsaAttnRuntime(
        SimpleNamespace(cp_size=2, group_collective_arg=host_arg),
        SimpleNamespace(
            kernel_backend=MsaKernelBackend.MSAV2,
            high_precision_reduce=False,
        ),
        SimpleNamespace(size=lambda: 2),
        SimpleNamespace(),
        backend_state=MsaBackendState(),
    )

    assert runtime.index_k_collective_arg is collective_arg
    assert runtime.kv_collective_arg is collective_arg
    assert calls == [(host_arg, 1)]


def test_a2av_v1_kv_collective_arg_uses_two_routes(monkeypatch):
    host_arg = object()
    collective_arg = object()
    calls = []

    def fake_init(arg, *, packed_times=1):
        calls.append((arg, packed_times))
        return collective_arg

    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "0")
    monkeypatch.setattr(msa_comm_module, "_init_a2av_arg", fake_init)
    result = msa_comm_module.init_msa_kv_group_collective_arg(
        SimpleNamespace(cp_size=2, group_collective_arg=host_arg),
        SimpleNamespace(
            kernel_backend=MsaKernelBackend.MSAV1,
            high_precision_reduce=False,
        ),
        object(),
        runtime_slot=9,
    )

    assert result is collective_arg
    assert calls == [(host_arg, 2)]


@pytest.mark.parametrize(
    ("dtype", "tail_shape"),
    [
        (torch.bfloat16, (2, 3)),
        (torch.float8_e4m3fn, (2, 3)),
        (torch.int64, ()),
    ],
)
def test_group_cast_communicates_token_preserving_byte_views(
    monkeypatch, dtype, tail_shape
):
    packed_times = 2
    local_tokens = 3
    required_tokens = 5
    local = torch.empty((local_tokens * packed_times, *tail_shape), dtype=dtype)
    expected = torch.empty((required_tokens * packed_times, *tail_shape), dtype=dtype)
    local_bytes = local.view(torch.uint8)
    local_bytes.copy_(
        torch.arange(local.untyped_storage().nbytes(), dtype=torch.uint8).view(
            local_bytes.shape
        )
    )
    expected_bytes = expected.view(torch.uint8)
    expected_bytes.copy_(
        torch.arange(expected.untyped_storage().nbytes(), dtype=torch.uint8).view(
            expected_bytes.shape
        )
    )

    class FakeWork:
        @staticmethod
        def wait_post_process(output):
            return output

    def fake_group_cast(*, input, output, **kwargs):
        del kwargs
        assert input.dtype == output.dtype == torch.uint8
        assert input.shape[0] == local_tokens * packed_times
        assert output.shape[0] == required_tokens * packed_times
        output.copy_(expected.view(torch.uint8).reshape(output.shape))
        return FakeWork()

    monkeypatch.setattr(msa_comm_module, "group_cast", fake_group_cast)
    work = msa_comm_module.launch_group_cast_required_k(
        local,
        SimpleNamespace(
            cp_size=2,
            local_q_tokens=local_tokens,
            calc_kv_tokens=required_tokens,
        ),
        SimpleNamespace(to_group_cast_args=lambda: {}),
        SimpleNamespace(size=lambda: 2),
        packed_times=packed_times,
    )
    assert work.output.dtype == torch.uint8
    actual = msa_comm_module.wait_group_cast_required_k(work)
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("high_precision_reduce, element_size", [(False, 2), (True, 4)])
def test_zero_cta_v1_shares_runtime_capacity_with_distinct_routes(
    monkeypatch, high_precision_reduce, element_size
):
    hierarchy_meta = MsaAttnSolver._make_hierarchy_meta(
        owner_ranges=[
            AttnRanges.from_ranges([(0, 5)]),
            AttnRanges.from_ranges([(5, 9)]),
        ],
        calc_ranges_per_rank=[
            AttnRanges.from_ranges([(0, 2), (5, 9)]),
            AttnRanges.from_ranges([(0, 5)]),
        ],
    )
    host_arg = SimpleNamespace(
        input_split_size_list=[2, 3],
        output_split_size_list=[1, 4],
        dst_indices_list=[[0], [1]],
        src_index_list=[0, 1],
        rank=0,
        world_size=2,
        group=object(),
        device_mesh=None,
        deterministic=False,
        split_alignment=1,
        hierarchy_meta=hierarchy_meta,
    )
    calls = []

    def fake_zero_cta_arg(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "1")
    monkeypatch.setattr(msa_comm_module, "ZeroCTACollectiveArg", fake_zero_cta_arg)
    comm_meta = SimpleNamespace(
        cp_size=2,
        group_collective_arg=host_arg,
        max_total_seq_len=14,
    )
    calc_meta = SimpleNamespace(
        kernel_backend=MsaKernelBackend.MSAV1,
        high_precision_reduce=high_precision_reduce,
    )

    monkeypatch.setattr(
        msa_runtime_module,
        "get_msa_backend",
        lambda _kind: SimpleNamespace(input_type=MsaV1Inputs),
    )
    runtime = MsaAttnRuntime(
        comm_meta,
        calc_meta,
        SimpleNamespace(size=lambda: 2),
        SimpleNamespace(),
        backend_state=MsaBackendState(),
    )

    assert runtime.index_k_collective_arg is not runtime.kv_collective_arg
    assert [call["runtime_slot"] for call in calls] == [0, 0]
    assert [call["max_per_peer_slot"] for call in calls] == [14, 14]
    assert [call["max_per_token_bytes"] for call in calls] == [
        msa_comm_module.MSAv1Property.NUM_KV_HEADS
        * msa_comm_module.MSAv1Property.HEAD_DIM
        * element_size,
    ] * 2
    assert calls[0]["hierarchy_meta"] == hierarchy_meta
    assert calls[1]["hierarchy_meta"][: len(hierarchy_meta)] == hierarchy_meta
    assert [
        (
            entry.owner,
            entry.input_start,
            entry.n_tokens,
            entry.output_rank_starts,
        )
        for entry in calls[1]["hierarchy_meta"][len(hierarchy_meta) :]
    ] == [
        (0, 5, 2, ((0, 6), (1, 5))),
        (0, 7, 3, ((1, 7),)),
        (1, 4, 4, ((0, 8),)),
    ]
    assert calls[0]["input_split_size_list"] == [2, 3]
    assert calls[1]["input_split_size_list"] == [2, 3, 2, 3]
    assert calls[1]["output_split_size_list"] == [1, 4, 1, 4]
    assert calls[1]["dst_indices_list"] == [[0], [1], [0], [1]]
    assert calls[1]["src_index_list"] == [0, 1, 0, 1]


def test_cp1_requires_a_world_size_one_process_group():
    with pytest.raises(TypeError, match="ProcessGroup or DeviceMesh"):
        make_magi_msa_key(
            [0, 4],
            None,  # type: ignore[arg-type]
            config=_TEST_MSA_CONFIG,
        )


def test_native_grpcoll_is_rejected_at_key_creation(monkeypatch, cp1_group):
    monkeypatch.setenv("MAGI_ATTENTION_NATIVE_GRPCOLL", "1")
    with pytest.raises(AssertionError, match="does not support native grpcoll"):
        make_magi_msa_key(
            [0, 4],
            cp1_group,
            config=_TEST_MSA_CONFIG,
        )


def test_hierarchical_group_collectives_are_rejected_at_key_creation(
    monkeypatch, cp1_group
):
    monkeypatch.setenv("MAGI_ATTENTION_HIERARCHICAL_COMM", "1")
    with pytest.raises(AssertionError, match="does not support hierarchical"):
        make_magi_msa_key(
            [0, 4],
            cp1_group,
            config=_TEST_MSA_CONFIG,
        )


def test_old_custom_fragment_and_dispatch_types_are_not_public():
    assert extensions_module.make_magi_msa_key is make_magi_msa_key
    assert extensions_module.calc_msa_scheduled is calc_msa_scheduled
    assert not hasattr(extensions_module, "calc_msa_v1_scheduled")
    assert not hasattr(extensions_module, "calc_msa_v2_scheduled")
    assert not hasattr(extensions_module, "MsaIndexerSchedulePlan")
    assert not hasattr(msa_module, "MsaIndexerSchedulePlan")
    assert not hasattr(extensions_module, "calc_msa_with_linear")
    assert not hasattr(extensions_module, "magi_msa_key")
    assert not hasattr(msa_module, "calc_msa_with_linear")
    assert not hasattr(msa_module, "magi_msa_key")
    assert not hasattr(msa_module, "MsaDispatchConfig")
    assert not hasattr(msa_module, "MsaFragment")
    assert not hasattr(msa_module, "MsaFragmentSpec")
    assert not hasattr(msa_module, "MsaBackendBundle")
    assert not hasattr(msa_module, "MsaTreeMeta")
    from magi_attn_extensions.MSA import types

    assert not hasattr(types, "MsaCopySegment")


class _FakeBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def indexer_forward(
        self,
        index_q,
        index_k,
        meta,
        config,
        *,
        backend_state,
        compact_index_k=False,
        ignore_local_block,
    ):
        assert not compact_index_k
        assert not ignore_local_block
        self.calls.append("indexer_forward")
        torch.testing.assert_close(
            meta.fragment_indices,
            torch.arange(
                meta.cu_seqlens_q.numel() - 1,
                dtype=torch.int32,
                device=index_q.device,
            ),
        )
        tokens, heads = index_q.shape[:2]
        return IndexerResult(
            index_map=torch.zeros(
                (tokens, 1, 1), dtype=torch.int32, device=index_q.device
            ),
            backend_contexts=(
                torch.ones((tokens, heads), dtype=torch.int32, device=index_q.device),
                torch.zeros(
                    (tokens, heads), dtype=torch.float32, device=index_q.device
                ),
                torch.zeros(
                    (tokens, heads), dtype=torch.float32, device=index_q.device
                ),
            ),
        )

    def sparse_forward(
        self, q, kv, indexer_result, meta, config, *, ignore_local_block
    ):
        assert not ignore_local_block
        self.calls.append("sparse_forward")
        output = q + kv[: q.shape[0]]
        return SparseForwardResult(
            output=output,
            backend_contexts=(
                torch.zeros(q.shape[:-1], dtype=torch.float32, device=q.device),
            ),
        )

    def kl_backward(
        self,
        q,
        kv,
        index_q,
        index_k,
        index_map,
        indexer_backend_contexts,
        sparse_backend_contexts,
        meta,
        config,
        *,
        compact_index_k=False,
        ignore_local_block=False,
    ):
        assert not compact_index_k
        assert not ignore_local_block
        self.calls.append("kl_backward")
        return torch.full_like(index_q, 5.0), torch.full_like(index_k, 6.0)

    def sparse_backward(
        self,
        dout,
        q,
        kv,
        output,
        index_map,
        indexer_backend_contexts,
        sparse_backend_contexts,
        meta,
        config,
        *,
        sparse_attn_p_mode="",
        q_fp8=None,
        kv_fp8=None,
    ):
        self.calls.append("sparse_backward")
        return dout * 2.0, torch.full_like(kv, 7.0)


class _TestFp8PrecisionAdapter(MsaPrecisionAdapter):
    def quant(self, tensor, operand):
        del operand
        return MsaPrecisionTensor(
            anchor=tensor,
            payload=tensor.detach().to(torch.float8_e4m3fn).contiguous(),
        )

    def dequant(self, tensor):
        return tensor.to(torch.bfloat16)

    def adapt_sparse_bwd_kwargs(self, kwargs, *, q, kv):
        kwargs.update(sparse_attn_p_mode="fp8", q_fp8=q, kv_fp8=kv)
        return kwargs


class _FakeFp8Backend(_FakeBackend):
    def sparse_forward(
        self,
        q,
        kv,
        indexer_result,
        meta,
        config,
        *,
        ignore_local_block,
    ):
        assert not ignore_local_block
        self.calls.append("sparse_forward")
        assert q.dtype == kv.dtype == torch.float8_e4m3fn
        output = q.to(torch.bfloat16) + kv[: q.shape[0]].to(torch.bfloat16)
        return SparseForwardResult(
            output=output,
            backend_contexts=(
                torch.zeros(q.shape[:-1], dtype=torch.float32, device=q.device),
            ),
        )

    def sparse_backward(
        self,
        dout,
        q,
        kv,
        output,
        index_map,
        indexer_backend_contexts,
        sparse_backend_contexts,
        meta,
        config,
        *,
        sparse_attn_p_mode="",
        q_fp8=None,
        kv_fp8=None,
    ):
        self.calls.append("sparse_backward")
        assert sparse_attn_p_mode == "fp8"
        assert q.dtype == kv.dtype == torch.bfloat16
        assert q_fp8 is not None and q_fp8.dtype == torch.float8_e4m3fn
        assert kv_fp8 is not None and kv_fp8.dtype == torch.float8_e4m3fn
        assert torch.equal(q_fp8.to(torch.bfloat16), q)
        assert torch.equal(kv_fp8.to(torch.bfloat16), kv)
        return dout * 2.0, torch.full_like(kv, 7.0)


class _TracingFakeBackend(_FakeBackend):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def indexer_forward(self, *args, **kwargs):
        self.events.append("indexer_forward")
        return super().indexer_forward(*args, **kwargs)

    def sparse_forward(self, *args, **kwargs):
        self.events.append("sparse_forward")
        return super().sparse_forward(*args, **kwargs)

    def kl_backward(self, *args, **kwargs):
        self.events.append("kl_backward")
        return super().kl_backward(*args, **kwargs)

    def sparse_backward(self, *args, **kwargs):
        self.events.append("sparse_backward")
        return super().sparse_backward(*args, **kwargs)


class _Float32IndexGradFakeBackend(_FakeBackend):
    def kl_backward(self, *args, **kwargs):
        dindex_q, dindex_k = super().kl_backward(*args, **kwargs)
        return dindex_q.float(), dindex_k.float()


class _FakeV1Backend(_FakeBackend):
    def indexer_forward(self, index_q, index_k, meta, config, *, backend_state):
        self.calls.append("indexer_forward")
        tokens = index_q.shape[0]
        return IndexerResult(
            index_map=torch.zeros(
                (tokens, 1, 1), dtype=torch.int32, device=index_q.device
            ),
            backend_contexts=(
                torch.zeros((tokens, 1), dtype=torch.float32, device=index_q.device),
            ),
        )

    def kl_backward(self, *args, attention_metadata=None, **kwargs):
        q, kv = args[:2]
        assert attention_metadata == (kv.shape[0], q.shape[1] // kv.shape[1])
        return super().kl_backward(*args, **kwargs)

    def prepare_attention(self, indexer_result, meta, *, total_k, qhead_per_kv):
        self.calls.append("prepare_attention")
        return total_k, qhead_per_kv

    def sparse_forward(
        self, q, kv, indexer_result, meta, config, v=None, *, attention_metadata=None
    ):
        self.calls.append("sparse_forward")
        assert v is not None
        if attention_metadata is not None:
            assert attention_metadata == (kv.shape[0], q.shape[1] // kv.shape[1])
        return SparseForwardResult(
            output=q + kv[: q.shape[0]] + v[: q.shape[0]],
            backend_contexts=(
                torch.zeros(q.shape[:-1], dtype=torch.float32, device=q.device),
            ),
        )

    def sparse_backward(
        self,
        dout,
        q,
        kv,
        output,
        index_map,
        indexer_backend_contexts,
        sparse_backend_contexts,
        meta,
        config,
        v=None,
        *,
        attention_metadata=None,
    ):
        self.calls.append("sparse_backward")
        assert v is not None
        assert attention_metadata == (kv.shape[0], q.shape[1] // kv.shape[1])
        return dout * 2.0, torch.full_like(kv, 7.0), torch.full_like(v, 8.0)


class _FakeFp8V1Backend(_FakeV1Backend):
    def sparse_forward(
        self,
        q,
        kv,
        indexer_result,
        meta,
        config,
        v=None,
        *,
        attention_metadata=None,
    ):
        self.calls.append("sparse_forward")
        assert v is not None
        assert attention_metadata == (kv.shape[0], q.shape[1] // kv.shape[1])
        assert q.dtype == kv.dtype == v.dtype == torch.float8_e4m3fn
        output = (
            q.to(torch.bfloat16)
            + kv[: q.shape[0]].to(torch.bfloat16)
            + v[: q.shape[0]].to(torch.bfloat16)
        )
        return SparseForwardResult(
            output=output,
            backend_contexts=(
                torch.zeros(q.shape[:-1], dtype=torch.float32, device=q.device),
            ),
        )

    def sparse_backward(
        self,
        dout,
        q,
        kv,
        output,
        index_map,
        indexer_backend_contexts,
        sparse_backend_contexts,
        meta,
        config,
        v=None,
        *,
        attention_metadata=None,
        sparse_attn_p_mode="",
        q_fp8=None,
        kv_fp8=None,
    ):
        self.calls.append("sparse_backward")
        assert v is not None
        assert attention_metadata == (kv.shape[0], q.shape[1] // kv.shape[1])
        assert sparse_attn_p_mode == "fp8"
        assert q.dtype == kv.dtype == v.dtype == torch.bfloat16
        assert q_fp8 is not None and q_fp8.dtype == torch.float8_e4m3fn
        assert kv_fp8 is not None and kv_fp8.dtype == torch.float8_e4m3fn
        assert torch.equal(q_fp8.to(torch.bfloat16), q)
        assert torch.equal(kv_fp8.to(torch.bfloat16), kv)
        return dout * 2.0, torch.full_like(kv, 7.0), torch.full_like(v, 8.0)


class _TracingFakeV1Backend(_FakeV1Backend):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def indexer_forward(self, *args, **kwargs):
        self.events.append("indexer_forward")
        return super().indexer_forward(*args, **kwargs)

    def prepare_attention(self, *args, **kwargs):
        self.events.append("prepare_attention")
        return super().prepare_attention(*args, **kwargs)

    def sparse_forward(self, *args, **kwargs):
        self.events.append("sparse_forward")
        return super().sparse_forward(*args, **kwargs)

    def kl_backward(self, *args, **kwargs):
        self.events.append("kl_backward")
        return super().kl_backward(*args, **kwargs)

    def sparse_backward(self, *args, **kwargs):
        self.events.append("sparse_backward")
        return super().sparse_backward(*args, **kwargs)


def _skip_input_validation(*args, deferred_index_k_quant: bool = False) -> None:
    """Fake-backend validator honoring the MSAV2 validator keyword contract."""


def _make_fake_v1_key(cp1_group, fake, *, kl_loss_coeff=1.0):
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(
            fake,
            fake,
            fake,
            _skip_input_validation,
            input_type=MsaV1Inputs,
        ),
        replace=True,
    )
    clear_cache()
    return make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=replace(
            _TEST_MSA_CONFIG,
            softmax_scale=128**-0.5,
            kl_loss_coeff=kl_loss_coeff,
            kernel_backend=MsaKernelBackend.MSAV1,
            topk_blocks=1,
        ),
    )


def test_calc_msa_v1_routes_gradients_and_reuses_attention_metadata(cp1_group):
    fake = _FakeV1Backend()
    key = _make_fake_v1_key(cp1_group, fake)
    device = get_position_ids(key).device
    q, k, v, index_q, index_k = [
        torch.randn(4, 1, 2, device=device, requires_grad=True) for _ in range(5)
    ]

    result = calc_msa(MsaV1Inputs(q, k, v, index_q, index_k), key)
    result.output.sum().backward()

    assert torch.equal(q.grad, torch.full_like(q, 2.0))
    assert torch.equal(k.grad, torch.full_like(k, 7.0))
    assert torch.equal(v.grad, torch.full_like(v, 8.0))
    assert torch.equal(index_q.grad, torch.full_like(index_q, 5.0))
    assert torch.equal(index_k.grad, torch.full_like(index_k, 6.0))
    assert fake.calls == [
        "indexer_forward",
        "prepare_attention",
        "sparse_forward",
        "kl_backward",
        "sparse_backward",
    ]


def test_explicit_chunk_sizes_create_distinct_host_plans(monkeypatch, cp1_group):
    from magi_attn_extensions.MSA import runtime as runtime_module

    fake = _FakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    planner_calls = 0
    original = runtime_module.make_msa_dispatch_meta

    def counted_planner(*args, **kwargs):
        nonlocal planner_calls
        planner_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        runtime_module,
        "make_msa_dispatch_meta",
        counted_planner,
    )
    config = MsaConfig(
        softmax_scale=256**-0.5,
        indexer_softmax_scale=128**-0.5,
        init_blocks=0,
        local_blocks=1,
        kl_loss_coeff=1.0,
        kernel_backend=MsaKernelBackend.MSAV1,
    )
    first = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=config,
        dispatch_config=DispatchConfig(chunk_size=512),
    )
    second = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=config,
        dispatch_config=DispatchConfig(chunk_size=1024),
    )
    assert first != second
    assert first.dispatch_config.chunk_size == 512
    assert second.dispatch_config.chunk_size == 1024
    assert planner_calls == 2


def test_cp1_api_keeps_runtime_private_and_routes_all_gradients(cp1_group):
    fake = _FakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        torch.tensor([0, 4], dtype=torch.int32),
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=1.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )

    global_tokens = torch.arange(4)
    assert torch.equal(dispatch(global_tokens, key), global_tokens)
    first_positions = get_position_ids(key)
    device = first_positions.device
    assert torch.equal(first_positions, torch.arange(4, device=device))
    assert get_position_ids(key).data_ptr() == first_positions.data_ptr()
    assert torch.equal(undispatch(global_tokens, key), global_tokens)

    tensors = [
        torch.randn(4, 1, 2, device=device, requires_grad=True) for _ in range(4)
    ]
    q, shared_kv, index_q, index_k = tensors
    result = calc_msa(
        MsaV2Inputs(
            q=q,
            shared_kv=shared_kv,
            index_q=index_q,
            index_k=index_k,
        ),
        key,
    )
    output = result.output
    output.sum().backward()

    assert torch.equal(q.grad, torch.full_like(q, 2.0))
    assert torch.equal(shared_kv.grad, torch.full_like(shared_kv, 7.0))
    assert torch.equal(index_q.grad, torch.full_like(index_q, 5.0))
    assert torch.equal(index_k.grad, torch.full_like(index_k, 6.0))
    assert fake.calls == [
        "indexer_forward",
        "sparse_forward",
        "kl_backward",
        "sparse_backward",
    ]
    runtime_mgr = get_runtime_mgr(key)
    assert isinstance(runtime_mgr.msa_attn_runtime, MsaAttnRuntime)
    assert isinstance(runtime_mgr.attn_solver, MsaAttnSolver)
    assert not hasattr(runtime_mgr, "comm_meta")
    assert not hasattr(runtime_mgr, "buckets")
    assert not hasattr(runtime_mgr, "bucket_this_rank")
    assert not hasattr(runtime_mgr, "_device_states")
    assert not hasattr(runtime_mgr, "backend")
    assert not hasattr(runtime_mgr, "_scheduled_forward")
    assert not hasattr(runtime_mgr, "_scheduled_backward")
    runtime = runtime_mgr.msa_attn_runtime
    assert runtime.backend.indexer is fake
    assert hasattr(runtime, "_scheduled_forward")
    assert hasattr(runtime, "_scheduled_backward")
    assert runtime.calc_meta.cu_seqlens_q.device == device
    assert not hasattr(runtime, "_device_states")
    assert not hasattr(runtime, "key")
    assert not hasattr(runtime, "attn_solver")


def test_calc_msa_scheduled_schedules_graphs_and_routes_gradients(
    monkeypatch,
    cp1_group,
):
    events: list[str] = []
    observed_grad_modes: list[bool] = []
    observed_index_hidden_requires_grad: list[bool] = []
    fake = _TracingFakeBackend(events)
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=1.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime

    for method_name, event_name in (
        ("_launch_index_k_group_cast", "launch_index_k_group_cast"),
        ("_launch_kv_group_cast", "launch_kv_group_cast"),
        ("_wait_group_cast", "wait_group_cast"),
        ("_launch_index_k_group_reduce", "launch_index_k_group_reduce"),
        ("_launch_kv_group_reduce", "launch_kv_group_reduce"),
        ("_wait_group_reduce", "wait_group_reduce"),
    ):
        original = getattr(runtime, method_name)

        def traced(*args, _original=original, _event=event_name, **kwargs):
            events.append(_event)
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime, method_name, traced)

    device = runtime.calc_meta.cu_seqlens_q.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    index_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    index_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    output_weight = torch.nn.Parameter(torch.randn(2, 3, device=device))

    def record_leaf_backward(name):
        def hook(grad):
            events.append(name)
            return grad

        return hook

    def index_qk(hidden_leaf, _position_ids):
        events.append("index_qk_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        observed_index_hidden_requires_grad.append(hidden_leaf.requires_grad)
        return (
            (hidden_leaf @ index_q_weight).unsqueeze(1),
            (hidden_leaf @ index_k_weight).unsqueeze(1),
        )

    def sparse_qk(hidden_leaf, _position_ids):
        events.append("sparse_qk_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        hidden_leaf.register_hook(record_leaf_backward("sparse_qk_backward"))
        return (
            (hidden_leaf @ sparse_q_weight).unsqueeze(1),
            (hidden_leaf @ sparse_k_weight).unsqueeze(1),
        )

    def output(attention_output):
        events.append("output_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        attention_output.register_hook(record_leaf_backward("output_linear_backward"))
        return attention_output[:, 0] @ output_weight

    schedule_ops = MsaV2ScheduleOps(
        index_qk=index_qk,
        sparse_qk=sparse_qk,
        output=output,
    )
    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=schedule_ops,
    )
    scheduled_output = scheduled_result.output
    assert scheduled_output.shape == (4, 3)
    assert observed_grad_modes == [True, True, True]
    assert observed_index_hidden_requires_grad == [False]
    # Match Megatron's deallocate-pipeline-outputs path: the public output may
    # be pseudo-freed before its C++ autograd-engine entry is invoked with the
    # original-shape gradient received from the next pipeline stage.
    scheduled_output_grad = torch.ones_like(scheduled_output)
    scheduled_output.data = torch.empty(
        (1,),
        dtype=scheduled_output.dtype,
        device=scheduled_output.device,
    )
    Variable._execution_engine.run_backward(
        tensors=(scheduled_output,),
        grad_tensors=(scheduled_output_grad,),
        keep_graph=False,
        create_graph=False,
        inputs=(),
        allow_unreachable=True,
        accumulate_grad=True,
    )

    core_dout = output_weight.detach().sum(dim=1).expand(4, -1)
    expected_hidden_grad = (
        2 * core_dout
    ) @ sparse_q_weight.detach().T + torch.full_like(
        core_dout, 7.0
    ) @ sparse_k_weight.detach().T
    torch.testing.assert_close(hidden.grad, expected_hidden_grad)
    torch.testing.assert_close(
        sparse_q_weight.grad,
        hidden.detach().T @ (2 * core_dout),
    )
    torch.testing.assert_close(
        sparse_k_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 7.0),
    )
    torch.testing.assert_close(
        index_q_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 5.0),
    )
    torch.testing.assert_close(
        index_k_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 6.0),
    )

    assert events == [
        "index_qk_forward",
        "launch_index_k_group_cast",
        "sparse_qk_forward",
        "wait_group_cast",
        "launch_kv_group_cast",
        "indexer_forward",
        "wait_group_cast",
        "sparse_forward",
        "output_forward",
        "launch_kv_group_cast",
        "output_linear_backward",
        "wait_group_cast",
        "launch_index_k_group_cast",
        "sparse_backward",
        "wait_group_cast",
        "launch_kv_group_reduce",
        "kl_backward",
        "wait_group_reduce",
        "launch_index_k_group_reduce",
        "sparse_qk_backward",
        "wait_group_reduce",
    ]


def test_calc_msa_v1_scheduled_orders_collectives_and_routes_gradients(
    monkeypatch,
    cp1_group,
):
    events: list[str] = []
    observed_grad_modes: list[bool] = []
    observed_index_hidden_requires_grad: list[bool] = []
    fake = _TracingFakeV1Backend(events)
    key = _make_fake_v1_key(cp1_group, fake)
    runtime = get_runtime_mgr(key).msa_attn_runtime
    for method_name, event_name in (
        ("_launch_index_k_group_cast", "launch_index_k_group_cast"),
        ("_launch_kv_group_cast", "launch_kv_group_cast"),
        ("_launch_packed_kv_group_cast", "launch_packed_kv_group_cast"),
        ("_wait_group_cast", "wait_group_cast"),
        ("_wait_packed_kv_group_cast", "wait_packed_kv_group_cast"),
        ("_launch_index_k_group_reduce", "launch_index_k_group_reduce"),
        ("_launch_kv_group_reduce", "launch_kv_group_reduce"),
        ("_launch_packed_kv_group_reduce", "launch_packed_kv_group_reduce"),
        ("_wait_group_reduce", "wait_group_reduce"),
        ("_wait_packed_kv_group_reduce", "wait_packed_kv_group_reduce"),
    ):
        original = getattr(runtime, method_name)

        def traced(*args, _original=original, _event=event_name, **kwargs):
            events.append(_event)
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime, method_name, traced)

    device = runtime.calc_meta.cu_seqlens_q.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    index_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    index_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_v_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    output_weight = torch.nn.Parameter(torch.randn(2, 3, device=device))

    def record_leaf_backward(name):
        def hook(grad):
            events.append(name)
            return grad

        return hook

    def index_qk(hidden_leaf, _position_ids):
        events.append("index_qk_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        observed_index_hidden_requires_grad.append(hidden_leaf.requires_grad)
        return (
            (hidden_leaf @ index_q_weight).unsqueeze(1),
            (hidden_leaf @ index_k_weight).unsqueeze(1),
        )

    def sparse_qkv(hidden_leaf, _position_ids):
        events.append("sparse_qkv_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        hidden_leaf.register_hook(record_leaf_backward("sparse_qkv_backward"))
        return (
            (hidden_leaf @ sparse_q_weight).unsqueeze(1),
            (hidden_leaf @ sparse_k_weight).unsqueeze(1),
            (hidden_leaf @ sparse_v_weight).unsqueeze(1),
        )

    def output(attention_output):
        events.append("output_forward")
        observed_grad_modes.append(torch.is_grad_enabled())
        attention_output.register_hook(record_leaf_backward("output_linear_backward"))
        return attention_output[:, 0] @ output_weight

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV1ScheduleOps(
            index_qk=index_qk,
            sparse_qkv=sparse_qkv,
            output=output,
        ),
    )
    scheduled_output = scheduled_result.output
    assert scheduled_output.shape == (4, 3)
    assert observed_grad_modes == [True, True, True]
    assert observed_index_hidden_requires_grad == [False]

    scheduled_output_grad = torch.ones_like(scheduled_output)
    scheduled_output.data = torch.empty(
        (1,),
        dtype=scheduled_output.dtype,
        device=scheduled_output.device,
    )
    Variable._execution_engine.run_backward(
        tensors=(scheduled_output,),
        grad_tensors=(scheduled_output_grad,),
        keep_graph=False,
        create_graph=False,
        inputs=(),
        allow_unreachable=True,
        accumulate_grad=True,
    )

    core_dout = output_weight.detach().sum(dim=1).expand(4, -1)
    expected_hidden_grad = (2 * core_dout) @ sparse_q_weight.detach().T
    expected_hidden_grad += torch.full_like(core_dout, 7.0) @ sparse_k_weight.detach().T
    expected_hidden_grad += torch.full_like(core_dout, 8.0) @ sparse_v_weight.detach().T
    torch.testing.assert_close(hidden.grad, expected_hidden_grad)
    torch.testing.assert_close(
        sparse_q_weight.grad,
        hidden.detach().T @ (2 * core_dout),
    )
    torch.testing.assert_close(
        sparse_k_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 7.0),
    )
    torch.testing.assert_close(
        sparse_v_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 8.0),
    )
    torch.testing.assert_close(
        index_q_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 5.0),
    )
    torch.testing.assert_close(
        index_k_weight.grad,
        hidden.detach().T @ torch.full_like(core_dout, 6.0),
    )
    assert output_weight.grad is not None

    assert events == [
        "index_qk_forward",
        "launch_index_k_group_cast",
        "sparse_qkv_forward",
        "wait_group_cast",
        "launch_packed_kv_group_cast",
        "indexer_forward",
        "prepare_attention",
        "wait_packed_kv_group_cast",
        "sparse_forward",
        "output_forward",
        "launch_packed_kv_group_cast",
        "output_linear_backward",
        "wait_packed_kv_group_cast",
        "launch_index_k_group_cast",
        "sparse_backward",
        "wait_group_cast",
        "launch_packed_kv_group_reduce",
        "kl_backward",
        "wait_packed_kv_group_reduce",
        "launch_index_k_group_reduce",
        "sparse_qkv_backward",
        "wait_group_reduce",
    ]
    assert fake.calls == [
        "indexer_forward",
        "prepare_attention",
        "sparse_forward",
        "sparse_backward",
        "kl_backward",
    ]


@pytest.mark.parametrize(
    ("recompute_qkv_rope", "recompute_sparse_attn"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["retain_all", "recompute_qkv_rope", "recompute_sparse_attn", "recompute_all"],
)
def test_calc_msa_v1_scheduled_recompute_controls_are_independent(
    monkeypatch,
    cp1_group,
    recompute_qkv_rope,
    recompute_sparse_attn,
):
    events: list[str] = []
    fake = _TracingFakeV1Backend(events)
    key = _make_fake_v1_key(cp1_group, fake)
    runtime = get_runtime_mgr(key).msa_attn_runtime
    forward_states = []
    original_scheduled_forward = runtime._scheduled_forward

    def capture_forward_state(*args, **kwargs):
        output, state = original_scheduled_forward(*args, **kwargs)
        forward_states.append(state)
        return output, state

    monkeypatch.setattr(runtime, "_scheduled_forward", capture_forward_state)
    device = runtime.calc_meta.position_ids.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    weights = [torch.nn.Parameter(torch.randn(3, 2, device=device)) for _ in range(5)]
    output_weight = torch.nn.Parameter(torch.randn(2, 3, device=device))

    def index_qk(hidden_leaf, _position_ids):
        events.append("index_qk_forward")
        return (
            (hidden_leaf @ weights[0]).unsqueeze(1),
            (hidden_leaf @ weights[1]).unsqueeze(1),
        )

    def sparse_qkv(hidden_leaf, _position_ids):
        events.append("sparse_qkv_forward")
        return (
            (hidden_leaf @ weights[2]).unsqueeze(1),
            (hidden_leaf @ weights[3]).unsqueeze(1),
            (hidden_leaf @ weights[4]).unsqueeze(1),
        )

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV1ScheduleOps(
            index_qk=index_qk,
            sparse_qkv=sparse_qkv,
            output=lambda attention_output: attention_output[:, 0] @ output_weight,
            recompute_qkv_rope=recompute_qkv_rope,
            recompute_sparse_attn=recompute_sparse_attn,
        ),
    )
    output = scheduled_result.output
    assert len(forward_states) == 1
    state = forward_states[0]
    assert (
        state.output_projection_node.outputs is None
    ) is msa_runtime_module._OUTPUT_EDGE_OWNS_GRAPH
    assert (state.index_projection_node.outputs is None) is recompute_qkv_rope
    assert (state.sparse_projection_node.outputs is None) is recompute_qkv_rope
    assert isinstance(state.core.sparse_result, RecomputeState) is recompute_sparse_attn
    if recompute_sparse_attn:
        assert state.core.sparse_result.forward_output.untyped_storage().nbytes() == 0

    output.sum().backward()

    assert events.count("index_qk_forward") == 1 + int(recompute_qkv_rope)
    assert events.count("sparse_qkv_forward") == 1 + int(recompute_qkv_rope)
    assert events.count("sparse_forward") == 1 + int(recompute_sparse_attn)
    assert hidden.grad is not None
    assert output_weight.grad is not None
    assert all(weight.grad is not None for weight in weights)


@pytest.mark.parametrize("register_core_recompute", [False, True])
def test_calc_msa_v1_scheduled_honors_no_grad(cp1_group, register_core_recompute):
    fake = _FakeV1Backend()
    key = _make_fake_v1_key(cp1_group, fake, kl_loss_coeff=0.0)
    device = get_runtime_mgr(key).msa_attn_runtime.calc_meta.position_ids.device
    grad_modes: list[bool] = []
    core_callbacks = []

    def index_qk(hidden_leaf, _position_ids):
        grad_modes.append(torch.is_grad_enabled())
        value = hidden_leaf[:, :2].unsqueeze(1)
        return value, value

    def sparse_qkv(hidden_leaf, _position_ids):
        grad_modes.append(torch.is_grad_enabled())
        value = hidden_leaf[:, :2].unsqueeze(1)
        return value, value, value

    def output(attention_output):
        grad_modes.append(torch.is_grad_enabled())
        return attention_output

    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    with torch.no_grad():
        scheduled_result = calc_msa_scheduled(
            hidden,
            key,
            schedule_ops=MsaV1ScheduleOps(
                index_qk=index_qk,
                sparse_qkv=sparse_qkv,
                output=output,
                recompute_qkv_rope=True,
                recompute_sparse_attn=True,
                register_core_recompute=(
                    core_callbacks.append if register_core_recompute else None
                ),
            ),
        )
    result = scheduled_result.output
    assert grad_modes == [False, False, False]
    assert not core_callbacks
    assert not result.requires_grad


def test_msa_schedule_node_release_drops_owned_storage_without_resizing_input(
    cp1_group,
):
    del cp1_group
    device = torch.device("cuda", torch.cuda.current_device())
    original = torch.empty(
        8 * 1024 * 1024,
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    input_view = original.view(1024, -1)
    original_storage_bytes = original.untyped_storage().nbytes()
    allocated_before_output = torch.cuda.memory_allocated(device)

    node = ScheduleNode(lambda tensor: tensor.square())
    output = node.forward(input_view)
    assert node.inputs is not None
    input_leaf = node.inputs[0]
    assert input_view._base is not None
    assert input_leaf._base is None
    assert (
        input_leaf.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
    )

    output_tensor = output.payload
    output_ref = weakref.ref(output_tensor)
    input_leaf_ref = weakref.ref(input_leaf)
    output_bytes = output_tensor.nbytes
    allocated_with_output = torch.cuda.memory_allocated(device)
    del output, output_tensor, input_leaf, input_view
    node.release()
    gc.collect()
    torch.cuda.synchronize(device)

    assert output_ref() is None
    assert input_leaf_ref() is None
    assert original.untyped_storage().nbytes() == original_storage_bytes
    assert allocated_with_output - torch.cuda.memory_allocated(device) >= output_bytes
    assert torch.cuda.memory_allocated(device) <= allocated_before_output


def test_msa_schedule_node_enters_distinct_forward_and_recompute_contexts():
    events: list[str] = []

    @contextmanager
    def record_context(name: str):
        events.append(f"enter_{name}")
        try:
            yield
        finally:
            events.append(f"exit_{name}")

    context_calls = 0

    def context_fn():
        nonlocal context_calls
        context_calls += 1
        return record_context("forward"), record_context("recompute")

    def forward(tensor):
        events.append(
            "forward_with_grad" if torch.is_grad_enabled() else "forward_no_grad"
        )
        return tensor.square()

    node = ScheduleNode(forward, recompute=True, context_fn=context_fn)
    output = node.forward(torch.ones(2, requires_grad=True))
    torch.testing.assert_close(output.payload, torch.ones(2))
    assert events == ["enter_forward", "forward_no_grad", "exit_forward"]

    recomputed = node.recompute()
    torch.testing.assert_close(recomputed.payload, torch.ones(2))
    assert events == [
        "enter_forward",
        "forward_no_grad",
        "exit_forward",
        "enter_recompute",
        "forward_with_grad",
        "exit_recompute",
    ]
    assert context_calls == 1


def test_msa_schedule_node_does_not_create_context_without_recompute():
    def context_fn():
        raise AssertionError("context_fn must not run when the graph is retained")

    node = ScheduleNode(lambda tensor: tensor.square(), context_fn=context_fn)
    output = node.forward(torch.ones(2, requires_grad=True))
    assert output.anchor.requires_grad


@pytest.mark.parametrize(
    "retain_outputs",
    [True] + ([False] if msa_runtime_module._OUTPUT_EDGE_OWNS_GRAPH else []),
)
def test_msa_schedule_node_routes_fp8_activation_gradient_through_anchor(
    retain_outputs,
):
    value = torch.randn(17, dtype=torch.bfloat16, requires_grad=True)

    node = ScheduleNode(
        lambda tensor: tensor.square(),
        retain_outputs=retain_outputs,
        precision_adapter=_TestFp8PrecisionAdapter(),
        output_operands=("q",),
    )
    activation = node.forward(value)
    assert activation.payload.dtype == torch.float8_e4m3fn
    assert not activation.payload.requires_grad

    (grad,) = node.backward((torch.ones_like(value),))
    torch.testing.assert_close(grad, 2 * value)


def test_msa_precision_tensor_validates_contracts():
    anchor = torch.empty(4, dtype=torch.bfloat16)
    payload = torch.empty(4, dtype=torch.float8_e4m3fn)
    MsaPrecisionTensor(anchor=anchor, payload=payload)
    MsaPrecisionTensor(anchor=anchor, payload=anchor)

    with pytest.raises(ValueError, match="shapes must match"):
        MsaPrecisionTensor(anchor=anchor, payload=payload[:2])

    adapter = MsaPrecisionAdapter()
    activation = adapter.quant(anchor, "q")
    assert activation.anchor is anchor
    assert activation.payload is anchor
    assert adapter.dequant(anchor) is anchor
    marker = object()
    kwargs = {"marker": marker}
    assert adapter.adapt_sparse_bwd_kwargs(kwargs, q=anchor, kv=anchor) is kwargs

    fp8_kwargs = _TestFp8PrecisionAdapter().adapt_sparse_bwd_kwargs(
        kwargs, q=payload, kv=payload
    )
    assert fp8_kwargs is kwargs
    assert fp8_kwargs["marker"] is marker
    assert fp8_kwargs["sparse_attn_p_mode"] == "fp8"
    assert fp8_kwargs["q_fp8"] is payload and fp8_kwargs["kv_fp8"] is payload


def test_calc_msa_v2_scheduled_routes_fp8_payloads_and_bf16_gradients(
    cp1_group,
):
    fake = _FakeFp8Backend()
    register_msa_backend(
        MsaKernelBackend.MSAV2,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key([0, 4], cp1_group, config=_TEST_MSA_CONFIG)
    device = get_position_ids(key).device
    hidden = torch.randn(4, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = [
        torch.nn.Parameter(torch.randn(3, 2, device=device, dtype=torch.bfloat16) * 0.1)
        for _ in range(4)
    ]
    output_weight = torch.nn.Parameter(
        torch.randn(2, 3, device=device, dtype=torch.bfloat16) * 0.1
    )

    def index_qk(hidden_leaf, _position_ids):
        return tuple(
            (hidden_leaf @ weight).unsqueeze(1).contiguous() for weight in weights[:2]
        )

    def sparse_qk(hidden_leaf, _position_ids):
        return tuple(
            (hidden_leaf @ weight).unsqueeze(1).contiguous() for weight in weights[2:]
        )

    result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV2ScheduleOps(
            index_qk=index_qk,
            sparse_qk=sparse_qk,
            output=lambda attention_output: attention_output[:, 0] @ output_weight,
            precision_adapter=_TestFp8PrecisionAdapter(),
        ),
    )
    result.output.sum().backward()

    assert hidden.grad is not None and hidden.grad.dtype == torch.bfloat16
    assert all(weight.grad is not None for weight in weights)
    assert output_weight.grad is not None
    assert fake.calls == [
        "indexer_forward",
        "sparse_forward",
        "sparse_backward",
        "kl_backward",
    ]


def test_calc_msa_v1_scheduled_routes_fp8_payloads_and_bf16_gradients(
    cp1_group,
):
    fake = _FakeFp8V1Backend()
    key = _make_fake_v1_key(cp1_group, fake)
    device = get_position_ids(key).device
    hidden = torch.randn(4, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = [
        torch.nn.Parameter(torch.randn(3, 2, device=device, dtype=torch.bfloat16) * 0.1)
        for _ in range(5)
    ]
    output_weight = torch.nn.Parameter(
        torch.randn(2, 3, device=device, dtype=torch.bfloat16) * 0.1
    )

    def index_qk(hidden_leaf, _position_ids):
        return tuple(
            (hidden_leaf @ weight).unsqueeze(1).contiguous() for weight in weights[:2]
        )

    def sparse_qkv(hidden_leaf, _position_ids):
        return tuple(
            (hidden_leaf @ weight).unsqueeze(1).contiguous() for weight in weights[2:]
        )

    result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV1ScheduleOps(
            index_qk=index_qk,
            sparse_qkv=sparse_qkv,
            output=lambda attention_output: attention_output[:, 0] @ output_weight,
            precision_adapter=_TestFp8PrecisionAdapter(),
        ),
    )
    result.output.sum().backward()

    assert hidden.grad is not None and hidden.grad.dtype == torch.bfloat16
    assert all(weight.grad is not None for weight in weights)
    assert output_weight.grad is not None
    assert fake.calls == [
        "indexer_forward",
        "prepare_attention",
        "sparse_forward",
        "sparse_backward",
        "kl_backward",
    ]


@pytest.mark.parametrize(
    ("recompute_qkv_rope", "recompute_sparse_attn"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["retain_all", "recompute_qkv_rope", "recompute_sparse_attn", "recompute_all"],
)
def test_calc_msa_scheduled_recompute_controls_are_independent(
    monkeypatch,
    cp1_group,
    recompute_qkv_rope,
    recompute_sparse_attn,
):
    events: list[str] = []
    fake = _TracingFakeBackend(events)
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=1.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    forward_states = []
    original_scheduled_forward = runtime._scheduled_forward

    def capture_forward_state(*args, **kwargs):
        output, state = original_scheduled_forward(*args, **kwargs)
        forward_states.append(state)
        return output, state

    monkeypatch.setattr(runtime, "_scheduled_forward", capture_forward_state)
    device = runtime.calc_meta.position_ids.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    weights = [torch.nn.Parameter(torch.randn(3, 2, device=device)) for _ in range(4)]
    output_weight = torch.nn.Parameter(torch.randn(2, 3, device=device))

    def index_qk(hidden_leaf, _position_ids):
        events.append("index_qk_forward")
        return (
            (hidden_leaf @ weights[0]).unsqueeze(1),
            (hidden_leaf @ weights[1]).unsqueeze(1),
        )

    def sparse_qk(hidden_leaf, _position_ids):
        events.append("sparse_qk_forward")
        return (
            (hidden_leaf @ weights[2]).unsqueeze(1),
            (hidden_leaf @ weights[3]).unsqueeze(1),
        )

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV2ScheduleOps(
            index_qk=index_qk,
            sparse_qk=sparse_qk,
            output=lambda attention_output: attention_output[:, 0] @ output_weight,
            recompute_qkv_rope=recompute_qkv_rope,
            recompute_sparse_attn=recompute_sparse_attn,
        ),
    )
    output = scheduled_result.output

    assert len(forward_states) == 1
    state = forward_states[0]
    assert (
        state.output_projection_node.outputs is None
    ) is msa_runtime_module._OUTPUT_EDGE_OWNS_GRAPH
    assert (state.index_projection_node.outputs is None) is recompute_qkv_rope
    assert (state.sparse_projection_node.outputs is None) is recompute_qkv_rope
    assert isinstance(state.core.sparse_result, RecomputeState) is recompute_sparse_attn
    if recompute_sparse_attn:
        assert state.core.sparse_result.forward_output.untyped_storage().nbytes() == 0

    output.sum().backward()

    assert events.count("index_qk_forward") == 1 + int(recompute_qkv_rope)
    assert events.count("sparse_qk_forward") == 1 + int(recompute_qkv_rope)
    assert events.count("sparse_forward") == 1 + int(recompute_sparse_attn)
    assert hidden.grad is not None
    assert output_weight.grad is not None
    assert all(weight.grad is not None for weight in weights)


def test_calc_msa_scheduled_recomputes_qk_and_sparse_with_overlap_order(
    monkeypatch,
    cp1_group,
):
    events: list[str] = []
    fake = _TracingFakeBackend(events)
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=1.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    forward_states = []
    original_scheduled_forward = runtime._scheduled_forward

    def capture_forward_state(*args, **kwargs):
        output, state = original_scheduled_forward(*args, **kwargs)
        forward_states.append(state)
        return output, state

    monkeypatch.setattr(runtime, "_scheduled_forward", capture_forward_state)
    for method_name, event_name in (
        ("_launch_index_k_group_cast", "launch_index_k_group_cast"),
        ("_launch_kv_group_cast", "launch_kv_group_cast"),
        ("_wait_group_cast", "wait_group_cast"),
        ("_launch_index_k_group_reduce", "launch_index_k_group_reduce"),
        ("_launch_kv_group_reduce", "launch_kv_group_reduce"),
        ("_wait_group_reduce", "wait_group_reduce"),
    ):
        original = getattr(runtime, method_name)

        def traced(*args, _original=original, _event=event_name, **kwargs):
            events.append(_event)
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime, method_name, traced)

    device = runtime.calc_meta.position_ids.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    weights = [torch.nn.Parameter(torch.randn(3, 2, device=device)) for _ in range(4)]
    output_weight = torch.nn.Parameter(torch.randn(2, 3, device=device))

    def index_qk(hidden_leaf, _position_ids):
        events.append("index_qk_forward")
        return (
            (hidden_leaf @ weights[0]).unsqueeze(1),
            (hidden_leaf @ weights[1]).unsqueeze(1),
        )

    def sparse_qk(hidden_leaf, _position_ids):
        events.append("sparse_qk_forward")
        if torch.is_grad_enabled():
            hidden_leaf.register_hook(
                lambda grad: events.append("sparse_qk_backward") or grad
            )
        return (
            (hidden_leaf @ weights[2]).unsqueeze(1),
            (hidden_leaf @ weights[3]).unsqueeze(1),
        )

    def output(attention_output):
        events.append("output_forward")
        attention_output.register_hook(
            lambda grad: events.append("output_linear_backward") or grad
        )
        return attention_output[:, 0] @ output_weight

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV2ScheduleOps(
            index_qk=index_qk,
            sparse_qk=sparse_qk,
            output=output,
            recompute_qkv_rope=True,
            recompute_sparse_attn=True,
        ),
    )
    scheduled_output = scheduled_result.output
    assert len(forward_states) == 1
    forward_state = forward_states[0]
    assert forward_state.index_projection_node.outputs is None
    assert forward_state.sparse_projection_node.outputs is None
    recompute_state = forward_state.core.sparse_result
    assert isinstance(recompute_state, RecomputeState)
    assert recompute_state.forward_output.untyped_storage().nbytes() == 0
    scheduled_output.sum().backward()

    core_dout = output_weight.detach().sum(dim=1).expand(4, -1)
    expected_hidden_grad = (2 * core_dout) @ weights[2].detach().T
    expected_hidden_grad += torch.full_like(core_dout, 7.0) @ weights[3].detach().T
    torch.testing.assert_close(hidden.grad, expected_hidden_grad)
    torch.testing.assert_close(
        weights[0].grad,
        hidden.detach().T @ torch.full_like(core_dout, 5.0),
    )
    torch.testing.assert_close(
        weights[1].grad,
        hidden.detach().T @ torch.full_like(core_dout, 6.0),
    )
    torch.testing.assert_close(
        weights[2].grad,
        hidden.detach().T @ (2 * core_dout),
    )
    torch.testing.assert_close(
        weights[3].grad,
        hidden.detach().T @ torch.full_like(core_dout, 7.0),
    )
    assert output_weight.grad is not None
    assert events == [
        "index_qk_forward",
        "launch_index_k_group_cast",
        "sparse_qk_forward",
        "wait_group_cast",
        "launch_kv_group_cast",
        "indexer_forward",
        "wait_group_cast",
        "sparse_forward",
        "output_forward",
        "sparse_qk_forward",
        "launch_kv_group_cast",
        "index_qk_forward",
        "wait_group_cast",
        "launch_index_k_group_cast",
        "sparse_forward",
        "output_linear_backward",
        "sparse_backward",
        "wait_group_cast",
        "launch_kv_group_reduce",
        "kl_backward",
        "wait_group_reduce",
        "launch_index_k_group_reduce",
        "sparse_qk_backward",
        "wait_group_reduce",
    ]


@pytest.mark.parametrize("register_core_recompute", [False, True])
def test_calc_msa_scheduled_honors_no_grad_with_recompute_enabled(
    cp1_group, register_core_recompute
):
    fake = _FakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    device = get_runtime_mgr(key).msa_attn_runtime.calc_meta.position_ids.device
    grad_modes: list[bool] = []

    def qk(hidden_leaf, _position_ids):
        grad_modes.append(torch.is_grad_enabled())
        value = hidden_leaf[:, :2].unsqueeze(1)
        return value, value

    def output(attention_output):
        grad_modes.append(torch.is_grad_enabled())
        return attention_output

    schedule_ops = MsaV2ScheduleOps(index_qk=qk, sparse_qk=qk, output=output)
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    with torch.no_grad():
        scheduled_result = calc_msa_scheduled(
            hidden,
            key,
            schedule_ops=schedule_ops,
        )
    result = scheduled_result.output
    assert grad_modes == [False, False, False]
    assert not result.requires_grad

    forward_only = calc_msa_scheduled(
        hidden.detach(),
        key,
        schedule_ops=schedule_ops,
    )
    assert not forward_only.output.requires_grad

    with torch.no_grad():
        core_callbacks = []
        recompute_result = calc_msa_scheduled(
            hidden,
            key,
            schedule_ops=replace(
                schedule_ops,
                recompute_qkv_rope=True,
                recompute_sparse_attn=True,
                register_core_recompute=(
                    core_callbacks.append if register_core_recompute else None
                ),
            ),
        )
    assert not core_callbacks
    assert not recompute_result.output.requires_grad


@pytest.mark.parametrize("high_precision_reduce", [False, True])
def test_scheduled_uses_configured_group_reduce_dtype(
    monkeypatch,
    cp1_group,
    high_precision_reduce,
):
    fake = _Float32IndexGradFakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=1.0,
            kernel_backend=MsaKernelBackend.MSAV1,
            high_precision_reduce=high_precision_reduce,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    reduce_input_dtypes = {}
    original_index_launch = runtime._launch_index_k_group_reduce
    original_shared_launch = runtime._launch_kv_group_reduce

    def capture_index_dtype(required_dindex_k, input_dtype):
        work = original_index_launch(required_dindex_k, input_dtype)
        reduce_input_dtypes["index"] = work.output.dtype
        return work

    def capture_shared_dtype(required_dshared_kv, input_dtype):
        work = original_shared_launch(required_dshared_kv, input_dtype)
        reduce_input_dtypes["shared"] = work.output.dtype
        return work

    monkeypatch.setattr(
        runtime,
        "_launch_index_k_group_reduce",
        capture_index_dtype,
    )
    monkeypatch.setattr(
        runtime,
        "_launch_kv_group_reduce",
        capture_shared_dtype,
    )
    device = runtime.calc_meta.position_ids.device
    hidden = torch.randn(
        4,
        3,
        dtype=torch.bfloat16,
        device=device,
        requires_grad=True,
    )
    weights = [
        torch.nn.Parameter(torch.randn(3, 2, dtype=torch.bfloat16, device=device))
        for _ in range(4)
    ]

    def index_qk(hidden_leaf, _position_ids):
        return (
            (hidden_leaf @ weights[0]).unsqueeze(1),
            (hidden_leaf @ weights[1]).unsqueeze(1),
        )

    def sparse_qk(hidden_leaf, _position_ids):
        return (
            (hidden_leaf @ weights[2]).unsqueeze(1),
            (hidden_leaf @ weights[3]).unsqueeze(1),
        )

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV2ScheduleOps(
            index_qk=index_qk,
            sparse_qk=sparse_qk,
            output=lambda attention_output: attention_output,
        ),
    )
    output = scheduled_result.output
    output.sum().backward()
    expected_dtype = torch.float32 if high_precision_reduce else torch.bfloat16
    assert reduce_input_dtypes == {
        "index": expected_dtype,
        "shared": expected_dtype,
    }


def test_scheduled_zero_kl_drives_zero_index_parameter_gradients(
    monkeypatch,
    cp1_group,
):
    fake = _FakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    index_cast_count = 0
    original_launch = runtime._launch_index_k_group_cast

    def counted_launch(*args, **kwargs):
        nonlocal index_cast_count
        index_cast_count += 1
        return original_launch(*args, **kwargs)

    monkeypatch.setattr(runtime, "_launch_index_k_group_cast", counted_launch)
    device = runtime.calc_meta.position_ids.device
    hidden = torch.randn(4, 3, device=device, requires_grad=True)
    index_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    index_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_q_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))
    sparse_k_weight = torch.nn.Parameter(torch.randn(3, 2, device=device))

    def index_qk(hidden_leaf, _position_ids):
        return (
            (hidden_leaf @ index_q_weight).unsqueeze(1),
            (hidden_leaf @ index_k_weight).unsqueeze(1),
        )

    def sparse_qk(hidden_leaf, _position_ids):
        return (
            (hidden_leaf @ sparse_q_weight).unsqueeze(1),
            (hidden_leaf @ sparse_k_weight).unsqueeze(1),
        )

    scheduled_result = calc_msa_scheduled(
        hidden,
        key,
        schedule_ops=MsaV2ScheduleOps(
            index_qk=index_qk,
            sparse_qk=sparse_qk,
            output=lambda attention_output: attention_output,
        ),
    )
    output = scheduled_result.output
    output.sum().backward()
    assert index_cast_count == 1
    assert index_q_weight.grad is not None and index_k_weight.grad is not None
    assert torch.count_nonzero(index_q_weight.grad) == 0
    assert torch.count_nonzero(index_k_weight.grad) == 0
    assert "kl_backward" not in fake.calls


def test_backward_skips_kl_communication_when_coeff_is_zero(
    monkeypatch,
    cp1_group,
):
    fake = _FakeBackend()
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
        replace=True,
    )
    clear_cache()
    key = make_magi_msa_key(
        [0, 4],
        cp1_group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.0,
            kernel_backend=MsaKernelBackend.MSAV1,
        ),
    )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    fetch_count = 0
    reduce_count = 0
    original_fetch = runtime._fetch_required_k
    original_reduce = runtime._reduce_required_dk

    def counted_fetch(*args, **kwargs):
        nonlocal fetch_count
        fetch_count += 1
        return original_fetch(*args, **kwargs)

    def counted_reduce(*args, **kwargs):
        nonlocal reduce_count
        reduce_count += 1
        return original_reduce(*args, **kwargs)

    monkeypatch.setattr(runtime, "_fetch_required_k", counted_fetch)
    monkeypatch.setattr(runtime, "_reduce_required_dk", counted_reduce)

    device = runtime.calc_meta.cu_seqlens_q.device
    q = torch.randn(4, 1, 2, device=device, requires_grad=True)
    shared_kv = torch.randn(4, 1, 2, device=device)
    index_q = torch.randn(4, 1, 2, device=device, requires_grad=True)
    index_k = torch.randn(4, 1, 2, device=device, requires_grad=True)

    result = calc_msa(
        MsaV2Inputs(
            q=q,
            shared_kv=shared_kv,
            index_q=index_q,
            index_k=index_k,
        ),
        key,
    )
    output = result.output
    assert fetch_count == 2
    output.sum().backward()

    # Backward still follows Megatron's full sparse-attention backward, but a
    # zero KL coefficient skips the index-K fetch and index-gradient reduce.
    assert fetch_count == 3
    assert reduce_count == 1
    assert torch.equal(q.grad, torch.full_like(q, 2.0))
    assert torch.equal(index_q.grad, torch.zeros_like(index_q))
    assert torch.equal(index_k.grad, torch.zeros_like(index_k))
    assert fake.calls == [
        "indexer_forward",
        "sparse_forward",
        "sparse_backward",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_key_rejects_cuda_cu_seqlens_before_any_tensor_host_read(
    monkeypatch,
    cp1_group,
):
    register_msa_backend(
        MsaKernelBackend.MSAV1,
        lambda: MsaBackend(None, None, None, _skip_input_validation),
        replace=True,
    )
    cuda_cu_seqlens = torch.tensor([0, 4], dtype=torch.int32, device="cuda")

    def fail(*_args, **_kwargs):
        raise AssertionError("CUDA metadata must not be read by Python")

    monkeypatch.setattr(torch.Tensor, "cpu", fail)
    monkeypatch.setattr(torch.Tensor, "item", fail)
    monkeypatch.setattr(torch.Tensor, "tolist", fail)
    with pytest.raises(ValueError, match="CPU cu_seqlens"):
        make_magi_msa_key(
            cuda_cu_seqlens,
            cp1_group,
            config=MsaConfig(
                softmax_scale=256**-0.5,
                indexer_softmax_scale=128**-0.5,
                init_blocks=0,
                local_blocks=1,
                kl_loss_coeff=1.0,
                kernel_backend=MsaKernelBackend.MSAV1,
            ),
        )


@pytest.mark.parametrize("alg_name", ["minheap", "sequential"])
@pytest.mark.parametrize(
    "cu_seqlens,cp_size,chunk_size",
    [
        ((0, 8192), 4, 512),  # one long doc: 3-4 fragments per rank
        ((0, 5120, 8192), 4, 512),  # mixed docs
        ((0, 300, 8492), 8, 256),  # tiny + long doc, deeper split
        ((0, 8192), 2, 2048),
    ],
)
def test_same_doc_fragments_are_doc_position_monotone(
    alg_name, cu_seqlens, cp_size, chunk_size
):
    from types import SimpleNamespace

    from magi_attn_extensions.MSA.solver import MsaAttnSolver
    from magi_attn_extensions.MSA.utils import make_msa_dispatch_meta

    from magi_attention.config import MinHeapDispatchAlg, SequentialDispatchAlg
    from magi_attention.meta.solver.dispatch_solver import (
        DispatchConfig as NativeDispatchConfig,
    )

    alg = MinHeapDispatchAlg() if alg_name == "minheap" else SequentialDispatchAlg()
    q_ranges, k_ranges, mask_types = make_causal_self_attn_ranges(cu_seqlens)
    for rank in range(cp_size):
        dispatch_meta_q, dispatch_meta_k = make_msa_dispatch_meta(
            cu_seqlens,
            cp_size,
            rank,
            NativeDispatchConfig(chunk_size=chunk_size, alg=alg, uneven_shard=True),
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_mask_type=mask_types,
        )
        solver = MsaAttnSolver(
            key=SimpleNamespace(
                cu_seqlens=cu_seqlens,
                cp_size=cp_size,
                config=_TEST_MSA_CONFIG,
                cp_group=None,
                dispatch_config=None,
                cp_mesh=None,
                q_ranges=q_ranges,
                k_ranges=k_ranges,
                attn_mask_type=tuple(mask_types),
            ),
            rank=rank,
            dispatch_meta_q=dispatch_meta_q,
            dispatch_meta_k=dispatch_meta_k,
        )
        solver.solve()
        last_q_start_per_doc: dict[int, int] = {}
        for q_range in solver.q_ranges_this_rank:
            doc = cu_seqlens[bisect_right(cu_seqlens, q_range.start) - 1]
            previous = last_q_start_per_doc.get(doc)
            assert previous is None or q_range.start > previous, (
                f"{alg_name} rank{rank} doc@{doc}: fragment order "
                f"{previous} -> {q_range.start} is not ascending"
            )
            last_q_start_per_doc[doc] = q_range.start


@pytest.mark.parametrize("v1", [True, False], ids=["v1", "v2"])
@pytest.mark.parametrize(
    "recompute", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("kl_coeff", [0.0, 1.0])
@pytest.mark.parametrize("precision", ["fp32", "fp8", "qat_fp8", "qat_nvfp4"])
@pytest.mark.parametrize("core_replay", [None, "before_cast", "after_cast", "after_kl"])
def test_prefetched_backward_matches_normal_backward(
    cp1_group, monkeypatch, v1, recompute, kl_coeff, precision, core_replay
):
    """Prepare two live invocations without gradients, then consume in reverse order."""
    compute_stream = torch.cuda.current_stream()
    events = []
    forward_events = []
    fp8 = precision != "fp32"
    dtype = torch.bfloat16 if fp8 else torch.float32
    projection_dim = 128 if fp8 else 2
    if precision.startswith("qat_"):
        qat_module = pytest.importorskip("megatron.core.qat.fp8_attention")
        kv_mode = "nvfp4" if precision == "qat_nvfp4" else "fp8"
        precision_adapter = qat_module.MagiMsaQATPrecisionAdapter(
            ("fp8", kv_mode, "fp8", kv_mode), probability_mode="fp8"
        )
    else:
        precision_adapter = _TestFp8PrecisionAdapter() if fp8 else MsaPrecisionAdapter()
    if fp8:
        fake = _FakeFp8V1Backend() if v1 else _FakeFp8Backend()
        for method_name in (
            "indexer_forward",
            "sparse_forward",
            "sparse_backward",
            "kl_backward",
        ):
            original = getattr(fake, method_name)

            def trace(*args, _original=original, _name=method_name, **kwargs):
                events.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(fake, method_name, trace)
    else:
        fake = _TracingFakeV1Backend(events) if v1 else _TracingFakeBackend(events)
    for method_name in ("indexer_forward", "sparse_forward") + (
        ("prepare_attention",) if v1 else ()
    ):
        original = getattr(fake, method_name)

        def trace_forward(*args, _original=original, _name=method_name, **kwargs):
            forward_events.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(fake, method_name, trace_forward)
    if v1:
        key = _make_fake_v1_key(cp1_group, fake, kl_loss_coeff=kl_coeff)
    else:
        register_msa_backend(
            MsaKernelBackend.MSAV2,
            lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
            replace=True,
        )
        clear_cache()
        key = make_magi_msa_key(
            [0, 4], cp1_group, config=replace(_TEST_MSA_CONFIG, kl_loss_coeff=kl_coeff)
        )
    runtime = get_runtime_mgr(key).msa_attn_runtime
    forward_states = []
    original_forward = runtime._scheduled_forward

    def capture_forward(*args, **kwargs):
        output, state = original_forward(*args, **kwargs)
        for node in (state.sparse_projection_node, state.index_projection_node):
            original_recompute = node.recompute

            def recompute_on_compute(_original=original_recompute):
                assert torch.cuda.current_stream() == compute_stream
                return _original()

            monkeypatch.setattr(node, "recompute", recompute_on_compute)
        forward_states.append(state)
        return output, state

    monkeypatch.setattr(runtime, "_scheduled_forward", capture_forward)
    active_reduce = {}
    launching_casts = False
    cast_launches = []
    for method_name in (
        "_launch_kv_group_cast",
        "_launch_packed_kv_group_cast",
        "_launch_index_k_group_cast",
    ):
        original = getattr(runtime, method_name)

        def launch_cast(*args, _original=original, _name=method_name, **kwargs):
            forward_events.append(_name)
            if fp8:
                assert all(tensor.dtype == torch.float8_e4m3fn for tensor in args)
            if launching_casts:
                assert not torch.is_grad_enabled()
                assert torch.cuda.current_stream() == compute_stream
                cast_launches.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime, method_name, launch_cast)
    for method_name in ("_wait_group_cast", "_wait_packed_kv_group_cast"):
        original = getattr(runtime, method_name)

        def wait_cast(*args, _original=original, _name=method_name, **kwargs):
            forward_events.append(_name)
            assert (
                not launching_casts
            ), "prefetch_stage_recompute must launch both casts without waiting"
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime, method_name, wait_cast)
    kv_launch = "_launch_packed_kv_group_reduce" if v1 else "_launch_kv_group_reduce"
    kv_wait = "_wait_packed_kv_group_reduce" if v1 else "_wait_group_reduce"
    for method_name, kind in (
        ("_launch_index_k_group_reduce", "index"),
        (kv_launch, "kv"),
    ):
        original = getattr(runtime, method_name)

        def launch(*args, _original=original, _kind=kind, **kwargs):
            # Work handles may coexist: the backend serializes workspace reuse.
            events.append(f"launch_{_kind}_reduce")
            work = _original(*args, **kwargs)
            active_reduce[id(work)] = _kind
            return work

        monkeypatch.setattr(runtime, method_name, launch)
    for method_name in {"_wait_group_reduce", kv_wait}:
        original = getattr(runtime, method_name)

        def wait(work, *args, _original=original, **kwargs):
            kind = active_reduce.pop(id(work))
            events.append(f"join_{kind}_reduce")
            return _original(work, *args, **kwargs)

        monkeypatch.setattr(runtime, method_name, wait)

    device = get_position_ids(key).device

    def run(early, replay):
        nonlocal launching_casts
        forward_states.clear()
        forward_events.clear()
        torch.manual_seed(1234)
        weights = [
            torch.nn.Parameter(
                torch.randn(3, projection_dim, device=device, dtype=dtype) * 0.1
            )
            for _ in range(5)
        ]
        output_weight = torch.nn.Parameter(
            torch.randn(projection_dim, 3, device=device, dtype=dtype) * 0.1
        )
        handles = []
        core_callbacks = []

        def project(hidden, index):
            if index in (0, 2):
                forward_events.append(
                    "index_projection" if index == 0 else "sparse_projection"
                )
            output = (hidden @ weights[index]).unsqueeze(1)
            if output.requires_grad and index in (0, 2):
                name = (
                    "index_projection_backward"
                    if index == 0
                    else "sparse_projection_backward"
                )
                output.register_hook(lambda grad: events.append(name) or grad)
            return output

        def output_projection(core):
            forward_events.append("output_projection")
            output = core[:, 0] @ output_weight
            output.register_hook(lambda grad: events.append("output_backward") or grad)
            return output

        common = dict(
            index_qk=lambda h, p: (project(h, 0), project(h, 1)),
            output=output_projection,
            recompute_qkv_rope=recompute[0],
            recompute_sparse_attn=recompute[1],
            backward_handle_callback=handles.append if early else None,
            register_core_recompute=(core_callbacks.append if replay else None),
            precision_adapter=precision_adapter,
        )
        ops = (
            MsaV1ScheduleOps(
                sparse_qkv=lambda h, p: tuple(project(h, i) for i in (2, 3, 4)),
                **common,
            )
            if v1
            else MsaV2ScheduleOps(
                sparse_qk=lambda h, p: (project(h, 2), project(h, 3)), **common
            )
        )
        inputs = [
            torch.randn(4, 3, device=device, dtype=dtype, requires_grad=True)
            for _ in range(2)
        ]
        outputs = [calc_msa_scheduled(h, key, schedule_ops=ops).output for h in inputs]
        expected_forward = [
            "index_projection",
            "_launch_index_k_group_cast",
            "sparse_projection",
            "_wait_group_cast",
            "_launch_packed_kv_group_cast" if v1 else "_launch_kv_group_cast",
            "indexer_forward",
        ]
        if v1:
            expected_forward.append("prepare_attention")
        expected_forward += [
            "_wait_packed_kv_group_cast" if v1 else "_wait_group_cast",
            "sparse_forward",
            "output_projection",
        ]
        assert forward_events == expected_forward * len(inputs)
        assert len(forward_states) == 2
        assert all((state.ticket is not None) is early for state in forward_states)
        if early:
            assert forward_states[0].ticket is not forward_states[1].ticket
        assert len(handles) == (2 if early else 0)
        if early:
            assert handles[0] is not handles[1]
        params = weights + [output_weight]
        events.clear()
        if early:
            for index in reversed(range(len(handles))):
                handle = handles[index]

                def replay_core(stage):
                    if core_replay == stage:
                        before = events.count("kl_backward")
                        output = core_callbacks[index]()
                        assert core_callbacks[index]() is output
                        assert events.count("kl_backward") == before

                before_kl = events.count("kl_backward")
                replay_core("before_cast")
                cast_launches.clear()
                launching_casts = True
                try:
                    handle.prefetch_stage_recompute()
                    expected_casts = [
                        (
                            "_launch_packed_kv_group_cast"
                            if v1
                            else "_launch_kv_group_cast"
                        )
                    ]
                    if core_replay == "before_cast" and recompute[1]:
                        expected_casts.clear()
                    if kl_coeff:
                        expected_casts.append("_launch_index_k_group_cast")
                    assert cast_launches == expected_casts
                finally:
                    launching_casts = False
                assert events.count("kl_backward") == before_kl
                replay_core("after_cast")
                handle.prefetch_stage_kl_backward()
                replay_core("after_kl")
            if fp8:
                for state in forward_states:
                    ticket = state.ticket
                    for tensor in (
                        *ticket.recompute_result.sparse_projection_outputs,
                        *ticket.recompute_result.index_projection_outputs,
                    ):
                        assert tensor.payload.dtype == torch.float8_e4m3fn
                        assert not tensor.payload.requires_grad
                        assert tensor.anchor.dtype == torch.bfloat16
                        if precision.startswith("qat_"):
                            assert tensor.anchor.untyped_storage().nbytes() == 2
                    assert all(
                        t.dtype == torch.float8_e4m3fn
                        for t in ticket.kl_result.required_kv
                    )
                    assert ticket.kl_result.dindex_q.dtype == torch.bfloat16
            assert all(p.grad is None for p in params + inputs)
            assert not active_reduce
            assert not any("reduce" in event for event in events)
            assert events.count("kl_backward") == (2 if kl_coeff else 0)
        for index in reversed(range(len(outputs))):
            out, state = outputs[index], forward_states[index]
            if replay and not early:
                output = core_callbacks[index]()
                assert core_callbacks[index]() is output
            events.clear()
            with monkeypatch.context() as backward_only:

                def unexpected_phase(*args, **kwargs):
                    raise AssertionError("backward must not invoke prefetch stages")

                for method in (
                    "prefetch_stage_recompute",
                    "prefetch_stage_kl_backward",
                ):
                    backward_only.setattr(runtime, method, unexpected_phase)
                if early:
                    for method in (
                        "_launch_sparse_attn_fwd_kernel",
                        "_launch_sparse_attn_fwd_kernel_v1",
                    ):
                        backward_only.setattr(runtime, method, unexpected_phase)
                out.square().sum().backward()
            assert state.ticket is None
            assert state.core_replay is None
            assert not active_reduce
            if early:
                assert "kl_backward" not in events
                expected = ["launch_index_reduce"] if kl_coeff else []
                expected += ["output_backward", "sparse_backward"]
                if kl_coeff:
                    expected += ["join_index_reduce"]
                expected += [
                    "launch_kv_reduce",
                    "index_projection_backward",
                    "join_kv_reduce",
                    "sparse_projection_backward",
                ]
            else:
                expected = ["sparse_forward"] if recompute[1] and not replay else []
                expected += ["output_backward", "sparse_backward", "launch_kv_reduce"]
                if kl_coeff:
                    expected.append("kl_backward")
                expected.append("join_kv_reduce")
                if kl_coeff:
                    expected.append("launch_index_reduce")
                expected.append("sparse_projection_backward")
                if kl_coeff:
                    expected.append("join_index_reduce")
                expected.append("index_projection_backward")
            assert events == expected
        for handle in handles:
            with pytest.raises(RuntimeError, match="consumed"):
                handle.prefetch_stage_kl_backward()
            with pytest.raises(RuntimeError, match="consumed"):
                handle.prefetch_stage_recompute()
        if fp8:
            for parameter in weights[: 5 if v1 else 4] + [output_weight] + inputs:
                assert parameter.grad is not None
                assert parameter.grad.dtype == torch.bfloat16
        return [o.detach().clone() for o in outputs], [
            None if p.grad is None else p.grad.clone() for p in params + inputs
        ]

    ref_outputs, ref_grads = run(False, False)
    runs = [run(True, core_replay is not None)]
    if core_replay is not None:
        runs.append(run(False, True))
    for got_outputs, got_grads in runs:
        for actual, expected in zip(
            got_outputs + got_grads, ref_outputs + ref_grads, strict=True
        ):
            if expected is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("v1", [True, False])
def test_backward_handle_registration_and_release(cp1_group, monkeypatch, v1):
    fake = _FakeV1Backend() if v1 else _FakeBackend()
    if v1:
        key = _make_fake_v1_key(cp1_group, fake)
    else:
        register_msa_backend(
            MsaKernelBackend.MSAV2,
            lambda: MsaBackend(fake, fake, fake, _skip_input_validation),
            replace=True,
        )
        clear_cache()
        key = make_magi_msa_key([0, 4], cp1_group, config=_TEST_MSA_CONFIG)
    device = get_position_ids(key).device
    hidden = torch.randn(4, 1, 2, device=device, requires_grad=True)
    handles = []
    common = dict(
        index_qk=lambda h, p: (h * 2, h * 3),
        output=lambda o: o * 2,
        backward_handle_callback=handles.append,
    )
    ops = (
        MsaV1ScheduleOps(sparse_qkv=lambda h, p: (h, h * 2, h * 3), **common)
        if v1
        else MsaV2ScheduleOps(sparse_qk=lambda h, p: (h, h * 2), **common)
    )
    with torch.no_grad():
        calc_msa_scheduled(hidden, key, schedule_ops=ops)
    assert not handles
    out = calc_msa_scheduled(hidden, key, schedule_ops=ops).output
    assert hidden.is_cuda
    handles[0].prefetch_stage_recompute()
    handles[0].prefetch_stage_kl_backward()
    out.sum().backward()
    with pytest.raises(RuntimeError, match="consumed"):
        handles[0].prefetch_stage_recompute()
    with pytest.raises(RuntimeError, match="consumed"):
        handles[0].prefetch_stage_kl_backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_prefetch_ticket_release_drops_cast_references():
    """Releasing a ticket drops cast work and result references."""
    import weakref

    output = torch.full((1024,), 7.0, device="cuda")
    output_ref = weakref.ref(output)
    state = msa_runtime_module._ScheduledState(
        index_projection_node=Mock(),
        sparse_projection_node=Mock(),
        output_projection_node=Mock(),
        core=SimpleNamespace(sparse_result=None),
        ticket=msa_runtime_module._PrefetchTicket(
            recompute_result=msa_runtime_module._PrefetchRecomputeResult(
                sparse_projection_outputs=(),
                index_projection_outputs=(),
                kv_work=msa_comm_module.MsaGroupCastWork(output, None),
                index_k_work=None,
            ),
            kl_result=None,
        ),
    )
    del output
    assert output_ref() is not None
    state.release()
    assert output_ref() is None


def test_backward_handle_release_drops_captured_tensors():
    import weakref

    from magi_attn_extensions.MSA import MsaBackwardHandle

    tensor = torch.ones(1)
    tensor_ref = weakref.ref(tensor)
    handle = MsaBackwardHandle(
        prefetch_stage_recompute=lambda value=tensor: None,
        prefetch_stage_kl_backward=lambda value=tensor: None,
    )
    del tensor
    assert tensor_ref() is not None
    handle._release()
    assert tensor_ref() is None
    with pytest.raises(RuntimeError, match="consumed"):
        handle.prefetch_stage_kl_backward()


@pytest.mark.parametrize("end", [4, 8, 12, 16, 20, 32, 35])
@pytest.mark.parametrize("doc_start", [0, 5])
@pytest.mark.parametrize("start", [0, 1, 4, 8, 16])
def test_compression_requires_aligned_starts_but_allows_partial_tails(
    end, doc_start, start
):
    if start >= end:
        pytest.skip("Empty or reversed range")
    ranges = (
        (SimpleNamespace(start=doc_start, end=doc_start + 35),),
        (SimpleNamespace(start=doc_start + start, end=doc_start + end),),
    )
    cu_seqlens = (0, 35) if doc_start == 0 else (0, doc_start, doc_start + 35)
    alignment = msa_solver_module._required_k_compression_alignment(ranges, cu_seqlens)
    runtime = object.__new__(MsaAttnRuntime)
    runtime.calc_meta = SimpleNamespace(
        kernel_backend=MsaKernelBackend.MSAV2,
        required_k_compression_alignment=alignment,
    )
    ops = MsaV2ScheduleOps(
        index_qk=lambda *args: None,
        sparse_qk=lambda *args: None,
        output=lambda x: x,
        index_k_compress=lambda k, context: k,
    )
    if start % 16 == 0:
        runtime._validate_compression_layout(ops)
    else:
        with pytest.raises(
            ValueError, match="required-K starts split an index-K compression block"
        ):
            runtime._validate_compression_layout(ops)


def test_compression_boundaries_split_adjacent_documents():
    ranges = (SimpleNamespace(start=0, end=10),)
    assert msa_solver_module._required_k_compression_boundaries(
        ranges, (0, 3, 8, 12)
    ) == (0, 3, 8, 10)


def test_index_k_layout_separates_fragment_and_document_coordinates():
    # The first document has two fragments sharing a prefix. Only the
    # document boundary at token 10 restarts the compression windows.
    token_boundaries = (0, 4, 10, 15)
    doc_boundaries = (0, 10, 15)
    compact = msa_solver_module._compact_index_k_layout(
        token_boundaries, doc_boundaries, 4
    )
    assert compact.cu_seqlens_ki == (0, 1, 3, 5)
    assert compact.window_rows.tolist() == [0, 4, 8, 10, 14]
    assert compact.window_sizes.tolist() == [4, 4, 2, 4, 1]
    context = MsaIndexKCompressionContext(
        required_k_doc_cu_seqlens=torch.tensor(doc_boundaries),
        window=4,
        starts=compact.window_rows,
        sizes=compact.window_sizes,
    )
    layout = MsaIndexKLayout(
        cu_seqlens_k=torch.tensor(token_boundaries),
        cu_seqlens_ki=torch.tensor(compact.cu_seqlens_ki),
        compression=context,
    )
    assert layout.compression.cu_seqlens is context.required_k_doc_cu_seqlens
    assert layout.compression.starts is compact.window_rows
    assert layout.compression.sizes is compact.window_sizes
    token_arg, compact_arg = layout.kernel_cu_seqlens(True)
    assert token_arg is layout.cu_seqlens_k
    assert compact_arg is layout.cu_seqlens_ki
    assert layout.kernel_cu_seqlens(False)[1] is None


def test_compact_layout_uses_only_row_spans():
    generator = torch.Generator().manual_seed(8171)
    for _ in range(500):
        lengths = torch.randint(0, 67, (12,), generator=generator).tolist()
        boundaries = (0, *torch.tensor(lengths).cumsum(0).tolist())
        layout = msa_solver_module._compact_index_k_layout(boundaries, boundaries, 4)
        starts, sizes, row_boundaries = [], [], [0]
        for begin, end in zip(boundaries, boundaries[1:]):
            starts.extend(range(begin, end, 4))
            sizes.extend(min(4, end - start) for start in range(begin, end, 4))
            row_boundaries.append(len(starts))
        assert layout.window_rows.tolist() == starts
        assert layout.window_sizes.tolist() == sizes
        assert layout.cu_seqlens_ki == tuple(row_boundaries)
        assert not hasattr(layout, "token_to_row")


@pytest.mark.parametrize("differentiable", [True, False])
def test_compression_kl_backward_requires_index_k_gradient(differentiable):
    runtime = object.__new__(MsaAttnRuntime)
    runtime.calc_meta = SimpleNamespace(
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, 3], dtype=torch.int32),
            compression=SimpleNamespace(total_rows=3),
        ),
        deterministic=False,
    )
    runtime._launch_kl_bwd_kernel = lambda *args, **kwargs: (
        torch.zeros(2, 1, 4),
        torch.ones(3, 1, 4),
    )
    index_q = torch.zeros(2, 1, 4)
    keys = torch.randn(3, 1, 4)

    def compress(k, cu):
        return k * 2 if differentiable else k.detach() * 2

    args = (
        MsaPrecisionAdapter(),
        None,
        None,
        MsaPrecisionTensor(anchor=index_q, payload=index_q),
        keys,
        IndexerResult(index_map=None, backend_contexts=()),
        (),
        compress,
    )
    if differentiable:
        _, dk = runtime._scheduled_index_kl_backward(*args)
        torch.testing.assert_close(dk, torch.full_like(keys, 2.0))
    else:
        with pytest.raises(RuntimeError, match="differentiable in K"):
            runtime._scheduled_index_kl_backward(*args)
