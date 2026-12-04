# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
from magi_attn_extensions.MSA import IndexerResult, MsaIndexKLayout
from magi_attn_extensions.MSA import runtime as msa_runtime_module
from magi_attn_extensions.MSA.backends import base as msa_backend_module
from magi_attn_extensions.MSA.backends import msa_v1 as msa_v1_module
from magi_attn_extensions.MSA.backends import msa_v2 as msa_v2_module

from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("MSA backend tests require CUDA")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("use_fp16_score", [False, True])
def test_msav2_indexer_masks_padding_without_schedule_arguments(
    monkeypatch, use_fp16_score
):
    device = _device()
    total_q = 4
    topk_idx = torch.zeros((1, total_q, 128), dtype=torch.int32, device=device)
    topk_length = torch.ones((1, total_q), dtype=torch.int32, device=device)
    topk_lse = torch.zeros((total_q, 16), dtype=torch.float32, device=device)
    idx_lse = torch.ones_like(topk_lse)
    observed = {}

    def indexer_forward(**kwargs):
        observed.update(kwargs)
        return topk_idx, topk_length, topk_lse, idx_lse

    valid_q_mask = torch.tensor([True, False, True, False], device=device)
    meta = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        ),
        fragment_indices=None,
        max_seqlen_q=total_q,
        max_seqlen_k=total_q,
        indexer_softmax_scale=128**-0.5,
        init_blocks=0,
        local_blocks=1,
        deterministic=True,
        valid_q_mask=valid_q_mask,
    )
    monkeypatch.setattr(
        msa_v2_module,
        "_load_msa_kernel_ops",
        lambda: SimpleNamespace(indexer_forward=indexer_forward),
    )
    result = msa_v2_module._MsaV2Backend().indexer_forward(
        torch.zeros((total_q, 16, 128), dtype=torch.bfloat16, device=device),
        torch.zeros((total_q, 1, 128), dtype=torch.bfloat16, device=device),
        meta,
        SimpleNamespace(use_fp16_score=use_fp16_score),
        backend_state=msa_v2_module.MsaV2BackendState(
            indexer_schedules={False: object()}
        ),
    )

    assert observed["use_fp16_score"] is use_fp16_score
    assert "indexer_k1_schedule" not in observed
    assert "indexer_k1_q_split_offsets" not in observed
    assert "indexer_k2_schedule" not in observed
    assert "use_clc_schedule" not in observed
    assert observed["deterministic"] is True
    assert result.backend_contexts[0] is topk_length
    assert result.backend_contexts[1] is topk_lse
    assert len(result.backend_contexts) == 2
    assert torch.equal(topk_length, valid_q_mask.to(torch.int32).unsqueeze(0))


def test_msav2_sparse_attention_propagates_deterministic(monkeypatch):
    device = _device()
    total_q = 2
    total_k = 3
    q = torch.zeros((total_q, 128, 256), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((total_k, 1, 256), dtype=torch.bfloat16, device=device)
    index_map = torch.zeros((1, total_q, 128), dtype=torch.int32, device=device)
    topk_length = torch.ones((1, total_q), dtype=torch.int32, device=device)
    topk_lse = torch.zeros((total_q, 16), dtype=torch.float32, device=device)
    sparse_lse = torch.zeros((total_q, 128), dtype=torch.float32, device=device)
    output = torch.zeros((total_q, 128, 192), dtype=torch.bfloat16, device=device)
    fragments = torch.zeros(1, dtype=torch.int32, device=device)
    observed = {}

    def sparse_forward(*args, **kwargs):
        observed["forward"] = kwargs
        return output, sparse_lse

    def sparse_backward(*args, **kwargs):
        observed["backward"] = kwargs
        return torch.zeros_like(q), torch.zeros_like(kv)

    monkeypatch.setattr(
        msa_v2_module,
        "_load_msa_kernel_ops",
        lambda: SimpleNamespace(
            sparse_forward=sparse_forward,
            sparse_backward=sparse_backward,
        ),
    )
    meta = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_k], dtype=torch.int32, device=device),
        ),
        fragment_indices=fragments,
        max_seqlen_k=total_k,
        softmax_scale=256**-0.5,
        deterministic=True,
    )
    indexer_result = IndexerResult(
        index_map=index_map,
        backend_contexts=(topk_length, topk_lse),
    )
    backend = msa_v2_module._MsaV2Backend()
    forward_result = backend.sparse_forward(
        q,
        kv,
        indexer_result,
        meta,
        SimpleNamespace(),
    )
    backend.sparse_backward(
        torch.zeros_like(output),
        q,
        kv,
        forward_result.output,
        index_map,
        indexer_result.backend_contexts,
        forward_result.backend_contexts,
        meta,
        SimpleNamespace(),
    )

    for phase in ("forward", "backward"):
        assert observed[phase]["deterministic"] is True
        assert observed[phase]["fragment_indices"] is fragments


def test_msav2_fp8_forward_and_bf16_probability_backward_contract(monkeypatch):
    device = _device()
    total_q, total_k = 2, 3
    q_fp8 = torch.zeros((total_q, 128, 256), dtype=torch.float8_e4m3fn, device=device)
    kv_fp8 = torch.zeros((total_k, 1, 256), dtype=torch.float8_e4m3fn, device=device)
    q = q_fp8.to(torch.bfloat16)
    kv = kv_fp8.to(torch.bfloat16)
    index_map = torch.zeros((1, total_q, 128), dtype=torch.int32, device=device)
    topk_length = torch.ones((1, total_q), dtype=torch.int32, device=device)
    sparse_lse = torch.zeros((total_q, 128), dtype=torch.float32, device=device)
    output = torch.zeros((total_q, 128, 192), dtype=torch.bfloat16, device=device)
    observed = {}

    def fp8_forward(*args, **kwargs):
        observed["forward_args"] = args
        observed["forward_kwargs"] = kwargs
        return output, sparse_lse

    def backward(*args, **kwargs):
        observed["backward_args"] = args
        observed["backward_kwargs"] = kwargs
        return torch.zeros_like(q), torch.zeros_like(kv)

    monkeypatch.setattr(
        msa_v2_module,
        "_load_msa_kernel_ops",
        lambda: SimpleNamespace(
            sparse_forward=lambda *_args, **_kwargs: pytest.fail(
                "BF16 forward must not run for E4M3 inputs"
            ),
            sparse_forward_fp8=fp8_forward,
            sparse_backward=backward,
        ),
    )
    meta = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_k], dtype=torch.int32, device=device),
        ),
        fragment_indices=None,
        max_seqlen_k=total_k,
        softmax_scale=256**-0.5,
        deterministic=False,
    )
    indexer_result = IndexerResult(
        index_map=index_map,
        backend_contexts=(topk_length,),
    )
    backend = msa_v2_module._MsaV2Backend()
    result = backend.sparse_forward(
        q_fp8,
        kv_fp8,
        indexer_result,
        meta,
        SimpleNamespace(),
    )
    backend.sparse_backward(
        torch.zeros_like(output),
        q,
        kv,
        result.output,
        index_map,
        indexer_result.backend_contexts,
        result.backend_contexts,
        meta,
        SimpleNamespace(),
        sparse_attn_p_mode="fp8",
        q_fp8=q_fp8,
        kv_fp8=kv_fp8,
    )

    assert observed["forward_args"][0].data_ptr() == q_fp8.data_ptr()
    assert observed["forward_args"][1].data_ptr() == kv_fp8.data_ptr()
    assert "max_seqlen_k" not in observed["forward_kwargs"]
    assert "deterministic" not in observed["forward_kwargs"]
    assert observed["backward_args"][0].data_ptr() == q.data_ptr()
    assert observed["backward_args"][1].data_ptr() == kv.data_ptr()
    assert observed["backward_kwargs"]["sparse_attn_p_mode"] == "fp8"
    assert observed["backward_kwargs"]["q_fp8"] is q_fp8
    assert observed["backward_kwargs"]["kv_fp8"] is kv_fp8


def test_msav2_fp8_nonlocal_lse_keeps_full_lse_for_backward(monkeypatch):
    """FP8 nonlocal-LSE output is forwarded without changing backward's LSE."""
    device = _device()
    total_q, total_k = 2, 3
    q_fp8 = torch.zeros((total_q, 128, 256), dtype=torch.float8_e4m3fn, device=device)
    kv_fp8 = torch.zeros((total_k, 1, 256), dtype=torch.float8_e4m3fn, device=device)
    index_map = torch.zeros((1, total_q, 128), dtype=torch.int32, device=device)
    topk_length = torch.ones((1, total_q), dtype=torch.int32, device=device)
    full_lse = torch.full((total_q, 128), 2.0, dtype=torch.float32, device=device)
    nonlocal_lse = torch.full((total_q, 128), 1.0, dtype=torch.float32, device=device)
    output = torch.zeros((total_q, 128, 192), dtype=torch.bfloat16, device=device)
    observed = {}

    def fp8_forward(*args, **kwargs):
        observed["forward"] = kwargs
        return output, full_lse, nonlocal_lse

    def backward(*args, **kwargs):
        observed["backward_args"] = args
        return torch.zeros_like(args[0]), torch.zeros_like(args[1])

    monkeypatch.setattr(
        msa_v2_module,
        "_load_msa_kernel_ops",
        lambda: SimpleNamespace(
            sparse_forward_fp8=fp8_forward,
            sparse_backward=backward,
        ),
    )
    meta = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_k], dtype=torch.int32, device=device),
        ),
        fragment_indices=None,
        max_seqlen_k=total_k,
        softmax_scale=256**-0.5,
        deterministic=False,
    )
    indexer_result = IndexerResult(index_map=index_map, backend_contexts=(topk_length,))
    backend = msa_v2_module._MsaV2Backend()
    result = backend.sparse_forward(
        q_fp8,
        kv_fp8,
        indexer_result,
        meta,
        SimpleNamespace(),
        ignore_local_block=True,
    )

    assert observed["forward"]["ignore_local_block"] is True
    assert result.backend_contexts[0] is full_lse
    assert result.backend_contexts[1] is nonlocal_lse
    backend.sparse_backward(
        torch.zeros_like(output),
        q_fp8.to(torch.bfloat16),
        kv_fp8.to(torch.bfloat16),
        result.output,
        index_map,
        indexer_result.backend_contexts,
        result.backend_contexts,
        meta,
        SimpleNamespace(),
    )
    assert observed["backward_args"][4] is full_lse


def test_msav2_kl_uses_cute_and_propagates_deterministic(monkeypatch):
    device = _device()
    total_q = 2
    total_k = 3
    q = torch.zeros((total_q, 128, 256), dtype=torch.bfloat16, device=device)
    k = torch.zeros((total_k, 1, 256), dtype=torch.bfloat16, device=device)
    qi = torch.zeros((total_q, 16, 128), dtype=torch.bfloat16, device=device)
    ki = torch.zeros((total_k, 1, 128), dtype=torch.bfloat16, device=device)
    topk_idx = torch.zeros((1, total_q, 128), dtype=torch.int32, device=device)
    topk_length = torch.ones((1, total_q), dtype=torch.int32, device=device)
    topk_lse = torch.zeros((total_q, 16), dtype=torch.float32, device=device)
    sparse_lse = torch.zeros((total_q, 128), dtype=torch.float32, device=device)
    cute_calls = []

    def cute_kl(**kwargs):
        cute_calls.append(kwargs)
        return torch.zeros_like(qi, dtype=torch.float32), torch.zeros_like(
            ki, dtype=torch.float32
        )

    ops = SimpleNamespace(kl_backward_cute=cute_kl)
    monkeypatch.setattr(msa_v2_module, "_load_msa_kernel_ops", lambda: ops)
    meta = SimpleNamespace(
        kl_loss_coeff=0.25,
        valid_q_mask=None,
        deterministic=False,
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32, device=device),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_k], dtype=torch.int32, device=device),
            cu_seqlens_ki=torch.tensor([0, total_k], dtype=torch.int32, device=device),
        ),
        softmax_scale=256**-0.5,
        indexer_softmax_scale=128**-0.5,
        fragment_indices=None,
    )
    backend = msa_v2_module._MsaV2Backend()
    contexts = (topk_length, topk_lse)

    backend.kl_backward(
        q,
        k,
        qi,
        ki,
        topk_idx,
        contexts,
        (sparse_lse,),
        meta,
        SimpleNamespace(),
    )
    assert len(cute_calls) == 1
    assert cute_calls[0]["topk_length"] is topk_length
    assert cute_calls[0]["topk_idx"] is topk_idx
    assert cute_calls[0]["lsei"] is topk_lse
    assert cute_calls[0]["method"] == "1-k"
    assert cute_calls[0]["deterministic"] is False
    assert cute_calls[0]["ignore_local_block"] is False
    assert cute_calls[0]["cu_seqlens_k"] is meta.index_k_layout.cu_seqlens_k
    assert cute_calls[0]["cu_seqlens_ki"] is None

    meta.deterministic = True
    backend.kl_backward(
        q,
        k,
        qi,
        ki,
        topk_idx,
        contexts,
        (sparse_lse,),
        meta,
        SimpleNamespace(),
        ignore_local_block=True,
    )
    assert len(cute_calls) == 2
    # Local-block exclusion stays in the kernel: the unchanged top-k
    # metadata is forwarded as-is.
    assert cute_calls[1]["topk_length"] is topk_length
    assert cute_calls[1]["topk_idx"] is topk_idx
    assert cute_calls[1]["method"] == "1-k"
    assert cute_calls[1]["deterministic"] is True
    assert cute_calls[1]["ignore_local_block"] is True

    # Compact KI reaches the kernel unchanged and always takes the fused 1-k
    # path, determinism included.
    backend.kl_backward(
        q,
        k,
        qi,
        ki,
        topk_idx,
        contexts,
        (sparse_lse,),
        meta,
        SimpleNamespace(),
        compact_index_k=True,
        ignore_local_block=True,
    )
    assert len(cute_calls) == 3
    assert cute_calls[2]["method"] == "1-k"
    assert cute_calls[2]["deterministic"] is True
    assert cute_calls[2]["cu_seqlens_ki"] is meta.index_k_layout.cu_seqlens_ki
    assert cute_calls[2]["ignore_local_block"] is True


def _msav1_meta(total_q: int, total_k: int) -> SimpleNamespace:
    return SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, total_q], dtype=torch.int32),
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, total_k], dtype=torch.int32),
        ),
        fragment_indices=None,
        position_ids=torch.arange(total_q),
        max_seqlen_q=total_q,
        max_seqlen_k=total_k,
        total_k_rows=(total_k + 127) // 128,
        init_blocks=0,
        local_blocks=1,
        indexer_softmax_scale=128**-0.5,
        softmax_scale=128**-0.5,
        kl_loss_coeff=0.25,
        deterministic=False,
        valid_q_mask=None,
        q_block_bases=None,
    )


def test_msav1_indexer_uses_public_packed_varlen_contract(monkeypatch):
    total_q, total_k = 3, 5
    observed = {}
    topk = torch.zeros((4, total_q, 16), dtype=torch.int32)
    lse = torch.zeros((4, total_q), dtype=torch.float32)

    def indexer_forward(q, k, **kwargs):
        observed.update(kwargs)
        return topk, lse

    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(indexer_forward=indexer_forward),
    )
    meta = _msav1_meta(total_q, total_k)
    meta.valid_q_mask = torch.tensor([True, False, True])
    result = msa_v1_module._MsaV1Backend().indexer_forward(
        torch.zeros((total_q, 4, 128), dtype=torch.bfloat16),
        torch.zeros((total_k, 1, 128), dtype=torch.bfloat16),
        meta,
        SimpleNamespace(topk_blocks=16, use_fp16_score=True, kl_temperature=2.0),
        backend_state=msa_v1_module.MsaV1BackendState(),
    )

    assert result.index_map is topk
    assert result.backend_contexts[0].shape == (4, total_q)
    assert observed["lse_temperature"] == 2.0
    assert observed["max_seqlen_q"] == total_q
    assert observed["max_seqlen_kv"] == total_k
    assert observed["fragment_indices"] is None
    assert observed["use_fp16_score"] is True
    assert torch.all(result.index_map[:, 0] == 0)
    assert torch.all(result.index_map[:, 1] == -1)
    assert torch.all(result.index_map[:, 2] == 0)


def test_msav1_tree_indexer_passes_required_k_block_bases(monkeypatch):
    topk = torch.tensor(
        [[[0, -1], [0, 1]]],
        dtype=torch.int32,
    )
    observed = {}

    def indexer_tree_forward(q, k, plan, **kwargs):
        observed["plan"] = plan
        observed.update(kwargs)
        return topk, torch.zeros((1, 2))

    monkeypatch.setattr(msa_v1_module, "_validate_indexer_statics", lambda *_args: None)
    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(
            indexer_tree_forward=indexer_tree_forward,
        ),
    )
    meta = _msav1_meta(total_q=2, total_k=1024)
    plan = object()
    meta.q_block_bases = torch.tensor([0, 4], dtype=torch.int32)

    runtime = SimpleNamespace(
        backend=SimpleNamespace(indexer=msa_v1_module._MsaV1Backend()),
        calc_meta=meta,
        config=SimpleNamespace(kl_temperature=1.0, use_fp16_score=True),
        backend_state=msa_v1_module.MsaV1BackendState(tree_indexer_plan=plan),
    )
    result = msa_runtime_module.MsaAttnRuntime._launch_indexer_fwd_kernel_v1(
        runtime,
        msa_runtime_module.DEFAULT_MSA_PRECISION_ADAPTER,
        torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        torch.zeros((1024, 1, 128), dtype=torch.bfloat16),
    )

    assert result.index_map is topk
    assert observed["plan"] is runtime.backend_state.tree_indexer_plan
    assert observed["block_bases"] is meta.q_block_bases
    assert observed["use_fp16_score"] is True


@pytest.mark.gpu
def test_tree_mask_func_encodes_compact_intervals():
    func = msa_backend_module._build_mask_func(
        q_ranges=AttnRanges.from_ranges(((0, 2), (0, 2), (2, 3))),
        k_ranges=AttnRanges.from_ranges(((0, 4), (8, 10), (12, 13))),
        attn_mask_type=(AttnMaskType.FULL, AttnMaskType.CAUSAL, AttnMaskType.CAUSAL),
        total_q=3,
        total_k=13,
        n_max_func=5,
    )

    torch.testing.assert_close(
        func[0, 0, :, :3],
        torch.tensor(
            [[4, 4, 0], [8, 8, 12], [9, 10, 13]],
            dtype=torch.int32,
            device=_device(),
        ),
    )
    assert not func[..., 3:].any()


def test_msav1_attention_reuses_prepared_metadata_for_backward(monkeypatch):
    total_q, total_k = 2, 4
    meta = _msav1_meta(total_q, total_k)
    config = SimpleNamespace(kl_temperature=2.0)
    index_map = torch.zeros((4, total_q, 16), dtype=torch.int32)
    indexer_result = IndexerResult(index_map, (torch.zeros(total_q, 4),))
    attention_metadata = object()
    observed = {"prepare": 0}

    def prepare_attention(*args, **kwargs):
        observed["prepare"] += 1
        observed["prepare_kwargs"] = kwargs
        return attention_metadata

    def sparse_forward(q, k, v, metadata, **kwargs):
        assert metadata is attention_metadata
        observed["forward_kwargs"] = kwargs
        return (
            torch.zeros_like(q),
            torch.zeros((total_q, 64), dtype=torch.float32),
            torch.zeros((total_q, 64), dtype=torch.float32),
        )

    def sparse_backward(q, k, v, dout, out, lse, metadata, **kwargs):
        assert metadata is attention_metadata
        observed["backward_kwargs"] = kwargs
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)

    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(
            prepare_attention=prepare_attention,
            sparse_forward=sparse_forward,
            sparse_backward=sparse_backward,
        ),
    )
    backend = msa_v1_module._MsaV1Backend()
    q = torch.zeros((total_q, 64, 128), dtype=torch.bfloat16)
    k = torch.zeros((total_k, 4, 128), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    attention_meta = backend.prepare_attention(
        indexer_result,
        meta,
        total_k=total_k,
        qhead_per_kv=16,
    )
    result = backend.sparse_forward(
        q,
        k,
        indexer_result,
        meta,
        config,
        v=v,
        attention_metadata=attention_meta,
    )
    backend.sparse_backward(
        torch.zeros_like(q),
        q,
        k,
        result.output,
        index_map,
        indexer_result.backend_contexts,
        result.backend_contexts,
        meta,
        config,
        v=v,
        attention_metadata=attention_meta,
    )

    assert observed["prepare"] == 1
    assert observed["prepare_kwargs"]["total_rows"] == meta.total_k_rows
    assert observed["prepare_kwargs"]["prepare_kl_schedule"] is True
    assert observed["forward_kwargs"]["lse_temperature_scale"] == 2.0
    assert observed["backward_kwargs"]["softmax_scale"] == meta.softmax_scale

    meta.kl_loss_coeff = 0.0
    backend.prepare_attention(
        indexer_result,
        meta,
        total_k=total_k,
        qhead_per_kv=16,
    )
    assert observed["prepare"] == 2
    assert observed["prepare_kwargs"]["prepare_kl_schedule"] is False


def test_msav1_fp8_forward_and_bf16_probability_backward_contract(monkeypatch):
    total_q, total_k = 2, 4
    meta = _msav1_meta(total_q, total_k)
    config = SimpleNamespace(kl_temperature=2.0)
    index_map = torch.zeros((4, total_q, 16), dtype=torch.int32)
    indexer_result = IndexerResult(index_map, (torch.zeros(total_q, 4),))
    attention_metadata = object()
    q_fp8 = torch.zeros((total_q, 64, 128), dtype=torch.float8_e4m3fn)
    k_fp8 = torch.zeros((total_k, 4, 128), dtype=torch.float8_e4m3fn)
    v_fp8 = torch.zeros_like(k_fp8)
    q, k, v = (tensor.to(torch.bfloat16) for tensor in (q_fp8, k_fp8, v_fp8))
    output = torch.zeros_like(q)
    sparse_lse = torch.zeros((total_q, 64), dtype=torch.float32)
    observed = {}

    def sparse_forward(*args, **kwargs):
        observed["forward_args"] = args
        observed["forward_kwargs"] = kwargs
        return output, sparse_lse, sparse_lse

    def sparse_backward(*args, **kwargs):
        observed["backward_args"] = args
        observed["backward_kwargs"] = kwargs
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)

    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(
            sparse_forward=sparse_forward,
            sparse_backward=sparse_backward,
        ),
    )
    backend = msa_v1_module._MsaV1Backend()
    result = backend.sparse_forward(
        q_fp8,
        k_fp8,
        indexer_result,
        meta,
        config,
        v=v_fp8,
        attention_metadata=attention_metadata,
    )
    backend.sparse_backward(
        torch.zeros_like(output),
        q,
        k,
        result.output,
        index_map,
        indexer_result.backend_contexts,
        result.backend_contexts,
        meta,
        config,
        v=v,
        attention_metadata=attention_metadata,
        sparse_attn_p_mode="fp8",
        q_fp8=q_fp8,
        kv_fp8=k_fp8,
    )

    for actual, expected in zip(
        observed["forward_args"][:3], (q_fp8, k_fp8, v_fp8), strict=True
    ):
        assert actual.data_ptr() == expected.data_ptr()
    assert "sparse_attn_p_mode" not in observed["forward_kwargs"]
    for actual, expected in zip(observed["backward_args"][:3], (q, k, v), strict=True):
        assert actual.data_ptr() == expected.data_ptr()
    assert observed["backward_kwargs"]["sparse_attn_p_mode"] == "fp8"
    assert observed["backward_kwargs"]["q_fp8"] is q_fp8
    assert observed["backward_kwargs"]["k_fp8"] is k_fp8


def test_msav1_kl_reuses_attention_metadata(monkeypatch):
    total_q, total_k = 3, 5
    q = torch.zeros((total_q, 64, 128), dtype=torch.bfloat16)
    k = torch.zeros((total_k, 4, 128), dtype=torch.bfloat16)
    index_q = torch.zeros((total_q, 4, 128), dtype=torch.bfloat16)
    index_k = torch.zeros((total_k, 1, 128), dtype=torch.bfloat16)
    topk_idx = torch.zeros((4, total_q, 16), dtype=torch.int32)
    sparse_temperature_lse = torch.zeros((total_q, 64), dtype=torch.float32)
    indexer_lse = torch.zeros((4, total_q), dtype=torch.float32)
    attention_metadata = object()
    observed = {}

    def kl_bwd(*args, **kwargs):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return torch.zeros_like(index_q), torch.zeros_like(index_k)

    monkeypatch.setattr(
        msa_v1_module,
        "_load_msa_v1_kernel_ops",
        lambda: SimpleNamespace(kl_bwd=kl_bwd),
    )
    meta = _msav1_meta(total_q, total_k)
    msa_v1_module._MsaV1Backend().kl_backward(
        q,
        k,
        index_q,
        index_k,
        topk_idx,
        (indexer_lse,),
        (torch.empty(0), sparse_temperature_lse),
        meta,
        SimpleNamespace(kl_temperature=2.0),
        attention_metadata=attention_metadata,
    )

    assert observed["args"][2] is sparse_temperature_lse
    assert observed["args"][5] is indexer_lse
    assert observed["args"][6] is attention_metadata
    assert observed["kwargs"]["softmax_scale"] == meta.softmax_scale / 2.0
    assert (
        observed["kwargs"]["indexer_softmax_scale"] == meta.indexer_softmax_scale / 2.0
    )
    assert observed["kwargs"]["loss_coeff"] == meta.kl_loss_coeff


def test_msav2_input_dtype_contract():
    device = _device()
    n = 2
    q = torch.zeros((n, 128, 256), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((n, 1, 256), dtype=torch.bfloat16, device=device)
    index_q = torch.zeros((n, 16, 128), dtype=torch.float8_e4m3fn, device=device)
    index_k = torch.zeros((n, 1, 128), dtype=torch.bfloat16, device=device)
    validate = msa_v2_module._validate_msa_inputs
    with pytest.raises(TypeError, match="operands must each use a matching dtype"):
        validate(q, kv, index_q, index_k, n)
    # Compression defers index-K QAT, so the raw K may differ from index Q.
    validate(q, kv, index_q, index_k, n, deferred_index_k_quant=True)

    class _MismatchedIndexKAdapter(msa_runtime_module.MsaPrecisionAdapter):
        def quant(self, tensor, operand):
            payload = tensor.detach().to(torch.float16)
            return msa_runtime_module.MsaPrecisionTensor(anchor=tensor, payload=payload)

    runtime = object.__new__(msa_runtime_module.MsaAttnRuntime)
    runtime.calc_meta = SimpleNamespace(
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, n], dtype=torch.int32),
            compression=SimpleNamespace(total_rows=n),
        ),
    )
    with pytest.raises(TypeError, match="must match the index Q payload dtype"):
        runtime._compress_index_k(
            index_k, lambda k, cu: k.clone(), _MismatchedIndexKAdapter(), index_q
        )
    # The kernels read contiguous rows, so a strided payload fails loudly.
    with pytest.raises(ValueError, match="contiguous storage"):
        runtime._compress_index_k(
            index_k,
            lambda k, cu: k.new_zeros(k.shape[0], 2, k.shape[2])[:, :1],
            msa_runtime_module.MsaPrecisionAdapter(),
            index_k,
        )


@pytest.mark.parametrize("boundaries", [(0, 7, 9, 40), (0, 0, 1, 1, 6), (0, 16, 35)])
def test_tree_expands_solver_spans_only_when_requested(boundaries):
    from magi_attn_extensions.MSA.solver import _compact_index_k_layout

    layout = _compact_index_k_layout(boundaries, boundaries, 4)
    keys = torch.arange(len(layout.window_rows)).reshape(-1, 1, 1)
    context = SimpleNamespace(
        required_k_doc_cu_seqlens=torch.tensor(boundaries),
        window=4,
        sizes=layout.window_sizes,
    )
    meta = SimpleNamespace(
        index_k_layout=MsaIndexKLayout(
            cu_seqlens_k=torch.tensor(boundaries), compression=context
        )
    )
    expected = keys.repeat_interleave(layout.window_sizes, dim=0)
    actual = msa_v2_module._expand_index_k(keys, meta)
    torch.testing.assert_close(actual, expected)
    assert not hasattr(layout, "token_to_row")
