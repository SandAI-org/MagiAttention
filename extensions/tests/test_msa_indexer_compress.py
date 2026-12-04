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

"""MSA integration with the MSA indexer and compression operators.

Run under torchrun (one or multiple ranks). CUDA, the Magi extension, and
SM100 attention/KL kernels must be installed in the chosen environment.
"""

import os

import pytest
import torch
import torch.distributed as dist
from magi_attn_extensions.MSA import (
    MsaConfig,
    MsaPrecisionAdapter,
    MsaPrecisionTensor,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    calc_msa,
    calc_msa_scheduled,
    clear_cache,
    dispatch,
    make_magi_msa_key,
)
from magi_attn_extensions.MSA.backends import get_msa_backend
from magi_attn_extensions.MSA.runtime import get_runtime_mgr

from magi_attention.meta.solver.dispatch_solver import (
    DispatchConfig,
    MinHeapDispatchAlg,
)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def groups(msa_nccl_options):
    if not torch.cuda.is_available():
        pytest.skip("requires SM100 GPU")
    if "RANK" not in os.environ:
        pytest.fail("run with torchrun --standalone --nproc_per_node=...")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("nccl", pg_options=msa_nccl_options)
    rank = dist.get_rank()
    singles = [dist.new_group([i]) for i in range(dist.get_world_size())]
    try:
        yield dist.group.WORLD, singles[rank]
    finally:
        clear_cache()
        for group in singles:
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                dist.destroy_process_group(group)
        if owned:
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def model_indexer_op(groups):
    from msa_v2.indexer.interface import indexer_gemm_topk

    return indexer_gemm_topk


@pytest.fixture(scope="module")
def model_compression_ops(groups):
    return pytest.importorskip(
        "megatron.core.transformer.experimental_attention_variant.sparse_ops.key_compress"
    )


@pytest.fixture(scope="module")
def model_kl_op(groups):
    sparse_kl = pytest.importorskip(
        "megatron.core.transformer.experimental_attention_variant.sparse_ops.sparse_kl.v2_sparse_kl"
    )
    return sparse_kl._sparse_kl_bwd


COMPACT_OPS = {
    "avgpool": "pool_compact",
    "kmeans": "kmeans_then_copy",
    "softmax_pool": "softmax_pool_compact",
}


def make_compact_compress(ops, method, query=None, *, reference=False):
    """Build an ``index_k_compress`` callback emitting compact rows.

    ``reference=True`` selects the eager implementation so a test can compare
    the Triton kernels against an independent code path.
    """
    name = ("torch_" if reference else "") + COMPACT_OPS[method]

    def compress(keys, context):
        operator = getattr(ops, name)
        if method == "kmeans":
            return operator(
                keys, context.required_k_doc_cu_seqlens, block_size=16, centroids=4
            )
        if method == "softmax_pool":
            return operator(keys, query, 4, block_size=16, layout=context)
        if method == "avgpool":
            return operator(keys, 4, block_size=16, layout=context)
        raise ValueError(method)

    return compress


def window_rows(meta):
    """Required-K token rows that start each index-K compression window."""

    return meta.index_k_layout.compression.starts.long()


def make_key(group, doc_lengths=(48, 80), uneven=False):
    cu = [0]
    for length in doc_lengths:
        cu.append(cu[-1] + length)
    return make_magi_msa_key(
        cu,
        group,
        config=MsaConfig(
            softmax_scale=256**-0.5,
            indexer_softmax_scale=128**-0.5,
            init_blocks=0,
            local_blocks=1,
            kl_loss_coeff=0.01 / 16,
            deterministic=True,
        ),
        dispatch_config=DispatchConfig(
            chunk_size=16, uneven_shard=uneven, alg=MinHeapDispatchAlg()
        ),
    )


@pytest.mark.parametrize("doc_lengths", [(48, 80), (48, 77)])
@pytest.mark.parametrize("compact_index_k", [False, True])
def test_backend_matches_model_indexer(
    groups, model_indexer_op, doc_lengths, compact_index_k
):
    _, cp1 = groups
    key = make_key(cp1, doc_lengths)
    meta = get_runtime_mgr(key).msa_attn_runtime.calc_meta
    n = sum(doc_lengths)
    device = torch.device("cuda")
    torch.manual_seed(32)
    qi = torch.randn(n, 16, 128, device=device, dtype=torch.bfloat16)
    ki = torch.randn(n, 1, 128, device=device, dtype=torch.bfloat16)
    if compact_index_k:
        # Mirror the runtime: a compression callback hands the backend one row
        # per window plus cu_seqlens_ki.
        ki = ki.index_select(0, window_rows(meta))
    backend = get_msa_backend(key.config.kernel_backend)
    cu_seqlens_k, cu_seqlens_ki = meta.index_k_layout.kernel_cu_seqlens(compact_index_k)
    expected = model_indexer_op(
        qi=qi,
        ki=ki,
        cu_seqlens_q=meta.cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cu_seqlens_ki=cu_seqlens_ki,
        fragment_indices=meta.fragment_indices,
        max_seqlen_q=meta.max_seqlen_q,
        max_seqlen_k=meta.max_seqlen_k,
        sm_scale=meta.indexer_softmax_scale,
        init_blocks=0,
        local_blocks=1,
        causal=True,
        deterministic=True,
    )
    result = backend.indexer.indexer_forward(
        qi,
        ki,
        meta,
        key.config,
        backend_state=get_runtime_mgr(key).msa_attn_runtime.backend_state,
        compact_index_k=compact_index_k,
    )
    for actual, reference in zip(
        (result.index_map, *result.backend_contexts), expected[:3], strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["none", "avgpool", "kmeans", "softmax_pool"])
@pytest.mark.parametrize("recompute_qkv", [False, True])
@pytest.mark.parametrize("recompute_attn", [False, True])
@pytest.mark.parametrize("doc_lengths", [(48, 80), (48, 77), (15, 77)])
@pytest.mark.parametrize("core_replay", [False, True])
def test_scheduled_compression_matches_serial_and_cp1(
    groups,
    request,
    method,
    recompute_qkv,
    recompute_attn,
    doc_lengths,
    core_replay,
):
    group, cp1 = groups
    # Odd document tails exercise compression boundary splitting. Uneven CP
    # uses the actual rank lengths while retaining symmetric communication capacity.
    # Local-block exclusion is bound to compression, so the shared key carries
    # no flag: compressed decoder layers and uncompressed MTP share a runtime.
    cp_key = make_key(group, doc_lengths, uneven=True)
    ref_key = make_key(cp1, doc_lengths)
    n = sum(doc_lengths)
    device = torch.device("cuda")
    torch.manual_seed(12)
    ref_h = torch.randn(n, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    h = dispatch(ref_h.detach(), cp_key).clone().requires_grad_()
    shapes = [(8, 16 * 128), (8, 128), (8, 128 * 256), (8, 256)]
    ref_w = [
        torch.nn.Parameter(
            torch.randn(*shape, device=device, dtype=torch.bfloat16) * 0.02
        )
        for shape in shapes
    ]
    w = [torch.nn.Parameter(x.detach().clone()) for x in ref_w]

    def project(hidden, weights):
        return (
            (hidden.detach() @ weights[0]).view(-1, 16, 128),
            (hidden.detach() @ weights[1]).view(-1, 1, 128),
            (hidden @ weights[2]).view(-1, 128, 256),
            (hidden @ weights[3]).view(-1, 1, 256),
        )

    query_generator = torch.Generator(device=device).manual_seed(101)
    ref_query = torch.nn.Parameter(
        torch.randn(1, 128, device=device, generator=query_generator) * 0.02
    )
    query = torch.nn.Parameter(ref_query.detach().clone())

    compress = ref_compress = None
    if method != "none":
        ops = request.getfixturevalue("model_compression_ops")
        compress = make_compact_compress(ops, method, query)
        ref_compress = make_compact_compress(ops, method, ref_query, reference=True)

    core_callbacks: list = []
    try:
        if method == "none":
            qi, ki, q, kv = project(ref_h, ref_w)
            expected = calc_msa(MsaV2Inputs(q, kv, qi, ki), ref_key).output
        else:
            # Serial calc_msa has no compression hook, so it reads one index-K
            # row per token. The CP1 reference therefore runs the same
            # scheduled runtime, with the eager compression reference standing
            # in for the Triton kernels.
            expected = calc_msa_scheduled(
                ref_h,
                ref_key,
                schedule_ops=MsaV2ScheduleOps(
                    index_qk=lambda x, p: (
                        (x @ ref_w[0]).view(-1, 16, 128),
                        (x @ ref_w[1]).view(-1, 1, 128),
                    ),
                    sparse_qk=lambda x, p: (
                        (x @ ref_w[2]).view(-1, 128, 256),
                        (x @ ref_w[3]).view(-1, 1, 256),
                    ),
                    output=lambda x: x.clone(),
                    index_k_compress=ref_compress,
                    index_k_compact=method != "kmeans",
                ),
            ).output
        ops = MsaV2ScheduleOps(
            index_qk=lambda x, p: (
                (x @ w[0]).view(-1, 16, 128),
                (x @ w[1]).view(-1, 1, 128),
            ),
            sparse_qk=lambda x, p: (
                (x @ w[2]).view(-1, 128, 256),
                (x @ w[3]).view(-1, 1, 256),
            ),
            output=lambda x: x.clone(),
            recompute_qkv_rope=recompute_qkv,
            recompute_sparse_attn=recompute_attn,
            index_k_compress=(compress if method != "none" else None),
            index_k_compact=method != "kmeans",
            register_core_recompute=core_callbacks.append if core_replay else None,
        )
        actual = calc_msa_scheduled(
            h,
            cp_key,
            schedule_ops=ops,
        ).output
        if core_replay:
            # The output callback is a clone, so early core O must equal it.
            (replay_core,) = core_callbacks
            core_output = replay_core()
            assert replay_core() is core_output
            torch.testing.assert_close(core_output, actual.detach(), rtol=0, atol=0)
        assert get_runtime_mgr(cp_key).msa_attn_runtime.config is cp_key.config
        torch.testing.assert_close(
            actual, dispatch(expected.detach(), cp_key), rtol=0.02, atol=0.002
        )
        dout = torch.randn_like(expected)
        expected.backward(dout)
        actual.backward(dispatch(dout, cp_key))
        reference_hidden_grad = dispatch(ref_h.grad, cp_key)
        if dist.get_world_size(group) == 1:
            torch.testing.assert_close(
                h.grad, reference_hidden_grad, rtol=0.03, atol=0.003
            )
        else:
            # CP changes BF16 accumulation order even without compression.
            # Use the existing distributed suite's gradient cosine metric;
            # also check magnitude so a scaled gradient cannot pass.
            cosine = torch.nn.functional.cosine_similarity(
                h.grad.float().flatten(), reference_hidden_grad.float().flatten(), dim=0
            )
            assert cosine >= 0.99998, cosine.item()
            torch.testing.assert_close(
                h.grad.float().norm(),
                reference_hidden_grad.float().norm(),
                rtol=0.03,
                atol=0.003,
            )
        pairs = list(zip(w, ref_w))
        if method == "softmax_pool":
            pairs.append((query, ref_query))
        for parameter, reference in pairs:
            dist.all_reduce(parameter.grad, group=group)
            cosine = torch.nn.functional.cosine_similarity(
                parameter.grad.float().flatten(),
                reference.grad.float().flatten(),
                dim=0,
                # Pooling-query gradients can be much smaller than the
                # default cosine epsilon; keep their direction measurable.
                eps=1e-20,
            )
            assert cosine >= 0.99998, cosine.item()
            torch.testing.assert_close(
                parameter.grad.float().norm(),
                reference.grad.float().norm(),
                rtol=0.03,
                atol=0,
            )
    finally:
        clear_cache()


def test_scheduled_compression_quantizes_index_k_after_compression(
    groups, model_compression_ops
):
    """QAT payloads: index K is quantized after compression, and E4M3 sparse
    Q/KV still provide the nonlocal teacher LSE."""

    _, cp1 = groups
    key = make_key(cp1, (48, 80))
    n = 128
    device = torch.device("cuda")
    torch.manual_seed(91)
    hidden = torch.randn(n, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = [
        torch.nn.Parameter(
            torch.randn(8, width, device=device, dtype=torch.bfloat16) * 0.02
        )
        for width in (16 * 128, 128, 128 * 256, 256)
    ]
    events = []

    class _QatAdapter(MsaPrecisionAdapter):
        def quant(self, tensor, operand):
            if operand not in ("q", "shared_kv", "index_q", "index_k"):
                return super().quant(tensor, operand)
            if operand == "index_k":
                events.append(("quant", tensor.detach().clone()))
            payload = tensor.detach().to(torch.float8_e4m3fn)
            return MsaPrecisionTensor(anchor=tensor, payload=payload)

        def dequant(self, tensor):
            return (
                tensor if tensor.dtype == torch.bfloat16 else tensor.to(torch.bfloat16)
            )

    adapter = _QatAdapter()

    def compress(keys, context):
        result = model_compression_ops.pool_compact(
            keys, 4, block_size=16, layout=context
        )
        events.append(("compress", keys.detach().clone(), result.detach().clone()))
        return result

    def index_qk(x, _position_ids):
        return (
            (x @ weights[0]).view(-1, 16, 128),
            (x @ weights[1]).view(-1, 1, 128),
        )

    def sparse_qk(x, _position_ids):
        return (
            (x @ weights[2]).view(-1, 128, 256),
            (x @ weights[3]).view(-1, 1, 256),
        )

    try:
        result = calc_msa_scheduled(
            hidden,
            key,
            schedule_ops=MsaV2ScheduleOps(
                index_qk=index_qk,
                sparse_qk=sparse_qk,
                output=lambda x: x.clone(),
                recompute_qkv_rope=True,
                recompute_sparse_attn=True,
                precision_adapter=adapter,
                index_k_compress=compress,
            ),
        )
        result.output.square().mean().backward()

        compress_pos, first_compress = next(
            (pos, event) for pos, event in enumerate(events) if event[0] == "compress"
        )
        quant_pos, first_quant = next(
            (pos, event) for pos, event in enumerate(events) if event[0] == "quant"
        )
        assert compress_pos < quant_pos
        torch.testing.assert_close(first_quant[1], first_compress[2], rtol=0, atol=0)
        assert hidden.grad is not None
        assert all(weight.grad is not None for weight in weights)
    finally:
        clear_cache()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("mask_local", [False, True])
def test_kl_matches_megatron_normalization(groups, model_kl_op, mask_local, fp8):
    _, cp1 = groups
    key = make_key(cp1)
    meta = get_runtime_mgr(key).msa_attn_runtime.calc_meta
    backend = get_msa_backend(key.config.kernel_backend)
    torch.manual_seed(66)
    q = torch.randn(128, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    kv = torch.randn(128, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    qi = torch.randn(128, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    ki = torch.randn(128, 1, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    # Compression hands the indexer compact index K. The KL backward below
    # stays on the expanded rows so it can be compared against Megatron's
    # token-row reference operator; the runtime itself feeds it compact rows.
    ki_compact = ki.index_select(0, window_rows(meta))
    result = backend.indexer.indexer_forward(
        qi,
        ki_compact,
        meta,
        key.config,
        backend_state=get_runtime_mgr(key).msa_attn_runtime.backend_state,
        compact_index_k=True,
        ignore_local_block=mask_local,
    )
    sparse_q, sparse_kv = q, kv
    if fp8:
        # QAT runs sparse forward on E4M3 payloads and KL on their BF16 dequant.
        sparse_q, sparse_kv = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
        q, kv = sparse_q.to(torch.bfloat16), sparse_kv.to(torch.bfloat16)
    attention = backend.sparse_attention.sparse_forward(
        sparse_q, sparse_kv, result, meta, key.config, ignore_local_block=mask_local
    )
    indices, contexts = result.index_map, result.backend_contexts
    actual = backend.kl.kl_backward(
        q,
        kv,
        qi,
        ki,
        indices,
        contexts,
        attention.backend_contexts,
        meta,
        key.config,
        ignore_local_block=mask_local,
    )
    reference_indices = indices
    if mask_local:
        # Megatron's KL reads -1-padded indices: drop each query's own block.
        cu_seqlens = meta.cu_seqlens_q.long()
        tokens = torch.arange(int(cu_seqlens[-1]), device=q.device)
        doc_starts = torch.repeat_interleave(
            cu_seqlens[:-1], cu_seqlens[1:] - cu_seqlens[:-1]
        )
        current_block = ((tokens - doc_starts) // 16).to(indices.dtype)
        reference_indices = indices.masked_fill(
            indices == current_block[None, :, None], -1
        )
    # Independent teacher normalization: these short documents retain every
    # causal block, so direct dense QK is also the selected sparse reference.
    teacher_lse = torch.empty_like(attention.backend_contexts[-1])
    for start, end in zip(
        meta.cu_seqlens_q.tolist()[:-1], meta.cu_seqlens_q.tolist()[1:]
    ):
        positions = torch.arange(end - start, device=q.device)
        logits = torch.einsum(
            "qhd,kd->qhk", q[start:end].float(), kv[start:end, 0].float()
        )
        logits *= meta.softmax_scale
        visible = positions[None, :] <= positions[:, None]
        if mask_local:
            visible &= positions[None, :] // 16 != positions[:, None] // 16
        teacher_lse[start:end] = logits.masked_fill(
            ~visible[:, None], -torch.inf
        ).logsumexp(-1)
    torch.testing.assert_close(
        attention.backend_contexts[-1], teacher_lse, atol=3e-5, rtol=2e-6
    )
    expected = model_kl_op(
        q=q,
        k=kv,
        lse=teacher_lse.T.contiguous(),
        qi=qi,
        ki=ki,
        lsei=contexts[1].T.contiguous(),
        topk_idx=reference_indices,
        block_size=16,
        cu_seqlens=meta.cu_seqlens_q,
        max_seqlen=meta.max_seqlen_q,
        sm_scale=meta.softmax_scale,
        sm_scale_i=meta.indexer_softmax_scale,
        # Megatron's Triton KL divides by index heads internally; Magi's CuTe
        # KL receives that factor in its configured coefficient.
        loss_coeff=meta.kl_loss_coeff * 16,
    )
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(
            value.float(), reference.float(), rtol=0.02, atol=2e-6
        )


def test_shared_runtime_preserves_each_recomputed_lse(
    groups, model_compression_ops, monkeypatch
):
    """Interleaved compressed/plain layers must not change a cached runtime config."""
    group, _ = groups
    key = make_key(group)
    runtime = get_runtime_mgr(key).msa_attn_runtime
    torch.manual_seed(52)
    hidden = dispatch(torch.randn(128, 8, device="cuda", dtype=torch.bfloat16), key)
    hidden = hidden.detach().requires_grad_()
    weights = [
        torch.randn(8, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for width in (16 * 128, 128, 128 * 256, 256)
    ]
    observed = []
    forward = runtime.backend.sparse_attention.sparse_forward

    def record(q, kv, indexer_result, meta, config, **kwargs):
        result = forward(q, kv, indexer_result, meta, config, **kwargs)
        observed.append(
            (kwargs["ignore_local_block"], result.backend_contexts[-1].clone())
        )
        return result

    monkeypatch.setattr(runtime.backend.sparse_attention, "sparse_forward", record)

    def compress(keys, context):
        return model_compression_ops.pool_compact(
            keys, 4, block_size=16, layout=context
        )

    outputs = []
    flags = (True, False, True, False)
    for flag in flags:
        ops = MsaV2ScheduleOps(
            index_qk=lambda x, p: (
                (x @ weights[0]).view(-1, 16, 128),
                (x @ weights[1]).view(-1, 1, 128),
            ),
            sparse_qk=lambda x, p: (
                (x @ weights[2]).view(-1, 128, 256),
                (x @ weights[3]).view(-1, 1, 256),
            ),
            output=lambda x: x.clone(),
            index_k_compress=compress if flag else None,
            recompute_sparse_attn=True,
        )
        outputs.append(calc_msa_scheduled(hidden, key, schedule_ops=ops).output)
    for output in reversed(outputs):
        output.sum().backward()
    assert [flag for flag, _ in observed] == list(flags) + list(reversed(flags))
    for original, recomputed in zip(observed[:4], reversed(observed[4:])):
        torch.testing.assert_close(original[1], recomputed[1], rtol=0, atol=0)
    assert runtime.config is key.config
    clear_cache()
