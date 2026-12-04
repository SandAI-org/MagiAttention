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

"""CPU-only metadata and output lifetime tests without native extensions."""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_layout_types():
    """Load metadata classes without importing CUDA extension packages."""
    source = Path(__file__).parents[1] / "magi_attn_extensions" / "MSA" / "types.py"
    definitions = {"MsaIndexKLayout", "MsaIndexKCompressionContext", "MsaCalcMeta"}
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *[
                node
                for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name in definitions
            ],
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "dataclass": dataclass, "__name__": __name__}
    exec(compile(module, str(source), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in definitions})


LAYOUT_TYPES = _load_layout_types()


@pytest.fixture
def backend_state_type():
    source = (
        Path(__file__).parents[1]
        / "magi_attn_extensions"
        / "MSA"
        / "backends"
        / "msa_v2.py"
    )
    definition = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MsaV2BackendState"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            definition,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {
        "dataclass": dataclass,
        "field": field,
        "MsaBackendState": object,
        "__name__": __name__,
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[definition.name]


@pytest.fixture
def indexer_forward():
    source = (
        Path(__file__).parents[1]
        / "magi_attn_extensions"
        / "MSA"
        / "backends"
        / "msa_v2.py"
    )
    tree = ast.parse(source.read_text())
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_MsaV2Backend"
    )
    definition = next(
        node for node in owner.body if getattr(node, "name", None) == "indexer_forward"
    )
    expand_index_k = next(
        node for node in tree.body if getattr(node, "name", None) == "_expand_index_k"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            expand_index_k,
            definition,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "IndexerResult": SimpleNamespace}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[definition.name]


def _meta(compact, padding):
    return SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        index_k_layout=LAYOUT_TYPES.MsaIndexKLayout(
            cu_seqlens_k=torch.tensor([0, 16], dtype=torch.int32),
            cu_seqlens_ki=(
                torch.tensor([0, 4], dtype=torch.int32) if compact else None
            ),
        ),
        fragment_indices=None,
        max_seqlen_q=4,
        max_seqlen_k=16,
        indexer_softmax_scale=128**-0.5,
        init_blocks=0,
        local_blocks=1,
        deterministic=False,
        valid_q_mask=torch.tensor([True, False, True, False]) if padding else None,
        q_block_bases=None,
    )


def _workspace():
    return SimpleNamespace(
        topk_idx=torch.empty((4, 128), dtype=torch.int32),
        topk_length=torch.empty(4, dtype=torch.int32),
        topk_lse=torch.empty((4, 16), dtype=torch.float32),
        idx_lse=torch.empty((4, 16), dtype=torch.float32),
    )


def _outputs(workspace):
    return (
        workspace.topk_idx.unsqueeze(0),
        workspace.topk_length.unsqueeze(0),
        workspace.topk_lse,
        workspace.idx_lse,
    )


def _result_outputs(result):
    return (result.index_map, *result.backend_contexts)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("use_fp16_score", [False, True])
def test_reused_schedule_preserves_each_forwards_saved_outputs(
    indexer_forward, backend_state_type, compact, padding, use_fp16_score
):
    schedule = object()
    invocations = []

    def kernel(**kwargs):
        invocations.append(kwargs)
        workspace = _workspace()
        for offset, output in enumerate(_outputs(workspace)):
            output.fill_(len(invocations) + offset)
        return _outputs(workspace)

    backend = SimpleNamespace(ops=SimpleNamespace(indexer_forward=kernel))
    meta = _meta(compact, padding)
    config = SimpleNamespace(use_fp16_score=use_fp16_score)
    query = torch.empty((4, 16, 128))
    key = torch.empty((4 if compact else 16, 1, 128))
    state = backend_state_type(indexer_schedules={compact: schedule})

    def forward():
        return indexer_forward(
            backend,
            query,
            key,
            meta,
            config,
            backend_state=state,
            compact_index_k=compact,
        )

    first = _result_outputs(forward())
    saved = tuple(output.clone() for output in first)
    second = _result_outputs(forward())

    assert len(invocations) == 2
    for invocation in invocations:
        assert invocation["schedule"] is schedule
        assert "scratch" not in invocation
        assert "workspace" not in invocation
        assert invocation["cu_seqlens_k"] is meta.index_k_layout.cu_seqlens_k
        assert invocation["cu_seqlens_ki"] is meta.index_k_layout.cu_seqlens_ki
        assert invocation["use_fp16_score"] is use_fp16_score
    for offset, (retained, expected, current) in enumerate(
        zip(first, saved, second, strict=True)
    ):
        torch.testing.assert_close(retained, expected)
        current_expected = torch.full_like(current, 2 + offset)
        if offset == 1 and padding:
            current_expected[:, ~meta.valid_q_mask] = 0
        torch.testing.assert_close(current, current_expected)
        assert retained.data_ptr() != current.data_ptr()
        assert retained.is_contiguous()
        assert current.is_contiguous()
    if padding:
        torch.testing.assert_close(
            first[1], torch.tensor([[2, 0, 2, 0]], dtype=torch.int32)
        )


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("padding", [False, True])
def test_first_forward_keeps_invocation_owned_outputs(
    indexer_forward, backend_state_type, compact, padding
):
    schedule = object()
    outputs = _outputs(_workspace())
    for output in outputs:
        output.fill_(1)

    def kernel(**kwargs):
        assert kwargs["schedule"] is schedule
        assert "scratch" not in kwargs
        assert "workspace" not in kwargs
        return outputs

    backend = SimpleNamespace(
        ops=SimpleNamespace(
            indexer_forward=kernel,
            prepare_indexer_schedule=lambda *args, **kwargs: schedule,
        )
    )
    result = indexer_forward(
        backend,
        torch.empty((4, 16, 128)),
        torch.empty((4 if compact else 16, 1, 128)),
        _meta(compact, padding),
        SimpleNamespace(use_fp16_score=False),
        backend_state=backend_state_type(),
        compact_index_k=compact,
    )

    for actual, expected in zip(_result_outputs(result), outputs[:3], strict=True):
        assert actual is expected


def test_schedule_is_passed_as_state_without_workspace_cache(
    indexer_forward, backend_state_type
):
    schedule = object()
    invocations = []

    def kernel(**kwargs):
        invocations.append(kwargs)
        return _outputs(_workspace())

    backend = SimpleNamespace(ops=SimpleNamespace(indexer_forward=kernel))
    indexer_forward(
        backend,
        torch.empty((4, 16, 128)),
        torch.empty((16, 1, 128)),
        _meta(False, False),
        SimpleNamespace(use_fp16_score=False),
        backend_state=backend_state_type(indexer_schedules={False: schedule}),
    )
    assert invocations[0]["schedule"] is schedule
    assert "scratch" not in invocations[0]
    assert "workspace" not in invocations[0]


def test_noncompact_indexer_ignores_available_compact_metadata(
    indexer_forward, backend_state_type
):
    meta = _meta(True, False)

    def kernel(**kwargs):
        assert kwargs["cu_seqlens_k"] is meta.index_k_layout.cu_seqlens_k
        assert kwargs["cu_seqlens_ki"] is None
        assert kwargs["ki"].shape[0] == 16
        return _outputs(_workspace())

    indexer_forward(
        SimpleNamespace(ops=SimpleNamespace(indexer_forward=kernel)),
        torch.empty((4, 16, 128)),
        torch.empty((16, 1, 128)),
        meta,
        SimpleNamespace(use_fp16_score=False),
        backend_state=backend_state_type(indexer_schedules={False: object()}),
        compact_index_k=False,
    )


@pytest.mark.parametrize("tree", [False, True])
def test_missing_compact_metadata_fails_before_kernel(
    indexer_forward, backend_state_type, tree
):
    with pytest.raises(NotImplementedError, match="compact index-K layout"):
        indexer_forward(
            SimpleNamespace(ops=SimpleNamespace()),
            torch.empty((4, 16, 128)),
            torch.empty((4, 1, 128)),
            _meta(False, False),
            SimpleNamespace(use_fp16_score=False),
            compact_index_k=True,
            backend_state=backend_state_type(
                tree_indexer_plan=object() if tree else None
            ),
        )


@pytest.mark.parametrize("compact", [False, True])
def test_tree_indexer_keeps_token_layout(indexer_forward, backend_state_type, compact):
    meta = _meta(True, False)
    meta.index_k_layout = LAYOUT_TYPES.MsaIndexKLayout(
        cu_seqlens_k=meta.index_k_layout.cu_seqlens_k,
        cu_seqlens_ki=meta.index_k_layout.cu_seqlens_ki,
        compression=LAYOUT_TYPES.MsaIndexKCompressionContext(
            required_k_doc_cu_seqlens=torch.tensor([0, 16], dtype=torch.int32),
            window=4,
            starts=torch.tensor([0, 4, 8, 12]),
            sizes=torch.tensor([4, 4, 4, 4]),
        ),
    )
    compact_keys = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1)
    token_keys = compact_keys.repeat_interleave(4, dim=0)
    plan = object()

    def kernel(query, key, actual_plan, **kwargs):
        assert actual_plan is plan
        assert "cu_seqlens_ki" not in kwargs
        assert torch.equal(key, token_keys)
        if not compact:
            assert key.data_ptr() == token_keys.data_ptr()
        return _outputs(_workspace())

    indexer_forward(
        SimpleNamespace(ops=SimpleNamespace(indexer_tree_forward=kernel)),
        torch.empty((4, 16, 128)),
        compact_keys if compact else token_keys,
        meta,
        SimpleNamespace(use_fp16_score=False),
        backend_state=backend_state_type(tree_indexer_plan=plan),
        compact_index_k=compact,
    )


@pytest.mark.parametrize("use_fp16_score", [False, True])
def test_runtime_states_isolate_lazy_schedules_and_reuse_both_layouts(
    indexer_forward, backend_state_type, use_fp16_score
):
    prepared, consumed = [], []

    def prepare(cu_query, cu_key, **kwargs):
        schedule = object()
        prepared.append((schedule, cu_query, cu_key, kwargs))
        return schedule

    def kernel(**kwargs):
        consumed.append(kwargs["schedule"])
        return _outputs(_workspace())

    backend = SimpleNamespace(
        ops=SimpleNamespace(indexer_forward=kernel, prepare_indexer_schedule=prepare)
    )
    states = [backend_state_type(), backend_state_type()]
    metadata = [_meta(True, False), _meta(True, False)]
    metadata[1].cu_seqlens_q = torch.tensor([0, 1, 4], dtype=torch.int32)
    metadata[1].index_k_layout = LAYOUT_TYPES.MsaIndexKLayout(
        cu_seqlens_k=torch.tensor([0, 4, 16], dtype=torch.int32),
        cu_seqlens_ki=torch.tensor([0, 1, 4], dtype=torch.int32),
    )
    calls = [(0, True), (1, False), (0, False), (1, True), (0, True), (1, False)]
    for owner, compact in calls:
        indexer_forward(
            backend,
            torch.empty((4, 16, 128)),
            torch.empty((4 if compact else 16, 1, 128)),
            metadata[owner],
            SimpleNamespace(use_fp16_score=use_fp16_score),
            backend_state=states[owner],
            compact_index_k=compact,
        )

    assert len(prepared) == 4
    assert consumed[0] is consumed[4]
    assert consumed[1] is consumed[5]
    assert len({id(schedule) for schedule in consumed}) == 4
    assert states[0].indexer_schedules is not states[1].indexer_schedules
    for state in states:
        assert set(state.indexer_schedules) == {False, True}
    for (schedule, cu_query, cu_key, kwargs), (owner, compact) in zip(
        prepared, calls[:4], strict=True
    ):
        meta = metadata[owner]
        assert schedule is states[owner].indexer_schedules[compact]
        assert cu_query is meta.cu_seqlens_q
        assert cu_key is meta.index_k_layout.cu_seqlens_k
        assert kwargs["cu_seqlens_ki"] is (
            meta.index_k_layout.cu_seqlens_ki if compact else None
        )
        assert kwargs["total_q"] == 4
        assert kwargs["use_fp16_score"] is use_fp16_score
    assert vars(backend) == {"ops": backend.ops}


def test_failed_preparation_does_not_poison_state(indexer_forward, backend_state_type):
    state = backend_state_type()
    attempts = []
    schedule = object()

    def prepare(*args, **kwargs):
        attempts.append(None)
        if len(attempts) == 1:
            raise RuntimeError("preparation failed")
        return schedule

    backend = SimpleNamespace(
        ops=SimpleNamespace(
            indexer_forward=lambda **kwargs: _outputs(_workspace()),
            prepare_indexer_schedule=prepare,
        )
    )

    def forward():
        return indexer_forward(
            backend,
            torch.empty((4, 16, 128)),
            torch.empty((16, 1, 128)),
            _meta(False, False),
            SimpleNamespace(use_fp16_score=False),
            backend_state=state,
        )

    with pytest.raises(RuntimeError, match="preparation failed"):
        forward()
    assert not state.indexer_schedules
    forward()
    forward()
    assert len(attempts) == 2
    assert state.indexer_schedules == {False: schedule}


def test_layout_and_legacy_aliases_keep_tensor_identity():
    token = torch.tensor([0, 4, 10, 15], dtype=torch.int32)
    compact = torch.tensor([0, 1, 3, 5], dtype=torch.int32)
    document = torch.tensor([0, 10, 15], dtype=torch.int32)
    compression = LAYOUT_TYPES.MsaIndexKCompressionContext(
        required_k_doc_cu_seqlens=document,
        window=4,
        starts=torch.tensor([0, 4, 8, 10, 14]),
        sizes=torch.tensor([4, 4, 2, 4, 1]),
    )
    layout = LAYOUT_TYPES.MsaIndexKLayout(token, compact, compression)
    meta = LAYOUT_TYPES.MsaCalcMeta(
        kernel_backend=None,
        cu_seqlens_q=torch.tensor([0, 4, 10, 15]),
        valid_q_mask=None,
        index_k_layout=layout,
        fragment_indices=torch.tensor([0, 0, 2]),
        position_ids=torch.arange(15),
        max_seqlen_q=6,
        max_seqlen_k=10,
        softmax_scale=1.0,
        indexer_softmax_scale=1.0,
        init_blocks=0,
        local_blocks=1,
        kl_loss_coeff=0.25,
        deterministic=True,
        high_precision_reduce=False,
        total_k_rows=2,
    )

    assert meta.cu_seqlens_k is token
    assert meta.cu_seqlens_ki is compact
    assert meta.index_k_compression is compression
    assert compression.cu_seqlens is document
    assert compression.required_k_doc_cu_seqlens is document
    for compressed in (False, True):
        token_arg, compact_arg = layout.kernel_cu_seqlens(compressed)
        assert token_arg is token
        assert compact_arg is (compact if compressed else None)


def test_uncompressed_layout_does_not_need_compression_metadata():
    token = torch.tensor([0, 3, 8], dtype=torch.int32)
    layout = LAYOUT_TYPES.MsaIndexKLayout(token)
    token_arg, compact_arg = layout.kernel_cu_seqlens(False)
    assert token_arg is token
    assert compact_arg is None
    assert layout.cu_seqlens_ki is None
    assert layout.compression is None
    with pytest.raises(NotImplementedError, match="compact index-K layout"):
        layout.kernel_cu_seqlens(True)
