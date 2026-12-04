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

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from magi_attention.comm.primitive.grpcoll import (
    _group_collective,
    _zero_cta_rma_grpcoll_impl,
)
from magi_attention.meta.collection import comm_meta as comm_meta_module
from magi_attention.meta.collection.comm_meta import (
    GroupCollectiveArg,
    GroupCollectiveEntry,
    ZeroCTACollectiveArg,
)


def _make_unprepared_zero_cta_arg(group: object) -> ZeroCTACollectiveArg:
    """Build the real type without running its CUDA preparation."""

    arg = object.__new__(ZeroCTACollectiveArg)
    arg.group = group
    return arg


def test_zero_cta_arg_is_a_group_collective_arg() -> None:
    assert issubclass(ZeroCTACollectiveArg, GroupCollectiveArg)


def test_zero_cta_extension_key_tracks_source_contents(tmp_path) -> None:
    source = tmp_path / "kernel.cu"
    header = tmp_path / "kernel.h"
    source.write_bytes(b"source-v1")
    header.write_bytes(b"header-v1")
    paths = (source, header)

    original = _zero_cta_rma_grpcoll_impl._source_content_hash(paths)
    assert original == _zero_cta_rma_grpcoll_impl._source_content_hash(paths)

    header.write_bytes(b"header-v2")
    assert original != _zero_cta_rma_grpcoll_impl._source_content_hash(paths)


def test_zero_cta_generated_state_is_nested_meta_only() -> None:
    generated = {field.name for field in fields(ZeroCTACollectiveArg) if not field.init}
    assert generated == {"runtime", "cast_plan", "reduce_plan"}


def test_zero_cta_next_launch_does_not_wait_on_caller_stream(monkeypatch):
    pending = []

    class DeferredWork:
        def __init__(self, input, output):
            self.input, self.output = input, output
            self.done = False

        def wait(self):
            if not self.done:
                self.output.add_(self.input)
                self.done = True

    def run(input, output, _runtime, _plan):
        work = DeferredWork(input, output)
        pending.append(work)
        return work

    monkeypatch.setattr(
        _zero_cta_rma_grpcoll_impl, "_get_extension", lambda: SimpleNamespace(run=run)
    )
    group = object()
    # Two independently prepared args resolve to the same underlying runtime.
    args = [
        SimpleNamespace(group=group, runtime=SimpleNamespace(runtime_id=lambda: 7))
        for _ in range(2)
    ]
    outputs = [torch.zeros(1), torch.zeros(1)]
    works = [
        _zero_cta_rma_grpcoll_impl._run(torch.tensor([value]), output, arg, None, True)
        for value, output, arg in zip((3.0, 5.0), outputs, args)
    ]
    assert not pending[0].done
    assert outputs[0].item() == 0
    assert works[1].wait_post_process().item() == 5
    assert works[0].wait_post_process().item() == 3
    assert outputs[0].item() == 3  # Repeated raw waits must not reduce twice.


def test_zero_cta_python_reduce_metadata_stays_segment_level(monkeypatch) -> None:
    arg = object.__new__(ZeroCTACollectiveArg)
    arg.rank = 0
    arg.world_size = 2
    arg.dst_indices_list = [[0, 1]]
    arg.src_index_list = [0, 1]
    monkeypatch.setattr(
        comm_meta_module, "_make_device_tensor", lambda values, **_kwargs: values
    )
    for name in (
        "_make_device_tensor_gather_tiles",
        "_make_device_symmetric_gather_tiles",
        "_make_device_reduce_ranges",
    ):
        monkeypatch.setattr(_zero_cta_rma_grpcoll_impl, name, lambda values: values)
    for name in ("create_zero_cta_cast_plan", "create_zero_cta_reduce_plan"):
        monkeypatch.setattr(
            _zero_cta_rma_grpcoll_impl,
            name,
            lambda **kwargs: SimpleNamespace(**kwargs),
        )
    _, reduce_plan = arg._build_direct_meta([300], [150, 150], 300)
    assert reduce_plan.post_reduce_ranges == [(0, 0, 2, 300)]
    assert reduce_plan.post_reduce_src_token_offsets == [0, 300]


def test_zero_cta_hier_reduce_pack_uses_owner_input_offsets(monkeypatch) -> None:
    hierarchy_meta = (
        GroupCollectiveEntry(0, 0, 60, ((3, 0),)),
        GroupCollectiveEntry(0, 60, 20, ((1, 0),)),
        GroupCollectiveEntry(0, 80, 40, ((3, 60),)),
    )
    arg = object.__new__(ZeroCTACollectiveArg)
    arg.rank = 3
    arg.world_size = 4
    arg.hierarchy_meta = hierarchy_meta
    # Hierarchical peers come from the canonical route, not this rank-local
    # compatibility field.
    arg.src_index_list = [1]

    operations = []

    def to_cpu(operation, values):
        operations.append(operation)
        return torch.tensor(values, dtype=torch.int64)

    monkeypatch.setattr(
        comm_meta_module,
        "_make_device_tensor",
        lambda values, **_kwargs: to_cpu("upload", values),
    )
    for operation, name in (
        ("tensor_gather", "_make_device_tensor_gather_tiles"),
        ("symmetric_gather", "_make_device_symmetric_gather_tiles"),
        ("reduce", "_make_device_reduce_ranges"),
    ):
        monkeypatch.setattr(
            _zero_cta_rma_grpcoll_impl,
            name,
            lambda values, operation=operation: to_cpu(operation, values),
        )

    def make_plan(**kwargs):
        return SimpleNamespace(**kwargs)

    for name in ("create_zero_cta_cast_plan", "create_zero_cta_reduce_plan"):
        monkeypatch.setattr(_zero_cta_rma_grpcoll_impl, name, make_plan)
    cast_plan, reduce_plan = arg._build_hierarchical_meta(
        max_per_peer_slot=120,
        nvl=2,
    )

    assert cast_plan.post_gather_tiles.tolist() == [
        [2, 0, 0, 60],
        [2, 60, 60, 40],
    ]
    assert reduce_plan.pack_gather_tiles.tolist() == [
        [0, 0, 60],
        [60, 80, 40],
    ]
    assert {"tensor_gather", "symmetric_gather", "reduce"} <= set(operations)
    assert cast_plan.local_ready_wait_peers == (2,)
    assert reduce_plan.local_ready_signal_peers == (2,)


def test_zero_cta_hierarchy_builds_work_for_relay_only_rank(monkeypatch) -> None:
    arg = object.__new__(ZeroCTACollectiveArg)
    arg.rank = 2
    arg.world_size = 4
    arg.hierarchy_meta = (GroupCollectiveEntry(0, 0, 64, ((3, 200),)),)
    monkeypatch.setattr(
        comm_meta_module, "_make_device_tensor", lambda values, **_kwargs: values
    )

    for name in (
        "_make_device_tensor_gather_tiles",
        "_make_device_symmetric_gather_tiles",
        "_make_device_reduce_ranges",
    ):
        monkeypatch.setattr(_zero_cta_rma_grpcoll_impl, name, lambda values: values)

    def make_plan(**kwargs):
        return SimpleNamespace(**kwargs)

    for name in ("create_zero_cta_cast_plan", "create_zero_cta_reduce_plan"):
        monkeypatch.setattr(_zero_cta_rma_grpcoll_impl, name, make_plan)
    cast_plan, reduce_plan = arg._build_hierarchical_meta(
        max_per_peer_slot=64,
        nvl=2,
    )

    assert cast_plan.pack_gather_tiles == []
    assert cast_plan.post_gather_tiles == []
    assert cast_plan.remote_wait_peers == (0,)
    assert cast_plan.local_ready_signal_peers == (3,)
    assert reduce_plan.send_token_counts == (64, 0, 0, 0)
    assert reduce_plan.local_reduce_ranges == [(0, 0, 1, 64)]
    assert reduce_plan.local_reduce_symmetric_srcs == [(3, 0)]
    assert reduce_plan.local_ready_wait_peers == (3,)


def test_group_cast_dispatches_zero_cta_by_default(monkeypatch) -> None:
    monkeypatch.delenv("MAGI_ATTENTION_ZERO_CTA_COMM", raising=False)
    group = object()
    arg = _make_unprepared_zero_cta_arg(group)
    expected = object()
    captured = {}

    def fake_zero_cta_group_cast_impl(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        _group_collective,
        "zero_cta_group_cast_impl",
        fake_zero_cta_group_cast_impl,
    )
    input_tensor = torch.empty((1, 4))
    result = _group_collective.group_cast(
        input=input_tensor,
        output=None,
        input_split_sizes=[1],
        output_split_sizes=[2],
        dst_indices=[[0]],
        src_index=[0],
        group=group,
        zero_cta_arg=arg,
    )

    assert result is expected
    assert captured["input"] is input_tensor
    assert captured["output"] is None
    assert captured["collective_arg"] is arg
    assert captured["group"] is group
    assert captured["cast_lse"] is False


def test_group_reduce_dispatches_zero_cta_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", "1")
    group = object()
    arg = _make_unprepared_zero_cta_arg(group)
    expected = object()
    captured = {}

    def fake_zero_cta_group_reduce_impl(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        _group_collective,
        "zero_cta_group_reduce_impl",
        fake_zero_cta_group_reduce_impl,
    )
    input_tensor = torch.empty((2, 4))
    output_tensor = torch.zeros((1, 4))
    result = _group_collective.group_reduce(
        input=input_tensor,
        output=output_tensor,
        input_split_sizes=[2],
        output_split_sizes=[1],
        dst_index=[0],
        src_indices=[[0]],
        group=group,
        zero_cta_arg=arg,
    )

    assert result is expected
    assert captured["input"] is input_tensor
    assert captured["output"] is output_tensor
    assert captured["collective_arg"] is arg
    assert captured["group"] is group
    assert captured["reduce_op"] == "sum"
    assert captured["acc_reduce"] is True


@pytest.mark.parametrize("zero_cta_enabled", ["0", "1"])
@pytest.mark.parametrize("operation", ["cast", "reduce"])
def test_dense_collective_uses_a2av(monkeypatch, zero_cta_enabled, operation) -> None:
    monkeypatch.setenv("MAGI_ATTENTION_ZERO_CTA_COMM", zero_cta_enabled)
    monkeypatch.delenv("MAGI_ATTENTION_NATIVE_GRPCOLL", raising=False)
    monkeypatch.delenv("MAGI_ATTENTION_HIERARCHICAL_COMM", raising=False)
    expected = object()
    captured = {}

    def fake_a2av_impl(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        _group_collective, f"a2av_group_{operation}_impl", fake_a2av_impl
    )
    kwargs = dict(
        input=torch.empty((1, 1, 4)),
        output=torch.empty((1, 1, 4)),
        input_split_sizes=[1],
        output_split_sizes=[1],
        group=object(),
        async_op=True,
        input_lse=torch.empty((1, 1, 1)),
        output_lse=torch.empty((1, 1, 1)),
    )
    if operation == "cast":
        kwargs.update(dst_indices=[[0]], src_index=[0], cast_lse=True)
    else:
        kwargs.update(dst_index=[0], src_indices=[[0]], reduce_op="lse")

    result = getattr(_group_collective, f"group_{operation}")(**kwargs)

    assert result is expected
    for name, value in kwargs.items():
        assert captured[name] is value


def test_zero_cta_impl_rejects_unsupported_reduce() -> None:
    group = object()
    input_tensor = torch.empty((1, 4))
    output_tensor = torch.empty((1, 4))

    with pytest.raises(NotImplementedError, match="supports only sum"):
        _zero_cta_rma_grpcoll_impl.zero_cta_group_reduce_impl(
            input=input_tensor,
            output=output_tensor,
            collective_arg=_make_unprepared_zero_cta_arg(group),
            group=group,
            reduce_op="avg",
        )
