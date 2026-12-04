# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Output ownership and backward contracts of detached MSA subgraphs."""

import gc
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from magi_attn_extensions.MSA import runtime
from magi_attn_extensions.MSA.precision import MsaPrecisionAdapter, MsaPrecisionTensor
from magi_attn_extensions.MSA.runtime import ScheduleNode
from torch.multiprocessing.reductions import StorageWeakRef

_RETAIN_MODES = [
    True,
    pytest.param(
        False,
        marks=pytest.mark.skipif(
            not runtime._OUTPUT_EDGE_OWNS_GRAPH,
            reason="Torch does not support GradientEdge ownership",
        ),
    ),
]


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return x @ weight.T

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return grad @ weight, grad.T @ x


@pytest.mark.parametrize("retain_outputs", _RETAIN_MODES)
@pytest.mark.parametrize("save_output", [False, True])
def test_output_lifetime_and_nested_backward(retain_outputs, save_output):
    def run(scheduled):
        torch.manual_seed(123)
        x = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        weight = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        events = []
        refs = []

        def project(value):
            y = _Projection.apply(value, weight)
            if save_output:
                y = y.sigmoid()
            refs.append(StorageWeakRef(y.untyped_storage()))
            y.register_hook(lambda grad: events.append("inner"))
            return y

        class Outer(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                with torch.enable_grad():
                    ctx.node = ScheduleNode(project, retain_outputs=retain_outputs)
                    return ctx.node.forward(value).payload.detach()

            @staticmethod
            def backward(ctx, grad):
                assert torch.autograd._is_checkpoint_valid()
                return ctx.node.backward((grad,))[0]

        y = Outer.apply(x) if scheduled else project(x)
        y.register_hook(lambda grad: events.append("public"))
        loss = (y + x).square().sum()
        del y
        gc.collect()
        if scheduled:
            assert refs[0].expired() is (not retain_outputs and not save_output)
        loss.backward()
        if scheduled:
            assert events == ["public", "inner"]
        assert refs[0].expired()
        return loss.detach(), x.grad, weight.grad

    for reference, actual in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("retain_outputs", _RETAIN_MODES)
@pytest.mark.parametrize("recompute", [False, True])
def test_multiple_outputs_and_recompute_contexts(retain_outputs, recompute):
    events = []
    refs = []

    @contextmanager
    def context(name):
        events.append(name)
        yield

    def forward(x):
        y = _Projection.apply(x, torch.eye(4))
        refs.append(StorageWeakRef(y.untyped_storage()))
        return y, x.square(), x.detach() * 3

    node = ScheduleNode(
        forward,
        retain_outputs=retain_outputs,
        recompute=recompute,
        context_fn=lambda: (context("forward"), context("recompute")),
        output_operands=("q", "k", "v"),
    )
    x = torch.arange(8.0).reshape(2, 4).requires_grad_()
    outputs = node.forward(x)
    if recompute:
        assert node.outputs is None and node.output_edges is None
        del outputs
        outputs = node.recompute()
    assert (node.outputs is not None) is retain_outputs
    assert node.output_edges[-1] is None
    del outputs
    gc.collect()
    assert refs[-1].expired() is (not retain_outputs)
    (dx,) = node.backward((torch.ones_like(x), torch.ones_like(x), None))
    torch.testing.assert_close(dx, 1 + 2 * x, rtol=0, atol=0)
    assert events == (["forward", "recompute"] if recompute else [])
    assert node.inputs is None and node.output_edges is None
    with pytest.raises(RuntimeError, match="not available"):
        node.backward((torch.ones_like(x), torch.ones_like(x), None))


@pytest.mark.parametrize("retain_outputs", _RETAIN_MODES)
@pytest.mark.parametrize(
    "callback", [lambda x: x.square(), lambda x: x[:2], lambda x: x]
)
def test_no_grad_and_leaf_output(retain_outputs, callback):
    x = torch.ones(4, requires_grad=True)
    node = ScheduleNode(callback, retain_outputs=retain_outputs)
    with torch.no_grad():
        node.forward(x)
    # Views can still require grad under no_grad without having a usable edge.
    assert node.output_edges == (None,)
    assert node.backward((None,)) == (None,)

    # Identity callbacks in grad mode have an AccumulateGrad edge.
    node = ScheduleNode(lambda value: value, retain_outputs=retain_outputs)
    node.forward(x)
    (dx,) = node.backward((torch.ones_like(x),))
    torch.testing.assert_close(dx, torch.ones_like(x), rtol=0, atol=0)


def test_none_operand_bypasses_precision_adapter():
    seen = []

    class _Adapter(MsaPrecisionAdapter):
        def quant(self, tensor, operand):
            seen.append(operand)
            return MsaPrecisionTensor(anchor=tensor, payload=tensor.detach() * 0)

    x = torch.ones(4, requires_grad=True)
    node = ScheduleNode(
        lambda value: (value * 2, value * 3),
        precision_adapter=_Adapter(),
        output_operands=("index_q", None),
    )
    quantized, raw = node.forward(x)
    assert seen == ["index_q"]
    assert raw.payload is raw.anchor
    torch.testing.assert_close(raw.payload, torch.full((4,), 3.0), rtol=0, atol=0)
    torch.testing.assert_close(quantized.payload, torch.zeros(4), rtol=0, atol=0)
    (dx,) = node.backward((torch.zeros(4), torch.ones(4)))
    torch.testing.assert_close(dx, torch.full((4,), 3.0), rtol=0, atol=0)


@pytest.mark.parametrize("retain_outputs", _RETAIN_MODES)
@pytest.mark.parametrize("shape", [(), (4,)])
def test_explicit_gradient_required_even_for_scalar(retain_outputs, shape):
    node = ScheduleNode(lambda x: x * 2, retain_outputs=retain_outputs)
    node.forward(torch.ones(shape, requires_grad=True))
    with pytest.raises(RuntimeError, match="None"):
        node.backward((None,))


@pytest.mark.parametrize("retain_outputs", _RETAIN_MODES)
def test_backward_rejects_wrong_gradient_count(retain_outputs):
    node = ScheduleNode(lambda x: x * 2, retain_outputs=retain_outputs)
    node.forward(torch.ones(4, requires_grad=True))
    with pytest.raises(ValueError):
        node.backward(())


def test_old_torch_can_retain_outputs_but_cannot_drop_them(monkeypatch):
    monkeypatch.setattr(runtime, "_OUTPUT_EDGE_OWNS_GRAPH", False)
    node = ScheduleNode(lambda x: x * 2)
    output = node.forward(torch.ones(4, requires_grad=True))
    assert node.outputs[0] is output
    (dx,) = node.backward((torch.ones(4),))
    torch.testing.assert_close(dx, torch.full((4,), 2.0), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="ownership support"):
        ScheduleNode(lambda x: x, retain_outputs=False)


@pytest.mark.parametrize("grad_enabled", [False, True])
@pytest.mark.parametrize("fp32_anchor", [False, True])
def test_compression_anchor_precision_is_independent_of_payload(
    grad_enabled, fp32_anchor
):
    seen = []

    class _Compress(torch.autograd.Function):
        @staticmethod
        def forward(ctx, keys):
            return keys.float() if fp32_anchor else keys.clone()

        @staticmethod
        def backward(ctx, gradient):
            seen.append(gradient)
            return gradient

    class _Adapter(MsaPrecisionAdapter):
        def quant(self, tensor, operand):
            assert operand == "index_k"
            assert tensor.dtype == torch.bfloat16
            assert not tensor.requires_grad
            return MsaPrecisionTensor(anchor=tensor, payload=tensor)

    keys = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    state = SimpleNamespace(
        calc_meta=SimpleNamespace(
            index_k_layout=SimpleNamespace(compression=SimpleNamespace(total_rows=2))
        )
    )
    with torch.set_grad_enabled(grad_enabled):
        payload, node = runtime.MsaAttnRuntime._compress_index_k(
            state, keys, lambda value, context: _Compress.apply(value), _Adapter(), keys
        )
    torch.testing.assert_close(payload, keys, rtol=0, atol=0)
    assert payload.dtype == keys.dtype
    if grad_enabled:
        gradient = torch.full(keys.shape, 1.002, dtype=torch.float32)
        (grad_keys,) = node.backward((gradient,))
        expected = gradient if fp32_anchor else gradient.bfloat16()
        torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(grad_keys, gradient.bfloat16(), rtol=0, atol=0)
    else:
        assert node.output_edges == (None,)
        node.release()
