# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd import Variable
from torch.autograd.graph import GradientEdge, get_gradient_edge
from torch.distributed.device_mesh import DeviceMesh

from magi_attention import env
from magi_attention.api.magi_attn_interface import GeneralAttnMaskType
from magi_attention.common import AttnRanges
from magi_attention.common.enum import AttnMaskType
from magi_attention.functional.dispatch import dispatch_func, undispatch_func
from magi_attention.meta.collection import DispatchMeta
from magi_attention.meta.solver.dispatch_solver import (
    DispatchConfig,
    HierarchicalDispatchAlg,
)
from magi_attention.utils.general import _make_device_tensor, wrap_to_list

from .backends import MsaBackendState, get_msa_backend, get_msa_backend_property
from .comm import (
    MsaGroupCastWork,
    MsaGroupCollectiveArg,
    MsaGroupReduceWork,
    group_cast_required_k,
    init_msa_index_k_group_collective_arg,
    init_msa_kv_group_collective_arg,
    launch_group_cast_required_k,
    launch_group_reduce_required_dk,
    wait_group_cast_required_k,
    wait_group_reduce_required_dk,
)
from .precision import (
    DEFAULT_MSA_PRECISION_ADAPTER,
    MsaOperand,
    MsaPrecisionAdapter,
    MsaPrecisionTensor,
)
from .solver import MsaAttnSolver
from .types import (
    IndexerResult,
    MsaBackwardHandle,
    MsaCalcMeta,
    MsaCommMeta,
    MsaConfig,
    MsaRuntimeKey,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    SparseForwardResult,
)
from .utils import (
    RecomputeState,
    make_causal_self_attn_ranges,
    make_msa_dispatch_meta,
    resolve_chunk_size,
    validate_host_cu_seqlens,
)

_MSA_RUNTIME_SLOT = 0
_OUTPUT_EDGE_OWNS_GRAPH = "ownership_token" in GradientEdge._fields


class ScheduleNode:
    """A detached ordinary-autograd subgraph driven explicitly in backward.

    Set ``retain_outputs=False`` when consumers do not need to read the saved
    output payloads again. Backward keeps complete gradient edges instead;
    tensors legitimately saved by autograd functions remain alive as usual.
    This requires Torch's GradientEdge ownership support.
    """

    def __init__(
        self,
        forward_func: Callable,
        *,
        input_requires_grad: tuple[bool, ...] | None = None,
        recompute: bool = False,
        retain_outputs: bool = True,
        context_fn: (
            Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None
        ) = None,
        precision_adapter: MsaPrecisionAdapter = DEFAULT_MSA_PRECISION_ADAPTER,
        output_operands: tuple[MsaOperand | None, ...] = ("output",),
    ) -> None:
        if not retain_outputs and not _OUTPUT_EDGE_OWNS_GRAPH:
            raise RuntimeError(
                "retain_outputs=False requires Torch GradientEdge ownership support"
            )
        self.retain_outputs = retain_outputs
        self.forward_func: Callable | None = forward_func
        self.input_requires_grad = input_requires_grad
        self.recompute_enabled = recompute
        self.context_fn = context_fn
        self.precision_adapter = precision_adapter
        self.output_operands = output_operands
        self.recompute_context: AbstractContextManager | None = None
        self.recompute_inputs: tuple[torch.Tensor, ...] | None = None
        self.inputs: tuple[torch.Tensor, ...] | None = None
        self.outputs: tuple[MsaPrecisionTensor, ...] | None = None
        self.output_edges: tuple[GradientEdge | None, ...] | None = None

    def forward(self, *inputs: torch.Tensor):
        if not self.recompute_enabled:
            return self._forward_with_graph(inputs)

        leaves = self._make_leaves(inputs)
        self.recompute_inputs = leaves
        forward_func = self.forward_func
        if forward_func is None:
            raise RuntimeError("MSA schedule node was already released")
        forward_context: AbstractContextManager = nullcontext()
        self.recompute_context = nullcontext()
        if self.context_fn is not None:
            forward_context, self.recompute_context = self.context_fn()
        with torch.no_grad(), forward_context:
            return self._adapt_outputs(forward_func(*leaves))

    def recompute(self):
        if not self.recompute_enabled or self.recompute_inputs is None:
            raise RuntimeError("MSA schedule node has no recompute state")
        recompute_context = self.recompute_context
        if recompute_context is None:
            raise RuntimeError("MSA schedule node has no recompute context")
        with torch.enable_grad(), recompute_context:
            return self._forward_with_graph(self.recompute_inputs)

    def backward(
        self,
        output_grads: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        if self.inputs is None or self.output_edges is None:
            raise RuntimeError("MSA schedule node is not available for backward")

        active_outputs = []
        active_grads = []
        for edge, grad in zip(self.output_edges, output_grads, strict=True):
            if edge is not None:
                active_outputs.append(edge)
                active_grads.append(grad)
        if active_outputs:
            Variable._execution_engine.run_backward(
                tensors=tuple(active_outputs),
                grad_tensors=tuple(active_grads),
                keep_graph=False,
                create_graph=False,
                inputs=(),
                allow_unreachable=True,
                accumulate_grad=True,
            )
        input_grads = tuple(input_.grad for input_ in self.inputs)
        self.release()
        return input_grads

    def release(self) -> None:
        self.recompute_inputs = None
        self.inputs = None
        self.outputs = None
        self.output_edges = None
        self.forward_func = None
        self.context_fn = None
        self.recompute_context = None

    def _adapt_outputs(self, result):
        returns_tuple = isinstance(result, tuple)
        tensors = result if returns_tuple else (result,)
        if len(tensors) != len(self.output_operands):
            raise ValueError(
                "MSA schedule callback output count does not match precision operands"
            )
        # A ``None`` operand keeps the raw activation without a QAT payload.
        outputs = tuple(
            (
                MsaPrecisionTensor(anchor=tensor, payload=tensor)
                if operand is None
                else self.precision_adapter.quant(tensor, operand)
            )
            for tensor, operand in zip(tensors, self.output_operands, strict=True)
        )
        return outputs if returns_tuple else outputs[0]

    def _make_leaves(
        self,
        inputs: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        input_requires_grad = self.input_requires_grad
        if input_requires_grad is None:
            input_requires_grad = tuple(tensor.requires_grad for tensor in inputs)
        leaves = []
        for tensor, requires_grad in zip(inputs, input_requires_grad, strict=True):
            leaf = tensor.detach()
            leaf.requires_grad_(requires_grad)
            leaves.append(leaf)
        return tuple(leaves)

    def _forward_with_graph(self, inputs: tuple[torch.Tensor, ...]):
        self.inputs = self._make_leaves(inputs)
        forward_func = self.forward_func
        if forward_func is None:
            raise RuntimeError("MSA schedule node was already released")
        result = self._adapt_outputs(forward_func(*self.inputs))
        outputs = result if isinstance(result, tuple) else (result,)
        # Complete edges keep Python autograd Functions alive without owning Y.
        self.output_edges = tuple(
            (
                get_gradient_edge(output.anchor)
                if torch.is_grad_enabled() and output.anchor.requires_grad
                else None
            )
            for output in outputs
        )
        self.outputs = outputs if self.retain_outputs else None
        return result


@dataclass(frozen=True)
class _ForwardState:
    indexer_result: IndexerResult
    sparse_result: SparseForwardResult | RecomputeState
    attention_metadata: object | None = None


@dataclass(frozen=True)
class _PrefetchRecomputeResult:
    """Projection outputs and casts launched by prefetch_stage_recompute."""

    sparse_projection_outputs: tuple[MsaPrecisionTensor, ...]
    index_projection_outputs: tuple[MsaPrecisionTensor, MsaPrecisionTensor]
    kv_work: MsaGroupCastWork | tuple[torch.Tensor, torch.Tensor] | None
    index_k_work: MsaGroupCastWork | None


@dataclass(frozen=True)
class _PrefetchKlResult:
    """Ready sparse operands and gradients produced by prefetch_stage_kl_backward."""

    required_kv: tuple[torch.Tensor, ...]
    sparse_result: SparseForwardResult
    dindex_q: torch.Tensor
    required_dindex_k: torch.Tensor | None


@dataclass(frozen=True)
class _CoreReplayResult:
    """Core operands restored by output replay before autograd backward."""

    sparse_projection_outputs: tuple[MsaPrecisionTensor, ...]
    index_projection_outputs: tuple[MsaPrecisionTensor, MsaPrecisionTensor]
    required_kv: tuple[torch.Tensor, ...]
    sparse_result: SparseForwardResult


@dataclass
class _PrefetchTicket:
    """Each result is published only after its prefetch stage completes."""

    recompute_result: _PrefetchRecomputeResult | None = None
    kl_result: _PrefetchKlResult | None = None


@dataclass(frozen=True)
class _BackwardResult:
    dq: torch.Tensor
    dshared_kv: torch.Tensor
    dindex_q: torch.Tensor
    dindex_k: torch.Tensor


@dataclass(frozen=True)
class _V1BackwardResult:
    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor
    dindex_q: torch.Tensor
    dindex_k: torch.Tensor


@dataclass
class _ScheduledState:
    """Schedule nodes and their invocation-local calculation state."""

    index_projection_node: ScheduleNode
    sparse_projection_node: ScheduleNode
    output_projection_node: ScheduleNode
    core: _ForwardState
    ticket: _PrefetchTicket | None = None
    index_k_compress: Callable | None = None
    index_k_compact: bool = True
    core_replay: _CoreReplayResult | None = None

    def release(self) -> None:
        self.ticket = None
        self.index_k_compress = None
        self.core_replay = None
        self.index_projection_node.release()
        self.sparse_projection_node.release()
        self.output_projection_node.release()
        sparse_result = self.core.sparse_result
        if isinstance(sparse_result, RecomputeState):
            sparse_result.release()


class _ForwardSchedule:
    """Invocation-local operands and operations shared by both forward variants."""

    def __init__(
        self,
        runtime: MsaAttnRuntime,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV1ScheduleOps | MsaV2ScheduleOps,
    ) -> None:
        self.runtime = runtime
        self.hidden_states = hidden_states
        self.schedule_ops = schedule_ops
        self.recompute_qkv_rope = (
            schedule_ops.recompute_qkv_rope and torch.is_grad_enabled()
        )
        self.recompute_sparse_attn = (
            schedule_ops.recompute_sparse_attn and torch.is_grad_enabled()
        )
        # Forward-only invocations have no backward state to replay.
        self.register_core_recompute = (
            schedule_ops.register_core_recompute if torch.is_grad_enabled() else None
        )
        self.is_v1 = isinstance(schedule_ops, MsaV1ScheduleOps)
        self.attention_kwargs: dict[str, Any] = {}
        self._project_sparse: Callable
        self._validate: Callable
        self._cast_kv: Callable
        self._wait_cast_kv: Callable
        self._indexer_forward: Callable
        self._sparse_forward: Callable
        self._validation_args: tuple
        self._validation_kwargs: dict[str, Any]
        self._indexer_kwargs: dict[str, Any]
        self._sparse_operands: tuple[MsaOperand | None, ...]
        if isinstance(schedule_ops, MsaV1ScheduleOps):
            self.index_k_compress = None
            self._project_sparse = schedule_ops.sparse_qkv
            self._sparse_operands = ("q", "k", "v")
            self._validate = runtime.backend.validate_inputs
            self._validation_args = (runtime.comm_meta.local_q_tokens,)
            self._validation_kwargs = {}
            self._cast_kv = runtime._launch_packed_kv_group_cast
            self._wait_cast_kv = runtime._wait_packed_kv_group_cast
            self._indexer_forward = runtime._launch_indexer_fwd_kernel_v1
            self._indexer_kwargs = {}
            self._sparse_forward = runtime._launch_sparse_attn_fwd_kernel_v1
        else:
            self.index_k_compress = schedule_ops.index_k_compress
            self._project_sparse = schedule_ops.sparse_qk
            self._sparse_operands = ("q", "shared_kv")
            self._validate = runtime._validate_inputs
            self._validation_args = ()
            self._validation_kwargs = {
                "deferred_index_k_quant": self.index_k_compress is not None
            }
            self._cast_kv = runtime._launch_kv_group_cast
            self._wait_cast_kv = runtime._wait_group_cast
            self._indexer_forward = runtime._launch_indexer_fwd_kernel_v2
            self._indexer_kwargs = {
                "compact_index_k": (
                    self.index_k_compress is not None and schedule_ops.index_k_compact
                ),
                "ignore_local_block": self.index_k_compress is not None,
            }
            self._sparse_forward = runtime._launch_sparse_attn_fwd_kernel

    def project_index(self) -> None:
        project = self.schedule_ops.index_qk
        position_ids = self.runtime.calc_meta.position_ids
        # Nodes outlive this schedule; capture only the callback and positions.
        # Compression must see the raw index K, so its QAT payload is deferred
        # until after communication and compression.
        index_operands: tuple[MsaOperand | None, ...] = (
            ("index_q", None)
            if self.index_k_compress is not None
            else ("index_q", "index_k")
        )
        self.index_projection_node = ScheduleNode(
            lambda hidden: project(hidden, position_ids),
            input_requires_grad=(False,),
            recompute=self.recompute_qkv_rope,
            context_fn=self.schedule_ops.qkv_context_fn,
            precision_adapter=self.schedule_ops.precision_adapter,
            output_operands=index_operands,
        )
        self.index_q, self.index_k = self.index_projection_node.forward(
            self.hidden_states
        )

    def launch_index_cast(self) -> None:
        self.index_k_work = self.runtime._launch_index_k_group_cast(
            self.index_k.payload
        )

    def project_sparse(self) -> None:
        project = self._project_sparse
        position_ids = self.runtime.calc_meta.position_ids
        self.sparse_projection_node = ScheduleNode(
            lambda hidden: project(hidden, position_ids),
            recompute=self.recompute_qkv_rope,
            context_fn=self.schedule_ops.qkv_context_fn,
            precision_adapter=self.schedule_ops.precision_adapter,
            output_operands=self._sparse_operands,
        )
        self.projections = self.sparse_projection_node.forward(self.hidden_states)
        self._validate(
            *(tensor.payload for tensor in self.projections),
            self.index_q.payload,
            self.index_k.payload,
            *self._validation_args,
            **self._validation_kwargs,
        )

    def wait_index_cast(self) -> None:
        self.required_index_k = self.runtime._wait_group_cast(self.index_k_work)

    def compact_index_k(self) -> None:
        """Compress gathered index K into the compact rows the indexer addresses.

        This sits between the index-K wait and the KV cast, so the overlap order
        is unchanged. It also builds the deferred QAT payload. Without a callback
        there is nothing to reduce: the uncompressed indexer kernel reads one row
        per required-K token.
        """
        if self.index_k_compress is None:
            return
        assert isinstance(self.schedule_ops, MsaV2ScheduleOps)
        with torch.no_grad():
            self.required_index_k, _ = self.runtime._compress_index_k(
                self.required_index_k,
                self.index_k_compress,
                self.schedule_ops.precision_adapter,
                self.index_q.payload,
                compact_index_k=self.schedule_ops.index_k_compact,
            )

    def launch_kv_cast(self) -> None:
        self.kv_work = self._cast_kv(
            *(tensor.payload for tensor in self.projections[1:])
        )

    def compute_indexer(self) -> None:
        self.indexer_result = self._indexer_forward(
            self.schedule_ops.precision_adapter,
            self.index_q.payload,
            self.required_index_k,
            **self._indexer_kwargs,
        )
        if self.is_v1:
            self.attention_kwargs[
                "attention_metadata"
            ] = self.runtime.backend.sparse_attention.prepare_attention(
                self.indexer_result,
                self.runtime.calc_meta,
                total_k=self.runtime.comm_meta.calc_kv_tokens,
                qhead_per_kv=(
                    self.projections[0].payload.shape[1]
                    // self.projections[1].payload.shape[1]
                ),
            )

    def wait_kv_cast(self) -> None:
        required_kv = self._wait_cast_kv(self.kv_work)
        self.required_kv = (
            required_kv if isinstance(required_kv, tuple) else (required_kv,)
        )

    def sparse_forward(self) -> None:
        kwargs = dict(self.attention_kwargs)
        if not self.is_v1:
            kwargs["ignore_local_block"] = self.index_k_compress is not None
        self.sparse_result = self._sparse_forward(
            self.projections[0].payload,
            *self.required_kv,
            self.indexer_result,
            **kwargs,
        )

    def project_output(self) -> None:
        self.output_projection_node = ScheduleNode(
            self.schedule_ops.output,
            input_requires_grad=(torch.is_grad_enabled(),),
            retain_outputs=not _OUTPUT_EDGE_OWNS_GRAPH,
        )
        self.output = self.output_projection_node.forward(self.sparse_result.output)

    def result(self) -> tuple[torch.Tensor, _ScheduledState]:
        retained: SparseForwardResult | RecomputeState = self.sparse_result
        if self.recompute_sparse_attn:
            retained = RecomputeState(self.sparse_result.output).discard_output()
        state = _ScheduledState(
            index_projection_node=self.index_projection_node,
            sparse_projection_node=self.sparse_projection_node,
            output_projection_node=self.output_projection_node,
            index_k_compress=self.index_k_compress,
            index_k_compact=getattr(self.schedule_ops, "index_k_compact", False),
            core=_ForwardState(
                indexer_result=self.indexer_result,
                sparse_result=retained,
                attention_metadata=self.attention_kwargs.get("attention_metadata"),
            ),
        )
        if self.register_core_recompute is not None:
            self.register_core_recompute(
                partial(self.runtime._recompute_scheduled_core, state)
            )
        return self.output.payload, state


class _BackwardSchedule:
    """Invocation-local operands and operations shared by both backward orders."""

    def __init__(
        self,
        runtime: MsaAttnRuntime,
        state: _ScheduledState,
        dout: torch.Tensor | None = None,
    ) -> None:
        self.runtime = runtime
        self.state = state
        self.dout = dout
        self.precision = state.sparse_projection_node.precision_adapter
        self.is_v1 = runtime.backend.input_type is MsaV1Inputs
        self.attention_kwargs = (
            {"attention_metadata": state.core.attention_metadata} if self.is_v1 else {}
        )
        self.kv_work: MsaGroupCastWork | tuple[torch.Tensor, torch.Tensor] | None = None
        self.index_k_work: MsaGroupCastWork | None = None
        self.index_dk_work: MsaGroupReduceWork | None = None
        self.required_dindex_k: torch.Tensor | None = None
        self._cast_kv: Callable
        self._wait_cast_kv: Callable
        self._reduce_kv: Callable
        self._wait_reduce_kv: Callable
        self._sparse_forward: Callable
        # Bind the variant's communication operations once. Both variants use
        # tuples for KV operands and gradients throughout the shared schedule.
        if self.is_v1:
            self._cast_kv = runtime._launch_packed_kv_group_cast
            self._wait_cast_kv = runtime._wait_packed_kv_group_cast
            self._reduce_kv = runtime._launch_packed_kv_group_reduce
            self._wait_reduce_kv = runtime._wait_packed_kv_group_reduce
            self._sparse_forward = runtime._launch_sparse_attn_fwd_kernel_v1
        else:
            self._cast_kv = runtime._launch_kv_group_cast
            self._wait_cast_kv = runtime._wait_group_cast
            self._reduce_kv = runtime._launch_kv_group_reduce
            self._wait_reduce_kv = runtime._wait_group_reduce
            self._sparse_forward = runtime._launch_sparse_attn_fwd_kernel

    @staticmethod
    def projection_outputs(node: ScheduleNode) -> tuple[MsaPrecisionTensor, ...]:
        outputs = node.recompute() if node.recompute_enabled else node.outputs
        if outputs is None:
            raise RuntimeError("MSA schedule node is not available for backward")
        return outputs

    @staticmethod
    def as_tuple(
        value: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        return value if isinstance(value, tuple) else (value,)

    def restore_sparse_projection(self) -> None:
        self.projections = self.projection_outputs(self.state.sparse_projection_node)

    def restore_index_projection(self) -> None:
        self.index_q, self.index_k = self.projection_outputs(
            self.state.index_projection_node
        )

    def load_recompute(self, result: _PrefetchRecomputeResult) -> None:
        self.projections = result.sparse_projection_outputs
        self.index_q, self.index_k = result.index_projection_outputs
        self.kv_work, self.index_k_work = result.kv_work, result.index_k_work

    def load_prefetched(self) -> None:
        ticket = self.state.ticket
        assert ticket is not None
        assert ticket.recompute_result is not None and ticket.kl_result is not None
        self.load_recompute(ticket.recompute_result)
        result = ticket.kl_result
        self.required_kv = result.required_kv
        self.sparse_result = result.sparse_result
        self.sparse_output = result.sparse_result.output
        self.dindex_q, self.required_dindex_k = (
            result.dindex_q,
            result.required_dindex_k,
        )

    def load_replayed(self) -> None:
        result = self.state.core_replay
        assert result is not None
        self.projections = result.sparse_projection_outputs
        self.index_q, self.index_k = result.index_projection_outputs
        self.required_kv = result.required_kv
        self.sparse_result = result.sparse_result
        self.sparse_output = result.sparse_result.output

    def launch_kv_cast(self) -> None:
        self.kv_work = self._cast_kv(
            *(tensor.payload for tensor in self.projections[1:])
        )

    def wait_kv_cast(self) -> None:
        self.required_kv = self.as_tuple(self._wait_cast_kv(self.kv_work))

    def launch_index_cast(self) -> None:
        if self.runtime.calc_meta.kl_loss_coeff != 0:
            self.index_k_work = self.runtime._launch_index_k_group_cast(
                self.index_k.payload
            )

    def wait_index_cast(self) -> None:
        self.required_index_k = (
            self.runtime._wait_group_cast(self.index_k_work)
            if self.index_k_work is not None
            else None
        )

    def restore_sparse(self) -> None:
        retained = self.state.core.sparse_result
        if isinstance(retained, RecomputeState):
            kwargs = dict(self.attention_kwargs)
            if not self.is_v1:
                kwargs["ignore_local_block"] = self.state.index_k_compress is not None
            self.sparse_result = self._sparse_forward(
                self.projections[0].payload,
                *self.required_kv,
                self.state.core.indexer_result,
                **kwargs,
            )
            retained.bind_recomputed_output(self.sparse_result.output)
        else:
            self.sparse_result = retained

    def restore_sparse_output(self) -> None:
        retained = self.state.core.sparse_result
        self.sparse_output = (
            retained.restore_recomputed_output()
            if isinstance(retained, RecomputeState)
            else retained.output
        )

    def prepare_normal(self) -> None:
        self.restore_sparse_projection()
        self.launch_kv_cast()
        self.restore_index_projection()
        if isinstance(self.state.core.sparse_result, RecomputeState):
            self.wait_kv_cast()
            self.launch_index_cast()
            self.restore_sparse()
            self.output_backward()
        else:
            # Hide the KV cast behind output backward when no sparse replay is needed.
            self.output_backward()
            self.wait_kv_cast()
            self.launch_index_cast()
            self.restore_sparse()
        self.restore_sparse_output()

    def output_backward(self) -> None:
        (self.core_dout,) = self.state.output_projection_node.backward((self.dout,))

    def sparse_backward(self) -> None:
        runtime, core, precision = self.runtime, self.state.core, self.precision
        q = self.projections[0].payload
        kwargs: dict[str, Any] = precision.adapt_sparse_bwd_kwargs(
            self.attention_kwargs.copy(), q=q, kv=self.required_kv[0]
        )
        if self.is_v1:
            kwargs["v"] = precision.dequant(self.required_kv[1])
        self.sparse_grads = runtime.backend.sparse_attention.sparse_backward(
            self.core_dout,
            precision.dequant(q),
            precision.dequant(self.required_kv[0]),
            self.sparse_output,
            core.indexer_result.index_map,
            core.indexer_result.backend_contexts,
            self.sparse_result.backend_contexts,
            runtime.calc_meta,
            runtime.config,
            **kwargs,
        )

    def compute_kl(self) -> None:
        self.required_dindex_k = None
        if self.required_index_k is None:
            self.dindex_q = torch.zeros_like(self.index_q.anchor)
            return
        runtime, core, precision = self.runtime, self.state.core, self.precision
        if self.is_v1:
            local_dindex_q, self.required_dindex_k = runtime.backend.kl.kl_backward(
                precision.dequant(self.projections[0].payload),
                precision.dequant(self.required_kv[0]),
                precision.dequant(self.index_q.payload),
                precision.dequant(self.required_index_k),
                core.indexer_result.index_map,
                core.indexer_result.backend_contexts,
                self.sparse_result.backend_contexts,
                runtime.calc_meta,
                runtime.config,
                **self.attention_kwargs,
            )
        else:
            # Compression replay builds its graph under enable_grad, including
            # when this stage runs inside prefetch's no_grad region. The
            # published gradient is for the raw index K.
            (
                local_dindex_q,
                self.required_dindex_k,
            ) = runtime._scheduled_index_kl_backward(
                precision,
                self.projections[0].payload,
                self.required_kv[0],
                self.index_q,
                self.required_index_k,
                core.indexer_result,
                self.sparse_result.backend_contexts,
                self.state.index_k_compress,
                compact_index_k=self.state.index_k_compact,
            )
        self.dindex_q = local_dindex_q.to(self.index_q.anchor.dtype)

    def launch_kv_reduce(self) -> None:
        args = tuple(
            item
            for grad, tensor in zip(
                self.sparse_grads[1:], self.projections[1:], strict=True
            )
            for item in (grad, tensor.anchor.dtype)
        )
        self.kv_reduce_work = self._reduce_kv(*args)

    def wait_kv_reduce(self) -> None:
        dtypes = tuple(tensor.anchor.dtype for tensor in self.projections[1:])
        self.dkv = self.as_tuple(
            self._wait_reduce_kv(self.kv_reduce_work, *(dtypes if self.is_v1 else ()))
        )

    def launch_index_reduce(self) -> None:
        if self.required_dindex_k is not None:
            self.index_dk_work = self.runtime._launch_index_k_group_reduce(
                self.required_dindex_k, self.index_k.anchor.dtype
            )

    def wait_index_reduce(self) -> None:
        self.dindex_k = (
            self.runtime._wait_group_reduce(self.index_dk_work)
            if self.index_dk_work is not None
            else torch.zeros_like(self.index_k.anchor)
        )

    def sparse_projection_backward(self) -> None:
        grads = (self.sparse_grads[0], *self.dkv)
        (self.dhidden,) = self.state.sparse_projection_node.backward(
            tuple(
                grad.to(tensor.anchor.dtype)
                for grad, tensor in zip(grads, self.projections, strict=True)
            )
        )

    def index_projection_backward(self) -> None:
        self.state.index_projection_node.backward(
            (self.dindex_q, self.dindex_k.to(self.index_k.anchor.dtype))
        )


class MsaAttnRuntime:
    """Own serial and scheduled MSA device execution for one CP plan."""

    _FORWARD_STEPS = (
        _ForwardSchedule.project_index,
        _ForwardSchedule.launch_index_cast,
        _ForwardSchedule.project_sparse,
        _ForwardSchedule.wait_index_cast,
        _ForwardSchedule.compact_index_k,
        _ForwardSchedule.launch_kv_cast,
        _ForwardSchedule.compute_indexer,
        _ForwardSchedule.wait_kv_cast,
        _ForwardSchedule.sparse_forward,
        _ForwardSchedule.project_output,
    )

    _NORMAL_BACKWARD_STEPS = (
        _BackwardSchedule.prepare_normal,
        _BackwardSchedule.sparse_backward,
        _BackwardSchedule.wait_index_cast,
        _BackwardSchedule.launch_kv_reduce,
        _BackwardSchedule.compute_kl,
        _BackwardSchedule.wait_kv_reduce,
        _BackwardSchedule.launch_index_reduce,
        _BackwardSchedule.sparse_projection_backward,
        _BackwardSchedule.wait_index_reduce,
        _BackwardSchedule.index_projection_backward,
    )

    # Selected without a prefetch ticket when a caller registered
    # ``register_core_recompute`` and invoked the replay before this backward, e.g.
    # Megatron's ``attn_residual`` recompute restoring the attention output before
    # the MLP backward. Under core-attention recompute, that replay already rebuilt
    # the projections, required KV and sparse forward (``_CoreReplayResult``), so
    # this order reuses them instead of the restore steps in ``prepare_normal``;
    # KL backward has not run yet.
    _REPLAYED_BACKWARD_STEPS = (
        _BackwardSchedule.load_replayed,
        _BackwardSchedule.launch_index_cast,
        _BackwardSchedule.output_backward,
        _BackwardSchedule.sparse_backward,
        _BackwardSchedule.wait_index_cast,
        _BackwardSchedule.launch_kv_reduce,
        _BackwardSchedule.compute_kl,
        _BackwardSchedule.wait_kv_reduce,
        _BackwardSchedule.launch_index_reduce,
        _BackwardSchedule.sparse_projection_backward,
        _BackwardSchedule.wait_index_reduce,
        _BackwardSchedule.index_projection_backward,
    )

    _PREFETCHED_BACKWARD_STEPS = (
        _BackwardSchedule.load_prefetched,
        _BackwardSchedule.launch_index_reduce,
        _BackwardSchedule.output_backward,
        _BackwardSchedule.sparse_backward,
        _BackwardSchedule.wait_index_reduce,
        _BackwardSchedule.launch_kv_reduce,
        _BackwardSchedule.index_projection_backward,
        _BackwardSchedule.wait_kv_reduce,
        _BackwardSchedule.sparse_projection_backward,
    )

    def __init__(
        self,
        comm_meta: MsaCommMeta,
        calc_meta: MsaCalcMeta,
        cp_group: dist.ProcessGroup,
        config: MsaConfig,
        backend_state: MsaBackendState,
    ) -> None:
        if cp_group.size() != comm_meta.cp_size:
            raise ValueError("MSA runtime CP group size does not match comm metadata")
        self.comm_meta = comm_meta
        self.calc_meta = calc_meta
        self.backend_state = backend_state
        self.cp_group = cp_group
        self.config = config
        self.backend = get_msa_backend(calc_meta.kernel_backend)
        self.index_k_collective_arg: MsaGroupCollectiveArg | None = (
            init_msa_index_k_group_collective_arg(
                comm_meta,
                calc_meta,
                runtime_slot=_MSA_RUNTIME_SLOT,
            )
        )
        self.kv_collective_arg: MsaGroupCollectiveArg | None = (
            init_msa_kv_group_collective_arg(
                comm_meta,
                calc_meta,
                self.index_k_collective_arg,
                runtime_slot=_MSA_RUNTIME_SLOT,
            )
        )

    # Public entry points.

    def calc_msa_v2(
        self,
        q: torch.Tensor,
        shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> torch.Tensor:
        """Run the serial shared-KV (MSA v2) autograd path."""

        if self.backend.input_type is not MsaV2Inputs:
            raise RuntimeError(
                f"this key's backend consumes {self.backend.input_type.__name__}; "
                "pass that variant to calc_msa"
            )
        self._validate_inputs(q, shared_kv, index_q, index_k)
        return _MsaAutogradFunction.apply(
            q,
            shared_kv,
            index_q,
            index_k,
            self,
        )

    def calc_msa_v1(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> torch.Tensor:
        """Run the serial separate-value (MSA v1) autograd path."""

        if self.backend.input_type is not MsaV1Inputs:
            raise RuntimeError(
                f"this key's backend consumes {self.backend.input_type.__name__}; "
                "pass that variant to calc_msa"
            )
        self.backend.validate_inputs(
            q,
            k,
            v,
            index_q,
            index_k,
            self.comm_meta.local_q_tokens,
        )
        return _MsaV1AutogradFunction.apply(
            q,
            k,
            v,
            index_q,
            index_k,
            self,
        )

    def calc_msa_v2_scheduled(
        self,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV2ScheduleOps,
    ) -> torch.Tensor:
        """Run projections and MSA with the multi-stream schedule."""

        if self.backend.input_type is not MsaV2Inputs:
            raise RuntimeError(
                "the scheduled path only supports shared-KV (MsaV2Inputs) backends"
            )
        if not torch.is_grad_enabled():
            output, state = self._scheduled_forward(
                hidden_states,
                schedule_ops,
            )
            state.release()
            return output

        return _MsaScheduledAutogradFunction.apply(
            hidden_states,
            schedule_ops,
            self,
        )

    def calc_msa_v1_scheduled(
        self,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV1ScheduleOps,
    ) -> torch.Tensor:
        """Run separate-K/V projections and MSA with an ordered schedule."""

        if self.backend.input_type is not MsaV1Inputs:
            raise RuntimeError(
                "the MSA v1 schedule requires a separate-value (MsaV1Inputs) backend"
            )
        if not torch.is_grad_enabled():
            output, state = self._scheduled_forward(hidden_states, schedule_ops)
            state.release()
            return output

        return _MsaV1ScheduledAutogradFunction.apply(
            hidden_states,
            schedule_ops,
            self,
        )

    # Serial execution.

    def forward(
        self,
        q: torch.Tensor,
        shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> _ForwardState:
        required_index_k = self._fetch_required_k(index_k, self.index_k_collective_arg)
        indexer_result = self._launch_indexer_fwd_kernel_v2(
            DEFAULT_MSA_PRECISION_ADAPTER,
            index_q,
            required_index_k,
            compact_index_k=False,
            ignore_local_block=False,
        )

        required_shared_kv = self._fetch_required_k(
            shared_kv,
            self.kv_collective_arg,
        )
        sparse_result = self._launch_sparse_attn_fwd_kernel(
            q,
            required_shared_kv,
            indexer_result,
            ignore_local_block=False,
        )
        return _ForwardState(
            indexer_result=indexer_result,
            sparse_result=sparse_result,
        )

    def backward(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        output: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
    ) -> _BackwardResult:
        required_shared_kv = self._fetch_required_k(
            shared_kv,
            self.kv_collective_arg,
        )

        if self.calc_meta.kl_loss_coeff != 0:
            required_index_k = self._fetch_required_k(
                index_k,
                self.index_k_collective_arg,
            )
            local_dindex_q, required_dindex_k = self._launch_kl_bwd_kernel(
                DEFAULT_MSA_PRECISION_ADAPTER,
                q,
                required_shared_kv,
                index_q,
                required_index_k,
                index_map,
                indexer_backend_contexts,
                sparse_backend_contexts,
                compact_index_k=False,
                ignore_local_block=False,
            )
            dindex_q = local_dindex_q.to(index_q.dtype)
            dindex_k = self._reduce_required_dk(
                required_dindex_k,
                index_k.dtype,
                self.index_k_collective_arg,
            )
        else:
            # A zero KL coefficient disables the entire index-gradient branch,
            # including its required-K group-cast and group-reduce.
            dindex_q = torch.zeros_like(index_q)
            dindex_k = torch.zeros_like(index_k)

        dq, required_dshared_kv = self._launch_sparse_attn_bwd_kernel(
            dout,
            q,
            required_shared_kv,
            output,
            index_map,
            indexer_backend_contexts,
            sparse_backend_contexts,
            DEFAULT_MSA_PRECISION_ADAPTER,
        )
        dshared_kv = self._reduce_required_dk(
            required_dshared_kv,
            shared_kv.dtype,
            self.kv_collective_arg,
        )

        return _BackwardResult(
            dq=dq.to(q.dtype),
            dshared_kv=dshared_kv,
            dindex_q=dindex_q,
            dindex_k=dindex_k,
        )

    # Serial MSA v1 execution.

    def forward_v1(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> _ForwardState:
        required_index_k = self._fetch_required_k(
            index_k,
            self.index_k_collective_arg,
        )
        indexer_result = self._launch_indexer_fwd_kernel_v1(
            DEFAULT_MSA_PRECISION_ADAPTER,
            index_q,
            required_index_k,
        )
        packed_kv_work = self._launch_packed_kv_group_cast(k, v)
        attention_metadata = self.backend.sparse_attention.prepare_attention(
            indexer_result,
            self.calc_meta,
            total_k=self.comm_meta.calc_kv_tokens,
            qhead_per_kv=q.shape[1] // k.shape[1],
        )
        required_k, required_v = self._wait_packed_kv_group_cast(packed_kv_work)
        sparse_result = self.backend.sparse_attention.sparse_forward(
            q,
            required_k,
            indexer_result,
            self.calc_meta,
            self.config,
            v=required_v,
            attention_metadata=attention_metadata,
        )
        return _ForwardState(
            indexer_result=indexer_result,
            sparse_result=sparse_result,
            attention_metadata=attention_metadata,
        )

    def backward_v1(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        output: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        attention_metadata: object,
    ) -> _V1BackwardResult:
        required_k, required_v = self._wait_packed_kv_group_cast(
            self._launch_packed_kv_group_cast(k, v)
        )

        if self.calc_meta.kl_loss_coeff != 0:
            required_index_k = self._fetch_required_k(
                index_k,
                self.index_k_collective_arg,
            )
            local_dindex_q, required_dindex_k = self.backend.kl.kl_backward(
                q,
                required_k,
                index_q,
                required_index_k,
                index_map,
                indexer_backend_contexts,
                sparse_backend_contexts,
                self.calc_meta,
                self.config,
                attention_metadata=attention_metadata,
            )
            dindex_q = local_dindex_q.to(index_q.dtype)
            dindex_k = self._reduce_required_dk(
                required_dindex_k,
                index_k.dtype,
                self.index_k_collective_arg,
            )
        else:
            # A zero KL coefficient disables the entire index-gradient branch,
            # including its required-K group-cast and group-reduce.
            dindex_q = torch.zeros_like(index_q)
            dindex_k = torch.zeros_like(index_k)

        dq, required_dk, required_dv = self.backend.sparse_attention.sparse_backward(
            dout,
            q,
            required_k,
            output,
            index_map,
            indexer_backend_contexts,
            sparse_backend_contexts,
            self.calc_meta,
            self.config,
            v=required_v,
            attention_metadata=attention_metadata,
        )
        dk, dv = self._wait_packed_kv_group_reduce(
            self._launch_packed_kv_group_reduce(
                required_dk,
                k.dtype,
                required_dv,
                v.dtype,
            ),
            k.dtype,
            v.dtype,
        )
        return _V1BackwardResult(
            dq=dq.to(q.dtype),
            dk=dk,
            dv=dv,
            dindex_q=dindex_q,
            dindex_k=dindex_k,
        )

    # Scheduled execution with communication overlap.

    def _validate_compression_layout(self, schedule_ops: MsaV2ScheduleOps) -> None:
        if schedule_ops.index_k_compress is None:
            return
        group_size = get_msa_backend_property(
            self.calc_meta.kernel_backend
        ).SPARSE_BLOCK_SIZE
        if self.calc_meta.required_k_compression_alignment % group_size:
            raise ValueError(
                "required-K starts split an index-K compression block; "
                "align compression starts to document-relative block boundaries"
            )

    def _compress_index_k(
        self,
        required_index_k: torch.Tensor,
        compress: Callable,
        precision_adapter: MsaPrecisionAdapter,
        index_q_payload: torch.Tensor,
        *,
        compact_index_k: bool = True,
    ) -> tuple[torch.Tensor, ScheduleNode]:
        """Compress the gathered raw index K, then create its deferred QAT payload.

        Runs under the caller's grad mode: the forward calls it under
        ``no_grad`` for the indexer, the KL backward under ``enable_grad`` and
        replays the returned node's backward with the STE gradient of the
        payload, reaching the raw K and any model-owned callback parameters.
        The callback may return an FP32 anchor to preserve KL gradient precision;
        QAT still consumes values in the gathered raw K dtype.
        """
        context = self.calc_meta.index_k_layout.compression
        if context is None:
            raise ValueError("index-K compression requires a solver-owned context")
        expected_rows = (
            context.total_rows if compact_index_k else required_index_k.shape[0]
        )

        def run(keys: torch.Tensor) -> torch.Tensor:
            return compress(keys, context)

        compress_node = ScheduleNode(
            run,
            input_requires_grad=(True,),
            output_operands=(None,),
        )
        compressed = compress_node.forward(required_index_k).payload
        if compressed.shape[0] != expected_rows:
            raise ValueError(
                f"index-K compression produced {compressed.shape[0]} rows, "
                f"expected {expected_rows}"
            )
        if compressed.shape[1:] != required_index_k.shape[1:]:
            raise ValueError("index-K compression must preserve the index K row shape")
        payload = precision_adapter.quant(
            compressed.detach().to(required_index_k.dtype), "index_k"
        ).payload
        if payload.dtype != index_q_payload.dtype:
            raise TypeError(
                "deferred index-K QAT payload must match the index Q payload dtype, "
                f"got {payload.dtype} and {index_q_payload.dtype}"
            )
        # The kernels read the payload as contiguous K rows.
        if not payload.is_contiguous():
            raise ValueError("index-K compression must return contiguous storage")
        return payload, compress_node

    def _scheduled_forward(
        self,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV1ScheduleOps | MsaV2ScheduleOps,
    ) -> tuple[torch.Tensor, _ScheduledState]:
        """Execute the shared forward order and retain its ordinary-autograd nodes."""
        if isinstance(schedule_ops, MsaV2ScheduleOps):
            self._validate_compression_layout(schedule_ops)
        schedule = _ForwardSchedule(self, hidden_states, schedule_ops)
        for step in self._FORWARD_STEPS:
            step(schedule)
        return schedule.result()

    @torch.no_grad()
    def _recompute_scheduled_core(self, state: _ScheduledState) -> torch.Tensor:
        """Return core O, restoring discarded O without advancing KL backward."""
        ticket = state.ticket
        if ticket is not None and ticket.kl_result is not None:
            return ticket.kl_result.sparse_result.output
        retained = state.core.sparse_result
        if not isinstance(retained, RecomputeState):
            return retained.output
        if state.core_replay is None:
            schedule = _BackwardSchedule(self, state)
            if ticket is not None and ticket.recompute_result is not None:
                schedule.load_recompute(ticket.recompute_result)
            else:
                schedule.restore_sparse_projection()
                schedule.launch_kv_cast()
                schedule.restore_index_projection()
            schedule.wait_kv_cast()
            schedule.restore_sparse()
            state.core_replay = _CoreReplayResult(
                sparse_projection_outputs=schedule.projections,
                index_projection_outputs=(schedule.index_q, schedule.index_k),
                required_kv=schedule.required_kv,
                sparse_result=schedule.sparse_result,
            )
        return state.core_replay.sparse_result.output

    def _register_backward_handle(
        self,
        state: _ScheduledState,
        callback: Callable[[MsaBackwardHandle], None] | None,
    ) -> MsaBackwardHandle | None:
        """Bind this forward's prefetch stages and hand them to the scheduler."""
        if callback is None:
            return None

        # A ticket selects the prefetched backward order and holds stage results.
        # The scheduler must run recompute, then KL backward, before autograd backward.
        state.ticket = _PrefetchTicket()
        handle = MsaBackwardHandle(
            prefetch_stage_recompute=lambda: self.prefetch_stage_recompute(state),
            prefetch_stage_kl_backward=lambda: self.prefetch_stage_kl_backward(state),
        )
        # Registration exposes the stages without running them; ctx retains the
        # handle so backward can release its closures when the state is consumed.
        callback(handle)
        return handle

    @torch.no_grad()
    def prefetch_stage_recompute(self, state: _ScheduledState) -> None:
        """Recompute locally and launch casts without joining the compute stream."""
        ticket = state.ticket
        assert ticket is not None
        schedule = _BackwardSchedule(self, state)
        if state.core_replay is not None:
            # Output replay already restored the projections and required KV.
            schedule.load_replayed()
        else:
            schedule.restore_sparse_projection()
            schedule.restore_index_projection()
            schedule.launch_kv_cast()
        schedule.launch_index_cast()
        ticket.recompute_result = _PrefetchRecomputeResult(
            sparse_projection_outputs=schedule.projections,
            index_projection_outputs=(schedule.index_q, schedule.index_k),
            kv_work=schedule.kv_work,
            index_k_work=schedule.index_k_work,
        )

    @torch.no_grad()
    def prefetch_stage_kl_backward(self, state: _ScheduledState) -> None:
        """Wait for casts, restore sparse attention, and compute KL gradients.

        Index-K compression, when enabled, is replayed with grad inside
        ``compute_kl``. The published ``required_dindex_k`` is the raw-K gradient.
        """
        ticket = state.ticket
        assert ticket is not None and ticket.recompute_result is not None
        schedule = _BackwardSchedule(self, state)
        schedule.load_recompute(ticket.recompute_result)
        if state.core_replay is not None:
            schedule.load_replayed()
        else:
            schedule.wait_kv_cast()
            schedule.restore_sparse()
            schedule.restore_sparse_output()
        schedule.wait_index_cast()
        schedule.compute_kl()
        ticket.kl_result = _PrefetchKlResult(
            required_kv=schedule.required_kv,
            sparse_result=schedule.sparse_result,
            dindex_q=schedule.dindex_q,
            required_dindex_k=schedule.required_dindex_k,
        )

    def _scheduled_backward(
        self,
        dout: torch.Tensor,
        state: _ScheduledState,
    ) -> torch.Tensor | None:
        """Execute one explicit operation order for either MSA input variant."""
        schedule = _BackwardSchedule(self, state, dout)
        steps = (
            self._PREFETCHED_BACKWARD_STEPS
            if state.ticket is not None
            else (
                self._REPLAYED_BACKWARD_STEPS
                if state.core_replay is not None
                else self._NORMAL_BACKWARD_STEPS
            )
        )
        for step in steps:
            step(schedule)
        return schedule.dhidden

    def _scheduled_index_kl_backward(
        self,
        precision_adapter: MsaPrecisionAdapter,
        q: torch.Tensor,
        required_shared_kv: torch.Tensor,
        index_q: MsaPrecisionTensor,
        required_index_k: torch.Tensor,
        indexer_result: IndexerResult,
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        index_k_compress: Callable | None,
        *,
        compact_index_k: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """KL backward for the index branch, including compression replay.

        Compression is rebuilt with autograd so the kernels see the same
        deferred QAT payload as the forward indexer; its node then turns the
        payload gradient into the raw-K and callback-parameter gradients.
        """
        compress_node = None
        compact_index_k = index_k_compress is not None and compact_index_k
        if index_k_compress is not None:
            with torch.enable_grad():
                required_index_k, compress_node = self._compress_index_k(
                    required_index_k,
                    index_k_compress,
                    precision_adapter,
                    index_q.payload,
                    compact_index_k=compact_index_k,
                )
        local_dindex_q, required_dindex_k = self._launch_kl_bwd_kernel(
            precision_adapter,
            q,
            required_shared_kv,
            index_q.payload,
            required_index_k,
            indexer_result.index_map,
            indexer_result.backend_contexts,
            sparse_backend_contexts,
            compact_index_k=compact_index_k,
            ignore_local_block=index_k_compress is not None,
        )
        if compress_node is None:
            return local_dindex_q, required_dindex_k
        (required_dindex_k,) = compress_node.backward((required_dindex_k,))
        # Otherwise the caller would treat the missing gradient as "no KL".
        if required_dindex_k is None:
            raise RuntimeError("index-K compression must be differentiable in K")
        return local_dindex_q, required_dindex_k

    # Input validation.

    def _validate_inputs(
        self,
        q: torch.Tensor,
        shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        *,
        deferred_index_k_quant: bool = False,
    ) -> None:
        self.backend.validate_inputs(
            q,
            shared_kv,
            index_q,
            index_k,
            self.comm_meta.local_q_tokens,
            deferred_index_k_quant=deferred_index_k_quant,
        )

    # Required-K communication.

    def _fetch_required_k(
        self,
        local_k: torch.Tensor,
        collective_arg: MsaGroupCollectiveArg | None,
    ) -> torch.Tensor:
        """Materialize the unique local+remote K layout required by this rank."""

        return group_cast_required_k(
            local_k,
            self.comm_meta,
            collective_arg,
            self.cp_group,
        )

    def _launch_index_k_group_cast(
        self,
        index_k: torch.Tensor,
    ) -> MsaGroupCastWork:
        return launch_group_cast_required_k(
            index_k,
            self.comm_meta,
            self.index_k_collective_arg,
            self.cp_group,
        )

    def _launch_kv_group_cast(
        self,
        tensor: torch.Tensor,
    ) -> MsaGroupCastWork:
        return launch_group_cast_required_k(
            tensor,
            self.comm_meta,
            self.kv_collective_arg,
            self.cp_group,
        )

    @torch.no_grad()
    def _launch_packed_kv_group_cast(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> MsaGroupCastWork | tuple[torch.Tensor, torch.Tensor]:
        if self.comm_meta.cp_size == 1:
            return k, v
        if self.kv_collective_arg is None:
            raise RuntimeError("distributed MSA v1 requires packed K/V metadata")
        return launch_group_cast_required_k(
            torch.cat((k, v), dim=0),
            self.comm_meta,
            self.kv_collective_arg,
            self.cp_group,
            packed_times=2,
        )

    def _wait_packed_kv_group_cast(
        self,
        work: MsaGroupCastWork | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(work, tuple):
            return work
        packed_kv = wait_group_cast_required_k(work)
        split = self.comm_meta.calc_kv_tokens
        return packed_kv[:split], packed_kv[split:]

    @staticmethod
    def _wait_group_cast(work: MsaGroupCastWork) -> torch.Tensor:
        return wait_group_cast_required_k(work)

    def _reduce_required_dk(
        self,
        required_dk: torch.Tensor,
        input_dtype: torch.dtype,
        collective_arg: MsaGroupCollectiveArg | None,
        *,
        async_op: bool = False,
    ) -> torch.Tensor | MsaGroupReduceWork:
        """Launch or complete a required-K gradient reduction."""

        reduce_dtype = (
            torch.float32 if self.calc_meta.high_precision_reduce else input_dtype
        )
        work = launch_group_reduce_required_dk(
            required_dk.to(reduce_dtype),
            self.comm_meta,
            collective_arg,
            self.cp_group,
        )
        if async_op:
            return work
        reduced_dk = wait_group_reduce_required_dk(work)
        return reduced_dk.to(input_dtype)

    def _launch_index_k_group_reduce(
        self,
        required_dindex_k: torch.Tensor,
        input_dtype: torch.dtype,
    ) -> MsaGroupReduceWork:
        return self._reduce_required_dk(
            required_dindex_k,
            input_dtype,
            self.index_k_collective_arg,
            async_op=True,
        )

    def _launch_kv_group_reduce(
        self,
        required_grad: torch.Tensor,
        input_dtype: torch.dtype,
    ) -> MsaGroupReduceWork:
        return self._reduce_required_dk(
            required_grad,
            input_dtype,
            self.kv_collective_arg,
            async_op=True,
        )

    @torch.no_grad()
    def _launch_packed_kv_group_reduce(
        self,
        required_dk: torch.Tensor,
        k_dtype: torch.dtype,
        required_dv: torch.Tensor,
        v_dtype: torch.dtype,
    ) -> MsaGroupReduceWork | tuple[torch.Tensor, torch.Tensor]:
        if self.comm_meta.cp_size == 1:
            return required_dk.to(k_dtype), required_dv.to(v_dtype)
        if self.kv_collective_arg is None:
            raise RuntimeError("distributed MSA v1 requires packed dK/dV metadata")
        reduce_dtype = (
            torch.float32
            if self.calc_meta.high_precision_reduce
            else torch.promote_types(k_dtype, v_dtype)
        )
        return launch_group_reduce_required_dk(
            torch.cat(
                (required_dk.to(reduce_dtype), required_dv.to(reduce_dtype)),
                dim=0,
            ),
            self.comm_meta,
            self.kv_collective_arg,
            self.cp_group,
            packed_times=2,
        )

    def _wait_packed_kv_group_reduce(
        self,
        work: MsaGroupReduceWork | tuple[torch.Tensor, torch.Tensor],
        k_dtype: torch.dtype,
        v_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(work, tuple):
            return work
        packed_dkv = wait_group_reduce_required_dk(work)
        split = self.comm_meta.local_q_tokens
        return packed_dkv[:split].to(k_dtype), packed_dkv[split:].to(v_dtype)

    @staticmethod
    def _wait_group_reduce(work: MsaGroupReduceWork) -> torch.Tensor:
        return wait_group_reduce_required_dk(work)

    # Backend kernel dispatch.

    def _launch_indexer_fwd_kernel_v1(
        self,
        precision_adapter: MsaPrecisionAdapter,
        index_q: torch.Tensor,
        required_index_k: torch.Tensor,
    ) -> IndexerResult:
        return self.backend.indexer.indexer_forward(
            precision_adapter.dequant(index_q),
            precision_adapter.dequant(required_index_k),
            self.calc_meta,
            self.config,
            backend_state=self.backend_state,
        )

    def _launch_indexer_fwd_kernel_v2(
        self,
        precision_adapter: MsaPrecisionAdapter,
        index_q: torch.Tensor,
        required_index_k: torch.Tensor,
        *,
        compact_index_k: bool,
        ignore_local_block: bool,
    ) -> IndexerResult:
        return self.backend.indexer.indexer_forward(
            precision_adapter.dequant(index_q),
            precision_adapter.dequant(required_index_k),
            self.calc_meta,
            self.config,
            backend_state=self.backend_state,
            compact_index_k=compact_index_k,
            ignore_local_block=ignore_local_block,
        )

    def _launch_sparse_attn_fwd_kernel(
        self,
        q: torch.Tensor,
        required_shared_kv: torch.Tensor,
        indexer_result: IndexerResult,
        *,
        ignore_local_block: bool,
    ) -> SparseForwardResult:
        return self.backend.sparse_attention.sparse_forward(
            q,
            required_shared_kv,
            indexer_result,
            self.calc_meta,
            self.config,
            ignore_local_block=ignore_local_block,
        )

    def _launch_sparse_attn_fwd_kernel_v1(
        self,
        q: torch.Tensor,
        required_k: torch.Tensor,
        required_v: torch.Tensor,
        indexer_result: IndexerResult,
        attention_metadata: object,
    ) -> SparseForwardResult:
        return self.backend.sparse_attention.sparse_forward(
            q,
            required_k,
            indexer_result,
            self.calc_meta,
            self.config,
            v=required_v,
            attention_metadata=attention_metadata,
        )

    def _launch_sparse_attn_bwd_kernel(
        self,
        dout: torch.Tensor,
        q: torch.Tensor,
        required_shared_kv: torch.Tensor,
        output: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        precision_adapter: MsaPrecisionAdapter,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        adapted = precision_adapter.adapt_sparse_bwd_kwargs(
            {}, q=q, kv=required_shared_kv
        )
        mode = adapted.get("sparse_attn_p_mode", "")
        q_fp8 = adapted.get("q_fp8")
        kv_fp8 = adapted.get("kv_fp8")
        if not isinstance(mode, str):
            raise TypeError("sparse_attn_p_mode must be a str")
        if q_fp8 is not None and not isinstance(q_fp8, torch.Tensor):
            raise TypeError("q_fp8 must be a tensor")
        if kv_fp8 is not None and not isinstance(kv_fp8, torch.Tensor):
            raise TypeError("kv_fp8 must be a tensor")
        return self.backend.sparse_attention.sparse_backward(
            dout,
            precision_adapter.dequant(q),
            precision_adapter.dequant(required_shared_kv),
            output,
            index_map,
            indexer_backend_contexts,
            sparse_backend_contexts,
            self.calc_meta,
            self.config,
            sparse_attn_p_mode=mode,
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
        )

    def _launch_kl_bwd_kernel(
        self,
        precision_adapter: MsaPrecisionAdapter,
        q: torch.Tensor,
        required_shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        required_index_k: torch.Tensor,
        index_map: torch.Tensor,
        indexer_backend_contexts: tuple[torch.Tensor, ...],
        sparse_backend_contexts: tuple[torch.Tensor, ...],
        *,
        compact_index_k: bool,
        ignore_local_block: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.backend.kl.kl_backward(
            precision_adapter.dequant(q),
            precision_adapter.dequant(required_shared_kv),
            precision_adapter.dequant(index_q),
            precision_adapter.dequant(required_index_k),
            index_map,
            indexer_backend_contexts,
            sparse_backend_contexts,
            self.calc_meta,
            self.config,
            compact_index_k=compact_index_k,
            ignore_local_block=ignore_local_block,
        )


# Autograd bridges.


class _MsaAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        shared_kv,
        index_q,
        index_k,
        msa_attn_runtime,
    ):
        result = msa_attn_runtime.forward(
            q,
            shared_kv,
            index_q,
            index_k,
        )
        output = result.sparse_result.output
        indexer_context_count = len(result.indexer_result.backend_contexts)
        sparse_context_count = len(result.sparse_result.backend_contexts)
        ctx.save_for_backward(
            q,
            shared_kv,
            index_q,
            index_k,
            output,
            result.indexer_result.index_map,
            *result.indexer_result.backend_contexts,
            *result.sparse_result.backend_contexts,
        )
        ctx.msa_attn_runtime = msa_attn_runtime
        ctx.indexer_context_count = indexer_context_count
        ctx.sparse_context_count = sparse_context_count
        ctx.set_materialize_grads(False)
        return output

    @staticmethod
    def backward(ctx, dout):
        tensors = ctx.saved_tensors
        q, shared_kv, index_q, index_k, output, index_map = tensors[:6]
        indexer_end = 6 + ctx.indexer_context_count
        sparse_end = indexer_end + ctx.sparse_context_count
        indexer_backend_contexts = tuple(tensors[6:indexer_end])
        msa_attn_runtime = ctx.msa_attn_runtime
        ctx.msa_attn_runtime = None
        result = msa_attn_runtime.backward(
            dout,
            q,
            shared_kv,
            index_q,
            index_k,
            output,
            index_map,
            indexer_backend_contexts,
            tuple(tensors[indexer_end:sparse_end]),
        )
        gradients = (
            result.dq,
            result.dshared_kv,
            result.dindex_q,
            result.dindex_k,
        )
        return (*gradients, None)


class _MsaV1AutogradFunction(torch.autograd.Function):
    """Serial bridge for the separate-value MSA v1 backend.

    Forward keeps only the
    kernel context tensors and re-communicates required K/V in backward.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        index_q,
        index_k,
        msa_attn_runtime,
    ):
        result = msa_attn_runtime.forward_v1(
            q,
            k,
            v,
            index_q,
            index_k,
        )
        output = result.sparse_result.output
        ctx.save_for_backward(
            q,
            k,
            v,
            index_q,
            index_k,
            output,
            result.indexer_result.index_map,
            *result.indexer_result.backend_contexts,
            *result.sparse_result.backend_contexts,
        )
        ctx.msa_attn_runtime = msa_attn_runtime
        ctx.attention_metadata = result.attention_metadata
        ctx.indexer_context_count = len(result.indexer_result.backend_contexts)
        ctx.sparse_context_count = len(result.sparse_result.backend_contexts)
        ctx.set_materialize_grads(False)
        return output

    @staticmethod
    def backward(ctx, dout):
        tensors = ctx.saved_tensors
        q, k, v, index_q, index_k, output, index_map = tensors[:7]
        indexer_end = 7 + ctx.indexer_context_count
        sparse_end = indexer_end + ctx.sparse_context_count
        msa_attn_runtime = ctx.msa_attn_runtime
        ctx.msa_attn_runtime = None
        attention_metadata = ctx.attention_metadata
        ctx.attention_metadata = None
        result = msa_attn_runtime.backward_v1(
            dout,
            q,
            k,
            v,
            index_q,
            index_k,
            output,
            index_map,
            tuple(tensors[7:indexer_end]),
            tuple(tensors[indexer_end:sparse_end]),
            attention_metadata,
        )
        return (
            result.dq,
            result.dk,
            result.dv,
            result.dindex_q,
            result.dindex_k,
            None,
        )


class _MsaV1ScheduledAutogradFunction(torch.autograd.Function):
    """Own the MSA v1 scheduled forward and explicitly drive its backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states,
        schedule_ops,
        msa_attn_runtime,
    ):
        with torch.enable_grad():
            output, state = msa_attn_runtime._scheduled_forward(
                hidden_states,
                schedule_ops,
            )
        ctx.state = state
        ctx.msa_attn_runtime = msa_attn_runtime
        ctx.backward_handle = msa_attn_runtime._register_backward_handle(
            state, schedule_ops.backward_handle_callback
        )
        ctx.set_materialize_grads(False)
        return output.detach()

    @staticmethod
    def backward(ctx, dout):
        state: _ScheduledState = ctx.state
        msa_attn_runtime: MsaAttnRuntime = ctx.msa_attn_runtime

        try:
            dhidden = msa_attn_runtime._scheduled_backward(
                dout,
                state,
            )
            return dhidden, None, None
        finally:
            state.release()
            if ctx.backward_handle is not None:
                ctx.backward_handle._release()
                ctx.backward_handle = None
            ctx.state = None
            ctx.msa_attn_runtime = None


class _MsaScheduledAutogradFunction(torch.autograd.Function):
    """Own the scheduled forward and explicitly drive its backward schedule."""

    @staticmethod
    def forward(
        ctx,
        hidden_states,
        schedule_ops,
        msa_attn_runtime,
    ):
        # torch.autograd.Function.forward normally runs with grad disabled.
        # These callback subgraphs are intentionally ordinary autograd graphs
        # retained by ScheduleNode and driven in _scheduled_backward.
        with torch.enable_grad():
            output, state = msa_attn_runtime._scheduled_forward(
                hidden_states,
                schedule_ops,
            )
        ctx.state = state
        ctx.msa_attn_runtime = msa_attn_runtime
        ctx.backward_handle = msa_attn_runtime._register_backward_handle(
            state, schedule_ops.backward_handle_callback
        )
        ctx.set_materialize_grads(False)
        # The original output-linear graph lives only in state.output_projection_node;
        # this detached tensor becomes the custom Function's public output.
        return output.detach()

    @staticmethod
    def backward(ctx, dout):
        state: _ScheduledState = ctx.state
        msa_attn_runtime: MsaAttnRuntime = ctx.msa_attn_runtime

        try:
            dhidden = msa_attn_runtime._scheduled_backward(
                dout,
                state,
            )
            return dhidden, None, None
        finally:
            state.release()
            if ctx.backward_handle is not None:
                ctx.backward_handle._release()
                ctx.backward_handle = None
            ctx.state = None
            ctx.msa_attn_runtime = None


# Cached runtime façade.


class _MsaRuntimeMgr:
    """Cached key/dispatch façade delegating calculation to MsaAttnRuntime."""

    def __init__(
        self,
        key: MsaRuntimeKey,
        dispatch_meta_q: DispatchMeta,
        dispatch_meta_k: DispatchMeta,
        attn_solver: MsaAttnSolver,
        msa_attn_runtime: MsaAttnRuntime,
    ) -> None:
        self.key = key
        self.dispatch_meta_q = dispatch_meta_q
        self.dispatch_meta_k = dispatch_meta_k
        self.attn_solver = attn_solver
        self.msa_attn_runtime = msa_attn_runtime

    def dispatch_qo(self, x_global: torch.Tensor) -> torch.Tensor:
        if x_global.shape[0] != self.key.cu_seqlens[-1]:
            raise ValueError("global tensor token count does not match the MSA key")
        if self.key.cp_size == 1:
            return x_global
        return dispatch_func(x_global, self.key.cp_group, self.dispatch_meta_q)

    def undispatch_qo(self, x_local: torch.Tensor) -> torch.Tensor:
        if x_local.shape[0] != self.dispatch_meta_q.shard_seqlen:
            raise ValueError("local tensor token count does not match the MSA key")
        if self.key.cp_size == 1:
            return x_local
        return undispatch_func(x_local, self.dispatch_meta_q, self.key.cp_group)

    def get_position_ids(self) -> torch.Tensor:
        return self.msa_attn_runtime.calc_meta.position_ids

    def calc_msa_v2(
        self,
        q: torch.Tensor,
        shared_kv: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> torch.Tensor:
        return self.msa_attn_runtime.calc_msa_v2(q, shared_kv, index_q, index_k)

    def calc_msa_v1(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
    ) -> torch.Tensor:
        return self.msa_attn_runtime.calc_msa_v1(q, k, v, index_q, index_k)

    def calc_msa_v2_scheduled(
        self,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV2ScheduleOps,
    ) -> torch.Tensor:
        return self.msa_attn_runtime.calc_msa_v2_scheduled(
            hidden_states,
            schedule_ops,
        )

    def calc_msa_v1_scheduled(
        self,
        hidden_states: torch.Tensor,
        schedule_ops: MsaV1ScheduleOps,
    ) -> torch.Tensor:
        return self.msa_attn_runtime.calc_msa_v1_scheduled(
            hidden_states,
            schedule_ops,
        )


# Runtime cache.


def _cache_size() -> int:
    value = int(os.environ.get("MAGI_MSA_RUNTIME_CACHE_SIZE", "16"))
    if value <= 0:
        raise ValueError("MAGI_MSA_RUNTIME_CACHE_SIZE must be positive")
    return value


def _get_cp_group_key(
    cp_group: dist.ProcessGroup,
) -> tuple[int, ...]:
    return tuple(sorted(dist.get_process_group_ranks(cp_group)))


class _MsaRuntimeCacheManager:
    def __init__(self) -> None:
        self._caches: dict[
            tuple[int, ...],
            OrderedDict[MsaRuntimeKey, _MsaRuntimeMgr],
        ] = {}

    def get(self, key: MsaRuntimeKey) -> _MsaRuntimeMgr | None:
        cache = self._cache(key.cp_group)
        runtime_mgr = cache.get(key)
        if runtime_mgr is not None:
            cache.move_to_end(key)
        return runtime_mgr

    def insert(self, key: MsaRuntimeKey, runtime_mgr: _MsaRuntimeMgr) -> None:
        cache = self._cache(key.cp_group)
        cache[key] = runtime_mgr
        cache.move_to_end(key)
        while len(cache) > _cache_size():
            cache.popitem(last=False)

    def clear(self, cp_group: dist.ProcessGroup | None = None) -> None:
        if cp_group is None:
            self._caches.clear()
        else:
            self._caches.pop(_get_cp_group_key(cp_group), None)

    def _cache(
        self,
        cp_group: dist.ProcessGroup,
    ) -> OrderedDict[MsaRuntimeKey, _MsaRuntimeMgr]:
        group_key = _get_cp_group_key(cp_group)
        return self._caches.setdefault(group_key, OrderedDict())


_RUNTIME_CACHES = _MsaRuntimeCacheManager()


# Runtime construction.


def _normalize_group(
    group_or_mesh: dist.ProcessGroup | DeviceMesh,
) -> tuple[dist.ProcessGroup, DeviceMesh | None, int, int]:
    if isinstance(group_or_mesh, DeviceMesh):
        mesh = group_or_mesh._flatten()
        group = mesh.get_group()
    elif isinstance(group_or_mesh, dist.ProcessGroup):
        mesh = None
        group = group_or_mesh
    else:
        raise TypeError("cp_group_or_mesh must be a ProcessGroup or DeviceMesh")
    if not dist.is_initialized():
        raise RuntimeError(
            "a CP process group requires torch.distributed initialization"
        )
    return group, mesh, dist.get_world_size(group), dist.get_rank(group)


def _normalize_cu_seqlens(
    cu_seqlens: torch.Tensor | Sequence[int],
) -> tuple[int, ...]:
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.is_cuda:
            raise ValueError(
                "make_magi_msa_key requires CPU cu_seqlens; CUDA metadata would cause a hidden sync"
            )
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32:
            raise ValueError("cu_seqlens must be a one-dimensional CPU int32 tensor")
        if not cu_seqlens.is_contiguous():
            raise ValueError("cu_seqlens must be contiguous")
        values = tuple(int(value) for value in cu_seqlens.tolist())
    else:
        values = tuple(int(value) for value in cu_seqlens)
    return validate_host_cu_seqlens(values)


def _normalize_seqused_q(
    seqused_q: torch.Tensor | Sequence[int] | None,
    cu_seqlens: tuple[int, ...],
) -> tuple[int, ...] | None:
    if seqused_q is None:
        return None
    if isinstance(seqused_q, torch.Tensor):
        if seqused_q.is_cuda:
            raise ValueError(
                "make_magi_msa_key requires CPU seqused_q; CUDA metadata would cause a hidden sync"
            )
        values = tuple(int(value) for value in seqused_q.tolist())
    else:
        values = tuple(int(value) for value in seqused_q)

    num_ranges = len(cu_seqlens) - 1
    if len(values) != num_ranges:
        raise ValueError(
            "seqused_q must have one entry per cu_seqlens range, "
            f"got {len(values)} entries for {num_ranges} ranges"
        )
    return values


def init_msa_runtime_key(
    cu_seqlens: torch.Tensor | Sequence[int],
    cp_group_or_mesh: dist.ProcessGroup | DeviceMesh,
    config: MsaConfig,
    dispatch_config: DispatchConfig,
    seqused_q: torch.Tensor | Sequence[int] | None = None,
    q_ranges: AttnRanges | None = None,
    k_ranges: AttnRanges | None = None,
    attn_mask_type: GeneralAttnMaskType = AttnMaskType.CAUSAL,
    comm_capacity_tokens: int | None = None,
) -> MsaRuntimeKey:
    assert not env.comm.is_native_grpcoll_enable(), (
        "MSA does not support native grpcoll; disable native grpcoll before "
        "calling make_magi_msa_key"
    )
    assert not env.comm.is_hierarchical_comm_enable(), (
        "MSA does not support hierarchical group collectives; disable "
        "hierarchical communication before calling make_magi_msa_key"
    )
    host_cu_seqlens = _normalize_cu_seqlens(cu_seqlens)
    host_seqused_q = _normalize_seqused_q(seqused_q, host_cu_seqlens)
    if (q_ranges is None) != (k_ranges is None):
        raise ValueError("q_ranges and k_ranges must be provided together")
    mask_types = tuple(
        AttnMaskType(value)
        for value in wrap_to_list(
            attn_mask_type,
            broadcast_to_length=len(q_ranges) if q_ranges is not None else 1,
        )
    )
    if q_ranges is None:
        if mask_types != (AttnMaskType.CAUSAL,):
            raise ValueError("Non-causal masks require explicit Q/K ranges")
        q_ranges, k_ranges, causal_masks = make_causal_self_attn_ranges(host_cu_seqlens)
        mask_types = tuple(causal_masks)
    else:
        assert k_ranges is not None
        if not (len(q_ranges) == len(k_ranges) == len(mask_types)):
            raise ValueError(
                "q_ranges, k_ranges and attn_mask_type must have equal lengths"
            )
    group, mesh, cp_size, _ = _normalize_group(cp_group_or_mesh)
    get_msa_backend(config.kernel_backend)
    resolved_chunk_size = resolve_chunk_size(
        host_cu_seqlens[-1],
        cp_size,
        dispatch_config,
    )
    alg = dispatch_config.alg
    if isinstance(alg, HierarchicalDispatchAlg):
        alg = alg.for_cp_size(cp_size)
    resolved_dispatch_config = replace(
        dispatch_config,
        chunk_size=resolved_chunk_size,
        alg=alg,
    )
    if comm_capacity_tokens is None:
        comm_capacity_tokens = host_cu_seqlens[-1]
        if resolved_dispatch_config.uneven_shard:
            alignment = resolved_chunk_size * cp_size
            comm_capacity_tokens = (
                (comm_capacity_tokens + alignment - 1) // alignment
            ) * alignment

    key = MsaRuntimeKey(
        cu_seqlens=host_cu_seqlens,
        cp_group=group,
        cp_size=cp_size,
        config=config,
        dispatch_config=resolved_dispatch_config,
        seqused_q=host_seqused_q,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=tuple(mask_types),
        comm_capacity_tokens=comm_capacity_tokens,
        cp_mesh=mesh,
    )
    return key


def init_msa_runtime_mgr(key: MsaRuntimeKey) -> _MsaRuntimeMgr:
    """Initialize and cache the host-planned MSA runtime for ``key``."""

    cached = _RUNTIME_CACHES.get(key)
    if cached is not None:
        return cached

    rank = dist.get_rank(key.cp_group)
    dispatch_meta_q, dispatch_meta_k = make_msa_dispatch_meta(
        key.cu_seqlens,
        key.cp_size,
        rank,
        key.dispatch_config,
        q_ranges=key.q_ranges,
        k_ranges=key.k_ranges,
        attn_mask_type=key.attn_mask_type,
    )
    if dispatch_meta_q.split_sizes is not None and key.comm_capacity_tokens is not None:
        # All ranks know the complete split list: validate the symmetric peer
        # capacity on host, without a size collective or a CUDA scalar read.
        capacity = key.comm_capacity_tokens // key.cp_size
        if max(dispatch_meta_q.split_sizes) > capacity:
            raise ValueError("comm_capacity_tokens must cover the largest CP shard")
    if dispatch_meta_q.chunk_actual_sizes is None:
        unpermute_indices = _make_device_tensor(
            dispatch_meta_q.partitions_unperm_idxs,
            dtype=torch.int64,
        )
        dispatch_meta_q.device_partitions_unperm_idxs = unpermute_indices
        dispatch_meta_k.device_partitions_unperm_idxs = unpermute_indices
    attn_solver = MsaAttnSolver(
        key=key,
        rank=rank,
        dispatch_meta_q=dispatch_meta_q,
        dispatch_meta_k=dispatch_meta_k,
    )
    attn_solver.solve()
    comm_meta = attn_solver.make_comm_meta()

    calc_meta = attn_solver.make_calc_meta()
    backend_state = get_msa_backend(key.config.kernel_backend).create_state(
        key=key,
        meta=calc_meta,
        make_local_mask=attn_solver.make_local_mask,
        total_k=attn_solver.calc_kv_tokens,
    )
    msa_attn_runtime = MsaAttnRuntime(
        comm_meta=comm_meta,
        calc_meta=calc_meta,
        cp_group=key.cp_group,
        config=key.config,
        backend_state=backend_state,
    )
    runtime_mgr = _MsaRuntimeMgr(
        key=key,
        dispatch_meta_q=dispatch_meta_q,
        dispatch_meta_k=dispatch_meta_k,
        attn_solver=attn_solver,
        msa_attn_runtime=msa_attn_runtime,
    )
    _RUNTIME_CACHES.insert(
        key,
        runtime_mgr,
    )
    return runtime_mgr


def get_runtime_mgr(key: MsaRuntimeKey) -> _MsaRuntimeMgr:
    if not isinstance(key, MsaRuntimeKey):
        raise TypeError("expected an MsaRuntimeKey")
    runtime_mgr = _RUNTIME_CACHES.get(key)
    if runtime_mgr is None:
        raise ValueError("the MSA runtime key is not present in the local cache")
    return runtime_mgr


def clear_runtime_cache(cp_group: dist.ProcessGroup | None = None) -> None:
    from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
        clear_zero_cta_cpp_state,
    )

    # Symmetric windows must be deregistered while the NCCL ProcessGroup is
    # still alive. Keep the Python cache intact when C++ rejects the close (for
    # example because a collective is pending), so the caller can wait and
    # retry without losing the runtime owners.
    clear_zero_cta_cpp_state(cp_group)
    _RUNTIME_CACHES.clear(cp_group)


__all__ = [
    "MsaAttnRuntime",
    "ScheduleNode",
    "clear_runtime_cache",
    "get_runtime_mgr",
    "init_msa_runtime_key",
    "init_msa_runtime_mgr",
]
