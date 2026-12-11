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

# mypy: disable-error-code="union-attr,list-item"
import math
import warnings
from logging import getLogger
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch.distributed as dist
from einops import rearrange
from torch.distributed import ReduceOp

from magi_attention import env
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._group_collective_hier import (
    HierGroupCastMetaSolver,
    HierGroupReduceMetaSolver,
)
from magi_attention.comm.primitive.grpcoll._handle import GrpCollSymmHandle
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.comm.primitive.grpcoll._symm_buffer import (
    GrpCollSymmCastResult,
    SymmGrpCollBuffer,
)
from magi_attention.comm.work import GeneralWork, WorkWithPostProcessFn
from magi_attention.common import AttnForwardMeta
from magi_attention.common.enum import (
    GrpCollBufferName,
    MagiAttentionKernelBackend,
    NativeGrpCollImpl,
)
from magi_attention.meta.collection import CalcMeta, CommMeta
from magi_attention.meta.collection.calc_meta import AttnArg
from magi_attention.meta.collection.comm_meta import (
    A2AVBasedGroupCollectiveArg,
    GroupCollectiveArg,
    SymmGroupCollectiveArg,
)
from magi_attention.utils import is_same_process_group, nvtx
from magi_attention.utils.dtype import max_fp_dtype

from .cutedsl_ffa import cutedsl_bwd, cutedsl_fwd
from .dist_attn_utils import create_kernel_barrier
from .fa4 import fa4_bwd, fa4_fwd
from .flex_flash_attn import _flex_flash_attn_backward, _flex_flash_attn_forward
from .sdpa import sdpa_bwd, sdpa_fwd
from .sdpa_online import sdpa_online_bwd, sdpa_online_fwd
from .utils import calc_lse_sink_compiled, correct_attn_out_lse, sink_bwd_compiled

if TYPE_CHECKING:
    from magi_attention.magi_attn_ext import KernelBarrier


logger = getLogger(__name__)

_SYMM_DIRECT_REGION_ALIGN_BYTES = 256


def _align_up_bytes(nbytes: int, align: int = _SYMM_DIRECT_REGION_ALIGN_BYTES) -> int:
    return ((nbytes + align - 1) // align) * align


FusedOrTupleTensor: TypeAlias = torch.Tensor | tuple[torch.Tensor, ...]
WorkWithBuffer: TypeAlias = (
    tuple[WorkWithPostProcessFn, torch.Tensor | None]
    | tuple[WorkWithPostProcessFn, FusedOrTupleTensor | None]
    | tuple[
        WorkWithPostProcessFn, tuple[FusedOrTupleTensor | None, torch.Tensor | None]
    ]
)


class DistAttnRuntime:
    """
    Runtime class for Distributed Flash Attention.

    Args:
        comm_meta (CommMeta): the communication metadata
        calc_meta (CalcMeta): the calculation metadata
        cp_group_gc (dist.ProcessGroup): the cp process group for group-cast
        cp_group_gr (dist.ProcessGroup): the cp process group for group-reduce
    """

    remote_q_work_with_buffer_per_stage: list[WorkWithBuffer]
    remote_kv_work_with_buffer_per_stage: list[WorkWithBuffer]
    partial_out_lse_reduce_work_per_stage: list[WorkWithPostProcessFn]
    remote_qo_do_lse_work_with_buffer_per_stage: list[WorkWithBuffer]
    partial_dq_reduce_work_per_stage: list[WorkWithPostProcessFn]
    partial_dkv_reduce_work_per_stage: list[WorkWithPostProcessFn]
    partial_dsink_reduce_work: WorkWithPostProcessFn
    _asym_fused_local_dkv: torch.Tensor | None
    _consumed_symm_results: list[GrpCollSymmCastResult]

    def __init__(
        self,
        comm_meta: CommMeta,
        calc_meta: CalcMeta,
        cp_group_gc: dist.ProcessGroup,
        cp_group_gr: dist.ProcessGroup,
    ):
        self.comm_meta = comm_meta
        self.calc_meta = calc_meta
        self.cp_group_gc = cp_group_gc
        self.cp_group_gr = cp_group_gr
        self.overlap_degree = comm_meta.overlap_degree
        self.no_overlap = calc_meta.no_overlap

        # ----------    other control flags for fwd   --------- #

        # cp1 shortcut: skip all communication
        self.skip_comm = cp_group_gc.size() == 1

        # MLA-style asymmetric K/V (d_qk != d_v) baked into CommMeta. When True,
        # KV is packed along the head_dim axis (not seqlen), and the symmetric
        # "fused along seqlen" path (concat_kv=True) is disabled.
        self.is_asymmetric_kv = comm_meta.is_asymmetric_kv

        # NOTE: concat kv together for comm only when not using native grpcoll
        # and world_size > 1; force False for asymmetric K/V (the asymmetric
        # path inside `_fetch_remote_kv` does its own cat-on-head_dim fusion).
        self.concat_kv = (
            (not self.skip_comm)
            and (not self.use_native_grpcoll)
            and (not self.is_asymmetric_kv)
        )

        # NOTE: only the FFA backend supports accumulative buffer for out/lse
        # to avoid storing partial results and an explicit `correct_attn_out_lse`
        self.fwd_out_lse_use_acc = (
            not self.enable_qo_comm
            and self.kernel_backend == MagiAttentionKernelBackend.FFA
        )

        # ----------    other control flags for bwd   --------- #

        # NOTE: concat dkv together for comm only when not using native grpcoll
        # and world_size > 1; same asymmetric K/V gate as concat_kv above.
        self.concat_dkv = (
            (not self.skip_comm)
            and (not self.use_native_grpcoll)
            and (not self.is_asymmetric_kv)
        )

        # NOTE: concat q,o,do together for comm only when enabling qo comm and not using native grpcoll and world_size > 1
        self.concat_qo_do = (
            self.enable_qo_comm
            and (not self.skip_comm)
            and (not self.use_native_grpcoll)
        )

        # NOTE: only the FFA and CUTEDSL backends support accumulative buffer for dq
        # to avoid an additional explicit `add_`
        self.bwd_dq_use_acc = not self.enable_qo_comm and self.kernel_backend in (
            MagiAttentionKernelBackend.FFA,
            MagiAttentionKernelBackend.CUTEDSL,
        )

        # ----------    internal temporary work list   --------- #

        self._consumed_symm_results = []
        self.remote_q_work_with_buffer_per_stage = []
        self.remote_kv_work_with_buffer_per_stage = []
        self.remote_qo_do_lse_work_with_buffer_per_stage = []
        self._reset_work_list()

    # ----------    API for fwd   --------- #

    @nvtx.instrument
    def apply_fwd_partial_attn(
        self,
        q: torch.Tensor,
        kv: FusedOrTupleTensor,
        out_acc: torch.Tensor | None = None,
        lse_acc: torch.Tensor | None = None,
        max_logits_acc: torch.Tensor | None = None,
        overlap_stage: int | None = None,
        softmax_scale: float | None = None,
        softcap: float = 0.0,
        sink: torch.Tensor | None = None,
        return_max_logits: bool = False,
    ) -> tuple[torch.Tensor | None, AttnForwardMeta | None]:
        """
        Apply forward partial attention with given q,kv for the given overlap stage

        Args:
            q (torch.Tensor): current q tensor
            kv (FusedOrTupleTensor): current kv fused or tupled tensor
            out_acc (torch.Tensor, optional): accumulative buffer for out
            lse_acc (torch.Tensor, optional): accumulative buffer for lse
            overlap_stage (int, optional): given overlap stage. Defaults to None.

            softmax_scale (float, optional): softmax scale.
                Defaults to ``None`` to use default value: ``1/sqrt(head_dim)``
            softcap (float, optional): softcap. Defaults to ``0``.

            sink (torch.Tensor, optional): sink tensor.
                Defaults to ``None`` to not apply attention sink.

            return_max_logits (bool, optional): whether to return max logits per head.
                Defaults to ``False``.

        Returns:
            out (torch.Tensor | None): partial out, or ``None`` if skipped
            meta (AttnForwardMeta | None): partial attention meta, or ``None`` if skipped

        Shape:
            q: [num_tokens_q, num_heads_q, head_dim]
            kv: [num_tokens_kv*2, num_heads_kv, head_dim]
            sink: [num_tokens_sink, num_heads_q]
            out: [num_tokens_q, num_heads_q, head_dim]
            lse: [num_tokens_q, num_heads_q]
            out_acc: [num_tokens_q, num_heads_q, head_dim]
            lse_acc: [num_tokens_q, num_heads_q]
        """
        is_host_stage = self.is_host_stage(overlap_stage)

        # fetch attn arg
        if is_host_stage:
            attn_arg = self.calc_meta.local_attn_arg
        else:
            curr_remote_stage = self.get_curr_remote_stage(overlap_stage)
            attn_arg = self.calc_meta.remote_attn_args_list[curr_remote_stage]

        # skipped case
        if attn_arg.can_skip(is_bwd=False):
            if is_host_stage:
                partial_out, partial_lse = self._init_out_lse_skipped_host_stage(
                    q=q,
                    head_dim_v=self._maybe_chunk(kv, num_chunks=2)[1].shape[-1],
                    sink=sink,
                )
                partial_max_logits = self._init_max_logits_skipped_host_stage(
                    q=q,
                    return_max_logits=return_max_logits,
                )
                return partial_out, AttnForwardMeta(
                    lse=partial_lse, max_logits=partial_max_logits
                )
            return None, None

        # attention forward pass
        k, v = self._maybe_chunk(kv, num_chunks=2)
        _softmax_scale: float = (
            q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        )
        partial_out, meta = self._launch_attn_fwd_kernel(
            q=q,
            k=k,
            v=v,
            sink=sink,
            out_acc=out_acc,
            lse_acc=lse_acc,
            max_logits_acc=max_logits_acc,
            attn_arg=attn_arg,
            softmax_scale=_softmax_scale,
            softcap=softcap,
            is_host_stage=is_host_stage,
            return_max_logits=return_max_logits,
        )

        # maybe downcast out to q dtype for the host stage
        if is_host_stage and self.fwd_local_out_lp_init:
            partial_out = partial_out.to(q.dtype)

        return partial_out, meta

    @nvtx.instrument
    def get_curr_q_kv_and_fetch_next(
        self,
        local_q: torch.Tensor,
        local_kv: FusedOrTupleTensor,
        overlap_stage: int | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> tuple[torch.Tensor, FusedOrTupleTensor]:
        """
        Get current q,kv and fetch next q,kv for the given overlap stage

        Args:
            local_q (torch.Tensor): local q
            local_kv (FusedOrTupleTensor): local kv fused or tupled tensor
            overlap_stage (int, optional): given overlap stage. Defaults to None.

        Returns:
            curr_q (torch.Tensor): current q
            curr_kv (FusedOrTupleTensor): current kv fused or tupled tensor
        """
        next_stage = self.get_next_stage(overlap_stage)
        is_host_stage = self.is_host_stage(overlap_stage)
        is_last_remote_stage = self.is_last_remote_stage(overlap_stage)

        # wait for host/remote qkv prepared for current stage
        if is_host_stage:
            local_q, local_kv = self._maybe_flatten_local_qkv_head_groups(
                local_q=local_q,
                local_kv=local_kv,
            )
            local_kv = self._maybe_concat(*local_kv, need_concat=self.concat_kv)
            kv_dtype = (
                local_kv.dtype
                if isinstance(local_kv, torch.Tensor)
                else local_kv[0].dtype
            )
            if (
                self.use_symm_grpcoll
                and not self.skip_comm
                and (
                    self.enable_qo_comm
                    or not self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype)
                )
            ):
                ev = torch.cuda.Event()
                ev.record()
                self._fwd_input_ready_event = ev
            curr_q, curr_kv = local_q, local_kv
        else:
            curr_remote_stage = self.get_curr_remote_stage(overlap_stage)
            (
                remote_q_work,
                remote_q_buffer,
            ) = self.remote_q_work_with_buffer_per_stage[curr_remote_stage]
            curr_q = remote_q_work.wait_post_process(remote_q_buffer)
            self._track_consumed_symm_result(remote_q_work)

            (
                remote_kv_work,
                remote_kv_buffer,
            ) = self.remote_kv_work_with_buffer_per_stage[curr_remote_stage]
            curr_kv = remote_kv_work.wait_post_process(remote_kv_buffer)
            self._track_consumed_symm_result(remote_kv_work)

        # pre-fetch remote qkv for next stage(s)
        if self.prefetch_stage_by_stage and not is_last_remote_stage:
            # if using stage-by-stage prefetch, we only pre-fetch the next stage
            # to avoid blocking the current ffa fwd
            next_stage_zero_copy = self.use_symm_grpcoll and not (
                self.save_tail_stage and self.is_last_remote_stage(next_stage)
            )
            (
                self.remote_q_work_with_buffer_per_stage[next_stage]
            ) = self._fetch_remote_q(
                local_q=local_q,
                overlap_stage=next_stage,
                buffer_name=GrpCollBufferName.GroupCastQO,
                kernel_barrier=kernel_barrier,
                zero_copy=next_stage_zero_copy,
                input_ready_event=self._fwd_input_ready_event,
            )
            (
                self.remote_kv_work_with_buffer_per_stage[next_stage]
            ) = self._fetch_remote_kv(
                local_kv=local_kv,
                overlap_stage=next_stage,
                buffer_name=GrpCollBufferName.GroupCastDefault,
                kernel_barrier=kernel_barrier,
                zero_copy=next_stage_zero_copy,
                input_ready_event=self._fwd_input_ready_event,
            )
        elif is_host_stage:
            # when not using stage-by-stage prefetch,
            # we issue all fetch-remote comms in advance of ffa fwd
            # and ffa fwd can still overlap with these comms
            # with the support of non-zero `sm_margin`, thanks to persistent kernel design
            self.remote_q_work_with_buffer_per_stage = [
                self._fetch_remote_q(
                    local_q=local_q,
                    overlap_stage=ith_stage,
                    buffer_name=GrpCollBufferName.GroupCastQO,
                    kernel_barrier=kernel_barrier,
                    input_ready_event=self._fwd_input_ready_event,
                )
                for ith_stage in range(self.overlap_degree)
            ]
            self.remote_kv_work_with_buffer_per_stage = [
                self._fetch_remote_kv(
                    local_kv=local_kv,
                    overlap_stage=ith_stage,
                    buffer_name=GrpCollBufferName.GroupCastDefault,
                    kernel_barrier=kernel_barrier,
                    input_ready_event=self._fwd_input_ready_event,
                )
                for ith_stage in range(self.overlap_degree)
            ]

        return curr_q, curr_kv

    @nvtx.instrument
    def reduce_partial_out_lse(
        self,
        partial_remote_out: torch.Tensor | None,
        partial_remote_lse: torch.Tensor | None,
        partial_local_out: torch.Tensor,
        partial_local_lse: torch.Tensor,
        ref_remote_out: torch.Tensor,
        overlap_stage: int,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> None:
        """
        Reduce remote out and lse to local out and lse for the given remote overlap stage
        and push the returned partial_out_lse_reduce_work to self.partial_out_lse_reduce_work_per_stage

        Args:
            partial_remote_out (torch.Tensor, optional):
                partial remote out in float32 dtype, or ``None`` if skipped
            partial_remote_lse (torch.Tensor, optional):
                partial remote lse in float32 dtype, or ``None`` if skipped
            partial_local_out (torch.Tensor): partial local out to be reduced
            partial_local_lse (torch.Tensor): partial local lse to be reduced
            ref_remote_out (torch.Tensor):
                reference remote out, to provide meta info like dtype and shape
            overlap_stage (int): given remote overlap stage
        """

        partial_out_lse_reduce_work = self._reduce_partial_out_lse(
            partial_remote_out=partial_remote_out,
            partial_remote_lse=partial_remote_lse,
            partial_local_out=partial_local_out,
            partial_local_lse=partial_local_lse,
            ref_remote_out=ref_remote_out,
            overlap_stage=overlap_stage,
            buffer_name=GrpCollBufferName.GroupReduceQO,
            kernel_barrier=kernel_barrier,
        )
        self.partial_out_lse_reduce_work_per_stage[
            overlap_stage
        ] = partial_out_lse_reduce_work

    @nvtx.instrument
    def prepare_reduced_local_out_lse(
        self,
        partial_local_out: torch.Tensor,
        partial_local_lse: torch.Tensor,
        ref_local_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare the final reduced local out and lse
        before returning from forward
        with clearing the temporary work list

        Args:
            partial_local_out (torch.Tensor): partial local out to be reduced
            partial_local_lse (torch.Tensor): partial local lse to be reduced
            ref_local_out (torch.Tensor):
                reference local out, to provide meta info like dtype and shape

        Returns:
            local_out (torch.Tensor): reduced local out tensor
            local_lse (torch.Tensor): reduced local lse tensor
        """
        # wait for all partial out reduced
        for partial_out_lse_reduce_work in self.partial_out_lse_reduce_work_per_stage:
            (
                partial_local_out,
                partial_local_lse,
            ) = partial_out_lse_reduce_work.wait_post_process(
                partial_local_out, partial_local_lse
            )

        # cast final local out to ref dtype
        local_out = partial_local_out.to(ref_local_out.dtype)
        local_lse = partial_local_lse  # lse always in high-precision

        # maybe unflatten head groups of local out/lse
        # NOTE: if we flatten head groups in forward, there are two strategies for backward:
        # 1. return the unflattened out/lse, while save flattened ones for backward,
        #   which trades off double activations of out for avoiding re-flattening of out/lse in the backward pass
        # 2. return the unflattened out/lse, and save them for backward as well,
        #   which remains the activation still as before, but causes re-flattening of out/lse in the backward pass
        # for now, we use strategy 1 due to the fact that activation is usually more expensive than re-flattening
        local_out, local_lse = self._maybe_unflatten_local_out_lse_head_groups(
            local_out=local_out, local_lse=local_lse
        )

        # reset the temporary work list
        self._reset_work_list()

        return local_out, local_lse

    def reduce_max_logits(
        self,
        partial_local_max_logits: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """
        All-reduce max_logits across all ranks (element-wise MAX),
        and optionally unflatten when flatten_head_groups is enabled.

        Call this at the end of distributed attention forward when return_max_logits is True.

        Args:
            partial_local_max_logits (torch.Tensor | None): per-rank partial max_logits
                per head, shape [num_heads_q].

        Returns:
            local_max_logits (torch.Tensor): all-reduced max_logits [num_heads_q]
        """
        if not self.skip_comm:
            dist.all_reduce(
                partial_local_max_logits,
                op=ReduceOp.MAX,
                group=self.cp_group_gr,
            )
        return partial_local_max_logits

    def save_tensors_for_bwd(
        self,
        ctx,
        local_q: torch.Tensor,
        local_kv: FusedOrTupleTensor,
        local_out: torch.Tensor,
        local_lse: torch.Tensor,
        last_stage_q: torch.Tensor | None,
        last_stage_kv: FusedOrTupleTensor | None,
        global_sink: torch.Tensor | None,
    ) -> None:
        if last_stage_kv is None:
            self.save_last_stage_for_backward = False
            if self.concat_kv:  # local_kv is a fused tensor
                ctx.save_for_backward(
                    local_q, local_kv, local_out, local_lse, global_sink
                )
            else:  # local_kv are tupled tensors
                ctx.save_for_backward(
                    local_q, *local_kv, local_out, local_lse, global_sink
                )
        else:
            self.save_last_stage_for_backward = True
            if self.concat_kv:  # local_kv is a fused tensor
                ctx.save_for_backward(
                    local_q,
                    local_kv,
                    local_out,
                    local_lse,
                    last_stage_q,
                    last_stage_kv,
                    global_sink,
                )
            else:  # local_kv are tupled tensors
                ctx.save_for_backward(
                    local_q,
                    *local_kv,
                    local_out,
                    local_lse,
                    last_stage_q,
                    *last_stage_kv,
                    global_sink,
                )

    # ----------    API for bwd   --------- #

    @nvtx.instrument
    def apply_bwd_partial_attn(
        self,
        qo_do: FusedOrTupleTensor,
        kv: FusedOrTupleTensor,
        lse: torch.Tensor,
        dq_acc: torch.Tensor | None = None,
        overlap_stage: int | None = None,
        softmax_scale: float | None = None,
        softcap: float = 0.0,
        sink: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, FusedOrTupleTensor | None, torch.Tensor | None]:
        """
        Apply backward partial attention with given qo_do,kv,lse for the given overlap stage

        Args:
            qo_do (FusedOrTupleTensor): current q, o, do fused or tupled tensor
            kv (FusedOrTupleTensor): current kv
            lse (torch.Tensor): current lse
            dq_acc (torch.Tensor, optional): accumulative buffer for dq
            overlap_stage (int, optional): given overlap stage. Defaults to None.

            softmax_scale (float, optional): softmax scale.
                Defaults to ``None`` to use default value: ``1/sqrt(head_dim)``
            softcap (float, optional): softcap. Defaults to ``0``.

            sink (torch.Tensor, optional): sink tensor.
                Defaults to ``None`` to not apply backward of sink to compute partial dsink.

        Returns:
            partial_dq (torch.Tensor | None): partial dq, or ``None`` if skipped
            partial_dkv (FusedOrTupleTensor | None): partial dkv, or ``None`` if skipped
            partial_dsink (torch.Tensor | None): partial dsink, or ``None`` if skipped

        Shape:
            qo_do: [num_tokens_q*3, num_heads_q, head_dim]
            kv: [num_tokens_kv*2, num_heads_kv, head_dim]
            sink: [num_tokens_sink, num_heads_q]
            lse: [num_tokens_q, num_heads_q]
            partial_dq: [num_tokens_q, num_heads_q, head_dim]
            partial_dkv: [num_tokens_kv*2, num_heads_kv, head_dim]
            partial_dsink: [num_tokens_sink, num_heads_q]
        """

        is_host_stage = self.is_host_stage(overlap_stage)

        # fetch attn arg
        if is_host_stage:
            attn_arg = self.calc_meta.local_attn_arg
        else:
            curr_remote_stage = self.get_curr_remote_stage(overlap_stage)
            attn_arg = self.calc_meta.remote_attn_args_list[curr_remote_stage]

        # skipped case
        if attn_arg.can_skip(is_bwd=True):
            if is_host_stage:
                return self._init_dq_dkv_dsink_skipped_host_stage(
                    qo_do=qo_do,
                    kv=kv,
                    lse=lse,
                    sink=sink,
                    allow_symm_direct_dkv=not self.save_tail_stage,
                )
            return None, None, None

        # prepare tensors and other meta
        q, o, do = self._maybe_chunk(qo_do, num_chunks=3)
        k, v = self._maybe_chunk(kv, num_chunks=2)
        _softmax_scale: float = (
            q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        )

        # attention backward pass
        (
            partial_dq,
            partial_dkv,
            partial_dsink,
        ) = self._launch_attn_bwd_kernel(
            do=do,
            q=q,
            k=k,
            v=v,
            o=o,
            lse=lse,
            sink=sink,
            dq_acc=dq_acc,
            attn_arg=attn_arg,
            softmax_scale=_softmax_scale,
            softcap=softcap,
            is_host_stage=is_host_stage,
        )

        # maybe downcast dq,dkv to q,kv dtype for the host stage
        if is_host_stage:
            if self.bwd_local_dq_lp_init:
                partial_dq = partial_dq.to(q.dtype)
            if self.bwd_local_dkv_lp_init:
                if self.concat_dkv:  # partial_dkv is a fused tensor
                    partial_dkv = partial_dkv.to(kv.dtype)
                else:  # partial_dkv are tupled tensors
                    partial_dkv = tuple(pdkv.to(kv[0].dtype) for pdkv in partial_dkv)

        return partial_dq, partial_dkv, partial_dsink

    @nvtx.instrument
    def get_curr_qo_do_kv_lse_and_fetch_next(
        self,
        local_qo_do: FusedOrTupleTensor,
        local_kv: FusedOrTupleTensor,
        local_lse: torch.Tensor,
        overlap_stage: int | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> tuple[FusedOrTupleTensor, FusedOrTupleTensor, torch.Tensor]:
        """
        Get current qo_do,kv,lse and fetch next qo_do,kv,lse for the given overlap stage

        Args:
            local_qo_do (FusedOrTupleTensor): local qo_do fused or tupled tensor
            local_kv (torch.Tensor): local kv fused or tupled tensor
            local_lse (torch.Tensor): local lse tensor
            overlap_stage (int, optional): given overlap stage. Defaults to None.

        Returns:
            curr_qo_do (FusedOrTupleTensor): current qo_do fused or tupled tensor
            curr_kv (torch.Tensor): current kv fused or tupled tensor
            curr_lse (torch.Tensor): current lse tensor
        """
        next_stage = self.get_next_stage(overlap_stage)
        is_host_stage = self.is_host_stage(overlap_stage)
        is_last_remote_stage = self.is_last_remote_stage(overlap_stage)

        # wait for host/remote qo_do,kv,lse prepared for current stage
        if is_host_stage:
            local_qo_do, local_lse = self._maybe_flatten_local_qo_do_lse_head_groups(
                local_qo_do=local_qo_do,
                local_lse=local_lse,
            )
            local_qo_do = self._maybe_concat(
                *local_qo_do, need_concat=self.concat_qo_do
            )
            kv_dtype = (
                local_kv.dtype
                if isinstance(local_kv, torch.Tensor)
                else local_kv[0].dtype
            )
            if (
                self.use_symm_grpcoll
                and not self.skip_comm
                and (
                    self.enable_qo_comm
                    or not self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype)
                )
            ):
                ev = torch.cuda.Event()
                ev.record()
                self._bwd_input_ready_event = ev
            curr_qo_do, curr_kv, curr_lse = local_qo_do, local_kv, local_lse
        else:
            curr_remote_stage = self.get_curr_remote_stage(overlap_stage)
            (
                curr_remote_kv_work,
                curr_remote_kv_buffer,
            ) = self.remote_kv_work_with_buffer_per_stage[curr_remote_stage]
            curr_kv = curr_remote_kv_work.wait_post_process(curr_remote_kv_buffer)
            self._track_consumed_symm_result(curr_remote_kv_work)
            (
                curr_remote_qo_do_lse_work,
                curr_remote_qo_do_lse_buffer,
            ) = self.remote_qo_do_lse_work_with_buffer_per_stage[curr_remote_stage]
            curr_qo_do, curr_lse = curr_remote_qo_do_lse_work.wait_post_process(
                curr_remote_qo_do_lse_buffer
            )
            self._track_consumed_symm_result(curr_remote_qo_do_lse_work)

        # pre-fetch remote qo_do,kv,lse for next stage(s)
        if self.prefetch_stage_by_stage and not is_last_remote_stage:
            # When saving the tail stage, the penultimate stage should skip prefetching.
            # NOTE: When there are only two stages, the host stage is the penultimate stage.
            if self.save_tail_stage and self.is_penultimate_stage(overlap_stage):
                return curr_qo_do, curr_kv, curr_lse

            (
                self.remote_kv_work_with_buffer_per_stage[next_stage]
            ) = self._fetch_remote_kv(
                local_kv=local_kv,
                overlap_stage=next_stage,
                buffer_name=GrpCollBufferName.GroupCastDefault,
                kernel_barrier=kernel_barrier,
                zero_copy=self.use_symm_grpcoll,
                input_ready_event=self._bwd_input_ready_event,
            )
            (
                self.remote_qo_do_lse_work_with_buffer_per_stage[next_stage]
            ) = self._fetch_remote_qo_do_lse(
                local_qo_do=local_qo_do,
                local_lse=local_lse,
                overlap_stage=next_stage,
                buffer_name=GrpCollBufferName.GroupCastQO,
                kernel_barrier=kernel_barrier,
                zero_copy=self.use_symm_grpcoll,
                input_ready_event=self._bwd_input_ready_event,
            )
        elif is_host_stage:
            # NOTE: if not using stage-by-stage prefetch,
            # we issue all fetch-remote comms in advance of ffa bwd
            # and ffa bwd can still overlap with these comms
            # with the support of `sm_margin`, thanks to persistent kernel design
            if self.save_tail_stage:
                # When saving the tail stage, the stage to be pre-fetched should be reduced by 1.
                num_prefetch_degree = self.overlap_degree - 1
            else:
                num_prefetch_degree = self.overlap_degree

            self.remote_kv_work_with_buffer_per_stage = [
                self._fetch_remote_kv(
                    local_kv=local_kv,
                    overlap_stage=ith_stage,
                    input_ready_event=self._bwd_input_ready_event,
                )
                for ith_stage in range(num_prefetch_degree)
            ]
            self.remote_qo_do_lse_work_with_buffer_per_stage = [
                self._fetch_remote_qo_do_lse(
                    local_qo_do=local_qo_do,
                    local_lse=local_lse,
                    overlap_stage=ith_stage,
                    input_ready_event=self._bwd_input_ready_event,
                )
                for ith_stage in range(num_prefetch_degree)
            ]

        return curr_qo_do, curr_kv, curr_lse

    @nvtx.instrument
    def reduce_partial_dq_dkv(
        self,
        partial_remote_dq: torch.Tensor | None,
        partial_local_dq: torch.Tensor,
        ref_remote_qo_do: FusedOrTupleTensor,
        partial_remote_dkv: FusedOrTupleTensor | None,
        partial_local_dkv: FusedOrTupleTensor,
        ref_remote_kv: FusedOrTupleTensor,
        overlap_stage: int,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> None:
        """
        Reduce remote dq,dkv to local dq,dkv for the given remote overlap stage
        and push the returned partial_dq_reduce_work,partial_dkv_reduce_work
        to self.partial_dq_reduce_work_per_stage, self.partial_dkv_reduce_work_per_stage
        respectively

        Args:
            partial_remote_dq (torch.Tensor, optional):
                partial remote dq in float32 dtype, or ``None`` if skipped
            partial_local_dq (torch.Tensor): partial local dq to be reduced
            ref_remote_qo_do (FusedOrTupleTensor):
                reference remote qo_do fused or tupled tensor,
                to provide meta info like dtype and shape
            partial_remote_dkv (FusedOrTupleTensor, optional):
                partial remote dkv in float32 dtype, or ``None`` if skipped
            partial_local_dkv (FusedOrTupleTensor): partial local dkv to be reduced
            ref_remote_kv (FusedOrTupleTensor):
                reference remote kv fused or tupled tensor, to provide meta info like dtype and shape
            overlap_stage (int): given remote overlap stage
        """

        dkv_buffer_name = (
            GrpCollBufferName.GroupReduceDefault
            if self.use_symm_grpcoll
            else GrpCollBufferName.GroupCastDefault
        )
        dq_buffer_name = (
            GrpCollBufferName.GroupReduceQO
            if self.use_symm_grpcoll
            else GrpCollBufferName.GroupCastQO
        )

        # reduce ith partial dkv
        (
            self.partial_dkv_reduce_work_per_stage[overlap_stage]
        ) = self._reduce_partial_dkv(
            partial_remote_dkv=partial_remote_dkv,
            partial_local_dkv=partial_local_dkv,
            ref_remote_dkv=ref_remote_kv,
            overlap_stage=overlap_stage,
            buffer_name=dkv_buffer_name,
            kernel_barrier=kernel_barrier,
        )

        # reduce ith partial dq
        ref_remote_q, _, _ = self._maybe_chunk(ref_remote_qo_do, num_chunks=3)
        (
            self.partial_dq_reduce_work_per_stage[overlap_stage]
        ) = self._reduce_partial_dq(
            partial_remote_dq=partial_remote_dq,
            partial_local_dq=partial_local_dq,
            ref_remote_dq=ref_remote_q,
            overlap_stage=overlap_stage,
            buffer_name=dq_buffer_name,
            kernel_barrier=kernel_barrier,
        )

    @nvtx.instrument
    def reduce_partial_dsink(
        self,
        partial_global_dsink: torch.Tensor | None,
    ) -> None:
        """
        Reduce partial global dsink to replicated global dsink
        and assign the returned work to self.partial_dsink_reduce_work

        Args:
            partial_global_dsink (torch.Tensor, optional):
                partial global dsink to be reduced if given
        """
        self.partial_dsink_reduce_work = self._reduce_partial_dsink(
            partial_global_dsink=partial_global_dsink,
        )

    @nvtx.instrument
    def prepare_reduced_local_dqkv_global_dsink(
        self,
        partial_local_dq: torch.Tensor,
        partial_local_dkv: FusedOrTupleTensor,
        partial_global_dsink: torch.Tensor | None,
        ref_local_dq: torch.Tensor,
        ref_local_dkv: FusedOrTupleTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Prepare the final reduced local dq,dk,dv before returning from backward
        with clearing the temporary work list

        Args:
            partial_local_dq (torch.Tensor): partial local dq to be reduced
            partial_local_dkv (FusedOrTupleTensor):
                partial local dkv fused or tupled tensor to be reduced
            partial_global_dsink (torch.Tensor, optional):
                partial global dsink to be reduced if given

            ref_local_dq (torch.Tensor):
                reference local dq, to provide meta info like dtype and shape
            ref_local_dkv (FusedOrTupleTensor):
                reference local dkv fused or tupled tensor, to provide meta info like dtype and shape

        Returns:
            local_dq (torch.Tensor): reduced local dq tensor
            local_dk (torch.Tensor): reduced local dk tensor
            local_dv (torch.Tensor): reduced local dv tensor
            global_dsink (torch.Tensor, optional):
                reduced global dsink tensor (replicated among cp ranks) if required
        """
        # wait for all partial dq reduced
        for partial_dq_reduce_work in self.partial_dq_reduce_work_per_stage:
            partial_local_dq = partial_dq_reduce_work.wait_post_process(
                partial_local_dq
            )

        # cast final local dq to ref dtype, cloning when aliasing the persistent symmetric pool
        direct_dq_active = (
            self._resolve_symm_direct_grad_dtype(ref_local_dq.dtype, is_dkv=False)
            is not None
        )
        local_dq = partial_local_dq.to(ref_local_dq.dtype)
        if direct_dq_active and partial_local_dq.dtype == ref_local_dq.dtype:
            local_dq = local_dq.clone()
        if direct_dq_active:
            grpcoll_buffer_mgr.get_symm_buffer(
                self.cp_group_gr, GrpCollBufferName.GroupReduceQO
            ).mark_direct_output_pool_consumed()

        # cast final local dkv to kv dtype and chunk to dk and dv
        if self.concat_kv:  # ref_local_dkv is a fused tensor
            kv_dtype = ref_local_dkv.dtype
        else:  # ref_local_dkv are tupled tensors
            kv_dtype = ref_local_dkv[0].dtype

        fuse_asym_kv = self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype)
        # wait for all partial dkv reduced before post-processing
        for partial_dkv_reduce_work in self.partial_dkv_reduce_work_per_stage:
            partial_dkv_reduce_work._wait_work()
        if (
            fuse_asym_kv
            and self.use_native_grpcoll
            and len(self.partial_dkv_reduce_work_per_stage) > 1
        ):
            for partial_dkv_reduce_work in self.partial_dkv_reduce_work_per_stage[:-1]:
                partial_dkv_reduce_work.post_process_fn = lambda *args, **kwargs: None
                partial_dkv_reduce_work._work_done = True
            partial_local_dkv = self.partial_dkv_reduce_work_per_stage[
                -1
            ].wait_post_process(partial_local_dkv)
        else:
            for partial_dkv_reduce_work in self.partial_dkv_reduce_work_per_stage:
                partial_local_dkv = partial_dkv_reduce_work.wait_post_process(
                    partial_local_dkv
                )

        isolate_symm_dkv = (
            self._resolve_symm_direct_grad_dtype(kv_dtype, is_dkv=True) is not None
        )
        if self.concat_dkv:
            local_dkv = partial_local_dkv.to(kv_dtype)
            local_dk, local_dv = self._maybe_chunk(local_dkv, num_chunks=2)
        else:
            partial_dk, partial_dv = self._maybe_chunk(partial_local_dkv, num_chunks=2)
            local_dk = partial_dk.to(kv_dtype)
            local_dv = partial_dv.to(kv_dtype)
            if isolate_symm_dkv:
                if partial_dk.dtype == kv_dtype:
                    local_dk = local_dk.clone()
                if partial_dv.dtype == kv_dtype:
                    local_dv = local_dv.clone()
        if isolate_symm_dkv:
            grpcoll_buffer_mgr.get_symm_buffer(
                self.cp_group_gr, GrpCollBufferName.GroupReduceDefault
            ).mark_direct_output_pool_consumed()

        # wait for partial global dsink reduced
        global_dsink = self.partial_dsink_reduce_work.wait_post_process(
            partial_global_dsink
        )

        # maybe unflatten head groups of local dq/dkv
        local_dq, local_dk, local_dv = self._maybe_unflatten_local_dqkv_head_groups(
            local_dq=local_dq,
            local_dk=local_dk,
            local_dv=local_dv,
        )

        # reset the temporary work list
        self._reset_work_list()

        return local_dq, local_dk, local_dv, global_dsink

    def load_tensors_from_fwd(
        self, ctx
    ) -> tuple[
        torch.Tensor,
        FusedOrTupleTensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        FusedOrTupleTensor | None,
        torch.Tensor | None,
    ]:
        if self.save_last_stage_for_backward:
            if self.concat_kv:  # local kv is a fused tensor
                (
                    local_q,
                    local_kv,
                    local_out,
                    local_lse,
                    last_q,
                    last_kv,
                    global_sink,
                ) = ctx.saved_tensors
            else:  # local kv are tupled tensors
                (
                    local_q,
                    local_k,
                    local_v,
                    local_out,
                    local_lse,
                    last_q,
                    last_k,
                    last_v,
                    global_sink,
                ) = ctx.saved_tensors
                local_kv = (local_k, local_v)
                last_kv = (last_k, last_v)
        else:
            last_q, last_kv = None, None
            if self.concat_kv:  # local kv is a fused tensor
                local_q, local_kv, local_out, local_lse, global_sink = ctx.saved_tensors
            else:  # local kv are tupled tensors
                (
                    local_q,
                    local_k,
                    local_v,
                    local_out,
                    local_lse,
                    global_sink,
                ) = ctx.saved_tensors
                local_kv = (local_k, local_v)

        return local_q, local_kv, local_out, local_lse, last_q, last_kv, global_sink

    # ----------    common API   --------- #

    @property
    def deterministic(self) -> bool:
        return env.general.is_deterministic_mode_enable()

    @property
    def prefetch_stage_by_stage(self) -> bool:
        """
        NOTE:
        1. When CUDA_DEVICE_MAX_CONNECTIONS == 1, prefetch must be done stage-by-stage to avoid blocking
           the FFA forward/backward computation; otherwise only the last stage's prefetch can overlap with
           computation.
        2. When native grpcoll is enabled, prefetch must also be done stage-by-stage to avoid blocking
           the FFA forward/backward computation; otherwise only the last stage's prefetch can overlap with
           computation (unless allocating many grpcoll buffers, which is very memory intensive because each
           grpcoll_buffer's memory is managed separately).
        """
        return (
            env.comm.is_force_stage_by_stage_enable()
            or env.general.is_cuda_device_max_connections_one()
            or self.use_native_grpcoll
            or self.use_hier_symm_grpcoll
        )

    @property
    def kernel_backend(self) -> MagiAttentionKernelBackend:
        return env.general.kernel_backend()

    @property
    def is_hier_comm(self) -> bool:
        return env.comm.is_hierarchical_comm_enable()

    @property
    def use_hier_symm_grpcoll(self) -> bool:
        return (
            self.is_hier_comm
            and env.comm.native_grpcoll_impl() == NativeGrpCollImpl.SYMM
        )

    @property
    def use_native_grpcoll(self) -> bool:
        return env.comm.is_native_grpcoll_enable() and not self.is_hier_comm

    @property
    def use_symm_grpcoll(self) -> bool:
        return (
            env.comm.native_grpcoll_impl() == NativeGrpCollImpl.SYMM
            and not self.is_hier_comm
        )

    @property
    def fuse_asymmetric_kv_on_head_dim(self) -> bool:
        """True when asymmetric K/V (d_qk != d_v) must be concatenated along head_dim for comm."""
        return self.is_asymmetric_kv and not self.use_symm_grpcoll

    def _use_multigroup_asymmetric_kv(self, kv_dtype: torch.dtype) -> bool:
        if not self.is_asymmetric_kv or not self.use_symm_grpcoll:
            return False
        d_qk = self.comm_meta.head_dim
        d_v = self.comm_meta.head_dim_v
        assert d_v is not None
        eff_nhk = 1 if self.flatten_head_groups else self.comm_meta.num_heads_kv
        itemsize = kv_dtype.itemsize
        return (eff_nhk * d_qk * itemsize) % 16 == 0 and (
            eff_nhk * d_v * itemsize
        ) % 16 == 0

    def _should_fuse_asymmetric_kv_on_head_dim(self, kv_dtype: torch.dtype) -> bool:
        """True when asymmetric K/V (d_qk != d_v) must be concatenated along head_dim for comm."""
        return self.is_asymmetric_kv and not self._use_multigroup_asymmetric_kv(
            kv_dtype
        )

    def _is_symm_direct_deterministic(self, is_dkv: bool) -> bool:
        if self.deterministic or torch.are_deterministic_algorithms_enabled():
            return True
        args_list = (
            self.comm_meta.kv_group_collective_args_list
            if is_dkv
            else self.comm_meta.qo_group_collective_args_list
        )
        return any(
            arg is not None and arg.deterministic
            for arg in args_list[: self.overlap_degree]
        )

    def _resolve_symm_direct_grad_dtype(
        self,
        input_dtype: torch.dtype,
        is_dkv: bool,
    ) -> torch.dtype | None:
        if (
            not self.use_symm_grpcoll
            or self.skip_comm
            or self.no_overlap
            or self.overlap_degree <= 0
        ):
            return None
        if not is_dkv and not self.enable_qo_comm:
            return None
        if is_dkv and self._should_fuse_asymmetric_kv_on_head_dim(input_dtype):
            return None
        if self._is_symm_direct_deterministic(is_dkv=is_dkv):
            return None

        comm_dtype = self._maybe_hp_dtype(input_dtype, self.bwd_hp_reduce)
        if comm_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return None

        backend = self.kernel_backend
        if backend in (
            MagiAttentionKernelBackend.FFA,
            MagiAttentionKernelBackend.CUTEDSL,
        ):
            expected_local_dtype = self._maybe_hp_dtype(input_dtype, True)
        elif backend == MagiAttentionKernelBackend.FA4:
            expected_local_dtype = input_dtype
        elif backend in (
            MagiAttentionKernelBackend.SDPA,
            MagiAttentionKernelBackend.SDPA_OL,
        ):
            if input_dtype == torch.float32:
                expected_local_dtype = torch.float32
            else:
                # Active SDPA stages emit input_dtype while skipped stages may emit fp32,
                # so direct symmetric gradient pooling cannot assume uniform local dtypes.
                return None
        else:
            return None

        return comm_dtype if expected_local_dtype == comm_dtype else None

    def _alloc_symm_direct_dkv_views(
        self,
        k_shape: tuple[int, ...],
        v_shape: tuple[int, ...],
        dtype: torch.dtype,
        zero_init: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert int(v_shape[0]) == int(k_shape[0])
        dk_bytes = math.prod(k_shape) * dtype.itemsize
        dv_bytes = math.prod(v_shape) * dtype.itemsize
        dv_offset = _align_up_bytes(dk_bytes)
        min_bytes = max(1, dv_offset + dv_bytes)

        dkv_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.cp_group_gr, GrpCollBufferName.GroupReduceDefault
        )
        pool = dkv_buf.ensure_direct_output_pool(min_bytes)
        dk = pool[:dk_bytes].view(dtype).view(k_shape)
        dv = pool[dv_offset : dv_offset + dv_bytes].view(dtype).view(v_shape)
        if zero_init:
            dk.zero_()
            dv.zero_()
        return dk, dv

    def _alloc_symm_direct_dq_view(
        self,
        q_shape: tuple[int, ...],
        dtype: torch.dtype,
        zero_init: bool,
    ) -> torch.Tensor:
        dq_bytes = math.prod(q_shape) * dtype.itemsize
        min_bytes = max(1, dq_bytes)

        dq_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.cp_group_gr, GrpCollBufferName.GroupReduceQO
        )
        pool = dq_buf.ensure_direct_output_pool(min_bytes)
        dq = pool[:dq_bytes].view(dtype).view(q_shape)
        if zero_init:
            dq.zero_()
        return dq

    def _track_consumed_symm_result(self, work: WorkWithPostProcessFn) -> None:
        if isinstance(work, GrpCollSymmCastResult) and work.zero_copy:
            self._consumed_symm_results.append(work)

    def release_consumed_remote_tensors(self) -> None:
        if not self._consumed_symm_results:
            return
        pending = self._consumed_symm_results
        self._consumed_symm_results = []
        for res in pending:
            if not res.is_released:
                res.release()

    @staticmethod
    def _get_symm_handle(arg: GroupCollectiveArg) -> GrpCollSymmHandle:
        if isinstance(arg, SymmGroupCollectiveArg):
            return arg.symm_handle
        handle_dict = arg.to_group_cast_args().get("native_grpcoll_handle_dict")
        if isinstance(handle_dict, dict):
            handle = handle_dict.get("group_cast")
            if isinstance(handle, GrpCollSymmHandle):
                return handle
        raise RuntimeError(
            f"Expected SymmGroupCollectiveArg with pre-built GrpCollSymmHandle, got {type(arg).__name__}"
        )

    @staticmethod
    def _record_symm_req_bytes(
        req_bytes: dict[tuple[dist.ProcessGroup, GrpCollBufferName], int],
        grp: dist.ProcessGroup,
        buf_name: GrpCollBufferName,
        slot_bytes: int,
    ) -> None:
        key = (grp, buf_name)
        prev = req_bytes.get(key)
        if prev is None or slot_bytes > prev:
            req_bytes[key] = slot_bytes

    def _ensure_hier_symm_window_capacity(
        self,
        *,
        kv_dtype: torch.dtype,
        d_qk: int,
        d_v: int,
        eff_nhk: int,
        backend_emits_hp: bool,
        need_bwd: bool,
        req_bytes: dict[tuple[dist.ProcessGroup, GrpCollBufferName], int],
    ) -> None:
        d_kv = (d_qk + d_v) if self.is_asymmetric_kv else d_qk
        kv_cast_tb: tuple[int, ...] = (eff_nhk * d_kv * kv_dtype.itemsize,)

        for stage in range(self.overlap_degree):
            kv_arg = self.comm_meta.kv_group_collective_args_list[stage]
            assert isinstance(kv_arg, A2AVBasedGroupCollectiveArg)
            intra_group = kv_arg.intra_group
            cast_solver = kv_arg.to_group_cast_args()["hier_group_cast_meta_solver"]
            assert isinstance(cast_solver, HierGroupCastMetaSolver)

            for buf_name, handle in (
                (
                    GrpCollBufferName.GroupCastDefault,
                    cast_solver.symm_handle_pre_intra,
                ),
                (GrpCollBufferName.GroupCastQO, cast_solver.symm_handle_post_intra),
            ):
                gc_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
                    intra_group, buf_name
                )
                cast_plan, _ = gc_buf._get_or_compile_cast_plan(
                    handle=handle,
                    input_tb=kv_cast_tb,
                    num_heads=0,
                    lse_elem_bytes=0,
                )
                self._record_symm_req_bytes(
                    req_bytes, intra_group, buf_name, int(cast_plan.max_slot_bytes)
                )

        if need_bwd:
            dkv_comm_dtype = self._maybe_hp_dtype(kv_dtype, self.bwd_hp_reduce)
            remote_dkv_dtype = (
                self._maybe_hp_dtype(kv_dtype, backend_emits_hp)
                if self.bwd_hp_reduce
                else kv_dtype
            )

            dkv_in_tb: tuple[int, ...] = (eff_nhk * d_kv * remote_dkv_dtype.itemsize,)
            dkv_comm_tb: tuple[int, ...] = (eff_nhk * d_kv * dkv_comm_dtype.itemsize,)
            requires_dtype_cast = dkv_comm_dtype != remote_dkv_dtype

            for stage in range(self.overlap_degree):
                kv_arg = self.comm_meta.kv_group_collective_args_list[stage]
                assert isinstance(kv_arg, A2AVBasedGroupCollectiveArg)
                intra_group = kv_arg.intra_group
                reduce_solver = kv_arg.to_group_reduce_args()[
                    "hier_group_reduce_meta_solver"
                ]
                assert isinstance(reduce_solver, HierGroupReduceMetaSolver)

                for buf_name, handle in (
                    (
                        GrpCollBufferName.GroupReduceDefault,
                        reduce_solver.symm_handle_pre_intra,
                    ),
                    (
                        GrpCollBufferName.GroupReduceQO,
                        reduce_solver.symm_handle_post_intra,
                    ),
                ):
                    gr_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
                        intra_group, buf_name
                    )
                    reduce_plan, _ = gr_buf._get_or_compile_reduce_plan(
                        handle=handle,
                        input_tb=dkv_in_tb,
                        comm_tb=dkv_comm_tb,
                        output_tb=dkv_comm_tb,
                        num_heads=0,
                        lse_elem_bytes=0,
                        requires_dtype_cast=requires_dtype_cast,
                    )
                    self._record_symm_req_bytes(
                        req_bytes,
                        intra_group,
                        buf_name,
                        int(reduce_plan.max_slot_bytes),
                    )

        for (grp, buf_name), min_slot_bytes in req_bytes.items():
            grpcoll_buffer_mgr.get_symm_buffer(grp, buf_name).ensure_window_capacity(
                min_slot_bytes
            )

    def ensure_symm_window_capacity(
        self,
        local_q: torch.Tensor,
        local_k: torch.Tensor,
        local_v: torch.Tensor,
        global_sink: torch.Tensor | None = None,
        need_bwd: bool = False,
    ) -> None:
        """Pre-compile stage plans and size all active symmetric buffers before forward."""
        if (
            not (self.use_symm_grpcoll or self.use_hier_symm_grpcoll)
            or self.skip_comm
            or self.overlap_degree == 0
        ):
            return

        q_dtype = local_q.dtype
        kv_dtype = local_k.dtype
        d_qk = int(local_q.size(-1))
        d_v = int(local_v.size(-1))
        if self.flatten_head_groups:
            eff_nhq = self.comm_meta.num_heads_per_group
            eff_nhk = 1
        else:
            eff_nhq = int(local_q.size(1))
            eff_nhk = int(local_k.size(1))

        backend_emits_hp = self.kernel_backend in (
            MagiAttentionKernelBackend.FFA,
            MagiAttentionKernelBackend.CUTEDSL,
        )
        skipped_bwd_hp = self.kernel_backend != MagiAttentionKernelBackend.FA4

        req_bytes: dict[tuple[dist.ProcessGroup, GrpCollBufferName], int] = {}

        if self.use_hier_symm_grpcoll:
            self._ensure_hier_symm_window_capacity(
                kv_dtype=kv_dtype,
                d_qk=d_qk,
                d_v=d_v,
                eff_nhk=eff_nhk,
                backend_emits_hp=backend_emits_hp,
                need_bwd=need_bwd,
                req_bytes=req_bytes,
            )
            return

        fuse_asym_kv = self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype)

        def _kv_tb(dtype: torch.dtype) -> tuple[int, ...]:
            elem_bytes = dtype.itemsize
            if fuse_asym_kv:
                return (eff_nhk * (d_qk + d_v) * elem_bytes,)
            return (eff_nhk * d_qk * elem_bytes, eff_nhk * d_v * elem_bytes)

        kv_cast_tb = _kv_tb(kv_dtype)

        gc_def_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
            self.cp_group_gc, GrpCollBufferName.GroupCastDefault
        )
        for stage in range(self.overlap_degree):
            kv_handle = self._get_symm_handle(
                self.comm_meta.kv_group_collective_args_list[stage]
            )
            cast_plan, _ = gc_def_buf._get_or_compile_cast_plan(
                handle=kv_handle,
                input_tb=kv_cast_tb,
                num_heads=0,
                lse_elem_bytes=0,
            )
            self._record_symm_req_bytes(
                req_bytes,
                self.cp_group_gc,
                GrpCollBufferName.GroupCastDefault,
                int(cast_plan.max_slot_bytes),
            )

        if need_bwd:
            dkv_buf_name = GrpCollBufferName.GroupReduceDefault
            dkv_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
                self.cp_group_gr, dkv_buf_name
            )
            dkv_comm_dtype = self._maybe_hp_dtype(kv_dtype, self.bwd_hp_reduce)

            if self.no_overlap:
                merged_arg = self.calc_meta.merged_attn_arg
                host_bwd_skipped = merged_arg is not None and merged_arg.can_skip(
                    is_bwd=True
                )
                local_dkv_dtype = self._maybe_hp_dtype(
                    kv_dtype,
                    skipped_bwd_hp if host_bwd_skipped else backend_emits_hp,
                )
            elif self.save_tail_stage:
                local_dkv_dtype = self._maybe_hp_dtype(kv_dtype, skipped_bwd_hp)
            else:
                host_bwd_skipped = self.calc_meta.local_attn_arg.can_skip(is_bwd=True)
                local_dkv_dtype = self._maybe_hp_dtype(
                    kv_dtype,
                    skipped_bwd_hp if host_bwd_skipped else backend_emits_hp,
                )

            remote_dkv_dtype = self._maybe_hp_dtype(kv_dtype, backend_emits_hp)
            dkv_in_tb = _kv_tb(remote_dkv_dtype)
            dkv_comm_tb = _kv_tb(dkv_comm_dtype)
            dkv_out_tb = _kv_tb(local_dkv_dtype)
            dkv_requires_cast = dkv_comm_dtype != remote_dkv_dtype

            for stage in range(self.overlap_degree):
                kv_handle = self._get_symm_handle(
                    self.comm_meta.kv_group_collective_args_list[stage]
                )
                reduce_plan, _ = dkv_buf._get_or_compile_reduce_plan(
                    handle=kv_handle,
                    input_tb=dkv_in_tb,
                    comm_tb=dkv_comm_tb,
                    output_tb=dkv_out_tb,
                    num_heads=0,
                    lse_elem_bytes=0,
                    requires_dtype_cast=dkv_requires_cast,
                )
                self._record_symm_req_bytes(
                    req_bytes,
                    self.cp_group_gr,
                    dkv_buf_name,
                    int(reduce_plan.max_slot_bytes),
                )

            direct_dkv_dtype = self._resolve_symm_direct_grad_dtype(
                kv_dtype, is_dkv=True
            )
            if direct_dkv_dtype is not None:
                kv_handle_0 = self._get_symm_handle(
                    self.comm_meta.kv_group_collective_args_list[0]
                )
                max_kv_tokens = max(1, kv_handle_0.max_cast_in_tokens)
                dkv_pool_min_bytes = _align_up_bytes(
                    max_kv_tokens * eff_nhk * d_qk * direct_dkv_dtype.itemsize
                ) + _align_up_bytes(
                    max_kv_tokens * eff_nhk * d_v * direct_dkv_dtype.itemsize
                )
                dkv_buf.ensure_direct_output_pool(dkv_pool_min_bytes)

        if self.enable_qo_comm and not self.no_overlap:
            lse_elem_bytes = self._maybe_hp_dtype(q_dtype, True).itemsize
            gc_qo_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
                self.cp_group_gc, GrpCollBufferName.GroupCastQO
            )
            gr_qo_buf: SymmGrpCollBuffer = grpcoll_buffer_mgr.get_symm_buffer(
                self.cp_group_gr, GrpCollBufferName.GroupReduceQO
            )

            q_cast_tb = (eff_nhq * d_qk * q_dtype.itemsize,)
            host_fwd_skipped = self.calc_meta.local_attn_arg.can_skip(is_bwd=False)
            local_out_dtype = self._maybe_hp_dtype(
                q_dtype, True if host_fwd_skipped else backend_emits_hp
            )
            out_comm_dtype = self._maybe_hp_dtype(q_dtype, self.fwd_hp_reduce)
            out_elems = eff_nhq * d_v

            for stage in range(self.overlap_degree):
                qo_handle = self._get_symm_handle(
                    self.comm_meta.qo_group_collective_args_list[stage]
                )
                q_cast_plan, _ = gc_qo_buf._get_or_compile_cast_plan(
                    handle=qo_handle,
                    input_tb=q_cast_tb,
                    num_heads=0,
                    lse_elem_bytes=0,
                )
                self._record_symm_req_bytes(
                    req_bytes,
                    self.cp_group_gc,
                    GrpCollBufferName.GroupCastQO,
                    int(q_cast_plan.max_slot_bytes),
                )

                stage_fwd_skipped = self.calc_meta.remote_attn_args_list[
                    stage
                ].can_skip(is_bwd=False)
                remote_out_dtype = self._maybe_hp_dtype(
                    q_dtype, True if stage_fwd_skipped else backend_emits_hp
                )
                out_reduce_plan, _ = gr_qo_buf._get_or_compile_reduce_plan(
                    handle=qo_handle,
                    input_tb=(out_elems * remote_out_dtype.itemsize,),
                    comm_tb=(out_elems * out_comm_dtype.itemsize,),
                    output_tb=(out_elems * local_out_dtype.itemsize,),
                    num_heads=eff_nhq,
                    lse_elem_bytes=lse_elem_bytes,
                    requires_dtype_cast=(out_comm_dtype != remote_out_dtype),
                )
                self._record_symm_req_bytes(
                    req_bytes,
                    self.cp_group_gr,
                    GrpCollBufferName.GroupReduceQO,
                    int(out_reduce_plan.max_slot_bytes),
                )

            if need_bwd:
                qo_do_cast_tb = (
                    eff_nhq * d_qk * q_dtype.itemsize,
                    eff_nhq * d_v * q_dtype.itemsize,
                    eff_nhq * d_v * q_dtype.itemsize,
                )
                host_qo_bwd_skipped = self.calc_meta.local_attn_arg.can_skip(
                    is_bwd=True
                )
                local_dq_dtype = self._maybe_hp_dtype(
                    q_dtype,
                    skipped_bwd_hp if host_qo_bwd_skipped else backend_emits_hp,
                )
                dq_comm_dtype = self._maybe_hp_dtype(q_dtype, self.bwd_hp_reduce)
                remote_dq_dtype = self._maybe_hp_dtype(q_dtype, backend_emits_hp)
                dq_elems = eff_nhq * d_qk
                dq_in_tb = (dq_elems * remote_dq_dtype.itemsize,)
                dq_comm_tb = (dq_elems * dq_comm_dtype.itemsize,)
                dq_out_tb = (dq_elems * local_dq_dtype.itemsize,)
                dq_requires_cast = dq_comm_dtype != remote_dq_dtype

                for stage in range(self.overlap_degree):
                    qo_handle = self._get_symm_handle(
                        self.comm_meta.qo_group_collective_args_list[stage]
                    )
                    qo_do_plan, _ = gc_qo_buf._get_or_compile_cast_plan(
                        handle=qo_handle,
                        input_tb=qo_do_cast_tb,
                        num_heads=eff_nhq,
                        lse_elem_bytes=lse_elem_bytes,
                    )
                    self._record_symm_req_bytes(
                        req_bytes,
                        self.cp_group_gc,
                        GrpCollBufferName.GroupCastQO,
                        int(qo_do_plan.max_slot_bytes),
                    )

                    dq_reduce_plan, _ = gr_qo_buf._get_or_compile_reduce_plan(
                        handle=qo_handle,
                        input_tb=dq_in_tb,
                        comm_tb=dq_comm_tb,
                        output_tb=dq_out_tb,
                        num_heads=0,
                        lse_elem_bytes=0,
                        requires_dtype_cast=dq_requires_cast,
                    )
                    self._record_symm_req_bytes(
                        req_bytes,
                        self.cp_group_gr,
                        GrpCollBufferName.GroupReduceQO,
                        int(dq_reduce_plan.max_slot_bytes),
                    )

                direct_dq_dtype = self._resolve_symm_direct_grad_dtype(
                    q_dtype, is_dkv=False
                )
                if direct_dq_dtype is not None:
                    qo_handle_0 = self._get_symm_handle(
                        self.comm_meta.qo_group_collective_args_list[0]
                    )
                    max_qo_tokens = max(1, qo_handle_0.max_cast_in_tokens)
                    dq_pool_min_bytes = _align_up_bytes(
                        max_qo_tokens * eff_nhq * d_qk * direct_dq_dtype.itemsize
                    )
                    gr_qo_buf.ensure_direct_output_pool(dq_pool_min_bytes)

        for (grp, buf_name), min_slot_bytes in req_bytes.items():
            grpcoll_buffer_mgr.get_symm_buffer(grp, buf_name).ensure_window_capacity(
                min_slot_bytes
            )

    @property
    def enable_qo_comm(self) -> bool:
        return env.comm.is_qo_comm_enable()

    @property
    def flatten_head_groups(self) -> bool:
        return env.general.is_flatten_head_groups_enable()

    @property
    def hp_dtype(self) -> torch.dtype:
        return torch.float32

    @property
    def fwd_sm_margin(self) -> int:
        """
        Get the forward sm_margin reserved for communication.

        1. When native grpcoll is enabled, a kernel barrier guarantees the correct ordering
           between communication and compute kernels, so no additional sm_margin is required;
           return 0.
        2. Otherwise, return the saved sm_margin for communication to allow communication to
           properly overlap with computation.
        """
        if self.use_native_grpcoll:
            return 0
        else:
            return env.comm.ffa_fwd_sm_margin_save_for_comm()

    @property
    def bwd_sm_margin(self) -> int:
        """
        Get the backward sm_margin reserved for communication.

        1. When native grpcoll is enabled, a kernel barrier guarantees the correct ordering
           between communication and compute kernels, so no additional sm_margin is required;
           return 0.
        2. Otherwise, return the saved sm_margin for communication to allow communication to
           properly overlap with computation.
        """

        if self.use_native_grpcoll:
            return 0
        else:
            return env.comm.ffa_bwd_sm_margin_save_for_comm()

    @property
    def fwd_hp_reduce(self) -> bool:
        return env.comm.is_fwd_high_precision_reduce_enable()

    @property
    def bwd_hp_reduce(self) -> bool:
        return env.comm.is_bwd_high_precision_reduce_enable()

    @property
    def fwd_local_out_lp_init(self) -> bool:
        return (
            self.enable_qo_comm
            and not self.use_native_grpcoll
            and not self.fwd_hp_reduce
        )

    @property
    def bwd_local_dkv_lp_init(self) -> bool:
        return not self.use_native_grpcoll and not self.bwd_hp_reduce

    @property
    def bwd_local_dq_lp_init(self) -> bool:
        return (
            self.enable_qo_comm
            and not self.use_native_grpcoll
            and not self.bwd_hp_reduce
        )

    @property
    def dsink_reduce_op(self) -> ReduceOp | None:
        return {
            "none": None,
            "sum": ReduceOp.SUM,
            "avg": ReduceOp.AVG,
        }[env.comm.dsink_all_reduce_op()]

    @property
    def fwd_kernel_barrier_fetch_target(self) -> int:
        """The target number the kernel barrier should wait for during forward fetch"""
        if self.cp_group_gc.size() == 1 or not self.use_native_grpcoll:
            return 0

        if self.enable_qo_comm:
            return 2

        return 1

    @property
    def fwd_kernel_barrier_reduce_target(self) -> int:
        """The target number the kernel barrier should wait for during forward reduce"""
        if self.cp_group_gc.size() == 1 or not self.use_native_grpcoll:
            return 0

        if self.enable_qo_comm:
            return 1

        return 0

    @property
    def bwd_kernel_barrier_fetch_target(self) -> int:
        """The target number the kernel barrier should wait for during backward fetch"""
        if self.cp_group_gc.size() == 1 or not self.use_native_grpcoll:
            return 0

        if self.enable_qo_comm:
            return 2

        return 1

    @property
    def bwd_kernel_barrier_reduce_target(self) -> int:
        """The target number the kernel barrier should wait for during backward reduce"""
        if self.cp_group_gc.size() == 1 or not self.use_native_grpcoll:
            return 0

        if self.enable_qo_comm:
            return 2

        return 1

    @property
    def save_tail_stage(self) -> bool:
        """Whether save last stage for bwd to overlap last reduce kernel"""
        return (
            env.general.dist_attn_backward_hide_tail_reduce()
            and self.overlap_degree > 0
        )

    def is_host_stage(self, overlap_stage: int | None) -> bool:
        """
        Check if the given overlap stage is the host stage
        """
        return overlap_stage is None

    def is_last_remote_stage(self, overlap_stage: int | None) -> bool:
        """
        Check if the given overlap stage is the last remote stage
        """
        return self.get_next_stage(overlap_stage) == self.overlap_degree

    def is_first_remote_stage(self, overlap_stage: int) -> bool:
        """
        Check if the given overlap stage is the first remote stage
        """
        return overlap_stage == 0

    def is_penultimate_stage(self, overlap_stage: int | None) -> bool:
        """
        Check if the given overlap stage is the penultimate stage
        """
        return self.get_next_stage(overlap_stage) == self.overlap_degree - 1

    def get_next_stage(self, overlap_stage: int | None) -> int:
        """
        Get the next overlap stage
        """
        return 0 if overlap_stage is None else overlap_stage + 1

    def get_curr_remote_stage(self, overlap_stage: int | None) -> int:
        """
        Get the current remote overlap stage
        mostly to avoid mypy typing error
        """
        assert not self.is_host_stage(
            overlap_stage
        ), "The overlap_stage is None, thus the current stage is the host stage."
        return self.get_next_stage(overlap_stage) - 1

    # ----------    internal API   --------- #

    def _check_forward_args(
        self,
        sink: torch.Tensor | None,
        return_max_logits: bool,
    ) -> None:
        """Validate call-wide options before fetching tensors or launching kernels."""
        if return_max_logits:
            assert (
                self.kernel_backend != MagiAttentionKernelBackend.FA4
            ), "FA4 backend does not support return max logits"
        if self.flatten_head_groups:
            assert sink is None, "Flattening head groups is incompatible with attn sink"
            assert (
                not return_max_logits
            ), "Flattening head groups is incompatible with return_max_logits"
        if self.no_overlap and not self.skip_comm:
            assert self.overlap_degree == 1, (
                "no_overlap mode requires overlap_degree==1 (from CommMeta), "
                f"but got {self.overlap_degree=}"
            )
            assert not self.enable_qo_comm, "no_overlap mode does not support qo_comm"

    def _launch_attn_fwd_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor | None,
        out_acc: torch.Tensor | None,
        lse_acc: torch.Tensor | None,
        max_logits_acc: torch.Tensor | None,
        attn_arg: AttnArg,
        softmax_scale: float,
        softcap: float,
        is_host_stage: bool,
        return_max_logits: bool = False,
    ) -> tuple[torch.Tensor, AttnForwardMeta]:
        backend = self.kernel_backend
        nvtx.start(attn_arg.get_nvtx_event_name(is_bwd=False))
        match backend:
            case MagiAttentionKernelBackend.SDPA_OL:
                partial_out, meta = sdpa_online_fwd(
                    q=q,
                    k=k,
                    v=v,
                    sink=sink if is_host_stage else None,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                    return_max_logits=return_max_logits,
                )
                if return_max_logits and max_logits_acc is not None:
                    assert meta.max_logits is not None
                    torch.maximum(max_logits_acc, meta.max_logits, out=max_logits_acc)
                    meta.max_logits = max_logits_acc
            case MagiAttentionKernelBackend.SDPA:
                partial_out, meta = sdpa_fwd(
                    q=q,
                    k=k,
                    v=v,
                    sink=sink if is_host_stage else None,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                    return_max_logits=return_max_logits,
                )
                if return_max_logits and max_logits_acc is not None:
                    assert meta.max_logits is not None
                    torch.maximum(max_logits_acc, meta.max_logits, out=max_logits_acc)
                    meta.max_logits = max_logits_acc
            case MagiAttentionKernelBackend.FA4:
                partial_out, partial_lse = fa4_fwd(
                    q=q,
                    k=k,
                    v=v,
                    # NOTE: sink token needs to be applied only once
                    # thus we only apply it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                )
                meta = AttnForwardMeta(lse=partial_lse, max_logits=None)
            case MagiAttentionKernelBackend.CUTEDSL:
                partial_out, partial_lse, partial_max_logits = cutedsl_fwd(
                    q=q,
                    k=k,
                    v=v,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    # NOTE: sink token needs to be applied only once
                    # thus we only apply it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    sm_margin=self.fwd_sm_margin,
                    return_max_logits=return_max_logits,
                    max_logits=max_logits_acc,  # directly reduce to max_logits_acc
                )
                meta = AttnForwardMeta(lse=partial_lse, max_logits=partial_max_logits)
            case MagiAttentionKernelBackend.FFA:
                partial_out, meta = _flex_flash_attn_forward(
                    q=q,
                    k=k,
                    v=v,
                    # NOTE: sink token needs to be applied only once
                    # thus we only apply it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    sink_layout="sh",
                    out=out_acc,  # directly reduce to out_acc
                    lse=lse_acc,  # directly reduce to lse_acc
                    **attn_arg.to_ffa_args(is_bwd=False),
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    # NOTE: always use high-precision for the partial out,
                    # to reduce the error caused by the out/lse correction
                    out_type=self.hp_dtype,
                    # NOTE: when using accumulative buffer, we need to always enable atomic reduction
                    # unless it is the first call when accumulative buffer is still None
                    disable_fwd_atomic_reduction=(
                        attn_arg.disable_fwd_atomic_reduction and out_acc is None
                    ),
                    deterministic=self.deterministic,
                    sm_margin=self.fwd_sm_margin,
                    # optional args below mainly for sparse attn
                    ref_block_size=None,
                    max_outer_range_width=None,
                    range_merge=env.general.is_range_merge_enable(),
                    swap_ab=False,
                    pack_gqa=False,
                    block_sparse=False,
                    index_sparse=False,
                    return_max_logits=return_max_logits,
                    max_logits=max_logits_acc,  # directly reduce to max_logits_acc
                )
            case _:
                raise ValueError(f"Unsupported attention backend: {backend}")
        nvtx.stop()

        return partial_out, meta

    def _launch_attn_bwd_kernel(
        self,
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        lse: torch.Tensor,
        sink: torch.Tensor | None,
        dq_acc: torch.Tensor | None,
        attn_arg: AttnArg,
        softmax_scale: float,
        softcap: float,
        is_host_stage: bool,
    ) -> tuple[torch.Tensor, FusedOrTupleTensor, torch.Tensor | None]:
        backend = self.kernel_backend
        direct_dkv_dtype = (
            self._resolve_symm_direct_grad_dtype(k.dtype, is_dkv=True)
            if (is_host_stage and not self.save_tail_stage)
            else None
        )
        direct_dq_dtype = (
            self._resolve_symm_direct_grad_dtype(q.dtype, is_dkv=False)
            if is_host_stage
            else None
        )
        nvtx.start(attn_arg.get_nvtx_event_name(is_bwd=True))
        match backend:
            case MagiAttentionKernelBackend.SDPA_OL:
                partial_dq, partial_dk, partial_dv, partial_dsink = sdpa_online_bwd(
                    do=do,
                    q=q,
                    k=k,
                    v=v,
                    sink=sink if is_host_stage else None,
                    o=o,
                    lse=lse,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                )
            case MagiAttentionKernelBackend.SDPA:
                partial_dq, partial_dk, partial_dv, partial_dsink = sdpa_bwd(
                    do=do,
                    q=q,
                    k=k,
                    v=v,
                    sink=sink if is_host_stage else None,
                    o=o,
                    lse=lse,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                )
            case MagiAttentionKernelBackend.FA4:
                partial_dq, partial_dk, partial_dv, partial_dsink = fa4_bwd(
                    do=do,
                    q=q,
                    k=k,
                    v=v,
                    # NOTE: dsink should be computed only once
                    # thus we only compute it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    o=o,
                    lse=lse,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    sink_layout="sh",
                    deterministic=self.deterministic,
                )
            case MagiAttentionKernelBackend.CUTEDSL:
                eff_dq_acc = (
                    self._alloc_symm_direct_dq_view(
                        q.shape, dtype=direct_dq_dtype, zero_init=True
                    )
                    if direct_dq_dtype is not None
                    else dq_acc
                )
                partial_dq, partial_dk, partial_dv, partial_dsink = cutedsl_bwd(
                    do=do,
                    q=q,
                    k=k,
                    v=v,
                    o=o,
                    lse=lse,
                    attn_arg=attn_arg,
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    dq_acc=eff_dq_acc,  # directly reduce to dq_acc
                    # NOTE: dsink should be computed only once
                    # thus we only compute it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    sm_margin=self.bwd_sm_margin,
                )
            case MagiAttentionKernelBackend.FFA:
                assert k.shape == v.shape, (
                    "The fused dKV buffer requires symmetric K/V shapes, "
                    f"but got {k.shape=} and {v.shape=}."
                )
                if direct_dkv_dtype is not None:
                    partial_dk, partial_dv = self._alloc_symm_direct_dkv_views(
                        k.shape,
                        v.shape,
                        dtype=direct_dkv_dtype,
                        zero_init=True,
                    )
                else:
                    dkv_shape = (k.shape[0] * 2, *k.shape[1:])
                    # init partial_dkv buffer
                    # NOTE: we initial partial dkv and chunk to dk, dv to avoid concat them back before return
                    # and we need to zero-initialize partial_dkv since it needs to be reduced
                    partial_dkv = torch.zeros(
                        dkv_shape,
                        dtype=self.hp_dtype,
                        device=k.device,
                    )
                    partial_dk, partial_dv = self._maybe_chunk(
                        partial_dkv, num_chunks=2
                    )
                eff_dq_acc = (
                    self._alloc_symm_direct_dq_view(
                        q.shape, dtype=direct_dq_dtype, zero_init=True
                    )
                    if direct_dq_dtype is not None
                    else dq_acc
                )
                (
                    partial_dq,
                    partial_dk,
                    partial_dv,
                    partial_dsink,
                ) = _flex_flash_attn_backward(
                    dout=do,
                    q=q,
                    k=k,
                    v=v,
                    # NOTE: dsink should be computed only once
                    # thus we only compute it at the host stage if not skipped
                    sink=sink if is_host_stage else None,
                    sink_layout="sh",
                    out=o,
                    lse=lse,
                    dq=eff_dq_acc,  # directly reduce to dq_acc
                    dk=partial_dk,
                    dv=partial_dv,
                    dsink=None,  # let kernel initialize dsink if required
                    **attn_arg.to_ffa_args(is_bwd=True),
                    softmax_scale=softmax_scale,
                    softcap=softcap,
                    # NOTE: always use high precision for the partial dq, dkv
                    # to reduce the error caused by the atomic reduction inside the kernel
                    dq_type=self.hp_dtype,
                    dk_type=self.hp_dtype,
                    dv_type=self.hp_dtype,
                    disable_bwd_dkv_atomic_reduction=attn_arg.disable_bwd_dkv_atomic_reduction,
                    disable_bwd_dq_atomic_reduction=False,
                    deterministic=self.deterministic,
                    sm_margin=self.bwd_sm_margin,
                    # optional args below mainly for sparse attn
                    range_merge=env.general.is_range_merge_enable(),
                    bwd_inner_loop_k=False,
                    cat_gqa=env.general.is_cat_gqa_enable(),
                )
            case _:
                raise ValueError(f"Unsupported attention backend: {backend}")
        if direct_dq_dtype is not None and backend not in (
            MagiAttentionKernelBackend.FFA,
            MagiAttentionKernelBackend.CUTEDSL,
        ):
            assert (
                partial_dq.dtype == direct_dq_dtype
            ), f"Expected host-stage partial_dq dtype {direct_dq_dtype}, got {partial_dq.dtype}"
            symm_dq = self._alloc_symm_direct_dq_view(
                q.shape, dtype=direct_dq_dtype, zero_init=False
            )
            symm_dq.copy_(partial_dq)
            partial_dq = symm_dq
        if direct_dkv_dtype is not None and backend != MagiAttentionKernelBackend.FFA:
            assert (
                partial_dk.dtype == direct_dkv_dtype
                and partial_dv.dtype == direct_dkv_dtype
            ), (
                f"Expected host-stage partial_dk/dv dtype {direct_dkv_dtype}, "
                f"got {partial_dk.dtype}/{partial_dv.dtype}"
            )
            symm_dk, symm_dv = self._alloc_symm_direct_dkv_views(
                k.shape, v.shape, dtype=direct_dkv_dtype, zero_init=False
            )
            symm_dk.copy_(partial_dk)
            symm_dv.copy_(partial_dv)
            partial_dk, partial_dv = symm_dk, symm_dv
        if self.concat_dkv:
            partial_dkv = torch.cat((partial_dk, partial_dv), dim=0)
        else:  # make partial_dkv tupled tensors
            partial_dkv = (partial_dk, partial_dv)
        if partial_dsink is not None:
            # NOTE: make sure the partial_dsink is contiguous before communication
            partial_dsink = partial_dsink.contiguous()
        nvtx.stop()

        return partial_dq, partial_dkv, partial_dsink

    @nvtx.instrument
    def _fetch_remote_kv(
        self,
        local_kv: FusedOrTupleTensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
        zero_copy: bool = False,
        input_ready_event: torch.cuda.Event | None = None,
    ) -> WorkWithBuffer:
        """
        Fetch remote kv buffer from other ranks to local for the given overlap stage,
        and return the corresponding work and buffer

        Args:
            local_kv (FusedOrTupleTensor): the local kv fused or tupled tensor
            overlap_stage (int): current overlap stage

        Returns:
            WorkWithBuffer:
                remote_kv_work (WorkWithPostProcessFn):
                    communication handle, used to wait for communication completion
                remote_kv_buffer (FusedOrTupleTensor,): remote kv buffer

        Shape:
            local_kv: [num_tokens_kv_local*2, num_heads_kv, head_dim]
            remote_kv_buffer: [num_tokens_kv_remote_i*2, num_heads_kv, head_dim],
                for i = 0, 1, ..., overlap_degree - 1
        """

        # MLA-style asymmetric K/V (d_qk != d_v): concat K and V along the
        # head_dim (last) axis to form a single fused tensor of shape
        # [seqlen, h, d_k + d_v]. The comm primitive still partitions dim 0
        # (tokens) just like the symmetric fused path, so the rest of the
        # function flows through the existing fused-buffer logic — only the
        # entry (cat), the comm args (packed_times=1 — pre-baked in CommMeta),
        # and the returned work (split-on-receive) differ.
        kv_dtype = (
            local_kv.dtype if isinstance(local_kv, torch.Tensor) else local_kv[0].dtype
        )
        asymmetric_kv = self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype)
        if asymmetric_kv:
            assert (
                isinstance(local_kv, tuple) and len(local_kv) == 2
            ), "asymmetric K/V path expects a (K, V) tuple input"
            asym_d_k = local_kv[0].shape[-1]
            local_kv = torch.cat(local_kv, dim=-1)  # cat-on-last-dim is contiguous

        # The fused-buffer path covers both the symmetric concat_kv=True case
        # and the asymmetric cat-on-feature case.
        is_fused = self.concat_kv or asymmetric_kv

        # Prepare the meta info
        if is_fused:
            _, num_heads, head_dim = local_kv.shape
            dtype = local_kv.dtype
            device = local_kv.device
        else:
            _, num_heads, head_dim = local_kv[0].shape
            dtype = local_kv[0].dtype
            device = local_kv[0].device

        # Get the group-cast args for kv. CommMeta has already baked the right
        # packed_times into kv_group_collective_args_list and the corresponding
        # num_remote_kv_tokens_per_stage entry:
        #   - symmetric K/V: packed_times=2 (K + V along seqlen)
        #   - asymmetric K/V (MLA, d_qk != d_v): packed_times=1 (K, V fused
        #     along head_dim for non-symm backends; native 2-group for symm)
        group_cast_arg = self.comm_meta.kv_group_collective_args_list[overlap_stage]
        group_cast_kwargs = group_cast_arg.to_group_cast_args()
        remote_kv_seqlen = self.comm_meta.num_remote_kv_tokens_per_stage[overlap_stage]

        # Init remote kv buffer
        remote_kv_buffer: FusedOrTupleTensor | None
        if zero_copy:
            remote_kv_buffer = None
        elif not is_fused and self.is_asymmetric_kv:
            assert isinstance(local_kv, tuple) and len(local_kv) == 2
            remote_kv_buffer = (
                torch.empty(
                    (remote_kv_seqlen, *local_kv[0].shape[1:]),
                    dtype=local_kv[0].dtype,
                    device=device,
                ),
                torch.empty(
                    (remote_kv_seqlen, *local_kv[1].shape[1:]),
                    dtype=local_kv[1].dtype,
                    device=device,
                ),
            )
        else:
            if not self.concat_kv and not asymmetric_kv:
                # Symmetric tuple path (e.g. native grpcoll): allocate once with
                # the doubled seqlen, then chunk into K/V views below.
                remote_kv_seqlen *= 2
            remote_kv_buffer = torch.empty(
                remote_kv_seqlen,
                num_heads,
                head_dim,
                dtype=dtype,
                device=device,
            )

            if not is_fused:
                remote_kv_buffer = self._maybe_chunk(remote_kv_buffer, num_chunks=2)

        nvtx.start(
            self._grpcoll_nvtx_event_name(
                "group_cast",
                input=local_kv,
                output=remote_kv_buffer,
                comm_tokens=group_cast_arg.group_cast_comm_tokens,
                rdma_tokens=group_cast_kwargs.get("internode_output_seqlen", 0),
            )
        )
        remote_kv_work = group_cast(
            input=local_kv,
            output=remote_kv_buffer,
            **group_cast_kwargs,
            group=self.cp_group_gc,
            async_op=True,
            zero_copy=zero_copy,
            buffer_name=buffer_name,
            kernel_barrier=kernel_barrier if self.use_native_grpcoll else None,
            input_ready_event=input_ready_event
            if (self.use_symm_grpcoll and not asymmetric_kv)
            else None,
        )
        nvtx.stop()

        # For asymmetric: wrap the work so wait_post_process splits the fused
        # buffer back into a (remote_k, remote_v) tuple along the head_dim.
        # We hijack the post_process_fn chain on the same underlying work; no
        # extra class needed.
        if asymmetric_kv:
            inner_pp = remote_kv_work.post_process_fn

            def _split_post_process(buf, _inner=inner_pp, _dk=asym_d_k):
                ready = _inner(buf)
                return ready[..., :_dk].contiguous(), ready[..., _dk:].contiguous()

            remote_kv_work.post_process_fn = _split_post_process
        elif not is_fused and self.use_symm_grpcoll:
            inner_pp = remote_kv_work.post_process_fn

            def _tuple_kv_post_process(buf, _inner=inner_pp):
                ready = _inner(buf)
                return tuple(ready) if isinstance(ready, list) else ready

            remote_kv_work.post_process_fn = _tuple_kv_post_process

        return remote_kv_work, remote_kv_buffer

    @nvtx.instrument
    def _fetch_remote_q(
        self,
        local_q: torch.Tensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
        zero_copy: bool = False,
        input_ready_event: torch.cuda.Event | None = None,
    ) -> WorkWithBuffer:
        """
        Fetch remote q buffer from other ranks to local for the given overlap stage,
        and return the corresponding work and buffer

        Args:
            local_q (torch.Tensor): the local q tensor
            overlap_stage (int): current overlap stage

        Returns:
            WorkWithBuffer:
                remote_q_work (WorkWithPostProcessFn):
                    communication handle, used to wait for communication completion
                remote_q_buffer (torch.Tensor): remote q buffer

        Shape:
            local_q: [num_tokens_q_local, num_heads_q, head_dim]
            remote_q_buffer: [num_tokens_q_remote_i, num_heads_q, head_dim],
                for i = 0, 1, ..., overlap_degree - 1
        """

        remote_q_buffer: torch.Tensor | None
        if not self.enable_qo_comm:
            remote_q_buffer = local_q
            remote_q_work = WorkWithPostProcessFn(post_process_fn=lambda x: x)
            return remote_q_work, remote_q_buffer

        _, num_heads, head_dim = local_q.shape

        # Get the group-cast args for q
        group_cast_arg = self.comm_meta.qo_group_collective_args_list[overlap_stage]
        group_cast_kwargs = group_cast_arg.to_group_cast_args()
        remote_q_seqlen = self.comm_meta.num_remote_qo_tokens_per_stage[overlap_stage]

        # Init remote q buffer
        if zero_copy:
            remote_q_buffer = None
        else:
            remote_q_buffer = torch.empty(
                remote_q_seqlen,
                num_heads,
                head_dim,
                dtype=local_q.dtype,
                device=local_q.device,
            )

        nvtx.start(
            self._grpcoll_nvtx_event_name(
                "group_cast",
                input=local_q,
                output=remote_q_buffer,
                comm_tokens=group_cast_arg.group_cast_comm_tokens,
                rdma_tokens=group_cast_kwargs.get("internode_output_seqlen", 0),
            )
        )
        remote_q_work = group_cast(
            input=local_q,
            output=remote_q_buffer,
            **group_cast_kwargs,
            group=self.cp_group_gc,
            async_op=True,
            zero_copy=zero_copy,
            buffer_name=buffer_name,
            kernel_barrier=kernel_barrier if self.use_native_grpcoll else None,
            input_ready_event=input_ready_event if self.use_symm_grpcoll else None,
        )
        nvtx.stop()

        return remote_q_work, remote_q_buffer

    @nvtx.instrument
    def _fetch_remote_qo_do_lse(
        self,
        local_qo_do: FusedOrTupleTensor,
        local_lse: torch.Tensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
        zero_copy: bool = False,
        input_ready_event: torch.cuda.Event | None = None,
    ) -> WorkWithBuffer:
        """
        Fetch remote q, o, do, lse buffer from other ranks to local for the given overlap stage,
        and return the corresponding work and buffer

        Args:
            local_qo_do (FusedOrTupleTensor): the local q, o, do (fused or tupled) tensor
            local_lse (torch.Tensor): the local lse tensor
            overlap_stage (int): current overlap stage

        Returns:
            WorkWithBuffer:
                remote_qo_do_lse_work (WorkWithPostProcessFn):
                    communication handle, used to wait for communication completion
                remote_qo_do_lse_buffer:
                    - remote_qo_do_buffer (FusedOrTupleTensor): remote q, o, do buffer
                    - remote_lse_buffer (torch.Tensor): remote lse buffer

        Shape:
            local_qo_do: [num_tokens_qo_do_local*3, num_heads_q, head_dim]
            local_lse: [num_tokens_q_local, num_heads_q]
            remote_qo_do_lse_buffer:
                - remote_qo_do_buffer: [num_tokens_q_remote_i*3, num_heads_q, head_dim],
                    for i = 0, 1, ..., overlap_degree - 1
                - remote_lse_buffer: [num_tokens_q_remote_i, num_heads_q],
                    for i = 0, 1, ..., overlap_degree - 1
        """

        if not self.enable_qo_comm:
            remote_qo_do_lse_buffer = (local_qo_do, local_lse)
            remote_qo_do_lse_work = WorkWithPostProcessFn(
                post_process_fn=lambda x: x  # take q,o,do,lse and return q,o,do,lse
            )
            return remote_qo_do_lse_work, remote_qo_do_lse_buffer

        # Prepare the meta info
        if self.concat_qo_do:  # local_qo_do is a fused tensor
            _, num_heads, head_dim = local_qo_do.shape
            dtype = local_qo_do.dtype
            device = local_qo_do.device
        else:  # local_qo_do are tupled tensors
            _, num_heads, head_dim = local_qo_do[0].shape
            dtype = local_qo_do[0].dtype
            device = local_qo_do[0].device

        if self.use_native_grpcoll:
            assert (
                not self.concat_qo_do
            ), "Only support native grpcoll without concating q,o,do"

            # Get the group-cast args
            group_cast_arg = self.comm_meta.qo_group_collective_args_list[overlap_stage]
            group_cast_kwargs = group_cast_arg.to_group_cast_args()
            remote_lse_seqlen = self.comm_meta.num_remote_qo_tokens_per_stage[
                overlap_stage
            ]
            remote_qo_do_seqlen = remote_lse_seqlen * 3

            remote_lse_buffer: torch.Tensor | None
            remote_qo_do_buffer: FusedOrTupleTensor | None
            if zero_copy:
                remote_lse_buffer = None
                remote_qo_do_buffer = None
            else:
                # Init remote lse buffer
                remote_lse_buffer = torch.empty(
                    (remote_lse_seqlen, num_heads),
                    dtype=self._maybe_hp_dtype(
                        dtype, need_hp_dtype=True
                    ),  # lse always in high-precision
                    device=device,
                )

                # Init remote qo_do buffers
                if self.is_asymmetric_kv:
                    assert isinstance(local_qo_do, tuple) and len(local_qo_do) == 3
                    remote_qo_do_buffer = tuple(
                        torch.empty(
                            (remote_lse_seqlen, *t.shape[1:]),
                            dtype=t.dtype,
                            device=device,
                        )
                        for t in local_qo_do
                    )
                else:
                    remote_qo_do_buffer = torch.empty(
                        (remote_qo_do_seqlen, num_heads, head_dim),
                        dtype=dtype,
                        device=device,
                    )
                    remote_qo_do_buffer = self._maybe_chunk(
                        remote_qo_do_buffer, num_chunks=3
                    )

            nvtx.start(
                self._grpcoll_nvtx_event_name(
                    "group_cast",
                    input=local_qo_do,
                    output=remote_qo_do_buffer,
                    comm_tokens=group_cast_arg.group_cast_comm_tokens,
                    rdma_tokens=group_cast_kwargs.get("internode_output_seqlen", 0),
                    input_lse=local_lse,
                    output_lse=remote_lse_buffer,
                )
            )
            remote_qo_do_lse_work = group_cast(
                input=local_qo_do,
                output=remote_qo_do_buffer,
                **group_cast_kwargs,
                group=self.cp_group_gc,
                async_op=True,
                cast_lse=True,
                input_lse=local_lse,
                output_lse=remote_lse_buffer,
                zero_copy=zero_copy,
                buffer_name=buffer_name,
                kernel_barrier=kernel_barrier,
                input_ready_event=input_ready_event if self.use_symm_grpcoll else None,
            )
            nvtx.stop()

            if self.use_symm_grpcoll:
                inner_pp = remote_qo_do_lse_work.post_process_fn

                def _tuple_qo_do_post_process(buf, _inner=inner_pp):
                    ready_qo_do, ready_lse = _inner(buf)
                    if isinstance(ready_qo_do, list):
                        ready_qo_do = tuple(ready_qo_do)
                    return ready_qo_do, ready_lse

                remote_qo_do_lse_work.post_process_fn = _tuple_qo_do_post_process

            # Pack the buffers for qo_do and lse together
            remote_qo_do_lse_buffer = (remote_qo_do_buffer, remote_lse_buffer)
        else:
            # HACK: since lse usually has different shape and dtype from q,o,do
            # and we concat the q,o,do along the seqlen dim for non-native grpcoll,
            # resulting in different seqlen between q,o,do and lse as well,
            # we can not trivially fuse lse comm with q,o,do comm,
            # thus here we use specific comm to fetch lse

            # -------   for lse   ------- #

            # Get the group-cast args for lse
            group_cast_arg_lse = self.comm_meta.qo_group_collective_args_list[
                overlap_stage
            ]
            group_cast_kwargs_lse = group_cast_arg_lse.to_group_cast_args()
            remote_lse_seqlen = self.comm_meta.num_remote_qo_tokens_per_stage[
                overlap_stage
            ]

            # Init remote lse buffer
            remote_lse_buffer = torch.empty(
                (remote_lse_seqlen, num_heads),
                dtype=self._maybe_hp_dtype(
                    dtype, need_hp_dtype=True
                ),  # lse always in high-precision
                device=device,
            )

            nvtx.start(
                self._grpcoll_nvtx_event_name(
                    "group_cast",
                    input=local_lse,
                    output=remote_lse_buffer,
                    comm_tokens=group_cast_arg_lse.group_cast_comm_tokens,
                    rdma_tokens=0,
                )
            )
            remote_lse_work = group_cast(
                input=local_lse,
                output=remote_lse_buffer,
                **group_cast_kwargs_lse,
                group=self.cp_group_gc,
                async_op=True,
                buffer_name=buffer_name,
            )
            nvtx.stop()

            # -------   for q,o,do   ------- #

            # Get the group-cast args for q,o,do
            group_cast_arg_qo_do = self.comm_meta.qo_do_group_collective_args_list[
                overlap_stage
            ]
            group_cast_kwargs_qo_do = group_cast_arg_qo_do.to_group_cast_args()
            remote_qo_do_seqlen = self.comm_meta.num_remote_qo_do_tokens_per_stage[
                overlap_stage
            ]

            # Init remote q,o,do output buffer
            remote_qo_do_buffer = torch.empty(
                (remote_qo_do_seqlen, num_heads, head_dim),
                dtype=dtype,
                device=device,
            )

            assert isinstance(local_qo_do, torch.Tensor)
            nvtx.start(
                self._grpcoll_nvtx_event_name(
                    "group_cast",
                    input=local_qo_do,
                    output=remote_qo_do_buffer,
                    comm_tokens=group_cast_arg_qo_do.group_cast_comm_tokens,
                    rdma_tokens=0,
                )
            )
            remote_qo_do_work = group_cast(
                input=local_qo_do,
                output=remote_qo_do_buffer,
                **group_cast_kwargs_qo_do,
                group=self.cp_group_gc,
                async_op=True,
                buffer_name=buffer_name,
            )
            nvtx.stop()

            # pack the works for qo_do and lse together
            remote_qo_do_lse_work = WorkWithPostProcessFn(
                work=GeneralWork([remote_qo_do_work.work, remote_lse_work.work]),
                post_process_fn=lambda x: (  # take qo_do, lse and return qo_do, lse
                    remote_qo_do_work.post_process_fn(x[0]),
                    remote_lse_work.post_process_fn(x[1]),
                ),
                async_op=True,
            )

            # pack the buffers for qo_do and lse together
            remote_qo_do_lse_buffer = (remote_qo_do_buffer, remote_lse_buffer)

        return remote_qo_do_lse_work, remote_qo_do_lse_buffer

    @nvtx.instrument
    def _reduce_partial_out_lse(
        self,
        partial_remote_out: torch.Tensor | None,
        partial_remote_lse: torch.Tensor | None,
        partial_local_out: torch.Tensor,
        partial_local_lse: torch.Tensor,
        ref_remote_out: torch.Tensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> WorkWithPostProcessFn:
        """
        Reduce remote out and lse to lse-reduce to local out and lse for the given overlap stage,
        and return the corresponding work

        Args:
            partial_remote_out (torch.Tensor, optional):
                partial remote out in float32 dtype, or ``None`` if skipped
            partial_remote_lse (torch.Tensor, optional):
                partial remote lse in float32 dtype, or ``None`` if skipped
            partial_local_out (torch.Tensor): partial local out to be reduced
            partial_local_lse (torch.Tensor): partial local lse to be reduced
            ref_remote_out (torch.Tensor):
                reference remote out, to provide meta info like dtype and shape
            overlap_stage (int): current overlap stage

        Returns:
            partial_out_lse_reduce_work (WorkWithPostProcessFn): partial out and lse group-reduce work
        """
        if self.enable_qo_comm:
            # Get the group-reduce args for out and lse
            if self.use_native_grpcoll:  # just the same as original qo args
                group_collective_args_list = (
                    self.comm_meta.qo_group_collective_args_list
                )
            else:  # the specific args for out and lse
                group_collective_args_list = (
                    self.comm_meta.out_lse_group_collective_args_list  # type: ignore[assignment]
                )
            group_reduce_arg = group_collective_args_list[overlap_stage]
            group_reduce_kwargs = group_reduce_arg.to_group_reduce_args()

            # Init remote out/lse buffer
            if partial_remote_out is None:
                # skipped for this rank, but still reduced from other ranks
                partial_remote_out = torch.empty(
                    (*ref_remote_out.shape[:-1], partial_local_out.size(-1)),
                    dtype=self._maybe_hp_dtype(
                        ref_remote_out.dtype,
                        # out always in high-precision if using native grpcoll
                        need_hp_dtype=(self.use_native_grpcoll or self.fwd_hp_reduce),
                    ),
                    device=ref_remote_out.device,
                )
                partial_remote_lse = torch.empty(
                    (ref_remote_out.size(0), ref_remote_out.size(1)),
                    dtype=self._maybe_hp_dtype(
                        ref_remote_out.dtype,
                        need_hp_dtype=True,  # lse always in high-precision
                    ),
                    device=ref_remote_out.device,
                )
            elif not self.use_native_grpcoll and not self.fwd_hp_reduce:
                # Downcast to the same dtype as out
                # if using non-native grpcoll and not reduce in high-precision
                partial_remote_out = partial_remote_out.to(ref_remote_out.dtype)

            # Init some additional kwargs for native grpcoll
            partial_out_lse_reduce_kwargs: dict[str, Any] = {}
            if self.use_native_grpcoll:
                partial_out_lse_reduce_kwargs.update(
                    acc_reduce=True,
                    reduce_op="lse",
                    comm_dtype=self._maybe_hp_dtype(
                        ref_remote_out.dtype, self.fwd_hp_reduce
                    ),
                )
                if self.use_symm_grpcoll and not self.no_overlap:
                    partial_out_lse_reduce_kwargs["defer_epilogue"] = True

            nvtx.start(
                self._grpcoll_nvtx_event_name(
                    "group_reduce",
                    input=partial_remote_out,
                    output=partial_local_out,
                    comm_tokens=group_reduce_arg.group_reduce_comm_tokens,
                    rdma_tokens=group_reduce_kwargs.get("internode_output_seqlen", 0),
                    input_lse=partial_remote_lse,
                    output_lse=partial_local_lse,
                )
            )
            partial_out_lse_reduce_work = group_reduce(
                input=partial_remote_out,
                input_lse=partial_remote_lse,
                output=partial_local_out,
                output_lse=partial_local_lse,
                **group_reduce_kwargs,
                group=self.cp_group_gr,
                async_op=True,
                **partial_out_lse_reduce_kwargs,
                buffer_name=buffer_name,
                kernel_barrier=kernel_barrier if self.use_native_grpcoll else None,
            )
            nvtx.stop()
        else:
            if not self.fwd_out_lse_use_acc and partial_remote_out is not None:
                # NOTE: the partial remote out and lse have NOT been reduced to
                # partial local out and lse by neither ffa fwd kernel nor group-reduce
                # thus we need to manually reduce here
                correct_attn_out_lse(
                    out1=partial_local_out,
                    lse1=partial_local_lse,
                    out2=partial_remote_out,
                    lse2=partial_remote_lse,
                    inplace=True,  # inplace reduce to the partial local out and lse
                )

            partial_out_lse_reduce_work = WorkWithPostProcessFn(
                post_process_fn=lambda *x: x  # take out, lse and return out, lse
            )

        return partial_out_lse_reduce_work

    @nvtx.instrument
    def _reduce_partial_dkv(
        self,
        partial_remote_dkv: FusedOrTupleTensor | None,
        partial_local_dkv: FusedOrTupleTensor,
        ref_remote_dkv: FusedOrTupleTensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> WorkWithPostProcessFn:
        """
        Reduce remote dkv to local dkv for the given overlap stage

        Args:
            partial_remote_dkv (FusedOrTupleTensor, optional):
                partial remote dkv fused or tupled tensor, or ``None`` if skipped
            partial_local_dkv (FusedOrTupleTensor):
                partial local dkv fused or tupled tensor to be reduced
            ref_remote_dkv (FusedOrTupleTensor):
                reference remote dkv fused or tupled tensor, to provide meta info like dtype and shape
            overlap_stage (int): current overlap stage

        Returns:
            partial_dkv_reduce_work (WorkWithPostProcessFn): partial dkv group-reduce work
        """

        # MLA-style asymmetric K/V (d_qk != d_v): for non-symm backends, concat dK
        # and dV along the head_dim (last) axis into a single fused tensor.
        # Under symm grpcoll, pass (dK, dV) as a 2-group tuple directly when aligned.
        ref_kv_dtype = (
            ref_remote_dkv.dtype
            if isinstance(ref_remote_dkv, torch.Tensor)
            else ref_remote_dkv[0].dtype
        )
        asymmetric_kv = self._should_fuse_asymmetric_kv_on_head_dim(ref_kv_dtype)
        if asymmetric_kv:
            assert isinstance(ref_remote_dkv, tuple) and len(ref_remote_dkv) == 2
            asym_d_k = ref_remote_dkv[0].shape[-1]
            asym_d_v = ref_remote_dkv[1].shape[-1]
            # partial_local_dkv is always a tuple here (concat_dkv=False).
            assert isinstance(partial_local_dkv, tuple)
            # Cache the fused local-dkv buffer for the lifetime of one bwd call
            # so ALL overlap stages accumulate into the SAME tensor (mirror of
            # the symmetric concat_dkv=True path which reuses one
            # partial_local_dkv across stages). Reset in `_reset_work_list`.
            if self._asym_fused_local_dkv is None:
                self._asym_fused_local_dkv = torch.cat(
                    partial_local_dkv, dim=-1
                )  # cat-on-last-dim is contiguous
            partial_local_dkv = self._asym_fused_local_dkv
            if isinstance(partial_remote_dkv, tuple):
                partial_remote_dkv = torch.cat(partial_remote_dkv, dim=-1)

        # The fused-buffer path covers both symmetric concat_dkv=True and the
        # asymmetric cat-on-feature case.
        is_fused = self.concat_dkv or asymmetric_kv

        # Prepare the meta info
        if asymmetric_kv:
            dtype = ref_remote_dkv[0].dtype
            device = ref_remote_dkv[0].device
            remote_dkv_shape = (
                *ref_remote_dkv[0].shape[:-1],
                asym_d_k + asym_d_v,
            )
        elif is_fused:  # ref_remote_dkv is a fused tensor
            dtype = ref_remote_dkv.dtype
            device = ref_remote_dkv.device
            remote_dkv_shape = ref_remote_dkv.shape
        else:  # ref_remote_dkv are tupled tensors
            dtype = ref_remote_dkv[0].dtype
            device = ref_remote_dkv[0].device
            remote_dkv_shape = (
                ref_remote_dkv[0].shape[0] * 2,
                *ref_remote_dkv[0].shape[1:],
            )

        # Get the group-reduce args for dkv. CommMeta has already baked
        # packed_times (1 for asymmetric, 2 for symmetric) into the arg list.
        group_reduce_arg = self.comm_meta.kv_group_collective_args_list[overlap_stage]
        group_reduce_kwargs = group_reduce_arg.to_group_reduce_args()

        # Init remote dkv buffer(s)
        if partial_remote_dkv is None:
            # skipped for this rank, but still reduced from other ranks
            backend_emits_hp = self.kernel_backend in (
                MagiAttentionKernelBackend.FFA,
                MagiAttentionKernelBackend.CUTEDSL,
            )
            remote_dkv_dtype = self._maybe_hp_dtype(
                dtype,
                # Under symm grpcoll (or hier symm with bwd_hp_reduce), match the dtype emitted
                # by active remote ranks so all ranks enter group_reduce with identical input_dtype.
                need_hp_dtype=(
                    backend_emits_hp
                    if self.use_symm_grpcoll
                    else (backend_emits_hp and self.bwd_hp_reduce)
                    if self.use_hier_symm_grpcoll
                    else (self.kernel_backend != MagiAttentionKernelBackend.FA4)
                    and (self.use_native_grpcoll or self.bwd_hp_reduce)
                ),
            )
            if not is_fused and self.is_asymmetric_kv:
                assert isinstance(ref_remote_dkv, tuple) and len(ref_remote_dkv) == 2
                partial_remote_dkv = (
                    torch.empty_like(ref_remote_dkv[0], dtype=remote_dkv_dtype),
                    torch.empty_like(ref_remote_dkv[1], dtype=remote_dkv_dtype),
                )
            else:
                partial_remote_dkv = torch.empty(
                    remote_dkv_shape,
                    dtype=remote_dkv_dtype,
                    device=device,
                )
                if not is_fused:
                    partial_remote_dkv = self._maybe_chunk(
                        partial_remote_dkv, num_chunks=2
                    )
        elif not self.use_native_grpcoll and not self.bwd_hp_reduce:
            # Asymmetric path already fused above into single tensors; symmetric
            # tuple path is rejected here (matches the original assertion).
            assert is_fused
            # Accumulative output buffer must already match low-precision dtype so
            # group_reduce accumulates in-place rather than into a detached cast.
            assert partial_local_dkv.dtype == dtype, (
                f"Expected partial_local_dkv.dtype={dtype} when bwd_hp_reduce is disabled, "
                f"got {partial_local_dkv.dtype}"
            )
            partial_remote_dkv = partial_remote_dkv.to(dtype)

        # Init some additional kwargs for native grpcoll
        partial_dkv_reduce_kwargs: dict[str, Any] = {}
        if self.use_native_grpcoll:
            partial_dkv_reduce_kwargs.update(
                acc_reduce=True,
                reduce_op="sum",
                comm_dtype=self._maybe_hp_dtype(dtype, self.bwd_hp_reduce),
            )
            if self.use_symm_grpcoll and not self.no_overlap:
                partial_dkv_reduce_kwargs["defer_epilogue"] = True
        elif self.use_hier_symm_grpcoll and self.bwd_hp_reduce:
            partial_dkv_reduce_kwargs["comm_dtype"] = self._maybe_hp_dtype(
                dtype, self.bwd_hp_reduce
            )

        nvtx.start(
            self._grpcoll_nvtx_event_name(
                "group_reduce",
                input=partial_remote_dkv,
                output=partial_local_dkv,
                comm_tokens=group_reduce_arg.group_reduce_comm_tokens,
                rdma_tokens=group_reduce_kwargs.get("internode_output_seqlen", 0),
            )
        )
        partial_dkv_reduce_work = group_reduce(
            input=partial_remote_dkv,
            output=partial_local_dkv,
            **group_reduce_kwargs,
            group=self.cp_group_gr,
            async_op=True,
            **partial_dkv_reduce_kwargs,
            buffer_name=buffer_name,
            kernel_barrier=kernel_barrier if self.use_native_grpcoll else None,
            deterministic=self.deterministic or group_reduce_arg.deterministic,
        )
        nvtx.stop()

        # For asymmetric: hijack the post_process_fn to split the fused local
        # dkv buffer back into a (dk, dv) tuple along the head_dim. The caller
        # passes its own local_dkv tuple to wait_post_process, but we know
        # the underlying reduce wrote into our cached fused buffer.
        if asymmetric_kv:
            inner_pp = partial_dkv_reduce_work.post_process_fn
            fused_local_capture = partial_local_dkv

            def _split_post_process(
                _local_dkv_tuple,
                _inner=inner_pp,
                _fused=fused_local_capture,
                _dk=asym_d_k,
            ):
                ready = _inner(_fused)
                return ready[..., :_dk].contiguous(), ready[..., _dk:].contiguous()

            partial_dkv_reduce_work.post_process_fn = _split_post_process
        elif not is_fused and self.use_symm_grpcoll:
            inner_pp = partial_dkv_reduce_work.post_process_fn

            def _tuple_dkv_post_process(*args, _inner=inner_pp, **kwargs):
                ready = _inner(*args, **kwargs)
                return tuple(ready) if isinstance(ready, list) else ready

            partial_dkv_reduce_work.post_process_fn = _tuple_dkv_post_process

        return partial_dkv_reduce_work

    @nvtx.instrument
    def _reduce_partial_dq(
        self,
        partial_remote_dq: torch.Tensor | None,
        partial_local_dq: torch.Tensor,
        ref_remote_dq: torch.Tensor,
        overlap_stage: int,
        buffer_name: GrpCollBufferName | None = None,
        kernel_barrier: "KernelBarrier | None" = None,
    ) -> WorkWithPostProcessFn:
        """
        Reduce remote dq to local dq for the given overlap stage

        Args:
            partial_remote_dq (torch.Tensor, optional):
                partial remote dq in float32 dtype, or ``None`` if skipped
            partial_local_dq (torch.Tensor): partial local dq to be reduced
            ref_remote_dq (torch.Tensor):
                reference remote dq, to provide meta info like dtype and shape
            overlap_stage (int): current overlap stage

        Returns:
            partial_dq_reduce_work (WorkWithPostProcessFn): partial dq group-reduce work
        """
        if self.enable_qo_comm:
            # Get the group-reduce args for dq
            group_reduce_arg = self.comm_meta.qo_group_collective_args_list[
                overlap_stage
            ]
            group_reduce_kwargs = group_reduce_arg.to_group_reduce_args()

            # Init remote dq buffer
            if partial_remote_dq is None:
                # skipped for this rank, but still reduced from other ranks
                backend_emits_hp = self.kernel_backend in (
                    MagiAttentionKernelBackend.FFA,
                    MagiAttentionKernelBackend.CUTEDSL,
                )
                partial_remote_dq = torch.empty_like(
                    ref_remote_dq,
                    dtype=self._maybe_hp_dtype(
                        ref_remote_dq.dtype,
                        # Under symm grpcoll, match the dtype emitted by active remote ranks so all ranks
                        # enter group_reduce with identical input_dtype and TransferPlan.requires_dtype_cast.
                        need_hp_dtype=(
                            backend_emits_hp
                            if self.use_symm_grpcoll
                            else (self.kernel_backend != MagiAttentionKernelBackend.FA4)
                            and (self.use_native_grpcoll or self.bwd_hp_reduce)
                        ),
                    ),
                )
            elif not self.use_native_grpcoll and not self.bwd_hp_reduce:
                assert partial_local_dq.dtype == ref_remote_dq.dtype, (
                    f"Expected partial_local_dq.dtype={ref_remote_dq.dtype} when "
                    f"bwd_hp_reduce is disabled, got {partial_local_dq.dtype}"
                )
                partial_remote_dq = partial_remote_dq.to(ref_remote_dq.dtype)

            # Init some additional kwargs for native grpcoll
            partial_dq_reduce_kwargs: dict[str, Any] = {}
            if self.use_native_grpcoll:
                partial_dq_reduce_kwargs.update(
                    acc_reduce=True,
                    reduce_op="sum",
                    comm_dtype=self._maybe_hp_dtype(
                        ref_remote_dq.dtype, self.bwd_hp_reduce
                    ),
                )
                if self.use_symm_grpcoll and not self.no_overlap:
                    partial_dq_reduce_kwargs["defer_epilogue"] = True

            nvtx.start(
                self._grpcoll_nvtx_event_name(
                    "group_reduce",
                    input=partial_remote_dq,
                    output=partial_local_dq,
                    comm_tokens=group_reduce_arg.group_reduce_comm_tokens,
                    rdma_tokens=group_reduce_kwargs.get("internode_output_seqlen", 0),
                )
            )
            partial_dq_reduce_work = group_reduce(
                input=partial_remote_dq,
                output=partial_local_dq,
                **group_reduce_kwargs,
                group=self.cp_group_gr,
                async_op=True,
                **partial_dq_reduce_kwargs,
                buffer_name=buffer_name,
                kernel_barrier=kernel_barrier if self.use_native_grpcoll else None,
                deterministic=self.deterministic or group_reduce_arg.deterministic,
            )
            nvtx.stop()
        else:
            if not self.bwd_dq_use_acc and partial_remote_dq is not None:
                # NOTE: the partial remote dq has NOT been reduced to partial local dq
                # by neither ffa bwd kernel nor group-reduce
                # thus we need to manually reduce here
                partial_local_dq.add_(partial_remote_dq)

            partial_dq_reduce_work = WorkWithPostProcessFn(
                post_process_fn=lambda x: x  # take dq and return dq
            )

        return partial_dq_reduce_work

    @nvtx.instrument
    def _reduce_partial_dsink(
        self,
        partial_global_dsink: torch.Tensor | None,
    ) -> WorkWithPostProcessFn:
        """
        Reduce partial global dsink to replicated global dsink

        Args:
            partial_global_dsink (torch.Tensor, optional):
                partial global dsink to be reduced if given

        Returns:
            partial_dsink_reduce_work (WorkWithPostProcessFn):
                partial global dsink all-reduce work if required
        """
        if partial_global_dsink is not None:
            if (op := self.dsink_reduce_op) is not None:  # required to reduce
                dsink_contig = (
                    partial_global_dsink
                    if partial_global_dsink.is_contiguous()
                    else partial_global_dsink.contiguous()
                )
                work = dist.all_reduce(
                    dsink_contig,
                    op=op,
                    group=self.cp_group_gc,
                    async_op=True,
                )
                if dsink_contig is partial_global_dsink:

                    def post_fn(x: torch.Tensor) -> torch.Tensor:
                        return x

                else:
                    _r = dsink_contig

                    def post_fn(x: torch.Tensor) -> torch.Tensor:
                        return x.copy_(_r)

                partial_dsink_reduce_work = WorkWithPostProcessFn(
                    work=GeneralWork(work),
                    post_process_fn=post_fn,
                    async_op=True,
                )
            else:  # let the caller handle the reduction
                warnings.warn(
                    "The dsink reduction is skipped by default "
                    "since usually the training framework will handle it automatically. "
                    "However, under the scenarios w/o any framework mechanism to reduce parameters across cp ranks, "
                    "you can set the env var `MAGI_ATTENTION_DSINK_ALL_REDUCE_OP` to `sum` "
                    "to let `magi_attention` apply reduction. Otherwise, you might need to reduce the dsink manually."
                    ""
                )
                partial_dsink_reduce_work = WorkWithPostProcessFn(
                    work=None,
                    post_process_fn=lambda x: x,  # take partial dsink and return partial dsink
                )
        else:
            partial_dsink_reduce_work = WorkWithPostProcessFn(
                work=None, post_process_fn=lambda *args, **kwargs: None  # return None
            )

        return partial_dsink_reduce_work

    def _init_out_lse_skipped_host_stage(
        self,
        q: torch.Tensor,
        head_dim_v: int,
        sink: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTE: we can NOT use empty initialization here,
        # since we have nowhere to zero-fill it
        # when all attn computations are skipped for certain q range
        # NOTE: out takes V's head dim, which differs from Q's for asymmetric K/V
        out = torch.zeros(
            (*q.shape[:-1], head_dim_v),
            dtype=self._maybe_hp_dtype(q.dtype, not self.fwd_local_out_lp_init),
            device=q.device,
        )

        if sink is not None:
            # in skipped host stage if sink is given,
            # we directly use lse_sink to initialize lse
            lse = calc_lse_sink_compiled(
                sink=sink,
                seqlen_q=q.size(0),
                sink_layout="sh",
            )
        else:
            lse = torch.full(
                (q.size(0), q.size(1)),  # [sq, nhq]
                fill_value=float("-inf"),
                dtype=self._maybe_hp_dtype(
                    q.dtype, need_hp_dtype=True
                ),  # lse always in high-precision
                device=q.device,
            )

        return out, lse

    def _init_max_logits_skipped_host_stage(
        self,
        q: torch.Tensor,
        return_max_logits: bool,
    ) -> torch.Tensor | None:
        if return_max_logits:
            return torch.full(
                (q.size(1),),  # [nhq]
                fill_value=float("-inf"),
                # Use the same dtype on all ranks for MAX all-reduce.
                dtype=self._maybe_hp_dtype(q.dtype, need_hp_dtype=True),
                device=q.device,
            )
        return None

    def _init_dq_dkv_dsink_skipped_host_stage(
        self,
        qo_do: FusedOrTupleTensor,
        kv: FusedOrTupleTensor,
        lse: torch.Tensor,
        sink: torch.Tensor | None,
        allow_symm_direct_dkv: bool = True,
    ) -> tuple[torch.Tensor, FusedOrTupleTensor, torch.Tensor | None]:
        q, o, do = self._maybe_chunk(qo_do, num_chunks=3)

        # NOTE: if local_dq and local_dkv calculation are skipped,
        # we need to zero-initialize them since they might be reduced later
        dq = self._init_dq_skipped_host_stage(qo_do)
        dkv = self._init_dkv_skipped_host_stage(
            kv, allow_symm_direct=allow_symm_direct_dkv
        )

        # in skipped host stage,
        # we directly calculate dsink here
        if sink is not None:
            dsink = sink_bwd_compiled(
                sink=sink,
                lse=lse,
                o=o,
                do=do,
                sink_layout="sh",
            )
        else:
            dsink = None

        return dq, dkv, dsink

    def _init_dq_skipped_host_stage(
        self,
        qo_do: FusedOrTupleTensor,
    ) -> torch.Tensor:
        q, _, _ = self._maybe_chunk(qo_do, num_chunks=3)

        # NOTE: if local_dq and local_dkv calculation are skipped,
        # we need to zero-initialize them since they might be reduced later
        dq_dtype = self._maybe_hp_dtype(
            q.dtype,
            # FA4 bwd only emits fp16/bf16; keep buffer dtype in sync
            need_hp_dtype=(self.kernel_backend != MagiAttentionKernelBackend.FA4)
            and not self.bwd_local_dq_lp_init,
        )
        direct_dq_dtype = self._resolve_symm_direct_grad_dtype(q.dtype, is_dkv=False)
        if direct_dq_dtype is not None:
            return self._alloc_symm_direct_dq_view(
                q.shape,
                dtype=direct_dq_dtype,
                zero_init=True,
            )
        return torch.zeros_like(q, dtype=dq_dtype)

    def _init_dkv_skipped_host_stage(
        self,
        kv: FusedOrTupleTensor,
        allow_symm_direct: bool = True,
    ) -> FusedOrTupleTensor:
        k, v = self._maybe_chunk(kv, num_chunks=2)
        dkv_dtype = self._maybe_hp_dtype(
            k.dtype,
            # FA4 bwd only emits fp16/bf16; keep buffer dtype in sync
            need_hp_dtype=(self.kernel_backend != MagiAttentionKernelBackend.FA4)
            and not self.bwd_local_dkv_lp_init,
        )
        direct_dkv_dtype = (
            self._resolve_symm_direct_grad_dtype(k.dtype, is_dkv=True)
            if allow_symm_direct
            else None
        )
        if direct_dkv_dtype is not None:
            return self._alloc_symm_direct_dkv_views(
                k.shape,
                v.shape,
                dtype=direct_dkv_dtype,
                zero_init=True,
            )
        if self.concat_dkv:  # fused dkv exists only for symmetric K/V
            return torch.zeros(
                (k.shape[0] + v.shape[0], *k.shape[1:]),
                dtype=dkv_dtype,
                device=k.device,
            )
        # NOTE: dk/dv take the shapes of k/v, whose head dims differ for
        # asymmetric K/V
        return (
            torch.zeros_like(k, dtype=dkv_dtype),
            torch.zeros_like(v, dtype=dkv_dtype),
        )

    # TODO: unify this specific scheduling with the original one
    def _hide_tail_stage_reduce_backward(
        self, ctx, grad_output: torch.Tensor, *args
    ):  # pragma: no cover
        """The temporary implementation of backward reverse scheduling
        by extra saving the last remote stage's activations during forward
        to overlap the tail remote stage's group reduce with the host stage backward computation
        """

        (
            local_q,
            local_kv,
            local_out,
            local_lse,
            last_stage_q,
            last_stage_kv,
            global_sink,
        ) = self.load_tensors_from_fwd(ctx)
        softmax_scale: float | None = ctx.softmax_scale
        softcap: float = ctx.softcap
        save_last_stage = self.save_tail_stage
        assert (
            not save_last_stage or not self.enable_qo_comm
        ), "save_last_stage and enable_qo_comm cannot be both True"
        assert self.overlap_degree > 0, (
            f"when self.overlap_degree == 0, this branch should not be entered, "
            f"but got {self.overlap_degree=}"
        )

        kernel_barrier_fetch_list = [
            create_kernel_barrier(self.bwd_kernel_barrier_fetch_target)
            for _ in range(max(0, self.overlap_degree - 1))
        ]
        kernel_barrier_reduce = create_kernel_barrier(
            self.bwd_kernel_barrier_reduce_target
        )
        host_kb_fetch = (
            kernel_barrier_fetch_list[0] if kernel_barrier_fetch_list else None
        )

        # get local qo_do,kv,lse and pre-fetch qo_do,kv,lse for remote stage(s)
        (
            local_qo_do,
            local_kv,
            local_lse,
        ) = self.get_curr_qo_do_kv_lse_and_fetch_next(
            local_qo_do=(local_q, local_out, grad_output),
            local_kv=local_kv,
            local_lse=local_lse,
            overlap_stage=None,
            kernel_barrier=host_kb_fetch,
        )

        if host_kb_fetch is not None:
            # When there are only two stages, there is no prefetch here.
            host_kb_fetch.synchronize()
        kernel_barrier_reduce.reset()

        # apply bwd partial attn with last qo_do,kv,lse
        # overlapped with first pre-fetch
        (
            partial_local_dq,
            partial_remote_dkv,
            _,  # partial_global_dsink
        ) = self.apply_bwd_partial_attn(
            qo_do=local_qo_do,
            kv=last_stage_kv,
            lse=local_lse,
            dq_acc=None,
            overlap_stage=self.overlap_degree - 1,
            softmax_scale=softmax_scale,
            softcap=softcap,
            sink=global_sink,
        )
        if partial_local_dq is None:
            partial_local_dq = self._init_dq_skipped_host_stage(local_qo_do)
        partial_local_dkv = self._init_dkv_skipped_host_stage(local_kv)

        # reduce last dq,dkv
        # overlapped with 1st bwd partial attn and maybe 2nd pre-fetch
        self.reduce_partial_dq_dkv(
            partial_remote_dq=None,
            partial_local_dq=partial_local_dq,
            ref_remote_qo_do=local_qo_do,
            partial_remote_dkv=partial_remote_dkv,
            partial_local_dkv=partial_local_dkv,
            ref_remote_kv=last_stage_kv,
            overlap_stage=self.overlap_degree - 1,
            kernel_barrier=kernel_barrier_reduce,
        )
        num_of_degree = self.overlap_degree - 1

        # loop into remote stages
        for ith_overlap_stage in range(num_of_degree):
            next_kb_fetch = (
                None
                if self.is_penultimate_stage(ith_overlap_stage)
                else kernel_barrier_fetch_list[ith_overlap_stage + 1]
            )

            # wait for ith remote qo_do,kv,lse prepared
            # and pre-fetch (i+1)th remote qo_do,kv,lse
            (
                curr_remote_qo_do,
                curr_remote_kv,
                curr_remote_lse,
            ) = self.get_curr_qo_do_kv_lse_and_fetch_next(
                local_qo_do=local_qo_do,
                local_kv=local_kv,
                local_lse=local_lse,
                overlap_stage=ith_overlap_stage,
                kernel_barrier=next_kb_fetch,
            )
            if next_kb_fetch is not None:
                next_kb_fetch.synchronize()

            kernel_barrier_reduce.synchronize()
            kernel_barrier_reduce.reset()

            # apply bwd partial attn with ith remote qo_do,kv,lse
            # overlapped with (i+1)th pre-fetch
            (
                partial_remote_dq,
                partial_remote_dkv,
                _,  # partial_global_dsink
            ) = self.apply_bwd_partial_attn(
                qo_do=curr_remote_qo_do,
                kv=curr_remote_kv,
                lse=curr_remote_lse,
                dq_acc=partial_local_dq if self.bwd_dq_use_acc else None,
                overlap_stage=ith_overlap_stage,
                softmax_scale=softmax_scale,
                softcap=softcap,
                sink=global_sink,
            )

            self.release_consumed_remote_tensors()

            # reduce ith partial dq,dkv
            # overlapped with (i+1)th bwd partial attn and maybe (i+2)th pre-fetch
            self.reduce_partial_dq_dkv(
                partial_remote_dq=partial_remote_dq,
                partial_local_dq=partial_local_dq,
                ref_remote_qo_do=curr_remote_qo_do,
                partial_remote_dkv=partial_remote_dkv,
                partial_local_dkv=partial_local_dkv,
                ref_remote_kv=curr_remote_kv,
                overlap_stage=ith_overlap_stage,
                kernel_barrier=kernel_barrier_reduce,
            )

        kernel_barrier_reduce.synchronize()
        # Compute the host stage and overlap it with the final reduce.
        (
            partial_host_dq,
            partial_host_dkv,
            partial_global_dsink,
        ) = self.apply_bwd_partial_attn(
            qo_do=local_qo_do,
            kv=local_kv,
            lse=local_lse,
            dq_acc=partial_local_dq if self.bwd_dq_use_acc else None,
            overlap_stage=None,
            softmax_scale=softmax_scale,
            softcap=softcap,
            sink=global_sink,
        )
        assert global_sink is None or partial_global_dsink is not None

        # reduce partial global dsink if required
        self.reduce_partial_dsink(
            partial_global_dsink=partial_global_dsink,
        )

        for partial_dkv_reduce_work in self.partial_dkv_reduce_work_per_stage:
            partial_dkv_reduce_work._wait_work()
        if not self.bwd_dq_use_acc and partial_host_dq is not None:
            for partial_dq_reduce_work in self.partial_dq_reduce_work_per_stage:
                partial_dq_reduce_work._wait_work()
            partial_local_dq.add_(partial_host_dq)
        if partial_host_dkv is not None:
            kv_dtype = (
                local_kv.dtype
                if isinstance(local_kv, torch.Tensor)
                else local_kv[0].dtype
            )
            if self.concat_dkv:
                partial_local_dkv.add_(partial_host_dkv)
            elif self._should_fuse_asymmetric_kv_on_head_dim(kv_dtype):
                assert self._asym_fused_local_dkv is not None
                assert isinstance(partial_host_dkv, tuple)
                self._asym_fused_local_dkv.add_(torch.cat(partial_host_dkv, dim=-1))
            else:
                for local_dkv, host_dkv in zip(partial_local_dkv, partial_host_dkv):
                    local_dkv.add_(host_dkv)

        # prepare reduced local dq,dk,dv and maybe global dsink
        # before returning from backward
        (
            local_dq,
            local_dk,
            local_dv,
            global_dsink,
        ) = self.prepare_reduced_local_dqkv_global_dsink(
            partial_local_dq=partial_local_dq,
            partial_local_dkv=partial_local_dkv,
            partial_global_dsink=partial_global_dsink,
            ref_local_dq=local_q,
            ref_local_dkv=local_kv,
        )

        return (
            local_dq,
            local_dk,
            local_dv,
            global_dsink,
            None,  # dist_attn_runtime
            None,  # softmax_scale
            None,  # softcap
            None,  # return_max_logits
            None,  # need_bwd
        )

    def _grpcoll_nvtx_event_name(
        self,
        operation: str,
        input: FusedOrTupleTensor,
        output: FusedOrTupleTensor | None,
        comm_tokens: int,
        rdma_tokens: int = 0,
        input_lse: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
    ) -> str:
        """Describe a collective's payload and byte volume without device reads."""
        inputs = (input,) if isinstance(input, torch.Tensor) else input
        outputs = (
            None
            if output is None
            else ((output,) if isinstance(output, torch.Tensor) else output)
        )
        total_bytes = sum(
            self._compute_grpcoll_bytes(comm_tokens, tensor) for tensor in inputs
        )
        rdma_bytes = sum(
            self._compute_grpcoll_bytes(rdma_tokens, tensor) for tensor in inputs
        )
        total_bytes += self._compute_grpcoll_bytes(comm_tokens, lse=input_lse)
        rdma_bytes += self._compute_grpcoll_bytes(rdma_tokens, lse=input_lse)

        def describe(tensors: tuple[torch.Tensor, ...]) -> str:
            return ", ".join(
                f"{'x'.join(map(str, tensor.shape))}:{str(tensor.dtype).removeprefix('torch.')}"
                for tensor in tensors
            )

        out_desc = "zero_copy" if outputs is None else describe(outputs)
        message = (
            f"{operation} | bytes={total_bytes:,} | rdma={rdma_bytes:,} | "
            f"in=[{describe(inputs)}] | out=[{out_desc}]"
        )
        if input_lse is not None:
            out_lse_desc = (
                "zero_copy" if output_lse is None else describe((output_lse,))
            )
            message += f" | lse=[{describe((input_lse,))} -> {out_lse_desc}]"
        return message

    def _compute_grpcoll_bytes(
        self,
        comm_tokens: int,
        input: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
    ):
        """A helper function to compute the communication bytes
        of group collective for nvtx logging
        """
        total_bytes = 0
        if input is not None:
            total_bytes += comm_tokens * input.stride(0) * input.dtype.itemsize
        if lse is not None:
            total_bytes += comm_tokens * lse.stride(0) * lse.dtype.itemsize
        return total_bytes

    def _maybe_concat(
        self,
        *x: torch.Tensor,
        need_concat: bool = False,
    ) -> FusedOrTupleTensor:
        """
        Maybe concatenate given tensors
        into a fused tensor along first dim
        if `need_concat` is ``True``
        otherwise return the tupled tensors
        """
        return torch.cat(x, dim=0) if need_concat else x

    def _maybe_chunk(
        self,
        x: FusedOrTupleTensor,
        num_chunks: int,
    ) -> tuple[torch.Tensor, ...]:
        """
        Maybe chunk the fused tensor
        into the tupled tensor views along the seqlen dim
        if it is concatenated before
        """
        return torch.chunk(x, num_chunks, dim=0) if isinstance(x, torch.Tensor) else x

    def _maybe_hp_dtype(
        self, dtype: torch.dtype, need_hp_dtype: bool = True
    ) -> torch.dtype:
        """Maybe return higher precision dtype at least as `self.hp_dtype`
        for the given `dtype`, if `need_hp_dtype` is ``True``

        NOTE: for the `dtype` that is already higher than `self.hp_dtype`,
        this function will always return the same `dtype`, no matter the `need_hp_dtype`
        """
        return max_fp_dtype(dtype, self.hp_dtype) if need_hp_dtype else dtype

    def _maybe_flatten_local_qkv_head_groups(
        self,
        local_q: torch.Tensor,
        local_kv: FusedOrTupleTensor,
    ) -> tuple[torch.Tensor, FusedOrTupleTensor]:
        """Maybe flatten the head groups of local q,kv
        for better dynamic solver performance

        Args:
            local_q (torch.Tensor): local query tensor.
            local_kv (FusedOrTupleTensor): local key/value fused/tupled tensor.

        Returns:
            tuple[torch.Tensor, FusedOrTupleTensor]: maybe flattened local q and local kv.

        Shape (before flatten):
            local_q: [num_tokens_q_local, num_heads_q, head_dim]
            local_k: [num_tokens_kv_local, num_heads_kv, head_dim]
            local_v: [num_tokens_kv_local, num_heads_kv, head_dim]

        Shape (after flatten):
            local_q: [num_heads_kv * num_tokens_q_local, heads_per_group, head_dim]
            local_k: [num_heads_kv * num_tokens_kv_local, 1, head_dim]
            local_v: [num_heads_kv * num_tokens_kv_local, 1, head_dim]
        """
        if not self.flatten_head_groups:
            return local_q, local_kv

        assert isinstance(
            local_kv, tuple
        ), "local_kv should be tupled tensors for this API"
        assert (
            local_q.size(1) == self.comm_meta.num_heads_q
        ), f"local_q.num_heads ({local_q.size(1)}) != comm_meta.num_heads_q ({self.comm_meta.num_heads_q})"
        assert (
            local_kv[0].size(1) == self.comm_meta.num_heads_kv
        ), f"local_k.num_heads ({local_kv[0].size(1)}) != comm_meta.num_heads_kv ({self.comm_meta.num_heads_kv})"

        # Transpose local_q: flatten groups into sequence dimension
        # [num_tokens, num_heads_q, head_dim] -> [num_heads_kv * num_tokens, num_heads_per_group, head_dim]
        # Order: Group 0 (all tokens), Group 1 (all tokens), ...
        local_q = rearrange(
            local_q,
            "n (g h) d -> (g n) h d",
            g=self.comm_meta.num_heads_kv,
            h=self.comm_meta.num_heads_per_group,
        ).contiguous()

        # Transpose local_k and local_v: flatten groups (heads) into sequence dimension
        # [num_tokens_kv_local, num_heads_kv, head_dim] -> [num_heads_kv * num_tokens_kv_local, 1, head_dim]
        local_k, local_v = local_kv
        local_k, local_v = [
            rearrange(x, "n h d -> (h n) 1 d").contiguous() for x in (local_k, local_v)
        ]
        local_kv = (local_k, local_v)

        return local_q, local_kv

    def _maybe_unflatten_local_out_lse_head_groups(
        self,
        local_out: torch.Tensor,
        local_lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Maybe unflatten the head groups of local out/lse
        since we flatten local q/kv for better dynamic solver performance

        Args:
            local_out (torch.Tensor): maybe flattened local out tensor.
            local_lse (torch.Tensor): maybe flattened local lse tensor.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: maybe unflattened local out and local lse.

        Shape (before unflatten):
            local_out: [num_heads_kv * num_tokens_q_local, num_heads_per_group, head_dim]
            local_lse: [num_heads_kv * num_tokens_q_local, num_heads_per_group]

        Shape (after unflatten):
            local_out: [num_tokens_q_local, num_heads_q, head_dim]
            local_lse: [num_tokens_q_local, num_heads_q]
        """
        if not self.flatten_head_groups:
            return local_out, local_lse

        # local_out: [(g * n_q), h_per_group, d] -> [n_q, num_heads_q, d]
        local_out = rearrange(
            local_out,
            "(g n) h d -> n (g h) d",
            g=self.comm_meta.num_heads_kv,
            h=self.comm_meta.num_heads_per_group,
        ).contiguous()

        # local_lse: [(g * n_q), h_per_group] -> [n_q, num_heads_q]
        local_lse = rearrange(
            local_lse,
            "(g n) h -> n (g h)",
            g=self.comm_meta.num_heads_kv,
            h=self.comm_meta.num_heads_per_group,
        ).contiguous()

        return local_out, local_lse

    def _maybe_flatten_local_qo_do_lse_head_groups(
        self,
        local_qo_do: FusedOrTupleTensor,
        local_lse: torch.Tensor,
    ) -> tuple[FusedOrTupleTensor, torch.Tensor]:
        """Maybe flatten the head groups of local qo_do/kv/lse
        for better dynamic solver performance

        Args:
            local_qo_do (FusedOrTupleTensor): local qo_do tensor.
            local_lse (torch.Tensor): local lse tensor.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: maybe flattened local qo_do/kv/lse.

        Shape (before flatten):
            local_q: [num_tokens_q_local, num_heads_q, head_dim]
            local_out: [num_tokens_q_local, num_heads_q, head_dim]
            local_do: [num_tokens_q_local, num_heads_q, head_dim]
            local_lse:  [num_tokens_q_local, num_heads_q]

        Shape (after flatten):
            local_q: [num_heads_kv * num_tokens_q_local, num_heads_per_group, head_dim]
            local_out: [num_heads_kv * num_tokens_q_local, num_heads_per_group, head_dim]
            local_do: [num_heads_kv * num_tokens_q_local, num_heads_per_group, head_dim]
            local_lse: [num_heads_kv * num_tokens_q_local, num_heads_per_group]
        """
        if not self.flatten_head_groups:
            return local_qo_do, local_lse

        assert isinstance(
            local_qo_do, tuple
        ), "local_qo_do should be tupled tensors for this API"

        # out/do: [n_q, num_heads_q, d] -> [(g * n_q), h_per_group, d]
        local_q, local_out, local_do = local_qo_do
        local_out, local_do = [
            rearrange(
                x,
                "n (g h) d -> (g n) h d",
                g=self.comm_meta.num_heads_kv,
                h=self.comm_meta.num_heads_per_group,
            ).contiguous()
            for x in [local_out, local_do]
        ]
        local_qo_do = (local_q, local_out, local_do)

        # lse: [n_q, num_heads_q] -> [(g * n_q), h_per_group]
        local_lse = rearrange(
            local_lse,
            "n (g h) -> (g n) h",
            g=self.comm_meta.num_heads_kv,
            h=self.comm_meta.num_heads_per_group,
        ).contiguous()

        return local_qo_do, local_lse

    def _maybe_unflatten_local_dqkv_head_groups(
        self,
        local_dq: torch.Tensor,
        local_dk: torch.Tensor,
        local_dv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Maybe unflatten the head groups of local dq/kv/dsink
        since we flatten local q/kv for better dynamic solver performance

        Args:
            local_dq (torch.Tensor): maybe flattened local dq tensor.
            local_dkv (torch.Tensor): maybe flattened local dkv tensor.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: maybe unflattened local dq/kv/dsink.

        Shape (before unflatten):
            local_dq: [num_heads_kv * num_tokens_q_local, num_heads_per_group, head_dim]
            local_dk: [num_heads_kv * num_tokens_kv_local, 1, head_dim]
            local_dv: [num_heads_kv * num_tokens_kv_local, 1, head_dim]

        Shape (after unflatten):
            local_dq: [num_tokens_q_local, num_heads_q, head_dim]
            local_dk: [num_tokens_kv_local, num_heads_kv, head_dim]
            local_dv: [num_tokens_kv_local, num_heads_kv, head_dim]
        """

        if not self.flatten_head_groups:
            return local_dq, local_dk, local_dv

        # local_dq: [(g * n_q), h_per_group, d] -> [n_q, num_heads_q, d]
        local_dq = rearrange(
            local_dq,
            "(g n) h d -> n (g h) d",
            g=self.comm_meta.num_heads_kv,
            h=self.comm_meta.num_heads_per_group,
        )

        # local_dk/local_dv: [(num_heads_kv * n_kv), 1, d] -> [n_kv, num_heads_kv, d]
        local_dk, local_dv = [
            rearrange(
                x,
                "(h n) 1 d -> n h d",
                h=self.comm_meta.num_heads_kv,
            )
            for x in [local_dk, local_dv]
        ]

        return local_dq, local_dk, local_dv

    def _reset_work_list(self):
        self.release_consumed_remote_tensors()
        for work_list in (
            self.remote_q_work_with_buffer_per_stage,
            self.remote_kv_work_with_buffer_per_stage,
            self.remote_qo_do_lse_work_with_buffer_per_stage,
        ):
            for entry in work_list:
                if entry is not None:
                    work_obj = entry[0]
                    if (
                        isinstance(work_obj, GrpCollSymmCastResult)
                        and work_obj.zero_copy
                        and not work_obj.is_released
                    ):
                        work_obj._wait_work()
                        work_obj.release()
        self.remote_q_work_with_buffer_per_stage: list[WorkWithBuffer] = [
            None
        ] * self.overlap_degree  # fwd
        self.remote_kv_work_with_buffer_per_stage: list[WorkWithBuffer] = [
            None
        ] * self.overlap_degree  # fwd + bwd
        self.partial_out_lse_reduce_work_per_stage: list[WorkWithPostProcessFn] = [
            None
        ] * self.overlap_degree  # fwd
        self.remote_qo_do_lse_work_with_buffer_per_stage: list[WorkWithBuffer] = [
            None
        ] * self.overlap_degree  # bwd
        self.partial_dq_reduce_work_per_stage: list[WorkWithPostProcessFn] = [
            None
        ] * self.overlap_degree  # bwd
        self.partial_dkv_reduce_work_per_stage: list[WorkWithPostProcessFn] = [
            None
        ] * self.overlap_degree  # bwd
        self.partial_dsink_reduce_work: WorkWithPostProcessFn = None  # bwd
        # MLA-style asymmetric K/V: fused local-dkv buffer cache (one per bwd
        # call, shared across all overlap stages so reductions accumulate
        # into the same tensor).
        self._asym_fused_local_dkv = None
        self._fwd_input_ready_event: torch.cuda.Event | None = None
        self._bwd_input_ready_event: torch.cuda.Event | None = None

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, DistAttnRuntime):
            return False
        return (
            is_same_process_group(self.cp_group_gc, other.cp_group_gc)
            and is_same_process_group(self.cp_group_gr, other.cp_group_gr)
            and (self.comm_meta, self.calc_meta, self.deterministic)
            == (other.comm_meta, other.calc_meta, other.deterministic)
        )
