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

from functools import partial
from itertools import chain
from typing import Any, Callable, overload

import torch
import torch.distributed as dist

from magi_attention import env
from magi_attention.comm.work import GeneralWork, WorkWithPostProcessFn
from magi_attention.common.enum import (
    GroupReduceOp,
    GrpCollBufferName,
    NativeGrpCollImpl,
)
from magi_attention.kernel.triton.range_ops import range_gather, range_reduce
from magi_attention.utils import is_list_type_all, nvtx
from magi_attention.utils.dtype import max_fp_dtype

from .._all2all_v import all2all_v
from ._handle import GrpCollHandle, GrpCollSymmHandle
from ._mgr import grpcoll_buffer_mgr
from ._symm_grpcoll_impl import symm_group_cast_impl, symm_group_reduce_impl
from .utils import (
    _calc_group_cast_a2a_input_meta_args,
    _calc_group_cast_a2a_output_meta_args,
    _calc_group_reduce_a2a_input_meta_args,
    _calc_group_reduce_a2a_output_meta_args,
    _calc_unperm_range_gather_kwargs_from_split_size_list,
    sum_reduce_output,
    unpermute_output,
)

__all__ = [
    "init_hier_group_cast_meta_solver",
    "hier_group_cast_impl",
    "hier_group_cast_impl_with_a2av",
    "init_hier_group_reduce_meta_solver",
    "hier_group_reduce_impl",
    "hier_group_reduce_impl_with_a2av",
]

_MAX_SYMM_INTRA_RANKS = 8


def _normalize_split_rank_pairs(
    split_sizes: list[int],
    rank_indices: list[int],
    world_size: int,
    split_name: str,
    rank_name: str,
) -> tuple[list[int], list[int]]:
    """Filter documented zero-size sentinel padding where rank_idx == world_size."""
    norm_splits: list[int] = []
    norm_ranks: list[int] = []
    for sz, rank_idx in zip(split_sizes, rank_indices):
        if rank_idx == world_size:
            if sz != 0:
                raise ValueError(
                    f"Sentinel {rank_name}={world_size} requires {split_name}=0, got {sz}"
                )
            continue
        if not (0 <= rank_idx < world_size):
            raise ValueError(f"{rank_name}={rank_idx} out of range [0, {world_size})")
        norm_splits.append(sz)
        norm_ranks.append(rank_idx)
    return norm_splits, norm_ranks


# ------------------        hierarchical a2av group cast       ------------------ #


class HierGroupCastMetaSolver:
    def __init__(
        self,
        input_split_size_list: list[int],
        output_split_size_list: list[int],
        dst_indices_list: list[list[int]],
        src_index_list: list[int],
        rank: int,
        world_size: int,
        intra_group: dist.ProcessGroup,
        inter_group: dist.ProcessGroup,
        use_a2av_impl: bool = True,
    ):
        self.use_a2av_impl = use_a2av_impl
        self.use_symm_intra = not use_a2av_impl

        # --------   prepare env info  -------- #

        self._prepare_env_info(rank, world_size, intra_group, inter_group)
        assert len(output_split_size_list) == len(src_index_list), (
            f"output_split_size_list ({len(output_split_size_list)}) must match "
            f"src_index_list ({len(src_index_list)})"
        )
        output_split_size_list, src_index_list = _normalize_split_rank_pairs(
            split_sizes=output_split_size_list,
            rank_indices=src_index_list,
            world_size=self.world_size,
            split_name="output_split_size",
            rank_name="src_index",
        )
        if self.use_symm_intra:
            assert 1 <= self.world_size_intra_node <= _MAX_SYMM_INTRA_RANKS, (
                "Hierarchical comm with MAGI_ATTENTION_NATIVE_GRPCOLL=symm requires "
                f"1 <= world_size_intra_node <= {_MAX_SYMM_INTRA_RANKS}, "
                f"got {self.world_size_intra_node}"
            )

        # ----   build group-cast meta for pre-intra  ---- #

        self._build_group_cast_meta_args_pre_intra(
            input_split_size_list=input_split_size_list,
            dst_indices_list=dst_indices_list,
            output_split_size_list=output_split_size_list,
            src_index_list=src_index_list,
            return_local_rank=True,
        )

        # ----   build a2a meta for pre-intra  ---- #

        if self.use_a2av_impl:
            self._build_group_cast_a2a_meta_args_pre_intra()

        # ----   build group-cast meta for inter + half post-intra  ---- #

        self._build_group_cast_meta_args_inter_plus_half_post_intra(
            input_split_size_list=input_split_size_list,
            dst_indices_list=dst_indices_list,
            return_local_rank=True,
        )

        # ----   build a2a meta for inter  ---- #

        self._build_group_cast_a2a_meta_args_inter()

        # ----   build group-cast meta for post-intra  ---- #

        self._build_group_cast_meta_args_rest_half_post_intra(
            return_local_rank=True,
        )

        # ----   build a2a meta / side stream for post-intra  ---- #

        self.a2a_post_intra_side_stream = torch.cuda.Stream()
        if self.use_a2av_impl:
            self._build_group_cast_a2a_meta_args_post_intra()

        # ----   build hier group-cast a2a post-process fn ---- #

        self._build_group_cast_a2a_post_process_fn(
            output_split_size_list=output_split_size_list,
            src_index_list=src_index_list,
        )

        # ----   build symm handles for intra-node stages ---- #

        if self.use_symm_intra:
            self._build_group_cast_symm_handles_intra()

    def get_group_cast_meta_pre_intra(self):
        return (
            self.input_split_size_list_pre_intra,
            self.output_split_size_list_pre_intra,
            self.dst_indices_list_pre_intra,
            self.src_index_list_pre_intra,
        )

    def get_group_cast_meta_inter(self):
        return (
            self.input_split_size_list_inter,
            self.output_split_size_list_inter,
            self.dst_indices_list_inter,
            self.src_index_list_inter,
        )

    def get_group_cast_meta_post_intra(self):
        return (
            self.input_split_size_list_post_intra,
            self.output_split_size_list_post_intra,
            self.dst_indices_list_post_intra,
            self.src_index_list_post_intra,
        )

    def make_group_cast_a2a_post_process_fn(
        self,
        stashed_tensors: list[torch.Tensor] | None = None,
    ):
        core_post_process_fn_hier = partial(
            unpermute_output,
            unperm_after_a2a_kwargs=self.unperm_after_a2a_kwargs_hier,
        )

        def post_process_fn_hier(tensor: torch.Tensor):
            try:
                return core_post_process_fn_hier(tensor)
            finally:
                nonlocal stashed_tensors  # noqa: F824
                if stashed_tensors is not None:
                    stashed_tensors.clear()

        return post_process_fn_hier

    def _prepare_env_info(
        self,
        rank: int,
        world_size: int,
        intra_group: dist.ProcessGroup,
        inter_group: dist.ProcessGroup,
    ):
        self.rank = rank
        self.world_size = world_size
        self.intra_group = intra_group
        self.inter_group = inter_group

        self.device = torch.cuda.current_device()

        self.world_size_intra_node = dist.get_world_size(intra_group)
        self.world_size_inter_node = dist.get_world_size(inter_group)
        assert (
            self.world_size == self.world_size_intra_node * self.world_size_inter_node
        ), (
            f"The {self.world_size=} should be equal to the product of "
            f"{self.world_size_inter_node=} x {self.world_size_intra_node=}."
        )

        self.local_rank_intra_node = self._to_local_rank_intra_node(self.rank)
        self.local_rank_inter_node = self._to_local_rank_inter_node(self.rank)
        intra_group_rank = dist.get_rank(intra_group)
        inter_group_rank = dist.get_rank(inter_group)
        assert intra_group_rank == self.local_rank_intra_node, (
            f"Expected dist.get_rank(intra_group) == {self.local_rank_intra_node} "
            f"for row-major 2D (inter, intra) mesh at {self.rank=}, "
            f"got {intra_group_rank}"
        )
        assert inter_group_rank == self.local_rank_inter_node, (
            f"Expected dist.get_rank(inter_group) == {self.local_rank_inter_node} "
            f"for row-major 2D (inter, intra) mesh at {self.rank=}, "
            f"got {inter_group_rank}"
        )

        self.first_rank_this_intra_node = (
            self.local_rank_inter_node * self.world_size_intra_node
        )
        self.last_rank_this_intra_node = (
            self.first_rank_this_intra_node + self.world_size_intra_node - 1
        )

    def _to_local_rank_intra_node(self, r):
        return r % self.world_size_intra_node

    def _to_local_rank_inter_node(self, r):
        return r // self.world_size_intra_node

    def _is_rank_within_this_intra_node(self, r):
        return self.first_rank_this_intra_node <= r <= self.last_rank_this_intra_node

    def _to_rank_with_same_local_rank_intra_node(self, r):
        return (
            self._to_local_rank_inter_node(r) * self.world_size_intra_node
            + self.local_rank_intra_node
        )

    def _filter_dst_indices_within_this_intra_node(
        self, dst_indices: list[int], return_local_rank: bool = False
    ) -> list[int]:
        return list(
            map(
                self._to_local_rank_intra_node if return_local_rank else lambda r: r,
                filter(
                    self._is_rank_within_this_intra_node,
                    dst_indices,
                ),
            )
        )

    def _build_group_cast_meta_args_pre_intra(
        self,
        input_split_size_list: list[int],
        dst_indices_list: list[list[int]],
        output_split_size_list: list[int],
        src_index_list: list[int],
        return_local_rank: bool = False,
    ):
        # input split size list does not need to change
        input_split_size_list_pre_intra = input_split_size_list

        # filter dst indices list within this intra node
        dst_indices_list_pre_intra = [
            self._filter_dst_indices_within_this_intra_node(
                dst_indices=dst_indices,
                return_local_rank=return_local_rank,
            )
            for dst_indices in dst_indices_list
        ]

        # filter src index list along with output split size list
        # within this intra node
        src_index_list_pre_intra = []
        output_split_size_list_pre_intra = []
        for src_index, output_split_size in zip(src_index_list, output_split_size_list):
            if self._is_rank_within_this_intra_node(src_index):
                src_index_list_pre_intra.append(
                    self._to_local_rank_intra_node(src_index)
                    if return_local_rank
                    else src_index
                )
                output_split_size_list_pre_intra.append(output_split_size)

        # set pre-intra group-cast meta
        self.a2a_output_seqlen_pre_intra = sum(output_split_size_list_pre_intra)
        self.input_split_size_list_pre_intra = input_split_size_list_pre_intra
        self.dst_indices_list_pre_intra = dst_indices_list_pre_intra
        self.output_split_size_list_pre_intra = output_split_size_list_pre_intra
        self.src_index_list_pre_intra = src_index_list_pre_intra

        # Group pre-intra output splits stably by local intra-node source rank so
        # symm_group_cast_impl emits the exact same layout as all2all_v without
        # requiring changes to unperm_after_a2a_kwargs_hier or pre_process_fn_hier.
        sorted_pre_intra_pairs = sorted(
            zip(src_index_list_pre_intra, output_split_size_list_pre_intra),
            key=lambda pair: pair[0],
        )
        self.symm_cast_src_index_list_pre_intra = [p[0] for p in sorted_pre_intra_pairs]
        self.symm_cast_output_split_size_list_pre_intra = [
            p[1] for p in sorted_pre_intra_pairs
        ]

    def _build_group_cast_a2a_meta_args_pre_intra(self):
        (
            a2a_input_split_size_pre_intra,
            perm_range_gather_kwargs_pre_intra,
        ) = _calc_group_cast_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_pre_intra,
            dst_indices_list=self.dst_indices_list_pre_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
        )
        (
            a2a_output_split_size_pre_intra,
            _,
        ) = _calc_group_cast_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_pre_intra,
            src_index_list=self.src_index_list_pre_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
            calc_unperm_after_a2a_kwargs=False,
        )

        # set pre-intra a2a meta
        self.a2a_input_split_size_pre_intra = a2a_input_split_size_pre_intra
        self.a2a_output_split_size_pre_intra = a2a_output_split_size_pre_intra
        self.perm_range_gather_kwargs_pre_intra = perm_range_gather_kwargs_pre_intra

    def _build_group_cast_meta_args_inter_plus_half_post_intra(
        self,
        input_split_size_list: list[int],
        dst_indices_list: list[list[int]],
        return_local_rank: bool = False,
    ):
        # input split size list does not need to change
        input_split_size_list_inter = input_split_size_list

        # build dst indices list within this inter node
        dst_indices_list_inter = [
            list(
                set(
                    map(
                        self._to_local_rank_inter_node
                        if return_local_rank
                        else lambda r: r,
                        map(
                            self._to_rank_with_same_local_rank_intra_node,
                            filter(
                                lambda r: not self._is_rank_within_this_intra_node(r),
                                dst_indices,
                            ),
                        ),
                    )
                )
            )
            for dst_indices in dst_indices_list
        ]

        # all gather send info per rank within this inter node
        send_info_this_rank_inter = (
            input_split_size_list_inter,
            dst_indices_list_inter,
            dst_indices_list,
        )
        send_info_per_rank_inter: list[
            tuple[list[int], list[list[int]], list[list[int]]]
        ] = [
            None  # type: ignore
        ] * self.world_size_inter_node
        dist.all_gather_object(
            send_info_per_rank_inter,
            send_info_this_rank_inter,
            group=self.inter_group,
        )

        # build naive src index list and output split size list
        # within this inter node
        # as well as preparing group cast input meta args for the third step
        src_index_list_inter = []
        output_split_size_list_inter = []
        dst_indices_list_post_intra = []
        is_this_rank_in_dst_indices_inter = (  # noqa: E731
            lambda dst_indices: (self.local_rank_inter_node in dst_indices)
            if return_local_rank
            else (self.rank in dst_indices)
        )
        for i, (
            input_split_size_list_inter_ith_rank,
            dst_indices_list_inter_ith_rank,
            dst_indices_list_ith_rank,
        ) in enumerate(send_info_per_rank_inter):
            if i == self.local_rank_inter_node:
                continue

            src_index_inter = (
                i
                if return_local_rank
                else (i * self.world_size_intra_node + self.local_rank_intra_node)
            )
            for input_split_size_inter, dst_indices_inter, dst_indices in zip(
                input_split_size_list_inter_ith_rank,
                dst_indices_list_inter_ith_rank,
                dst_indices_list_ith_rank,
            ):
                if is_this_rank_in_dst_indices_inter(dst_indices_inter):
                    # append src index with corr. input split size for the second step
                    src_index_list_inter.append(src_index_inter)
                    output_split_size_list_inter.append(input_split_size_inter)

                    # append filtered dst indices for the third step
                    dst_indices_list_post_intra.append(
                        self._filter_dst_indices_within_this_intra_node(
                            dst_indices=dst_indices,
                            return_local_rank=return_local_rank,
                        )
                    )

        input_split_size_list_post_intra = output_split_size_list_inter

        # set inter group-cast meta
        self.a2a_output_seqlen_inter = sum(output_split_size_list_inter)
        self.input_split_size_list_inter = input_split_size_list_inter
        self.dst_indices_list_inter = dst_indices_list_inter
        self.output_split_size_list_inter = output_split_size_list_inter
        self.src_index_list_inter = src_index_list_inter

        # set half post-intra group-cast meta
        self.input_split_size_list_post_intra = input_split_size_list_post_intra
        self.dst_indices_list_post_intra = dst_indices_list_post_intra

    def _build_group_cast_a2a_meta_args_inter(self):
        (
            a2a_input_split_size_inter,
            perm_range_gather_kwargs_inter,
        ) = _calc_group_cast_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_inter,
            dst_indices_list=self.dst_indices_list_inter,
            world_size=self.world_size_inter_node,
            device=self.device,
        )
        (
            a2a_output_split_size_inter,
            _,
        ) = _calc_group_cast_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_inter,
            src_index_list=self.src_index_list_inter,
            world_size=self.world_size_inter_node,
            device=self.device,
            calc_unperm_after_a2a_kwargs=False,
        )

        # set inter a2a meta
        self.a2a_input_split_size_inter = a2a_input_split_size_inter
        self.a2a_output_split_size_inter = a2a_output_split_size_inter
        self.perm_range_gather_kwargs_inter = perm_range_gather_kwargs_inter

    def _build_group_cast_meta_args_rest_half_post_intra(
        self,
        return_local_rank: bool = False,
    ):
        # all gather send info per rank within this intra node
        send_info_this_rank_post_intra = (
            self.input_split_size_list_post_intra,
            self.dst_indices_list_post_intra,
        )
        send_info_per_rank_post_intra: list[tuple[list[int], list[list[int]]]] = [
            None  # type: ignore
        ] * self.world_size_intra_node
        dist.all_gather_object(
            send_info_per_rank_post_intra,
            send_info_this_rank_post_intra,
            group=self.intra_group,
        )

        # build naive src index list and output split size list
        # within this intra node
        src_index_list_post_intra = []
        output_split_size_list_post_intra = []
        is_this_rank_in_dst_indices_post_intra = (  # noqa: E731
            lambda dst_indices: (self.local_rank_intra_node in dst_indices)
            if return_local_rank
            else (self.rank in dst_indices)
        )
        for i, (
            input_split_size_list_post_intra_ith_rank,
            dst_indices_list_post_intra_ith_rank,
        ) in enumerate(send_info_per_rank_post_intra):
            src_index_post_intra = (
                i if return_local_rank else (i + self.first_rank_this_intra_node)
            )
            for input_split_size_post_intra, dst_indices_post_intra in zip(
                input_split_size_list_post_intra_ith_rank,
                dst_indices_list_post_intra_ith_rank,
            ):
                if is_this_rank_in_dst_indices_post_intra(dst_indices_post_intra):
                    # append src index with corr. input split size for the second step
                    src_index_list_post_intra.append(src_index_post_intra)
                    output_split_size_list_post_intra.append(
                        input_split_size_post_intra
                    )

        # set post-intra group-cast meta
        self.a2a_output_seqlen_post_intra = sum(output_split_size_list_post_intra)
        self.output_split_size_list_post_intra = output_split_size_list_post_intra
        self.src_index_list_post_intra = src_index_list_post_intra

    def _build_group_cast_a2a_meta_args_post_intra(self):
        (
            a2a_input_split_size_post_intra,
            perm_range_gather_kwargs_post_intra,
        ) = _calc_group_cast_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_post_intra,
            dst_indices_list=self.dst_indices_list_post_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
        )
        (
            a2a_output_split_size_post_intra,
            _,
        ) = _calc_group_cast_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_post_intra,
            src_index_list=self.src_index_list_post_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
            calc_unperm_after_a2a_kwargs=False,
        )

        # set post-intra a2a meta
        self.a2a_input_seqlen_post_intra = sum(a2a_input_split_size_post_intra)
        self.a2a_input_split_size_post_intra = a2a_input_split_size_post_intra
        self.a2a_output_split_size_post_intra = a2a_output_split_size_post_intra
        self.perm_range_gather_kwargs_post_intra = perm_range_gather_kwargs_post_intra

    def _build_symm_handle_on_intra_group(
        self,
        in_splits: list[int],
        out_splits: list[int],
        dst_indices: list[list[int]],
        src_index: list[int],
    ) -> GrpCollSymmHandle:
        in_tokens = sum(in_splits)
        out_tokens = sum(out_splits)
        local_meta = (
            list(in_splits),
            list(out_splits),
            [list(dsts) for dsts in dst_indices],
            list(src_index),
        )
        ws = self.world_size_intra_node
        if ws == 1:
            gathered: list[Any] = [local_meta]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_meta, group=self.intra_group)
        return GrpCollSymmHandle(
            num_tokens=in_tokens,
            num_recv_tokens=out_tokens,
            input_split_sizes_per_rank=[item[0] for item in gathered],
            output_split_sizes_per_rank=[item[1] for item in gathered],
            dst_indices_per_rank=[item[2] for item in gathered],
            src_index_per_rank=[item[3] for item in gathered],
        )

    def _build_group_cast_symm_handles_intra(self) -> None:
        self.symm_handle_pre_intra = self._build_symm_handle_on_intra_group(
            in_splits=self.input_split_size_list_pre_intra,
            out_splits=self.symm_cast_output_split_size_list_pre_intra,
            dst_indices=self.dst_indices_list_pre_intra,
            src_index=self.symm_cast_src_index_list_pre_intra,
        )
        self.symm_handle_dict_pre_intra: dict[str, GrpCollHandle | None] = {
            "group_cast": self.symm_handle_pre_intra,
            "group_reduce": self.symm_handle_pre_intra,
        }

        self.symm_handle_post_intra = self._build_symm_handle_on_intra_group(
            in_splits=self.input_split_size_list_post_intra,
            out_splits=self.output_split_size_list_post_intra,
            dst_indices=self.dst_indices_list_post_intra,
            src_index=self.src_index_list_post_intra,
        )
        self.symm_handle_dict_post_intra: dict[str, GrpCollHandle | None] = {
            "group_cast": self.symm_handle_post_intra,
            "group_reduce": self.symm_handle_post_intra,
        }

    def _build_group_cast_a2a_post_process_fn(
        self,
        output_split_size_list: list[int],
        src_index_list: list[int],
    ):
        rank_list_intra = list(
            range(self.first_rank_this_intra_node, self.last_rank_this_intra_node + 1)
        )
        rank_list_per_inter_wo_this_intra_node = [
            [
                r
                for inter_offset in range(self.world_size_inter_node)
                if not self._is_rank_within_this_intra_node(
                    r := inter_offset * self.world_size_intra_node + intra_offset
                )
            ]
            for intra_offset in range(self.world_size_intra_node)
        ]

        self.reorder_list_hier = rank_list_intra + list(
            chain(*rank_list_per_inter_wo_this_intra_node)
        )

        (
            _,
            self.unperm_after_a2a_kwargs_hier,
            # verbose
            self.unperm_split_size_list_hier,
            self.perm_index_list_hier,
            self.unperm_index_list_hier,
        ) = _calc_group_cast_a2a_output_meta_args(
            output_split_size_list=output_split_size_list,
            src_index_list=src_index_list,
            world_size=self.world_size,
            device=self.device,
            reorder_list=self.reorder_list_hier,
            calc_unperm_after_a2a_kwargs=True,
            return_verbose=True,
        )


def init_hier_group_cast_meta_solver(
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_indices: list[list[int]],
    src_index: list[int],
    rank: int,
    world_size: int,
    intra_group: dist.ProcessGroup,
    inter_group: dist.ProcessGroup,
    use_a2av_impl: bool = True,
    **kwargs,
) -> HierGroupCastMetaSolver:
    if "hier_group_cast_meta_solver" in kwargs:
        # if pre-calculated, directly return
        return kwargs.pop("hier_group_cast_meta_solver")

    return HierGroupCastMetaSolver(
        input_split_size_list=input_split_sizes,
        output_split_size_list=output_split_sizes,
        dst_indices_list=dst_indices,
        src_index_list=src_index,
        rank=rank,
        world_size=world_size,
        intra_group=intra_group,
        inter_group=inter_group,
        use_a2av_impl=use_a2av_impl,
    )


# Host meta interface
@overload
def hier_group_cast_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_indices: list[list[int]],
    src_index: list[int],
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs,
) -> WorkWithPostProcessFn:
    ...


# Device meta interface
@overload
def hier_group_cast_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: torch.Tensor,
    output_split_sizes: torch.Tensor,
    dst_indices: torch.Tensor,
    src_index: torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs,
) -> WorkWithPostProcessFn:
    ...


@nvtx.instrument
def hier_group_cast_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: list[int] | torch.Tensor,
    output_split_sizes: list[int] | torch.Tensor,
    dst_indices: list[list[int]] | torch.Tensor,
    src_index: list[int] | torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    **kwargs,
) -> WorkWithPostProcessFn:
    """Hierarchical group-cast implementation using all2all_v inter-node and
    either all2all_v or grpcoll_symm intra-node."""
    native_impl = env.comm.native_grpcoll_impl()
    assert (
        native_impl != NativeGrpCollImpl.V1
    ), "Hierarchical group-cast is not compatible with native grpcoll V1 implementation"
    use_symm_intra = native_impl == NativeGrpCollImpl.SYMM

    if not use_symm_intra:
        assert async_op, "A2A-based hierarchical group-cast only supports async_op"
    assert (
        output_tensor is not None
    ), "Hierarchical group-cast only supports output is given"
    assert is_list_type_all(
        [input_split_sizes, output_split_sizes, dst_indices, src_index], list
    ), (
        "Hierarchical group-cast only supports host meta interface, "
        "thus the input_split_sizes, output_split_sizes, dst_indices, src_index should all be list type"
    )
    assert not cast_lse, "Hierarchical group-cast does not support lse cast"
    assert (
        input_lse is None and output_lse is None
    ), "Hierarchical group-cast does not support lse tensors"

    kernel_barrier = kwargs.pop("kernel_barrier", None)
    assert (
        kernel_barrier is None
    ), "Hierarchical group-cast does not support kernel_barrier"
    kwargs.pop("buffer_name", None)
    kwargs.pop("native_grpcoll_handle_dict", None)

    # check shapes
    assert len(input_split_sizes) == len(dst_indices), (
        f"The length of input_split_sizes and dst_indices should be the same, "
        f"but got {len(input_split_sizes)=} and {len(dst_indices)=}"
    )
    assert len(output_split_sizes) == len(src_index), (
        f"The length of output_split_sizes and src_index should be the same, "
        f"but got {len(output_split_sizes)=} and {len(src_index)=}"
    )
    assert input_tensor.shape[0] == sum(input_split_sizes), (
        f"The sum of input_split_sizes should be equal to input_seqlen, "
        f"but got {sum(input_split_sizes)=} and {input_tensor.shape[0]=}"
    )
    assert output_tensor.shape[0] == sum(output_split_sizes), (
        f"The sum of output_split_sizes should be equal to output_seqlen, "
        f"but got {sum(output_split_sizes)=} and {output_tensor.shape[0]=}"
    )

    rank = kwargs.pop("rank", dist.get_rank(group))
    world_size = kwargs.pop("world_size", dist.get_world_size(group))

    intra_group = kwargs.pop("intra_group", None)
    inter_group = kwargs.pop("inter_group", None)
    assert intra_group is not None and inter_group is not None

    # ----    get hier group-cast meta solver     ---- #

    meta_solver: HierGroupCastMetaSolver = init_hier_group_cast_meta_solver(
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
        dst_indices=dst_indices,
        src_index=src_index,
        rank=rank,
        world_size=world_size,
        intra_group=intra_group,
        inter_group=inter_group,
        use_a2av_impl=not use_symm_intra,
        **kwargs,
    )
    assert (
        meta_solver.use_symm_intra == use_symm_intra
    ), "Mismatched cached HierGroupCastMetaSolver intra backend"

    if use_symm_intra:
        if not input_tensor.is_contiguous():
            input_tensor = input_tensor.contiguous()
        assert (
            output_tensor.is_contiguous()
        ), "Hierarchical group-cast with symm intra requires contiguous output_tensor"
        grpcoll_buffer_mgr.ensure_derived_group_initialized(
            parent_group=group, derived_group=intra_group
        )

    # ----    prepare a2a output buffer for inter     ---- #

    output_other_shape = output_tensor.shape[1:]
    a2a_output_inter = torch.empty(
        size=[meta_solver.a2a_output_seqlen_inter, *output_other_shape],
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )

    # ----    prepare a2a input buffer for inter     ---- #

    a2a_input_inter = range_gather(
        input=input_tensor,
        **meta_solver.perm_range_gather_kwargs_inter,
    )

    # ----    apply a2a for inter     ---- #

    work_inter = all2all_v(
        input=a2a_input_inter,
        output=a2a_output_inter,
        input_split_size_list=meta_solver.a2a_input_split_size_inter,
        output_split_size_list=meta_solver.a2a_output_split_size_inter,
        group=inter_group,
        async_op=async_op,
    )

    # ----    prepare output buffers for pre-/post-intra      ---- #

    out_pre_intra, out_post_intra = torch.split(
        output_tensor,
        [
            meta_solver.a2a_output_seqlen_pre_intra,
            meta_solver.a2a_output_seqlen_post_intra,
        ],
        dim=0,
    )

    side_stream = meta_solver.a2a_post_intra_side_stream

    if use_symm_intra:
        symm_cast_pre_intra = symm_group_cast_impl(
            input=input_tensor,
            output=out_pre_intra,
            input_split_sizes=meta_solver.input_split_size_list_pre_intra,
            output_split_sizes=meta_solver.symm_cast_output_split_size_list_pre_intra,
            dst_indices=meta_solver.dst_indices_list_pre_intra,
            src_index=meta_solver.symm_cast_src_index_list_pre_intra,
            group=intra_group,
            async_op=async_op,
            cast_lse=False,
            zero_copy=False,
            buffer_name=GrpCollBufferName.GroupCastDefault,
            native_grpcoll_handle_dict=meta_solver.symm_handle_dict_pre_intra,
        )
        work_pre_intra = symm_cast_pre_intra.work
        symm_cast_pre_intra.work = None
        symm_cast_pre_intra.post_process_fn = lambda *args, **kwargs: None

        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            work_inter.wait()
            symm_cast_post_intra = symm_group_cast_impl(
                input=a2a_output_inter,
                output=out_post_intra,
                input_split_sizes=meta_solver.input_split_size_list_post_intra,
                output_split_sizes=meta_solver.output_split_size_list_post_intra,
                dst_indices=meta_solver.dst_indices_list_post_intra,
                src_index=meta_solver.src_index_list_post_intra,
                group=intra_group,
                async_op=async_op,
                cast_lse=False,
                zero_copy=False,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=meta_solver.symm_handle_dict_post_intra,
            )
            symm_cast_post_intra._wait_work()
            a2a_output_inter.record_stream(side_stream)
            output_tensor.record_stream(side_stream)

        stashed_tensors = [a2a_input_inter, a2a_output_inter]
    else:
        a2a_input_pre_intra = range_gather(
            input=input_tensor,
            **meta_solver.perm_range_gather_kwargs_pre_intra,
        )

        work_pre_intra = all2all_v(
            input=a2a_input_pre_intra,
            output=out_pre_intra,
            input_split_size_list=meta_solver.a2a_input_split_size_pre_intra,
            output_split_size_list=meta_solver.a2a_output_split_size_pre_intra,
            group=intra_group,
            async_op=async_op,
        )

        a2a_input_post_intra = torch.empty(
            size=[meta_solver.a2a_input_seqlen_post_intra, *output_other_shape],
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )

        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            work_inter.wait()
            range_gather(
                input=a2a_output_inter,
                output=a2a_input_post_intra,
                **meta_solver.perm_range_gather_kwargs_post_intra,
            )

            work_post_intra = all2all_v(
                input=a2a_input_post_intra,
                output=out_post_intra,
                input_split_size_list=meta_solver.a2a_input_split_size_post_intra,
                output_split_size_list=meta_solver.a2a_output_split_size_post_intra,
                group=intra_group,
                async_op=async_op,
            )
            work_post_intra.wait()

        stashed_tensors = [
            a2a_input_pre_intra,
            a2a_input_inter,
            a2a_output_inter,
            a2a_input_post_intra,
        ]

    # ----    prepare work with hier group-cast post-process fn    ---- #

    post_process_fn_hier = meta_solver.make_group_cast_a2a_post_process_fn(
        stashed_tensors=stashed_tensors,
    )

    # side_stream waits for post-intra (and inter). Still must wait
    # work_pre_intra: for a2av PGNCCL needs Work.wait() to unstash, and for
    # symm_intra GeneralWork waits SymmEventWork onto caller_stream.
    work_with_post_process_fn = WorkWithPostProcessFn(
        work=GeneralWork([work_pre_intra, side_stream]),
        post_process_fn=post_process_fn_hier,
        async_op=async_op,
    )

    return work_with_post_process_fn


hier_group_cast_impl_with_a2av = hier_group_cast_impl


# ------------------        hierarchical a2av group reduce       ------------------ #


class HierGroupReduceMetaSolver(HierGroupCastMetaSolver):
    def __init__(
        self,
        input_split_size_list: list[int],
        output_split_size_list: list[int],
        dst_index_list: list[int],
        src_indices_list: list[list[int]],
        rank: int,
        world_size: int,
        intra_group: dist.ProcessGroup,
        inter_group: dist.ProcessGroup,
        use_a2av_impl: bool = True,
        deterministic: bool = False,
    ):
        assert len(input_split_size_list) == len(dst_index_list), (
            f"input_split_size_list ({len(input_split_size_list)}) must match "
            f"dst_index_list ({len(dst_index_list)})"
        )
        input_split_size_list, dst_index_list = _normalize_split_rank_pairs(
            split_sizes=input_split_size_list,
            rank_indices=dst_index_list,
            world_size=world_size,
            split_name="input_split_size",
            rank_name="dst_index",
        )

        # --------   init the symmetric hier group-cast meta solver  -------- #

        super().__init__(
            input_split_size_list=output_split_size_list,
            output_split_size_list=input_split_size_list,
            dst_indices_list=src_indices_list,
            src_index_list=dst_index_list,
            rank=rank,
            world_size=world_size,
            intra_group=intra_group,
            inter_group=inter_group,
            use_a2av_impl=use_a2av_impl,
        )

        self._build(deterministic)

    @classmethod
    def make_from_sym_hier_group_cast_meta_solver(
        cls,
        sym_hier_group_cast_meta_solver: HierGroupCastMetaSolver,
        deterministic: bool = False,
    ) -> "HierGroupReduceMetaSolver":
        if isinstance(sym_hier_group_cast_meta_solver, cls):
            if sym_hier_group_cast_meta_solver.deterministic == deterministic:
                return sym_hier_group_cast_meta_solver
            instance = cls.__new__(cls)
            instance.__dict__.update(sym_hier_group_cast_meta_solver.__dict__)
            instance._rebuild_deterministic(deterministic)
            return instance
        instance = cls.__new__(cls)
        instance.__dict__.update(sym_hier_group_cast_meta_solver.__dict__)
        instance._build(deterministic)
        return instance

    def _rebuild_deterministic(self, deterministic: bool) -> None:
        # Avoid re-running _build on an already-constructed HierGroupReduceMetaSolver
        # because _build swaps pre/post/inter input and output split lists in place.
        self.deterministic = deterministic
        if self.use_a2av_impl:
            (
                _,
                self.range_reduce_kwargs_pre_intra,
            ) = _calc_group_reduce_a2a_output_meta_args(
                output_split_size_list=self.output_split_size_list_pre_intra,
                src_indices_list=self.src_indices_list_pre_intra,
                world_size=self.world_size_intra_node,
                device=self.device,
                deterministic=self.deterministic,
            )
            (
                _,
                self.range_reduce_kwargs_post_intra,
            ) = _calc_group_reduce_a2a_output_meta_args(
                output_split_size_list=self.output_split_size_list_post_intra,
                src_indices_list=self.src_indices_list_post_intra,
                world_size=self.world_size_intra_node,
                device=self.device,
                deterministic=self.deterministic,
            )
        _, self.range_reduce_kwargs_inter = _calc_group_reduce_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_inter,
            src_indices_list=self.src_indices_list_inter,
            world_size=self.world_size_inter_node,
            device=self.device,
            deterministic=self.deterministic,
        )

    def get_group_reduce_meta_pre_intra(self):
        return (
            self.input_split_size_list_pre_intra,
            self.output_split_size_list_pre_intra,
            self.dst_index_list_pre_intra,
            self.src_indices_list_pre_intra,
        )

    def get_group_reduce_meta_inter(self):
        return (
            self.input_split_size_list_inter,
            self.output_split_size_list_inter,
            self.dst_index_list_inter,
            self.src_indices_list_inter,
        )

    def get_group_reduce_meta_post_intra(self):
        return (
            self.input_split_size_list_post_intra,
            self.output_split_size_list_post_intra,
            self.dst_index_list_post_intra,
            self.src_indices_list_post_intra,
        )

    def make_group_reduce_a2a_post_process_fn(
        self,
        a2a_output_pre_intra: torch.Tensor | None,
        a2a_output_inter: torch.Tensor,
        stashed_tensors: list[torch.Tensor] | None = None,
        acc_output: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        post_process_fn_pre_intra = (
            partial(
                sum_reduce_output,  # TODO: support other reduce ops
                a2a_output=a2a_output_pre_intra,
                range_reduce_kwargs=self.range_reduce_kwargs_pre_intra,
            )
            if a2a_output_pre_intra is not None
            else None
        )

        def post_process_fn_inter(target_tensor: torch.Tensor) -> torch.Tensor:
            eff_inter_out = (
                a2a_output_inter.to(target_tensor.dtype)
                if a2a_output_inter.dtype != target_tensor.dtype
                else a2a_output_inter
            )
            return sum_reduce_output(
                target_tensor,
                a2a_output=eff_inter_out,
                range_reduce_kwargs=self.range_reduce_kwargs_inter,
            )

        def post_process_fn_hier(output_tensor: torch.Tensor) -> torch.Tensor:
            try:
                if acc_output is None:
                    if post_process_fn_pre_intra is not None:
                        post_process_fn_pre_intra(output_tensor)
                    post_process_fn_inter(output_tensor)
                else:
                    if post_process_fn_pre_intra is not None:
                        post_process_fn_pre_intra(acc_output)
                    post_process_fn_inter(acc_output)
                    merge_dtype = max_fp_dtype(output_tensor.dtype, acc_output.dtype)
                    if merge_dtype == output_tensor.dtype:
                        output_tensor.add_(acc_output.to(output_tensor.dtype))
                    else:
                        output_tensor.copy_(
                            output_tensor.to(merge_dtype).add_(
                                acc_output.to(merge_dtype)
                            )
                        )
            finally:
                # Record caller stream usage before dropping stashed references so
                # CUDACachingAllocator cannot recycle buffers read on a different wait stream.
                cur_stream = torch.cuda.current_stream()
                for t in (a2a_output_inter, a2a_output_pre_intra, acc_output):
                    if t is not None and t is not output_tensor and t.is_cuda:
                        t.record_stream(cur_stream)
                nonlocal stashed_tensors  # noqa: F824
                if stashed_tensors is not None:
                    stashed_tensors.clear()

            return output_tensor

        return post_process_fn_hier

    def _build(self, deterministic: bool = False):
        self.deterministic = deterministic

        # ----   build group-reduce meta for pre-intra  ---- #

        self._build_group_reduce_meta_args_pre_intra()

        # ----   build a2a or symm meta for pre-intra  ---- #

        if self.use_a2av_impl:
            self._build_group_reduce_a2a_meta_args_pre_intra()
        else:
            self._build_group_reduce_symm_meta_args_pre_intra()

        # ----   build group-reduce meta for post-intra  ---- #

        self._build_group_reduce_meta_args_post_intra()

        # ----   build a2a or symm meta for post-intra  ---- #

        if self.use_a2av_impl:
            self._build_group_reduce_a2a_meta_args_post_intra()
        else:
            self._build_group_reduce_symm_meta_args_post_intra()

        # ----   build group-reduce meta for inter  ---- #

        self._build_group_reduce_meta_args_inter()

        # ----   build a2a meta and side stream for inter  ---- #

        self._build_group_reduce_a2a_meta_args_inter()
        self.a2a_inter_side_stream = torch.cuda.Stream()

        # ----   build hier group-reduce a2a pre-process fn ---- #

        self._build_group_reduce_a2a_pre_process_fn()

    def _build_group_reduce_symm_meta_args_pre_intra(self) -> None:
        self.symm_reduce_input_split_size_list_pre_intra = (
            self.symm_cast_output_split_size_list_pre_intra
        )
        self.symm_reduce_dst_index_list_pre_intra = (
            self.symm_cast_src_index_list_pre_intra
        )
        self.symm_reduce_output_split_size_list_pre_intra = (
            self.output_split_size_list_pre_intra
        )
        self.symm_reduce_src_indices_list_pre_intra = self.src_indices_list_pre_intra

        self.a2a_input_seqlen_pre_intra = self.a2a_output_seqlen_pre_intra
        self.a2a_output_seqlen_pre_intra = sum(self.output_split_size_list_pre_intra)

    def _build_group_reduce_symm_meta_args_post_intra(self) -> None:
        self.a2a_input_seqlen_post_intra = self.a2a_output_seqlen_post_intra
        self.a2a_output_seqlen_post_intra = sum(self.output_split_size_list_post_intra)

    def _build_group_reduce_meta_args_pre_intra(self):
        # build from symmetric group-cast pre-intra meta args
        (
            self.output_split_size_list_pre_intra,
            self.input_split_size_list_pre_intra,
            self.src_indices_list_pre_intra,
            self.dst_index_list_pre_intra,
        ) = self.get_group_cast_meta_pre_intra()

    def _build_group_reduce_a2a_meta_args_pre_intra(self):
        # a2a input meta args
        (
            self.a2a_input_split_size_pre_intra,
            _,  # perm_range_gather_kwargs_pre_intra,
        ) = _calc_group_reduce_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_pre_intra,
            dst_index_list=self.dst_index_list_pre_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
        )

        # a2a output meta args
        (
            self.a2a_output_split_size_pre_intra,
            self.range_reduce_kwargs_pre_intra,
        ) = _calc_group_reduce_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_pre_intra,
            src_indices_list=self.src_indices_list_pre_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
            deterministic=self.deterministic,
        )

        # get the pre-intra a2a input seqlen from the corr. a2a output seqlen for hier group-cast
        self.a2a_input_seqlen_pre_intra = self.a2a_output_seqlen_pre_intra
        # sanity check
        assert self.a2a_input_seqlen_pre_intra == sum(
            self.a2a_input_split_size_pre_intra
        )

        # reset the pre-intra a2a output seqlen
        self.a2a_output_seqlen_pre_intra = sum(self.a2a_output_split_size_pre_intra)

    def _build_group_reduce_meta_args_post_intra(self):
        # build from symmetric group-cast post-intra meta args
        (
            self.output_split_size_list_post_intra,
            self.input_split_size_list_post_intra,
            self.src_indices_list_post_intra,
            self.dst_index_list_post_intra,
        ) = self.get_group_cast_meta_post_intra()

    def _build_group_reduce_a2a_meta_args_post_intra(self):
        # a2a input meta args
        (
            self.a2a_input_split_size_post_intra,
            _,  # perm_range_gather_kwargs_post_intra,
        ) = _calc_group_reduce_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_post_intra,
            dst_index_list=self.dst_index_list_post_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
        )

        # a2a output meta args
        (
            self.a2a_output_split_size_post_intra,
            self.range_reduce_kwargs_post_intra,
        ) = _calc_group_reduce_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_post_intra,
            src_indices_list=self.src_indices_list_post_intra,
            world_size=self.world_size_intra_node,
            device=self.device,
            deterministic=self.deterministic,
        )

        # get the post-intra a2a input/output seqlen from the corr. a2a output/input seqlen for hier group-cast
        (
            self.a2a_input_seqlen_post_intra,
            self.a2a_output_seqlen_post_intra,
        ) = (
            self.a2a_output_seqlen_post_intra,
            self.a2a_input_seqlen_post_intra,
        )

        # sanity check
        assert self.a2a_input_seqlen_post_intra == sum(
            self.a2a_input_split_size_post_intra
        )
        assert self.a2a_output_seqlen_post_intra == sum(
            self.a2a_output_split_size_post_intra
        )

    def _build_group_reduce_meta_args_inter(self):
        # build from symmetric group-cast inter meta args
        (
            self.output_split_size_list_inter,
            self.input_split_size_list_inter,
            self.src_indices_list_inter,
            self.dst_index_list_inter,
        ) = self.get_group_cast_meta_inter()

    def _build_group_reduce_a2a_meta_args_inter(self):
        # a2a input meta args
        (
            self.a2a_input_split_size_inter,
            _,  # perm_range_gather_kwargs_inter
        ) = _calc_group_reduce_a2a_input_meta_args(
            input_split_size_list=self.input_split_size_list_inter,
            dst_index_list=self.dst_index_list_inter,
            world_size=self.world_size_inter_node,
            device=self.device,
        )

        # a2a output meta args
        (
            self.a2a_output_split_size_inter,
            self.range_reduce_kwargs_inter,
        ) = _calc_group_reduce_a2a_output_meta_args(
            output_split_size_list=self.output_split_size_list_inter,
            src_indices_list=self.src_indices_list_inter,
            world_size=self.world_size_inter_node,
            device=self.device,
            deterministic=self.deterministic,
        )

        # get the inter a2a input seqlen from the corr. a2a output seqlen for hier group-cast
        self.a2a_input_seqlen_inter = self.a2a_output_seqlen_inter
        # sanity check
        assert self.a2a_input_seqlen_inter == sum(self.a2a_input_split_size_inter)

        # reset the inter a2a output seqlen
        self.a2a_output_seqlen_inter = sum(self.a2a_output_split_size_inter)

    def _build_group_reduce_a2a_pre_process_fn(self):
        self.perm_split_size_list_hier = [
            self.unperm_split_size_list_hier[idx] for idx in self.unperm_index_list_hier
        ]
        self.perm_before_a2a_kwargs_hier = (
            _calc_unperm_range_gather_kwargs_from_split_size_list(
                split_size_list=self.perm_split_size_list_hier,
                unpermute_index_list=self.perm_index_list_hier,
                device=self.device,
            )
        )

        self.pre_process_fn_hier = partial(
            unpermute_output, unperm_after_a2a_kwargs=self.perm_before_a2a_kwargs_hier
        )


def init_hier_group_reduce_meta_solver(
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_index: list[int],
    src_indices: list[list[int]],
    rank: int,
    world_size: int,
    intra_group: dist.ProcessGroup,
    inter_group: dist.ProcessGroup,
    use_a2av_impl: bool = True,
    **kwargs,
) -> HierGroupReduceMetaSolver:
    deterministic = bool(kwargs.pop("deterministic", False))
    if "hier_group_reduce_meta_solver" in kwargs:
        cached_solver = kwargs.pop("hier_group_reduce_meta_solver")
        if cached_solver.deterministic == deterministic:
            return cached_solver
        return HierGroupReduceMetaSolver.make_from_sym_hier_group_cast_meta_solver(
            sym_hier_group_cast_meta_solver=cached_solver,
            deterministic=deterministic,
        )

    if "sym_hier_group_cast_meta_solver" in kwargs:
        # if the symmetric hier group-cast meta solver exists
        # then use it to build the hier group-reduce meta solver to avoid re-calculating
        return HierGroupReduceMetaSolver.make_from_sym_hier_group_cast_meta_solver(
            sym_hier_group_cast_meta_solver=kwargs.pop(
                "sym_hier_group_cast_meta_solver"
            ),
            deterministic=deterministic,
        )

    return HierGroupReduceMetaSolver(
        input_split_size_list=input_split_sizes,
        output_split_size_list=output_split_sizes,
        dst_index_list=dst_index,
        src_indices_list=src_indices,
        rank=rank,
        world_size=world_size,
        intra_group=intra_group,
        inter_group=inter_group,
        use_a2av_impl=use_a2av_impl,
        deterministic=deterministic,
    )


# Host meta interface
@overload
def hier_group_reduce_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: list[int],
    output_split_sizes: list[int],
    dst_index: list[int],
    src_indices: list[list[int]],
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    *,
    deterministic: bool = False,
    **kwargs,
) -> WorkWithPostProcessFn:
    ...


# Device meta interface
@overload
def hier_group_reduce_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: torch.Tensor,
    output_split_sizes: torch.Tensor,
    dst_index: torch.Tensor,
    src_indices: torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    *,
    deterministic: bool = False,
    **kwargs,
) -> WorkWithPostProcessFn:
    ...


@nvtx.instrument
def hier_group_reduce_impl(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor | None,
    input_split_sizes: list[int] | torch.Tensor,
    output_split_sizes: list[int] | torch.Tensor,
    dst_index: list[int] | torch.Tensor,
    src_indices: list[list[int]] | torch.Tensor,
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
    *,
    deterministic: bool = False,
    **kwargs,
) -> WorkWithPostProcessFn:
    """Hierarchical group-reduce implementation using all2all_v inter-node and
    either all2all_v or grpcoll_symm intra-node."""
    native_impl = env.comm.native_grpcoll_impl()
    assert (
        native_impl != NativeGrpCollImpl.V1
    ), "Hierarchical group-reduce is not compatible with native grpcoll V1 implementation"
    use_symm_intra = native_impl == NativeGrpCollImpl.SYMM

    assert (
        acc_reduce and output_tensor is not None
    ), "Hierarchical group-reduce only supports acc_reduce=True and output is given"
    if not use_symm_intra:
        assert async_op, "A2A-based hierarchical group-reduce only supports async_op"
        assert (
            comm_dtype is None or comm_dtype == input_tensor.dtype
        ), "A2A-based hierarchical group-reduce does not support comm_dtype different from input.dtype"
    assert reduce_op == "sum", "Hierarchical group-reduce only supports sum reduction"
    assert (
        input_lse is None and output_lse is None
    ), "Hierarchical group-reduce does not support lse tensors"
    assert is_list_type_all(
        [input_split_sizes, output_split_sizes, dst_index, src_indices], list
    ), (
        "Hierarchical group-reduce only supports host meta interface, "
        "thus the input_split_sizes, output_split_sizes, dst_index, src_indices should all be list type"
    )

    kernel_barrier = kwargs.pop("kernel_barrier", None)
    assert (
        kernel_barrier is None
    ), "Hierarchical group-reduce does not support kernel_barrier"
    kwargs.pop("buffer_name", None)
    kwargs.pop("native_grpcoll_handle_dict", None)

    # check shape
    assert len(input_split_sizes) == len(dst_index), (
        f"input_split_sizes and dst_index should have the same length, "
        f"but got {len(input_split_sizes)=} and {len(dst_index)=}"
    )
    assert len(output_split_sizes) == len(src_indices), (
        f"output_split_sizes and src_indices should have the same length, "
        f"but got {len(output_split_sizes)=} and {len(src_indices)=}"
    )
    assert input_tensor.shape[0] == sum(input_split_sizes), (
        f"The sum of input_split_sizes should be equal to input_seqlen, "
        f"but got {sum(input_split_sizes)=} and {input_tensor.shape[0]=}"
    )
    assert output_tensor.shape[0] == sum(output_split_sizes), (
        f"The sum of output_split_sizes should be equal to output_seqlen, "
        f"but got {sum(output_split_sizes)=} and {output_tensor.shape[0]=}"
    )

    rank = kwargs.pop("rank", dist.get_rank(group))
    world_size = kwargs.pop("world_size", dist.get_world_size(group))

    intra_group = kwargs.pop("intra_group", None)
    inter_group = kwargs.pop("inter_group", None)
    assert intra_group is not None and inter_group is not None

    eff_deterministic = (
        bool(deterministic)
        or torch.are_deterministic_algorithms_enabled()
        or env.general.is_deterministic_mode_enable()
    )

    # ----    get hier group-reduce meta solver     ---- #

    meta_solver: HierGroupReduceMetaSolver = init_hier_group_reduce_meta_solver(
        input_split_sizes=input_split_sizes,
        output_split_sizes=output_split_sizes,
        dst_index=dst_index,
        src_indices=src_indices,
        rank=rank,
        world_size=world_size,
        intra_group=intra_group,
        inter_group=inter_group,
        use_a2av_impl=not use_symm_intra,
        deterministic=eff_deterministic,
        **kwargs,
    )
    assert (
        meta_solver.use_symm_intra == use_symm_intra
    ), "Mismatched cached HierGroupReduceMetaSolver intra backend"

    eff_comm_dtype = input_tensor.dtype if comm_dtype is None else comm_dtype
    if use_symm_intra:
        assert (
            output_tensor.is_contiguous()
        ), "Hierarchical group-reduce with symm intra requires contiguous output_tensor"
        grpcoll_buffer_mgr.ensure_derived_group_initialized(
            parent_group=group, derived_group=intra_group
        )

    # ----    hier group-reduce pre-process    ---- #

    perm_input_tensor = meta_solver.pre_process_fn_hier(input_tensor)

    # ----    prepare input buffer for pre-/post-intra    ---- #

    in_pre_intra, in_post_intra = torch.split(
        perm_input_tensor,
        [
            meta_solver.a2a_input_seqlen_pre_intra,
            meta_solver.a2a_input_seqlen_post_intra,
        ],
        dim=0,
    )

    output_other_shape = output_tensor.shape[1:]
    a2a_output_inter = torch.empty(
        size=[meta_solver.a2a_output_seqlen_inter, *output_other_shape],
        dtype=eff_comm_dtype,
        device=input_tensor.device,
    )
    side_stream = meta_solver.a2a_inter_side_stream

    if use_symm_intra:
        a2a_input_inter = torch.empty(
            size=[meta_solver.a2a_input_seqlen_inter, *output_other_shape],
            dtype=eff_comm_dtype,
            device=input_tensor.device,
        )

        symm_reduce_post_intra = symm_group_reduce_impl(
            input=in_post_intra,
            output=a2a_input_inter,
            input_split_sizes=meta_solver.input_split_size_list_post_intra,
            output_split_sizes=meta_solver.output_split_size_list_post_intra,
            dst_index=meta_solver.dst_index_list_post_intra,
            src_indices=meta_solver.src_indices_list_post_intra,
            group=intra_group,
            async_op=async_op,
            reduce_op="sum",
            acc_reduce=False,
            comm_dtype=eff_comm_dtype,
            buffer_name=GrpCollBufferName.GroupReduceQO,
            deterministic=eff_deterministic,
            native_grpcoll_handle_dict=meta_solver.symm_handle_dict_post_intra,
        )

        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            symm_reduce_post_intra._wait_work()
            in_post_intra.record_stream(side_stream)
            a2a_input_inter.record_stream(side_stream)

            work_inter = all2all_v(
                input=a2a_input_inter,
                output=a2a_output_inter,
                input_split_size_list=meta_solver.a2a_input_split_size_inter,
                output_split_size_list=meta_solver.a2a_output_split_size_inter,
                group=inter_group,
                async_op=async_op,
            )
            work_inter.wait()
            a2a_output_inter.record_stream(side_stream)

        # Isolate this call's pre_intra + inter delta in eff_comm_dtype whenever it differs
        # from output_tensor.dtype so low-precision intermediates do not overflow and
        # multi-stage overlap reductions do not overwrite earlier stages.
        acc_output = (
            torch.zeros_like(output_tensor, dtype=eff_comm_dtype)
            if eff_comm_dtype != output_tensor.dtype
            else None
        )
        symm_reduce_pre_intra = symm_group_reduce_impl(
            input=in_pre_intra,
            output=output_tensor if acc_output is None else acc_output,
            input_split_sizes=meta_solver.symm_reduce_input_split_size_list_pre_intra,
            output_split_sizes=meta_solver.symm_reduce_output_split_size_list_pre_intra,
            dst_index=meta_solver.symm_reduce_dst_index_list_pre_intra,
            src_indices=meta_solver.symm_reduce_src_indices_list_pre_intra,
            group=intra_group,
            async_op=async_op,
            reduce_op="sum",
            acc_reduce=(acc_output is None),
            comm_dtype=eff_comm_dtype,
            buffer_name=GrpCollBufferName.GroupReduceDefault,
            deterministic=eff_deterministic,
            native_grpcoll_handle_dict=meta_solver.symm_handle_dict_pre_intra,
        )
        work_pre_intra = symm_reduce_pre_intra.work
        symm_reduce_pre_intra.work = None
        symm_reduce_pre_intra.post_process_fn = lambda *args, **kwargs: None

        stashed_tensors = [
            perm_input_tensor,
            a2a_input_inter,
            a2a_output_inter,
        ]
        if acc_output is not None:
            stashed_tensors.append(acc_output)
        post_process_fn_hier = meta_solver.make_group_reduce_a2a_post_process_fn(
            a2a_output_pre_intra=None,
            a2a_output_inter=a2a_output_inter,
            stashed_tensors=stashed_tensors,
            acc_output=acc_output,
        )
    else:
        a2a_output_post_intra = torch.empty(
            size=[meta_solver.a2a_output_seqlen_post_intra, *output_other_shape],
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )

        work_post_intra = all2all_v(
            input=in_post_intra,
            output=a2a_output_post_intra,
            input_split_size_list=meta_solver.a2a_input_split_size_post_intra,
            output_split_size_list=meta_solver.a2a_output_split_size_post_intra,
            group=intra_group,
            async_op=async_op,
        )

        # NOTE: since it needs to be reduced, we need a zero buffer
        a2a_input_inter = torch.zeros(
            size=[meta_solver.a2a_input_seqlen_inter, *output_other_shape],
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )

        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            work_post_intra.wait()
            range_reduce(
                input=a2a_output_post_intra,
                output=a2a_input_inter,
                **meta_solver.range_reduce_kwargs_post_intra,
            )

            work_inter = all2all_v(
                input=a2a_input_inter,
                output=a2a_output_inter,
                input_split_size_list=meta_solver.a2a_input_split_size_inter,
                output_split_size_list=meta_solver.a2a_output_split_size_inter,
                group=inter_group,
                async_op=async_op,
            )
            work_inter.wait()

        a2a_output_pre_intra = torch.empty(
            size=[meta_solver.a2a_output_seqlen_pre_intra, *output_other_shape],
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )

        work_pre_intra = all2all_v(
            input=in_pre_intra,
            output=a2a_output_pre_intra,
            input_split_size_list=meta_solver.a2a_input_split_size_pre_intra,
            output_split_size_list=meta_solver.a2a_output_split_size_pre_intra,
            group=intra_group,
            async_op=async_op,
        )

        post_process_fn_hier = meta_solver.make_group_reduce_a2a_post_process_fn(
            a2a_output_pre_intra=a2a_output_pre_intra,
            a2a_output_inter=a2a_output_inter,
            stashed_tensors=[
                a2a_input_inter,
                a2a_output_post_intra,
            ],
        )

    # NOTE: wait both pre_intra and side_stream (post_intra + inter).
    work_with_post_process_fn = WorkWithPostProcessFn(
        work=GeneralWork([work_pre_intra, side_stream]),
        post_process_fn=post_process_fn_hier,
        async_op=async_op,
    )

    return work_with_post_process_fn


hier_group_reduce_impl_with_a2av = hier_group_reduce_impl
