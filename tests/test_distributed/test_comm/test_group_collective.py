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

import contextlib
import importlib
import importlib.util
import itertools
import unittest
from collections.abc import Sequence
from functools import partial
from typing import Any, Callable, TypeVar

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

from magi_attention.api.functools import pad_at_dim
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._a2av_grpcoll_impl import (
    a2av_group_cast_impl,
    a2av_group_reduce_impl,
)
from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._group_collective_hier import (
    HierGroupCastMetaSolver,
    HierGroupReduceMetaSolver,
    init_hier_group_cast_meta_solver,
    init_hier_group_reduce_meta_solver,
)
from magi_attention.comm.primitive.grpcoll._handle import (
    GrpCollHandle,
    GrpCollInterHandle,
    GrpCollIntraHandle,
    GrpCollSymmHandle,
)
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.comm.primitive.grpcoll._symm_buffer import (
    GrpCollSymmCastResult,
    SymmGrpCollBuffer,
)
from magi_attention.comm.primitive.grpcoll.utils import (
    sanity_check_for_group_cast_meta_args_per_rank,
    sanity_check_for_group_reduce_meta_args_per_rank,
)
from magi_attention.comm.work import WorkWithPostProcessFn
from magi_attention.common.enum import (
    GroupReduceOp,
    GrpCollBufferName,
    NativeGrpCollImpl,
)
from magi_attention.magi_attn_ext import KernelBarrier
from magi_attention.testing import parameterize
from magi_attention.testing.dist_common import (
    DistTestBase,
    should_run_world_size,
    skip_if_world_size_filtered,
    with_comms,
)
from magi_attention.testing.grpcoll_symm_cases import (
    LoopbackTcpStoreMixin,
    SymmCastRouteCase,
    SymmReduceRouteCase,
    generate_symm_cast_route_cases,
    generate_symm_reduce_route_cases,
    strip_right_padded_input_splits,
    strip_right_padded_output_splits,
)
from magi_attention.testing.precision import assert_close
from magi_attention.testing.utils import switch_env, switch_envvar_context
from magi_attention.utils import wrap_to_list

SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)
symm: Any = (
    importlib.import_module("magi_attention.magi_attn_comm_symm")
    if SYMM_GRPCOLL_AVAILABLE
    else None
)


class TestGroupCollective(LoopbackTcpStoreMixin, DistTestBase):
    def init_pg(self):
        super().init_pg()

        # -----    set up for hier comm   ---- #

        self.hier_comm_envvar = "MAGI_ATTENTION_HIERARCHICAL_COMM"
        self.switch_hier_comm_context = partial(
            switch_envvar_context, envvar_name=self.hier_comm_envvar
        )

        world_size_inter_node, world_size_intra_node = {
            1: (1, 1),
            2: (1, 2),
            3: (3, 1),
            4: (2, 2),
            5: (1, 5),
            6: (3, 2),
            7: (1, 7),
            8: (2, 4),
        }[self.world_size]
        device_mesh = init_device_mesh(
            device_type="cuda",
            mesh_shape=(world_size_inter_node, world_size_intra_node),
            mesh_dim_names=("inter", "intra"),
        )
        self.intra_group = device_mesh.get_group("intra")
        self.inter_group = device_mesh.get_group("inter")

        # -----    set up for native grpcoll   ---- #

        self.native_grpcoll_envvar = "MAGI_ATTENTION_NATIVE_GRPCOLL"
        self.switch_native_grpcoll_context = partial(
            switch_envvar_context, envvar_name=self.native_grpcoll_envvar
        )

        self.v1_grpcoll_available = (
            importlib.util.find_spec("magi_attention.magi_attn_comm") is not None
        )
        self.native_grpcoll_registered = True
        self.native_grpcoll_init_err: Exception | None = None
        init_env_ctx = (
            switch_env(self.native_grpcoll_envvar, "0")
            if not self.v1_grpcoll_available
            else contextlib.nullcontext()
        )
        try:
            with init_env_ctx:
                grpcoll_buffer_mgr.initialize(
                    group=self.process_group,
                    config=GrpCollConfig(
                        num_sms=self.num_sms_for_native_grpcoll,
                        nvl_chunk_size=8,
                        nvl_buffer_size=256,
                        rdma_chunk_size=8,
                        rdma_buffer_size=256,
                        num_nvl_bytes=int(1e9),
                        num_rdma_bytes=0,
                    ),
                )
        except Exception as e:
            self.native_grpcoll_registered = False
            self.native_grpcoll_init_err = e
            print(
                f"The NCCL group {self.process_group} cannot be registered due to error: \n{e}\n"
            )

    def destroy_pg(self) -> None:
        if getattr(self, "intra_group", None) is not None:
            grpcoll_buffer_mgr.release_group(self.intra_group)
        grpcoll_buffer_mgr.release_group(self.process_group)
        super().destroy_pg()

    @property
    def device(self) -> int:
        return torch.cuda.current_device()

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def world_size(self) -> int:
        # TODO: add test cases for world size > 4
        return 4

    @property
    def num_heads(self) -> int:
        return 4

    @property
    def head_dim(self) -> int:
        return 128

    @property
    def hidden_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def num_sms_for_native_grpcoll(self) -> int:
        return 20

    @property
    def num_channels_for_native_grpcoll(self) -> int:
        return self.num_sms_for_native_grpcoll // 2

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    @parameterize(
        "test_case",
        [
            {
                "name": "naive_a2a",
                "world_size": 4,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "expected_recv_buffer_per_rank": [
                    [0, 4, 8, 12],
                    [1, 5, 9, 13],
                    [2, 6, 10, 14],
                    [3, 7, 11, 15],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                "dst_indices_list_per_rank": [
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                ],
                "src_index_list_per_rank": [
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                ],
            },
            {
                "name": "naive_a2a_v",
                "world_size": 4,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    [8, 9, 10, 11, 12, 13, 14, 15],
                    [16, 17, 18, 19, 20, 21, 22, 23],
                    [24, 25, 26, 27, 28, 29, 30, 31],
                ],
                "expected_recv_buffer_per_rank": [
                    [0, 1, 8, 16, 17, 18, 24, 25],
                    [2, 3, 9, 10, 11, 19, 26],
                    [4, 5, 12, 20, 27, 28],
                    [6, 7, 13, 14, 15, 21, 22, 23, 29, 30, 31],
                ],
                "input_split_size_list_per_rank": [
                    [2, 2, 2, 2],
                    [1, 3, 1, 3],
                    [3, 1, 1, 3],
                    [2, 1, 2, 3],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 3, 2],
                    [2, 3, 1, 1],
                    [2, 1, 1, 2],
                    [2, 3, 3, 3],
                ],
                "dst_indices_list_per_rank": [
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                ],
                "src_index_list_per_rank": [
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                ],
            },
            {
                "name": "normal_group_cast_case1",
                "world_size": 4,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "expected_recv_buffer_per_rank": [
                    [5, 9, 13],
                    [0, 1, 10, 11, 2, 12, 13],
                    [2, 3, 6, 7, 14, 15],
                    [4, 5, 8, 9],
                ],
                "input_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1],
                    [2, 2, 1, 1, 1],
                    [1, 1, 2, 2],
                    [1, 1, 1, 1],
                ],
                "dst_indices_list_per_rank": [
                    [[1], [1, 2], [2]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
                "src_index_list_per_rank": [
                    [1, 2, 3],
                    [0, 2, 0, 3, 3],
                    [0, 0, 1, 3],
                    [1, 1, 2, 2],
                ],
            },
            {
                "name": "normal_group_cast_case2_with_lse",
                "world_size": 4,
                "cast_lse": True,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "send_lse_buffer_per_rank": [
                    [0.1, 1.2, 2.3, 3.4],
                    [4.5, 5.6, 6.7, 7.8],
                    [8.9, 9.1, 10.2, 11.3],
                    [12.4, 13.5, 14.6, 15.7],
                ],
                "expected_recv_buffer_per_rank": [
                    [5, 9, 13, 0, 1],
                    [0, 1, 10, 11, 2, 12, 13],
                    [2, 6, 7, 14, 15],
                    [8, 9, 4, 5],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [5.6, 9.1, 13.5, 0.1, 1.2],
                    [0.1, 1.2, 10.2, 11.3, 2.3, 12.4, 13.5],
                    [2.3, 6.7, 7.8, 14.6, 15.7],
                    [8.9, 9.1, 4.5, 5.6],
                ],
                "input_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1],
                ],
                "dst_indices_list_per_rank": [
                    [[0, 1], [1, 2], []],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
                "src_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [2, 2, 1, 1],
                ],
            },
            {
                "name": "group_cast_with_max_output_seqlen_with_lse",
                "world_size": 4,
                "cast_lse": True,
                "max_output_seqlen": 16,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "send_lse_buffer_per_rank": [
                    [0.1, 1.2, 2.3, 3.4],
                    [4.5, 5.6, 6.7, 7.8],
                    [8.9, 9.1, 10.2, 11.3],
                    [12.4, 13.5, 14.6, 15.7],
                ],
                "expected_recv_buffer_per_rank": [
                    [5, 9, 13, 0, 1],
                    [0, 1, 10, 11, 2, 12, 13],
                    [2, 6, 7, 14, 15],
                    [8, 9, 4, 5],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [5.6, 9.1, 13.5, 0.1, 1.2],
                    [0.1, 1.2, 10.2, 11.3, 2.3, 12.4, 13.5],
                    [2.3, 6.7, 7.8, 14.6, 15.7],
                    [8.9, 9.1, 4.5, 5.6],
                ],
                "input_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                # right pad some `0`
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 2, 0, 0],
                    [2, 2, 1, 1, 1, 0],
                    [1, 2, 2, 0, 0, 0],
                    [1, 1, 1, 1, 0, 0],
                ],
                "dst_indices_list_per_rank": [
                    [[0, 1], [1, 2], []],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
                # right pad some `world_size`
                "src_index_list_per_rank": [
                    [1, 2, 3, 0, 4, 4],
                    [0, 2, 0, 3, 3, 4],
                    [0, 1, 3, 4, 4, 4],
                    [2, 2, 1, 1, 4, 4],
                ],
            },
            {
                "name": "group_cast_with_double_groups_with_lse",
                "world_size": 4,
                "cast_lse": True,
                "num_groups": 2,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "send_buffer_2nd_per_rank": [
                    [0.2, 1.4, 2.6, 3.8],
                    [4.1, 5.3, 6.5, 7.7],
                    [8.2, 9.4, 10.6, 11.8],
                    [12.1, 13.3, 14.5, 15.7],
                ],
                "send_lse_buffer_per_rank": [
                    [0.1, 1.2, 2.3, 3.4],
                    [4.5, 5.6, 6.7, 7.8],
                    [8.9, 9.1, 10.2, 11.3],
                    [12.4, 13.5, 14.6, 15.7],
                ],
                "expected_recv_buffer_per_rank": [
                    [5, 9, 13, 0, 1],
                    [0, 1, 10, 11, 2, 12, 13],
                    [2, 6, 7, 14, 15],
                    [8, 9, 4, 5],
                ],
                "expected_recv_buffer_2nd_per_rank": [
                    [5.3, 9.4, 13.3, 0.2, 1.4],
                    [0.2, 1.4, 10.6, 11.8, 2.6, 12.1, 13.3],
                    [2.6, 6.5, 7.7, 14.5, 15.7],
                    [8.2, 9.4, 4.1, 5.3],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [5.6, 9.1, 13.5, 0.1, 1.2],
                    [0.1, 1.2, 10.2, 11.3, 2.3, 12.4, 13.5],
                    [2.3, 6.7, 7.8, 14.6, 15.7],
                    [8.9, 9.1, 4.5, 5.6],
                ],
                "input_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1],
                ],
                "dst_indices_list_per_rank": [
                    [[0, 1], [1, 2], []],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
                "src_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [2, 2, 1, 1],
                ],
            },
            {
                "name": "group_cast_with_triple_groups_with_lse",
                "world_size": 4,
                "cast_lse": True,
                "num_groups": 3,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [4, 5, 6, 7],
                    [8, 9, 10, 11],
                    [12, 13, 14, 15],
                ],
                "send_buffer_2nd_per_rank": [
                    [0.2, 1.4, 2.6, 3.8],
                    [4.1, 5.3, 6.5, 7.7],
                    [8.2, 9.4, 10.6, 11.8],
                    [12.1, 13.3, 14.5, 15.7],
                ],
                "send_buffer_3rd_per_rank": [
                    [0.1, 1.3, 2.5, 3.7],
                    [4.2, 5.4, 6.6, 7.8],
                    [8.1, 9.3, 10.5, 11.7],
                    [12.2, 13.4, 14.6, 15.8],
                ],
                "send_lse_buffer_per_rank": [
                    [0.1, 1.2, 2.3, 3.4],
                    [4.5, 5.6, 6.7, 7.8],
                    [8.9, 9.1, 10.2, 11.3],
                    [12.4, 13.5, 14.6, 15.7],
                ],
                "expected_recv_buffer_per_rank": [
                    [5, 9, 13, 0, 1],
                    [0, 1, 10, 11, 2, 12, 13],
                    [2, 6, 7, 14, 15],
                    [8, 9, 4, 5],
                ],
                "expected_recv_buffer_2nd_per_rank": [
                    [5.3, 9.4, 13.3, 0.2, 1.4],
                    [0.2, 1.4, 10.6, 11.8, 2.6, 12.1, 13.3],
                    [2.6, 6.5, 7.7, 14.5, 15.7],
                    [8.2, 9.4, 4.1, 5.3],
                ],
                "expected_recv_buffer_3rd_per_rank": [
                    [5.4, 9.3, 13.4, 0.1, 1.3],
                    [0.1, 1.3, 10.5, 11.7, 2.5, 12.2, 13.4],
                    [2.5, 6.6, 7.8, 14.6, 15.8],
                    [8.1, 9.3, 4.2, 5.4],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [5.6, 9.1, 13.5, 0.1, 1.2],
                    [0.1, 1.2, 10.2, 11.3, 2.3, 12.4, 13.5],
                    [2.3, 6.7, 7.8, 14.6, 15.7],
                    [8.9, 9.1, 4.5, 5.6],
                ],
                "input_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1],
                ],
                "dst_indices_list_per_rank": [
                    [[0, 1], [1, 2], []],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
                "src_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [2, 2, 1, 1],
                ],
            },
        ],
    )
    @parameterize(
        "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
    )
    @parameterize("use_hier_comm", [False, True])
    @parameterize("native_grpcoll_mode", ["0", "1", "symm"])
    @parameterize("async_op", [False, True])
    @parameterize("test_kernel_barrier", [False, True])
    def test_group_cast(
        self,
        test_case: dict[str, Any],
        dtype: torch.dtype,
        use_hier_comm: bool,
        native_grpcoll_mode: str,
        async_op: bool,
        test_kernel_barrier: bool,
    ):
        if native_grpcoll_mode == "1" and not (
            self.native_grpcoll_registered and self.v1_grpcoll_available
        ):
            return
        if native_grpcoll_mode == "symm" and not self.native_grpcoll_registered:
            raise RuntimeError(
                "grpcoll_buffer_mgr.initialize failed during init_pg for native_grpcoll_mode='symm'"
            ) from self.native_grpcoll_init_err
        use_native_grpcoll = native_grpcoll_mode != "0"
        cast_lse = test_case.get("cast_lse", False)
        max_output_seqlen = test_case.get("max_output_seqlen", None)
        num_groups = test_case.get("num_groups", 1)
        assert num_groups <= 3

        test_case_name = (
            f"{test_case['name']=} x {dtype=} x "
            f"{use_hier_comm=} x {native_grpcoll_mode=} x {async_op=} x "
            f"{cast_lse=} x {max_output_seqlen=}"
        )

        # skip for unmatched world size
        if self.world_size != test_case["world_size"]:
            return

        if test_kernel_barrier and (not use_native_grpcoll or use_hier_comm):
            return

        if test_kernel_barrier:
            kernel_barrier = KernelBarrier(1)
        else:
            kernel_barrier = None

        # skip when enabling hier comm
        if use_hier_comm:
            if native_grpcoll_mode == "1":
                return
            if not async_op and native_grpcoll_mode == "0":
                return
            if cast_lse:
                return
            if max_output_seqlen is not None:
                return
            if num_groups > 1:
                return

        # skip when max_output_seqlen is given
        if max_output_seqlen is not None:
            # TODO: support max_output_seqlen for other implementations
            if not use_native_grpcoll:
                return

        # skip when num_groups > 1
        if num_groups > 1:
            # TODO: support num_groups > 1 for other implementations
            if not use_native_grpcoll:
                return

        # prepare meta args per rank
        input_split_size_list_per_rank = test_case["input_split_size_list_per_rank"]
        output_split_size_list_per_rank = test_case["output_split_size_list_per_rank"]
        dst_indices_list_per_rank = test_case["dst_indices_list_per_rank"]
        src_index_list_per_rank = test_case["src_index_list_per_rank"]

        # sanity check for meta args per rank
        if max_output_seqlen is None:
            # NOTE: when max_output_seqlen is given, the original sanity check will fail thus skipped
            sanity_check_for_group_cast_meta_args_per_rank(
                input_split_size_list_per_rank=input_split_size_list_per_rank,
                output_split_size_list_per_rank=output_split_size_list_per_rank,
                dst_indices_list_per_rank=dst_indices_list_per_rank,
                src_index_list_per_rank=src_index_list_per_rank,
                world_size=self.world_size,
                check_nccl_send_recv=True,
            )

        # prepare meta args for this rank
        input_split_size_list = input_split_size_list_per_rank[self.rank]
        output_split_size_list = output_split_size_list_per_rank[self.rank]
        dst_indices_list = dst_indices_list_per_rank[self.rank]
        src_index_list = src_index_list_per_rank[self.rank]

        input_seqlen = sum(input_split_size_list)
        actual_output_seqlen = sum(output_split_size_list)
        if max_output_seqlen is not None:
            assert actual_output_seqlen <= max_output_seqlen

        # prepare buffers
        send_buffer = (
            torch.tensor(
                test_case["send_buffer_per_rank"][self.rank],
                dtype=dtype,
                device=self.device,
            )
            .repeat_interleave(repeats=self.hidden_size, dim=0)
            .reshape(-1, self.num_heads, self.head_dim)
        )
        expected_recv_buffer = (
            torch.tensor(
                test_case["expected_recv_buffer_per_rank"][self.rank],
                dtype=dtype,
                device=self.device,
            )
            .repeat_interleave(repeats=self.hidden_size, dim=0)
            .reshape(-1, self.num_heads, self.head_dim)
        )
        recv_buffer = torch.full_like(
            expected_recv_buffer,
            fill_value=-1,
            dtype=dtype,
            device=self.device,
        )

        if max_output_seqlen is not None:
            recv_buffer = pad_at_dim(
                recv_buffer,
                pad_size=max_output_seqlen - actual_output_seqlen,
                dim=0,
                value=-1,
            )
            assert recv_buffer.shape[0] == max_output_seqlen

        if num_groups > 1:
            send_buffer = [send_buffer]
            expected_recv_buffer = [expected_recv_buffer]
            recv_buffer = [recv_buffer]

            send_buffer.append(
                torch.tensor(
                    test_case["send_buffer_2nd_per_rank"][self.rank],
                    dtype=dtype,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.hidden_size, dim=0)
                .reshape(-1, self.num_heads, self.head_dim)
            )
            expected_recv_buffer.append(
                torch.tensor(
                    test_case["expected_recv_buffer_2nd_per_rank"][self.rank],
                    dtype=dtype,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.hidden_size, dim=0)
                .reshape(-1, self.num_heads, self.head_dim)
            )
            recv_buffer.append(recv_buffer[0].clone())

            if num_groups > 2:
                send_buffer.append(
                    torch.tensor(
                        test_case["send_buffer_3rd_per_rank"][self.rank],
                        dtype=dtype,
                        device=self.device,
                    )
                    .repeat_interleave(repeats=self.hidden_size, dim=0)
                    .reshape(-1, self.num_heads, self.head_dim)
                )
                expected_recv_buffer.append(
                    torch.tensor(
                        test_case["expected_recv_buffer_3rd_per_rank"][self.rank],
                        dtype=dtype,
                        device=self.device,
                    )
                    .repeat_interleave(repeats=self.hidden_size, dim=0)
                    .reshape(-1, self.num_heads, self.head_dim)
                )
                recv_buffer.append(recv_buffer[0].clone())

        if cast_lse:
            # prepare lse buffer with shape [seqlen, num_heads]
            send_lse_buffer = (
                torch.tensor(
                    test_case["send_lse_buffer_per_rank"][self.rank],
                    dtype=torch.float32,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.num_heads, dim=0)
                .reshape(-1, self.num_heads)
            )
            expected_recv_lse_buffer = (
                torch.tensor(
                    test_case["expected_recv_lse_buffer_per_rank"][self.rank],
                    dtype=torch.float32,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.num_heads, dim=0)
                .reshape(-1, self.num_heads)
            )
            recv_lse_buffer = torch.full_like(
                expected_recv_lse_buffer,
                fill_value=-1,
                dtype=torch.float32,
                device=self.device,
            )
            if max_output_seqlen is not None:
                recv_lse_buffer = pad_at_dim(
                    recv_lse_buffer,
                    pad_size=max_output_seqlen - actual_output_seqlen,
                    dim=0,
                    value=-1,
                )
                assert recv_lse_buffer.shape[0] == max_output_seqlen

            post_process_inputs = (
                recv_buffer,
                recv_lse_buffer,
            )
        else:
            send_lse_buffer = None
            recv_lse_buffer = None
            expected_recv_lse_buffer = None

            post_process_inputs = (recv_buffer,)  # type: ignore[assignment]

        # prepare for native grpcoll
        native_grpcoll_handle_dict: dict[str, GrpCollHandle | None]
        if use_native_grpcoll and not use_hier_comm:
            native_grpcoll_handle_dict = {"group_cast": None}
        else:
            native_grpcoll_handle_dict = {}

        with (
            switch_env(self.hier_comm_envvar, "1" if use_hier_comm else "0"),
            switch_env(self.native_grpcoll_envvar, native_grpcoll_mode),
        ):
            # run group-cast comm kernel
            work = group_cast(
                input=send_buffer,
                output=recv_buffer,
                input_split_sizes=input_split_size_list,
                output_split_sizes=output_split_size_list,
                dst_indices=dst_indices_list,
                src_index=src_index_list,
                group=self.process_group,
                async_op=async_op,
                cast_lse=cast_lse,
                input_lse=send_lse_buffer,
                output_lse=recv_lse_buffer,
                # kwargs below for hier comm
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                # kwargs below for native grpcoll
                native_grpcoll_handle_dict=native_grpcoll_handle_dict,
                kernel_barrier=kernel_barrier,
            )

            # post process
            post_process_outputs = work.wait_post_process(*post_process_inputs)

            if test_kernel_barrier:
                assert kernel_barrier is not None
                assert (
                    kernel_barrier.get_value() == 1
                ), f"kernel barrier is not triggered as expected, {kernel_barrier.get_value()=}"

        # check results
        err_msg_list = []
        try:
            recv_buffer = post_process_outputs[0] if cast_lse else post_process_outputs
            recv_buffer = wrap_to_list(recv_buffer)
            expected_recv_buffer = wrap_to_list(expected_recv_buffer)
            for ith_recv_buffer, ith_expected_recv_buffer in zip(
                recv_buffer, expected_recv_buffer
            ):
                assert_close(
                    ith_recv_buffer[:actual_output_seqlen],
                    ith_expected_recv_buffer,
                    atol=1e-8,
                    rtol=1e-6,
                    test_case="group-cast recv buffer",
                )
        except Exception as e:
            err_msg_list.append(
                f"For group-cast: {test_case_name=}, recv buffer is failed due to error: \n{e}\n"
                f"with: \n{recv_buffer=}\n{expected_recv_buffer=}\n"
            )
        if cast_lse:
            try:
                recv_lse_buffer = post_process_outputs[1]
                assert_close(
                    recv_lse_buffer[:actual_output_seqlen],
                    expected_recv_lse_buffer,
                    atol=1e-8,
                    rtol=1e-6,
                    test_case="group-cast recv lse buffer",
                )
            except Exception as e:
                err_msg_list.append(
                    f"For group-cast: {test_case_name=}, recv lse buffer is failed due to error: \n{e}\n"
                    f"with: \n{recv_lse_buffer=}\n{expected_recv_lse_buffer=}\n"
                )

        # raise error if any
        if err_msg_list:
            raise AssertionError("\n".join(err_msg_list))

        # check for native grpcoll
        if use_native_grpcoll and not use_hier_comm:
            for handle in native_grpcoll_handle_dict.values():
                assert handle is not None and isinstance(handle, GrpCollHandle)
                self._check_native_grpcoll_handle(
                    handle=handle,
                    num_tokens=input_seqlen,
                    num_recv_tokens=max_output_seqlen or actual_output_seqlen,
                )

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    @parameterize(
        "test_case",
        [
            # TODO: test acc_reduce=False
            {
                "name": "naive_a2a_like_sum_reduce",
                "world_size": 4,
                "reduce_op": "sum",
                "acc_reduce": True,
                "send_buffer_per_rank": [
                    [0, 0, 0, 0],
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [0, 0, 0, 0],
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                ],
                "expected_recv_buffer_per_rank": [
                    [0, 1, 2, 3],
                    [1, 2, 3, 4],
                    [2, 3, 4, 5],
                    [3, 4, 5, 6],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                    [1, 1, 1, 1],
                ],
                "dst_index_list_per_rank": [
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                    [0, 1, 2, 3],
                ],
                "src_indices_list_per_rank": [
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                    [[0], [1], [2], [3]],
                ],
            },
            {
                "name": "normal_group_sum_reduce",
                "world_size": 4,
                "reduce_op": "sum",
                "acc_reduce": True,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16],
                    [17, 18, 19, 20, 21],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4],
                ],
                "expected_recv_buffer_per_rank": [
                    [9, 11, 22, 20],
                    [19, 20, 15, 16],
                    [23, 25, 10, 11],
                    [14, 17, 19, 20],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "dst_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [1, 1, 0, 2, 2],
                ],
                "src_indices_list_per_rank": [
                    [[0, 1], [1, 2], [3]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
            },
            {
                "name": "normal_group_avg_reduce",
                "world_size": 4,
                "reduce_op": "avg",
                "acc_reduce": True,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16],
                    [17, 18, 19, 20, 21],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [1, 2, 0, 1],
                    [1, 0, 1, 0],
                    [4, 2, 3, 4],
                    [2, 2, 3, 2],
                ],
                "expected_recv_buffer_per_rank": [
                    [3, 4, 7, 10],
                    [9, 6, 7, 7],
                    [12, 8, 5, 6],
                    [6, 5, 9, 9],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "dst_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [1, 1, 0, 2, 2],
                ],
                "src_indices_list_per_rank": [
                    [[0, 1], [1, 2], [3]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
            },
            {
                "name": "normal_group_lse_reduce",
                "world_size": 4,
                "reduce_op": "lse",
                "acc_reduce": True,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16],
                    [17, 18, 19, 20, 21],
                ],
                "send_lse_buffer_per_rank": [
                    [0, 1, 2, -1, -2],
                    [0.5, 1.5, 2.5, 0.0, -1.5, -2.5, -3.5],
                    [0.25, 1.25, 2.25, -1.25, -2.25],
                    [0.75, 1.75, 2.75, -1.75, -2.75],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4],
                ],
                "recv_lse_buffer_before_reduce_per_rank": [
                    [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
                    [0, 0, 0, 0],
                    [1, 1, 1, 1],
                    [-1, -1, -1, -1],
                ],
                "expected_recv_buffer_per_rank": [
                    [4.6351, 5.9414, 11.5559, 19.0],
                    [12.1877, 13.6155, 10.5503, 12.8558],
                    [4.0215, 2.2208, 6.2703, 4.3447],
                    [5.0946, 2.1294, 8.8161, 6.6724],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [0.7014, 1.5298, 0.4102, 2.75],
                    [1.1369, 2.0483, 1.5019, 2.3502],
                    [1.0620, 1.7048, 2.7014, 1.3133],
                    [-0.7986, 2.0525, -0.4241, -0.7481],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "dst_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [1, 1, 0, 2, 2],
                ],
                "src_indices_list_per_rank": [
                    [[0, 1], [1, 2], [3]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
            },
            {
                "name": "group_lse_reduce_with_max_input_seqlen",
                "world_size": 4,
                "reduce_op": "lse",
                "acc_reduce": True,
                "max_input_seqlen": 16,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16],
                    [17, 18, 19, 20, 21],
                ],
                "send_lse_buffer_per_rank": [
                    [0, 1, 2, -1, -2],
                    [0.5, 1.5, 2.5, 0.0, -1.5, -2.5, -3.5],
                    [0.25, 1.25, 2.25, -1.25, -2.25],
                    [0.75, 1.75, 2.75, -1.75, -2.75],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4],
                ],
                "recv_lse_buffer_before_reduce_per_rank": [
                    [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
                    [0, 0, 0, 0],
                    [1, 1, 1, 1],
                    [-1, -1, -1, -1],
                ],
                "expected_recv_buffer_per_rank": [
                    [4.6351, 5.9414, 11.5559, 19.0],
                    [12.1877, 13.6155, 10.5503, 12.8558],
                    [4.0215, 2.2208, 6.2703, 4.3447],
                    [5.0946, 2.1294, 8.8161, 6.6724],
                ],
                "expected_recv_lse_buffer_per_rank": [
                    [0.7014, 1.5298, 0.4102, 2.75],
                    [1.1369, 2.0483, 1.5019, 2.3502],
                    [1.0620, 1.7048, 2.7014, 1.3133],
                    [-0.7986, 2.0525, -0.4241, -0.7481],
                ],
                # right pad some `0`
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 2, 0, 0],
                    [2, 2, 1, 1, 1, 0],
                    [1, 2, 2, 0, 0, 0],
                    [1, 1, 1, 1, 1, 0],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                # right pad some `world_size`
                "dst_index_list_per_rank": [
                    [1, 2, 3, 0, 4, 4],
                    [0, 2, 0, 3, 3, 4],
                    [0, 1, 3, 4, 4, 4],
                    [1, 1, 0, 2, 2, 4],
                ],
                "src_indices_list_per_rank": [
                    [[0, 1], [1, 2], [3]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
            },
            # TODO: test multiple groups with lse reduce
            {
                "name": "group_sum_reduce_with_double_groups",
                "world_size": 4,
                "reduce_op": "sum",
                "acc_reduce": True,
                "num_groups": 2,
                "send_buffer_per_rank": [
                    [0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16],
                    [17, 18, 19, 20, 21],
                ],
                "send_buffer_2nd_per_rank": [
                    [-1, 0, 1, 2, 3],
                    [4, 5, 6, 7, 8, 9, 10],
                    [11, 12, 13, 14, 15],
                    [16, 17, 18, 19, 20],
                ],
                "recv_buffer_before_reduce_per_rank": [
                    [1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4],
                ],
                "recv_buffer_before_reduce_2nd_per_rank": [
                    [0, 0, 0, 0],
                    [-1, -1, -1, -1],
                    [-2, -2, -2, -2],
                    [-3, -3, -3, -3],
                ],
                "expected_recv_buffer_per_rank": [
                    [9, 11, 22, 20],
                    [19, 20, 15, 16],
                    [23, 25, 10, 11],
                    [14, 17, 19, 20],
                ],
                "expected_recv_buffer_2nd_per_rank": [
                    [6, 8, 19, 18],
                    [15, 15, 11, 12],
                    [17, 18, 4, 5],
                    [6, 8, 11, 12],
                ],
                "input_split_size_list_per_rank": [
                    [1, 1, 1, 2],
                    [2, 2, 1, 1, 1],
                    [1, 2, 2],
                    [1, 1, 1, 1, 1],
                ],
                "output_split_size_list_per_rank": [
                    [2, 1, 1],
                    [1, 1, 2],
                    [1, 1, 2],
                    [1, 1, 2],
                ],
                "dst_index_list_per_rank": [
                    [1, 2, 3, 0],
                    [0, 2, 0, 3, 3],
                    [0, 1, 3],
                    [1, 1, 0, 2, 2],
                ],
                "src_indices_list_per_rank": [
                    [[0, 1], [1, 2], [3]],
                    [[3], [0, 3], [2]],
                    [[3], [0, 3], [1]],
                    [[1], [0, 1], [2]],
                ],
            },
        ],
    )
    @parameterize(
        "dtypes",
        [  # (dtype, comm_dtype)
            (torch.bfloat16, torch.bfloat16),
            (torch.float16, None),
            (torch.float32, torch.float32),
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float16),
            (torch.float64, None),
        ],
    )
    @parameterize("use_hier_comm", [False, True])
    @parameterize("native_grpcoll_mode", ["0", "1", "symm"])
    @parameterize("deterministic", [False, True])
    @parameterize("async_op", [False, True])
    def test_group_reduce(
        self,
        test_case: dict[str, Any],
        dtypes: tuple[torch.dtype, torch.dtype | None],  # (dtype, comm_dtype)
        use_hier_comm: bool,
        native_grpcoll_mode: str,
        deterministic: bool,
        async_op: bool,
    ):
        dtype, comm_dtype = dtypes
        if native_grpcoll_mode == "1" and not (
            self.native_grpcoll_registered and self.v1_grpcoll_available
        ):
            return
        if native_grpcoll_mode == "symm" and not self.native_grpcoll_registered:
            raise RuntimeError(
                "grpcoll_buffer_mgr.initialize failed during init_pg for native_grpcoll_mode='symm'"
            ) from self.native_grpcoll_init_err
        use_native_grpcoll = native_grpcoll_mode != "0"
        reduce_op = test_case["reduce_op"]
        acc_reduce = test_case["acc_reduce"]
        is_lse_reduce = reduce_op == "lse"
        max_input_seqlen = test_case.get("max_input_seqlen", None)

        test_case_name = (
            f"{test_case['name']=} x {dtype=} x {comm_dtype=} x "
            f"{use_hier_comm=} x {native_grpcoll_mode=} x "
            f"{deterministic=} x {async_op=} x "
            f"{reduce_op=} x {acc_reduce=} x {max_input_seqlen=}"
        )
        num_groups = test_case.get("num_groups", 1)
        assert num_groups <= 3

        # skip for unmatched world size
        if self.world_size != test_case["world_size"]:
            return

        # skip when enabling hier comm
        if use_hier_comm:
            if native_grpcoll_mode == "1":
                return
            if not async_op and native_grpcoll_mode == "0":
                return
            if reduce_op != "sum" or not acc_reduce:
                return
            if max_input_seqlen is not None:
                return
            if num_groups > 1:
                return

        # skip when enabling grpcoll
        if native_grpcoll_mode == "1":
            # native grpcoll v1 is always deterministic
            if not deterministic:
                return

        # skip when max_input_seqlen is given
        if max_input_seqlen is not None:
            # TODO: support max_input_seqlen for other implementations
            if not use_native_grpcoll:
                return

        # skip when dtype != comm_dtype
        if comm_dtype is not None and dtype != comm_dtype:
            # TODO: support specific comm dtype for other implementations
            if not use_native_grpcoll:
                return

        # skip when num_groups > 1
        if num_groups > 1:
            # TODO: support num_groups > 1 for other implementations
            if not use_native_grpcoll:
                return

        # prepare meta args per rank
        input_split_size_list_per_rank = test_case["input_split_size_list_per_rank"]
        output_split_size_list_per_rank = test_case["output_split_size_list_per_rank"]
        dst_index_list_per_rank = test_case["dst_index_list_per_rank"]
        src_indices_list_per_rank = test_case["src_indices_list_per_rank"]

        # sanity check for meta args per rank
        if max_input_seqlen is None:
            # NOTE: when max_input_seqlen is given, the original sanity check will fail thus skipped
            sanity_check_for_group_reduce_meta_args_per_rank(
                input_split_size_list_per_rank=input_split_size_list_per_rank,
                output_split_size_list_per_rank=output_split_size_list_per_rank,
                dst_index_list_per_rank=dst_index_list_per_rank,
                src_indices_list_per_rank=src_indices_list_per_rank,
                world_size=self.world_size,
                check_nccl_send_recv=True,
            )

        # prepare meta args for this rank
        input_split_size_list = input_split_size_list_per_rank[self.rank]
        output_split_size_list = output_split_size_list_per_rank[self.rank]
        dst_index_list = dst_index_list_per_rank[self.rank]
        src_indices_list = src_indices_list_per_rank[self.rank]

        actual_input_seqlen = sum(input_split_size_list)
        output_seqlen = sum(output_split_size_list)
        if max_input_seqlen is not None:
            assert actual_input_seqlen <= max_input_seqlen

        # prepare buffers
        send_buffer = (
            torch.tensor(
                test_case["send_buffer_per_rank"][self.rank],
                dtype=dtype,
                device=self.device,
            )
            .repeat_interleave(repeats=self.hidden_size, dim=0)
            .reshape(-1, self.num_heads, self.head_dim)
        )
        recv_buffer_before_reduce = (
            torch.tensor(
                test_case["recv_buffer_before_reduce_per_rank"][self.rank],
                dtype=dtype,
                device=self.device,
            )
            .repeat_interleave(repeats=self.hidden_size, dim=0)
            .reshape(-1, self.num_heads, self.head_dim)
        )
        expected_recv_buffer = (
            torch.tensor(
                test_case["expected_recv_buffer_per_rank"][self.rank],
                dtype=dtype,
                device=self.device,
            )
            .repeat_interleave(repeats=self.hidden_size, dim=0)
            .reshape(-1, self.num_heads, self.head_dim)
        )

        if max_input_seqlen is not None:
            send_buffer = pad_at_dim(
                send_buffer,
                pad_size=max_input_seqlen - actual_input_seqlen,
                dim=0,
                value=-1,
            )
            assert send_buffer.shape[0] == max_input_seqlen

        if num_groups > 1:
            send_buffer = [send_buffer]
            recv_buffer_before_reduce = [recv_buffer_before_reduce]
            expected_recv_buffer = [expected_recv_buffer]

            send_buffer.append(
                torch.tensor(
                    test_case["send_buffer_2nd_per_rank"][self.rank],
                    dtype=dtype,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.hidden_size, dim=0)
                .reshape(-1, self.num_heads, self.head_dim)
            )
            recv_buffer_before_reduce.append(
                torch.tensor(
                    test_case["recv_buffer_before_reduce_2nd_per_rank"][self.rank],
                    dtype=dtype,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.hidden_size, dim=0)
                .reshape(-1, self.num_heads, self.head_dim)
            )
            expected_recv_buffer.append(
                torch.tensor(
                    test_case["expected_recv_buffer_2nd_per_rank"][self.rank],
                    dtype=dtype,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.hidden_size, dim=0)
                .reshape(-1, self.num_heads, self.head_dim)
            )

            if num_groups > 2:
                send_buffer.append(
                    torch.tensor(
                        test_case["send_buffer_3rd_per_rank"][self.rank],
                        dtype=dtype,
                        device=self.device,
                    )
                    .repeat_interleave(repeats=self.hidden_size, dim=0)
                    .reshape(-1, self.num_heads, self.head_dim)
                )
                recv_buffer_before_reduce.append(
                    torch.tensor(
                        test_case["recv_buffer_before_reduce_3rd_per_rank"][self.rank],
                        dtype=dtype,
                        device=self.device,
                    )
                    .repeat_interleave(repeats=self.hidden_size, dim=0)
                    .reshape(-1, self.num_heads, self.head_dim)
                )
                expected_recv_buffer.append(
                    torch.tensor(
                        test_case["expected_recv_buffer_3rd_per_rank"][self.rank],
                        dtype=dtype,
                        device=self.device,
                    )
                    .repeat_interleave(repeats=self.hidden_size, dim=0)
                    .reshape(-1, self.num_heads, self.head_dim)
                )

        if is_lse_reduce:
            # prepare lse buffer with shape [seqlen, num_heads]
            send_lse_buffer = (
                torch.tensor(
                    test_case["send_lse_buffer_per_rank"][self.rank],
                    dtype=torch.float32,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.num_heads, dim=0)
                .reshape(-1, self.num_heads)
            )
            if max_input_seqlen is not None:
                send_lse_buffer = pad_at_dim(
                    send_lse_buffer,
                    pad_size=max_input_seqlen - actual_input_seqlen,
                    dim=0,
                    value=-1,
                )
                assert send_lse_buffer.shape[0] == max_input_seqlen
            recv_lse_buffer_before_reduce = (
                torch.tensor(
                    test_case["recv_lse_buffer_before_reduce_per_rank"][self.rank],
                    dtype=torch.float32,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.num_heads, dim=0)
                .reshape(-1, self.num_heads)
            )
            expected_recv_lse_buffer = (
                torch.tensor(
                    test_case["expected_recv_lse_buffer_per_rank"][self.rank],
                    dtype=torch.float32,
                    device=self.device,
                )
                .repeat_interleave(repeats=self.num_heads, dim=0)
                .reshape(-1, self.num_heads)
            )

            post_process_inputs = (
                recv_buffer_before_reduce,
                recv_lse_buffer_before_reduce,
            )
        else:
            send_lse_buffer = None
            recv_lse_buffer_before_reduce = None
            expected_recv_lse_buffer = None

            post_process_inputs = (recv_buffer_before_reduce,)  # type: ignore[assignment]

        # prepare for native grpcoll
        native_grpcoll_handle_dict: dict[str, GrpCollHandle | None]
        if use_native_grpcoll and not use_hier_comm:
            native_grpcoll_handle_dict = {"group_reduce": None}
        else:
            native_grpcoll_handle_dict = {}

        with (
            switch_env(self.hier_comm_envvar, "1" if use_hier_comm else "0"),
            switch_env(self.native_grpcoll_envvar, native_grpcoll_mode),
        ):
            # run group-reduce comm kernel
            work = group_reduce(
                input=send_buffer,
                output=recv_buffer_before_reduce,
                input_split_sizes=input_split_size_list,
                output_split_sizes=output_split_size_list,
                dst_index=dst_index_list,
                src_indices=src_indices_list,
                group=self.process_group,
                async_op=async_op,
                reduce_op=reduce_op,
                acc_reduce=acc_reduce,
                comm_dtype=comm_dtype,
                input_lse=send_lse_buffer,
                output_lse=recv_lse_buffer_before_reduce,
                deterministic=deterministic,
                # kwargs below for hier comm
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                # kwargs below for native grpcoll
                native_grpcoll_handle_dict=native_grpcoll_handle_dict,
            )

            # post process
            post_process_outputs = work.wait_post_process(*post_process_inputs)

        # check results
        err_msg_list = []
        try:
            recv_buffer_after_reduce = (
                post_process_outputs[0] if is_lse_reduce else post_process_outputs
            )
            recv_buffer_after_reduce = wrap_to_list(recv_buffer_after_reduce)
            expected_recv_buffer = wrap_to_list(expected_recv_buffer)
            for ith_recv_buffer_after_reduce, ith_expected_recv_buffer in zip(
                recv_buffer_after_reduce, expected_recv_buffer
            ):
                assert_close(
                    ith_recv_buffer_after_reduce,
                    ith_expected_recv_buffer,
                    atol=1e-8 if dtype != torch.float16 else 1e-4,
                    rtol=1e-4 if dtype != torch.float16 else 5e-3,
                    test_case="group-reduce recv buffer",
                )
        except Exception as e:
            err_msg_list.append(
                f"For group-reduce: {test_case_name=}, recv buffer is failed due to error: \n{e}\n"
                f"with: \n{recv_buffer_after_reduce=}\n{expected_recv_buffer=}\n"
            )
        if is_lse_reduce:
            try:
                recv_lse_buffer_after_reduce = post_process_outputs[1]
                assert_close(
                    recv_lse_buffer_after_reduce,
                    expected_recv_lse_buffer,
                    atol=1e-8,
                    rtol=1e-4,
                    test_case="group-reduce recv lse buffer",
                )
            except Exception as e:
                err_msg_list.append(
                    f"For group-reduce: {test_case_name=}, recv lse buffer is failed due to error: \n{e}\n"
                    f"with: \n{recv_lse_buffer_after_reduce=}\n{expected_recv_lse_buffer=}\n"
                )

        # raise error if any
        if err_msg_list:
            raise AssertionError("\n".join(err_msg_list))

        # check for native grpcoll
        if use_native_grpcoll and not use_hier_comm:
            for handle in native_grpcoll_handle_dict.values():
                assert handle is not None and isinstance(handle, GrpCollHandle)
                self._check_native_grpcoll_handle(
                    handle=handle,
                    num_tokens=output_seqlen,
                    num_recv_tokens=max_input_seqlen or actual_input_seqlen,
                )

    def _check_native_grpcoll_handle(
        self,
        handle: GrpCollHandle,
        num_tokens: int,
        num_recv_tokens: int,
    ):
        """Check native grpcoll handle
        NOTE: the `num_tokens` is the input seqlen / output seqlen for group cast / group reduce
        while the `num_recv_tokens` is the (max) output seqlen / (max) input seqlen for group cast / group reduce
        """
        match handle:
            case GrpCollIntraHandle():
                assert handle.rank_prefix_matrix.shape == (
                    self.world_size,
                    self.world_size,
                )
                assert handle.channel_prefix_matrix.shape == (
                    self.world_size,
                    self.num_channels_for_native_grpcoll,
                )
                assert handle.recv_channel_prefix_matrix.shape == (
                    self.world_size,
                    self.num_channels_for_native_grpcoll,
                )
                assert handle.recv_src_idx.shape == (num_recv_tokens,)
                assert handle.is_token_in_rank.shape == (num_tokens, self.world_size)
                assert handle.send_head.shape == (num_tokens, self.world_size)
            case GrpCollInterHandle():
                # TODO: add check for GrpCollInterHandle
                raise NotImplementedError(
                    "GrpCollInterHandle check is not implemented yet"
                )
            case GrpCollSymmHandle():
                assert handle.world_size == self.world_size
                assert handle.num_tokens == num_tokens
                assert handle.num_recv_tokens == num_recv_tokens
                assert len(handle.input_split_sizes_per_rank) == self.world_size
                assert len(handle.output_split_sizes_per_rank) == self.world_size
                assert len(handle.dst_indices_per_rank) == self.world_size
                assert len(handle.src_index_per_rank) == self.world_size
            case _:
                raise ValueError(f"Invalid handle type: {type(handle)}")


_T = TypeVar("_T")
_HierReduceRoute = tuple[list[int], list[int], list[int], list[list[int]]]
_BF16, _FP16, _FP32, _FP64 = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
)


def _unwrap_single(tensors: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
    return tensors[0] if len(tensors) == 1 else tensors


def _pad_rows(t: torch.Tensor, extra_rows: int, fill_val: float) -> torch.Tensor:
    if extra_rows <= 0:
        return t
    tail = torch.full(
        (extra_rows, *t.shape[1:]), fill_val, dtype=t.dtype, device=t.device
    )
    return torch.cat([t, tail], dim=0)


def _lse_combine_step(
    cur_outs: list[torch.Tensor],
    cur_lse: torch.Tensor,
    inp_xs: list[torch.Tensor],
    inp_lse: torch.Tensor,
    acc_dt: torch.dtype,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    mn, mx = torch.minimum(inp_lse, cur_lse), torch.maximum(inp_lse, cur_lse)
    se = torch.exp(mn - mx)
    red_l = mx + torch.log1p(torch.where(torch.isnan(se), torch.zeros_like(se), se))
    ow, iw = torch.exp(cur_lse - red_l), torch.exp(inp_lse - red_l)
    ow_a = (
        torch.where(torch.isnan(ow), torch.zeros_like(ow), ow).unsqueeze(-1).to(acc_dt)
    )
    iw_a = (
        torch.where(torch.isnan(iw), torch.zeros_like(iw), iw).unsqueeze(-1).to(acc_dt)
    )
    z_ow, z_iw = ow_a == 0, iw_a == 0
    next_outs: list[torch.Tensor] = []
    for cur_o, inp_x in zip(cur_outs, inp_xs):
        inp_a = inp_x.to(acc_dt)
        s_o = torch.where(z_ow, torch.zeros_like(cur_o), cur_o)
        s_i = torch.where(z_iw, torch.zeros_like(inp_a), inp_a)
        next_outs.append(torch.addcmul(iw_a * s_i, ow_a, s_o))
    return next_outs, red_l


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class _SymmCollectiveDistTestBase(LoopbackTcpStoreMixin, DistTestBase):
    """Shared distributed setup, seeding, reference, and assertion base for grpcoll_symm tests."""

    _world_size: int = 1
    _scale_non_dyadic: bool = False
    _init_default_symm_pg: bool = True

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def setUp(self) -> None:
        if not should_run_world_size(self.world_size):
            self.skipTest(
                f"ws={self.world_size} filtered by MAGI_ATTENTION_TEST_WORLD_SIZE"
            )
        if not torch.cuda.is_available() or torch.cuda.device_count() < self.world_size:
            self.skipTest(f"Requires >= {self.world_size} CUDA devices")
        super().setUp()

    def init_pg(self) -> None:
        super().init_pg()
        if self._init_default_symm_pg:
            grpcoll_buffer_mgr.initialize(
                group=self.process_group, config=GrpCollConfig()
            )

    def destroy_pg(self) -> None:
        if getattr(self, "intra_group", None) is not None:
            grpcoll_buffer_mgr.release_group(self.intra_group)
        if self._init_default_symm_pg:
            grpcoll_buffer_mgr.release_group(self.process_group)
        super().destroy_pg()

    def _empty(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def _full(
        self, shape: tuple[int, ...], val: float, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.full(shape, val, dtype=dtype, device=self.device)

    def _seed(
        self, shape: tuple[int, ...], dtype: torch.dtype, seed: int
    ) -> torch.Tensor:
        if shape[0] == 0:
            return self._empty(shape, dtype)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        if self._scale_non_dyadic:
            raw = torch.randn(shape, dtype=_FP64, device=self.device, generator=gen)
            return (raw * 1.37109375 + 0.193359375).to(dtype)
        return torch.randn(shape, dtype=dtype, device=self.device, generator=gen)

    def _seed_group(
        self,
        tokens: int,
        shapes: Sequence[tuple[int, ...]],
        dtype: torch.dtype,
        base_seed: int,
    ) -> list[torch.Tensor]:
        return [
            self._seed((tokens, *sh), dtype, base_seed + g)
            for g, sh in enumerate(shapes)
        ]

    def _make_unaligned_lse_slice(
        self, num_tokens: int, num_heads: int, lse_dt: torch.dtype, seed: int
    ) -> torch.Tensor:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        raw = torch.randn(
            (1 + num_tokens * num_heads,),
            dtype=lse_dt,
            device=self.device,
            generator=gen,
        )
        sliced = raw[1:].view(num_tokens, num_heads)
        if num_tokens > 0:
            self.assertEqual(sliced.data_ptr() % 16, 4 if lse_dt == _FP32 else 8)
        self.assertTrue(sliced.is_contiguous())
        return sliced

    def _make_periodic_pattern(
        self,
        shape: tuple[int, int, int],
        period: float,
        shift: float,
        scale: float,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t = torch.arange(
            shape[0] * shape[1] * shape[2], dtype=_FP32, device=self.device
        )
        return t.remainder(period).sub(shift).mul(scale).to(dtype).view(*shape)

    @staticmethod
    def _active_slot_count(buf: SymmGrpCollBuffer) -> int:
        return sum(buf.native_buffer.is_slot_in_use(s) for s in range(buf.num_slots))

    def _assert_slots_idle(self, group: dist.ProcessGroup) -> None:
        for bname in (
            GrpCollBufferName.GroupCastDefault,
            GrpCollBufferName.GroupCastQO,
            GrpCollBufferName.GroupReduceDefault,
            GrpCollBufferName.GroupReduceQO,
        ):
            sbuf = grpcoll_buffer_mgr._buffers.get(
                (group, NativeGrpCollImpl.SYMM, bname.value)
            )
            if isinstance(sbuf, SymmGrpCollBuffer):
                self.assertEqual(self._active_slot_count(sbuf), 0)

    def _expect_err(
        self,
        exc_type: type[BaseException],
        pattern: str | None,
        fn: Callable[[], object],
    ) -> None:
        if pattern is None:
            with self.assertRaises(exc_type):
                fn()
        else:
            with self.assertRaisesRegex(exc_type, pattern):
                fn()

    def _assert_cuda_graph_rejected(self, fn: Callable[[], object]) -> None:
        cap_s = torch.cuda.Stream(device=self.device)
        cap_s.wait_stream(torch.cuda.current_stream(self.device))
        with self.assertRaisesRegex(RuntimeError, "CUDA Graph stream capture"):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=cap_s):
                fn()

    def _run_with_kernel_barrier(self, fn: Callable[[KernelBarrier], _T]) -> _T:
        kb = KernelBarrier(1)
        self.assertEqual(kb.get_value(), 0)
        res = fn(kb)
        torch.cuda.synchronize()
        self.assertEqual(kb.get_value(), 1)
        return res

    def _cast_local_route(
        self, rc: SymmCastRouteCase
    ) -> tuple[list[int], list[int], list[list[int]], list[int], int, int]:
        r = self.rank
        in_sp, out_sp = (
            rc.input_split_sizes_per_rank[r],
            rc.output_split_sizes_per_rank[r],
        )
        return (
            in_sp,
            out_sp,
            rc.dst_indices_per_rank[r],
            rc.src_index_per_rank[r],
            sum(in_sp),
            sum(out_sp),
        )

    def _reduce_local_route(
        self, rc: SymmReduceRouteCase
    ) -> tuple[list[int], list[int], list[int], list[list[int]], int, int]:
        r = self.rank
        in_sp, out_sp = (
            rc.input_split_sizes_per_rank[r],
            rc.output_split_sizes_per_rank[r],
        )
        return (
            in_sp,
            out_sp,
            rc.dst_index_per_rank[r],
            rc.src_indices_per_rank[r],
            sum(in_sp),
            sum(out_sp),
        )

    def _self_cast_route(
        self, splits: list[int], name: str = "self_cast"
    ) -> SymmCastRouteCase:
        ws, n = self.world_size, len(splits)
        sp = [list(splits) for _ in range(ws)]
        sp2 = [list(splits) for _ in range(ws)]
        return SymmCastRouteCase(
            name,
            ws,
            sp,
            sp2,
            [[[r] for _ in range(n)] for r in range(ws)],
            [[r] * n for r in range(ws)],
        )

    def _self_reduce_route(
        self, splits: list[int], name: str = "self_reduce"
    ) -> SymmReduceRouteCase:
        ws, n = self.world_size, len(splits)
        sp = [list(splits) for _ in range(ws)]
        sp2 = [list(splits) for _ in range(ws)]
        return SymmReduceRouteCase(
            name,
            ws,
            sp,
            sp2,
            [[r] * n for r in range(ws)],
            [[[r] for _ in range(n)] for r in range(ws)],
        )

    def _ring_cast_route(
        self, n_tok: int, name: str = "ring_cast"
    ) -> SymmCastRouteCase:
        ws = self.world_size
        dst, src = [[[(r + 1) % ws]] for r in range(ws)], [
            [(r - 1 + ws) % ws] for r in range(ws)
        ]
        return SymmCastRouteCase(
            name,
            ws,
            [[n_tok] for _ in range(ws)],
            [[n_tok] for _ in range(ws)],
            dst,
            src,
        )

    def _make_ring_reduce_route(self, name: str, n_tok: int) -> SymmReduceRouteCase:
        ws = self.world_size
        dst, src = [[(r + 1) % ws] for r in range(ws)], [
            [[(r - 1 + ws) % ws]] for r in range(ws)
        ]
        return SymmReduceRouteCase(
            name,
            ws,
            [[n_tok] for _ in range(ws)],
            [[n_tok] for _ in range(ws)],
            dst,
            src,
        )

    def _make_all_fanin_reduce_route(
        self, name: str, n_tok: int
    ) -> SymmReduceRouteCase:
        ws, ar = self.world_size, list(range(self.world_size))
        return SymmReduceRouteCase(
            name,
            ws,
            [[n_tok] * ws for _ in range(ws)],
            [[n_tok] for _ in range(ws)],
            [list(ar) for _ in range(ws)],
            [[list(ar)] for _ in range(ws)],
        )

    def _make_odd_straddling_reduce_route(self, name: str) -> SymmReduceRouteCase:
        ws, odd = self.world_size, [1, 3, 5, 17]
        dst = [[d for d in range(ws) for _ in odd] for _ in range(ws)]
        src = [[list(range(ws)) for _ in odd] for _ in range(ws)]
        return SymmReduceRouteCase(
            name,
            ws,
            [odd * ws for _ in range(ws)],
            [list(odd) for _ in range(ws)],
            dst,
            src,
        )

    def _make_skew_rank0_reduce_route(
        self, name: str, n_tok: int
    ) -> SymmReduceRouteCase:
        ws = self.world_size
        in_sp = [[] if r == 0 else [n_tok] for r in range(ws)]
        out_sp = [[n_tok] if r == 0 else [] for r in range(ws)]
        dst = [[] if r == 0 else [0] for r in range(ws)]
        src = [[list(range(1, ws))] if r == 0 else [] for r in range(ws)]
        return SymmReduceRouteCase(name, ws, in_sp, out_sp, dst, src)

    @staticmethod
    def _make_cast_handle_dict(
        rc: SymmCastRouteCase, n_tok: int
    ) -> dict[str, GrpCollHandle | None]:
        h = GrpCollSymmHandle(
            n_tok,
            n_tok,
            rc.input_split_sizes_per_rank,
            rc.output_split_sizes_per_rank,
            rc.dst_indices_per_rank,
            rc.src_index_per_rank,
        )
        return {"group_cast": h}

    def _compile_self_plan(
        self, is_reduce: bool, tokens: int = 4, tb: int = 512
    ) -> Any:
        ws, rank = self.world_size, self.rank
        sp, single, nested = (
            [[tokens] for _ in range(ws)],
            [[r] for r in range(ws)],
            [[[r]] for r in range(ws)],
        )
        if is_reduce:
            return symm.compile_group_reduce_plan(
                rank, ws, sp, sp, single, nested, [tb], [tb], [tb]
            )
        return symm.compile_group_cast_plan(rank, ws, sp, sp, nested, single, [tb])

    def _call_cast(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmCastRouteCase | None = None,
        **kw: Any,
    ) -> WorkWithPostProcessFn:
        in_sp, out_sp = kw.pop("in_sp", None), kw.pop("out_sp", None)
        dst, src = kw.pop("dst", None), kw.pop("src", None)
        if rc is not None:
            r_in, r_out, r_dst, r_src, _, _ = self._cast_local_route(rc)
            in_sp, out_sp = (r_in if in_sp is None else in_sp), (
                r_out if out_sp is None else out_sp
            )
            dst, src = (r_dst if dst is None else dst), (r_src if src is None else src)
        assert (
            in_sp is not None
            and out_sp is not None
            and dst is not None
            and src is not None
        )
        out = kw.pop("out", None)
        ao = bool(kw.pop("ao", kw.pop("async_op", False)))
        il = kw.pop("il", kw.pop("in_lse", None))
        ol = kw.pop("ol", kw.pop("out_lse", None))
        raw_lse = kw.pop("cast_lse", None)
        eff_lse = (il is not None) if raw_lse is None else bool(raw_lse)
        zc = bool(kw.pop("zc", kw.pop("zero_copy", False)))
        buf, kb = kw.pop("buf", None), kw.pop("kb", None)
        sm, seq, align = (
            bool(kw.pop("sm", False)),
            kw.pop("seq", kw.pop("out_seqlen", None)),
            kw.pop("align", 1),
        )
        opt_map = (
            ("force_sm_send", True if sm else None),
            ("output_seqlen", seq),
            ("split_alignment", align if align != 1 else None),
            ("native_grpcoll_handle_dict", kw.pop("hd", None)),
            ("t2r_idx", kw.pop("t2r_idx", None)),
            ("intra_group", kw.pop("intra_group", None)),
            ("inter_group", kw.pop("inter_group", None)),
            ("hier_group_cast_meta_solver", kw.pop("hier_solver", None)),
        )
        assert not kw, f"Unexpected _call_cast kwargs: {kw}"
        extra: dict[str, Any] = {k: v for k, v in opt_map if v is not None}
        pos = (
            input,
            out,
            in_sp,
            out_sp,
            dst,
            src,
            self.process_group,
            ao,
            eff_lse,
            il,
            ol,
        )
        return group_cast(
            *pos, zero_copy=zc, buffer_name=buf, kernel_barrier=kb, **extra
        )

    def _run_cast(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmCastRouteCase | None = None,
        **kw: Any,
    ) -> Any:
        return self._call_cast(input, rc, **kw).wait_post_process()

    def _call_reduce(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmReduceRouteCase | None = None,
        **kw: Any,
    ) -> WorkWithPostProcessFn:
        in_sp, out_sp = kw.pop("in_sp", None), kw.pop("out_sp", None)
        dst, src = kw.pop("dst", None), kw.pop("src", None)
        if rc is not None:
            r_in, r_out, r_dst, r_src, _, _ = self._reduce_local_route(rc)
            in_sp, out_sp = (r_in if in_sp is None else in_sp), (
                r_out if out_sp is None else out_sp
            )
            dst, src = (r_dst if dst is None else dst), (r_src if src is None else src)
        assert (
            in_sp is not None
            and out_sp is not None
            and dst is not None
            and src is not None
        )
        out = kw.pop("out", None)
        ao = bool(kw.pop("ao", kw.pop("async_op", False)))
        il = kw.pop("il", kw.pop("in_lse", None))
        ol = kw.pop("ol", kw.pop("out_lse", None))
        raw_op = kw.pop("op", None)
        eff_op: GroupReduceOp = (
            ("lse" if il is not None else "sum") if raw_op is None else raw_op
        )
        acc = bool(kw.pop("acc", True))
        cd = kw.pop("cd", kw.pop("comm_dt", None))
        buf, kb, det = (
            kw.pop("buf", None),
            kw.pop("kb", None),
            bool(kw.pop("det", False)),
        )
        sm = bool(kw.pop("sm", False))
        seq, align = kw.pop("seq", kw.pop("out_seqlen", None)), kw.pop("align", 1)
        opt_map = (
            ("force_sm_send", True if sm else None),
            ("output_seqlen", seq),
            ("split_alignment", align if align != 1 else None),
            ("native_grpcoll_handle_dict", kw.pop("hd", None)),
            ("t2r_idx", kw.pop("t2r_idx", None)),
            ("intra_group", kw.pop("intra_group", None)),
            ("inter_group", kw.pop("inter_group", None)),
            ("hier_group_reduce_meta_solver", kw.pop("hier_solver", None)),
        )
        assert not kw, f"Unexpected _call_reduce kwargs: {kw}"
        extra: dict[str, Any] = {k: v for k, v in opt_map if v is not None}
        pos = (
            input,
            out,
            in_sp,
            out_sp,
            dst,
            src,
            self.process_group,
            ao,
            eff_op,
            acc,
            cd,
            il,
            ol,
        )
        return group_reduce(
            *pos, buffer_name=buf, kernel_barrier=kb, deterministic=det, **extra
        )

    def _run_reduce(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmReduceRouteCase | None = None,
        **kw: Any,
    ) -> Any:
        return self._call_reduce(input, rc, **kw).wait_post_process()

    def _run_a2av_cast_reference(
        self,
        inputs: list[torch.Tensor],
        input_lse: torch.Tensor | None,
        rc: SymmCastRouteCase,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        ws, rank, pg = self.world_size, self.rank, self.process_group
        in_sp, dst = rc.input_split_sizes_per_rank[rank], rc.dst_indices_per_rank[rank]
        out_sp, src = strip_right_padded_output_splits(
            rc.output_split_sizes_per_rank[rank], rc.src_index_per_rank[rank], ws
        )
        n_out = sum(out_sp)
        ref_outs: list[torch.Tensor] = []
        ref_lse: torch.Tensor | None = None
        for g_idx, x_g in enumerate(inputs):
            x_c = x_g.contiguous()
            out_g = self._empty((n_out, *x_c.shape[1:]), x_c.dtype)
            args = (x_c, out_g, in_sp, out_sp, dst, src, pg, False)
            if g_idx == 0 and input_lse is not None:
                lse_c = input_lse.contiguous()
                lse_b = self._empty((n_out, int(lse_c.size(1))), lse_c.dtype)
                got_g, ref_lse = a2av_group_cast_impl(
                    *args, True, lse_c, lse_b
                ).wait_post_process(out_g, lse_b)
                ref_outs.append(got_g)
            else:
                ref_outs.append(
                    a2av_group_cast_impl(*args, False).wait_post_process(out_g)
                )
        return ref_outs, ref_lse

    def _run_a2av_reduce_reference(
        self,
        inputs: list[torch.Tensor],
        init_outs: list[torch.Tensor],
        in_lse: torch.Tensor | None,
        init_lse: torch.Tensor | None,
        op: GroupReduceOp,
        rc: SymmReduceRouteCase,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        ws, rank, pg = self.world_size, self.rank, self.process_group
        in_sp, dst = strip_right_padded_input_splits(
            rc.input_split_sizes_per_rank[rank], rc.dst_index_per_rank[rank], ws
        )
        out_sp = rc.output_split_sizes_per_rank[rank]
        srcs = [sorted(set(s)) for s in rc.src_indices_per_rank[rank]]
        n_in, n_out = sum(in_sp), sum(out_sp)
        ref_outs: list[torch.Tensor] = []
        ref_lse: torch.Tensor | None = None
        for g_idx, (x_g, out_init_g) in enumerate(zip(inputs, init_outs)):
            x_s, out_b = (
                x_g[:n_in].contiguous(),
                out_init_g[:n_out].contiguous().clone(),
            )
            args = (x_s, out_b, in_sp, out_sp, dst, srcs, pg, False, op, True)
            if op == "lse":
                assert in_lse is not None and init_lse is not None
                il_b, ol_b = (
                    in_lse[:n_in].contiguous(),
                    init_lse[:n_out].contiguous().clone(),
                )
                got_g, got_l = a2av_group_reduce_impl(
                    *args, None, il_b, ol_b, deterministic=True
                ).wait_post_process(out_b, ol_b)
                ref_outs.append(got_g)
                if g_idx == 0:
                    ref_lse = got_l
            else:
                ref_outs.append(
                    a2av_group_reduce_impl(*args, deterministic=True).wait_post_process(
                        out_b
                    )
                )
        return ref_outs, ref_lse

    def _exact_ref(
        self, inputs: list[torch.Tensor], rc: SymmReduceRouteCase, **kw: Any
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        init_outs: list[torch.Tensor] | None = kw.pop("init_outs", None)
        in_lse: torch.Tensor | None = kw.pop("il", kw.pop("in_lse", None))
        init_lse: torch.Tensor | None = kw.pop("init_lse", None)
        op: GroupReduceOp = kw.pop("op", "lse" if in_lse is not None else "sum")
        acc: bool = bool(kw.pop("acc", True))
        comm_dt: torch.dtype | None = kw.pop("cd", kw.pop("comm_dt", None))
        assert not kw, f"Unexpected _exact_ref kwargs: {kw}"

        ws, rank, num_groups = self.world_size, self.rank, len(inputs)
        in_dt = inputs[0].dtype
        eff_cd = in_dt if comm_dt is None else comm_dt
        out_dt = init_outs[0].dtype if init_outs is not None else in_dt

        in_sp, dst = strip_right_padded_input_splits(
            rc.input_split_sizes_per_rank[rank], rc.dst_index_per_rank[rank], ws
        )
        n_in = sum(in_sp)
        payload = (
            in_sp,
            dst,
            [x_g[:n_in].to(eff_cd).cpu() for x_g in inputs],
            in_lse[:n_in].cpu() if op == "lse" and in_lse is not None else None,
        )
        if ws == 1:
            gathered: list[Any] = [payload]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, payload, group=self.process_group)

        inc_grp: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(num_groups)] for _ in range(ws)
        ]
        inc_lse: list[list[torch.Tensor]] = [[] for _ in range(ws)]
        for s_rank in range(ws):
            s_in_sp, s_dst, s_grps, s_lse = gathered[s_rank]
            cur = 0
            for sz, d in zip(s_in_sp, s_dst):
                if sz > 0 and d == rank:
                    for g in range(num_groups):
                        inc_grp[s_rank][g].append(
                            s_grps[g][cur : cur + sz].to(self.device)
                        )
                    if s_lse is not None:
                        inc_lse[s_rank].append(s_lse[cur : cur + sz].to(self.device))
                cur += sz

        grp_st = [
            [
                torch.cat(inc_grp[s][g], dim=0) if inc_grp[s][g] else None
                for g in range(num_groups)
            ]
            for s in range(ws)
        ]
        lse_st = [
            torch.cat(inc_lse[s], dim=0) if inc_lse[s] else None for s in range(ws)
        ]

        out_sp, src_lists = (
            rc.output_split_sizes_per_rank[rank],
            rc.src_indices_per_rank[rank],
        )
        n_out = sum(out_sp)
        t_sh = [tuple(x_g.shape[1:]) for x_g in inputs]
        acc_dt = _FP64 if (out_dt == _FP64 or eff_cd == _FP64) else _FP32
        ref_outs = [self._empty((n_out, *t_sh[g]), out_dt) for g in range(num_groups)]
        ref_lse: torch.Tensor | None = None
        lse_dt = _FP32
        if op == "lse":
            assert in_lse is not None
            lse_dt = _FP64 if (acc_dt == _FP64 or in_lse.dtype == _FP64) else _FP32
            ref_lse = self._empty((n_out, int(in_lse.size(1))), in_lse.dtype)

        cursors, out_cur = [0] * ws, 0
        for sz, srcs in zip(out_sp, src_lists):
            if sz == 0:
                continue
            s_srcs = sorted(set(srcs))
            s, e = out_cur, out_cur + sz
            out_cur = e

            if acc and not s_srcs:
                assert init_outs is not None
                for g in range(num_groups):
                    ref_outs[g][s:e].copy_(init_outs[g][s:e])
                if op == "lse":
                    assert ref_lse is not None and init_lse is not None
                    ref_lse[s:e].copy_(init_lse[s:e])
                continue

            if op in ("sum", "avg"):
                for g in range(num_groups):
                    if acc:
                        assert init_outs is not None
                        val = init_outs[g][s:e].to(acc_dt)
                    else:
                        val = self._zeros((sz, *t_sh[g]), acc_dt)
                    for sr in s_srcs:
                        st_g = grp_st[sr][g]
                        assert st_g is not None
                        val = val + st_g[cursors[sr] : cursors[sr] + sz].to(acc_dt)
                    if op == "avg":
                        cnt = (1 if acc else 0) + len(s_srcs)
                        if cnt > 1:
                            val = val / torch.tensor(
                                float(cnt), dtype=acc_dt, device=self.device
                            )
                    ref_outs[g][s:e].copy_(val.to(out_dt))
                for sr in s_srcs:
                    cursors[sr] += sz
            else:
                assert ref_lse is not None and in_lse is not None
                if acc:
                    assert init_outs is not None and init_lse is not None
                    cur_l = init_lse[s:e].to(lse_dt)
                    cur_o = [init_outs[g][s:e].to(acc_dt) for g in range(num_groups)]
                else:
                    cur_l = self._full((sz, int(in_lse.size(1))), float("-inf"), lse_dt)
                    cur_o = [
                        self._zeros((sz, *t_sh[g]), acc_dt) for g in range(num_groups)
                    ]
                for sr in s_srcs:
                    off = cursors[sr]
                    cursors[sr] = off + sz
                    ls = lse_st[sr]
                    assert ls is not None
                    inp_xs: list[torch.Tensor] = []
                    for g in range(num_groups):
                        st_g = grp_st[sr][g]
                        assert st_g is not None
                        inp_xs.append(st_g[off : off + sz])
                    cur_o, cur_l = _lse_combine_step(
                        cur_o, cur_l, inp_xs, ls[off : off + sz].to(lse_dt), acc_dt
                    )
                for g in range(num_groups):
                    ref_outs[g][s:e].copy_(cur_o[g].to(out_dt))
                ref_lse[s:e].copy_(cur_l.to(ref_lse.dtype))
        return ref_outs, ref_lse

    def _seed_lse_case(
        self,
        rc: SymmReduceRouteCase,
        in_tok: int,
        out_tok: int,
        seeds: tuple[int, int, int, int],
        cd: torch.dtype,
    ) -> tuple[Any, ...]:
        xe, le = self._seed((in_tok, 4, 32), _FP32, seeds[0]), self._seed(
            (in_tok, 4), _FP32, seeds[1]
        )
        oe, ole = self._seed((out_tok, 4, 32), _FP32, seeds[2]), self._seed(
            (out_tok, 4), _FP32, seeds[3]
        )
        return (
            xe,
            le,
            oe,
            ole,
            self._exact_ref([xe], rc, init_outs=[oe], il=le, init_lse=ole, cd=cd),
        )

    def _assert_tensor_eq(
        self,
        got: torch.Tensor,
        ref: torch.Tensor,
        msg: str,
        bitwise: bool,
        check_u8: bool,
        atol: float,
        rtol: float,
    ) -> None:
        self.assertEqual((got.shape, got.dtype), (ref.shape, ref.dtype), msg=msg)
        if bitwise:
            eq = torch.equal(got, ref) and (
                not check_u8
                or torch.equal(
                    got.contiguous().view(torch.uint8),
                    ref.contiguous().view(torch.uint8),
                )
            )
            self.assertTrue(eq, msg=f"Bitwise mismatch in {msg} rank={self.rank}")
        else:
            assert_close(got, ref, atol=atol, rtol=rtol, test_case=msg)

    def _assert_match(
        self,
        got_outs: torch.Tensor | list[torch.Tensor],
        got_lse: torch.Tensor | None,
        ref: tuple[list[torch.Tensor], torch.Tensor | None],
        ctx: str = "symm",
        **kw: Any,
    ) -> None:
        bw = bool(kw.pop("bw", kw.pop("bitwise", True)))
        u8 = bool(kw.pop("check_uint8", True))
        atol = float(kw.pop("atol", kw.pop("tol", 1e-2)))
        rtol = float(kw.pop("rtol", atol))
        ltol = float(kw.pop("lse_tol", 1e-5))
        assert not kw, f"Unexpected _assert_match kwargs: {kw}"
        ref_outs, ref_lse = ref
        n_out = ref_outs[0].size(0)
        got_list = wrap_to_list(got_outs)
        self.assertEqual(len(got_list), len(ref_outs), msg=ctx)
        for g_idx, (got_g, ref_g) in enumerate(zip(got_list, ref_outs)):
            self._assert_tensor_eq(
                got_g[:n_out], ref_g, f"{ctx}/g={g_idx}", bw, u8, atol, rtol
            )
        if ref_lse is not None:
            assert got_lse is not None
            self._assert_tensor_eq(
                got_lse[:n_out], ref_lse, f"{ctx}/lse", bw, u8, ltol, ltol
            )
        else:
            self.assertIsNone(got_lse, msg=ctx)

    def _verify_cast(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmCastRouteCase,
        ref: tuple[list[torch.Tensor], torch.Tensor | None],
        ctx: str = "",
        *,
        release_zc: bool = True,
        **kw: Any,
    ) -> tuple[
        WorkWithPostProcessFn, torch.Tensor | list[torch.Tensor], torch.Tensor | None
    ]:
        zc = bool(kw.get("zc", kw.get("zero_copy", False)))
        il = kw.get("il", kw.get("in_lse"))
        eff_lse = (
            (il is not None) if kw.get("cast_lse") is None else bool(kw["cast_lse"])
        )
        work = self._call_cast(input, rc, **kw)
        if zc:
            assert isinstance(work, GrpCollSymmCastResult)
            self.assertTrue(work.zero_copy)
        got = work.wait_post_process()
        got_x, got_lse = got if eff_lse else (got, None)
        self._assert_match(got_x, got_lse, ref, ctx or rc.name, check_uint8=False)
        if zc and release_zc:
            assert isinstance(work, GrpCollSymmCastResult)
            work.release()
            self.assertTrue(work.is_released)
        return work, got_x, got_lse

    def _verify_reduce(
        self,
        input: torch.Tensor | list[torch.Tensor],
        rc: SymmReduceRouteCase | None,
        ref: tuple[list[torch.Tensor], torch.Tensor | None],
        *,
        ctx: str = "",
        **kw: Any,
    ) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor | None]:
        bw = bool(kw.pop("bw", kw.pop("bitwise", True)))
        tol = float(kw.pop("tol", 1e-2))
        atol = float(kw.pop("atol", tol))
        rtol = float(kw.pop("rtol", atol))
        ltol = float(kw.pop("lse_tol", 1e-5))
        il = kw.get("il", kw.get("in_lse"))
        raw_op = kw.get("op")
        eff_op: GroupReduceOp = (
            ("lse" if il is not None else "sum") if raw_op is None else raw_op
        )
        got = self._run_reduce(input, rc, **kw)
        got_x, got_lse = got if eff_op == "lse" else (got, None)
        label = ctx or (f"{rc.name}/{eff_op}" if rc is not None else eff_op)
        self._assert_match(
            got_x, got_lse, ref, label, bw=bw, atol=atol, rtol=rtol, lse_tol=ltol
        )
        return got_x, got_lse

    def _assert_no_all_gather(self, fn: Callable[[], _T]) -> _T:
        orig_ag, ag_count = dist.all_gather_object, 0

        def _counting_ag(*args: Any, **kwargs: Any) -> Any:
            nonlocal ag_count
            ag_count += 1
            return orig_ag(*args, **kwargs)

        dist.all_gather_object = _counting_ag  # type: ignore[assignment]
        try:
            res = fn()
        finally:
            dist.all_gather_object = orig_ag  # type: ignore[assignment]
        self.assertEqual(ag_count, 0)
        return res


class TestSymmGroupCastBase(_SymmCollectiveDistTestBase):
    """Comprehensive ws = 1..8 symmetric-memory group_cast test suite."""

    timeout: int = 600

    def _run_route_and_dtype_matrix(self, route_cases: list[SymmCastRouteCase]) -> None:
        rank = self.rank
        shape_specs: list[tuple[list[tuple[int, ...]], torch.dtype]] = [
            ([(4, 64)], _BF16),
            ([(4, 64)], _FP16),
            ([(2, 64)], _FP32),
            ([(2, 32)], _FP64),
            ([(2, 32)], _FP64),
            ([(1, 320)], _BF16),
            ([(1, 192), (1, 128)], _BF16),
            ([(1, 128), (1, 64), (1, 256)], _FP16),
        ]
        for rc_idx, rc in enumerate(route_cases):
            _, _, _, _, in_tok, n_out = self._cast_local_route(rc)
            pad_len = (
                rc.padded_output_seqlen_per_rank[rank]
                if rc.padded_output_seqlen_per_rank is not None
                else None
            )
            for spec_idx, (shapes, dt) in enumerate(shape_specs):
                has_lse = spec_idx % 2 == 0
                s_base = rc_idx * 300 + spec_idx * 30
                inputs = self._seed_group(in_tok, shapes, dt, 10000 + s_base + rank * 3)
                in_arg = _unwrap_single(inputs)
                lse_dt = _FP64 if dt == _FP64 else _FP32
                il = (
                    self._seed((in_tok, 4), lse_dt, 20000 + s_base + rank)
                    if has_lse
                    else None
                )
                ref = self._run_a2av_cast_reference(inputs, il, rc)
                hd: dict[str, GrpCollHandle | None] = {}

                for sm in (False, True):
                    if pad_len is not None:
                        sentinel = -77.0
                        pre_outs = [
                            self._full((pad_len, *sh), sentinel, dt) for sh in shapes
                        ]
                        pre_lse = (
                            self._full((pad_len, 4), sentinel, lse_dt)
                            if has_lse
                            else None
                        )
                        self._verify_cast(
                            in_arg,
                            rc,
                            ref,
                            out=_unwrap_single(pre_outs),
                            ao=True,
                            il=il,
                            ol=pre_lse,
                            sm=sm,
                            hd=hd,
                        )
                        for g_out in pre_outs:
                            self.assertTrue(torch.all(g_out[n_out:] == sentinel).item())
                        if pre_lse is not None:
                            self.assertTrue(
                                torch.all(pre_lse[n_out:] == sentinel).item()
                            )

                        f_hd: dict[str, GrpCollHandle | None] = {}
                        _, got_sx, _ = self._verify_cast(
                            in_arg, rc, ref, il=il, seq=pad_len, sm=sm, hd=f_hd
                        )
                        for g_t in wrap_to_list(got_sx):
                            self.assertEqual(g_t.size(0), pad_len)
                        symm_h = f_hd["group_cast"]
                        assert isinstance(symm_h, GrpCollSymmHandle)
                        self.assertEqual(symm_h.num_recv_tokens, pad_len)
                    else:
                        self._verify_cast(in_arg, rc, ref, ao=sm, il=il, sm=sm, hd=hd)
                    self._verify_cast(
                        in_arg, rc, ref, ao=True, il=il, zc=True, sm=sm, hd=hd
                    )

    def _run_lse_heads_and_unaligned_4b_fallback(self, rc: SymmCastRouteCase) -> None:
        rank = self.rank
        _, _, _, _, in_tok, _ = self._cast_local_route(rc)
        x = self._seed((in_tok, 2, 64), _BF16, 31000 + rank)
        hd: dict[str, GrpCollHandle | None] = {}

        for (h_idx, h), lse_dt in itertools.product(
            enumerate((1, 2, 3, 4, 7, 64, 128)), (_FP32, _FP64)
        ):
            lse = self._seed(
                (in_tok, h),
                lse_dt,
                32000 + h_idx * 50 + (1 if lse_dt == _FP64 else 0) + rank,
            )
            ref = self._run_a2av_cast_reference([x], lse, rc)
            for sm in (False, True):
                self._verify_cast(x, rc, ref, ao=True, il=lse, zc=True, sm=sm, hd=hd)

        for h, lse_dt in itertools.product((4, 7, 64), (_FP32, _FP64)):
            ul_lse = self._make_unaligned_lse_slice(
                in_tok, h, lse_dt, 35000 + h * 10 + rank
            )
            ref = self._run_a2av_cast_reference([x], ul_lse, rc)
            for sm in (False, True):
                self._verify_cast(x, rc, ref, il=ul_lse, sm=sm, hd=hd)

    def _run_zero_copy_multi_epoch_and_streams(self, rc: SymmCastRouteCase) -> None:
        rank = self.rank
        _, _, _, _, in_tok, _ = self._cast_local_route(rc)
        def_s, cons_s = torch.cuda.default_stream(self.device), torch.cuda.Stream(
            device=self.device
        )
        self.assertEqual(int(def_s.cuda_stream), 0)
        hd: dict[str, GrpCollHandle | None] = {}
        gc_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastDefault
        )
        self.assertEqual(gc_buf.num_slots, 4)

        for ep in range(20):
            x = self._seed((in_tok, 2, 64), _FP32, 40000 + ep * 37 + rank)
            lse = self._seed((in_tok, 3), _FP32, 45000 + ep * 37 + rank)
            ref = self._run_a2av_cast_reference([x], lse, rc)
            with torch.cuda.stream(def_s):
                work = self._call_cast(
                    x, rc, ao=True, il=lse, zc=True, sm=(ep % 2 == 1), hd=hd
                )
                assert isinstance(work, GrpCollSymmCastResult)
                self.assertEqual(work.slot_idx, (work.epoch - 1) % gc_buf.num_slots)
                gx, gl = work.wait_post_process()

            if ep % 2 == 0:
                self._assert_match(gx, gl, ref, check_uint8=False)
                work.release(stream=def_s)
            else:
                cons_s.wait_stream(def_s)
                with torch.cuda.stream(cons_s):
                    cx, cl = gx.clone(), gl.clone()
                    work.release(stream=cons_s)
                def_s.wait_stream(cons_s)
                self._assert_match(cx, cl, ref, check_uint8=False)

    def _run_barrier_watchdog_and_sync_debug(
        self, empty_case: SymmCastRouteCase, mixed_case: SymmCastRouteCase
    ) -> None:
        rank = self.rank
        for rc in (mixed_case, empty_case):
            _, _, _, _, in_tok, _ = self._cast_local_route(rc)
            x = self._seed((in_tok, 2, 64), _BF16, 50000 + rank)
            ref = self._run_a2av_cast_reference([x], None, rc)
            hd: dict[str, GrpCollHandle | None] = {}
            for sm in (False, True):
                gx = self._run_with_kernel_barrier(
                    lambda kb: self._run_cast(x, rc, sm=sm, kb=kb, hd=hd)
                )
                self._assert_match(gx, None, ref, check_uint8=False)

        _, _, _, _, in_tok, n_out = self._cast_local_route(mixed_case)
        x = self._seed((in_tok, 2, 64), _BF16, 52000 + rank)
        lse = self._seed((in_tok, 5), _FP32, 53000 + rank)
        ref = self._run_a2av_cast_reference([x], lse, mixed_case)
        hd = {}

        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for step in range(6):
                self._verify_cast(
                    x,
                    mixed_case,
                    ref,
                    ao=True,
                    il=lse,
                    zc=True,
                    sm=(step % 2 == 1),
                    hd=hd,
                )

        pre_out, pre_lse = self._empty((n_out, 2, 64), _BF16), self._empty(
            (n_out, 5), _FP32
        )
        last_zc: GrpCollSymmCastResult | None = None
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(6):
                if step % 2 == 0:
                    w = self._call_cast(
                        x,
                        mixed_case,
                        ao=True,
                        il=lse,
                        zc=True,
                        sm=(step % 4 == 2),
                        hd=hd,
                    )
                    assert isinstance(w, GrpCollSymmCastResult)
                    last_x, last_l = w.wait_post_process()
                    if step < 4:
                        w.release()
                    else:
                        last_zc = w
                else:
                    self._call_cast(
                        x,
                        mixed_case,
                        out=pre_out,
                        ao=True,
                        il=lse,
                        ol=pre_lse,
                        sm=True,
                        hd=hd,
                    ).wait_post_process(pre_out, pre_lse)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.cuda.synchronize()
        self._assert_match(pre_out, pre_lse, ref, check_uint8=False)
        assert last_zc is not None
        try:
            self._assert_match(last_x, last_l, ref, check_uint8=False)
        finally:
            last_zc.release()

    def _run_negative_contracts_and_slot_lifecycle(
        self, mixed_case: SymmCastRouteCase
    ) -> None:
        ws, rank, dev = self.world_size, self.rank, self.device
        in_sp, out_sp, _, src_idx, in_tok, _ = self._cast_local_route(mixed_case)
        x = self._seed((in_tok, 2, 64), _BF16, 60000 + rank)
        ref = self._run_a2av_cast_reference([x], None, mixed_case)
        hd: dict[str, GrpCollHandle | None] = {}

        warm = self._call_cast(x, mixed_case, hd=hd)
        warm.wait_post_process()
        assert isinstance(warm, GrpCollSymmCastResult)
        self._expect_err(RuntimeError, "only valid when zero_copy=True", warm.release)
        self._assert_cuda_graph_rejected(
            lambda: self._call_cast(x, mixed_case, ao=True, hd=hd)
        )

        t_in, t_out = torch.tensor(in_sp, device=dev), torch.tensor(out_sp, device=dev)
        t_dst, t_src = self._zeros((len(in_sp), ws), torch.int64), torch.tensor(
            src_idx, device=dev
        )
        self._expect_err(
            NotImplementedError,
            None,
            lambda: group_cast(x, None, t_in, t_out, t_dst, t_src, self.process_group),
        )
        self._expect_err(
            NotImplementedError,
            None,
            lambda: self._call_cast(
                x, mixed_case, t2r_idx=self._zeros((in_tok, ws), torch.int64)
            ),
        )
        self._expect_err(
            RuntimeError,
            "divisible by 16",
            lambda: self._call_cast(
                self._zeros((in_tok, 1, 3), _BF16), mixed_case, hd=hd
            ),
        )

        ne_tok = max(1, in_tok)
        unaligned_x = self._zeros((1 + ne_tok * 8,), _BF16)[1:].view(ne_tok, 1, 8)
        self.assertEqual(unaligned_x.data_ptr() % 16, 2)
        ne_rc = self._self_cast_route([ne_tok])
        ne_hd = self._make_cast_handle_dict(ne_rc, ne_tok)
        self._expect_err(
            RuntimeError,
            "16-byte aligned",
            lambda: self._call_cast(unaligned_x, ne_rc, hd=ne_hd),
        )

        qo_name = GrpCollBufferName.GroupCastQO
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(self.process_group, qo_name)
        qo_slots = qo_buf.num_slots
        self.assertEqual((qo_slots, qo_buf.epoch), (4, 0))

        held: list[GrpCollSymmCastResult] = []
        for ep in range(1, qo_slots + 1):
            w_zc = self._call_cast(x, mixed_case, zc=True, buf=qo_name, hd=hd)
            assert isinstance(w_zc, GrpCollSymmCastResult)
            w_zc.wait_post_process()
            self.assertEqual((w_zc.epoch, w_zc.slot_idx), (ep, ep - 1))
            held.append(w_zc)
        self.assertEqual(qo_buf.epoch, qo_slots)

        self._expect_err(
            RuntimeError,
            "unreleased zero-copy",
            lambda: self._call_cast(x, mixed_case, zc=True, buf=qo_name, hd=hd),
        )
        self.assertEqual(qo_buf.epoch, qo_slots)

        held[0].release()
        self._expect_err(RuntimeError, "Duplicate release", held[0].release)

        wrap_ep = qo_slots + 1
        w_ep4, _, _ = self._verify_cast(
            x, mixed_case, ref, zc=True, buf=qo_name, hd=hd, release_zc=False
        )
        assert isinstance(w_ep4, GrpCollSymmCastResult)
        self.assertEqual(
            (w_ep4.epoch, w_ep4.slot_idx, qo_buf.epoch), (wrap_ep, 0, wrap_ep)
        )

        self._expect_err(
            RuntimeError,
            "while zero-copy slot",
            lambda: qo_buf.ensure_window_capacity(qo_buf.slot_stride_bytes * 4),
        )
        self.assertEqual(qo_buf.epoch, wrap_ep)

        big_tok = 512
        big_x = self._seed((big_tok, 4, 256), _FP32, 65000 + rank)
        big_rc = self._ring_cast_route(big_tok, f"ws{ws}_big_window_growth")
        big_hd = self._make_cast_handle_dict(big_rc, big_tok)
        held[1].release()
        self._expect_err(
            RuntimeError,
            "while zero-copy slot",
            lambda: self._call_cast(big_x, big_rc, zc=True, buf=qo_name, hd=big_hd),
        )
        self.assertEqual(qo_buf.epoch, wrap_ep)

        for rem_w in held[2:]:
            rem_w.release()
        w_ep4.release()

        big_ref = self._run_a2av_cast_reference([big_x], None, big_rc)
        w_ep5, _, _ = self._verify_cast(
            big_x, big_rc, big_ref, zc=True, buf=qo_name, hd=big_hd, release_zc=False
        )
        assert isinstance(w_ep5, GrpCollSymmCastResult)
        self.assertEqual((w_ep5.epoch, w_ep5.slot_idx), (wrap_ep + 1, 1))
        self.assertGreaterEqual(qo_buf.ensure_window_capacity(0), 6 * 1024 * 1024)
        w_ep5.release()

    def _run_recreate_async_release_and_handle_regressions(
        self, mixed_case: SymmCastRouteCase
    ) -> None:
        ws, rank, pg = self.world_size, self.rank, self.process_group
        _, _, _, _, in_tok, _ = self._cast_local_route(mixed_case)
        hd: dict[str, GrpCollHandle | None] = {}
        qo_name = GrpCollBufferName.GroupCastQO

        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(pg, qo_name)
        expected_retired_ep = qo_buf.epoch + 1
        x_hold = self._seed((in_tok, 2, 64), _BF16, 70000 + rank)
        w_held = self._call_cast(x_hold, mixed_case, zc=True, buf=qo_name, hd=hd)
        assert isinstance(w_held, GrpCollSymmCastResult)
        w_held.wait_post_process()
        self.assertEqual(
            (qo_buf.epoch, self._active_slot_count(qo_buf)), (expected_retired_ep, 1)
        )

        self._expect_err(
            RuntimeError,
            "while zero-copy slot",
            lambda: grpcoll_buffer_mgr.release_buffer(pg, qo_name),
        )
        self.assertTrue(qo_buf.native_buffer.is_slot_in_use(w_held.slot_idx))
        self.assertIs(grpcoll_buffer_mgr.get_symm_buffer(pg, qo_name), qo_buf)

        self._expect_err(
            RuntimeError,
            "while zero-copy slot",
            lambda: grpcoll_buffer_mgr.release_group(pg),
        )
        self.assertIsNotNone(grpcoll_buffer_mgr.get_config(pg))
        self.assertTrue(qo_buf.native_buffer.is_slot_in_use(w_held.slot_idx))
        self._expect_err(RuntimeError, "zero-copy slot lease", qo_buf.context.close)

        w_held.release()
        self.assertEqual(self._active_slot_count(qo_buf), 0)
        ctx_ref, cast_h = qo_buf.context, hd["group_cast"]
        assert isinstance(cast_h, GrpCollSymmHandle)
        grpcoll_buffer_mgr.release_buffer(pg, qo_name)
        self._expect_err(
            RuntimeError,
            "destroyed",
            lambda: qo_buf.group_cast(inputs=[x_hold], handle=cast_h),
        )
        self._expect_err(
            RuntimeError, "num_slots", lambda: symm.SymmBuffer(ctx_ref, 2, 1)
        )

        rec_qo = grpcoll_buffer_mgr.get_symm_buffer(pg, qo_name)
        self.assertIsNot(rec_qo, qo_buf)
        self.assertEqual(rec_qo.epoch, expected_retired_ep)
        self.assertGreater(rec_qo.slot_stride_bytes, 0)

        for step in range(rec_qo.num_slots + 1):
            x_r = self._seed((in_tok, 2, 64), _FP32, 71000 + step * 97 + rank)
            l_r = self._seed((in_tok, 4), _FP32, 72000 + step * 97 + rank)
            ref_r = self._run_a2av_cast_reference([x_r], l_r, mixed_case)
            dist.barrier(pg, device_ids=[torch.cuda.current_device()])
            if rank == 0 and ws >= 2:
                torch.cuda._sleep(2_000_000)
            self._verify_cast(
                x_r,
                mixed_case,
                ref_r,
                il=l_r,
                zc=(step % 2 == 1),
                sm=(step >= 2),
                buf=qo_name,
                hd=hd,
            )

        rel_s, def_s = torch.cuda.Stream(device=self.device), torch.cuda.default_stream(
            self.device
        )
        for b_idx in range(7):
            xb = self._seed((in_tok, 2, 64), _BF16, 73000 + b_idx * 41 + rank)
            if rank == 0 and ws >= 2 and b_idx < 3:
                torch.cuda._sleep(1_000_000)
            wb = self._call_cast(
                xb,
                mixed_case,
                ao=True,
                zc=True,
                sm=(b_idx % 2 == 1),
                buf=qo_name,
                hd=hd,
            )
            assert isinstance(wb, GrpCollSymmCastResult)
            wb.release(stream=def_s if b_idx % 2 == 0 else rel_s)

        xv = self._seed((in_tok, 2, 64), _BF16, 74500 + rank)
        ref_v = self._run_a2av_cast_reference([xv], None, mixed_case)
        wv = self._call_cast(
            xv, mixed_case, ao=True, zc=True, sm=True, buf=qo_name, hd=hd
        )
        assert isinstance(wv, GrpCollSymmCastResult)

        if torch.cuda.device_count() >= 2:
            f_dev = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            f_stream = torch.cuda.Stream(device=f_dev)
            self._expect_err(
                RuntimeError, "device", lambda: wv.release(stream=f_stream)
            )
            self.assertFalse(wv.is_released)
            self._expect_err(
                RuntimeError,
                "device",
                lambda: rec_qo.release_slot(wv.slot_idx, wv.epoch, stream=f_stream),
            )
            self._expect_err(
                RuntimeError,
                None,
                lambda: rec_qo.native_buffer.release_slot(
                    wv.slot_idx, wv.epoch, int(f_stream.cuda_stream)
                ),
            )
            self.assertTrue(rec_qo.native_buffer.is_slot_in_use(wv.slot_idx))
            self.assertEqual(self._active_slot_count(rec_qo), 1)

            own_def_s = torch.cuda.default_stream(rec_qo.context.device_id)
            with torch.cuda.device(f_dev):
                self._expect_err(RuntimeError, "device", wv.release)
                self.assertFalse(wv.is_released)
                got_vx = wv.wait_post_process()
                f_ev = torch.cuda.Event()
                f_ev.record(torch.cuda.current_stream(f_dev))
            own_def_s.wait_event(f_ev)
            self._assert_match(got_vx, None, ref_v, check_uint8=False)
            with torch.cuda.device(f_dev):
                wv.release(stream=own_def_s)
            self.assertTrue(wv.is_released)
        else:
            self._assert_match(wv.wait_post_process(), None, ref_v, check_uint8=False)
            wv.release()
        self.assertEqual(self._active_slot_count(rec_qo), 0)

        sa2_in = [[s * 2 for s in sp] for sp in mixed_case.input_split_sizes_per_rank]
        sa2_out = [[s * 2 for s in sp] for sp in mixed_case.output_split_sizes_per_rank]
        sa2_rc = SymmCastRouteCase(
            f"ws{ws}_sa2",
            ws,
            sa2_in,
            sa2_out,
            mixed_case.dst_indices_per_rank,
            mixed_case.src_index_per_rank,
        )
        x_sa2, l_sa2 = self._seed((in_tok * 2, 2, 64), _BF16, 76000 + rank), self._seed(
            (in_tok * 2, 4), _FP32, 76500 + rank
        )
        ref_sa2 = self._run_a2av_cast_reference([x_sa2], l_sa2, sa2_rc)
        sa2_hd: dict[str, GrpCollHandle | None] = {}
        for sm in (False, True):
            self._verify_cast(
                x_sa2, mixed_case, ref_sa2, il=l_sa2, align=2, sm=sm, hd=sa2_hd
            )

        x_rt = self._seed((4, 2, 64), _BF16, 77000 + rank)
        rt_22 = self._self_cast_route([2, 2])
        rt_hd: dict[str, GrpCollHandle | None] = {}
        self._run_cast(x_rt, rt_22, hd=rt_hd)
        orig_h = rt_hd["group_cast"]
        assert isinstance(orig_h, GrpCollSymmHandle)
        self.assertEqual(orig_h.num_recv_tokens, 4)

        for bx, bi, bo, bd, bs in (
            (x_rt, [2, 2], [2], [[rank], []], [rank]),
            (x_rt, [4], [4], [[rank]], [rank]),
            (x_rt[:2], [1, 1], [1, 1], [[rank], [rank]], [rank, rank]),
        ):
            self._expect_err(
                ValueError,
                "Cached GrpCollSymmHandle",
                lambda: self._call_cast(
                    bx, in_sp=bi, out_sp=bo, dst=bd, src=bs, hd=rt_hd
                ),
            )
        self.assertFalse(
            orig_h.matches_local_cast_route(
                rank, ws, 4, [1, 3], [1, 3], [[rank], [rank]], [rank, rank]
            )
        )

        pad_buf, l_rt = self._empty((8, 2, 64), _BF16), self._seed(
            (4, 3), _FP32, 77500 + rank
        )
        got_px, got_pl = self._run_cast(x_rt, rt_22, out=pad_buf, il=l_rt, hd=rt_hd)
        self.assertIs(rt_hd["group_cast"], orig_h)
        self.assertEqual(
            (orig_h.num_recv_tokens, got_px.size(0), got_pl.size(0)), (8, 8, 8)
        )
        self.assertTrue(
            torch.equal(pad_buf[:4], x_rt) and torch.equal(got_pl[:4], l_rt)
        )

        mut_hd: dict[str, GrpCollHandle | None] = {}
        self._run_cast(x_rt, rt_22, hd=mut_hd)
        mut_h = mut_hd["group_cast"]
        assert isinstance(mut_h, GrpCollSymmHandle)
        mut_h.dst_indices_per_rank[rank][1].clear()
        self.assertEqual(
            mut_h.snapshot_cast_routing_tables()[2][rank], [[rank], [rank]]
        )
        self.assertFalse(
            mut_h.matches_local_cast_route(
                rank, ws, 4, [2, 2], [2, 2], [[rank], [rank]], [rank, rank]
            )
        )
        for fn in (
            lambda: mut_h.dst_indices_per_rank[rank].pop(),
            lambda: mut_h.dst_indices_per_rank.clear(),
        ):
            fn()
            self._expect_err(
                ValueError,
                "Cached GrpCollSymmHandle",
                lambda: self._call_cast(x_rt, rt_22, hd=mut_hd),
            )

        fail_hd: dict[str, GrpCollHandle | None] = {}
        self._expect_err(
            RuntimeError,
            "divisible by 16",
            lambda: self._call_cast(self._zeros((4, 1, 3), _BF16), rt_22, hd=fail_hd),
        )
        self.assertEqual(fail_hd, {})

        c_tbls = (
            orig_h.input_split_sizes_per_rank,
            orig_h.output_split_sizes_per_rank,
            orig_h.dst_indices_per_rank,
            orig_h.src_index_per_rank,
        )
        ov_plan = rec_qo.native_buffer.prepare_plan(
            symm.compile_group_cast_plan(rank, ws, *c_tbls, [256])
        )
        ep_pre = rec_qo.epoch
        self._expect_err(
            RuntimeError,
            "debug_wait_timeout_ms",
            lambda: rec_qo.native_buffer.group_cast(
                inputs=[x_rt], plan=ov_plan, debug_wait_timeout_ms=(1 << 58)
            ),
        )
        self.assertEqual(rec_qo.epoch, ep_pre)

    def _run_sync_single_stream_fast_path_and_stream_switching(
        self, mixed_case: SymmCastRouteCase, asym_case: SymmCastRouteCase
    ) -> None:
        rank = self.rank
        s1, s2, def_s = (
            torch.cuda.Stream(device=self.device),
            torch.cuda.Stream(device=self.device),
            torch.cuda.default_stream(self.device),
        )

        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for rc in (mixed_case, asym_case):
                _, _, _, _, in_tok, _ = self._cast_local_route(rc)
                hd: dict[str, GrpCollHandle | None] = {}
                ep_data = []
                for ep in range(16):
                    xe = self._seed((in_tok, 2, 64), _BF16, 81000 + ep * 37 + rank)
                    le = self._seed((in_tok, 5), _FP32, 82000 + ep * 37 + rank)
                    ep_data.append(
                        (xe, le, self._run_a2av_cast_reference([xe], le, rc))
                    )

                s1.wait_stream(def_s)
                s2.wait_stream(def_s)
                for ep, (xe, le, ref) in enumerate(ep_data):
                    m = ep % 4
                    if m == 2:
                        with torch.cuda.stream(def_s):
                            self._verify_cast(xe, rc, ref, il=le, sm=True, hd=hd)
                    else:
                        ls, cs = (s1 if m in (0, 1) else s2), (
                            s2 if m in (0, 3) else def_s
                        )
                        ls.wait_stream(def_s)
                        with torch.cuda.stream(ls):
                            w = self._call_cast(
                                xe, rc, ao=(m == 1), il=le, zc=True, sm=True, hd=hd
                            )
                            assert isinstance(w, GrpCollSymmCastResult)
                            if m != 1:
                                gx, gl = w.wait_post_process()
                                if cs is not ls:
                                    cs.wait_stream(ls)
                        with torch.cuda.stream(cs):
                            if m == 1:
                                gx, gl = w.wait_post_process()
                            gxc, glc = gx.clone(), gl.clone()
                            w.release(stream=cs)
                        if cs is not def_s:
                            def_s.wait_stream(cs)
                        self._assert_match(gxc, glc, ref, check_uint8=False)
        torch.cuda.synchronize(self.device)

    def _execute_full_symm_cast_suite(self) -> None:
        rc_list = generate_symm_cast_route_cases(self.world_size)
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"
        ):
            self._run_route_and_dtype_matrix(rc_list)
            self._run_lse_heads_and_unaligned_4b_fallback(rc_list[2])
            self._run_zero_copy_multi_epoch_and_streams(rc_list[2])
            self._run_barrier_watchdog_and_sync_debug(rc_list[0], rc_list[2])
            self._run_negative_contracts_and_slot_lifecycle(rc_list[2])
            self._run_recreate_async_release_and_handle_regressions(rc_list[2])
            self._run_sync_single_stream_fast_path_and_stream_switching(
                rc_list[2], rc_list[3]
            )
        dist.barrier(device_ids=[torch.cuda.current_device()])


class TestSymmGroupCastWs1(TestSymmGroupCastBase):
    _world_size = 1

    @with_comms
    def test_symm_group_cast(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs2(TestSymmGroupCastWs1):
    _world_size = 2


class TestSymmGroupCastWs3(TestSymmGroupCastWs1):
    _world_size = 3


class TestSymmGroupCastWs4(TestSymmGroupCastWs1):
    _world_size = 4


class TestSymmGroupCastWs5(TestSymmGroupCastWs1):
    _world_size = 5


class TestSymmGroupCastWs6(TestSymmGroupCastWs1):
    _world_size = 6


class TestSymmGroupCastWs7(TestSymmGroupCastWs1):
    _world_size = 7


class TestSymmGroupCastWs8(TestSymmGroupCastWs1):
    _world_size = 8


class TestSymmGroupReduceBase(_SymmCollectiveDistTestBase):
    """Comprehensive ws = 1..8 symmetric-memory dual-stream group_reduce test suite."""

    timeout: int = 900
    _scale_non_dyadic: bool = True

    def _assert_bf16_reduce_by_split(
        self,
        got_outs: torch.Tensor | list[torch.Tensor],
        ref: tuple[list[torch.Tensor], torch.Tensor | None],
        out_splits: Sequence[int],
        src_indices: Sequence[Sequence[int]],
        is_direct_1hop: bool,
        ctx: str,
    ) -> None:
        ref_outs, ref_lse = ref
        self.assertIsNone(ref_lse, msg=ctx)
        got_list = wrap_to_list(got_outs)
        self.assertEqual(len(got_list), len(ref_outs), msg=ctx)
        bf16_rtol = 1.6e-2
        off = 0
        for sp_idx, (sz, srcs) in enumerate(zip(out_splits, src_indices)):
            if sz == 0:
                continue
            k = len(srcs)
            if k == 0:
                bw, atol, rtol = True, 0.0, 0.0
            elif not is_direct_1hop:
                bw, atol, rtol = False, 4e-2, bf16_rtol
            elif k == 1:
                bw, atol, rtol = False, 1e-2, bf16_rtol
            else:
                bw, atol, rtol = False, 1.5e-2 * k, bf16_rtol
            for g_idx, (got_g, ref_g) in enumerate(zip(got_list, ref_outs)):
                self._assert_tensor_eq(
                    got_g[off : off + sz],
                    ref_g[off : off + sz],
                    f"{ctx}/sp={sp_idx}(k={k})/g={g_idx}",
                    bw,
                    True,
                    atol,
                    rtol,
                )
            off += sz
        self.assertEqual(off, ref_outs[0].size(0), msg=ctx)

    def _run_direct_symm_slice_matrix(
        self,
        gr_buf: SymmGrpCollBuffer,
        routes: list[SymmReduceRouteCase],
        cases: Sequence[
            tuple[torch.dtype, torch.dtype, Sequence[tuple[int, ...]], float | None]
        ],
        layout: tuple[int, int, float],
        seeds: tuple[int, int, int, int],
        mixed_fb: bool = False,
    ) -> None:
        ws, rank = self.world_size, self.rank
        row_pad, row_lead, sentinel = layout
        seed_in, seed_out, seed_stride, rank_mul = seeds
        max_out = max(
            sum(rc.output_split_sizes_per_rank[r]) for rc in routes for r in range(ws)
        )
        stride = max_out + row_pad
        total_rows, rank_off = stride * ws + row_pad, rank * stride + row_lead

        for dt_idx, (in_dt, out_dt, shapes, tol) in enumerate(cases):
            pools = [
                gr_buf.allocate_symm_tensor((total_rows, *sh), dtype=out_dt)
                for sh in shapes
            ]
            if mixed_fb:
                for pt in pools:
                    self.assertEqual(int(pt.count_nonzero().item()), 0)

            for rc in routes:
                _, out_sp, _, src_idxs, in_tok, out_tok = self._reduce_local_route(rc)
                s_off = dt_idx * seed_stride + rank * rank_mul
                inputs = self._seed_group(in_tok, shapes, in_dt, seed_in + s_off)
                inits = self._seed_group(out_tok, shapes, out_dt, seed_out + s_off)
                ref = self._exact_ref(inputs, rc, init_outs=inits, cd=out_dt)
                hd: dict[str, GrpCollHandle | None] = {}

                for ao in (False, True):
                    views = []
                    for g, pool_g in enumerate(pools):
                        pool_g.fill_(sentinel)
                        vg = pool_g[rank_off : rank_off + out_tok]
                        vg.copy_(inits[g])
                        views.append(vg)
                    u_in, u_vw = _unwrap_single(inputs), _unwrap_single(views)
                    if tol is None:
                        got = self._run_reduce(
                            u_in, rc, out=u_vw, ao=ao, cd=out_dt, hd=hd
                        )
                        assert not isinstance(got, tuple)
                        self._assert_bf16_reduce_by_split(
                            got,
                            ref,
                            out_sp,
                            src_idxs,
                            is_direct_1hop=(in_dt == _BF16),
                            ctx=f"{rc.name}/ao={ao}/in={in_dt}",
                        )
                    else:
                        self._verify_reduce(
                            u_in,
                            rc,
                            ref,
                            out=u_vw,
                            ao=ao,
                            cd=out_dt,
                            hd=hd,
                            bw=False,
                            tol=tol,
                        )
                    for pg in pools:
                        self.assertTrue(
                            bool(torch.all(pg[:rank_off] == sentinel).item())
                        )
                        self.assertTrue(
                            bool(torch.all(pg[rank_off + out_tok :] == sentinel).item())
                        )

                if mixed_fb and len(shapes) == 2:
                    pools[0].fill_(0.0)
                    mg0 = pools[0][rank_off : rank_off + out_tok]
                    mg0.copy_(inits[0])
                    if tol is None:
                        got_fb = self._run_reduce(
                            inputs,
                            rc,
                            out=[mg0, inits[1].clone()],
                            ao=True,
                            cd=out_dt,
                            hd=hd,
                        )
                        assert not isinstance(got_fb, tuple)
                        self._assert_bf16_reduce_by_split(
                            got_fb,
                            ref,
                            out_sp,
                            src_idxs,
                            is_direct_1hop=False,
                            ctx=f"{rc.name}/mixed_fb/in={in_dt}",
                        )
                    else:
                        self._verify_reduce(
                            inputs,
                            rc,
                            ref,
                            out=[mg0, inits[1].clone()],
                            ao=True,
                            cd=out_dt,
                            hd=hd,
                            bw=False,
                            tol=tol,
                        )
            del pools
            gr_buf.clear_symm_tensors()

    def _run_fp64_bitwise_match_vs_a2av(
        self, route_cases: list[SymmReduceRouteCase]
    ) -> None:
        ws, rank = self.world_size, self.rank
        op_specs: list[tuple[GroupReduceOp, torch.dtype | None, int]] = [
            ("sum", None, 1),
            ("sum", None, 3),
            ("avg", None, 1),
            ("avg", None, 2),
            ("lse", _FP32, 1),
            ("lse", _FP64, 2),
        ]
        for rc_idx, rc in enumerate(route_cases):
            _, _, _, src_idxs, n_in, n_out = self._reduce_local_route(rc)
            pad_seq = rc.padded_input_seqlen_per_rank
            pad_in = (pad_seq[rank] - n_in) if pad_seq is not None else 0
            pad_out = 4 if pad_seq is not None else 0

            for spec_idx, (op, lse_dt, ng) in enumerate(op_specs):
                s_base = rc_idx * 400 + spec_idx * 40
                shapes = [(8, 16)] * ng
                raw_in = self._seed_group(
                    n_in, shapes, _FP64, 100000 + s_base + rank * 5
                )
                inputs = [_pad_rows(t, pad_in, float("nan")) for t in raw_in]
                inits = self._seed_group(
                    n_out, shapes, _FP64, 110000 + s_base + rank * 5
                )
                il = (
                    _pad_rows(
                        self._seed((n_in, 8), lse_dt, 120000 + s_base + rank),
                        pad_in,
                        float("nan"),
                    )
                    if lse_dt is not None
                    else None
                )
                init_l = (
                    self._seed((n_out, 8), lse_dt, 130000 + s_base + rank)
                    if lse_dt is not None
                    else None
                )

                ref_a2av = self._run_a2av_reduce_reference(
                    inputs, inits, il, init_l, op, rc
                )
                ref_ex = (
                    self._exact_ref(
                        inputs, rc, init_outs=inits, il=il, init_lse=init_l, cd=_FP64
                    )
                    if op == "lse"
                    else ref_a2av
                )
                hd: dict[str, GrpCollHandle | None] = {}
                sentinel = -77.0
                ce_ref: tuple[list[torch.Tensor], torch.Tensor | None] | None = None

                for sm in (False, True):
                    out_bufs = [_pad_rows(t.clone(), pad_out, sentinel) for t in inits]
                    l_buf = (
                        _pad_rows(init_l.clone(), pad_out, sentinel)
                        if init_l is not None
                        else None
                    )
                    u_in, u_out = _unwrap_single(inputs), _unwrap_single(out_bufs)
                    gx, gl = self._verify_reduce(
                        u_in,
                        rc,
                        ref_ex,
                        out=u_out,
                        ao=sm,
                        op=op,
                        il=il,
                        ol=l_buf,
                        sm=sm,
                        det=True,
                        hd=hd,
                    )
                    if op == "lse":
                        self._assert_match(
                            gx, gl, ref_a2av, bw=False, tol=1e-14, lse_tol=1e-14
                        )
                    if not sm:
                        ce_ref = (
                            [t[:n_out].clone() for t in wrap_to_list(gx)],
                            gl[:n_out].clone() if gl is not None else None,
                        )
                    else:
                        assert ce_ref is not None
                        self._assert_match(gx, gl, ce_ref)
                    if pad_out > 0:
                        for gb in out_bufs:
                            self.assertTrue(torch.all(gb[n_out:] == sentinel).item())
                        if l_buf is not None:
                            self.assertTrue(torch.all(l_buf[n_out:] == sentinel).item())

                if ws >= 2 and rc_idx == 2 and op == "sum" and ng == 1:
                    rev_src = [list(reversed(s)) for s in src_idxs]
                    self._verify_reduce(
                        inputs[0],
                        rc,
                        ref_a2av,
                        out=inits[0].clone(),
                        src=rev_src,
                        det=True,
                    )

    def _run_mixed_comm_dtype_and_rounding_matrix(
        self, mixed_case: SymmReduceRouteCase, coalesced_case: SymmReduceRouteCase
    ) -> None:
        rank = self.rank
        dt_pairs = (
            (_FP32, _BF16, 1),
            (_FP32, _FP16, 2),
            (_BF16, _FP16, 1),
            (_FP16, _BF16, 3),
            (_FP64, _FP32, 1),
            (_FP64, _BF16, 2),
            (_FP64, _FP16, 1),
            (_BF16, _FP32, 2),
            (_BF16, _BF16, 3),
            (_FP16, _FP16, 1),
            (_FP32, _FP32, 2),
        )
        ops: tuple[GroupReduceOp, ...] = ("sum", "avg", "lse")

        for rc in (mixed_case, coalesced_case):
            _, _, _, _, in_tok, out_tok = self._reduce_local_route(rc)
            hd: dict[str, GrpCollHandle | None] = {}
            for p_idx, (dt, c_dt, ng) in enumerate(dt_pairs):
                if rc is coalesced_case and dt == c_dt and dt != _BF16:
                    continue
                is_bw = not (dt == _FP64 and c_dt in (_BF16, _FP16))
                shapes = [(4, 64)] * ng
                inputs = self._seed_group(
                    in_tok, shapes, dt, 200000 + p_idx * 50 + rank * 5
                )
                in_lse = self._seed((in_tok, 4), _FP32, 210000 + p_idx * 50 + rank)

                for op, acc in itertools.product(ops, (True, False)):
                    if rc is coalesced_case and op == "avg":
                        continue
                    inits = (
                        self._seed_group(
                            out_tok, shapes, dt, 220000 + p_idx * 50 + rank * 5
                        )
                        if acc
                        else None
                    )
                    init_l = (
                        self._seed((out_tok, 4), _FP32, 230000 + p_idx * 50 + rank)
                        if (acc and op == "lse")
                        else None
                    )
                    l_arg = in_lse if op == "lse" else None
                    ref = self._exact_ref(
                        inputs,
                        rc,
                        init_outs=inits,
                        il=l_arg,
                        init_lse=init_l,
                        op=op,
                        acc=acc,
                        cd=c_dt,
                    )

                    for sm in (False, True) if dt == c_dt else (False,):
                        o_seq: int | None = None
                        if acc:
                            assert inits is not None
                            o_arg: torch.Tensor | list[
                                torch.Tensor
                            ] | None = _unwrap_single([t.clone() for t in inits])
                            ol_arg = init_l.clone() if init_l is not None else None
                        elif p_idx % 3 == 0:
                            o_arg = _unwrap_single(
                                [
                                    self._full((out_tok, 4, 64), float("nan"), dt)
                                    for _ in range(ng)
                                ]
                            )
                            ol_arg = (
                                self._full((out_tok, 4), float("nan"), _FP32)
                                if op == "lse"
                                else None
                            )
                        else:
                            o_arg, ol_arg = None, None
                            if p_idx % 3 == 1:
                                o_seq = out_tok + 3

                        u_in = _unwrap_single(inputs)
                        r_kw = dict(
                            op=op, acc=acc, cd=c_dt, il=l_arg, det=True, hd=hd, bw=is_bw
                        )
                        gx, gl = self._verify_reduce(
                            u_in,
                            rc,
                            ref,
                            out=o_arg,
                            ao=(p_idx % 2 == 0),
                            ol=ol_arg,
                            sm=sm,
                            seq=o_seq,
                            **r_kw,
                        )
                        if o_seq is not None:
                            self.assertEqual(wrap_to_list(gx)[0].size(0), o_seq)
                            if gl is not None:
                                self.assertEqual(gl.size(0), o_seq)

    def _run_lse_heads_neg_inf_and_unaligned_slices(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        rank = self.rank
        _, out_sp, _, src_idxs, in_tok, out_tok = self._reduce_local_route(mixed_case)
        hd: dict[str, GrpCollHandle | None] = {}
        head_cfgs = (
            (1, 16, _FP32),
            (2, 160, _BF16),
            (3, 16, _FP32),
            (4, 3, _FP32),
            (7, 8, _BF16),
            (64, 8, _BF16),
            (128, 8, _FP16),
        )
        for (h, d, x_dt), lse_dt in itertools.product(head_cfgs, (_FP32, _FP64)):
            x = self._seed((in_tok, h, d), x_dt, 300000 + h * 17 + rank)
            in_l = self._make_unaligned_lse_slice(
                in_tok, h, lse_dt, 310000 + h * 17 + rank
            )
            if in_tok > 0:
                in_l[:, 0] = float("-inf")
                if h > 1:
                    in_l[::2, h - 1] = float("-inf")

            for acc in (False, True):
                init_o = (
                    self._seed((out_tok, h, d), x_dt, 320000 + h * 17 + rank)
                    if acc
                    else None
                )
                init_l = (
                    self._make_unaligned_lse_slice(
                        out_tok, h, lse_dt, 330000 + h * 17 + rank
                    )
                    if acc
                    else None
                )
                if acc and out_tok > 0:
                    assert init_o is not None and init_l is not None
                    init_l[:, 0] = float("-inf")
                    init_o[:, 0, :] = float("inf")

                ref = self._exact_ref(
                    [x],
                    mixed_case,
                    init_outs=[init_o] if init_o is not None else None,
                    il=in_l,
                    init_lse=init_l,
                    acc=acc,
                )
                for sm in (False, True):
                    o_cl = init_o.clone() if init_o is not None else None
                    l_cl = init_l.clone() if init_l is not None else None
                    l_kw = dict(ao=True, acc=acc, il=in_l, ol=l_cl, sm=sm, hd=hd)
                    gx, gl = self._verify_reduce(x, mixed_case, ref, out=o_cl, **l_kw)
                    assert isinstance(gx, torch.Tensor) and gl is not None
                    self.assertFalse(
                        torch.isnan(gx).any().item() or torch.isnan(gl).any().item()
                    )
                    if out_tok > 0:
                        self.assertTrue(torch.all(gl[:, 0] == float("-inf")).item())
                        cur = 0
                        for sz, srcs in zip(out_sp, src_idxs):
                            if sz > 0:
                                exp_v = float("inf") if (acc and not srcs) else 0.0
                                self.assertTrue(
                                    torch.all(gx[cur : cur + sz, 0, :] == exp_v).item()
                                )
                            cur += sz

        uf_hd: dict[str, GrpCollHandle | None] = {}
        uf_rc = self._self_reduce_route([4])
        ones, twos = self._full((4, 2, 16), 1.0, _FP32), self._full(
            (4, 2, 16), 2.0, _FP32
        )
        infs = self._full((4, 2, 16), float("inf"), _FP32)
        infs[:, 1, :] = float("-inf")
        z_lse, sm_lse = self._zeros((4, 2), _FP64), self._full((4, 2), -200.0, _FP64)
        exp_lse = torch.log1p(torch.exp(sm_lse))

        for inp_t, out_t, in_l, out_l, exp_t in (
            (ones, infs, z_lse, sm_lse, ones),
            (infs, twos, sm_lse, z_lse, twos),
        ):
            got_uf, _ = self._verify_reduce(
                inp_t,
                uf_rc,
                ([exp_t], exp_lse),
                out=out_t.clone(),
                il=in_l,
                ol=out_l.clone(),
                hd=uf_hd,
            )
            assert isinstance(got_uf, torch.Tensor)
            self.assertFalse(torch.isnan(got_uf).any().item())

    def _run_paired_cast_reduce_and_shared_buffer_interleaving(
        self, cast_case: SymmCastRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        c_in, c_out, c_dst, c_src, n_in, n_out = self._cast_local_route(cast_case)
        t_tbls = (
            cast_case.output_split_sizes_per_rank,
            cast_case.input_split_sizes_per_rank,
            cast_case.src_index_per_rank,
            cast_case.dst_indices_per_rank,
        )
        trans_rc = SymmReduceRouteCase(f"{cast_case.name}_trans", ws, *t_tbls)

        sa2_tok = n_in * 2
        x_q = self._seed((sa2_tok, 4, 64), _BF16, 400000 + rank)
        sh_hd: dict[str, GrpCollHandle | None] = {}
        wc = self._call_cast(x_q, cast_case, ao=True, zc=True, align=2, hd=sh_hd)
        assert isinstance(wc, GrpCollSymmCastResult)
        recv_x = wc.wait_post_process()
        cached_h = sh_hd["group_reduce"]
        assert isinstance(cached_h, GrpCollSymmHandle)
        self.assertIs(sh_hd["group_cast"], cached_h)
        grad_rem = recv_x * 0.5
        wc.release()

        sa2_out = [[s * 2 for s in sp] for sp in cast_case.output_split_sizes_per_rank]
        sa2_in = [[s * 2 for s in sp] for sp in cast_case.input_split_sizes_per_rank]
        sa2_rc = SymmReduceRouteCase(
            f"{cast_case.name}_sa2",
            ws,
            sa2_out,
            sa2_in,
            cast_case.src_index_per_rank,
            cast_case.dst_indices_per_rank,
        )
        init_dq = self._seed((sa2_tok, 4, 64), _FP32, 405000 + rank)
        ref_dq = self._exact_ref([grad_rem], sa2_rc, init_outs=[init_dq], cd=_BF16)
        p_isp, p_dst = list(c_out) + [0, 0], list(c_src) + [ws, ws]
        self._verify_reduce(
            grad_rem,
            None,
            ref_dq,
            out=init_dq.clone(),
            in_sp=p_isp,
            out_sp=c_in,
            dst=p_dst,
            src=c_dst,
            ao=True,
            cd=_BF16,
            align=2,
            det=True,
            hd=sh_hd,
        )
        self.assertIs(sh_hd["group_reduce"], cached_h)

        gr_def = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        self.assertEqual((gr_def.buf_idx, gr_def.num_slots), (1, 4))
        self.assertGreaterEqual(gr_def.epoch, 1)

        def_s, side_s = torch.cuda.default_stream(self.device), torch.cuda.Stream(
            device=self.device
        )
        il_hd: dict[str, GrpCollHandle | None] = {}
        gc_def = GrpCollBufferName.GroupCastDefault
        for step in range(6):
            xk = self._seed((n_in, 4, 32), _FP32, 410000 + step * 31 + rank)
            xv = self._seed((n_in, 4, 32), _FP32, 420000 + step * 31 + rank)
            wc2 = self._call_cast(
                [xk, xv],
                cast_case,
                ao=True,
                zc=True,
                sm=(step % 2 == 1),
                buf=gc_def,
                hd=il_hd,
            )
            assert isinstance(wc2, GrpCollSymmCastResult)
            rk, rv = wc2.wait_post_process()
            if step % 2 == 0:
                dks, dvs = (rk * 1.25).contiguous(), (rv * 0.75).contiguous()
                wc2.release(stream=def_s)
            else:
                side_s.wait_stream(def_s)
                with torch.cuda.stream(side_s):
                    dks, dvs = (rk * 1.25).contiguous(), (rv * 0.75).contiguous()
                    wc2.release(stream=side_s)
                def_s.wait_stream(side_s)
            self.assertEqual(dks.size(0), n_out)
            idk = self._seed((n_in, 4, 32), _FP32, 430000 + step * 31 + rank)
            idv = self._seed((n_in, 4, 32), _FP32, 440000 + step * 31 + rank)
            c_dt = _BF16 if step % 2 == 1 else _FP32
            ref_kv = self._exact_ref(
                [dks, dvs], trans_rc, init_outs=[idk, idv], cd=c_dt
            )
            self._verify_reduce(
                [dks, dvs],
                trans_rc,
                ref_kv,
                out=[idk.clone(), idv.clone()],
                ao=True,
                cd=c_dt,
                det=True,
                buf=gc_def,
                hd=il_hd,
            )

    def _run_barrier_watchdog_and_sync_debug(
        self, empty_case: SymmReduceRouteCase, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        for rc in (mixed_case, empty_case):
            _, _, _, _, in_tok, _ = self._reduce_local_route(rc)
            x = self._seed((in_tok, 2, 64), _FP32, 500000 + rank)
            hd: dict[str, GrpCollHandle | None] = {}
            for sm, c_dt in ((False, _FP32), (True, _FP32), (False, _BF16)):
                ref = self._exact_ref([x], rc, acc=False, cd=c_dt)
                tol = 2e-2 if c_dt == _BF16 else 1e-4
                for det in (True, False):
                    gx = self._run_with_kernel_barrier(
                        lambda kb: self._run_reduce(
                            x, rc, acc=False, cd=c_dt, sm=sm, kb=kb, det=det, hd=hd
                        )
                    )
                    self._assert_match(gx, None, ref, bw=det, tol=tol)

        in_sp, out_sp, dst_idx, src_idxs, in_tok, out_tok = self._reduce_local_route(
            mixed_case
        )
        seeds = (510000 + rank, 515000 + rank, 520000 + rank, 525000 + rank)
        x, lse, init_o, init_l, ref_fp32 = self._seed_lse_case(
            mixed_case, in_tok, out_tok, seeds, _FP32
        )
        ref_bf16 = self._exact_ref(
            [x], mixed_case, init_outs=[init_o], il=lse, init_lse=init_l, cd=_BF16
        )
        hd = {}

        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for step in range(6):
                bf = step % 2 == 1
                self._verify_reduce(
                    x,
                    mixed_case,
                    ref_bf16 if bf else ref_fp32,
                    out=init_o.clone(),
                    ao=True,
                    cd=_BF16 if bf else _FP32,
                    il=lse,
                    ol=init_l.clone(),
                    hd=hd,
                )

        sd_o, sd_l = [init_o.clone() for _ in range(6)], [
            init_l.clone() for _ in range(6)
        ]
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(6):
                cd = _BF16 if step % 2 == 1 else _FP32
                self._run_reduce(
                    x,
                    mixed_case,
                    out=sd_o[step],
                    ao=True,
                    cd=cd,
                    il=lse,
                    ol=sd_l[step],
                    sm=(step == 2),
                    hd=hd,
                )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        for step in range(6):
            self._assert_match(
                sd_o[step], sd_l[step], ref_bf16 if step % 2 == 1 else ref_fp32
            )

        nb_o, nb_l = [init_o.clone() for _ in range(4)], [
            init_l.clone() for _ in range(4)
        ]
        for warm_sm in (False, True):
            self._run_reduce(
                x,
                mixed_case,
                out=init_o.clone(),
                il=lse,
                ol=init_l.clone(),
                sm=warm_sm,
                hd=hd,
            )
        dist.barrier(self.process_group, device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()

        cs = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        torch.cuda._sleep(80_000_000)
        ev.record(cs)
        nb_w = [
            self._call_reduce(
                x,
                mixed_case,
                out=nb_o[s],
                ao=True,
                il=lse,
                ol=nb_l[s],
                sm=(s % 2 == 1),
                hd=hd,
            )
            for s in range(4)
        ]
        self.assertFalse(ev.query())
        for w in nb_w:
            w.wait_post_process()
        torch.cuda.synchronize()
        for s in range(4):
            self._assert_match(nb_o[s], nb_l[s], ref_fp32)

        if ws == 1:
            gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupReduceDefault
            )
            tb = in_tok and int(x[0].numel() * x.element_size()) or 512
            p_args = ([in_sp], [out_sp], [dst_idx], [src_idxs], [tb], [tb], [tb])
            raw_plan = gr_buf.native_buffer.prepare_plan(
                symm.compile_group_reduce_plan(0, 1, *p_args, 4, 4, False)
            )
            p_o, p_l = [init_o.clone() for _ in range(4)], [
                init_l.clone() for _ in range(4)
            ]
            pev = torch.cuda.Event()
            torch.cuda._sleep(80_000_000)
            pev.record(cs)
            r_kw: dict[str, Any] = dict(
                reduce_op="lse",
                acc_reduce=True,
                comm_dtype=_FP32,
                input_lse=lse,
                async_op=True,
                force_sm_send=True,
            )
            d_evs = [
                gr_buf.native_buffer.group_reduce(
                    inputs=[x],
                    plan=raw_plan,
                    outputs=[p_o[s]],
                    output_lse=p_l[s],
                    **r_kw,
                )[2]
                for s in range(4)
            ]
            self.assertFalse(pev.query())
            for de in d_evs:
                de.wait(int(cs.cuda_stream))
                de.release()
            torch.cuda.synchronize()
            for s in range(4):
                self._assert_match(p_o[s], p_l[s], ref_fp32)

    def _run_ws1_pure_self_1000_iter_bitwise(self) -> None:
        if self.world_size != 1:
            return
        hd: dict[str, GrpCollHandle | None] = {}
        rc = self._self_reduce_route([3, 2])
        gen = torch.Generator(device=self.device).manual_seed(610000)
        xs = (
            torch.randn(
                (1000, 5, 4, 32), dtype=_FP32, device=self.device, generator=gen
            )
            * 0.25
        )
        lses = (
            torch.randn((1000, 5, 4), dtype=_FP32, device=self.device, generator=gen)
            * 0.5
            - 2.0
        )
        specs: tuple[tuple[GroupReduceOp, float], ...] = (
            ("sum", 0.125),
            ("avg", 0.5),
            ("lse", 0.25),
        )

        for op, init_v in specs:
            got_x = self._full((5, 4, 32), init_v, _FP32)
            ref_x = got_x.clone()
            got_l = self._full((5, 4), -3.0, _FP32) if op == "lse" else None
            ref_l = got_l.clone() if got_l is not None else None
            for it in range(1000):
                xi = xs[it]
                if op == "sum":
                    ref_x = ref_x + xi
                elif op == "avg":
                    ref_x = (ref_x + xi) / 2.0
                else:
                    assert ref_l is not None
                    outs, ref_l = _lse_combine_step(
                        [ref_x], ref_l, [xi], lses[it], _FP32
                    )
                    ref_x = outs[0]
                li = lses[it] if op == "lse" else None
                self._run_reduce(
                    xi,
                    rc,
                    out=got_x,
                    ao=(it % 2 == 1),
                    op=op,
                    il=li,
                    ol=got_l,
                    sm=(it % 3 == 2),
                    hd=hd,
                )
            self._assert_match(got_x, got_l, ([ref_x], ref_l))

    def _run_delayed_peer_phase_d_staggered_cross_stream(
        self, mixed_case: SymmReduceRouteCase, asym_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        if ws < 2:
            return
        qo_name = GrpCollBufferName.GroupReduceQO
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(self.process_group, qo_name)
        self.assertEqual(qo_buf.num_slots, 4)

        prepared = []
        for c_idx, (rc, n_ep) in enumerate(((asym_case, 8), (mixed_case, 16))):
            _, _, _, _, in_tok, out_tok = self._reduce_local_route(rc)
            hd: dict[str, GrpCollHandle | None] = {}
            s_off = c_idx * 10000
            ep_data = []
            for ep in range(n_ep):
                c_dt = _BF16 if ep % 3 == 1 else _FP32
                sb = s_off + ep * 53 + rank
                seeds = (700000 + sb, 710000 + sb, 720000 + sb, 730000 + sb)
                xe, le, oe, ole, ref = self._seed_lse_case(
                    rc, in_tok, out_tok, seeds, c_dt
                )
                ep_data.append((xe, le, oe, ole, c_dt, ref))
            x0, l0, o0, ol0, _, _ = ep_data[0]
            for w_cd in (_FP32, _BF16):
                self._run_reduce(
                    x0,
                    rc,
                    out=o0.clone(),
                    cd=w_cd,
                    il=l0,
                    ol=ol0.clone(),
                    buf=qo_name,
                    hd=hd,
                )
            prepared.append((rc, n_ep, hd, ep_data))

        dist.barrier(self.process_group, device_ids=[torch.cuda.current_device()])
        pending = []
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for rc, n_ep, hd, ep_data in prepared:
                for ep, (xe, le, oe, ole, c_dt, ref) in enumerate(ep_data):
                    if (
                        rc is asym_case
                        and ep >= n_ep - qo_buf.num_slots
                        and rank == ws - 1
                    ):
                        torch.cuda._sleep(15_000_000)
                    elif rank == (ep % ws) and ep % 2 == 0:
                        torch.cuda._sleep(5_000_000)
                    ob, olb = oe.clone(), ole.clone()
                    w = self._call_reduce(
                        xe,
                        rc,
                        out=ob,
                        ao=True,
                        cd=c_dt,
                        il=le,
                        ol=olb,
                        sm=(ep % 3 == 2),
                        buf=qo_name,
                        hd=hd,
                    )
                    pending.append((w, ob, olb, ref))
        for w, ob, olb, ref in pending:
            w.wait_post_process()
            self._assert_match(ob, olb, ref)

    def _run_negative_contracts_and_epoch_invariants(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws, rank, dev = self.world_size, self.rank, self.device
        in_sp, out_sp, dst_idx, _, in_tok, out_tok = self._reduce_local_route(
            mixed_case
        )
        x = self._seed((in_tok, 4, 32), _FP32, 800000 + rank)
        out = self._seed((out_tok, 4, 32), _FP32, 805000 + rank)
        hd: dict[str, GrpCollHandle | None] = {}
        self._run_reduce(x, mixed_case, out=out.clone(), hd=hd)

        xn = self._seed((in_tok, 4, 16), _FP32, 806000 + rank)
        zl, bad_comm = self._zeros((in_tok, 4), _FP32), self._zeros(
            (in_tok, 1, 4), _FP32
        )
        for rgx, fn in (
            (
                "identical shape",
                lambda: self._call_reduce([x, xn], mixed_case, acc=False, il=zl, hd=hd),
            ),
            (
                "identical.*dtype",
                lambda: self._call_reduce(
                    [x, xn.to(_BF16)], mixed_case, acc=False, hd=hd
                ),
            ),
            (
                "trailing shape",
                lambda: self._call_reduce(
                    [x, xn], mixed_case, out=[out.clone(), out.clone()], hd=hd
                ),
            ),
            (
                "acc_reduce=True",
                lambda: self._call_reduce(x, mixed_case, out=None, hd=hd),
            ),
            (
                "output_lse",
                lambda: self._call_reduce(x, mixed_case, out=out.clone(), il=zl, hd=hd),
            ),
            (
                "divisible by 16",
                lambda: self._call_reduce(
                    bad_comm, mixed_case, acc=False, cd=_BF16, hd=hd
                ),
            ),
        ):
            self._expect_err(RuntimeError, rgx, fn)

        self._assert_cuda_graph_rejected(
            lambda: self._call_reduce(x, mixed_case, out=out.clone(), ao=True, hd=hd)
        )

        t_in, t_out = torch.tensor(in_sp, device=dev), torch.tensor(out_sp, device=dev)
        t_dst, t_src = torch.tensor(dst_idx, device=dev), self._zeros(
            (len(out_sp), ws), torch.int64
        )
        self._expect_err(
            NotImplementedError,
            None,
            lambda: group_reduce(
                x, out.clone(), t_in, t_out, t_dst, t_src, self.process_group
            ),
        )
        self._expect_err(
            NotImplementedError,
            None,
            lambda: self._call_reduce(
                x,
                mixed_case,
                out=out.clone(),
                t2r_idx=self._zeros((out_tok, ws), torch.int64),
            ),
        )

        qo_name = GrpCollBufferName.GroupCastQO
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(self.process_group, qo_name)
        qo_slots = qo_buf.num_slots
        self.assertEqual((qo_slots, qo_buf.epoch), (4, 0))

        sx = self._seed((4, 2, 64), _FP32, 810000 + rank)
        s_cast_rc, s_red_rc = self._self_cast_route([4]), self._self_reduce_route([4])
        s_hd: dict[str, GrpCollHandle | None] = {}
        held_zc = self._call_cast(sx, s_cast_rc, zc=True, buf=qo_name, hd=s_hd)
        assert isinstance(held_zc, GrpCollSymmCastResult)
        held_zc.wait_post_process()
        self.assertEqual((held_zc.slot_idx, qo_buf.epoch), (0, 1))

        for ep in range(2, qo_slots + 1):
            self._run_reduce(sx, s_red_rc, acc=False, buf=qo_name, hd=s_hd)
            self.assertEqual(qo_buf.epoch, ep)

        self._expect_err(
            RuntimeError,
            "unreleased zero-copy",
            lambda: self._call_reduce(sx, s_red_rc, acc=False, buf=qo_name, hd=s_hd),
        )
        self.assertEqual(qo_buf.epoch, qo_slots)

        held_zc.release()
        got_ep4 = self._run_reduce(sx, s_red_rc, acc=False, buf=qo_name, hd=s_hd)
        self.assertEqual(qo_buf.epoch, qo_slots + 1)
        self.assertTrue(torch.equal(got_ep4, sx))

        if torch.cuda.device_count() >= 2:
            f_dev = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            w_cr = self._call_reduce(
                sx, s_red_rc, ao=True, acc=False, buf=qo_name, hd=s_hd
            )
            with torch.cuda.device(f_dev):
                got_cr = w_cr.wait_post_process()
                f_ev = torch.cuda.Event()
                f_ev.record(torch.cuda.current_stream(f_dev))
            torch.cuda.default_stream(dev).wait_event(f_ev)
            self.assertTrue(torch.equal(got_cr, sx))

        self._expect_err(
            ValueError,
            "Cached GrpCollSymmHandle",
            lambda: self._call_reduce(
                sx, self._self_reduce_route([2, 2]), acc=False, hd=s_hd
            ),
        )
        ch = s_hd["group_reduce"]
        assert isinstance(ch, GrpCollSymmHandle)
        ch.dst_indices_per_rank[rank][0].clear()
        self.assertFalse(
            ch.matches_local_reduce_route(rank, ws, 4, [4], [4], [rank], [[rank]])
        )
        for fn in (
            lambda: ch.dst_indices_per_rank[rank].pop(),
            lambda: ch.dst_indices_per_rank.clear(),
        ):
            fn()
            self._expect_err(
                ValueError,
                "Cached GrpCollSymmHandle",
                lambda: self._call_reduce(sx, s_red_rc, acc=False, hd=s_hd),
            )

        fail_hd: dict[str, GrpCollHandle | None] = {}
        self._expect_err(
            RuntimeError,
            "divisible by 16",
            lambda: self._call_reduce(
                self._zeros((4, 1, 3), _BF16), s_red_rc, acc=False, hd=fail_hd
            ),
        )
        self.assertEqual(fail_hd, {})

        buf_a = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        ).native_buffer
        buf_b = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, qo_name
        ).native_buffer
        pr1 = buf_a.prepare_plan(self._compile_self_plan(True))
        pc1 = buf_a.prepare_plan(self._compile_self_plan(False))
        epa, epb = buf_a.epoch, buf_b.epoch

        for pat, fn in (
            (
                "SymmBuffer instance",
                lambda: buf_b.group_reduce(inputs=[sx], plan=pr1, acc_reduce=False),
            ),
            (
                "TransferPlanKind::kReduce",
                lambda: buf_a.group_reduce(inputs=[sx], plan=pc1, acc_reduce=False),
            ),
            (
                "SymmBuffer instance",
                lambda: buf_b.group_cast(inputs=[sx], plan=pc1, force_sm_send=True),
            ),
            (
                "TransferPlanKind::kCast",
                lambda: buf_a.group_cast(inputs=[sx], plan=pr1, force_sm_send=True),
            ),
        ):
            self._expect_err(RuntimeError, pat, fn)
        self.assertEqual((buf_a.epoch, buf_b.epoch), (epa, epb))

    def _run_deferred_epilogue_and_determinism(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        _, out_sp, _, src_idxs, in_tok, out_tok = self._reduce_local_route(mixed_case)

        x_f32 = self._seed((in_tok, 3, 24), _FP32, 910000 + rank)
        init_f32 = self._seed((out_tok, 3, 24), _FP32, 915000 + rank)
        ref_det = self._exact_ref([x_f32], mixed_case, init_outs=[init_f32], cd=_FP32)
        det_hd: dict[str, GrpCollHandle | None] = {}

        for ao in (False, True):
            out_nd = init_f32.clone()
            self._verify_reduce(
                x_f32,
                mixed_case,
                ref_det,
                out=out_nd,
                ao=ao,
                det=False,
                hd=det_hd,
                bw=False,
                tol=1e-5,
            )
            cur = 0
            for sz, srcs in zip(out_sp, src_idxs):
                if sz > 0 and not srcs:
                    self.assertTrue(
                        torch.equal(out_nd[cur : cur + sz], init_f32[cur : cur + sz])
                    )
                cur += sz
            da, db = init_f32.clone(), init_f32.clone()
            for ob in (da, db):
                self._run_reduce(x_f32, mixed_case, out=ob, ao=ao, det=True, hd=det_hd)
            self.assertTrue(torch.equal(da, db))
            self._assert_match(da, None, ref_det)

        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            self._verify_reduce(
                x_f32,
                mixed_case,
                ref_det,
                out=init_f32.clone(),
                ao=True,
                det=False,
                hd=det_hd,
            )
        finally:
            torch.use_deterministic_algorithms(prev_det)

        with switch_env("MAGI_ATTENTION_DETERMINISTIC_MODE", "1"):
            self._verify_reduce(
                x_f32,
                mixed_case,
                ref_det,
                out=init_f32.clone(),
                ao=True,
                det=False,
                hd=det_hd,
            )

        prod_s, cons_s, def_s = (
            torch.cuda.Stream(device=self.device),
            torch.cuda.Stream(device=self.device),
            torch.cuda.default_stream(self.device),
        )
        ops: tuple[GroupReduceOp, ...] = ("sum", "avg", "lse")
        gc_def = GrpCollBufferName.GroupCastDefault
        for depth in (1, 2, 5):
            s_xs = [
                self._seed(
                    (in_tok, 4, 32), _FP32, 920000 + depth * 100 + st * 17 + rank
                )
                for st in range(depth)
            ]
            s_ls = [
                self._seed((in_tok, 4), _FP32, 925000 + depth * 100 + st * 17 + rank)
                for st in range(depth)
            ]
            for op, acc in itertools.product(ops, (False, True)):
                c_dt = _BF16 if (op != "avg" and depth == 2) else _FP32
                p_hd: dict[str, GrpCollHandle | None] = {}
                works: list[WorkWithPostProcessFn] = []
                refs: list[tuple[list[torch.Tensor], torch.Tensor | None]] = []
                o_args: list[torch.Tensor | None] = []
                l_args: list[torch.Tensor | None] = []
                for st in range(depth):
                    io = (
                        self._seed((out_tok, 4, 32), _FP32, 930000 + st * 19 + rank)
                        if acc
                        else None
                    )
                    il = (
                        self._seed((out_tok, 4), _FP32, 935000 + st * 19 + rank)
                        if (acc and op == "lse")
                        else None
                    )
                    li = s_ls[st] if op == "lse" else None
                    refs.append(
                        self._exact_ref(
                            [s_xs[st]],
                            mixed_case,
                            init_outs=[io] if io is not None else None,
                            il=li,
                            init_lse=il,
                            op=op,
                            acc=acc,
                            cd=c_dt,
                        )
                    )
                    o_args.append(io.clone() if io is not None else None)
                    l_args.append(il.clone() if il is not None else None)

                prod_s.wait_stream(def_s)
                cons_s.wait_stream(def_s)
                p_kw = dict(
                    ao=True, op=op, acc=acc, cd=c_dt, det=True, buf=gc_def, hd=p_hd
                )
                with torch.cuda.stream(prod_s):
                    for st in range(depth):
                        s_xs[st].record_stream(prod_s)
                        li = s_ls[st] if op == "lse" else None
                        if li is not None:
                            li.record_stream(prod_s)
                        ost, lst = o_args[st], l_args[st]
                        if ost is not None:
                            ost.record_stream(prod_s)
                        if lst is not None:
                            lst.record_stream(prod_s)
                        w = self._call_reduce(
                            s_xs[st], mixed_case, out=ost, il=li, ol=lst, **p_kw
                        )
                        works.append(w)
                wait_s = prod_s if depth == 1 else cons_s
                got_res = []
                with torch.cuda.stream(wait_s):
                    for w_st in works:
                        res = w_st.wait_post_process()
                        got_res.append(res if op == "lse" else (res, None))
                def_s.wait_stream(prod_s)
                def_s.wait_stream(cons_s)
                for st, (gx, gl) in enumerate(got_res):
                    self._assert_match(gx, gl, refs[st])

        sh_hd: dict[str, GrpCollHandle | None] = {}
        sh_init = self._seed((out_tok, 4, 32), _BF16, 940000 + rank)
        sh_got, sh_ref = sh_init.clone(), sh_init.clone()
        sh_works = []
        for st in range(5):
            xb = self._seed((in_tok, 4, 32), _BF16, 941000 + st * 29 + rank)
            sh_ref = self._exact_ref([xb], mixed_case, init_outs=[sh_ref], cd=_BF16)[0][
                0
            ]
            sh_works.append(
                self._call_reduce(
                    xb, mixed_case, out=sh_got, ao=True, det=True, buf=gc_def, hd=sh_hd
                )
            )
        for w_sh in sh_works:
            w_sh.wait_post_process()
        self._assert_match(sh_got, None, ([sh_ref], None))

        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        x1 = self._full((2, 4, 32), 1.0, _FP32)
        p2 = gr_buf.native_buffer.prepare_plan(self._compile_self_plan(True, 2, 512))
        self._expect_err(
            TypeError,
            "defer_epilogue",
            lambda: gr_buf.native_buffer.group_reduce(  # type: ignore[call-arg]
                inputs=[x1],
                plan=p2,
                acc_reduce=False,
                async_op=False,
                defer_epilogue=True,
            ),
        )

        if ws >= 2:
            p_src = (rank - 1 + ws) % ws
            t_rc = self._make_ring_reduce_route("tail_pair", 4321)
            t_pat = self._make_periodic_pattern(
                (4321, 3, 24), 23.0, 11.0, 0.0625, _FP32
            )
            t_in, t_init = (t_pat * float(rank + 1)).contiguous(), (
                t_pat * 0.25
            ).contiguous()
            t_exp = t_init + t_pat * float(p_src + 1)
            t_hd: dict[str, GrpCollHandle | None] = {}
            for ao, dm in itertools.product((False, True), repeat=2):
                t_out = t_init.clone()
                self._run_reduce(t_in, t_rc, out=t_out, ao=ao, det=dm, hd=t_hd)
                self.assertTrue(torch.equal(t_out, t_exp))

            b_rc = self._make_ring_reduce_route("bulk_pair", 5123)
            b_pat = self._make_periodic_pattern(
                (5123, 16, 64), 29.0, 14.0, 0.0625, _BF16
            )
            b_in, b_exp = (b_pat * float(rank + 1)).contiguous(), (
                b_pat * float(p_src + 1)
            ).contiguous()
            b_hd: dict[str, GrpCollHandle | None] = {}
            for ao, sm in itertools.product((False, True), repeat=2):
                self.assertTrue(
                    torch.equal(
                        self._run_reduce(b_in, b_rc, ao=ao, acc=False, sm=sm, hd=b_hd),
                        b_exp,
                    )
                )

            a_tok = 4355
            a_pat = self._make_periodic_pattern(
                (a_tok, 16, 64), 17.0, 8.0, 0.03125, _BF16
            )
            peers = [p for p in range(ws) if p != rank]
            a_in = torch.cat(
                [(a_pat * float((rank + 1) * (d + 1))).contiguous() for d in peers],
                dim=0,
            )
            a_init = (a_pat * 0.5).contiguous()
            acc_f = a_init.float()
            for s in peers:
                acc_f = acc_f + (a_pat * float((s + 1) * (rank + 1))).float()
            a_exp = acc_f.to(_BF16)
            a_hd: dict[str, GrpCollHandle | None] = {}
            for ao in (False, True):
                a_out = a_init.clone()
                self._run_reduce(
                    a_in,
                    out=a_out,
                    in_sp=[a_tok] * (ws - 1),
                    out_sp=[a_tok],
                    dst=peers,
                    src=[peers],
                    ao=ao,
                    det=True,
                    hd=a_hd,
                )
                self.assertTrue(torch.equal(a_out, a_exp))

    def _run_sync_fast_path_stream_switching_and_utmastg_readback(
        self, mixed_case: SymmReduceRouteCase, asym_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        s1, s2, def_s = (
            torch.cuda.Stream(device=self.device),
            torch.cuda.Stream(device=self.device),
            torch.cuda.default_stream(self.device),
        )
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for rc in (mixed_case, asym_case):
                _, _, _, _, in_tok, out_tok = self._reduce_local_route(rc)
                hd: dict[str, GrpCollHandle | None] = {}
                prep = []
                for ep in range(12):
                    c_dt = _BF16 if ep % 2 == 1 else _FP32
                    sb = ep * 41 + rank
                    seeds = (960000 + sb, 961000 + sb, 962000 + sb, 963000 + sb)
                    xe, le, oe, ole, ref = self._seed_lse_case(
                        rc, in_tok, out_tok, seeds, c_dt
                    )
                    prep.append((xe, le, oe, ole, c_dt, ref))

                for ep, (xe, le, oe, ole, c_dt, ref) in enumerate(prep):
                    m = ep % 4
                    ls = s1 if m in (0, 1) else (s2 if m == 2 else def_s)
                    ws_s = s1 if m == 0 else (s2 if m == 1 else def_s)
                    ao = m in (1, 2)
                    if ls is not def_s:
                        ls.wait_stream(def_s)
                    with torch.cuda.stream(ls):
                        ob, lb = oe.clone(), ole.clone()
                        w = self._call_reduce(
                            xe,
                            rc,
                            out=ob,
                            ao=ao,
                            cd=c_dt,
                            il=le,
                            ol=lb,
                            hd=hd,
                        )
                    if ws_s is not ls and ws_s is not def_s:
                        ws_s.wait_stream(ls)
                    with torch.cuda.stream(ws_s):
                        w.wait_post_process()
                        r_o, r_l = ob.clone(), lb.clone()
                    if ws_s is not def_s:
                        def_s.wait_stream(ws_s)
                    self._assert_match(r_o, r_l, ref)

        w_tok = 1024
        peers = [p for p in range(ws) if p != rank] if ws > 1 else [0]
        b_vec = self._make_periodic_pattern((w_tok, 8, 64), 19.0, 9.0, 0.0625, _FP32)
        w_in = torch.cat(
            [(b_vec * float((rank + 1) * (d + 1))).contiguous() for d in peers], dim=0
        )
        w_exp1 = torch.zeros_like(b_vec)
        for s in peers:
            w_exp1 = w_exp1 + b_vec * float((s + 1) * (rank + 1))

        w_hd: dict[str, GrpCollHandle | None] = {}
        run_out = (b_vec * 0.5).contiguous()
        snaps: list[torch.Tensor] = []
        s1.wait_stream(def_s)
        with torch.cuda.stream(s1):
            w_in.record_stream(s1)
            run_out.record_stream(s1)
            for wi in range(16):
                self._run_reduce(
                    w_in,
                    out=run_out,
                    in_sp=[w_tok] * len(peers),
                    out_sp=[w_tok],
                    dst=list(peers),
                    src=[list(peers)],
                    det=(wi % 2 == 1),
                    hd=w_hd,
                )
                snaps.append((run_out * 1.0 + 0.0).clone())
        def_s.wait_stream(s1)
        torch.cuda.synchronize(self.device)
        exp_acc = b_vec * 0.5
        for wi, snap in enumerate(snaps):
            exp_acc = exp_acc + w_exp1
            torch.testing.assert_close(
                snap, exp_acc, atol=1e-4, rtol=1e-5, msg=f"wave_{wi}"
            )

        if ws >= 2:
            tgt_bytes = max(36, 18 * max(1, ws - 1)) * 1024 * 1024
            l_tok = tgt_bytes // (max(1, ws - 1) * 16 * 64 * 2) + 17
            l_pat = self._make_periodic_pattern(
                (l_tok, 16, 64), 13.0, 6.0, 0.0625, _BF16
            )
            r_peers = [p for p in range(ws) if p != rank]
            l_in = torch.cat(
                [(l_pat * float(rank + 1 + p)).contiguous() for p in r_peers], dim=0
            )
            l_ef = self._zeros((l_tok, 16, 64), _FP32)
            for s in r_peers:
                l_ef = l_ef + (l_pat * float(s + 1 + rank)).float()
            l_exp = l_ef.to(_BF16)
            l_hd: dict[str, GrpCollHandle | None] = {}
            for _ in range(4):
                got_l = self._run_reduce(
                    l_in,
                    in_sp=[l_tok] * len(r_peers),
                    out_sp=[l_tok],
                    dst=r_peers,
                    src=[r_peers],
                    acc=False,
                    det=True,
                    hd=l_hd,
                )
                self.assertTrue(torch.equal(got_l, l_exp))

    def _run_multimem_single_hop_and_deterministic_toggle_matrix(
        self, mixed_case: SymmReduceRouteCase, asym_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        cc_major, _ = torch.cuda.get_device_capability(self.device)
        if ws == 1:
            self.assertFalse(gr_buf.context.supports_multimem)
        elif cc_major >= 9:
            self.assertTrue(gr_buf.context.supports_multimem)

        routes: list[SymmReduceRouteCase] = [mixed_case, asym_case]
        if ws >= 2:
            routes.append(
                self._make_all_fanin_reduce_route("mm_sym_fanin_unaligned", 37)
            )
        if ws >= 3:
            routes.append(
                self._make_skew_rank0_reduce_route("mm_skew_remote_only_to_rank0", 53)
            )

        dt_cfgs = (
            (_BF16, _BF16, 2, 2e-2),
            (_FP16, _FP16, 1, 1e-2),
            (_FP32, _FP32, 3, 1e-4),
            (_FP64, _FP64, 1, 1e-11),
            (_FP32, _BF16, 2, 2e-2),
            (_BF16, _FP32, 1, 2e-2),
        )
        modes = (
            (False, False),
            (True, False),
            (True, True),
        )

        for rc in routes:
            _, _, _, _, in_tok, out_tok = self._reduce_local_route(rc)
            hd: dict[str, GrpCollHandle | None] = {}
            for (c_idx, (dt, c_dt, ng, tol)), acc in itertools.product(
                enumerate(dt_cfgs), (False, True)
            ):
                shapes = [(1, 8) if c_idx % 2 == 0 else (4, 36)] * ng
                inputs = self._seed_group(
                    in_tok, shapes, dt, 970000 + c_idx * 97 + rank * 7
                )
                inits = (
                    self._seed_group(
                        out_tok, shapes, dt, 975000 + c_idx * 97 + rank * 7
                    )
                    if acc
                    else None
                )
                ref = self._exact_ref(inputs, rc, init_outs=inits, acc=acc, cd=c_dt)
                u_in = _unwrap_single(inputs)
                mm_kw = dict(acc=acc, cd=c_dt, det=False, hd=hd, bw=False, tol=tol)
                for ao, sm in modes:
                    o_arg = (
                        _unwrap_single([t.clone() for t in inits])
                        if inits is not None
                        else None
                    )
                    self._verify_reduce(u_in, rc, ref, out=o_arg, ao=ao, sm=sm, **mm_kw)

        if ws >= 2:
            tog_rc = self._make_all_fanin_reduce_route("mm_toggle_shared_acc", 64)
            tog_hd: dict[str, GrpCollHandle | None] = {}
            sh_acc = self._seed((64, 8, 32), _FP32, 980000 + rank)
            ref_acc = sh_acc.clone()
            works = []
            for ep in range(10):
                xe = self._seed((64 * ws, 8, 32), _FP32, 981000 + ep * 31 + rank)
                ref_acc = self._exact_ref([xe], tog_rc, init_outs=[ref_acc], cd=_FP32)[
                    0
                ][0]
                ao = ep % 3 != 2
                works.append(
                    self._call_reduce(
                        xe,
                        tog_rc,
                        out=sh_acc,
                        ao=ao,
                        det=(ep % 3 == 1),
                        hd=tog_hd,
                    )
                )
            for w in works:
                w.wait_post_process()
            self._assert_match(sh_acc, None, ([ref_acc], None), bw=False, tol=1e-4)

        if ws >= 3:
            b_tok = 4608
            pat = self._make_periodic_pattern(
                (b_tok, 16, 128), 19.0, 9.0, 0.03125, _BF16
            )
            sk_rc = self._make_skew_rank0_reduce_route("mm_bulk_skew", b_tok)
            sk_in = pat[:0] if rank == 0 else (pat * float(rank)).contiguous()
            sk_init = (pat * 0.5).contiguous() if rank == 0 else pat[:0]
            sk_hd: dict[str, GrpCollHandle | None] = {}
            sk_ref = sk_init.float()
            if rank == 0:
                for sr in range(1, ws):
                    sk_ref = sk_ref + (pat * float(sr)).float()

            for ao, dm in (
                (False, False),
                (False, True),
                (True, False),
            ):
                sk_got = sk_init.clone()
                self._run_reduce(sk_in, sk_rc, out=sk_got, ao=ao, det=dm, hd=sk_hd)
                if rank == 0:
                    torch.testing.assert_close(
                        sk_got.float(), sk_ref, atol=2e-2, rtol=2e-2
                    )

            r_src, u_tok = (rank - 1 + ws) % ws, 512
            u_pat = pat[:u_tok]
            u_in, u_ref = (u_pat * float(rank + 1)).contiguous(), (
                u_pat * float(r_src + 1)
            ).float()
            c_in, c_ref = (u_pat * float(rank + 3)).contiguous(), (
                u_pat * float(r_src + 3)
            ).contiguous()
            u_red_rc, u_cast_rc = self._make_ring_reduce_route(
                "u_red", u_tok
            ), self._ring_cast_route(u_tok, "u_cast")
            mm_hd: dict[str, GrpCollHandle | None] = {}
            uni_hd: dict[str, GrpCollHandle | None] = {}
            cast_hd: dict[str, GrpCollHandle | None] = {}
            gc_def = GrpCollBufferName.GroupCastDefault
            mm_w, uni_w = [], []
            for _ in range(8):
                mo = sk_init.clone()
                wm = self._call_reduce(
                    sk_in, sk_rc, out=mo, ao=True, buf=gc_def, det=False, hd=mm_hd
                )
                mm_w.append((wm, mo))
                wc = self._call_cast(
                    c_in, u_cast_rc, ao=True, zc=True, buf=gc_def, hd=cast_hd
                )
                assert isinstance(wc, GrpCollSymmCastResult)
                self.assertTrue(torch.equal(wc.wait_post_process(), c_ref))
                wc.release()
                uo, uf = torch.zeros_like(u_in, dtype=_FP32), u_in.float()
                u_kw = dict(ao=True, cd=_BF16, buf=gc_def, det=False, hd=uni_hd)
                uni_w.append((self._call_reduce(uf, u_red_rc, out=uo, **u_kw), uo))
            for wm, mo in mm_w:
                wm.wait_post_process()
                if rank == 0:
                    torch.testing.assert_close(mo.float(), sk_ref, atol=2e-2, rtol=2e-2)
            for wu, uo in uni_w:
                wu.wait_post_process()
                torch.testing.assert_close(uo, u_ref, atol=1e-3, rtol=1e-3)

    def _run_direct_symm_output_and_tma_bulk_optimizations(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )

        d_routes: list[SymmReduceRouteCase] = [mixed_case]
        if ws >= 2:
            sp_97 = [[97] * (ws - 1) for _ in range(ws)]
            dst_97 = [[d for d in range(ws) if d != r] for r in range(ws)]
            src_97 = [[[s] for s in range(ws) if s != r] for r in range(ws)]
            d_routes.append(
                SymmReduceRouteCase(
                    "direct_symm_1src_a2a_multichunk", ws, sp_97, sp_97, dst_97, src_97
                )
            )
            d_routes.append(
                self._make_all_fanin_reduce_route("direct_symm_balanced_fanin", 73)
            )

        try:
            g1, g2 = ((4, 64),), ((4, 64), (4, 64))
            cases_a = (
                (_BF16, _BF16, g2, None),
                (_FP16, _FP16, g1, 1e-2),
                (_FP32, _FP32, g2, 1e-4),
                (_FP32, _BF16, g2, None),
            )
            self._run_direct_symm_slice_matrix(
                gr_buf,
                d_routes,
                cases_a,
                (16, 3, -7.5),
                (990000, 995000, 131, 11),
                True,
            )

            if ws >= 2:
                odd_rc = self._make_odd_straddling_reduce_route(
                    "mm_odd_straddling_splits"
                )
                _, _, _, _, o_in, o_out = self._reduce_local_route(odd_rc)
                o_hd: dict[str, GrpCollHandle | None] = {}
                for (o_dt, o_tol), acc in itertools.product(
                    ((_BF16, 2e-2), (_FP16, 1e-2), (_FP32, 1e-5), (_FP64, 1e-11)),
                    (False, True),
                ):
                    xo, io = self._seed((o_in, 1, 8), o_dt, 1010000 + rank), self._seed(
                        (o_out, 1, 8), o_dt, 1015000 + rank
                    )
                    ref = self._exact_ref(
                        [xo], odd_rc, init_outs=[io] if acc else None, acc=acc, cd=o_dt
                    )
                    o_kw = dict(acc=acc, det=False, hd=o_hd, bw=False, tol=o_tol)
                    o_cl = io.clone() if acc else None
                    self._verify_reduce(xo, odd_rc, ref, out=o_cl, **o_kw)

            c_tok = 131
            ring_rc = self._make_ring_reduce_route(
                "multi_subchunk_cast_tma_ring", c_tok
            )
            for s_dt, c_dt, tol_c in (
                (_FP32, _BF16, 2e-2),
                (_FP32, _FP16, 1e-2),
                (_FP64, _BF16, 2e-2),
                (_BF16, _FP32, 1e-5),
            ):
                xc = self._seed((c_tok, 8, 64), s_dt, 1020000 + rank)
                ic = self._seed((c_tok, 8, 64), s_dt, 1025000 + rank)
                ref = self._exact_ref([xc], ring_rc, init_outs=[ic], cd=c_dt)
                bw = not (s_dt == _FP64 and c_dt in (_BF16, _FP16))
                c_kw = dict(ao=True, cd=c_dt, det=True, bw=bw, tol=tol_c)
                self._verify_reduce(xc, ring_rc, ref, out=ic.clone(), **c_kw)

            for lh in (3, 4):
                xl = self._seed((c_tok, lh, 64), _FP32, 1030000 + rank)
                li = self._seed((c_tok, lh), _FP32, 1035000 + rank)
                ixl = self._seed((c_tok, lh, 64), _FP32, 1037000 + rank)
                ill = self._seed((c_tok, lh), _FP32, 1039000 + rank)
                ref_l = self._exact_ref(
                    [xl], ring_rc, init_outs=[ixl], il=li, init_lse=ill, cd=_BF16
                )
                rl_kw = dict(il=li, ol=ill.clone(), ao=True, cd=_BF16, bw=False)
                self._verify_reduce(
                    xl, ring_rc, ref_l, out=ixl.clone(), tol=2e-2, **rl_kw
                )

            if ws >= 2:
                w_tok = 64
                w_symm = gr_buf.allocate_symm_tensor((w_tok, 4, 64), dtype=_BF16)
                wx_r, wx_f = self._seed(
                    (w_tok, 4, 64), _BF16, 1040000 + rank
                ), self._seed((w_tok * ws, 4, 64), _BF16, 1042000 + rank)
                fan_rc, rw_rc, cw_rc = (
                    self._make_all_fanin_reduce_route("wrap_fan", w_tok),
                    self._make_ring_reduce_route("wrap_ring", w_tok),
                    self._ring_cast_route(w_tok, "wrap_cast"),
                )
                zi = torch.zeros_like(wx_r)
                ref_rw = self._exact_ref([wx_r], rw_rc, init_outs=[zi], cd=_BF16)[0][0]
                ref_fw = self._exact_ref([wx_f], fan_rc, init_outs=[zi], cd=_BF16)[0][0]
                hd_d: dict[str, GrpCollHandle | None] = {}
                hd_f: dict[str, GrpCollHandle | None] = {}
                hd_c: dict[str, GrpCollHandle | None] = {}
                gc_def = GrpCollBufferName.GroupCastDefault
                for _ in range(6):
                    w_symm.zero_()
                    self._run_reduce(
                        wx_r, rw_rc, out=w_symm, ao=True, det=False, buf=gc_def, hd=hd_d
                    )
                    self.assertTrue(torch.equal(w_symm, ref_rw))
                    mp = torch.zeros_like(wx_r)
                    self._run_reduce(
                        wx_f, fan_rc, out=mp, det=False, buf=gc_def, hd=hd_f
                    )
                    torch.testing.assert_close(
                        mp.float(), ref_fw.float(), atol=2e-2, rtol=2e-2
                    )
                    dp = torch.zeros_like(wx_r)
                    self._run_reduce(
                        wx_f, fan_rc, out=dp, ao=True, det=True, buf=gc_def, hd=hd_f
                    )
                    self.assertTrue(torch.equal(dp, ref_fw))
                    w_zc = self._call_cast(
                        wx_r, cw_rc, ao=True, zc=True, buf=gc_def, hd=hd_c
                    )
                    assert isinstance(w_zc, GrpCollSymmCastResult)
                    self.assertTrue(torch.equal(w_zc.wait_post_process(), ref_rw))
                    w_zc.release()
                del w_symm
        finally:
            gr_buf.clear_symm_tensors()

    def _run_unequal_width_multigroup_reduce_matrix(
        self, mixed_case: SymmReduceRouteCase, alt_case: SymmReduceRouteCase
    ) -> None:
        ws, rank = self.world_size, self.rank
        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        mla = ((4, 192), (4, 128))
        shape_specs = (mla, ((2, 160), (4, 48), (1, 128)))
        ops: tuple[GroupReduceOp, ...] = ("sum", "avg")
        dt_triples = (
            (_FP64, None, _FP64, True, 1e-11),
            (_FP32, _BF16, _BF16, False, 5e-2),
            (_BF16, _FP32, _BF16, False, 5e-2),
        )
        exec_modes = (
            (True, False),
            (True, True),
            (False, True),
        )

        for (s_idx, shapes), (r_idx, rc) in itertools.product(
            enumerate(shape_specs), enumerate((mixed_case, alt_case))
        ):
            _, _, _, _, in_tok, out_tok = self._reduce_local_route(rc)
            hd: dict[str, GrpCollHandle | None] = {}
            s_off = s_idx * 1000 + r_idx * 100 + rank * 7
            for in_dt, c_dt, out_dt, bw, tol in dt_triples:
                inputs = self._seed_group(in_tok, shapes, in_dt, 1100000 + s_off)
                inits = self._seed_group(out_tok, shapes, out_dt, 1110000 + s_off)
                eff_c = in_dt if c_dt is None else c_dt
                for op, acc in itertools.product(ops, (False, True)):
                    ref = self._exact_ref(
                        inputs,
                        rc,
                        init_outs=inits if (acc or out_dt != in_dt) else None,
                        op=op,
                        acc=acc,
                        cd=eff_c,
                    )
                    b_kw: dict[str, Any] = dict(op=op, acc=acc, cd=c_dt, hd=hd, tol=tol)
                    for det, ao in exec_modes:
                        o_arg = (
                            [o.clone() for o in inits]
                            if acc
                            else (
                                [torch.empty_like(o) for o in inits]
                                if out_dt != in_dt
                                else None
                            )
                        )
                        self._verify_reduce(
                            inputs,
                            rc,
                            ref,
                            out=o_arg,
                            ao=ao,
                            det=det,
                            bw=(bw and det),
                            **b_kw,
                        )

        if ws >= 2:
            ce_tok = 9000
            ce_rc = self._make_ring_reduce_route("unequal_mla_bulk_ce_ring", ce_tok)
            ce_in, ce_init = self._seed_group(
                ce_tok, mla, _BF16, 1120000 + rank * 3
            ), self._seed_group(ce_tok, mla, _BF16, 1125000 + rank * 3)
            ce_ref = self._exact_ref(ce_in, ce_rc, init_outs=ce_init, cd=_BF16)
            self._verify_reduce(
                ce_in,
                ce_rc,
                ce_ref,
                out=[t.clone() for t in ce_init],
                ao=True,
                det=True,
            )

            odd_rc = self._make_odd_straddling_reduce_route("unequal_mm_odd_straddling")
            _, _, _, _, o_in, o_out = self._reduce_local_route(odd_rc)
            o_hd: dict[str, GrpCollHandle | None] = {}
            mm_dts = (
                (_BF16, _BF16, _BF16, 6e-2),
                (_FP32, _BF16, _FP32, 6e-2),
                (_FP32, _FP32, _FP32, 1e-4),
            )
            for (s_idx, mm_sh), (in_dt, c_dt, out_dt, tol) in itertools.product(
                enumerate((((1, 24), (1, 16), (1, 8)), mla)), mm_dts
            ):
                m_in = self._seed_group(
                    o_in, mm_sh, in_dt, 1130000 + s_idx * 100 + rank * 5
                )
                m_init = self._seed_group(
                    o_out, mm_sh, out_dt, 1135000 + s_idx * 100 + rank * 5
                )
                for acc in (False, True):
                    m_ref = self._exact_ref(
                        m_in,
                        odd_rc,
                        init_outs=m_init if acc else None,
                        acc=acc,
                        cd=c_dt,
                    )
                    m_kw = dict(acc=acc, cd=c_dt, det=False, hd=o_hd, bw=False, tol=tol)
                    for ao in (False, True):
                        o_cl = [t.clone() for t in m_init] if acc else None
                        self._verify_reduce(
                            m_in, odd_rc, m_ref, out=o_cl, ao=ao, **m_kw
                        )

        try:
            cases_b = (
                (_BF16, _BF16, mla, None),
                (_FP32, _BF16, mla, None),
                (_FP32, _FP32, mla, 1e-4),
            )
            self._run_direct_symm_slice_matrix(
                gr_buf, [mixed_case], cases_b, (12, 2, -6.25), (1140000, 1145000, 50, 5)
            )
        finally:
            gr_buf.clear_symm_tensors()

    def _execute_full_symm_reduce_suite(self) -> None:
        ws = self.world_size
        r_cases, c_cases = generate_symm_reduce_route_cases(
            ws
        ), generate_symm_cast_route_cases(ws)
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"
        ):
            self._run_fp64_bitwise_match_vs_a2av(r_cases)
            self._run_mixed_comm_dtype_and_rounding_matrix(r_cases[2], r_cases[1])
            self._run_lse_heads_neg_inf_and_unaligned_slices(r_cases[2])
            self._run_paired_cast_reduce_and_shared_buffer_interleaving(c_cases[2])
            self._run_barrier_watchdog_and_sync_debug(r_cases[0], r_cases[2])
            self._run_ws1_pure_self_1000_iter_bitwise()
            self._run_delayed_peer_phase_d_staggered_cross_stream(
                r_cases[2], r_cases[3]
            )
            self._run_negative_contracts_and_epoch_invariants(r_cases[2])
            self._run_deferred_epilogue_and_determinism(r_cases[2])
            self._run_sync_fast_path_stream_switching_and_utmastg_readback(
                r_cases[2], r_cases[3]
            )
            self._run_multimem_single_hop_and_deterministic_toggle_matrix(
                r_cases[2], r_cases[3]
            )
            self._run_direct_symm_output_and_tma_bulk_optimizations(r_cases[2])
            self._run_unequal_width_multigroup_reduce_matrix(r_cases[2], r_cases[3])
        dist.barrier(device_ids=[torch.cuda.current_device()])


class TestSymmGroupReduceWs1(TestSymmGroupReduceBase):
    _world_size = 1

    @with_comms
    def test_symm_group_reduce(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs2(TestSymmGroupReduceWs1):
    _world_size = 2


class TestSymmGroupReduceWs3(TestSymmGroupReduceWs1):
    _world_size = 3


class TestSymmGroupReduceWs4(TestSymmGroupReduceWs1):
    _world_size = 4


class TestSymmGroupReduceWs5(TestSymmGroupReduceWs1):
    _world_size = 5


class TestSymmGroupReduceWs6(TestSymmGroupReduceWs1):
    _world_size = 6


class TestSymmGroupReduceWs7(TestSymmGroupReduceWs1):
    _world_size = 7


class TestSymmGroupReduceWs8(TestSymmGroupReduceWs1):
    _world_size = 8


class TestHierSymmGroupCollectiveBase(_SymmCollectiveDistTestBase):
    """Hierarchical communication with intra-node grpcoll_symm across 2D meshes."""

    timeout: int = 600
    _world_size: int = 2
    _init_default_symm_pg: bool = False

    def init_pg(self) -> None:
        super().init_pg()
        mesh_shape = {2: (1, 2), 4: (2, 2), 6: (3, 2), 8: (2, 4)}[self.world_size]
        mesh = init_device_mesh(
            device_type="cuda", mesh_shape=mesh_shape, mesh_dim_names=("inter", "intra")
        )
        self.inter_group, self.intra_group = mesh.get_group("inter"), mesh.get_group(
            "intra"
        )
        grpcoll_buffer_mgr.initialize(group=self.intra_group, config=GrpCollConfig())

    def _assert_intra_slots_idle(self) -> None:
        self._assert_slots_idle(self.intra_group)

    def _make_hier_reduce_solver(
        self,
        route: _HierReduceRoute,
        det: bool = True,
        cached: HierGroupReduceMetaSolver | None = None,
    ) -> HierGroupReduceMetaSolver:
        pos = (*route, self.rank, self.world_size, self.intra_group, self.inter_group)
        kw: dict[str, Any] = {"deterministic": det}
        if cached is not None:
            kw["hier_group_reduce_meta_solver"] = cached
        return init_hier_group_reduce_meta_solver(*pos, use_a2av_impl=False, **kw)

    def _hier_cast_run(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        rc: SymmCastRouteCase | None = None,
        *,
        solver: HierGroupCastMetaSolver | None = None,
        **kw: Any,
    ) -> torch.Tensor:
        if "ao" not in kw and "async_op" not in kw:
            kw["ao"] = True
        return self._call_cast(
            x,
            rc,
            out=out,
            intra_group=self.intra_group,
            inter_group=self.inter_group,
            hier_solver=solver,
            **kw,
        ).wait_post_process(out)

    def _hier_reduce_work(
        self, x: torch.Tensor, out: torch.Tensor, route: _HierReduceRoute, **kw: Any
    ) -> WorkWithPostProcessFn:
        in_sp, out_sp, dst, src = route
        return self._call_reduce(
            x,
            out=out,
            in_sp=in_sp,
            out_sp=out_sp,
            dst=dst,
            src=src,
            ao=True,
            intra_group=self.intra_group,
            inter_group=self.inter_group,
            **kw,
        )

    def _hier_reduce_run(
        self, x: torch.Tensor, out: torch.Tensor, route: _HierReduceRoute, **kw: Any
    ) -> torch.Tensor:
        return self._hier_reduce_work(x, out, route, **kw).wait_post_process(out)

    def _run_flat_a2av_cast(
        self,
        x: torch.Tensor,
        in_sp: list[int],
        out_sp: list[int],
        dst: list[list[int]],
        src: list[int],
    ) -> torch.Tensor:
        ref = self._empty((sum(out_sp), *x.shape[1:]), x.dtype)
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "0"
        ):
            return a2av_group_cast_impl(
                x, ref, in_sp, out_sp, dst, src, self.process_group, False
            ).wait_post_process(ref)

    def _run_flat_a2av_reduce(
        self,
        inputs: tuple[torch.Tensor, ...],
        init_out: torch.Tensor,
        route: _HierReduceRoute,
        cd: torch.dtype | None = None,
    ) -> torch.Tensor:
        ref = init_out.clone()
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "0"
        ):
            for g in inputs:
                gc = g.to(cd).to(g.dtype) if cd is not None else g
                pos = (gc, ref, *route, self.process_group, False)
                ref = a2av_group_reduce_impl(
                    *pos, acc_reduce=True, deterministic=True
                ).wait_post_process(ref)
        return ref

    def _run_hier_route_dtype_matrix(self, cast_cases: list[SymmCastRouteCase]) -> None:
        ws, rank = self.world_size, self.rank
        for rc_idx, rc in enumerate(cast_cases):
            in_sp, out_sp, dst_i, src_i, n_in, n_out = self._cast_local_route(rc)
            ref_out_sp, ref_src_i = strip_right_padded_output_splits(out_sp, src_i, ws)
            rev_route: _HierReduceRoute = (out_sp, in_sp, src_i, dst_i)
            ref_rev_route: _HierReduceRoute = (ref_out_sp, in_sp, ref_src_i, dst_i)

            c_pos = (
                in_sp,
                out_sp,
                dst_i,
                src_i,
                rank,
                ws,
                self.intra_group,
                self.inter_group,
            )
            c_solver = init_hier_group_cast_meta_solver(*c_pos, use_a2av_impl=False)
            r_det = HierGroupReduceMetaSolver.make_from_sym_hier_group_cast_meta_solver(
                c_solver, deterministic=True
            )
            r_nd = self._make_hier_reduce_solver(rev_route, det=False)

            for dt in (_BF16, _FP32, _FP64):
                x = self._seed((n_in, 4, 64), dt, 1000 + rc_idx * 17 + rank)
                ref_c = self._run_flat_a2av_cast(x, in_sp, ref_out_sp, dst_i, ref_src_i)
                atol, rtol = (1e-12, 1e-12) if dt == _FP64 else (1e-8, 1e-6)
                for ao, step in itertools.product((True, False), range(2)):
                    ob = self._empty((n_out, 4, 64), dt)
                    fn_c = partial(
                        self._hier_cast_run, x, ob, rc, ao=ao, solver=c_solver
                    )
                    got = self._assert_no_all_gather(fn_c) if step == 1 else fn_c()
                    assert_close(got, ref_c, atol=atol, rtol=rtol)
                    self._assert_intra_slots_idle()

            for in_dt, c_dt in (
                (_BF16, None),
                (_FP32, _FP32),
                (_FP32, _BF16),
                (_BF16, _FP32),
                (_FP64, None),
            ):
                g_in = self._seed((n_out, 4, 64), in_dt, 2000 + rc_idx * 19 + rank)
                i_out = self._seed((n_in, 4, 64), in_dt, 3000 + rc_idx * 23 + rank)
                ref_r = self._run_flat_a2av_reduce((g_in,), i_out, ref_rev_route, c_dt)
                lowp = in_dt == _BF16 or c_dt == _BF16
                tol = 1e-12 if in_dt == _FP64 else (5e-2 if lowp else 1e-4)
                for det in (False, True):
                    sv = r_det if det else r_nd
                    prev_d: torch.Tensor | None = None
                    for step in range(2):
                        cb = i_out.clone()
                        fn_r = partial(
                            self._hier_reduce_run,
                            g_in,
                            cb,
                            rev_route,
                            cd=c_dt,
                            det=det,
                            hier_solver=sv,
                        )
                        act = self._assert_no_all_gather(fn_r) if step == 1 else fn_r()
                        assert_close(act, ref_r, atol=tol, rtol=tol)
                        if det:
                            if prev_d is None:
                                prev_d = act.clone()
                            else:
                                self.assertTrue(torch.equal(prev_d, act))
                        self._assert_intra_slots_idle()

    def _run_hier_accumulate_padding_and_streams(
        self, cast_cases: list[SymmCastRouteCase]
    ) -> None:
        ws, rank = self.world_size, self.rank
        in_m, out_m, dst_m, src_m, _, _ = self._cast_local_route(
            cast_cases[1 if len(cast_cases) > 1 else 0]
        )
        m_route: _HierReduceRoute = (out_m, in_m, src_m, dst_m)
        m_sv = self._make_hier_reduce_solver(m_route, det=True)
        g0, g1 = self._seed((sum(out_m), 4, 64), _FP32, 4100 + rank), self._seed(
            (sum(out_m), 4, 64), _FP32, 4200 + rank
        )
        b_acc = self._seed((sum(in_m), 4, 64), _FP32, 4300 + rank)
        ref_seq = self._run_flat_a2av_reduce((g0, g1), b_acc, m_route)

        for wait_first in (True, False):
            acc_b = b_acc.clone()
            works = [
                self._hier_reduce_work(g, acc_b, m_route, det=True, hier_solver=m_sv)
                for g in (g0, g1)
            ]
            if wait_first:
                for wk in works:
                    wk._wait_work()
            for wk in works:
                acc_b = wk.wait_post_process(acc_b)
            assert_close(acc_b, ref_seq, atol=1e-4, rtol=1e-4)
        self._assert_intra_slots_idle()

        g_tail = (rank, ws, self.intra_group, self.inter_group, False)
        self._expect_err(
            ValueError,
            "requires output_split_size=0",
            lambda: HierGroupCastMetaSolver([], [2], [], [ws], *g_tail),
        )
        self._expect_err(
            ValueError,
            "requires input_split_size=0",
            lambda: HierGroupReduceMetaSolver([2], [], [ws], [], *g_tail),
        )

        in_p, dst_p = ([2], [[ws - 1]]) if rank == 0 else ([], [])
        out_p, src_p = ([2, 0], [0, ws]) if rank == ws - 1 else ([0], [ws])
        p_in, p_out = self._seed((sum(in_p), 4, 64), _BF16, 5100 + rank), self._empty(
            (sum(out_p), 4, 64), _BF16
        )
        p_out = self._hier_cast_run(
            p_in, p_out, in_sp=in_p, out_sp=out_p, dst=dst_p, src=src_p
        )
        if rank == ws - 1:
            assert_close(
                p_out, self._seed((2, 4, 64), _BF16, 5100), atol=1e-8, rtol=1e-6
            )

        pr_in, pr_out = self._seed(
            (sum(out_p), 4, 64), _FP32, 5200 + rank
        ), self._zeros((sum(in_p), 4, 64), _FP32)
        pr_out = self._hier_reduce_run(pr_in, pr_out, (out_p, in_p, src_p, dst_p))
        if rank == 0:
            assert_close(
                pr_out,
                self._seed((2, 4, 64), _FP32, 5200 + ws - 1),
                atol=1e-6,
                rtol=1e-6,
            )
        self._assert_intra_slots_idle()

        in_cs, out_cs, dst_cs, src_cs, _, _ = self._cast_local_route(cast_cases[2])
        cs_route: _HierReduceRoute = (out_cs, in_cs, src_cs, dst_cs)
        sa, sb = torch.cuda.Stream(device=self.device), torch.cuda.Stream(
            device=self.device
        )
        cs_sv = self._make_hier_reduce_solver(cs_route, det=True)
        for cs_dt, cs_cd in ((_BF16, None), (_FP16, _FP32)):
            cg, ci = self._seed((sum(out_cs), 4, 64), cs_dt, 5400 + rank), self._seed(
                (sum(in_cs), 4, 64), cs_dt, 5500 + rank
            )
            cref = self._run_flat_a2av_reduce((cg,), ci, cs_route)
            torch.cuda.synchronize()
            with torch.cuda.stream(sa):
                co = ci.clone()
                wcs = self._hier_reduce_work(
                    cg, co, cs_route, cd=cs_cd, det=True, hier_solver=cs_sv
                )
                _ = self._empty((max(1, sum(out_cs)), 4, 64), _FP32).zero_()
            with torch.cuda.stream(sb):
                co = wcs.wait_post_process(co)
            cur_s = torch.cuda.current_stream(self.device)
            cur_s.wait_stream(sa)
            cur_s.wait_stream(sb)
            torch.cuda.synchronize()
            tol_cs = 5e-2 if cs_dt == _BF16 else 1e-2
            assert_close(co, cref, atol=tol_cs, rtol=tol_cs)
            self._assert_intra_slots_idle()

    def _run_hier_determinism_fp16_and_mesh_guards(
        self, cast_cases: list[SymmCastRouteCase]
    ) -> None:
        ws, rank = self.world_size, self.rank
        in_cs, out_cs, dst_cs, src_cs, _, _ = self._cast_local_route(cast_cases[2])
        cs_route: _HierReduceRoute = (out_cs, in_cs, src_cs, dst_cs)

        c_nd = self._make_hier_reduce_solver(cs_route, det=False)
        self.assertFalse(
            c_nd.deterministic or c_nd.range_reduce_kwargs_inter["deterministic"]
        )
        rb_d = self._make_hier_reduce_solver(cs_route, det=True, cached=c_nd)
        self.assertIsNot(rb_d, c_nd)
        self.assertTrue(
            rb_d.deterministic and rb_d.range_reduce_kwargs_inter["deterministic"]
        )
        self.assertFalse(
            c_nd.deterministic or c_nd.range_reduce_kwargs_inter["deterministic"]
        )

        gd, bd = self._seed((sum(out_cs), 4, 64), _FP32, 5700 + rank), self._seed(
            (sum(in_cs), 4, 64), _FP32, 5800 + rank
        )
        for env_det in (False, True):
            prev_r: torch.Tensor | None = None
            ctx = (
                switch_env("MAGI_ATTENTION_DETERMINISTIC_MODE", "1")
                if env_det
                else contextlib.nullcontext()
            )
            with ctx:
                for _ in range(2):
                    cd = self._hier_reduce_run(
                        gd, bd.clone(), cs_route, det=not env_det, hier_solver=c_nd
                    )
                    if prev_r is None:
                        prev_r = cd.clone()
                    else:
                        self.assertTrue(torch.equal(prev_r, cd))
                    self._assert_intra_slots_idle()

        if ws >= 4:
            intra_ws = dist.get_world_size(self.intra_group)
            c0, c1 = intra_ws, intra_ws + 1
            in_ov, dst_ov = ([4], [0]) if rank in (c0, c1) else ([], [])
            out_ov, src_ov = ([4], [[c0, c1]]) if rank == 0 else ([], [])
            ov_route: _HierReduceRoute = (in_ov, out_ov, dst_ov, src_ov)
            g_ov = self._full((4 if rank in (c0, c1) else 0, 4, 64), 32768.0, _FP16)
            for det_ov in (False, True):
                o_ov = self._full((4 if rank == 0 else 0, 4, 64), -65504.0, _FP16)
                o_ov = self._hier_reduce_run(g_ov, o_ov, ov_route, cd=_FP32, det=det_ov)
                if rank == 0:
                    self.assertTrue(bool(torch.all(torch.isfinite(o_ov)).item()))
                    self.assertTrue(torch.equal(o_ov, torch.full_like(o_ov, 32.0)))
                self._assert_intra_slots_idle()

            w_intra = dist.get_world_size(self.inter_group)
            bad = (rank % w_intra != dist.get_rank(self.inter_group)) or (
                rank // w_intra != dist.get_rank(self.intra_group)
            )
            all_bad: list[Any] = [None] * ws
            dist.all_gather_object(all_bad, bad, group=self.process_group)
            self.assertTrue(any(all_bad))
            if bad:
                swapped = (rank, ws, self.inter_group, self.intra_group, False)
                self._expect_err(
                    AssertionError,
                    "row-major 2D",
                    lambda: HierGroupCastMetaSolver([], [], [], [], *swapped),
                )
            dist.barrier(self.process_group, device_ids=[self.device.index])

    def _execute_hier_symm_suite(self) -> None:
        ws = self.world_size
        cast_cases = generate_symm_cast_route_cases(ws)
        self.assertTrue(any(ws in s for s in cast_cases[-1].src_index_per_rank))

        with (
            switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "1"),
            switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"),
            switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "8"),
        ):
            self._run_hier_route_dtype_matrix(cast_cases)
            self._run_hier_accumulate_padding_and_streams(cast_cases)
            self._run_hier_determinism_fp16_and_mesh_guards(cast_cases)


class TestHierSymmGroupCollectiveWs2(TestHierSymmGroupCollectiveBase):
    _world_size = 2

    @with_comms
    def test_hier_symm_group_collective(self) -> None:
        self._execute_hier_symm_suite()


class TestHierSymmGroupCollectiveWs4(TestHierSymmGroupCollectiveWs2):
    _world_size = 4


class TestHierSymmGroupCollectiveWs6(TestHierSymmGroupCollectiveWs2):
    _world_size = 6


class TestHierSymmGroupCollectiveWs8(TestHierSymmGroupCollectiveWs2):
    _world_size = 8


if __name__ == "__main__":
    run_tests()
