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
import unittest
from functools import partial
from typing import Any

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
from magi_attention.common.enum import (
    GroupReduceOp,
    GrpCollBufferName,
    NativeGrpCollImpl,
)
from magi_attention.magi_attn_ext import KernelBarrier
from magi_attention.testing import parameterize
from magi_attention.testing.dist_common import (
    DistTestBase,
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


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestSymmGroupCastBase(LoopbackTcpStoreMixin, DistTestBase):
    """Comprehensive ws = 1..8 symmetric-memory group_cast test suite."""

    timeout: int = 600

    def init_pg(self) -> None:
        super().init_pg()
        grpcoll_buffer_mgr.initialize(group=self.process_group, config=GrpCollConfig())

    def destroy_pg(self) -> None:
        if getattr(self, "intra_group", None) is not None:
            grpcoll_buffer_mgr.release_group(self.intra_group)
        grpcoll_buffer_mgr.release_group(self.process_group)
        super().destroy_pg()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    @property
    def world_size(self) -> int:
        return 1

    def _make_seeded_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        seed: int,
    ) -> torch.Tensor:
        if shape[0] == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        return torch.randn(shape, dtype=dtype, device=self.device, generator=gen)

    def _make_unaligned_lse_slice(
        self,
        num_tokens: int,
        num_heads: int,
        lse_dtype: torch.dtype,
        seed: int,
    ) -> torch.Tensor:
        # Allocate 1 extra leading scalar so raw[1:] shifts data_ptr by +4B (fp32) or +8B (fp64).
        total_elems = 1 + num_tokens * num_heads
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        raw = torch.randn(
            (total_elems,), dtype=lse_dtype, device=self.device, generator=gen
        )
        sliced = raw[1:].view(num_tokens, num_heads)
        if num_tokens > 0:
            expected_rem = 4 if lse_dtype == torch.float32 else 8
            self.assertEqual(sliced.data_ptr() % 16, expected_rem)
        self.assertTrue(sliced.is_contiguous())
        return sliced

    def _run_a2av_reference(
        self,
        inputs: list[torch.Tensor],
        input_lse: torch.Tensor | None,
        route_case: SymmCastRouteCase,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        ws = self.world_size
        rank = self.rank
        in_splits = route_case.input_split_sizes_per_rank[rank]
        dst_idxs = route_case.dst_indices_per_rank[rank]
        out_splits, src_idx = strip_right_padded_output_splits(
            route_case.output_split_sizes_per_rank[rank],
            route_case.src_index_per_rank[rank],
            ws,
        )
        actual_out_tokens = sum(out_splits)

        ref_outputs: list[torch.Tensor] = []
        ref_lse: torch.Tensor | None = None
        for g_idx, x_g in enumerate(inputs):
            x_contig = x_g.contiguous()
            out_g = torch.empty(
                (actual_out_tokens, *x_contig.shape[1:]),
                dtype=x_contig.dtype,
                device=self.device,
            )
            with_lse = g_idx == 0 and input_lse is not None
            if with_lse:
                assert input_lse is not None
                lse_contig = input_lse.contiguous()
                out_lse_buf = torch.empty(
                    (actual_out_tokens, int(lse_contig.size(1))),
                    dtype=lse_contig.dtype,
                    device=self.device,
                )
                ref_work = a2av_group_cast_impl(
                    input=x_contig,
                    output=out_g,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=False,
                    cast_lse=True,
                    input_lse=lse_contig,
                    output_lse=out_lse_buf,
                )
                got_g, got_lse = ref_work.wait_post_process(out_g, out_lse_buf)
                ref_outputs.append(got_g)
                ref_lse = got_lse
            else:
                ref_work = a2av_group_cast_impl(
                    input=x_contig,
                    output=out_g,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=False,
                    cast_lse=False,
                )
                got_g = ref_work.wait_post_process(out_g)
                ref_outputs.append(got_g)

        return ref_outputs, ref_lse

    def _assert_bitwise_match(
        self,
        got_outputs: torch.Tensor | list[torch.Tensor],
        got_lse: torch.Tensor | None,
        ref_outputs: list[torch.Tensor],
        ref_lse: torch.Tensor | None,
        actual_out_tokens: int,
        context: str,
    ) -> None:
        got_list = wrap_to_list(got_outputs)
        self.assertEqual(len(got_list), len(ref_outputs), msg=context)
        for g_idx, (got_g, ref_g) in enumerate(zip(got_list, ref_outputs)):
            got_slice = got_g[:actual_out_tokens]
            self.assertEqual(
                got_slice.shape, ref_g.shape, msg=f"{context} group={g_idx}"
            )
            self.assertEqual(
                got_slice.dtype, ref_g.dtype, msg=f"{context} group={g_idx}"
            )
            self.assertTrue(
                torch.equal(got_slice, ref_g),
                msg=f"Bitwise mismatch in {context} group={g_idx} on rank={self.rank}",
            )
        if ref_lse is not None:
            assert got_lse is not None
            got_lse_slice = got_lse[:actual_out_tokens]
            self.assertEqual(got_lse_slice.shape, ref_lse.shape, msg=f"{context} lse")
            self.assertEqual(got_lse_slice.dtype, ref_lse.dtype, msg=f"{context} lse")
            self.assertTrue(
                torch.equal(got_lse_slice, ref_lse),
                msg=f"Bitwise LSE mismatch in {context} on rank={self.rank}",
            )
        else:
            self.assertIsNone(got_lse, msg=context)

    def _run_route_and_dtype_matrix(self, route_cases: list[SymmCastRouteCase]) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast route_and_dtype_matrix ws={ws} cases={len(route_cases)}",
                flush=True,
            )

        # Group shape specs: (tag, trailing_shapes, dtype)
        shape_specs: list[tuple[str, list[tuple[int, ...]], torch.dtype]] = [
            ("1grp_bf16", [(4, 64)], torch.bfloat16),
            ("1grp_fp16", [(4, 64)], torch.float16),
            ("1grp_fp32", [(2, 64)], torch.float32),
            ("1grp_fp64_no_lse", [(2, 32)], torch.float64),
            ("1grp_fp64_lse", [(2, 32)], torch.float64),
            ("mla_fused_320_bf16", [(1, 320)], torch.bfloat16),
            ("mla_unequal_192_128_bf16", [(1, 192), (1, 128)], torch.bfloat16),
            ("3grp_unequal_fp16", [(1, 128), (1, 64), (1, 256)], torch.float16),
        ]

        for rc_idx, rc in enumerate(route_cases):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idxs = rc.dst_indices_per_rank[rank]
            src_idx = rc.src_index_per_rank[rank]
            in_tokens = sum(in_splits)
            actual_out_tokens = sum(out_splits)
            padded_seqlen = (
                rc.padded_output_seqlen_per_rank[rank]
                if rc.padded_output_seqlen_per_rank is not None
                else None
            )

            for spec_idx, (spec_tag, trailing_shapes, dtype) in enumerate(shape_specs):
                has_lse = spec_idx % 2 == 0
                if rank == 0:
                    print(
                        f"[RUNNING] symm_group_cast ws={ws} route={rc.name} "
                        f"spec={spec_tag} dtype={dtype} has_lse={has_lse}",
                        flush=True,
                    )
                inputs = [
                    self._make_seeded_tensor(
                        (in_tokens, *t_shape),
                        dtype,
                        seed=10000 + rc_idx * 300 + spec_idx * 30 + rank * 3 + g,
                    )
                    for g, t_shape in enumerate(trailing_shapes)
                ]
                lse_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                input_lse = (
                    self._make_seeded_tensor(
                        (in_tokens, 4),
                        lse_dtype,
                        seed=20000 + rc_idx * 300 + spec_idx * 30 + rank,
                    )
                    if has_lse
                    else None
                )
                ref_outputs, ref_lse = self._run_a2av_reference(inputs, input_lse, rc)

                handle_dict: dict[str, GrpCollHandle | None] = {}
                for force_sm in (False, True):
                    # 1) Copy mode (zero_copy=False): padded preallocated buffers when padded_seqlen is set, else output=None.
                    if padded_seqlen is not None:
                        sentinel = -77.0
                        pre_outs = [
                            torch.full(
                                (padded_seqlen, *t_shape),
                                sentinel,
                                dtype=dtype,
                                device=self.device,
                            )
                            for t_shape in trailing_shapes
                        ]
                        pre_lse = (
                            torch.full(
                                (padded_seqlen, 4),
                                sentinel,
                                dtype=lse_dtype,
                                device=self.device,
                            )
                            if has_lse
                            else None
                        )
                        out_arg: torch.Tensor | list[torch.Tensor] | None = (
                            pre_outs[0] if len(pre_outs) == 1 else pre_outs
                        )
                        work = group_cast(
                            input=inputs[0] if len(inputs) == 1 else inputs,
                            output=out_arg,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_indices=dst_idxs,
                            src_index=src_idx,
                            group=self.process_group,
                            async_op=True,
                            cast_lse=has_lse,
                            input_lse=input_lse,
                            output_lse=pre_lse,
                            force_sm_send=force_sm,
                            native_grpcoll_handle_dict=handle_dict,
                        )
                        got = work.wait_post_process()
                        got_x, got_lse = got if has_lse else (got, None)
                        self._assert_bitwise_match(
                            got_x,
                            got_lse,
                            ref_outputs,
                            ref_lse,
                            actual_out_tokens,
                            f"{rc.name}/{spec_tag}/copy_padded/sm={force_sm}",
                        )
                        # Verify padded tail was untouched.
                        for g_out in pre_outs:
                            tail = g_out[actual_out_tokens:]
                            self.assertTrue(
                                torch.all(tail == sentinel).item(),
                                msg="Right-padded output tail was overwritten",
                            )
                        if pre_lse is not None:
                            self.assertTrue(
                                torch.all(
                                    pre_lse[actual_out_tokens:] == sentinel
                                ).item(),
                                msg="Right-padded LSE tail was overwritten",
                            )

                        # Also test output=None with output_seqlen=padded_seqlen.
                        fresh_hdict: dict[str, GrpCollHandle | None] = {}
                        work_seqlen = group_cast(
                            input=inputs[0] if len(inputs) == 1 else inputs,
                            output=None,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_indices=dst_idxs,
                            src_index=src_idx,
                            group=self.process_group,
                            async_op=False,
                            cast_lse=has_lse,
                            input_lse=input_lse,
                            output_seqlen=padded_seqlen,
                            force_sm_send=force_sm,
                            native_grpcoll_handle_dict=fresh_hdict,
                        )
                        got_s = work_seqlen.wait_post_process()
                        got_sx, got_slse = got_s if has_lse else (got_s, None)
                        for g_t in wrap_to_list(got_sx):
                            self.assertEqual(g_t.size(0), padded_seqlen)
                        self._assert_bitwise_match(
                            got_sx,
                            got_slse,
                            ref_outputs,
                            ref_lse,
                            actual_out_tokens,
                            f"{rc.name}/{spec_tag}/output_seqlen/sm={force_sm}",
                        )
                        symm_h = fresh_hdict["group_cast"]
                        assert isinstance(symm_h, GrpCollSymmHandle)
                        self.assertEqual(symm_h.num_recv_tokens, padded_seqlen)
                    else:
                        work = group_cast(
                            input=inputs[0] if len(inputs) == 1 else inputs,
                            output=None,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_indices=dst_idxs,
                            src_index=src_idx,
                            group=self.process_group,
                            async_op=force_sm,
                            cast_lse=has_lse,
                            input_lse=input_lse,
                            force_sm_send=force_sm,
                            native_grpcoll_handle_dict=handle_dict,
                        )
                        got = work.wait_post_process()
                        got_x, got_lse = got if has_lse else (got, None)
                        self._assert_bitwise_match(
                            got_x,
                            got_lse,
                            ref_outputs,
                            ref_lse,
                            actual_out_tokens,
                            f"{rc.name}/{spec_tag}/copy_alloc/sm={force_sm}",
                        )

                    # 2) Zero-copy mode (zero_copy=True) + explicit release().
                    zc_work = group_cast(
                        input=inputs[0] if len(inputs) == 1 else inputs,
                        output=None,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_indices=dst_idxs,
                        src_index=src_idx,
                        group=self.process_group,
                        async_op=True,
                        cast_lse=has_lse,
                        input_lse=input_lse,
                        zero_copy=True,
                        force_sm_send=force_sm,
                        native_grpcoll_handle_dict=handle_dict,
                    )
                    assert isinstance(zc_work, GrpCollSymmCastResult)
                    self.assertTrue(zc_work.zero_copy)
                    zc_got = zc_work.wait_post_process()
                    zc_x, zc_lse = zc_got if has_lse else (zc_got, None)
                    self._assert_bitwise_match(
                        zc_x,
                        zc_lse,
                        ref_outputs,
                        ref_lse,
                        actual_out_tokens,
                        f"{rc.name}/{spec_tag}/zero_copy/sm={force_sm}",
                    )
                    zc_work.release()
                    self.assertTrue(zc_work.is_released)

    def _run_lse_heads_and_unaligned_4b_fallback(
        self, route_case: SymmCastRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast lse_heads_and_unaligned_4b_fallback ws={ws}",
                flush=True,
            )

        in_splits = route_case.input_split_sizes_per_rank[rank]
        out_splits = route_case.output_split_sizes_per_rank[rank]
        dst_idxs = route_case.dst_indices_per_rank[rank]
        src_idx = route_case.src_index_per_rank[rank]
        in_tokens = sum(in_splits)
        actual_out_tokens = sum(out_splits)

        x = self._make_seeded_tensor(
            (in_tokens, 2, 64), torch.bfloat16, seed=31000 + rank
        )
        handle_dict: dict[str, GrpCollHandle | None] = {}

        # Test all required head counts H in {1, 2, 3, 4, 7, 64, 128} across fp32 and fp64 LSE.
        for h_idx, num_heads in enumerate((1, 2, 3, 4, 7, 64, 128)):
            for lse_dtype in (torch.float32, torch.float64):
                lse = self._make_seeded_tensor(
                    (in_tokens, num_heads),
                    lse_dtype,
                    seed=32000
                    + h_idx * 50
                    + (1 if lse_dtype == torch.float64 else 0)
                    + rank,
                )
                ref_outs, ref_lse = self._run_a2av_reference([x], lse, route_case)
                for force_sm in (False, True):
                    zc_work = group_cast(
                        input=x,
                        output=None,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_indices=dst_idxs,
                        src_index=src_idx,
                        group=self.process_group,
                        async_op=True,
                        cast_lse=True,
                        input_lse=lse,
                        zero_copy=True,
                        force_sm_send=force_sm,
                        native_grpcoll_handle_dict=handle_dict,
                    )
                    assert isinstance(zc_work, GrpCollSymmCastResult)
                    got_x, got_lse = zc_work.wait_post_process()
                    self._assert_bitwise_match(
                        got_x,
                        got_lse,
                        ref_outs,
                        ref_lse,
                        actual_out_tokens,
                        f"lse_H={num_heads}/dtype={lse_dtype}/sm={force_sm}",
                    )
                    zc_work.release()

        # Explicit +4B (fp32) and +8B (fp64) non-16B-aligned LSE slices exercising 4B TMA fallback.
        for num_heads in (4, 7, 64):
            for lse_dtype in (torch.float32, torch.float64):
                unaligned_lse = self._make_unaligned_lse_slice(
                    in_tokens,
                    num_heads,
                    lse_dtype,
                    seed=35000 + num_heads * 10 + rank,
                )
                ref_outs, ref_lse = self._run_a2av_reference(
                    [x], unaligned_lse, route_case
                )
                for force_sm in (False, True):
                    copy_work = group_cast(
                        input=x,
                        output=None,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_indices=dst_idxs,
                        src_index=src_idx,
                        group=self.process_group,
                        async_op=False,
                        cast_lse=True,
                        input_lse=unaligned_lse,
                        zero_copy=False,
                        force_sm_send=force_sm,
                        native_grpcoll_handle_dict=handle_dict,
                    )
                    got_x, got_lse = copy_work.wait_post_process()
                    self._assert_bitwise_match(
                        got_x,
                        got_lse,
                        ref_outs,
                        ref_lse,
                        actual_out_tokens,
                        f"unaligned_lse_H={num_heads}/dtype={lse_dtype}/sm={force_sm}",
                    )

    def _run_zero_copy_multi_epoch_and_streams(
        self, route_case: SymmCastRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast zero_copy_15_epochs_and_streams ws={ws}",
                flush=True,
            )

        in_splits = route_case.input_split_sizes_per_rank[rank]
        out_splits = route_case.output_split_sizes_per_rank[rank]
        dst_idxs = route_case.dst_indices_per_rank[rank]
        src_idx = route_case.src_index_per_rank[rank]
        in_tokens = sum(in_splits)
        actual_out_tokens = sum(out_splits)

        default_stream = torch.cuda.default_stream(self.device)
        self.assertEqual(int(default_stream.cuda_stream), 0)
        consumer_stream = torch.cuda.Stream(device=self.device)
        handle_dict: dict[str, GrpCollHandle | None] = {}

        gc_default_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastDefault
        )
        self.assertEqual(gc_default_buf.num_slots, 4)

        # Run 20 consecutive zero-copy epochs (5 full rotations of N_B=4 slots),
        # alternating release on default_stream (NULL stream 0) and non-default consumer_stream.
        for ep_iter in range(20):
            x = self._make_seeded_tensor(
                (in_tokens, 2, 64),
                torch.float32,
                seed=40000 + ep_iter * 37 + rank,
            )
            lse = self._make_seeded_tensor(
                (in_tokens, 3),
                torch.float32,
                seed=45000 + ep_iter * 37 + rank,
            )
            ref_outs, ref_lse = self._run_a2av_reference([x], lse, route_case)

            with torch.cuda.stream(default_stream):
                work = group_cast(
                    input=x,
                    output=None,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=True,
                    cast_lse=True,
                    input_lse=lse,
                    zero_copy=True,
                    force_sm_send=(ep_iter % 2 == 1),
                    native_grpcoll_handle_dict=handle_dict,
                )
                assert isinstance(work, GrpCollSymmCastResult)
                self.assertEqual(
                    work.slot_idx, (work.epoch - 1) % gc_default_buf.num_slots
                )
                got_x, got_lse = work.wait_post_process()

            if ep_iter % 2 == 0:
                self._assert_bitwise_match(
                    got_x,
                    got_lse,
                    ref_outs,
                    ref_lse,
                    actual_out_tokens,
                    f"zc_epoch_iter={ep_iter}/default_stream",
                )
                work.release(stream=default_stream)
            else:
                consumer_stream.wait_stream(default_stream)
                with torch.cuda.stream(consumer_stream):
                    cloned_x = got_x.clone()
                    cloned_lse = got_lse.clone()
                    work.release(stream=consumer_stream)
                default_stream.wait_stream(consumer_stream)
                self._assert_bitwise_match(
                    cloned_x,
                    cloned_lse,
                    ref_outs,
                    ref_lse,
                    actual_out_tokens,
                    f"zc_epoch_iter={ep_iter}/consumer_stream",
                )

    def _run_barrier_watchdog_and_sync_debug(
        self,
        empty_case: SymmCastRouteCase,
        mixed_case: SymmCastRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast barrier_watchdog_and_sync_debug ws={ws}",
                flush=True,
            )

        # 1. KernelBarrier(1) across CE, TMA, and 0-send (empty_case).
        for rc in (mixed_case, empty_case):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idxs = rc.dst_indices_per_rank[rank]
            src_idx = rc.src_index_per_rank[rank]
            x = self._make_seeded_tensor(
                (sum(in_splits), 2, 64), torch.bfloat16, seed=50000 + rank
            )
            ref_outs, _ = self._run_a2av_reference([x], None, rc)
            hdict: dict[str, GrpCollHandle | None] = {}
            for force_sm in (False, True):
                kb = KernelBarrier(1)
                self.assertEqual(kb.get_value(), 0)
                w = group_cast(
                    input=x,
                    output=None,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=False,
                    force_sm_send=force_sm,
                    kernel_barrier=kb,
                    native_grpcoll_handle_dict=hdict,
                )
                got_x = w.wait_post_process()
                torch.cuda.synchronize()
                self.assertEqual(
                    kb.get_value(),
                    1,
                    msg=f"KernelBarrier mismatch for {rc.name} force_sm={force_sm}",
                )
                self._assert_bitwise_match(
                    got_x,
                    None,
                    ref_outs,
                    None,
                    sum(out_splits),
                    f"kb/{rc.name}/sm={force_sm}",
                )

        # 2. Watchdog mode (MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS=5000) across 6 epochs
        # so both Phase D (released_from) and Phase F (data_ready) execute debug_wait_kernel.
        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idxs = mixed_case.dst_indices_per_rank[rank]
        src_idx = mixed_case.src_index_per_rank[rank]
        in_tokens = sum(in_splits)
        actual_out = sum(out_splits)
        x = self._make_seeded_tensor(
            (in_tokens, 2, 64), torch.bfloat16, seed=52000 + rank
        )
        lse = self._make_seeded_tensor((in_tokens, 5), torch.float32, seed=53000 + rank)
        ref_outs, ref_lse = self._run_a2av_reference([x], lse, mixed_case)
        hdict = {}

        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for step in range(6):
                zc_w = group_cast(
                    input=x,
                    output=None,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=True,
                    cast_lse=True,
                    input_lse=lse,
                    zero_copy=True,
                    force_sm_send=(step % 2 == 1),
                    native_grpcoll_handle_dict=hdict,
                )
                assert isinstance(zc_w, GrpCollSymmCastResult)
                gx, gl = zc_w.wait_post_process()
                self._assert_bitwise_match(
                    gx, gl, ref_outs, ref_lse, actual_out, f"watchdog/step={step}"
                )
                zc_w.release()

        # 3. Sync-free hot path under torch.cuda.set_sync_debug_mode("error").
        pre_out = torch.empty(
            (actual_out, 2, 64), dtype=torch.bfloat16, device=self.device
        )
        pre_lse = torch.empty((actual_out, 5), dtype=torch.float32, device=self.device)
        last_zc_work: GrpCollSymmCastResult | None = None
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(6):
                if step % 2 == 0:
                    w_sync = group_cast(
                        input=x,
                        output=None,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_indices=dst_idxs,
                        src_index=src_idx,
                        group=self.process_group,
                        async_op=True,
                        cast_lse=True,
                        input_lse=lse,
                        zero_copy=True,
                        force_sm_send=(step % 4 == 2),
                        native_grpcoll_handle_dict=hdict,
                    )
                    assert isinstance(w_sync, GrpCollSymmCastResult)
                    last_zc_x, last_zc_lse = w_sync.wait_post_process()
                    if step < 4:
                        w_sync.release()
                    else:
                        last_zc_work = w_sync
                else:
                    w_copy = group_cast(
                        input=x,
                        output=pre_out,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_indices=dst_idxs,
                        src_index=src_idx,
                        group=self.process_group,
                        async_op=True,
                        cast_lse=True,
                        input_lse=lse,
                        output_lse=pre_lse,
                        zero_copy=False,
                        force_sm_send=True,
                        native_grpcoll_handle_dict=hdict,
                    )
                    w_copy.wait_post_process(pre_out, pre_lse)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.cuda.synchronize()
        self._assert_bitwise_match(
            pre_out, pre_lse, ref_outs, ref_lse, actual_out, "sync_debug_mode/copy"
        )
        assert last_zc_work is not None
        try:
            self._assert_bitwise_match(
                last_zc_x,
                last_zc_lse,
                ref_outs,
                ref_lse,
                actual_out,
                "sync_debug_mode/zc",
            )
        finally:
            last_zc_work.release()

    def _run_negative_contracts_and_slot_lifecycle(
        self, mixed_case: SymmCastRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast negative_contracts_and_slot_lifecycle ws={ws}",
                flush=True,
            )

        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idxs = mixed_case.dst_indices_per_rank[rank]
        src_idx = mixed_case.src_index_per_rank[rank]
        in_tokens = sum(in_splits)
        actual_out = sum(out_splits)
        x = self._make_seeded_tensor(
            (in_tokens, 2, 64), torch.bfloat16, seed=60000 + rank
        )
        ref_outs, _ = self._run_a2av_reference([x], None, mixed_case)
        hdict: dict[str, GrpCollHandle | None] = {}

        # Warm up handle cache first so negative tests stay purely local and never desync collectives.
        warm = group_cast(
            input=x,
            output=None,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_indices=dst_idxs,
            src_index=src_idx,
            group=self.process_group,
            async_op=False,
            native_grpcoll_handle_dict=hdict,
        )
        warm.wait_post_process()
        with self.assertRaisesRegex(RuntimeError, "only valid when zero_copy=True"):
            assert isinstance(warm, GrpCollSymmCastResult)
            warm.release()

        # 1. CUDA Graph capture must raise RuntimeError.
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        graph = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "CUDA Graph stream capture"):
            with torch.cuda.graph(graph, stream=cap_stream):
                group_cast(
                    input=x,
                    output=None,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    group=self.process_group,
                    async_op=True,
                    native_grpcoll_handle_dict=hdict,
                )

        # 2. Tensor routing metadata and t2r_idx must raise NotImplementedError.
        with self.assertRaises(NotImplementedError):
            group_cast(
                input=x,
                output=None,
                input_split_sizes=torch.tensor(in_splits, device=self.device),
                output_split_sizes=torch.tensor(out_splits, device=self.device),
                dst_indices=torch.zeros(
                    (len(in_splits), ws), dtype=torch.int64, device=self.device
                ),
                src_index=torch.tensor(src_idx, device=self.device),
                group=self.process_group,
            )
        with self.assertRaises(NotImplementedError):
            group_cast(
                input=x,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                t2r_idx=torch.zeros(
                    (in_tokens, ws), dtype=torch.int64, device=self.device
                ),
            )

        # 3. tb % 16 != 0 and unaligned data pointer must raise RuntimeError.
        bad_tb_x = torch.zeros(
            (in_tokens, 1, 3), dtype=torch.bfloat16, device=self.device
        )
        with self.assertRaisesRegex(RuntimeError, "divisible by 16"):
            group_cast(
                input=bad_tb_x,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                native_grpcoll_handle_dict=hdict,
            )

        non_empty_tokens = max(1, in_tokens)
        raw_bf16 = torch.zeros(
            (1 + non_empty_tokens * 8,), dtype=torch.bfloat16, device=self.device
        )
        unaligned_x = raw_bf16[1:].view(non_empty_tokens, 1, 8)
        self.assertEqual(unaligned_x.data_ptr() % 16, 2)
        non_empty_hdict: dict[str, GrpCollHandle | None] = {
            "group_cast": GrpCollSymmHandle(
                num_tokens=non_empty_tokens,
                num_recv_tokens=non_empty_tokens,
                input_split_sizes_per_rank=[[non_empty_tokens] for _ in range(ws)],
                output_split_sizes_per_rank=[[non_empty_tokens] for _ in range(ws)],
                dst_indices_per_rank=[[[r]] for r in range(ws)],
                src_index_per_rank=[[r] for r in range(ws)],
            )
        }
        with self.assertRaisesRegex(RuntimeError, "16-byte aligned"):
            group_cast(
                input=unaligned_x,
                output=None,
                input_split_sizes=[non_empty_tokens],
                output_split_sizes=[non_empty_tokens],
                dst_indices=[[rank]],
                src_index=[rank],
                group=self.process_group,
                native_grpcoll_handle_dict=non_empty_hdict,
            )

        # 4. Unreleased zero-copy slot on fresh GroupCastQO (N_B = 4) at epoch N_B + 1 (= 5),
        # verifying epoch stays uncorrupted at 4, double-release raises RuntimeError, and retry succeeds!
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        qo_slots = qo_buf.num_slots
        self.assertEqual(qo_slots, 4)
        self.assertEqual(qo_buf.epoch, 0)

        held_works: list[GrpCollSymmCastResult] = []
        for expected_ep in range(1, qo_slots + 1):
            w_zc = group_cast(
                input=x,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                async_op=False,
                zero_copy=True,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=hdict,
            )
            assert isinstance(w_zc, GrpCollSymmCastResult)
            w_zc.wait_post_process()
            self.assertEqual(w_zc.epoch, expected_ep)
            self.assertEqual(w_zc.slot_idx, expected_ep - 1)
            held_works.append(w_zc)

        self.assertEqual(qo_buf.epoch, qo_slots)

        # Epoch qo_slots + 1 targets slot 0, which is still held by held_works[0] (epoch 1).
        with self.assertRaisesRegex(RuntimeError, "unreleased zero-copy"):
            group_cast(
                input=x,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                async_op=False,
                zero_copy=True,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=hdict,
            )
        # Critical invariant: failed Phase B must NOT mutate epoch_!
        self.assertEqual(qo_buf.epoch, qo_slots)

        # Release slot 0 once; duplicate release must raise RuntimeError.
        held_works[0].release()
        with self.assertRaisesRegex(RuntimeError, "Duplicate release"):
            held_works[0].release()

        # Retry epoch qo_slots + 1 now succeeds cleanly on slot 0!
        wrap_ep = qo_slots + 1
        w_ep4 = group_cast(
            input=x,
            output=None,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_indices=dst_idxs,
            src_index=src_idx,
            group=self.process_group,
            async_op=False,
            zero_copy=True,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=hdict,
        )
        assert isinstance(w_ep4, GrpCollSymmCastResult)
        got_ep4 = w_ep4.wait_post_process()
        self.assertEqual(w_ep4.epoch, wrap_ep)
        self.assertEqual(w_ep4.slot_idx, 0)
        self.assertEqual(qo_buf.epoch, wrap_ep)
        self._assert_bitwise_match(
            got_ep4, None, ref_outs, None, actual_out, "qo_retry_wrap_epoch"
        )

        # 5. Window growth while zero-copy slots are still in use must raise RuntimeError!
        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            qo_buf.ensure_window_capacity(qo_buf.slot_stride_bytes * 4)
        self.assertEqual(qo_buf.epoch, wrap_ep)

        big_tokens = 512
        big_x = self._make_seeded_tensor(
            (big_tokens, 4, 256), torch.float32, seed=65000 + rank
        )
        big_hdict: dict[str, GrpCollHandle | None] = {
            "group_cast": GrpCollSymmHandle(
                num_tokens=big_tokens,
                num_recv_tokens=big_tokens,
                input_split_sizes_per_rank=[[big_tokens] for _ in range(ws)],
                output_split_sizes_per_rank=[[big_tokens] for _ in range(ws)],
                dst_indices_per_rank=[[[(r + 1) % ws]] for r in range(ws)],
                src_index_per_rank=[[(r - 1) % ws] for r in range(ws)],
            )
        }
        # First release slot 1 so slot 1 itself is free for wrap_ep + 1, while other slots remain in use!
        held_works[1].release()
        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            group_cast(
                input=big_x,
                output=None,
                input_split_sizes=[big_tokens],
                output_split_sizes=[big_tokens],
                dst_indices=[[(rank + 1) % ws]],
                src_index=[(rank - 1) % ws],
                group=self.process_group,
                async_op=False,
                zero_copy=True,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=big_hdict,
            )
        # Epoch must still be wrap_ep after failed growth check!
        self.assertEqual(qo_buf.epoch, wrap_ep)

        # Release remaining held slots across all ranks, then retry collective window growth!
        for rem_w in held_works[2:]:
            rem_w.release()
        w_ep4.release()

        big_rc = SymmCastRouteCase(
            name=f"ws{ws}_big_window_growth",
            world_size=ws,
            input_split_sizes_per_rank=[[big_tokens] for _ in range(ws)],
            output_split_sizes_per_rank=[[big_tokens] for _ in range(ws)],
            dst_indices_per_rank=[[[(r + 1) % ws]] for r in range(ws)],
            src_index_per_rank=[[(r - 1) % ws] for r in range(ws)],
        )
        big_ref_outs, _ = self._run_a2av_reference([big_x], None, big_rc)
        w_ep5 = group_cast(
            input=big_x,
            output=None,
            input_split_sizes=[big_tokens],
            output_split_sizes=[big_tokens],
            dst_indices=[[(rank + 1) % ws]],
            src_index=[(rank - 1) % ws],
            group=self.process_group,
            async_op=False,
            zero_copy=True,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=big_hdict,
        )
        assert isinstance(w_ep5, GrpCollSymmCastResult)
        got_big = w_ep5.wait_post_process()
        self.assertEqual(w_ep5.epoch, wrap_ep + 1)
        self.assertEqual(w_ep5.slot_idx, 1)
        self.assertGreaterEqual(qo_buf.ensure_window_capacity(0), 6 * 1024 * 1024)
        self._assert_bitwise_match(
            got_big, None, big_ref_outs, None, big_tokens, "qo_big_growth_epoch_5"
        )
        w_ep5.release()

    def _run_recreate_async_release_and_handle_regressions(
        self, mixed_case: SymmCastRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast recreate_async_release_and_handle_regressions ws={ws}",
                flush=True,
            )

        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idxs = mixed_case.dst_indices_per_rank[rank]
        src_idx = mixed_case.src_index_per_rank[rank]
        in_tokens = sum(in_splits)
        actual_out = sum(out_splits)
        hdict: dict[str, GrpCollHandle | None] = {}

        # 1. [P1-1] Active zero-copy lease teardown guards + release_buffer -> recreate retired_epoch continuity.
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        ep_before_hold = qo_buf.epoch
        x_hold = self._make_seeded_tensor(
            (in_tokens, 2, 64), torch.bfloat16, seed=70000 + rank
        )
        w_held = group_cast(
            input=x_hold,
            output=None,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_indices=dst_idxs,
            src_index=src_idx,
            group=self.process_group,
            async_op=False,
            zero_copy=True,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=hdict,
        )
        assert isinstance(w_held, GrpCollSymmCastResult)
        w_held.wait_post_process()
        expected_retired_ep = ep_before_hold + 1
        self.assertEqual(qo_buf.epoch, expected_retired_ep)
        self.assertEqual(
            sum(
                qo_buf.native_buffer.is_slot_in_use(s) for s in range(qo_buf.num_slots)
            ),
            1,
        )

        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            grpcoll_buffer_mgr.release_buffer(
                self.process_group, GrpCollBufferName.GroupCastQO
            )
        self.assertTrue(qo_buf.native_buffer.is_slot_in_use(w_held.slot_idx))
        self.assertIs(
            grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupCastQO
            ),
            qo_buf,
        )

        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            grpcoll_buffer_mgr.release_group(self.process_group)
        self.assertIsNotNone(grpcoll_buffer_mgr.get_config(self.process_group))
        self.assertTrue(qo_buf.native_buffer.is_slot_in_use(w_held.slot_idx))

        with self.assertRaisesRegex(RuntimeError, "zero-copy slot lease"):
            qo_buf.context.close()

        w_held.release()
        self.assertEqual(
            sum(
                qo_buf.native_buffer.is_slot_in_use(s) for s in range(qo_buf.num_slots)
            ),
            0,
        )

        ctx_ref = qo_buf.context
        cast_handle = hdict["group_cast"]
        assert isinstance(cast_handle, GrpCollSymmHandle)
        grpcoll_buffer_mgr.release_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        with self.assertRaisesRegex(RuntimeError, "destroyed"):
            qo_buf.group_cast(inputs=[x_hold], handle=cast_handle)

        # Re-attaching with a mismatched num_slots after retiring at epoch > 0 must fail cleanly.
        with self.assertRaisesRegex(RuntimeError, "num_slots"):
            symm.SymmBuffer(ctx_ref, 2, 1)

        recreated_qo = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        self.assertIsNot(recreated_qo, qo_buf)
        self.assertEqual(recreated_qo.epoch, expected_retired_ep)
        self.assertGreater(recreated_qo.slot_stride_bytes, 0)

        # Run recreated_qo.num_slots + 1 epochs (wrapping all slots) with delayed rank-0 sender across CE and TMA
        # so any stale data_ready_epoch or released_from signal would corrupt the output.
        for rec_step in range(recreated_qo.num_slots + 1):
            x_rec = self._make_seeded_tensor(
                (in_tokens, 2, 64),
                torch.float32,
                seed=71000 + rec_step * 97 + rank,
            )
            lse_rec = self._make_seeded_tensor(
                (in_tokens, 4),
                torch.float32,
                seed=72000 + rec_step * 97 + rank,
            )
            ref_rec_x, ref_rec_lse = self._run_a2av_reference(
                [x_rec], lse_rec, mixed_case
            )
            dist.barrier(self.process_group, device_ids=[torch.cuda.current_device()])
            if rank == 0 and ws >= 2:
                torch.cuda._sleep(2_000_000)
            w_rec = group_cast(
                input=x_rec,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                async_op=False,
                cast_lse=True,
                input_lse=lse_rec,
                zero_copy=(rec_step % 2 == 1),
                force_sm_send=(rec_step >= 2),
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=hdict,
            )
            got_rec_x, got_rec_lse = w_rec.wait_post_process()
            self._assert_bitwise_match(
                got_rec_x,
                got_rec_lse,
                ref_rec_x,
                ref_rec_lse,
                actual_out,
                f"recreated_qo/step={rec_step}",
            )
            if isinstance(w_rec, GrpCollSymmCastResult) and w_rec.zero_copy:
                w_rec.release()

        # 2. [P1-2] Immediate async_op=True, zero_copy=True .release() without wait_post_process()
        # across slot wraparound + wrong-device release stream rollback.
        rel_stream = torch.cuda.Stream(device=self.device)
        default_stream = torch.cuda.default_stream(self.device)
        for burst_idx in range(7):
            x_burst = self._make_seeded_tensor(
                (in_tokens, 2, 64),
                torch.bfloat16,
                seed=73000 + burst_idx * 41 + rank,
            )
            if rank == 0 and ws >= 2 and burst_idx < 3:
                torch.cuda._sleep(1_000_000)
            w_burst = group_cast(
                input=x_burst,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                async_op=True,
                zero_copy=True,
                force_sm_send=(burst_idx % 2 == 1),
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=hdict,
            )
            assert isinstance(w_burst, GrpCollSymmCastResult)
            # Release immediately WITHOUT calling w_burst.wait_post_process().
            w_burst.release(stream=default_stream if burst_idx % 2 == 0 else rel_stream)

        x_verify = self._make_seeded_tensor(
            (in_tokens, 2, 64), torch.bfloat16, seed=74500 + rank
        )
        ref_ver_x, _ = self._run_a2av_reference([x_verify], None, mixed_case)
        w_verify = group_cast(
            input=x_verify,
            output=None,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_indices=dst_idxs,
            src_index=src_idx,
            group=self.process_group,
            async_op=True,
            zero_copy=True,
            force_sm_send=True,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=hdict,
        )
        assert isinstance(w_verify, GrpCollSymmCastResult)

        if torch.cuda.device_count() >= 2:
            foreign_dev = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            foreign_stream = torch.cuda.Stream(device=foreign_dev)
            with self.assertRaisesRegex(RuntimeError, "device"):
                w_verify.release(stream=foreign_stream)
            self.assertFalse(w_verify.is_released)
            self.assertTrue(
                recreated_qo.native_buffer.is_slot_in_use(w_verify.slot_idx)
            )

            with self.assertRaisesRegex(RuntimeError, "device"):
                recreated_qo.release_slot(
                    w_verify.slot_idx, w_verify.epoch, stream=foreign_stream
                )
            self.assertTrue(
                recreated_qo.native_buffer.is_slot_in_use(w_verify.slot_idx)
            )

            with self.assertRaises(RuntimeError):
                recreated_qo.native_buffer.release_slot(
                    w_verify.slot_idx,
                    w_verify.epoch,
                    int(foreign_stream.cuda_stream),
                )
            self.assertTrue(
                recreated_qo.native_buffer.is_slot_in_use(w_verify.slot_idx)
            )
            self.assertEqual(
                sum(
                    recreated_qo.native_buffer.is_slot_in_use(s)
                    for s in range(recreated_qo.num_slots)
                ),
                1,
            )

            # With foreign_dev active: stream=None rejects foreign current_stream, whereas
            # wait_post_process() and explicit release(stream=own_default_stream) succeed cleanly.
            own_default_stream = torch.cuda.default_stream(
                recreated_qo.context.device_id
            )
            with torch.cuda.device(foreign_dev):
                with self.assertRaisesRegex(RuntimeError, "device"):
                    w_verify.release()
                self.assertFalse(w_verify.is_released)
                got_ver_x = w_verify.wait_post_process()
                foreign_wait_ev = torch.cuda.Event()
                foreign_wait_ev.record(torch.cuda.current_stream(foreign_dev))
            own_default_stream.wait_event(foreign_wait_ev)
            self._assert_bitwise_match(
                got_ver_x,
                None,
                ref_ver_x,
                None,
                actual_out,
                "immediate_release_followup",
            )
            with torch.cuda.device(foreign_dev):
                w_verify.release(stream=own_default_stream)
            self.assertTrue(w_verify.is_released)
        else:
            got_ver_x = w_verify.wait_post_process()
            self._assert_bitwise_match(
                got_ver_x,
                None,
                ref_ver_x,
                None,
                actual_out,
                "immediate_release_followup",
            )
            w_verify.release()
        self.assertEqual(
            sum(
                recreated_qo.native_buffer.is_slot_in_use(s)
                for s in range(recreated_qo.num_slots)
            ),
            0,
        )

        # 3. [P1-3] split_alignment=2, cached-handle route mismatch rejection, and debug_wait overflow guard.
        sa2_rc = SymmCastRouteCase(
            name=f"ws{ws}_split_alignment_2",
            world_size=ws,
            input_split_sizes_per_rank=[
                [s * 2 for s in sp] for sp in mixed_case.input_split_sizes_per_rank
            ],
            output_split_sizes_per_rank=[
                [s * 2 for s in sp] for sp in mixed_case.output_split_sizes_per_rank
            ],
            dst_indices_per_rank=mixed_case.dst_indices_per_rank,
            src_index_per_rank=mixed_case.src_index_per_rank,
        )
        sa2_in_tokens = in_tokens * 2
        sa2_actual_out = actual_out * 2
        x_sa2 = self._make_seeded_tensor(
            (sa2_in_tokens, 2, 64), torch.bfloat16, seed=76000 + rank
        )
        lse_sa2 = self._make_seeded_tensor(
            (sa2_in_tokens, 4), torch.float32, seed=76500 + rank
        )
        ref_sa2_x, ref_sa2_lse = self._run_a2av_reference([x_sa2], lse_sa2, sa2_rc)
        sa2_hdict: dict[str, GrpCollHandle | None] = {}
        for force_sm in (False, True):
            w_sa2 = group_cast(
                input=x_sa2,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_indices=dst_idxs,
                src_index=src_idx,
                group=self.process_group,
                async_op=False,
                cast_lse=True,
                input_lse=lse_sa2,
                split_alignment=2,
                force_sm_send=force_sm,
                native_grpcoll_handle_dict=sa2_hdict,
            )
            got_sa2_x, got_sa2_lse = w_sa2.wait_post_process()
            self._assert_bitwise_match(
                got_sa2_x,
                got_sa2_lse,
                ref_sa2_x,
                ref_sa2_lse,
                sa2_actual_out,
                f"split_alignment_2/sm={force_sm}",
            )

        # Cached-handle route mismatch raises ValueError; padded capacity refreshes num_recv_tokens in place.
        x_route = self._make_seeded_tensor(
            (4, 2, 64), torch.bfloat16, seed=77000 + rank
        )
        route_hdict: dict[str, GrpCollHandle | None] = {}
        w_route = group_cast(
            input=x_route,
            output=None,
            input_split_sizes=[2, 2],
            output_split_sizes=[2, 2],
            dst_indices=[[rank], [rank]],
            src_index=[rank, rank],
            group=self.process_group,
            async_op=False,
            native_grpcoll_handle_dict=route_hdict,
        )
        w_route.wait_post_process()
        orig_handle = route_hdict["group_cast"]
        assert isinstance(orig_handle, GrpCollSymmHandle)
        self.assertEqual(orig_handle.num_recv_tokens, 4)

        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2],
                dst_indices=[[rank], []],
                src_index=[rank],
                group=self.process_group,
                native_grpcoll_handle_dict=route_hdict,
            )
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_indices=[[rank]],
                src_index=[rank],
                group=self.process_group,
                native_grpcoll_handle_dict=route_hdict,
            )
        self.assertFalse(
            orig_handle.matches_local_cast_route(
                rank=rank,
                world_size=ws,
                num_tokens=4,
                in_splits=[1, 3],
                out_splits=[1, 3],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
            )
        )
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route[:2],
                output=None,
                input_split_sizes=[1, 1],
                output_split_sizes=[1, 1],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
                group=self.process_group,
                native_grpcoll_handle_dict=route_hdict,
            )

        padded_buf = torch.empty((8, 2, 64), dtype=torch.bfloat16, device=self.device)
        lse_route = self._make_seeded_tensor((4, 3), torch.float32, seed=77500 + rank)
        w_padded_reuse = group_cast(
            input=x_route,
            output=padded_buf,
            input_split_sizes=[2, 2],
            output_split_sizes=[2, 2],
            dst_indices=[[rank], [rank]],
            src_index=[rank, rank],
            group=self.process_group,
            async_op=False,
            cast_lse=True,
            input_lse=lse_route,
            output_lse=None,
            native_grpcoll_handle_dict=route_hdict,
        )
        got_px, got_plse = w_padded_reuse.wait_post_process()
        self.assertIs(route_hdict["group_cast"], orig_handle)
        self.assertEqual(orig_handle.num_recv_tokens, 8)
        self.assertEqual(got_px.size(0), 8)
        self.assertEqual(got_plse.size(0), 8)
        self.assertTrue(torch.equal(padded_buf[:4], x_route))
        self.assertTrue(torch.equal(got_plse[:4], lse_route))

        # In-place mutation of handle public lists (or clearing them) must preserve the immutable
        # snapshot and raise ValueError on cached reuse, and a failed cast must leave handle_dict empty.
        mut_dst = [[rank], [rank]]
        mut_hdict: dict[str, GrpCollHandle | None] = {}
        group_cast(
            input=x_route,
            output=None,
            input_split_sizes=[2, 2],
            output_split_sizes=[2, 2],
            dst_indices=mut_dst,
            src_index=[rank, rank],
            group=self.process_group,
            async_op=False,
            native_grpcoll_handle_dict=mut_hdict,
        ).wait_post_process()
        cached_mut_h = mut_hdict["group_cast"]
        assert isinstance(cached_mut_h, GrpCollSymmHandle)
        cached_mut_h.dst_indices_per_rank[rank][1].clear()
        self.assertEqual(
            cached_mut_h.snapshot_cast_routing_tables()[2][rank], [[rank], [rank]]
        )
        self.assertFalse(
            cached_mut_h.matches_local_cast_route(
                rank=rank,
                world_size=ws,
                num_tokens=4,
                in_splits=[2, 2],
                out_splits=[2, 2],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
            )
        )
        cached_mut_h.dst_indices_per_rank[rank].pop()
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2, 2],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
                group=self.process_group,
                native_grpcoll_handle_dict=mut_hdict,
            )
        cached_mut_h.dst_indices_per_rank.clear()
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2, 2],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
                group=self.process_group,
                native_grpcoll_handle_dict=mut_hdict,
            )

        fail_hdict: dict[str, GrpCollHandle | None] = {}
        bad_tb_route = torch.zeros((4, 1, 3), dtype=torch.bfloat16, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "divisible by 16"):
            group_cast(
                input=bad_tb_route,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2, 2],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
                group=self.process_group,
                native_grpcoll_handle_dict=fail_hdict,
            )
        self.assertEqual(fail_hdict, {})

        # Direct C++ debug_wait_timeout_ms overflow guard without mutating epoch.
        overflow_plan = symm.compile_group_cast_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=orig_handle.input_split_sizes_per_rank,
            output_split_sizes_per_rank=orig_handle.output_split_sizes_per_rank,
            dst_indices_per_rank=orig_handle.dst_indices_per_rank,
            src_index_per_rank=orig_handle.src_index_per_rank,
            input_tb=[256],
        )
        ep_before_overflow = recreated_qo.epoch
        with self.assertRaisesRegex(RuntimeError, "debug_wait_timeout_ms"):
            recreated_qo.native_buffer.group_cast(
                inputs=[x_route],
                plan=overflow_plan,
                debug_wait_timeout_ms=(1 << 58),
            )
        self.assertEqual(recreated_qo.epoch, ep_before_overflow)

    def _run_sync_single_stream_fast_path_and_stream_switching(
        self,
        mixed_case: SymmCastRouteCase,
        asym_case: SymmCastRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_cast sync_single_stream_and_stream_switching ws={ws}",
                flush=True,
            )

        s1 = torch.cuda.Stream(device=self.device)
        s2 = torch.cuda.Stream(device=self.device)
        default_s = torch.cuda.default_stream(self.device)

        # Exercise > 4 * num_slots (16 epochs) of rapid stream-switching across sync on s1 ->
        # release on s2 -> async on s1 -> release on default_stream 0 -> sync on default_stream 0
        # (both zero_copy=True and zero_copy=False, with in-kernel Phase D & F watchdog enabled)
        # across mixed multicast and asymmetric 0-sender / 0-receiver routes.
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for rc in (mixed_case, asym_case):
                in_splits = rc.input_split_sizes_per_rank[rank]
                out_splits = rc.output_split_sizes_per_rank[rank]
                dst_idxs = rc.dst_indices_per_rank[rank]
                src_idx = rc.src_index_per_rank[rank]
                in_tok = sum(in_splits)
                actual_out = sum(out_splits)
                hdict: dict[str, GrpCollHandle | None] = {}

                epoch_data: list[
                    tuple[
                        torch.Tensor,
                        torch.Tensor,
                        list[torch.Tensor],
                        torch.Tensor | None,
                    ]
                ] = []
                for ep in range(16):
                    x_ep = self._make_seeded_tensor(
                        (in_tok, 2, 64),
                        torch.bfloat16,
                        seed=81000 + ep * 37 + rank,
                    )
                    l_ep = self._make_seeded_tensor(
                        (in_tok, 5),
                        torch.float32,
                        seed=82000 + ep * 37 + rank,
                    )
                    ref_x, ref_l = self._run_a2av_reference([x_ep], l_ep, rc)
                    epoch_data.append((x_ep, l_ep, ref_x, ref_l))

                s1.wait_stream(default_s)
                s2.wait_stream(default_s)

                for ep, (x_ep, l_ep, ref_x, ref_l) in enumerate(epoch_data):
                    mode = ep % 4
                    if mode == 0:
                        # Sync zero_copy=True on s1, consumed and released on s2.
                        s1.wait_stream(default_s)
                        with torch.cuda.stream(s1):
                            w = group_cast(
                                input=x_ep,
                                output=None,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_indices=dst_idxs,
                                src_index=src_idx,
                                group=self.process_group,
                                async_op=False,
                                cast_lse=True,
                                input_lse=l_ep,
                                zero_copy=True,
                                force_sm_send=True,
                                native_grpcoll_handle_dict=hdict,
                            )
                            assert isinstance(w, GrpCollSymmCastResult)
                            gx, gl = w.wait_post_process()
                            s2.wait_stream(s1)
                        with torch.cuda.stream(s2):
                            gx_copy = gx.clone()
                            gl_copy = gl.clone()
                            w.release(stream=s2)
                        default_s.wait_stream(s2)
                        self._assert_bitwise_match(
                            gx_copy,
                            gl_copy,
                            ref_x,
                            ref_l,
                            actual_out,
                            f"sync_switch/{rc.name}/ep={ep}/m0",
                        )
                    elif mode == 1:
                        # Async zero_copy=True issued on s1, waited and released on default_stream 0.
                        s1.wait_stream(default_s)
                        with torch.cuda.stream(s1):
                            w = group_cast(
                                input=x_ep,
                                output=None,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_indices=dst_idxs,
                                src_index=src_idx,
                                group=self.process_group,
                                async_op=True,
                                cast_lse=True,
                                input_lse=l_ep,
                                zero_copy=True,
                                force_sm_send=True,
                                native_grpcoll_handle_dict=hdict,
                            )
                        assert isinstance(w, GrpCollSymmCastResult)
                        with torch.cuda.stream(default_s):
                            gx, gl = w.wait_post_process()
                            gx_copy = gx.clone()
                            gl_copy = gl.clone()
                            w.release(stream=default_s)
                        self._assert_bitwise_match(
                            gx_copy,
                            gl_copy,
                            ref_x,
                            ref_l,
                            actual_out,
                            f"sync_switch/{rc.name}/ep={ep}/m1",
                        )
                    elif mode == 2:
                        # Sync zero_copy=False on default_stream 0.
                        with torch.cuda.stream(default_s):
                            w = group_cast(
                                input=x_ep,
                                output=None,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_indices=dst_idxs,
                                src_index=src_idx,
                                group=self.process_group,
                                async_op=False,
                                cast_lse=True,
                                input_lse=l_ep,
                                zero_copy=False,
                                force_sm_send=True,
                                native_grpcoll_handle_dict=hdict,
                            )
                            gx, gl = w.wait_post_process()
                        self._assert_bitwise_match(
                            gx,
                            gl,
                            ref_x,
                            ref_l,
                            actual_out,
                            f"sync_switch/{rc.name}/ep={ep}/m2",
                        )
                    else:
                        # Sync zero_copy=True on s2, released on s2.
                        s2.wait_stream(default_s)
                        with torch.cuda.stream(s2):
                            w = group_cast(
                                input=x_ep,
                                output=None,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_indices=dst_idxs,
                                src_index=src_idx,
                                group=self.process_group,
                                async_op=False,
                                cast_lse=True,
                                input_lse=l_ep,
                                zero_copy=True,
                                force_sm_send=True,
                                native_grpcoll_handle_dict=hdict,
                            )
                            assert isinstance(w, GrpCollSymmCastResult)
                            gx, gl = w.wait_post_process()
                            gx_copy = gx.clone()
                            gl_copy = gl.clone()
                            w.release(stream=s2)
                        default_s.wait_stream(s2)
                        self._assert_bitwise_match(
                            gx_copy,
                            gl_copy,
                            ref_x,
                            ref_l,
                            actual_out,
                            f"sync_switch/{rc.name}/ep={ep}/m3",
                        )

        torch.cuda.synchronize(self.device)

    def _execute_full_symm_cast_suite(self) -> None:
        ws = self.world_size
        if self.rank == 0:
            print(
                f"[RUNNING] TestSymmGroupCastWs{ws} full_symm_group_cast_suite ws={ws}",
                flush=True,
            )

        route_cases = generate_symm_cast_route_cases(ws)
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"
        ):
            self._run_route_and_dtype_matrix(route_cases)
            self._run_lse_heads_and_unaligned_4b_fallback(route_cases[2])
            self._run_zero_copy_multi_epoch_and_streams(route_cases[2])
            self._run_barrier_watchdog_and_sync_debug(route_cases[0], route_cases[2])
            self._run_negative_contracts_and_slot_lifecycle(route_cases[2])
            self._run_recreate_async_release_and_handle_regressions(route_cases[2])
            self._run_sync_single_stream_fast_path_and_stream_switching(
                route_cases[2], route_cases[3]
            )

        dist.barrier(device_ids=[torch.cuda.current_device()])
        if self.rank == 0:
            print(
                f"[PASSED] TestSymmGroupCastWs{ws} full_symm_group_cast_suite ws={ws}",
                flush=True,
            )


class TestSymmGroupCastWs1(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws1(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs2(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws2(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs3(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 3

    @skip_if_lt_x_gpu(3)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws3(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs4(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws4(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs5(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 5

    @skip_if_lt_x_gpu(5)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws5(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs6(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws6(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs7(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 7

    @skip_if_lt_x_gpu(7)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws7(self) -> None:
        self._execute_full_symm_cast_suite()


class TestSymmGroupCastWs8(TestSymmGroupCastBase):
    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_cast_ws8(self) -> None:
        self._execute_full_symm_cast_suite()


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestSymmGroupReduceBase(LoopbackTcpStoreMixin, DistTestBase):
    """Comprehensive ws = 1..8 symmetric-memory dual-stream group_reduce test suite."""

    timeout: int = 900

    def init_pg(self) -> None:
        super().init_pg()
        grpcoll_buffer_mgr.initialize(group=self.process_group, config=GrpCollConfig())

    def destroy_pg(self) -> None:
        if getattr(self, "intra_group", None) is not None:
            grpcoll_buffer_mgr.release_group(self.intra_group)
        grpcoll_buffer_mgr.release_group(self.process_group)
        super().destroy_pg()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    @property
    def world_size(self) -> int:
        return 1

    def _make_seeded_tensor(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        seed: int,
    ) -> torch.Tensor:
        if shape[0] == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        # Scale and shift by non-dyadic rationals so float32 -> bf16/fp16 exercises non-integer rounding.
        raw = torch.randn(shape, dtype=torch.float64, device=self.device, generator=gen)
        scaled = raw * 1.37109375 + 0.193359375
        return scaled.to(dtype)

    def _make_unaligned_lse_slice(
        self,
        num_tokens: int,
        num_heads: int,
        lse_dtype: torch.dtype,
        seed: int,
    ) -> torch.Tensor:
        total_elems = 1 + num_tokens * num_heads
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        raw = torch.randn(
            (total_elems,), dtype=lse_dtype, device=self.device, generator=gen
        )
        sliced = raw[1:].view(num_tokens, num_heads)
        if num_tokens > 0:
            expected_rem = 4 if lse_dtype == torch.float32 else 8
            self.assertEqual(sliced.data_ptr() % 16, expected_rem)
        self.assertTrue(sliced.is_contiguous())
        return sliced

    def _run_a2av_reduce_reference(
        self,
        inputs: list[torch.Tensor],
        init_outputs: list[torch.Tensor],
        input_lse: torch.Tensor | None,
        init_output_lse: torch.Tensor | None,
        reduce_op: GroupReduceOp,
        route_case: SymmReduceRouteCase,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        ws = self.world_size
        rank = self.rank
        in_splits, dst_idx = strip_right_padded_input_splits(
            route_case.input_split_sizes_per_rank[rank],
            route_case.dst_index_per_rank[rank],
            ws,
        )
        out_splits = route_case.output_split_sizes_per_rank[rank]
        src_idxs = [sorted(set(s)) for s in route_case.src_indices_per_rank[rank]]
        actual_in_tokens = sum(in_splits)
        actual_out_tokens = sum(out_splits)

        ref_outputs: list[torch.Tensor] = []
        ref_lse: torch.Tensor | None = None
        for g_idx, (x_g, out_init_g) in enumerate(zip(inputs, init_outputs)):
            x_slice = x_g[:actual_in_tokens].contiguous()
            out_buf = out_init_g[:actual_out_tokens].contiguous().clone()
            if reduce_op == "lse":
                assert input_lse is not None and init_output_lse is not None
                in_lse_slice = input_lse[:actual_in_tokens].contiguous()
                out_lse_buf = init_output_lse[:actual_out_tokens].contiguous().clone()
                ref_w = a2av_group_reduce_impl(
                    input=x_slice,
                    output=out_buf,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=False,
                    reduce_op="lse",
                    acc_reduce=True,
                    input_lse=in_lse_slice,
                    output_lse=out_lse_buf,
                    deterministic=True,
                )
                got_g, got_lse = ref_w.wait_post_process(out_buf, out_lse_buf)
                ref_outputs.append(got_g)
                if g_idx == 0:
                    ref_lse = got_lse
            else:
                ref_w = a2av_group_reduce_impl(
                    input=x_slice,
                    output=out_buf,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=False,
                    reduce_op=reduce_op,
                    acc_reduce=True,
                    deterministic=True,
                )
                got_g = ref_w.wait_post_process(out_buf)
                ref_outputs.append(got_g)

        return ref_outputs, ref_lse

    def _run_exact_reduce_reference(
        self,
        inputs: list[torch.Tensor],
        init_outputs: list[torch.Tensor] | None,
        input_lse: torch.Tensor | None,
        init_output_lse: torch.Tensor | None,
        reduce_op: GroupReduceOp,
        acc_reduce: bool,
        comm_dtype: torch.dtype | None,
        route_case: SymmReduceRouteCase,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        ws = self.world_size
        rank = self.rank
        num_groups = len(inputs)
        in_dtype = inputs[0].dtype
        eff_comm_dtype = in_dtype if comm_dtype is None else comm_dtype
        out_dtype = init_outputs[0].dtype if init_outputs is not None else in_dtype

        in_splits, dst_idx = strip_right_padded_input_splits(
            route_case.input_split_sizes_per_rank[rank],
            route_case.dst_index_per_rank[rank],
            ws,
        )
        actual_in = sum(in_splits)
        staged_groups_cpu = [x_g[:actual_in].to(eff_comm_dtype).cpu() for x_g in inputs]
        staged_lse_cpu = (
            input_lse[:actual_in].cpu()
            if reduce_op == "lse" and input_lse is not None
            else None
        )

        local_payload = (in_splits, dst_idx, staged_groups_cpu, staged_lse_cpu)
        if ws == 1:
            gathered: list[Any] = [local_payload]
        else:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_payload, group=self.process_group)

        # Build FIFO token stream sent to `rank` from each `src_rank` so heterogeneous
        # sender/owner split granularities slice cleanly by token count.
        incoming_groups: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(num_groups)] for _ in range(ws)
        ]
        incoming_lse: list[list[torch.Tensor]] = [[] for _ in range(ws)]
        for src_rank in range(ws):
            s_in_splits, s_dst_idx, s_groups_cpu, s_lse_cpu = gathered[src_rank]
            cursor = 0
            for sz, dst in zip(s_in_splits, s_dst_idx):
                if sz > 0 and dst == rank:
                    for g in range(num_groups):
                        incoming_groups[src_rank][g].append(
                            s_groups_cpu[g][cursor : cursor + sz].to(self.device)
                        )
                    if s_lse_cpu is not None:
                        incoming_lse[src_rank].append(
                            s_lse_cpu[cursor : cursor + sz].to(self.device)
                        )
                cursor += sz

        incoming_group_streams: list[list[torch.Tensor | None]] = [
            [
                (
                    torch.cat(incoming_groups[src_rank][g], dim=0)
                    if incoming_groups[src_rank][g]
                    else None
                )
                for g in range(num_groups)
            ]
            for src_rank in range(ws)
        ]
        incoming_lse_streams: list[torch.Tensor | None] = [
            (
                torch.cat(incoming_lse[src_rank], dim=0)
                if incoming_lse[src_rank]
                else None
            )
            for src_rank in range(ws)
        ]

        out_splits = route_case.output_split_sizes_per_rank[rank]
        src_lists = route_case.src_indices_per_rank[rank]
        actual_out = sum(out_splits)
        trailing_shapes = [tuple(x_g.shape[1:]) for x_g in inputs]

        acc_dtype = (
            torch.float64
            if (out_dtype == torch.float64 or eff_comm_dtype == torch.float64)
            else torch.float32
        )
        ref_outputs = [
            torch.empty(
                (actual_out, *trailing_shapes[g]), dtype=out_dtype, device=self.device
            )
            for g in range(num_groups)
        ]
        ref_lse: torch.Tensor | None = None
        if reduce_op == "lse":
            assert input_lse is not None
            lse_dtype = input_lse.dtype
            lse_math_dtype = (
                torch.float64
                if (acc_dtype == torch.float64 or lse_dtype == torch.float64)
                else torch.float32
            )
            ref_lse = torch.empty(
                (actual_out, int(input_lse.size(1))),
                dtype=lse_dtype,
                device=self.device,
            )

        src_tok_cursors = [0] * ws
        out_cursor = 0
        for sz, srcs in zip(out_splits, src_lists):
            if sz == 0:
                continue
            sorted_srcs = sorted(set(srcs))
            s = out_cursor
            e = out_cursor + sz
            out_cursor = e

            if acc_reduce and len(sorted_srcs) == 0:
                assert init_outputs is not None
                for g in range(num_groups):
                    ref_outputs[g][s:e].copy_(init_outputs[g][s:e])
                if reduce_op == "lse":
                    assert ref_lse is not None and init_output_lse is not None
                    ref_lse[s:e].copy_(init_output_lse[s:e])
                continue

            if reduce_op in ("sum", "avg"):
                for g in range(num_groups):
                    if acc_reduce:
                        assert init_outputs is not None
                        acc = init_outputs[g][s:e].to(acc_dtype)
                    else:
                        acc = torch.zeros(
                            (sz, *trailing_shapes[g]),
                            dtype=acc_dtype,
                            device=self.device,
                        )
                    for src_rank in sorted_srcs:
                        tok_off = src_tok_cursors[src_rank]
                        stream_g = incoming_group_streams[src_rank][g]
                        assert stream_g is not None
                        acc = acc + stream_g[tok_off : tok_off + sz].to(acc_dtype)
                    if reduce_op == "avg":
                        cnt = (1 if acc_reduce else 0) + len(sorted_srcs)
                        if cnt > 1:
                            denom_t = torch.tensor(
                                float(cnt), dtype=acc_dtype, device=self.device
                            )
                            acc = acc / denom_t
                    ref_outputs[g][s:e].copy_(acc.to(out_dtype))
                for src_rank in sorted_srcs:
                    src_tok_cursors[src_rank] += sz
            else:
                assert ref_lse is not None and input_lse is not None
                num_heads = int(input_lse.size(1))
                if acc_reduce:
                    assert init_outputs is not None and init_output_lse is not None
                    cur_lse = init_output_lse[s:e].to(lse_math_dtype)
                    cur_outs = [
                        init_outputs[g][s:e].to(acc_dtype) for g in range(num_groups)
                    ]
                else:
                    cur_lse = torch.full(
                        (sz, num_heads),
                        float("-inf"),
                        dtype=lse_math_dtype,
                        device=self.device,
                    )
                    cur_outs = [
                        torch.zeros(
                            (sz, *trailing_shapes[g]),
                            dtype=acc_dtype,
                            device=self.device,
                        )
                        for g in range(num_groups)
                    ]

                for src_rank in sorted_srcs:
                    tok_off = src_tok_cursors[src_rank]
                    src_tok_cursors[src_rank] = tok_off + sz
                    lse_stream = incoming_lse_streams[src_rank]
                    assert lse_stream is not None
                    inp_l = lse_stream[tok_off : tok_off + sz].to(lse_math_dtype)
                    mn = torch.minimum(inp_l, cur_lse)
                    mx = torch.maximum(inp_l, cur_lse)
                    se = torch.exp(mn - mx)
                    se = torch.where(torch.isnan(se), torch.zeros_like(se), se)
                    red_l = mx + torch.log1p(se)
                    ow = torch.exp(cur_lse - red_l)
                    ow = torch.where(torch.isnan(ow), torch.zeros_like(ow), ow)
                    iw = torch.exp(inp_l - red_l)
                    iw = torch.where(torch.isnan(iw), torch.zeros_like(iw), iw)
                    ow_acc = ow.unsqueeze(-1).to(acc_dtype)
                    iw_acc = iw.unsqueeze(-1).to(acc_dtype)
                    zero_ow = ow_acc == 0
                    zero_iw = iw_acc == 0
                    for g in range(num_groups):
                        stream_g = incoming_group_streams[src_rank][g]
                        assert stream_g is not None
                        inp_x = stream_g[tok_off : tok_off + sz].to(acc_dtype)
                        safe_o = torch.where(
                            zero_ow, torch.zeros_like(cur_outs[g]), cur_outs[g]
                        )
                        safe_i = torch.where(zero_iw, torch.zeros_like(inp_x), inp_x)
                        cur_outs[g] = torch.addcmul(iw_acc * safe_i, ow_acc, safe_o)
                    cur_lse = red_l

                for g in range(num_groups):
                    ref_outputs[g][s:e].copy_(cur_outs[g].to(out_dtype))
                ref_lse[s:e].copy_(cur_lse.to(ref_lse.dtype))

        return ref_outputs, ref_lse

    def _assert_reduce_match(
        self,
        got_outputs: torch.Tensor | list[torch.Tensor],
        got_lse: torch.Tensor | None,
        ref_outputs: list[torch.Tensor],
        ref_lse: torch.Tensor | None,
        actual_out_tokens: int,
        context: str,
        bitwise: bool = True,
        atol: float = 1e-2,
        rtol: float = 1e-2,
        lse_atol: float = 1e-5,
        lse_rtol: float = 1e-5,
    ) -> None:
        got_list = wrap_to_list(got_outputs)
        self.assertEqual(len(got_list), len(ref_outputs), msg=context)
        for g_idx, (got_g, ref_g) in enumerate(zip(got_list, ref_outputs)):
            got_slice = got_g[:actual_out_tokens]
            self.assertEqual(
                got_slice.shape, ref_g.shape, msg=f"{context} group={g_idx}"
            )
            self.assertEqual(
                got_slice.dtype, ref_g.dtype, msg=f"{context} group={g_idx}"
            )
            if bitwise:
                max_diff = (
                    (got_slice.double() - ref_g.double()).abs().max().item()
                    if got_slice.numel() > 0
                    else 0.0
                )
                self.assertTrue(
                    torch.equal(got_slice, ref_g)
                    and torch.equal(
                        got_slice.contiguous().view(torch.uint8),
                        ref_g.contiguous().view(torch.uint8),
                    ),
                    msg=(
                        f"Bitwise mismatch in {context} group={g_idx} "
                        f"on rank={self.rank}: max_diff={max_diff}"
                    ),
                )
            else:
                assert_close(
                    got_slice,
                    ref_g,
                    atol=atol,
                    rtol=rtol,
                    test_case=f"{context}/group={g_idx}",
                )
        if ref_lse is not None:
            assert got_lse is not None
            got_lse_slice = got_lse[:actual_out_tokens]
            self.assertEqual(got_lse_slice.shape, ref_lse.shape, msg=f"{context} lse")
            self.assertEqual(got_lse_slice.dtype, ref_lse.dtype, msg=f"{context} lse")
            if bitwise:
                self.assertTrue(
                    torch.equal(got_lse_slice, ref_lse)
                    and torch.equal(
                        got_lse_slice.contiguous().view(torch.uint8),
                        ref_lse.contiguous().view(torch.uint8),
                    ),
                    msg=f"Bitwise LSE mismatch in {context} on rank={self.rank}",
                )
            else:
                assert_close(
                    got_lse_slice,
                    ref_lse,
                    atol=lse_atol,
                    rtol=lse_rtol,
                    test_case=f"{context}/lse",
                )
        else:
            self.assertIsNone(got_lse, msg=context)

    def _run_fp64_bitwise_match_vs_a2av(
        self, route_cases: list[SymmReduceRouteCase]
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce fp64_bitwise_match_vs_a2av ws={ws} cases={len(route_cases)}",
                flush=True,
            )

        op_specs: list[tuple[GroupReduceOp, torch.dtype | None, int]] = [
            ("sum", None, 1),
            ("sum", None, 3),
            ("avg", None, 1),
            ("avg", None, 2),
            ("lse", torch.float32, 1),
            ("lse", torch.float64, 2),
        ]

        # Shape (tokens, 8, 16) in float64 is 1024 B/token (> 290 KiB on coalesced_multi_chunk)
        # while keeping head_dim=16 so a2av's Triton range_lse_reduce_kernel uses N_BLOCK=1.
        fp64_heads = 8
        fp64_head_dim = 16

        for rc_idx, rc in enumerate(route_cases):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idx = rc.dst_index_per_rank[rank]
            src_idxs = rc.src_indices_per_rank[rank]
            actual_in = sum(in_splits)
            actual_out = sum(out_splits)
            padded_in = (
                rc.padded_input_seqlen_per_rank[rank]
                if rc.padded_input_seqlen_per_rank is not None
                else actual_in
            )
            padded_out = actual_out + (
                4 if rc.padded_input_seqlen_per_rank is not None else 0
            )

            for spec_idx, (reduce_op, lse_dtype, num_groups) in enumerate(op_specs):
                if rank == 0:
                    print(
                        f"[RUNNING] symm_group_reduce ws={ws} route={rc.name} "
                        f"op={reduce_op} lse_dtype={lse_dtype} groups={num_groups}",
                        flush=True,
                    )

                inputs: list[torch.Tensor] = []
                for g in range(num_groups):
                    x_valid = self._make_seeded_tensor(
                        (actual_in, fp64_heads, fp64_head_dim),
                        torch.float64,
                        seed=100000 + rc_idx * 400 + spec_idx * 40 + rank * 5 + g,
                    )
                    if padded_in > actual_in:
                        tail = torch.full(
                            (padded_in - actual_in, fp64_heads, fp64_head_dim),
                            float("nan"),
                            dtype=torch.float64,
                            device=self.device,
                        )
                        x_valid = torch.cat([x_valid, tail], dim=0)
                    inputs.append(x_valid)

                init_outs = [
                    self._make_seeded_tensor(
                        (actual_out, fp64_heads, fp64_head_dim),
                        torch.float64,
                        seed=110000 + rc_idx * 400 + spec_idx * 40 + rank * 5 + g,
                    )
                    for g in range(num_groups)
                ]

                in_lse: torch.Tensor | None = None
                init_out_lse: torch.Tensor | None = None
                if lse_dtype is not None:
                    in_lse = self._make_seeded_tensor(
                        (actual_in, fp64_heads),
                        lse_dtype,
                        seed=120000 + rc_idx * 400 + spec_idx * 40 + rank,
                    )
                    if padded_in > actual_in:
                        lse_tail = torch.full(
                            (padded_in - actual_in, fp64_heads),
                            float("nan"),
                            dtype=lse_dtype,
                            device=self.device,
                        )
                        in_lse = torch.cat([in_lse, lse_tail], dim=0)
                    init_out_lse = self._make_seeded_tensor(
                        (actual_out, fp64_heads),
                        lse_dtype,
                        seed=130000 + rc_idx * 400 + spec_idx * 40 + rank,
                    )

                ref_outs, ref_lse = self._run_a2av_reduce_reference(
                    inputs=inputs,
                    init_outputs=init_outs,
                    input_lse=in_lse,
                    init_output_lse=init_out_lse,
                    reduce_op=reduce_op,
                    route_case=rc,
                )
                exact_outs: list[torch.Tensor] | None = None
                exact_lse: torch.Tensor | None = None
                if reduce_op == "lse":
                    exact_outs, exact_lse = self._run_exact_reduce_reference(
                        inputs=inputs,
                        init_outputs=init_outs,
                        input_lse=in_lse,
                        init_output_lse=init_out_lse,
                        reduce_op="lse",
                        acc_reduce=True,
                        comm_dtype=torch.float64,
                        route_case=rc,
                    )

                hdict: dict[str, GrpCollHandle | None] = {}
                sentinel = -77.0
                ce_got_list: list[torch.Tensor] | None = None
                ce_got_lse: torch.Tensor | None = None
                for force_sm in (False, True):
                    out_bufs: list[torch.Tensor] = []
                    for g in range(num_groups):
                        if padded_out > actual_out:
                            pad_tail = torch.full(
                                (padded_out - actual_out, fp64_heads, fp64_head_dim),
                                sentinel,
                                dtype=torch.float64,
                                device=self.device,
                            )
                            out_bufs.append(
                                torch.cat([init_outs[g].clone(), pad_tail], dim=0)
                            )
                        else:
                            out_bufs.append(init_outs[g].clone())

                    out_lse_buf: torch.Tensor | None = None
                    if init_out_lse is not None and lse_dtype is not None:
                        if padded_out > actual_out:
                            lse_pad = torch.full(
                                (padded_out - actual_out, fp64_heads),
                                sentinel,
                                dtype=lse_dtype,
                                device=self.device,
                            )
                            out_lse_buf = torch.cat(
                                [init_out_lse.clone(), lse_pad], dim=0
                            )
                        else:
                            out_lse_buf = init_out_lse.clone()

                    w = group_reduce(
                        input=inputs[0] if num_groups == 1 else inputs,
                        output=out_bufs[0] if num_groups == 1 else out_bufs,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_index=dst_idx,
                        src_indices=src_idxs,
                        group=self.process_group,
                        async_op=force_sm,
                        reduce_op=reduce_op,
                        acc_reduce=True,
                        input_lse=in_lse,
                        output_lse=out_lse_buf,
                        force_sm_send=force_sm,
                        deterministic=True,
                        native_grpcoll_handle_dict=hdict,
                    )
                    got = w.wait_post_process()
                    got_x, got_lse = got if reduce_op == "lse" else (got, None)
                    ctx_label = (
                        f"fp64_a2av/{rc.name}/{reduce_op}"
                        f"/lse={lse_dtype}/g={num_groups}/sm={force_sm}"
                    )
                    if reduce_op == "lse":
                        assert exact_outs is not None
                        self._assert_reduce_match(
                            got_x,
                            got_lse,
                            exact_outs,
                            exact_lse,
                            actual_out,
                            f"{ctx_label}/exact_ieee",
                            bitwise=True,
                        )
                        # CUDA ::exp(double) vs Triton LLVM tl.exp(double) has <= 1 ULP libm difference.
                        self._assert_reduce_match(
                            got_x,
                            got_lse,
                            ref_outs,
                            ref_lse,
                            actual_out,
                            ctx_label,
                            bitwise=False,
                            atol=1e-14,
                            rtol=1e-14,
                            lse_atol=1e-14,
                            lse_rtol=1e-14,
                        )
                    else:
                        self._assert_reduce_match(
                            got_x,
                            got_lse,
                            ref_outs,
                            ref_lse,
                            actual_out,
                            ctx_label,
                            bitwise=True,
                        )
                    if not force_sm:
                        ce_got_list = [
                            t[:actual_out].clone() for t in wrap_to_list(got_x)
                        ]
                        ce_got_lse = (
                            got_lse[:actual_out].clone()
                            if got_lse is not None
                            else None
                        )
                    else:
                        assert ce_got_list is not None
                        self._assert_reduce_match(
                            got_x,
                            got_lse,
                            ce_got_list,
                            ce_got_lse,
                            actual_out,
                            f"{ctx_label}/ce_vs_sm",
                            bitwise=True,
                        )
                    if padded_out > actual_out:
                        for g_buf in out_bufs:
                            self.assertTrue(
                                torch.all(g_buf[actual_out:] == sentinel).item(),
                                msg="Right-padded reduce output tail was overwritten",
                            )
                        if out_lse_buf is not None:
                            self.assertTrue(
                                torch.all(out_lse_buf[actual_out:] == sentinel).item(),
                                msg="Right-padded reduce output_lse tail was overwritten",
                            )

                # Verify ascending-src_rank reduction order invariance when src_indices is reversed.
                if ws >= 2 and rc_idx == 2 and reduce_op == "sum" and num_groups == 1:
                    rev_out = init_outs[0].clone()
                    rev_srcs = [list(reversed(s)) for s in src_idxs]
                    got_rev = group_reduce(
                        input=inputs[0],
                        output=rev_out,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_index=dst_idx,
                        src_indices=rev_srcs,
                        group=self.process_group,
                        async_op=False,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=True,
                    ).wait_post_process()
                    self._assert_reduce_match(
                        got_rev,
                        None,
                        ref_outs,
                        None,
                        actual_out,
                        f"fp64_rev_src_order/{rc.name}",
                        bitwise=True,
                    )

    def _run_mixed_comm_dtype_and_rounding_matrix(
        self,
        mixed_case: SymmReduceRouteCase,
        coalesced_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce mixed_comm_dtype_and_rounding_matrix ws={ws}",
                flush=True,
            )

        dtype_pairs: list[tuple[torch.dtype, torch.dtype, int]] = [
            (torch.float32, torch.bfloat16, 1),
            (torch.float32, torch.float16, 2),
            (torch.bfloat16, torch.float16, 1),
            (torch.float16, torch.bfloat16, 3),
            (torch.float64, torch.float32, 1),
            (torch.float64, torch.bfloat16, 2),
            (torch.float64, torch.float16, 1),
            (torch.bfloat16, torch.float32, 2),
            (torch.bfloat16, torch.bfloat16, 3),
            (torch.float16, torch.float16, 1),
            (torch.float32, torch.float32, 2),
        ]

        for rc in (mixed_case, coalesced_case):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idx = rc.dst_index_per_rank[rank]
            src_idxs = rc.src_indices_per_rank[rank]
            in_tokens = sum(in_splits)
            out_tokens = sum(out_splits)
            hdict: dict[str, GrpCollHandle | None] = {}

            for pair_idx, (dtype, comm_dtype, num_groups) in enumerate(dtype_pairs):
                # For coalesced_case (>64KiB), focus on mixed/equal-width cast pairs for multi-chunk reduce_cast_send.
                if (
                    rc is coalesced_case
                    and dtype == comm_dtype
                    and dtype != torch.bfloat16
                ):
                    continue

                is_exact_bitwise_pair = not (
                    dtype == torch.float64
                    and comm_dtype in (torch.bfloat16, torch.float16)
                )

                inputs = [
                    self._make_seeded_tensor(
                        (in_tokens, 4, 64),
                        dtype,
                        seed=200000 + pair_idx * 50 + rank * 5 + g,
                    )
                    for g in range(num_groups)
                ]
                in_lse = self._make_seeded_tensor(
                    (in_tokens, 4),
                    torch.float32,
                    seed=210000 + pair_idx * 50 + rank,
                )

                for reduce_op in ("sum", "avg", "lse"):
                    if rc is coalesced_case and reduce_op == "avg":
                        continue
                    for acc_reduce in (True, False):
                        init_outs = (
                            [
                                self._make_seeded_tensor(
                                    (out_tokens, 4, 64),
                                    dtype,
                                    seed=220000 + pair_idx * 50 + rank * 5 + g,
                                )
                                for g in range(num_groups)
                            ]
                            if acc_reduce
                            else None
                        )
                        init_out_lse = (
                            self._make_seeded_tensor(
                                (out_tokens, 4),
                                torch.float32,
                                seed=230000 + pair_idx * 50 + rank,
                            )
                            if (acc_reduce and reduce_op == "lse")
                            else None
                        )

                        ref_outs, ref_lse = self._run_exact_reduce_reference(
                            inputs=inputs,
                            init_outputs=init_outs,
                            input_lse=in_lse if reduce_op == "lse" else None,
                            init_output_lse=init_out_lse,
                            reduce_op=reduce_op,
                            acc_reduce=acc_reduce,
                            comm_dtype=comm_dtype,
                            route_case=rc,
                        )

                        force_sm_modes = (
                            (False, True) if dtype == comm_dtype else (False,)
                        )
                        for force_sm in force_sm_modes:
                            if acc_reduce:
                                assert init_outs is not None
                                out_arg_list = [t.clone() for t in init_outs]
                                out_arg: torch.Tensor | list[torch.Tensor] | None = (
                                    out_arg_list[0] if num_groups == 1 else out_arg_list
                                )
                                out_lse_arg = (
                                    init_out_lse.clone()
                                    if init_out_lse is not None
                                    else None
                                )
                                out_seqlen_kw: dict[str, Any] = {}
                            elif pair_idx % 3 == 0:
                                # NaN-poisoned preallocated output when acc_reduce=False proves old memory is unread.
                                nan_outs = [
                                    torch.full(
                                        (out_tokens, 4, 64),
                                        float("nan"),
                                        dtype=dtype,
                                        device=self.device,
                                    )
                                    for _ in range(num_groups)
                                ]
                                out_arg = nan_outs[0] if num_groups == 1 else nan_outs
                                out_lse_arg = (
                                    torch.full(
                                        (out_tokens, 4),
                                        float("nan"),
                                        dtype=torch.float32,
                                        device=self.device,
                                    )
                                    if reduce_op == "lse"
                                    else None
                                )
                                out_seqlen_kw = {}
                            elif pair_idx % 3 == 1:
                                out_arg = None
                                out_lse_arg = None
                                out_seqlen_kw = {"output_seqlen": out_tokens + 3}
                            else:
                                out_arg = None
                                out_lse_arg = None
                                out_seqlen_kw = {}

                            w = group_reduce(
                                input=inputs[0] if num_groups == 1 else inputs,
                                output=out_arg,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=(pair_idx % 2 == 0),
                                reduce_op=reduce_op,
                                acc_reduce=acc_reduce,
                                comm_dtype=comm_dtype,
                                input_lse=in_lse if reduce_op == "lse" else None,
                                output_lse=out_lse_arg,
                                force_sm_send=force_sm,
                                deterministic=True,
                                native_grpcoll_handle_dict=hdict,
                                **out_seqlen_kw,
                            )
                            got = w.wait_post_process()
                            got_x, got_lse = got if reduce_op == "lse" else (got, None)
                            if "output_seqlen" in out_seqlen_kw:
                                got_list = wrap_to_list(got_x)
                                self.assertEqual(got_list[0].size(0), out_tokens + 3)
                                if got_lse is not None:
                                    self.assertEqual(got_lse.size(0), out_tokens + 3)
                            self._assert_reduce_match(
                                got_x,
                                got_lse,
                                ref_outs,
                                ref_lse,
                                out_tokens,
                                f"mixed/{rc.name}/{dtype}->{comm_dtype}/{reduce_op}/acc={acc_reduce}/sm={force_sm}",
                                bitwise=is_exact_bitwise_pair,
                            )

    def _run_lse_heads_neg_inf_and_unaligned_slices(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce lse_heads_neg_inf_and_unaligned_slices ws={ws}",
                flush=True,
            )

        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idx = mixed_case.dst_index_per_rank[rank]
        src_idxs = mixed_case.src_indices_per_rank[rank]
        in_tokens = sum(in_splits)
        out_tokens = sum(out_splits)
        hdict: dict[str, GrpCollHandle | None] = {}

        # Cover H in {1, 2, 3, 4, 7, 64, 128}, non-16B per-head stride (H=4, D=3, fp32 -> 48B),
        # and multi-pass head_dim > 128 (H=2, D=160).
        head_configs: list[tuple[int, int, torch.dtype]] = [
            (1, 16, torch.float32),
            (2, 160, torch.bfloat16),
            (3, 16, torch.float32),
            (4, 3, torch.float32),
            (7, 8, torch.bfloat16),
            (64, 8, torch.bfloat16),
            (128, 8, torch.float16),
        ]

        for num_heads, head_dim, x_dtype in head_configs:
            for lse_dtype in (torch.float32, torch.float64):
                x = self._make_seeded_tensor(
                    (in_tokens, num_heads, head_dim),
                    x_dtype,
                    seed=300000 + num_heads * 17 + rank,
                )
                in_lse = self._make_unaligned_lse_slice(
                    in_tokens,
                    num_heads,
                    lse_dtype,
                    seed=310000 + num_heads * 17 + rank,
                )
                # Inject all-`-inf` on head 0 and partial `-inf` on odd tokens!
                if in_tokens > 0:
                    in_lse[:, 0] = float("-inf")
                    if num_heads > 1:
                        in_lse[::2, num_heads - 1] = float("-inf")

                for acc_reduce in (False, True):
                    init_out = (
                        self._make_seeded_tensor(
                            (out_tokens, num_heads, head_dim),
                            x_dtype,
                            seed=320000 + num_heads * 17 + rank,
                        )
                        if acc_reduce
                        else None
                    )
                    init_lse = (
                        self._make_unaligned_lse_slice(
                            out_tokens,
                            num_heads,
                            lse_dtype,
                            seed=330000 + num_heads * 17 + rank,
                        )
                        if acc_reduce
                        else None
                    )
                    if acc_reduce and out_tokens > 0:
                        assert init_out is not None and init_lse is not None
                        init_lse[:, 0] = float("-inf")
                        # Poison init_out under -inf LSE head with Inf/NaN to verify zero NaN propagation!
                        init_out[:, 0, :] = float("inf")

                    ref_outs, ref_lse = self._run_exact_reduce_reference(
                        inputs=[x],
                        init_outputs=[init_out] if init_out is not None else None,
                        input_lse=in_lse,
                        init_output_lse=init_lse,
                        reduce_op="lse",
                        acc_reduce=acc_reduce,
                        comm_dtype=None,
                        route_case=mixed_case,
                    )

                    for force_sm in (False, True):
                        out_buf = init_out.clone() if init_out is not None else None
                        out_lse_buf = init_lse.clone() if init_lse is not None else None
                        w = group_reduce(
                            input=x,
                            output=out_buf,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_index=dst_idx,
                            src_indices=src_idxs,
                            group=self.process_group,
                            async_op=True,
                            reduce_op="lse",
                            acc_reduce=acc_reduce,
                            input_lse=in_lse,
                            output_lse=out_lse_buf,
                            force_sm_send=force_sm,
                            native_grpcoll_handle_dict=hdict,
                        )
                        got_x, got_lse = w.wait_post_process()
                        self.assertFalse(torch.isnan(got_x).any().item())
                        self.assertFalse(torch.isnan(got_lse).any().item())
                        if out_tokens > 0:
                            self.assertTrue(
                                torch.all(got_lse[:, 0] == float("-inf")).item()
                            )
                            tok_cur = 0
                            for sp_sz, sp_srcs in zip(out_splits, src_idxs):
                                if sp_sz > 0:
                                    head0_slice = got_x[tok_cur : tok_cur + sp_sz, 0, :]
                                    if acc_reduce and len(sp_srcs) == 0:
                                        self.assertTrue(
                                            torch.all(
                                                head0_slice == float("inf")
                                            ).item()
                                        )
                                    else:
                                        self.assertTrue(
                                            torch.all(head0_slice == 0).item()
                                        )
                                tok_cur += sp_sz
                        self._assert_reduce_match(
                            got_x,
                            got_lse,
                            ref_outs,
                            ref_lse,
                            out_tokens,
                            f"lse_heads/H={num_heads}/D={head_dim}/lse={lse_dtype}/acc={acc_reduce}/sm={force_sm}",
                            bitwise=True,
                        )

        # Mixed-precision fp32 data + fp64 LSE weight-underflow regression:
        # exp(-200.0) in float64 (~1.38e-87 != 0.0) underflows to 0.0f in float32 AccT and must not
        # multiply +/-inf masked payloads into NaN via fmaf(0.0f, inf, ...).
        uf_hdict: dict[str, GrpCollHandle | None] = {}
        uf_ones = torch.ones((4, 2, 16), dtype=torch.float32, device=self.device)
        uf_twos = torch.full((4, 2, 16), 2.0, dtype=torch.float32, device=self.device)
        uf_inf = torch.full(
            (4, 2, 16), float("inf"), dtype=torch.float32, device=self.device
        )
        uf_inf[:, 1, :] = float("-inf")
        uf_zero_lse = torch.zeros((4, 2), dtype=torch.float64, device=self.device)
        uf_small_lse = torch.full(
            (4, 2), -200.0, dtype=torch.float64, device=self.device
        )

        expected_uf_lse = torch.log1p(torch.exp(uf_small_lse))

        # Case A: init_out_lse = -200.0 (init_out = +/-inf), inp_lse = 0.0 (inp = 1.0) -> out == 1.0.
        out_a = uf_inf.clone()
        lse_a = uf_small_lse.clone()
        got_a, got_lse_a = group_reduce(
            input=uf_ones,
            output=out_a,
            input_split_sizes=[4],
            output_split_sizes=[4],
            dst_index=[rank],
            src_indices=[[rank]],
            group=self.process_group,
            async_op=False,
            reduce_op="lse",
            acc_reduce=True,
            input_lse=uf_zero_lse,
            output_lse=lse_a,
            native_grpcoll_handle_dict=uf_hdict,
        ).wait_post_process()
        self.assertFalse(torch.isnan(got_a).any().item())
        self._assert_reduce_match(
            got_a,
            got_lse_a,
            [uf_ones],
            expected_uf_lse,
            4,
            "lse_underflow/case_a",
            bitwise=True,
        )

        # Case B: init_out_lse = 0.0 (init_out = 2.0), inp_lse = -200.0 (inp = +/-inf) -> out == 2.0.
        out_b = uf_twos.clone()
        lse_b = uf_zero_lse.clone()
        got_b, got_lse_b = group_reduce(
            input=uf_inf,
            output=out_b,
            input_split_sizes=[4],
            output_split_sizes=[4],
            dst_index=[rank],
            src_indices=[[rank]],
            group=self.process_group,
            async_op=False,
            reduce_op="lse",
            acc_reduce=True,
            input_lse=uf_small_lse,
            output_lse=lse_b,
            native_grpcoll_handle_dict=uf_hdict,
        ).wait_post_process()
        self.assertFalse(torch.isnan(got_b).any().item())
        self._assert_reduce_match(
            got_b,
            got_lse_b,
            [uf_twos],
            expected_uf_lse,
            4,
            "lse_underflow/case_b",
            bitwise=True,
        )

    def _run_paired_cast_reduce_and_shared_buffer_interleaving(
        self, cast_case: SymmCastRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce paired_cast_reduce_and_shared_buffer_interleaving ws={ws}",
                flush=True,
            )

        cast_in_splits = cast_case.input_split_sizes_per_rank[rank]
        cast_out_splits = cast_case.output_split_sizes_per_rank[rank]
        cast_dst_idxs = cast_case.dst_indices_per_rank[rank]
        cast_src_idx = cast_case.src_index_per_rank[rank]

        # Transposed reduce route for the exact same communication topology.
        transposed_reduce_rc = SymmReduceRouteCase(
            name=f"{cast_case.name}_transposed_reduce",
            world_size=ws,
            input_split_sizes_per_rank=cast_case.output_split_sizes_per_rank,
            output_split_sizes_per_rank=cast_case.input_split_sizes_per_rank,
            dst_index_per_rank=cast_case.src_index_per_rank,
            src_indices_per_rank=cast_case.dst_indices_per_rank,
        )

        # 1. Paired group_cast -> group_reduce round-trip with split_alignment=2 and right-padded reduce reuse.
        sa2_cast_in_tokens = sum(cast_in_splits) * 2
        x_q = self._make_seeded_tensor(
            (sa2_cast_in_tokens, 4, 64), torch.bfloat16, seed=400000 + rank
        )
        shared_hdict: dict[str, GrpCollHandle | None] = {}
        w_cast = group_cast(
            input=x_q,
            output=None,
            input_split_sizes=cast_in_splits,
            output_split_sizes=cast_out_splits,
            dst_indices=cast_dst_idxs,
            src_index=cast_src_idx,
            group=self.process_group,
            async_op=True,
            zero_copy=True,
            split_alignment=2,
            native_grpcoll_handle_dict=shared_hdict,
        )
        assert isinstance(w_cast, GrpCollSymmCastResult)
        recv_x = w_cast.wait_post_process()
        cached_h = shared_hdict["group_reduce"]
        assert isinstance(cached_h, GrpCollSymmHandle)
        self.assertIs(shared_hdict["group_cast"], cached_h)

        grad_remote = recv_x * 0.5
        w_cast.release()

        sa2_reduce_rc = SymmReduceRouteCase(
            name=f"{cast_case.name}_sa2_reduce",
            world_size=ws,
            input_split_sizes_per_rank=[
                [s * 2 for s in sp] for sp in cast_case.output_split_sizes_per_rank
            ],
            output_split_sizes_per_rank=[
                [s * 2 for s in sp] for sp in cast_case.input_split_sizes_per_rank
            ],
            dst_index_per_rank=cast_case.src_index_per_rank,
            src_indices_per_rank=cast_case.dst_indices_per_rank,
        )
        init_dq = self._make_seeded_tensor(
            (sa2_cast_in_tokens, 4, 64), torch.float32, seed=405000 + rank
        )
        ref_dq, _ = self._run_exact_reduce_reference(
            inputs=[grad_remote],
            init_outputs=[init_dq],
            input_lse=None,
            init_output_lse=None,
            reduce_op="sum",
            acc_reduce=True,
            comm_dtype=torch.bfloat16,
            route_case=sa2_reduce_rc,
        )

        # Pass right-padded (0, ws) entries on group_reduce while reusing the unpadded group_cast handle!
        dq_out = init_dq.clone()
        w_red = group_reduce(
            input=grad_remote,
            output=dq_out,
            input_split_sizes=list(cast_out_splits) + [0, 0],
            output_split_sizes=cast_in_splits,
            dst_index=list(cast_src_idx) + [ws, ws],
            src_indices=cast_dst_idxs,
            group=self.process_group,
            async_op=True,
            reduce_op="sum",
            acc_reduce=True,
            comm_dtype=torch.bfloat16,
            split_alignment=2,
            deterministic=True,
            native_grpcoll_handle_dict=shared_hdict,
        )
        got_dq = w_red.wait_post_process()
        self.assertIs(shared_hdict["group_reduce"], cached_h)
        self._assert_reduce_match(
            got_dq,
            None,
            ref_dq,
            None,
            sa2_cast_in_tokens,
            "paired_cast_to_reduce_sa2",
            bitwise=True,
        )

        # Verify standalone group_reduce defaults to GroupReduceDefault (buf_idx=1, num_slots=4).
        gr_default_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        self.assertEqual(gr_default_buf.buf_idx, 1)
        self.assertEqual(gr_default_buf.num_slots, 4)
        self.assertGreaterEqual(gr_default_buf.epoch, 1)

        # 2. Interleaved zero_copy=True group_cast & dual-stream group_reduce sharing GroupCastDefault (N_B = 3)
        # across 12 combined epochs (4 full slot rotations) across default_stream and consumer_stream!
        cast_in_tok = sum(cast_in_splits)
        cast_out_tok = sum(cast_out_splits)
        default_stream = torch.cuda.default_stream(self.device)
        side_stream = torch.cuda.Stream(device=self.device)
        interleave_hdict: dict[str, GrpCollHandle | None] = {}

        for step in range(6):
            xk = self._make_seeded_tensor(
                (cast_in_tok, 4, 32), torch.float32, seed=410000 + step * 31 + rank
            )
            xv = self._make_seeded_tensor(
                (cast_in_tok, 4, 32), torch.float32, seed=420000 + step * 31 + rank
            )
            wc = group_cast(
                input=[xk, xv],
                output=None,
                input_split_sizes=cast_in_splits,
                output_split_sizes=cast_out_splits,
                dst_indices=cast_dst_idxs,
                src_index=cast_src_idx,
                group=self.process_group,
                async_op=True,
                zero_copy=True,
                force_sm_send=(step % 2 == 1),
                buffer_name=GrpCollBufferName.GroupCastDefault,
                native_grpcoll_handle_dict=interleave_hdict,
            )
            assert isinstance(wc, GrpCollSymmCastResult)
            rk, rv = wc.wait_post_process()

            if step % 2 == 0:
                dk_send = (rk * 1.25).contiguous()
                dv_send = (rv * 0.75).contiguous()
                wc.release(stream=default_stream)
            else:
                side_stream.wait_stream(default_stream)
                with torch.cuda.stream(side_stream):
                    dk_send = (rk * 1.25).contiguous()
                    dv_send = (rv * 0.75).contiguous()
                    wc.release(stream=side_stream)
                default_stream.wait_stream(side_stream)

            self.assertEqual(dk_send.size(0), cast_out_tok)
            init_dk = self._make_seeded_tensor(
                (cast_in_tok, 4, 32), torch.float32, seed=430000 + step * 31 + rank
            )
            init_dv = self._make_seeded_tensor(
                (cast_in_tok, 4, 32), torch.float32, seed=440000 + step * 31 + rank
            )
            ref_dkv, _ = self._run_exact_reduce_reference(
                inputs=[dk_send, dv_send],
                init_outputs=[init_dk, init_dv],
                input_lse=None,
                init_output_lse=None,
                reduce_op="sum",
                acc_reduce=True,
                comm_dtype=torch.bfloat16 if step % 2 == 1 else torch.float32,
                route_case=transposed_reduce_rc,
            )

            out_dk = init_dk.clone()
            out_dv = init_dv.clone()
            wr = group_reduce(
                input=[dk_send, dv_send],
                output=[out_dk, out_dv],
                input_split_sizes=cast_out_splits,
                output_split_sizes=cast_in_splits,
                dst_index=cast_src_idx,
                src_indices=cast_dst_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                comm_dtype=torch.bfloat16 if step % 2 == 1 else torch.float32,
                deterministic=True,
                buffer_name=GrpCollBufferName.GroupCastDefault,
                native_grpcoll_handle_dict=interleave_hdict,
            )
            got_dk, got_dv = wr.wait_post_process()
            self._assert_reduce_match(
                [got_dk, got_dv],
                None,
                ref_dkv,
                None,
                cast_in_tok,
                f"shared_gc_default_interleave/step={step}",
                bitwise=True,
            )

    def _run_barrier_watchdog_and_sync_debug(
        self,
        empty_case: SymmReduceRouteCase,
        mixed_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce barrier_watchdog_and_sync_debug ws={ws}",
                flush=True,
            )

        # 1. KernelBarrier(1) across CE, SM (force_sm_send=True & mixed comm_dtype), and 0-send (empty_case).
        for rc in (mixed_case, empty_case):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idx = rc.dst_index_per_rank[rank]
            src_idxs = rc.src_indices_per_rank[rank]
            in_tok = sum(in_splits)
            out_tok = sum(out_splits)
            x = self._make_seeded_tensor(
                (in_tok, 2, 64), torch.float32, seed=500000 + rank
            )
            hdict: dict[str, GrpCollHandle | None] = {}
            for force_sm, c_dtype in (
                (False, torch.float32),
                (True, torch.float32),
                (False, torch.bfloat16),
            ):
                ref_outs, _ = self._run_exact_reduce_reference(
                    inputs=[x],
                    init_outputs=None,
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=False,
                    comm_dtype=c_dtype,
                    route_case=rc,
                )
                for det_mode in (True, False):
                    kb = KernelBarrier(1)
                    self.assertEqual(kb.get_value(), 0)
                    w = group_reduce(
                        input=x,
                        output=None,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_index=dst_idx,
                        src_indices=src_idxs,
                        group=self.process_group,
                        async_op=False,
                        reduce_op="sum",
                        acc_reduce=False,
                        comm_dtype=c_dtype,
                        force_sm_send=force_sm,
                        kernel_barrier=kb,
                        deterministic=det_mode,
                        native_grpcoll_handle_dict=hdict,
                    )
                    got_x = w.wait_post_process()
                    torch.cuda.synchronize()
                    self.assertEqual(kb.get_value(), 1)
                    if det_mode:
                        self._assert_reduce_match(
                            got_x,
                            None,
                            ref_outs,
                            None,
                            out_tok,
                            f"kb/{rc.name}/sm={force_sm}/cd={c_dtype}/det=True",
                            bitwise=True,
                        )
                    else:
                        tol = 2e-2 if c_dtype == torch.bfloat16 else 1e-4
                        self._assert_reduce_match(
                            got_x,
                            None,
                            ref_outs,
                            None,
                            out_tok,
                            f"kb/{rc.name}/sm={force_sm}/cd={c_dtype}/det=False",
                            bitwise=False,
                            atol=tol,
                            rtol=tol,
                        )

        # 2. Watchdog mode (MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS=5000) across 6 epochs
        # on GroupReduceDefault (N_B = 2 -> 3 full slot rotations, exercising Phase D & Phase F debug_wait).
        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idx = mixed_case.dst_index_per_rank[rank]
        src_idxs = mixed_case.src_indices_per_rank[rank]
        in_tok = sum(in_splits)
        out_tok = sum(out_splits)
        x = self._make_seeded_tensor((in_tok, 4, 32), torch.float32, seed=510000 + rank)
        lse = self._make_seeded_tensor((in_tok, 4), torch.float32, seed=515000 + rank)
        init_out = self._make_seeded_tensor(
            (out_tok, 4, 32), torch.float32, seed=520000 + rank
        )
        init_lse = self._make_seeded_tensor(
            (out_tok, 4), torch.float32, seed=525000 + rank
        )
        ref_ce_outs, ref_ce_lse = self._run_exact_reduce_reference(
            inputs=[x],
            init_outputs=[init_out],
            input_lse=lse,
            init_output_lse=init_lse,
            reduce_op="lse",
            acc_reduce=True,
            comm_dtype=torch.float32,
            route_case=mixed_case,
        )
        ref_bf16_outs, ref_bf16_lse = self._run_exact_reduce_reference(
            inputs=[x],
            init_outputs=[init_out],
            input_lse=lse,
            init_output_lse=init_lse,
            reduce_op="lse",
            acc_reduce=True,
            comm_dtype=torch.bfloat16,
            route_case=mixed_case,
        )
        hdict = {}
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for step in range(6):
                use_bf16_comm = step % 2 == 1
                ob = init_out.clone()
                ol = init_lse.clone()
                w_wd = group_reduce(
                    input=x,
                    output=ob,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16 if use_bf16_comm else torch.float32,
                    input_lse=lse,
                    output_lse=ol,
                    native_grpcoll_handle_dict=hdict,
                )
                gx, gl = w_wd.wait_post_process()
                self._assert_reduce_match(
                    gx,
                    gl,
                    ref_bf16_outs if use_bf16_comm else ref_ce_outs,
                    ref_bf16_lse if use_bf16_comm else ref_ce_lse,
                    out_tok,
                    f"watchdog/step={step}",
                    bitwise=True,
                )

        # 3. Sync-free hot path under torch.cuda.set_sync_debug_mode("error").
        sd_outs = [init_out.clone() for _ in range(6)]
        sd_lses = [init_lse.clone() for _ in range(6)]
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for step in range(6):
                use_bf16_comm = step % 2 == 1
                w_sd = group_reduce(
                    input=x,
                    output=sd_outs[step],
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16 if use_bf16_comm else torch.float32,
                    input_lse=lse,
                    output_lse=sd_lses[step],
                    force_sm_send=(step == 2),
                    native_grpcoll_handle_dict=hdict,
                )
                w_sd.wait_post_process()
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.cuda.synchronize()
        for step in range(6):
            use_bf16_comm = step % 2 == 1
            self._assert_reduce_match(
                sd_outs[step],
                sd_lses[step],
                ref_bf16_outs if use_bf16_comm else ref_ce_outs,
                ref_bf16_lse if use_bf16_comm else ref_ce_lse,
                out_tok,
                f"sync_debug/step={step}",
                bitwise=True,
            )

        # 4. Non-blocking CPU enqueue across 4 warmed async_op=True calls on GroupReduceDefault (num_slots = 2)
        # behind a sleeping caller_stream, verifying zero host-blocking event syncs on descriptor reuse.
        nb_outs = [init_out.clone() for _ in range(4)]
        nb_lses = [init_lse.clone() for _ in range(4)]
        # Warm both CE and SM pre-staged descriptor entries in hdict before sleeping caller_stream.
        for warm_sm in (False, True):
            group_reduce(
                input=x,
                output=init_out.clone(),
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=False,
                reduce_op="lse",
                acc_reduce=True,
                input_lse=lse,
                output_lse=init_lse.clone(),
                force_sm_send=warm_sm,
                native_grpcoll_handle_dict=hdict,
            ).wait_post_process()
        dist.barrier(self.process_group, device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()

        caller_stream = torch.cuda.current_stream(self.device)
        sleep_done_ev = torch.cuda.Event()
        torch.cuda._sleep(80_000_000)
        sleep_done_ev.record(caller_stream)

        nb_works = []
        for step in range(4):
            nb_works.append(
                group_reduce(
                    input=x,
                    output=nb_outs[step],
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="lse",
                    acc_reduce=True,
                    input_lse=lse,
                    output_lse=nb_lses[step],
                    force_sm_send=(step % 2 == 1),
                    native_grpcoll_handle_dict=hdict,
                )
            )
        self.assertFalse(
            sleep_done_ev.query(),
            msg="CPU thread blocked on caller_stream while enqueueing 4 async group_reduce calls",
        )
        for w_nb in nb_works:
            w_nb.wait_post_process()
        torch.cuda.synchronize()
        for step in range(4):
            self._assert_reduce_match(
                nb_outs[step],
                nb_lses[step],
                ref_ce_outs,
                ref_ce_lse,
                out_tok,
                f"nonblocking_enqueue/step={step}",
                bitwise=True,
            )

        # Also verify uncached C++ pinned_staging_pool_ fallback (pre_staged_descriptors=None) is non-blocking.
        if ws == 1:
            gr_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupReduceDefault
            )
            raw_plan = symm.compile_group_reduce_plan(
                rank=0,
                world_size=1,
                input_split_sizes_per_rank=[in_splits],
                output_split_sizes_per_rank=[out_splits],
                dst_index_per_rank=[dst_idx],
                src_indices_per_rank=[src_idxs],
                input_tb=[in_tok and int(x[0].numel() * x.element_size()) or 512],
                comm_tb=[in_tok and int(x[0].numel() * x.element_size()) or 512],
                output_tb=[in_tok and int(x[0].numel() * x.element_size()) or 512],
                num_heads=4,
                lse_elem_bytes=4,
                requires_dtype_cast=False,
            )
            pool_outs = [init_out.clone() for _ in range(4)]
            pool_lses = [init_lse.clone() for _ in range(4)]
            pool_sleep_ev = torch.cuda.Event()
            torch.cuda._sleep(80_000_000)
            pool_sleep_ev.record(caller_stream)
            pool_evs = []
            for step in range(4):
                _, _, d_ev = gr_def_buf.native_buffer.group_reduce(
                    inputs=[x],
                    plan=raw_plan,
                    outputs=[pool_outs[step]],
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=torch.float32,
                    input_lse=lse,
                    output_lse=pool_lses[step],
                    async_op=True,
                    force_sm_send=True,
                )
                pool_evs.append(d_ev)
            self.assertFalse(
                pool_sleep_ev.query(),
                msg="Uncached pinned_staging_pool_ blocked host thread on in-flight H2D",
            )
            for d_ev in pool_evs:
                d_ev.wait(int(caller_stream.cuda_stream))
                d_ev.release()
            torch.cuda.synchronize()
            for step in range(4):
                self._assert_reduce_match(
                    pool_outs[step],
                    pool_lses[step],
                    ref_ce_outs,
                    ref_ce_lse,
                    out_tok,
                    f"uncached_pool_nonblocking/step={step}",
                    bitwise=True,
                )

    def _run_ws1_pure_self_1000_iter_bitwise(self) -> None:
        if self.world_size != 1:
            return
        print(
            "[RUNNING] symm_group_reduce ws1_pure_self_1000_iter_bitwise ws=1 iters=1000",
            flush=True,
        )

        num_iters = 1000
        in_splits = [3, 2]
        out_splits = [3, 2]
        dst_idx = [0, 0]
        src_idxs = [[0], [0]]
        hdict: dict[str, GrpCollHandle | None] = {}

        gen = torch.Generator(device=self.device)
        gen.manual_seed(610000)
        xs = (
            torch.randn(
                (num_iters, 5, 4, 32),
                dtype=torch.float32,
                device=self.device,
                generator=gen,
            )
            * 0.25
        )
        lses = (
            torch.randn(
                (num_iters, 5, 4),
                dtype=torch.float32,
                device=self.device,
                generator=gen,
            )
            * 0.5
            - 2.0
        )

        # 1) SUM 1000-iteration pure-self acc_reduce=True loop
        got_sum = torch.full((5, 4, 32), 0.125, dtype=torch.float32, device=self.device)
        ref_sum = got_sum.clone()
        for it in range(num_iters):
            x_it = xs[it]
            ref_sum = ref_sum + x_it
            w = group_reduce(
                input=x_it,
                output=got_sum,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                force_sm_send=(it % 2 == 1),
                native_grpcoll_handle_dict=hdict,
            )
            w.wait_post_process()
        self._assert_reduce_match(
            got_sum,
            None,
            [ref_sum],
            None,
            5,
            "ws1_1000_iter_self_sum",
            bitwise=True,
        )

        # 2) AVG 1000-iteration pure-self acc_reduce=True loop
        got_avg = torch.full((5, 4, 32), 0.5, dtype=torch.float32, device=self.device)
        ref_avg = got_avg.clone()
        for it in range(num_iters):
            x_it = xs[it]
            ref_avg = (ref_avg + x_it) / 2.0
            w = group_reduce(
                input=x_it,
                output=got_avg,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="avg",
                acc_reduce=True,
                force_sm_send=(it % 2 == 1),
                native_grpcoll_handle_dict=hdict,
            )
            w.wait_post_process()
        self._assert_reduce_match(
            got_avg,
            None,
            [ref_avg],
            None,
            5,
            "ws1_1000_iter_self_avg",
            bitwise=True,
        )

        # 3) LSE 1000-iteration pure-self acc_reduce=True loop
        got_lse_x = torch.full(
            (5, 4, 32), 0.25, dtype=torch.float32, device=self.device
        )
        got_lse_val = torch.full((5, 4), -3.0, dtype=torch.float32, device=self.device)
        ref_lse_x = got_lse_x.clone()
        ref_lse_val = got_lse_val.clone()
        for it in range(num_iters):
            x_it = xs[it]
            l_it = lses[it]
            mn = torch.minimum(l_it, ref_lse_val)
            mx = torch.maximum(l_it, ref_lse_val)
            se = torch.exp(mn - mx)
            se = torch.where(torch.isnan(se), torch.zeros_like(se), se)
            red_l = mx + torch.log1p(se)
            ow = torch.exp(ref_lse_val - red_l)
            ow = torch.where(torch.isnan(ow), torch.zeros_like(ow), ow)
            iw = torch.exp(l_it - red_l)
            iw = torch.where(torch.isnan(iw), torch.zeros_like(iw), iw)
            ref_lse_x = torch.addcmul(
                iw.unsqueeze(-1) * x_it, ow.unsqueeze(-1), ref_lse_x
            )
            ref_lse_val = red_l

            w = group_reduce(
                input=x_it,
                output=got_lse_x,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="lse",
                acc_reduce=True,
                input_lse=l_it,
                output_lse=got_lse_val,
                force_sm_send=(it % 2 == 1),
                native_grpcoll_handle_dict=hdict,
            )
            w.wait_post_process()
        self._assert_reduce_match(
            got_lse_x,
            got_lse_val,
            [ref_lse_x],
            ref_lse_val,
            5,
            "ws1_1000_iter_self_lse",
            bitwise=True,
        )

    def _run_delayed_peer_phase_d_staggered_cross_stream(
        self,
        mixed_case: SymmReduceRouteCase,
        asym_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        if ws < 2:
            return
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce delayed_peer_phase_d_staggered_cross_stream ws={ws}",
                flush=True,
            )

        gr_qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceQO
        )
        self.assertEqual(gr_qo_buf.num_slots, 4)

        # Run asym_case (8 epochs where rank ws-1 owns 0 output tokens and has reduce_splits.empty())
        # immediately BEFORE mixed_case (16 epochs across N_B=2 slots) in one continuous async burst:
        # staggering rank ws-1 on the caller stream before the final 2 asym_case epochs propagates
        # into comm/reduce streams via ev_in_, forcing peers sending to rank ws-1 in the opening
        # mixed_case epochs to wait in Phase D on rank ws-1's 0-owner released_from credit.
        case_specs: list[tuple[SymmReduceRouteCase, int]] = [
            (asym_case, 8),
            (mixed_case, 16),
        ]
        prepared_cases: list[
            tuple[
                SymmReduceRouteCase,
                int,
                dict[str, GrpCollHandle | None],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[tuple[list[torch.Tensor], torch.Tensor | None]],
            ]
        ] = []

        for case_idx, (rc, num_epochs) in enumerate(case_specs):
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idx = rc.dst_index_per_rank[rank]
            src_idxs = rc.src_indices_per_rank[rank]
            in_tok = sum(in_splits)
            out_tok = sum(out_splits)
            hdict: dict[str, GrpCollHandle | None] = {}

            ep_inputs: list[torch.Tensor] = []
            ep_lses: list[torch.Tensor] = []
            ep_init_outs: list[torch.Tensor] = []
            ep_init_lses: list[torch.Tensor] = []
            ep_refs: list[tuple[list[torch.Tensor], torch.Tensor | None]] = []
            seed_off = case_idx * 10000
            for ep in range(num_epochs):
                c_dtype = torch.bfloat16 if ep % 3 == 1 else torch.float32
                x_ep = self._make_seeded_tensor(
                    (in_tok, 4, 32),
                    torch.float32,
                    seed=700000 + seed_off + ep * 53 + rank,
                )
                l_ep = self._make_seeded_tensor(
                    (in_tok, 4),
                    torch.float32,
                    seed=710000 + seed_off + ep * 53 + rank,
                )
                o_ep = self._make_seeded_tensor(
                    (out_tok, 4, 32),
                    torch.float32,
                    seed=720000 + seed_off + ep * 53 + rank,
                )
                ol_ep = self._make_seeded_tensor(
                    (out_tok, 4),
                    torch.float32,
                    seed=730000 + seed_off + ep * 53 + rank,
                )
                ref_x, ref_l = self._run_exact_reduce_reference(
                    inputs=[x_ep],
                    init_outputs=[o_ep],
                    input_lse=l_ep,
                    init_output_lse=ol_ep,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=c_dtype,
                    route_case=rc,
                )
                ep_inputs.append(x_ep)
                ep_lses.append(l_ep)
                ep_init_outs.append(o_ep)
                ep_init_lses.append(ol_ep)
                ep_refs.append((ref_x, ref_l))

            # Warm up handle, pre-staged descriptors (fp32 & bf16 comm_dtype), and window capacity up front.
            for warm_cd in (torch.float32, torch.bfloat16):
                group_reduce(
                    input=ep_inputs[0],
                    output=ep_init_outs[0].clone(),
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=False,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=warm_cd,
                    input_lse=ep_lses[0],
                    output_lse=ep_init_lses[0].clone(),
                    buffer_name=GrpCollBufferName.GroupReduceQO,
                    native_grpcoll_handle_dict=hdict,
                ).wait_post_process()

            prepared_cases.append(
                (
                    rc,
                    num_epochs,
                    hdict,
                    ep_inputs,
                    ep_lses,
                    ep_init_outs,
                    ep_init_lses,
                    ep_refs,
                )
            )

        dist.barrier(self.process_group, device_ids=[torch.cuda.current_device()])

        pending: list[
            tuple[
                Any,
                torch.Tensor,
                torch.Tensor,
                list[torch.Tensor],
                torch.Tensor | None,
                int,
                str,
            ]
        ] = []
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for (
                rc,
                num_epochs,
                hdict,
                ep_inputs,
                ep_lses,
                ep_init_outs,
                ep_init_lses,
                ep_refs,
            ) in prepared_cases:
                in_splits = rc.input_split_sizes_per_rank[rank]
                out_splits = rc.output_split_sizes_per_rank[rank]
                dst_idx = rc.dst_index_per_rank[rank]
                src_idxs = rc.src_indices_per_rank[rank]
                out_tok = sum(out_splits)

                for ep in range(num_epochs):
                    if (
                        rc is asym_case
                        and ep >= num_epochs - gr_qo_buf.num_slots
                        and rank == ws - 1
                    ):
                        torch.cuda._sleep(15_000_000)
                    elif rank == (ep % ws) and ep % 2 == 0:
                        torch.cuda._sleep(5_000_000)

                    c_dtype = torch.bfloat16 if ep % 3 == 1 else torch.float32
                    out_ep = ep_init_outs[ep].clone()
                    out_lse_ep = ep_init_lses[ep].clone()
                    w_ep = group_reduce(
                        input=ep_inputs[ep],
                        output=out_ep,
                        input_split_sizes=in_splits,
                        output_split_sizes=out_splits,
                        dst_index=dst_idx,
                        src_indices=src_idxs,
                        group=self.process_group,
                        async_op=True,
                        reduce_op="lse",
                        acc_reduce=True,
                        comm_dtype=c_dtype,
                        input_lse=ep_lses[ep],
                        output_lse=out_lse_ep,
                        force_sm_send=(ep % 3 == 2),
                        buffer_name=GrpCollBufferName.GroupReduceQO,
                        native_grpcoll_handle_dict=hdict,
                    )
                    ref_x, ref_l = ep_refs[ep]
                    pending.append(
                        (
                            w_ep,
                            out_ep,
                            out_lse_ep,
                            ref_x,
                            ref_l,
                            out_tok,
                            f"delayed_peer/{rc.name}/ep={ep}",
                        )
                    )

        for w_ep, out_ep, out_lse_ep, ref_x, ref_l, out_tok, label in pending:
            w_ep.wait_post_process()
            self._assert_reduce_match(
                out_ep,
                out_lse_ep,
                ref_x,
                ref_l,
                out_tok,
                label,
                bitwise=True,
            )

    def _run_negative_contracts_and_epoch_invariants(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce negative_contracts_and_epoch_invariants ws={ws}",
                flush=True,
            )

        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idx = mixed_case.dst_index_per_rank[rank]
        src_idxs = mixed_case.src_indices_per_rank[rank]
        in_tok = sum(in_splits)
        out_tok = sum(out_splits)
        x = self._make_seeded_tensor((in_tok, 4, 32), torch.float32, seed=800000 + rank)
        out = self._make_seeded_tensor(
            (out_tok, 4, 32), torch.float32, seed=805000 + rank
        )
        hdict: dict[str, GrpCollHandle | None] = {}

        # Warm up cached handle so local negative tests do not desync collectives.
        group_reduce(
            input=x,
            output=out.clone(),
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_index=dst_idx,
            src_indices=src_idxs,
            group=self.process_group,
            async_op=False,
            native_grpcoll_handle_dict=hdict,
        ).wait_post_process()

        # 1. Unequal group shapes fail when reduce_op="lse", when input dtypes differ,
        #    or when preallocated output group trailing shape mismatches its input group.
        x_narrow = self._make_seeded_tensor(
            (in_tok, 4, 16), torch.float32, seed=806000 + rank
        )
        with self.assertRaisesRegex(RuntimeError, "identical shape"):
            group_reduce(
                input=[x, x_narrow],
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                reduce_op="lse",
                acc_reduce=False,
                input_lse=torch.zeros(
                    (in_tok, 4), dtype=torch.float32, device=self.device
                ),
                native_grpcoll_handle_dict=hdict,
            )
        with self.assertRaisesRegex(RuntimeError, "identical.*dtype"):
            group_reduce(
                input=[x, x_narrow.to(torch.bfloat16)],
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                reduce_op="sum",
                acc_reduce=False,
                native_grpcoll_handle_dict=hdict,
            )
        with self.assertRaisesRegex(RuntimeError, "trailing shape"):
            group_reduce(
                input=[x, x_narrow],
                output=[out.clone(), out.clone()],
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                reduce_op="sum",
                acc_reduce=True,
                native_grpcoll_handle_dict=hdict,
            )

        # 2. acc_reduce=True with output=None or output_lse=None must raise RuntimeError.
        with self.assertRaisesRegex(RuntimeError, "acc_reduce=True"):
            group_reduce(
                input=x,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                acc_reduce=True,
                native_grpcoll_handle_dict=hdict,
            )
        with self.assertRaisesRegex(RuntimeError, "output_lse"):
            group_reduce(
                input=x,
                output=out.clone(),
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                reduce_op="lse",
                acc_reduce=True,
                input_lse=torch.zeros(
                    (in_tok, 4), dtype=torch.float32, device=self.device
                ),
                output_lse=None,
                native_grpcoll_handle_dict=hdict,
            )

        # 3. comm_tb % 16 != 0 (fp32 [tokens, 1, 4] = 16B -> bf16 comm_dtype = 8B) must raise RuntimeError.
        x_16b_fp32 = torch.zeros(
            (in_tok, 1, 4), dtype=torch.float32, device=self.device
        )
        with self.assertRaisesRegex(RuntimeError, "divisible by 16"):
            group_reduce(
                input=x_16b_fp32,
                output=None,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                acc_reduce=False,
                comm_dtype=torch.bfloat16,
                native_grpcoll_handle_dict=hdict,
            )

        # 4. CUDA Graph capture must raise RuntimeError.
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        graph = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "CUDA Graph stream capture"):
            with torch.cuda.graph(graph, stream=cap_stream):
                group_reduce(
                    input=x,
                    output=out.clone(),
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=True,
                    native_grpcoll_handle_dict=hdict,
                )

        # 5. Tensor routing metadata and t2r_idx must raise NotImplementedError.
        with self.assertRaises(NotImplementedError):
            group_reduce(
                input=x,
                output=out.clone(),
                input_split_sizes=torch.tensor(in_splits, device=self.device),
                output_split_sizes=torch.tensor(out_splits, device=self.device),
                dst_index=torch.tensor(dst_idx, device=self.device),
                src_indices=torch.zeros(
                    (len(out_splits), ws), dtype=torch.int64, device=self.device
                ),
                group=self.process_group,
            )
        with self.assertRaises(NotImplementedError):
            group_reduce(
                input=x,
                output=out.clone(),
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                t2r_idx=torch.zeros(
                    (out_tok, ws), dtype=torch.int64, device=self.device
                ),
            )

        # 6. Unreleased zero-copy cast slot on GroupCastQO (N_B = 4) rejected before ++epoch_ on group_reduce,
        # and cleanly recoverable after .release()!
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        qo_slots = qo_buf.num_slots
        self.assertEqual(qo_slots, 4)
        self.assertEqual(qo_buf.epoch, 0)

        self_x = self._make_seeded_tensor((4, 2, 64), torch.float32, seed=810000 + rank)
        self_hdict: dict[str, GrpCollHandle | None] = {}
        held_zc = group_cast(
            input=self_x,
            output=None,
            input_split_sizes=[4],
            output_split_sizes=[4],
            dst_indices=[[rank]],
            src_index=[rank],
            group=self.process_group,
            async_op=False,
            zero_copy=True,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=self_hdict,
        )
        assert isinstance(held_zc, GrpCollSymmCastResult)
        held_zc.wait_post_process()
        self.assertEqual(held_zc.slot_idx, 0)
        self.assertEqual(qo_buf.epoch, 1)

        # Remaining slots are used via group_reduce cleanly while slot 0 remains held!
        for expected_ep in range(2, qo_slots + 1):
            group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                async_op=False,
                acc_reduce=False,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=self_hdict,
            ).wait_post_process()
            self.assertEqual(qo_buf.epoch, expected_ep)

        # Epoch qo_slots + 1 targets slot 0, which is still held by held_zc -> must reject BEFORE ++epoch_!
        with self.assertRaisesRegex(RuntimeError, "unreleased zero-copy"):
            group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                async_op=False,
                acc_reduce=False,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=self_hdict,
            )
        self.assertEqual(qo_buf.epoch, qo_slots)

        # Release held_zc and retry epoch qo_slots + 1 -> succeeds cleanly!
        held_zc.release()
        got_ep4 = group_reduce(
            input=self_x,
            output=None,
            input_split_sizes=[4],
            output_split_sizes=[4],
            dst_index=[rank],
            src_indices=[[rank]],
            group=self.process_group,
            async_op=False,
            acc_reduce=False,
            buffer_name=GrpCollBufferName.GroupCastQO,
            native_grpcoll_handle_dict=self_hdict,
        ).wait_post_process()
        self.assertEqual(qo_buf.epoch, qo_slots + 1)
        self.assertTrue(torch.equal(got_ep4, self_x))

        # 7. Cross-device wait_post_process() when >= 2 GPUs are visible.
        if torch.cuda.device_count() >= 2:
            foreign_dev = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            own_default_stream = torch.cuda.default_stream(self.device)
            w_cross = group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                async_op=True,
                acc_reduce=False,
                buffer_name=GrpCollBufferName.GroupCastQO,
                native_grpcoll_handle_dict=self_hdict,
            )
            with torch.cuda.device(foreign_dev):
                got_cross = w_cross.wait_post_process()
                foreign_ev = torch.cuda.Event()
                foreign_ev.record(torch.cuda.current_stream(foreign_dev))
            own_default_stream.wait_event(foreign_ev)
            self.assertTrue(torch.equal(got_cross, self_x))

        # 8. Mutated / stale cached group_reduce handle raises ValueError, and failed call never poisons handle_dict.
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2, 2],
                dst_index=[rank, rank],
                src_indices=[[rank], [rank]],
                group=self.process_group,
                acc_reduce=False,
                native_grpcoll_handle_dict=self_hdict,
            )

        cached_self_h = self_hdict["group_reduce"]
        assert isinstance(cached_self_h, GrpCollSymmHandle)
        cached_self_h.dst_indices_per_rank[rank][0].clear()
        self.assertFalse(
            cached_self_h.matches_local_reduce_route(
                rank=rank,
                world_size=ws,
                out_tokens=4,
                in_splits=[4],
                out_splits=[4],
                dst_index=[rank],
                src_indices=[[rank]],
            )
        )
        cached_self_h.dst_indices_per_rank[rank].pop()
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                acc_reduce=False,
                native_grpcoll_handle_dict=self_hdict,
            )
        cached_self_h.dst_indices_per_rank.clear()
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_reduce(
                input=self_x,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                acc_reduce=False,
                native_grpcoll_handle_dict=self_hdict,
            )

        empty_fail_hdict: dict[str, GrpCollHandle | None] = {}
        bad_tb_in = torch.zeros((4, 1, 3), dtype=torch.bfloat16, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "divisible by 16"):
            group_reduce(
                input=bad_tb_in,
                output=None,
                input_split_sizes=[4],
                output_split_sizes=[4],
                dst_index=[rank],
                src_indices=[[rank]],
                group=self.process_group,
                acc_reduce=False,
                native_grpcoll_handle_dict=empty_fail_hdict,
            )
        self.assertEqual(empty_fail_hdict, {})

        # 9. PreStagedDescriptors cross-buffer and cross-plan binding checks (group_reduce & group_cast):
        # passing descriptors uploaded by buf_a into buf_b, or descriptors from another TransferPlan
        # (even of identical byte size), must raise RuntimeError before mutating epoch!
        buf_a = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        ).native_buffer
        buf_b = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        ).native_buffer

        self_in_per_rank = [[4] for _ in range(ws)]
        self_out_per_rank = [[4] for _ in range(ws)]
        self_dst_per_rank = [[r] for r in range(ws)]
        self_srcs_per_rank = [[[r]] for r in range(ws)]
        self_cast_dsts_per_rank = [[[r]] for r in range(ws)]
        tb_512 = [4 * 2 * 64]

        red_plan_1 = symm.compile_group_reduce_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=self_in_per_rank,
            output_split_sizes_per_rank=self_out_per_rank,
            dst_index_per_rank=self_dst_per_rank,
            src_indices_per_rank=self_srcs_per_rank,
            input_tb=tb_512,
            comm_tb=tb_512,
            output_tb=tb_512,
        )
        red_plan_2 = symm.compile_group_reduce_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=self_in_per_rank,
            output_split_sizes_per_rank=self_out_per_rank,
            dst_index_per_rank=self_dst_per_rank,
            src_indices_per_rank=self_srcs_per_rank,
            input_tb=tb_512,
            comm_tb=tb_512,
            output_tb=tb_512,
        )

        staged_red_a1 = buf_a.upload_plan_descriptors(red_plan_1)
        staged_red_a2 = buf_a.upload_plan_descriptors(red_plan_2)

        ep_a_before = buf_a.epoch
        ep_b_before = buf_b.epoch
        with self.assertRaisesRegex(RuntimeError, "SymmBuffer instance"):
            buf_b.group_reduce(
                inputs=[self_x],
                plan=red_plan_1,
                acc_reduce=False,
                pre_staged_descriptors=staged_red_a1,
            )
        self.assertEqual(buf_b.epoch, ep_b_before)

        with self.assertRaisesRegex(RuntimeError, "plan_id"):
            buf_a.group_reduce(
                inputs=[self_x],
                plan=red_plan_1,
                acc_reduce=False,
                pre_staged_descriptors=staged_red_a2,
            )
        self.assertEqual(buf_a.epoch, ep_a_before)

        cast_plan_1 = symm.compile_group_cast_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=self_in_per_rank,
            output_split_sizes_per_rank=self_out_per_rank,
            dst_indices_per_rank=self_cast_dsts_per_rank,
            src_index_per_rank=self_dst_per_rank,
            input_tb=tb_512,
        )
        cast_plan_2 = symm.compile_group_cast_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=self_in_per_rank,
            output_split_sizes_per_rank=self_out_per_rank,
            dst_indices_per_rank=self_cast_dsts_per_rank,
            src_index_per_rank=self_dst_per_rank,
            input_tb=tb_512,
        )
        staged_cast_a1 = buf_a.upload_plan_descriptors(cast_plan_1)
        staged_cast_a2 = buf_a.upload_plan_descriptors(cast_plan_2)

        with self.assertRaisesRegex(RuntimeError, "SymmBuffer instance"):
            buf_b.group_cast(
                inputs=[self_x],
                plan=cast_plan_1,
                force_sm_send=True,
                pre_staged_descriptors=staged_cast_a1,
            )
        self.assertEqual(buf_b.epoch, ep_b_before)

        with self.assertRaisesRegex(RuntimeError, "plan_id"):
            buf_a.group_cast(
                inputs=[self_x],
                plan=cast_plan_1,
                force_sm_send=True,
                pre_staged_descriptors=staged_cast_a2,
            )
        self.assertEqual(buf_a.epoch, ep_a_before)

    def _run_deferred_epilogue_macro_chunk_and_determinism(
        self, mixed_case: SymmReduceRouteCase
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce deferred_epilogue_macro_chunk_and_determinism ws={ws}",
                flush=True,
            )

        in_splits = mixed_case.input_split_sizes_per_rank[rank]
        out_splits = mixed_case.output_split_sizes_per_rank[rank]
        dst_idx = mixed_case.dst_index_per_rank[rank]
        src_idxs = mixed_case.src_indices_per_rank[rank]
        in_tok = sum(in_splits)
        out_tok = sum(out_splits)

        # 1. FP32 sum acc_reduce=True with tail tiles (3x24 = 72 elems = 18 vecs < 128-vec warp tile):
        #    deterministic=False (SM90 cp.reduce.async.bulk.add.f32) vs deterministic=True /
        #    torch.use_deterministic_algorithms(True) / MAGI_ATTENTION_DETERMINISTIC_MODE=1.
        tail_shape_in = (in_tok, 3, 24)
        tail_shape_out = (out_tok, 3, 24)
        x_f32 = self._make_seeded_tensor(
            tail_shape_in, torch.float32, seed=910000 + rank
        )
        init_f32 = self._make_seeded_tensor(
            tail_shape_out, torch.float32, seed=915000 + rank
        )
        ref_det_outs, _ = self._run_exact_reduce_reference(
            inputs=[x_f32],
            init_outputs=[init_f32],
            input_lse=None,
            init_output_lse=None,
            reduce_op="sum",
            acc_reduce=True,
            comm_dtype=torch.float32,
            route_case=mixed_case,
        )
        det_hdict: dict[str, GrpCollHandle | None] = {}

        for async_flag in (False, True):
            out_nondet = init_f32.clone()
            w_nd = group_reduce(
                input=x_f32,
                output=out_nondet,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=async_flag,
                reduce_op="sum",
                acc_reduce=True,
                deterministic=False,
                native_grpcoll_handle_dict=det_hdict,
            )
            w_nd.wait_post_process()
            self._assert_reduce_match(
                out_nondet,
                None,
                ref_det_outs,
                None,
                out_tok,
                f"f32_bulk_atomic_add/async={async_flag}",
                bitwise=False,
                atol=1e-5,
                rtol=1e-5,
            )

            # Verify 0-source split cells keep exact init_f32 bits even under cp.reduce.async.bulk.add.f32.
            cur_tok = 0
            for sp_len, sp_srcs in zip(out_splits, src_idxs):
                if sp_len > 0 and len(sp_srcs) == 0:
                    self.assertTrue(
                        torch.equal(
                            out_nondet[cur_tok : cur_tok + sp_len],
                            init_f32[cur_tok : cur_tok + sp_len],
                        ),
                        msg="0-source acc_reduce=True slice modified under deterministic=False",
                    )
                cur_tok += sp_len

            out_det_a = init_f32.clone()
            out_det_b = init_f32.clone()
            for out_buf in (out_det_a, out_det_b):
                group_reduce(
                    input=x_f32,
                    output=out_buf,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=async_flag,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=True,
                    native_grpcoll_handle_dict=det_hdict,
                ).wait_post_process()
            self.assertTrue(torch.equal(out_det_a, out_det_b))
            self._assert_reduce_match(
                out_det_a,
                None,
                ref_det_outs,
                None,
                out_tok,
                f"f32_deterministic_kwarg/async={async_flag}",
                bitwise=True,
            )

        prev_torch_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            out_torch_det = init_f32.clone()
            group_reduce(
                input=x_f32,
                output=out_torch_det,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                deterministic=False,
                native_grpcoll_handle_dict=det_hdict,
            ).wait_post_process()
            self._assert_reduce_match(
                out_torch_det,
                None,
                ref_det_outs,
                None,
                out_tok,
                "f32_torch_deterministic_algorithms",
                bitwise=True,
            )
        finally:
            torch.use_deterministic_algorithms(prev_torch_det)

        with switch_env("MAGI_ATTENTION_DETERMINISTIC_MODE", "1"):
            out_env_det = init_f32.clone()
            group_reduce(
                input=x_f32,
                output=out_env_det,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
                dst_index=dst_idx,
                src_indices=src_idxs,
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                deterministic=False,
                native_grpcoll_handle_dict=det_hdict,
            ).wait_post_process()
            self._assert_reduce_match(
                out_env_det,
                None,
                ref_det_outs,
                None,
                out_tok,
                "f32_env_deterministic_mode",
                bitwise=True,
            )

        # 2. Deferred epilogue in-flight depth (1, 2, and 5 > num_slots auto-flush),
        #    wait_stream == caller_stream & wait_stream != caller_stream, shared acc_reduce=True
        #    accumulator across auto-flushed stages, cast TMA send (fp32 -> bf16), acc_reduce=False,
        #    sum / avg / lse, and defer_epilogue=False vs True equivalence.
        prod_stream = torch.cuda.Stream(device=self.device)
        cons_stream = torch.cuda.Stream(device=self.device)
        default_stream = torch.cuda.default_stream(self.device)

        for inflight_depth in (1, 2, 5):
            stage_xs = [
                self._make_seeded_tensor(
                    (in_tok, 4, 32),
                    torch.float32,
                    seed=920000 + inflight_depth * 100 + st * 17 + rank,
                )
                for st in range(inflight_depth)
            ]
            stage_lses = [
                self._make_seeded_tensor(
                    (in_tok, 4),
                    torch.float32,
                    seed=925000 + inflight_depth * 100 + st * 17 + rank,
                )
                for st in range(inflight_depth)
            ]
            for reduce_op in ("sum", "avg", "lse"):
                for acc_flag in (False, True):
                    c_dtype = (
                        torch.bfloat16
                        if (reduce_op != "avg" and inflight_depth == 2)
                        else torch.float32
                    )
                    pipe_hdict: dict[str, GrpCollHandle | None] = {}
                    works: list[Any] = []
                    refs: list[tuple[list[torch.Tensor], torch.Tensor | None]] = []
                    out_args: list[torch.Tensor | None] = []
                    lse_args: list[torch.Tensor | None] = []

                    for st in range(inflight_depth):
                        init_o = (
                            self._make_seeded_tensor(
                                (out_tok, 4, 32),
                                torch.float32,
                                seed=930000 + st * 19 + rank,
                            )
                            if acc_flag
                            else None
                        )
                        init_l = (
                            self._make_seeded_tensor(
                                (out_tok, 4),
                                torch.float32,
                                seed=935000 + st * 19 + rank,
                            )
                            if (acc_flag and reduce_op == "lse")
                            else None
                        )
                        ref_o, ref_l = self._run_exact_reduce_reference(
                            inputs=[stage_xs[st]],
                            init_outputs=[init_o] if init_o is not None else None,
                            input_lse=stage_lses[st] if reduce_op == "lse" else None,
                            init_output_lse=init_l,
                            reduce_op=reduce_op,
                            acc_reduce=acc_flag,
                            comm_dtype=c_dtype,
                            route_case=mixed_case,
                        )
                        refs.append((ref_o, ref_l))
                        out_args.append(init_o.clone() if init_o is not None else None)
                        lse_args.append(init_l.clone() if init_l is not None else None)

                    prod_stream.wait_stream(default_stream)
                    cons_stream.wait_stream(default_stream)
                    with torch.cuda.stream(prod_stream):
                        for st in range(inflight_depth):
                            stage_xs[st].record_stream(prod_stream)
                            if reduce_op == "lse":
                                stage_lses[st].record_stream(prod_stream)
                            out_st = out_args[st]
                            if out_st is not None:
                                out_st.record_stream(prod_stream)
                            lse_st = lse_args[st]
                            if lse_st is not None:
                                lse_st.record_stream(prod_stream)
                            w_st = group_reduce(
                                input=stage_xs[st],
                                output=out_st,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=True,
                                reduce_op=reduce_op,
                                acc_reduce=acc_flag,
                                comm_dtype=c_dtype,
                                input_lse=stage_lses[st]
                                if reduce_op == "lse"
                                else None,
                                output_lse=lse_st,
                                deterministic=True,
                                buffer_name=GrpCollBufferName.GroupCastDefault,
                                native_grpcoll_handle_dict=pipe_hdict,
                            )
                            works.append(w_st)

                    # Exercise wait_stream == caller_stream (depth 1) and wait_stream != caller_stream (depth 2, 5).
                    wait_s = prod_stream if inflight_depth == 1 else cons_stream
                    got_results: list[
                        tuple[torch.Tensor | list[torch.Tensor], torch.Tensor | None]
                    ] = []
                    with torch.cuda.stream(wait_s):
                        for w_st in works:
                            res = w_st.wait_post_process()
                            gx, gl = res if reduce_op == "lse" else (res, None)
                            got_results.append((gx, gl))
                    default_stream.wait_stream(prod_stream)
                    default_stream.wait_stream(cons_stream)
                    for st, (gx, gl) in enumerate(got_results):
                        ref_o, ref_l = refs[st]
                        self._assert_reduce_match(
                            gx,
                            gl,
                            ref_o,
                            ref_l,
                            out_tok,
                            f"deferred_depth={inflight_depth}/{reduce_op}/acc={acc_flag}/st={st}",
                            bitwise=True,
                        )

        # Shared output accumulator across 5 back-to-back in-flight stages (mirrors DistAttnFunc.backward dkv).
        shared_acc_hdict: dict[str, GrpCollHandle | None] = {}
        shared_init = self._make_seeded_tensor(
            (out_tok, 4, 32), torch.bfloat16, seed=940000 + rank
        )
        shared_got = shared_init.clone()
        shared_ref = shared_init.clone()
        shared_works = []
        for st in range(5):
            x_bf16 = self._make_seeded_tensor(
                (in_tok, 4, 32), torch.bfloat16, seed=941000 + st * 29 + rank
            )
            ref_step, _ = self._run_exact_reduce_reference(
                inputs=[x_bf16],
                init_outputs=[shared_ref],
                input_lse=None,
                init_output_lse=None,
                reduce_op="sum",
                acc_reduce=True,
                comm_dtype=torch.bfloat16,
                route_case=mixed_case,
            )
            shared_ref = ref_step[0]
            shared_works.append(
                group_reduce(
                    input=x_bf16,
                    output=shared_got,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_index=dst_idx,
                    src_indices=src_idxs,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=True,
                    buffer_name=GrpCollBufferName.GroupCastDefault,
                    native_grpcoll_handle_dict=shared_acc_hdict,
                )
            )
        for w_sh in shared_works:
            w_sh.wait_post_process()
        self._assert_reduce_match(
            shared_got,
            None,
            [shared_ref],
            None,
            out_tok,
            "deferred_shared_accumulator_5_stages",
            bitwise=True,
        )

        # Verify defer_epilogue=False async dual-stream matches defer_epilogue=True, and C++ rejects
        # defer_epilogue=True when async_op=False.
        dual_out = init_f32.clone()
        group_reduce(
            input=x_f32,
            output=dual_out,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
            dst_index=dst_idx,
            src_indices=src_idxs,
            group=self.process_group,
            async_op=True,
            reduce_op="sum",
            acc_reduce=True,
            deterministic=True,
            defer_epilogue=False,
            native_grpcoll_handle_dict=det_hdict,
        ).wait_post_process()
        self._assert_reduce_match(
            dual_out,
            None,
            ref_det_outs,
            None,
            out_tok,
            "dual_stream_defer_false",
            bitwise=True,
        )

        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        self_plan = symm.compile_group_reduce_plan(
            rank=rank,
            world_size=ws,
            input_split_sizes_per_rank=[[2] for _ in range(ws)],
            output_split_sizes_per_rank=[[2] for _ in range(ws)],
            dst_index_per_rank=[[r] for r in range(ws)],
            src_indices_per_rank=[[[r]] for r in range(ws)],
            input_tb=[512],
            comm_tb=[512],
            output_tb=[512],
        )
        x_self = torch.ones((2, 4, 32), dtype=torch.float32, device=self.device)
        with self.assertRaisesRegex(
            RuntimeError, "defer_epilogue=true requires async_op=true"
        ):
            gr_buf.native_buffer.group_reduce(
                inputs=[x_self],
                plan=self_plan,
                acc_reduce=False,
                async_op=False,
                defer_epilogue=True,
            )

        # 3. Large multi-macro-chunk single-peer (pair) and multi-peer (a2a) payloads crossing
        #    many 512 KiB / 4 MiB macro-chunks + bulk >= 8 MiB/peer 0-SM Copy Engine send +
        #    deferred 132-SM reduce + unaligned token counts and tail tiles.
        if ws >= 2:
            pair_dst = (rank + 1) % ws
            pair_src = (rank - 1 + ws) % ws

            # 3a) Unaligned tail-tile pair (4321 tokens x [3, 24] fp32 = 1.24 MiB, tb=288B -> 18 tail vecs)
            tail_toks = 4321
            tail_pat = (
                torch.arange(
                    tail_toks * 3 * 24, dtype=torch.float32, device=self.device
                )
                .remainder(23.0)
                .sub(11.0)
                .mul(0.0625)
                .view(tail_toks, 3, 24)
            )
            tail_in = (tail_pat * float(rank + 1)).contiguous()
            tail_init = (tail_pat * 0.25).contiguous()
            tail_expected = tail_init + tail_pat * float(pair_src + 1)
            tail_hdict: dict[str, GrpCollHandle | None] = {}
            for async_mode in (False, True):
                for det_mode in (False, True):
                    tail_out = tail_init.clone()
                    group_reduce(
                        input=tail_in,
                        output=tail_out,
                        input_split_sizes=[tail_toks],
                        output_split_sizes=[tail_toks],
                        dst_index=[pair_dst],
                        src_indices=[[pair_src]],
                        group=self.process_group,
                        async_op=async_mode,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=det_mode,
                        native_grpcoll_handle_dict=tail_hdict,
                    ).wait_post_process()
                    self.assertTrue(
                        torch.equal(tail_out, tail_expected),
                        msg=f"tail_pair_fp32 mismatch async={async_mode} det={det_mode}",
                    )

            # 3b) Bulk 10 MiB pair (5123 tokens x [16, 64] bf16 = 10.006 MiB > 8 MiB CE threshold & 20 macro-chunks)
            pair_toks = 5123
            base_pat = (
                torch.arange(
                    pair_toks * 16 * 64, dtype=torch.float32, device=self.device
                )
                .remainder(29.0)
                .sub(14.0)
                .mul(0.0625)
                .to(torch.bfloat16)
                .view(pair_toks, 16, 64)
            )
            pair_in = (base_pat * float(rank + 1)).contiguous()
            pair_expected = (base_pat * float(pair_src + 1)).contiguous()
            pair_hdict: dict[str, GrpCollHandle | None] = {}

            for async_mode in (False, True):
                for force_sm in (False, True):
                    pair_got = group_reduce(
                        input=pair_in,
                        output=None,
                        input_split_sizes=[pair_toks],
                        output_split_sizes=[pair_toks],
                        dst_index=[pair_dst],
                        src_indices=[[pair_src]],
                        group=self.process_group,
                        async_op=async_mode,
                        reduce_op="sum",
                        acc_reduce=False,
                        force_sm_send=force_sm,
                        native_grpcoll_handle_dict=pair_hdict,
                    ).wait_post_process()
                    self.assertTrue(
                        torch.equal(pair_got, pair_expected),
                        msg=f"large_pair_10mb mismatch async={async_mode} force_sm={force_sm}",
                    )

            # 3c) Multi-peer a2a with unaligned token count (4355 tokens x [16, 64] bf16 = 8.506 MiB/peer
            #     -> up to 68 MiB total across 8 ranks, exercising >16 macro-chunk waves in sync mode
            #     and 0-SM bulk Copy Engine + 132-SM deferred reduce in async_op=True mode!).
            a2a_toks = 4355
            a2a_pat = (
                torch.arange(
                    a2a_toks * 16 * 64, dtype=torch.float32, device=self.device
                )
                .remainder(17.0)
                .sub(8.0)
                .mul(0.03125)
                .to(torch.bfloat16)
                .view(a2a_toks, 16, 64)
            )
            a2a_in_chunks = [
                (a2a_pat * float((rank + 1) * (dst + 1))).contiguous()
                for dst in range(ws)
                if dst != rank
            ]
            a2a_in = torch.cat(a2a_in_chunks, dim=0) if a2a_in_chunks else a2a_pat[:0]
            a2a_in_splits = [a2a_toks] * (ws - 1)
            a2a_dst_idx = [dst for dst in range(ws) if dst != rank]
            a2a_src_list = [src for src in range(ws) if src != rank]
            a2a_init = (a2a_pat * 0.5).contiguous()

            acc_f32 = a2a_init.float()
            for src in a2a_src_list:
                acc_f32 = acc_f32 + (a2a_pat * float((src + 1) * (rank + 1))).float()
            a2a_expected = acc_f32.to(torch.bfloat16)

            a2a_hdict: dict[str, GrpCollHandle | None] = {}
            for async_mode in (False, True):
                a2a_out = a2a_init.clone()
                group_reduce(
                    input=a2a_in,
                    output=a2a_out,
                    input_split_sizes=a2a_in_splits,
                    output_split_sizes=[a2a_toks],
                    dst_index=a2a_dst_idx,
                    src_indices=[a2a_src_list],
                    group=self.process_group,
                    async_op=async_mode,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=True,
                    native_grpcoll_handle_dict=a2a_hdict,
                ).wait_post_process()
                self.assertTrue(
                    torch.equal(a2a_out, a2a_expected),
                    msg=f"large_a2a_8p5mb_per_peer mismatch async={async_mode}",
                )

    def _run_sync_fast_path_stream_switching_and_utmastg_readback(
        self,
        mixed_case: SymmReduceRouteCase,
        asym_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce sync_fast_path_stream_switching_and_utmastg_readback ws={ws}",
                flush=True,
            )

        s1 = torch.cuda.Stream(device=self.device)
        s2 = torch.cuda.Stream(device=self.device)
        default_s = torch.cuda.default_stream(self.device)

        # 1. Stream-switching interplay across > 4 * num_slots (12 epochs on N_B = 2) with
        #    in-kernel watchdog enabled across mixed and asymmetric 0-send / 0-output routes:
        #    sync single-stream on s1 -> async defer_epilogue=True on s1 waited on s2 ->
        #    async defer_epilogue=False on s2 waited on default_stream 0 -> sync on default_stream 0.
        with switch_env("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", "5000"):
            for rc in (mixed_case, asym_case):
                in_splits = rc.input_split_sizes_per_rank[rank]
                out_splits = rc.output_split_sizes_per_rank[rank]
                dst_idx = rc.dst_index_per_rank[rank]
                src_idxs = rc.src_indices_per_rank[rank]
                in_tok = sum(in_splits)
                out_tok = sum(out_splits)
                hdict: dict[str, GrpCollHandle | None] = {}

                prepared: list[
                    tuple[
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.dtype,
                        list[torch.Tensor],
                        torch.Tensor | None,
                    ]
                ] = []
                for ep in range(12):
                    c_dtype = torch.bfloat16 if ep % 2 == 1 else torch.float32
                    x_ep = self._make_seeded_tensor(
                        (in_tok, 4, 32), torch.float32, seed=960000 + ep * 41 + rank
                    )
                    l_ep = self._make_seeded_tensor(
                        (in_tok, 4), torch.float32, seed=961000 + ep * 41 + rank
                    )
                    o_ep = self._make_seeded_tensor(
                        (out_tok, 4, 32), torch.float32, seed=962000 + ep * 41 + rank
                    )
                    ol_ep = self._make_seeded_tensor(
                        (out_tok, 4), torch.float32, seed=963000 + ep * 41 + rank
                    )
                    ref_x, ref_l = self._run_exact_reduce_reference(
                        inputs=[x_ep],
                        init_outputs=[o_ep],
                        input_lse=l_ep,
                        init_output_lse=ol_ep,
                        reduce_op="lse",
                        acc_reduce=True,
                        comm_dtype=c_dtype,
                        route_case=rc,
                    )
                    prepared.append((x_ep, l_ep, o_ep, ol_ep, c_dtype, ref_x, ref_l))

                for ep, (x_ep, l_ep, o_ep, ol_ep, c_dtype, ref_x, ref_l) in enumerate(
                    prepared
                ):
                    mode = ep % 4
                    if mode == 0:
                        s1.wait_stream(default_s)
                        with torch.cuda.stream(s1):
                            out_buf = o_ep.clone()
                            lse_buf = ol_ep.clone()
                            group_reduce(
                                input=x_ep,
                                output=out_buf,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=False,
                                reduce_op="lse",
                                acc_reduce=True,
                                comm_dtype=c_dtype,
                                input_lse=l_ep,
                                output_lse=lse_buf,
                                native_grpcoll_handle_dict=hdict,
                            ).wait_post_process()
                            readback_out = out_buf.clone()
                            readback_lse = lse_buf.clone()
                        default_s.wait_stream(s1)
                    elif mode == 1:
                        s1.wait_stream(default_s)
                        with torch.cuda.stream(s1):
                            out_buf = o_ep.clone()
                            lse_buf = ol_ep.clone()
                            w = group_reduce(
                                input=x_ep,
                                output=out_buf,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=True,
                                reduce_op="lse",
                                acc_reduce=True,
                                comm_dtype=c_dtype,
                                input_lse=l_ep,
                                output_lse=lse_buf,
                                defer_epilogue=True,
                                native_grpcoll_handle_dict=hdict,
                            )
                        s2.wait_stream(s1)
                        with torch.cuda.stream(s2):
                            w.wait_post_process()
                            readback_out = out_buf.clone()
                            readback_lse = lse_buf.clone()
                        default_s.wait_stream(s2)
                    elif mode == 2:
                        s2.wait_stream(default_s)
                        with torch.cuda.stream(s2):
                            out_buf = o_ep.clone()
                            lse_buf = ol_ep.clone()
                            w = group_reduce(
                                input=x_ep,
                                output=out_buf,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=True,
                                reduce_op="lse",
                                acc_reduce=True,
                                comm_dtype=c_dtype,
                                input_lse=l_ep,
                                output_lse=lse_buf,
                                defer_epilogue=False,
                                native_grpcoll_handle_dict=hdict,
                            )
                        with torch.cuda.stream(default_s):
                            w.wait_post_process()
                            readback_out = out_buf.clone()
                            readback_lse = lse_buf.clone()
                    else:
                        with torch.cuda.stream(default_s):
                            out_buf = o_ep.clone()
                            lse_buf = ol_ep.clone()
                            group_reduce(
                                input=x_ep,
                                output=out_buf,
                                input_split_sizes=in_splits,
                                output_split_sizes=out_splits,
                                dst_index=dst_idx,
                                src_indices=src_idxs,
                                group=self.process_group,
                                async_op=False,
                                reduce_op="lse",
                                acc_reduce=True,
                                comm_dtype=c_dtype,
                                input_lse=l_ep,
                                output_lse=lse_buf,
                                native_grpcoll_handle_dict=hdict,
                            ).wait_post_process()
                            readback_out = out_buf.clone()
                            readback_lse = lse_buf.clone()

                    self._assert_reduce_match(
                        readback_out,
                        readback_lse,
                        ref_x,
                        ref_l,
                        out_tok,
                        f"reduce_switch/{rc.name}/ep={ep}",
                        bitwise=True,
                    )

        # 2. Rapid multi-wave back-to-back consumer readback verification across UTMASTG (bf16/fp32
        #    sum/avg/lse) and UTMAREDG (non-deterministic fp32 sum acc_reduce=True) without any
        #    intervening host sync, plus large (> 32 MiB) synchronous cooperative macro-chunk streaming.
        wave_toks = 1024
        peers = [p for p in range(ws) if p != rank] if ws > 1 else [0]
        wave_in_splits = [wave_toks] * len(peers)
        wave_dst_idx = list(peers)
        wave_out_splits = [wave_toks]
        wave_src_idxs = [list(peers)]

        base_vec = (
            torch.arange(wave_toks * 8 * 64, dtype=torch.float32, device=self.device)
            .remainder(19.0)
            .sub(9.0)
            .mul(0.0625)
            .view(wave_toks, 8, 64)
        )
        wave_in_f32 = torch.cat(
            [(base_vec * float((rank + 1) * (dst + 1))).contiguous() for dst in peers],
            dim=0,
        )
        wave_expected_single = torch.zeros_like(base_vec)
        for src in peers:
            wave_expected_single = wave_expected_single + base_vec * float(
                (src + 1) * (rank + 1)
            )

        wave_hdict: dict[str, GrpCollHandle | None] = {}
        num_waves = 16
        running_out = (base_vec * 0.5).contiguous()
        consumer_snapshots: list[torch.Tensor] = []
        s1.wait_stream(default_s)
        with torch.cuda.stream(s1):
            wave_in_f32.record_stream(s1)
            running_out.record_stream(s1)
            for w_idx in range(num_waves):
                group_reduce(
                    input=wave_in_f32,
                    output=running_out,
                    input_split_sizes=wave_in_splits,
                    output_split_sizes=wave_out_splits,
                    dst_index=wave_dst_idx,
                    src_indices=wave_src_idxs,
                    group=self.process_group,
                    async_op=False,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=(w_idx % 2 == 1),
                    native_grpcoll_handle_dict=wave_hdict,
                ).wait_post_process()
                # Immediate back-to-back consumer kernel reading UTMASTG / UTMAREDG output on s1.
                consumer_snapshots.append((running_out * 1.0 + 0.0).clone())

        default_s.wait_stream(s1)
        torch.cuda.synchronize(self.device)
        expected_acc = base_vec * 0.5
        for w_idx, snap in enumerate(consumer_snapshots):
            expected_acc = expected_acc + wave_expected_single
            torch.testing.assert_close(
                snap,
                expected_acc,
                atol=1e-4,
                rtol=1e-5,
                msg=f"utmastg_utmaredg_back_to_back_wave_{w_idx}",
            )

        if ws >= 2:
            # Large synchronous (> 16 MiB/peer and > 32 MiB total staging on every ws >= 2)
            # dual-stream cooperative macro-chunk path.
            target_large_bytes = max(36, 18 * max(1, ws - 1)) * 1024 * 1024
            large_toks = ceil_toks = (
                target_large_bytes // (max(1, ws - 1) * 16 * 64 * 2) + 17
            )
            large_pat = (
                torch.arange(
                    ceil_toks * 16 * 64, dtype=torch.float32, device=self.device
                )
                .remainder(13.0)
                .sub(6.0)
                .mul(0.0625)
                .to(torch.bfloat16)
                .view(large_toks, 16, 64)
            )
            rem_peers = [p for p in range(ws) if p != rank]
            large_in = torch.cat(
                [(large_pat * float(rank + 1 + p)).contiguous() for p in rem_peers],
                dim=0,
            )
            large_exp_f32 = torch.zeros(
                (large_toks, 16, 64), dtype=torch.float32, device=self.device
            )
            for src in rem_peers:
                large_exp_f32 = (
                    large_exp_f32 + (large_pat * float(src + 1 + rank)).float()
                )
            large_exp = large_exp_f32.to(torch.bfloat16)
            large_hdict: dict[str, GrpCollHandle | None] = {}
            for _ in range(4):
                got_large = group_reduce(
                    input=large_in,
                    output=None,
                    input_split_sizes=[large_toks] * len(rem_peers),
                    output_split_sizes=[large_toks],
                    dst_index=rem_peers,
                    src_indices=[rem_peers],
                    group=self.process_group,
                    async_op=False,
                    reduce_op="sum",
                    acc_reduce=False,
                    deterministic=True,
                    native_grpcoll_handle_dict=large_hdict,
                ).wait_post_process()
                self.assertTrue(
                    torch.equal(got_large, large_exp),
                    msg=f"large_sync_dual_stream_coop_macro_chunk mismatch ws={ws}",
                )

    def _run_multimem_single_hop_and_deterministic_toggle_matrix(
        self,
        mixed_case: SymmReduceRouteCase,
        asym_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce multimem_single_hop_and_deterministic_toggle_matrix ws={ws}",
                flush=True,
            )

        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        cc_major, _ = torch.cuda.get_device_capability(self.device)
        if ws == 1:
            self.assertFalse(gr_buf.context.supports_multimem)
        elif cc_major >= 9:
            self.assertTrue(gr_buf.context.supports_multimem)

        # Build dedicated multimem route topologies:
        # (a) symmetric all-peer fanin (every rank reduces from all ws ranks)
        # (b) asymmetric (ws-1)->1 fanin onto rank 0 (ranks 1..ws-1 have 0 output tokens, rank 0 sends 0 tokens)
        # (c) mixed_case & asym_case (0 + 1 + K-source splits + empty ranks)
        route_cases: list[SymmReduceRouteCase] = [mixed_case, asym_case]
        if ws >= 2:
            fanin_tok = 37
            fanin_out = [[fanin_tok] for _ in range(ws)]
            fanin_src = [[list(range(ws))] for _ in range(ws)]
            fanin_in = [[fanin_tok] * ws for _ in range(ws)]
            fanin_dst = [list(range(ws)) for _ in range(ws)]
            route_cases.append(
                SymmReduceRouteCase(
                    name="mm_sym_fanin_unaligned",
                    world_size=ws,
                    input_split_sizes_per_rank=fanin_in,
                    output_split_sizes_per_rank=fanin_out,
                    dst_index_per_rank=fanin_dst,
                    src_indices_per_rank=fanin_src,
                )
            )

            skew_tok = 53
            skew_out = [[skew_tok] if r == 0 else [] for r in range(ws)]
            skew_src = [[list(range(1, ws))] if r == 0 else [] for r in range(ws)]
            skew_in = [[] if r == 0 else [skew_tok] for r in range(ws)]
            skew_dst = [[] if r == 0 else [0] for r in range(ws)]
            if ws >= 3:
                route_cases.append(
                    SymmReduceRouteCase(
                        name="mm_skew_remote_only_to_rank0",
                        world_size=ws,
                        input_split_sizes_per_rank=skew_in,
                        output_split_sizes_per_rank=skew_out,
                        dst_index_per_rank=skew_dst,
                        src_indices_per_rank=skew_src,
                    )
                )

        dtype_configs: list[tuple[torch.dtype, torch.dtype, int, float]] = [
            (torch.bfloat16, torch.bfloat16, 2, 2e-2),
            (torch.float16, torch.float16, 1, 1e-2),
            (torch.float32, torch.float32, 3, 1e-4),
            (torch.float64, torch.float64, 1, 1e-11),
            (torch.float32, torch.bfloat16, 2, 2e-2),
            (torch.bfloat16, torch.float32, 1, 2e-2),
        ]

        exec_modes: list[tuple[bool, bool | None, bool]] = [
            (False, None, False),
            (True, False, False),
            (True, False, True),
            (True, True, True),
        ]

        for rc in route_cases:
            in_splits = rc.input_split_sizes_per_rank[rank]
            out_splits = rc.output_split_sizes_per_rank[rank]
            dst_idx = rc.dst_index_per_rank[rank]
            src_idxs = rc.src_indices_per_rank[rank]
            in_tok = sum(in_splits)
            out_tok = sum(out_splits)
            hdict: dict[str, GrpCollHandle | None] = {}

            for cfg_idx, (dt, c_dt, num_groups, tol) in enumerate(dtype_configs):
                # Test both small per-token width (H=1, D=8 -> 16B/32B/64B cross-token coalescing)
                # and multi-tile per-token width (H=4, D=36 -> tail tile coverage).
                shape_tail = (1, 8) if cfg_idx % 2 == 0 else (4, 36)
                inputs = [
                    self._make_seeded_tensor(
                        (in_tok, *shape_tail),
                        dt,
                        seed=970000 + cfg_idx * 97 + rank * 7 + g,
                    )
                    for g in range(num_groups)
                ]
                for acc_flag in (False, True):
                    init_outs = (
                        [
                            self._make_seeded_tensor(
                                (out_tok, *shape_tail),
                                dt,
                                seed=975000 + cfg_idx * 97 + rank * 7 + g,
                            )
                            for g in range(num_groups)
                        ]
                        if acc_flag
                        else None
                    )
                    ref_outs, _ = self._run_exact_reduce_reference(
                        inputs=inputs,
                        init_outputs=init_outs,
                        input_lse=None,
                        init_output_lse=None,
                        reduce_op="sum",
                        acc_reduce=acc_flag,
                        comm_dtype=c_dt,
                        route_case=rc,
                    )

                    for async_flag, defer_flag, force_sm in exec_modes:
                        out_arg_list = (
                            [t.clone() for t in init_outs]
                            if init_outs is not None
                            else None
                        )
                        out_arg: torch.Tensor | list[torch.Tensor] | None = (
                            None
                            if out_arg_list is None
                            else (out_arg_list[0] if num_groups == 1 else out_arg_list)
                        )
                        kw_extra: dict[str, Any] = {}
                        if defer_flag is not None:
                            kw_extra["defer_epilogue"] = defer_flag

                        w = group_reduce(
                            input=inputs[0] if num_groups == 1 else inputs,
                            output=out_arg,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_index=dst_idx,
                            src_indices=src_idxs,
                            group=self.process_group,
                            async_op=async_flag,
                            reduce_op="sum",
                            acc_reduce=acc_flag,
                            comm_dtype=c_dt,
                            force_sm_send=force_sm,
                            deterministic=False,
                            native_grpcoll_handle_dict=hdict,
                            **kw_extra,
                        )
                        got_x = w.wait_post_process()
                        self._assert_reduce_match(
                            got_x,
                            None,
                            ref_outs,
                            None,
                            out_tok,
                            f"mm_sum/{rc.name}/{dt}->{c_dt}/g={num_groups}/acc={acc_flag}"
                            f"/async={async_flag}/defer={defer_flag}/sm={force_sm}",
                            bitwise=False,
                            atol=tol,
                            rtol=tol,
                        )

        # Dynamic epoch-by-epoch toggling between deterministic=False (NVSwitch multimem) and
        # deterministic=True (two-hop rank-ordered) + defer_epilogue=True/False FIFO interleaving
        # on a shared accumulator across 10 epochs (> 4 * num_slots) reusing one cached handle!
        if ws >= 2:
            tog_tok = 64
            tog_in = [tog_tok] * ws
            tog_dst = list(range(ws))
            tog_out = [tog_tok]
            tog_src = [list(range(ws))]
            tog_rc = SymmReduceRouteCase(
                name="mm_toggle_shared_acc",
                world_size=ws,
                input_split_sizes_per_rank=[tog_in for _ in range(ws)],
                output_split_sizes_per_rank=[tog_out for _ in range(ws)],
                dst_index_per_rank=[tog_dst for _ in range(ws)],
                src_indices_per_rank=[tog_src for _ in range(ws)],
            )
            tog_hdict: dict[str, GrpCollHandle | None] = {}
            shared_acc = self._make_seeded_tensor(
                (tog_tok, 8, 32), torch.float32, seed=980000 + rank
            )
            ref_acc = shared_acc.clone()
            inflight_works = []
            for ep in range(10):
                x_ep = self._make_seeded_tensor(
                    (tog_tok * ws, 8, 32),
                    torch.float32,
                    seed=981000 + ep * 31 + rank,
                )
                ref_step, _ = self._run_exact_reduce_reference(
                    inputs=[x_ep],
                    init_outputs=[ref_acc],
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=torch.float32,
                    route_case=tog_rc,
                )
                ref_acc = ref_step[0]
                async_ep = ep % 3 != 2
                defer_ep = ep % 2 == 0
                det_ep = ep % 3 == 1
                kw_ep: dict[str, Any] = {}
                if async_ep:
                    kw_ep["defer_epilogue"] = defer_ep
                w_ep = group_reduce(
                    input=x_ep,
                    output=shared_acc,
                    input_split_sizes=tog_in,
                    output_split_sizes=tog_out,
                    dst_index=tog_dst,
                    src_indices=tog_src,
                    group=self.process_group,
                    async_op=async_ep,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=det_ep,
                    native_grpcoll_handle_dict=tog_hdict,
                    **kw_ep,
                )
                inflight_works.append(w_ep)
            for w_ep in inflight_works:
                w_ep.wait_post_process()
            self._assert_reduce_match(
                shared_acc,
                None,
                [ref_acc],
                None,
                tog_tok,
                "mm_toggle_shared_acc_10_epochs",
                bitwise=False,
                atol=1e-4,
                rtol=1e-4,
            )

            # Bulk >= 8 MiB/peer 0-SM Copy Engine local stage + NVSwitch multimem reduction
            # on both symmetric fanin (defer_epilogue=False) and skewed (ws-1)->1 fanin (defer_epilogue=True).
            if ws >= 3:
                # 4608 * 16 * 128 * 2B = 18.0 MiB (> 8 MiB CE threshold and > 16 MiB macro-chunk threshold)
                bulk_toks = 4608
                pat = (
                    torch.arange(
                        bulk_toks * 16 * 128, dtype=torch.float32, device=self.device
                    )
                    .remainder(19.0)
                    .sub(9.0)
                    .mul(0.03125)
                    .to(torch.bfloat16)
                    .view(bulk_toks, 16, 128)
                )
                sk_in = pat[:0] if rank == 0 else (pat * float(rank)).contiguous()
                sk_in_splits = [] if rank == 0 else [bulk_toks]
                sk_dst = [] if rank == 0 else [0]
                sk_out_splits = [bulk_toks] if rank == 0 else []
                sk_src = [list(range(1, ws))] if rank == 0 else []
                sk_init = (pat * 0.5).contiguous() if rank == 0 else pat[:0]
                sk_hdict: dict[str, GrpCollHandle | None] = {}
                sk_ref = sk_init.float()
                if rank == 0:
                    for s_r in range(1, ws):
                        sk_ref = sk_ref + (pat * float(s_r)).float()
                for det_sync in (False, True):
                    sk_got_sync = sk_init.clone()
                    group_reduce(
                        input=sk_in,
                        output=sk_got_sync,
                        input_split_sizes=sk_in_splits,
                        output_split_sizes=sk_out_splits,
                        dst_index=sk_dst,
                        src_indices=sk_src,
                        group=self.process_group,
                        async_op=False,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=det_sync,
                        native_grpcoll_handle_dict=sk_hdict,
                    ).wait_post_process()
                    if rank == 0:
                        torch.testing.assert_close(
                            sk_got_sync.float(), sk_ref, atol=2e-2, rtol=2e-2
                        )
                for defer_bulk in (False, True):
                    sk_got = sk_init.clone()
                    group_reduce(
                        input=sk_in,
                        output=sk_got,
                        input_split_sizes=sk_in_splits,
                        output_split_sizes=sk_out_splits,
                        dst_index=sk_dst,
                        src_indices=sk_src,
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        defer_epilogue=defer_bulk,
                        deterministic=False,
                        native_grpcoll_handle_dict=sk_hdict,
                    ).wait_post_process()
                    if rank == 0:
                        torch.testing.assert_close(
                            sk_got.float(), sk_ref, atol=2e-2, rtol=2e-2
                        )

                # Shared-buffer slot-wraparound regression: interleave skewed (ws-1)->1 multimem
                # group_reduce with 1-source ring unicast group_reduce and zero-copy group_cast
                # on GrpCollBufferName.GroupCastDefault across 24 back-to-back epochs (> 4 slots)
                # so non-multimem reusers must wait for prior remote multimem.ld_reduce readers.
                ring_dst = (rank + 1) % ws
                ring_src = (rank - 1 + ws) % ws
                uni_toks = 512
                uni_pat = pat[:uni_toks]
                uni_in = (uni_pat * float(rank + 1)).contiguous()
                uni_ref = (uni_pat * float(ring_src + 1)).float()
                cast_in = (uni_pat * float(rank + 3)).contiguous()
                cast_ref = (uni_pat * float(ring_src + 3)).contiguous()
                mm_sh_hdict: dict[str, GrpCollHandle | None] = {}
                uni_sh_hdict: dict[str, GrpCollHandle | None] = {}
                cast_sh_hdict: dict[str, GrpCollHandle | None] = {}
                mm_works: list[tuple[Any, torch.Tensor]] = []
                uni_works: list[tuple[Any, torch.Tensor]] = []
                for _ in range(8):
                    mm_out_i = sk_init.clone()
                    w_mm = group_reduce(
                        input=sk_in,
                        output=mm_out_i,
                        input_split_sizes=sk_in_splits,
                        output_split_sizes=sk_out_splits,
                        dst_index=sk_dst,
                        src_indices=sk_src,
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        deterministic=False,
                        native_grpcoll_handle_dict=mm_sh_hdict,
                    )
                    mm_works.append((w_mm, mm_out_i))

                    w_cast = group_cast(
                        input=cast_in,
                        output=None,
                        input_split_sizes=[uni_toks],
                        output_split_sizes=[uni_toks],
                        dst_indices=[[ring_dst]],
                        src_index=[ring_src],
                        group=self.process_group,
                        async_op=True,
                        zero_copy=True,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        native_grpcoll_handle_dict=cast_sh_hdict,
                    )
                    assert isinstance(w_cast, GrpCollSymmCastResult)
                    cast_view = w_cast.wait_post_process()
                    self.assertTrue(torch.equal(cast_view, cast_ref))
                    w_cast.release()

                    uni_out_i = torch.zeros_like(uni_in, dtype=torch.float32)
                    w_uni = group_reduce(
                        input=uni_in.float(),
                        output=uni_out_i,
                        input_split_sizes=[uni_toks],
                        output_split_sizes=[uni_toks],
                        dst_index=[ring_dst],
                        src_indices=[[ring_src]],
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        comm_dtype=torch.bfloat16,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        deterministic=False,
                        native_grpcoll_handle_dict=uni_sh_hdict,
                    )
                    uni_works.append((w_uni, uni_out_i))

                for w_mm, mm_out_i in mm_works:
                    w_mm.wait_post_process()
                    if rank == 0:
                        torch.testing.assert_close(
                            mm_out_i.float(), sk_ref, atol=2e-2, rtol=2e-2
                        )
                for w_uni, uni_out_i in uni_works:
                    w_uni.wait_post_process()
                    torch.testing.assert_close(uni_out_i, uni_ref, atol=1e-3, rtol=1e-3)

    def _run_direct_symm_output_and_tma_bulk_optimizations(
        self,
        mixed_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce direct_symm_output_and_tma_bulk_optimizations ws={ws}",
                flush=True,
            )

        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )

        # 1. Item 4A: 1-hop direct symmetric output TMA atomic group_reduce across:
        #    - mixed_case (0-source + 1-source + multi-source splits) and 1-source multi-chunk a2a,
        #    - distinct per-rank slice offsets inside a shared collective symmetric tensor,
        #    - same-dtype (bf16, fp16, fp32 -> direct_tma_atomic_send_kernel) and
        #      cross-dtype (fp32 -> bf16 -> direct_cast_atomic_send_kernel),
        #    - multi-group [symm_g0, symm_g1] and mixed [symm_g0, plain_g1] fallback,
        #    - async_op=False, async_op=True (defer_epilogue=False and defer_epilogue=True).
        direct_routes: list[SymmReduceRouteCase] = [mixed_case]
        if ws >= 2:
            a2a_tok = (
                97  # 97 * 4 * 64 * 2B = 49,664 B (> 32 KiB TMA sub-chunk boundary)
            )
            a2a_in = [[a2a_tok] * (ws - 1) for _ in range(ws)]
            a2a_dst = [[d for d in range(ws) if d != r] for r in range(ws)]
            a2a_out = [[a2a_tok] * (ws - 1) for _ in range(ws)]
            a2a_src = [[[s] for s in range(ws) if s != r] for r in range(ws)]
            direct_routes.append(
                SymmReduceRouteCase(
                    name="direct_symm_1src_a2a_multichunk",
                    world_size=ws,
                    input_split_sizes_per_rank=a2a_in,
                    output_split_sizes_per_rank=a2a_out,
                    dst_index_per_rank=a2a_dst,
                    src_indices_per_rank=a2a_src,
                )
            )

            fanin_tok = 73
            fanin_in = [[fanin_tok] * ws for _ in range(ws)]
            fanin_dst = [list(range(ws)) for _ in range(ws)]
            fanin_out = [[fanin_tok] for _ in range(ws)]
            fanin_src = [[list(range(ws))] for _ in range(ws)]
            direct_routes.append(
                SymmReduceRouteCase(
                    name="direct_symm_balanced_fanin",
                    world_size=ws,
                    input_split_sizes_per_rank=fanin_in,
                    output_split_sizes_per_rank=fanin_out,
                    dst_index_per_rank=fanin_dst,
                    src_indices_per_rank=fanin_src,
                )
            )

        max_route_out_tok = max(
            sum(rc.output_split_sizes_per_rank[r])
            for rc in direct_routes
            for r in range(ws)
        )
        stride_per_rank = max_route_out_tok + 16
        total_symm_rows = stride_per_rank * ws + 16

        # Sequential BF16 TMA bulk atomic adds across up to 8 N(0, 1) terms can reach
        # intermediate magnitudes in [4, 8) (1 BF16 ULP = 0.03125) before cancellation.
        symm_dtype_cases: list[tuple[torch.dtype, torch.dtype, int, float]] = [
            (torch.bfloat16, torch.bfloat16, 2, 4e-2),
            (torch.float16, torch.float16, 1, 1e-2),
            (torch.float32, torch.float32, 2, 1e-4),
            (torch.float32, torch.bfloat16, 2, 4e-2),
        ]

        try:
            for dt_idx, (in_dt, out_dt, num_groups, tol) in enumerate(symm_dtype_cases):
                symm_pools = [
                    gr_buf.allocate_symm_tensor((total_symm_rows, 4, 64), dtype=out_dt)
                    for _ in range(num_groups)
                ]
                for pool_t in symm_pools:
                    self.assertEqual(int(pool_t.count_nonzero().item()), 0)

                for rc in direct_routes:
                    in_splits = rc.input_split_sizes_per_rank[rank]
                    out_splits = rc.output_split_sizes_per_rank[rank]
                    dst_idx = rc.dst_index_per_rank[rank]
                    src_idxs = rc.src_indices_per_rank[rank]
                    in_tok = sum(in_splits)
                    out_tok = sum(out_splits)
                    # Distinct non-zero slice offset per rank inside the collective symmetric window!
                    rank_row_off = rank * stride_per_rank + 3

                    inputs = [
                        self._make_seeded_tensor(
                            (in_tok, 4, 64),
                            in_dt,
                            seed=990000 + dt_idx * 131 + rank * 11 + g,
                        )
                        for g in range(num_groups)
                    ]
                    init_outs = [
                        self._make_seeded_tensor(
                            (out_tok, 4, 64),
                            out_dt,
                            seed=995000 + dt_idx * 131 + rank * 11 + g,
                        )
                        for g in range(num_groups)
                    ]
                    ref_outs, _ = self._run_exact_reduce_reference(
                        inputs=inputs,
                        init_outputs=init_outs,
                        input_lse=None,
                        init_output_lse=None,
                        reduce_op="sum",
                        acc_reduce=True,
                        comm_dtype=out_dt,
                        route_case=rc,
                    )

                    hdict: dict[str, GrpCollHandle | None] = {}
                    for async_flag, defer_flag in (
                        (False, None),
                        (True, False),
                        (True, True),
                    ):
                        out_views = []
                        for g in range(num_groups):
                            symm_pools[g].fill_(-7.5)
                            view_g = symm_pools[g][
                                rank_row_off : rank_row_off + out_tok
                            ]
                            view_g.copy_(init_outs[g])
                            out_views.append(view_g)

                        kw_opt: dict[str, Any] = {}
                        if defer_flag is not None:
                            kw_opt["defer_epilogue"] = defer_flag

                        w_dir = group_reduce(
                            input=inputs[0] if num_groups == 1 else inputs,
                            output=out_views[0] if num_groups == 1 else out_views,
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_index=dst_idx,
                            src_indices=src_idxs,
                            group=self.process_group,
                            async_op=async_flag,
                            reduce_op="sum",
                            acc_reduce=True,
                            comm_dtype=out_dt,
                            deterministic=False,
                            native_grpcoll_handle_dict=hdict,
                            **kw_opt,
                        )
                        got_dir = w_dir.wait_post_process()
                        self._assert_reduce_match(
                            got_dir,
                            None,
                            ref_outs,
                            None,
                            out_tok,
                            f"direct_symm/{rc.name}/{in_dt}->{out_dt}/async={async_flag}/defer={defer_flag}",
                            bitwise=False,
                            atol=tol,
                            rtol=tol,
                        )
                        # Guard sentinel rows surrounding the per-rank slice must remain untouched (-7.5).
                        for g in range(num_groups):
                            self.assertTrue(
                                bool(
                                    torch.all(
                                        symm_pools[g][:rank_row_off] == -7.5
                                    ).item()
                                )
                            )
                            self.assertTrue(
                                bool(
                                    torch.all(
                                        symm_pools[g][rank_row_off + out_tok :] == -7.5
                                    ).item()
                                )
                            )

                    # Mixed [symm_view, plain_tensor] falls back to 2-hop staging cleanly.
                    if num_groups == 2:
                        symm_pools[0].fill_(0.0)
                        mixed_g0 = symm_pools[0][rank_row_off : rank_row_off + out_tok]
                        mixed_g0.copy_(init_outs[0])
                        mixed_g1 = init_outs[1].clone()
                        got_mixed = group_reduce(
                            input=inputs,
                            output=[mixed_g0, mixed_g1],
                            input_split_sizes=in_splits,
                            output_split_sizes=out_splits,
                            dst_index=dst_idx,
                            src_indices=src_idxs,
                            group=self.process_group,
                            async_op=True,
                            reduce_op="sum",
                            acc_reduce=True,
                            comm_dtype=out_dt,
                            deterministic=False,
                            native_grpcoll_handle_dict=hdict,
                        ).wait_post_process()
                        self._assert_reduce_match(
                            got_mixed,
                            None,
                            ref_outs,
                            None,
                            out_tok,
                            f"mixed_symm_plain_fallback/{rc.name}/{in_dt}->{out_dt}",
                            bitwise=False,
                            atol=tol,
                            rtol=tol,
                        )

                del symm_pools
                gr_buf.clear_symm_tensors()

            # 2. Item 1: Multimem TMA atomic add epilogue on split-straddling odd token counts
            #    ([1, 3, 5, 17] x [1, 8] -> 16B/32B/64B per token so 128-vec warp tiles cross multiple splits).
            if ws >= 2:
                odd_splits = [1, 3, 5, 17]
                odd_out = [odd_splits for _ in range(ws)]
                odd_src = [[list(range(ws)) for _ in odd_splits] for _ in range(ws)]
                odd_in = [odd_splits * ws for _ in range(ws)]
                odd_dst = [
                    [dst for dst in range(ws) for _ in odd_splits] for _ in range(ws)
                ]
                odd_rc = SymmReduceRouteCase(
                    name="mm_odd_straddling_splits",
                    world_size=ws,
                    input_split_sizes_per_rank=odd_in,
                    output_split_sizes_per_rank=odd_out,
                    dst_index_per_rank=odd_dst,
                    src_indices_per_rank=odd_src,
                )
                odd_in_tok = sum(odd_in[rank])
                odd_out_tok = sum(odd_splits)
                odd_hdict: dict[str, GrpCollHandle | None] = {}
                for odd_dt, odd_tol in (
                    (torch.bfloat16, 2e-2),
                    (torch.float16, 1e-2),
                    (torch.float32, 1e-5),
                    (torch.float64, 1e-11),
                ):
                    x_odd = self._make_seeded_tensor(
                        (odd_in_tok, 1, 8), odd_dt, seed=1010000 + rank
                    )
                    init_odd = self._make_seeded_tensor(
                        (odd_out_tok, 1, 8), odd_dt, seed=1015000 + rank
                    )
                    for acc_odd in (False, True):
                        ref_odd, _ = self._run_exact_reduce_reference(
                            inputs=[x_odd],
                            init_outputs=[init_odd] if acc_odd else None,
                            input_lse=None,
                            init_output_lse=None,
                            reduce_op="sum",
                            acc_reduce=acc_odd,
                            comm_dtype=odd_dt,
                            route_case=odd_rc,
                        )
                        out_odd = init_odd.clone() if acc_odd else None
                        got_odd = group_reduce(
                            input=x_odd,
                            output=out_odd,
                            input_split_sizes=odd_in[rank],
                            output_split_sizes=odd_splits,
                            dst_index=odd_dst[rank],
                            src_indices=odd_src[rank],
                            group=self.process_group,
                            async_op=False,
                            reduce_op="sum",
                            acc_reduce=acc_odd,
                            deterministic=False,
                            native_grpcoll_handle_dict=odd_hdict,
                        ).wait_post_process()
                        self._assert_reduce_match(
                            got_odd,
                            None,
                            ref_odd,
                            None,
                            odd_out_tok,
                            f"mm_odd_splits/{odd_dt}/acc={acc_odd}",
                            bitwise=False,
                            atol=odd_tol,
                            rtol=odd_tol,
                        )

            # 3. Item 2: Multi-subchunk (> 256 KiB per split) cross-dtype double-buffered TMA send
            #    with 4B-aligned (num_heads=3) and 16B-aligned (num_heads=4) LSE + sum reductions.
            cast_toks = 131
            ring_dst = (rank + 1) % ws
            ring_src = (rank - 1 + ws) % ws
            ring_rc = SymmReduceRouteCase(
                name="multi_subchunk_cast_tma_ring",
                world_size=ws,
                input_split_sizes_per_rank=[[cast_toks] for _ in range(ws)],
                output_split_sizes_per_rank=[[cast_toks] for _ in range(ws)],
                dst_index_per_rank=[[(r + 1) % ws] for r in range(ws)],
                src_indices_per_rank=[[[(r - 1 + ws) % ws]] for r in range(ws)],
            )
            for s_dt, c_dt, tol_c in (
                (torch.float32, torch.bfloat16, 2e-2),
                (torch.float32, torch.float16, 1e-2),
                (torch.float64, torch.bfloat16, 2e-2),
                (torch.bfloat16, torch.float32, 1e-5),
            ):
                x_c = self._make_seeded_tensor(
                    (cast_toks, 8, 64), s_dt, seed=1020000 + rank
                )
                init_c = self._make_seeded_tensor(
                    (cast_toks, 8, 64), s_dt, seed=1025000 + rank
                )
                ref_c, _ = self._run_exact_reduce_reference(
                    inputs=[x_c],
                    init_outputs=[init_c],
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=c_dt,
                    route_case=ring_rc,
                )
                got_c = init_c.clone()
                group_reduce(
                    input=x_c,
                    output=got_c,
                    input_split_sizes=[cast_toks],
                    output_split_sizes=[cast_toks],
                    dst_index=[ring_dst],
                    src_indices=[[ring_src]],
                    group=self.process_group,
                    async_op=True,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=c_dt,
                    deterministic=True,
                ).wait_post_process()
                is_exact_bitwise = not (
                    s_dt == torch.float64 and c_dt in (torch.bfloat16, torch.float16)
                )
                self._assert_reduce_match(
                    got_c,
                    None,
                    ref_c,
                    None,
                    cast_toks,
                    f"cast_tma_multichunk/{s_dt}->{c_dt}",
                    bitwise=is_exact_bitwise,
                    atol=tol_c,
                    rtol=tol_c,
                )

            for lse_heads in (3, 4):
                x_l = self._make_seeded_tensor(
                    (cast_toks, lse_heads, 64), torch.float32, seed=1030000 + rank
                )
                lse_in = self._make_seeded_tensor(
                    (cast_toks, lse_heads), torch.float32, seed=1035000 + rank
                )
                init_xl = self._make_seeded_tensor(
                    (cast_toks, lse_heads, 64), torch.float32, seed=1037000 + rank
                )
                init_ll = self._make_seeded_tensor(
                    (cast_toks, lse_heads), torch.float32, seed=1039000 + rank
                )
                ref_xl, ref_ll = self._run_exact_reduce_reference(
                    inputs=[x_l],
                    init_outputs=[init_xl],
                    input_lse=lse_in,
                    init_output_lse=init_ll,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16,
                    route_case=ring_rc,
                )
                got_xl = init_xl.clone()
                got_ll = init_ll.clone()
                group_reduce(
                    input=x_l,
                    output=got_xl,
                    input_lse=lse_in,
                    output_lse=got_ll,
                    input_split_sizes=[cast_toks],
                    output_split_sizes=[cast_toks],
                    dst_index=[ring_dst],
                    src_indices=[[ring_src]],
                    group=self.process_group,
                    async_op=True,
                    reduce_op="lse",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16,
                ).wait_post_process()
                self._assert_reduce_match(
                    got_xl,
                    got_ll,
                    ref_xl,
                    ref_ll,
                    cast_toks,
                    f"cast_tma_lse_heads={lse_heads}",
                    bitwise=False,
                    atol=2e-2,
                    rtol=2e-2,
                )

            # 4. 24-epoch cross-protocol slot-wraparound stress on GroupCastDefault:
            #    interleave 1-hop direct_symm_out, 1-hop multimem, 2-hop deterministic, and zero-copy group_cast.
            if ws >= 2:
                wrap_tok = 64
                wrap_symm = gr_buf.allocate_symm_tensor(
                    (wrap_tok, 4, 64), dtype=torch.bfloat16
                )
                wrap_x_ring = self._make_seeded_tensor(
                    (wrap_tok, 4, 64), torch.bfloat16, seed=1040000 + rank
                )
                wrap_x_fan = self._make_seeded_tensor(
                    (wrap_tok * ws, 4, 64), torch.bfloat16, seed=1042000 + rank
                )
                fan_rc = SymmReduceRouteCase(
                    name="wrap_fan",
                    world_size=ws,
                    input_split_sizes_per_rank=[[wrap_tok] * ws for _ in range(ws)],
                    output_split_sizes_per_rank=[[wrap_tok] for _ in range(ws)],
                    dst_index_per_rank=[list(range(ws)) for _ in range(ws)],
                    src_indices_per_rank=[[list(range(ws))] for _ in range(ws)],
                )
                ring_wrap_rc = SymmReduceRouteCase(
                    name="wrap_ring",
                    world_size=ws,
                    input_split_sizes_per_rank=[[wrap_tok] for _ in range(ws)],
                    output_split_sizes_per_rank=[[wrap_tok] for _ in range(ws)],
                    dst_index_per_rank=[[(r + 1) % ws] for r in range(ws)],
                    src_indices_per_rank=[[[(r - 1 + ws) % ws]] for r in range(ws)],
                )
                ref_ring_w, _ = self._run_exact_reduce_reference(
                    inputs=[wrap_x_ring],
                    init_outputs=[torch.zeros_like(wrap_x_ring)],
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16,
                    route_case=ring_wrap_rc,
                )
                ref_fan_w, _ = self._run_exact_reduce_reference(
                    inputs=[wrap_x_fan],
                    init_outputs=[torch.zeros_like(wrap_x_ring)],
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=torch.bfloat16,
                    route_case=fan_rc,
                )
                h_dir_w: dict[str, GrpCollHandle | None] = {}
                h_fan_w: dict[str, GrpCollHandle | None] = {}
                h_cast_w: dict[str, GrpCollHandle | None] = {}
                for _ in range(6):
                    wrap_symm.zero_()
                    group_reduce(
                        input=wrap_x_ring,
                        output=wrap_symm,
                        input_split_sizes=[wrap_tok],
                        output_split_sizes=[wrap_tok],
                        dst_index=[ring_dst],
                        src_indices=[[ring_src]],
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=False,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        native_grpcoll_handle_dict=h_dir_w,
                    ).wait_post_process()
                    self.assertTrue(torch.equal(wrap_symm, ref_ring_w[0]))

                    mm_plain = torch.zeros_like(wrap_x_ring)
                    w_mm_plain = group_reduce(
                        input=wrap_x_fan,
                        output=mm_plain,
                        input_split_sizes=[wrap_tok] * ws,
                        output_split_sizes=[wrap_tok],
                        dst_index=list(range(ws)),
                        src_indices=[list(range(ws))],
                        group=self.process_group,
                        async_op=False,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=False,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        native_grpcoll_handle_dict=h_fan_w,
                    )
                    w_mm_plain.wait_post_process()
                    torch.testing.assert_close(
                        mm_plain.float(), ref_fan_w[0].float(), atol=2e-2, rtol=2e-2
                    )

                    det_plain = torch.zeros_like(wrap_x_ring)
                    group_reduce(
                        input=wrap_x_fan,
                        output=det_plain,
                        input_split_sizes=[wrap_tok] * ws,
                        output_split_sizes=[wrap_tok],
                        dst_index=list(range(ws)),
                        src_indices=[list(range(ws))],
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        deterministic=True,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        native_grpcoll_handle_dict=h_fan_w,
                    ).wait_post_process()
                    self.assertTrue(torch.equal(det_plain, ref_fan_w[0]))

                    w_zc = group_cast(
                        input=wrap_x_ring,
                        output=None,
                        input_split_sizes=[wrap_tok],
                        output_split_sizes=[wrap_tok],
                        dst_indices=[[ring_dst]],
                        src_index=[ring_src],
                        group=self.process_group,
                        async_op=True,
                        zero_copy=True,
                        buffer_name=GrpCollBufferName.GroupCastDefault,
                        native_grpcoll_handle_dict=h_cast_w,
                    )
                    assert isinstance(w_zc, GrpCollSymmCastResult)
                    zc_v = w_zc.wait_post_process()
                    self.assertTrue(torch.equal(zc_v, ref_ring_w[0]))
                    w_zc.release()
                del wrap_symm
        finally:
            gr_buf.clear_symm_tensors()

    def _run_unequal_width_multigroup_reduce_matrix(
        self,
        mixed_case: SymmReduceRouteCase,
        alt_case: SymmReduceRouteCase,
    ) -> None:
        ws = self.world_size
        rank = self.rank
        if rank == 0:
            print(
                f"[RUNNING] symm_group_reduce unequal_width_multigroup_matrix ws={ws}",
                flush=True,
            )

        gr_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupReduceDefault
        )
        shape_specs: list[tuple[str, tuple[tuple[int, ...], ...]]] = [
            ("mla_2g", ((4, 192), (4, 128))),
            ("hetero_3g", ((2, 160), (4, 48), (1, 128))),
        ]

        # 1. 2-hop TMA reduce_owner & cast_tma_send across sum/avg, acc=False/True,
        #    deterministic=False/True, fp64 bitwise, fp32 -> bf16 cast, and defer_epilogue.
        for spec_idx, (spec_tag, trailing_shapes) in enumerate(shape_specs):
            for rc_idx, rc in enumerate((mixed_case, alt_case)):
                in_splits = rc.input_split_sizes_per_rank[rank]
                out_splits = rc.output_split_sizes_per_rank[rank]
                dst_idx = rc.dst_index_per_rank[rank]
                src_idxs = rc.src_indices_per_rank[rank]
                in_tok = sum(in_splits)
                out_tok = sum(out_splits)
                hdict: dict[str, GrpCollHandle | None] = {}

                for in_dt, comm_dt, out_dt, bitwise, tol in (
                    (torch.float64, None, torch.float64, True, 1e-11),
                    (torch.float32, torch.bfloat16, torch.bfloat16, False, 5e-2),
                    (torch.bfloat16, torch.float32, torch.bfloat16, False, 5e-2),
                ):
                    inputs = [
                        self._make_seeded_tensor(
                            (in_tok, *sh),
                            in_dt,
                            seed=1100000
                            + spec_idx * 1000
                            + rc_idx * 100
                            + rank * 7
                            + g,
                        )
                        for g, sh in enumerate(trailing_shapes)
                    ]
                    init_outs = [
                        self._make_seeded_tensor(
                            (out_tok, *sh),
                            out_dt,
                            seed=1110000
                            + spec_idx * 1000
                            + rc_idx * 100
                            + rank * 7
                            + g,
                        )
                        for g, sh in enumerate(trailing_shapes)
                    ]
                    eff_comm_dt = in_dt if comm_dt is None else comm_dt

                    for reduce_op in ("sum", "avg"):
                        for acc_reduce in (False, True):
                            ref_outs, _ = self._run_exact_reduce_reference(
                                inputs=inputs,
                                init_outputs=(
                                    init_outs
                                    if (acc_reduce or out_dt != in_dt)
                                    else None
                                ),
                                input_lse=None,
                                init_output_lse=None,
                                reduce_op=reduce_op,
                                acc_reduce=acc_reduce,
                                comm_dtype=eff_comm_dt,
                                route_case=rc,
                            )
                            modes: list[tuple[bool, bool, bool | None]] = [
                                (True, False, None),
                                (True, True, False),
                                (True, True, True),
                                (False, True, False),
                                (False, True, True),
                            ]
                            for det_flag, async_flag, defer_flag in modes:
                                chk_bitwise = bitwise and det_flag
                                out_arg: list[torch.Tensor] | None = (
                                    [o.clone() for o in init_outs]
                                    if acc_reduce
                                    else None
                                )
                                kw: dict[str, Any] = {}
                                if defer_flag is not None:
                                    kw["defer_epilogue"] = defer_flag
                                # Exercise output=None auto-allocation when acc_reduce=False and out_dt == in_dt,
                                # or explicit preallocated output buffers when out_dt != in_dt.
                                if (not acc_reduce) and out_dt != in_dt:
                                    out_arg = [torch.empty_like(o) for o in init_outs]
                                got = group_reduce(
                                    input=inputs,
                                    output=out_arg,
                                    input_split_sizes=in_splits,
                                    output_split_sizes=out_splits,
                                    dst_index=dst_idx,
                                    src_indices=src_idxs,
                                    group=self.process_group,
                                    async_op=async_flag,
                                    reduce_op=reduce_op,
                                    acc_reduce=acc_reduce,
                                    comm_dtype=comm_dt,
                                    deterministic=det_flag,
                                    native_grpcoll_handle_dict=hdict,
                                    **kw,
                                ).wait_post_process()
                                self._assert_reduce_match(
                                    got,
                                    None,
                                    ref_outs,
                                    None,
                                    out_tok,
                                    f"unequal_{spec_tag}/{rc.name}/{reduce_op}"
                                    f"/in={in_dt}/comm={eff_comm_dt}/out={out_dt}"
                                    f"/acc={acc_reduce}/det={det_flag}/defer={defer_flag}",
                                    bitwise=chk_bitwise,
                                    atol=tol,
                                    rtol=tol,
                                )

        # 2. 2-hop Copy Engine + reduce_owner on bulk unequal MLA tensors (>= 8 MiB/peer).
        if ws >= 2:
            ring_dst = (rank + 1) % ws
            ring_src = (rank - 1 + ws) % ws
            ce_tok = 9000  # 9000 * 4 * 192 * 2B = 13.8 MiB, 9000 * 4 * 128 * 2B = 9.2 MiB (> 8 MiB CE)
            ce_rc = SymmReduceRouteCase(
                name="unequal_mla_bulk_ce_ring",
                world_size=ws,
                input_split_sizes_per_rank=[[ce_tok] for _ in range(ws)],
                output_split_sizes_per_rank=[[ce_tok] for _ in range(ws)],
                dst_index_per_rank=[[(r + 1) % ws] for r in range(ws)],
                src_indices_per_rank=[[[(r - 1 + ws) % ws]] for r in range(ws)],
            )
            ce_shapes = ((4, 192), (4, 128))
            ce_inputs = [
                self._make_seeded_tensor(
                    (ce_tok, *sh), torch.bfloat16, seed=1120000 + rank * 3 + g
                )
                for g, sh in enumerate(ce_shapes)
            ]
            ce_init = [
                self._make_seeded_tensor(
                    (ce_tok, *sh), torch.bfloat16, seed=1125000 + rank * 3 + g
                )
                for g, sh in enumerate(ce_shapes)
            ]
            ce_ref, _ = self._run_exact_reduce_reference(
                inputs=ce_inputs,
                init_outputs=ce_init,
                input_lse=None,
                init_output_lse=None,
                reduce_op="sum",
                acc_reduce=True,
                comm_dtype=torch.bfloat16,
                route_case=ce_rc,
            )
            ce_out = [t.clone() for t in ce_init]
            ce_got = group_reduce(
                input=ce_inputs,
                output=ce_out,
                input_split_sizes=[ce_tok],
                output_split_sizes=[ce_tok],
                dst_index=[ring_dst],
                src_indices=[[ring_src]],
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                defer_epilogue=True,
                deterministic=True,
            ).wait_post_process()
            self._assert_reduce_match(
                ce_got,
                None,
                ce_ref,
                None,
                ce_tok,
                "unequal_mla_bulk_ce_ring",
                bitwise=True,
            )

        # 3. 1-hop NVSwitch multimem on odd straddling split counts and unequal group widths.
        if ws >= 2:
            odd_splits = [1, 3, 5, 17]
            odd_out = [odd_splits for _ in range(ws)]
            odd_src = [[list(range(ws)) for _ in odd_splits] for _ in range(ws)]
            odd_in = [odd_splits * ws for _ in range(ws)]
            odd_dst = [
                [dst for dst in range(ws) for _ in odd_splits] for _ in range(ws)
            ]
            odd_rc = SymmReduceRouteCase(
                name="unequal_mm_odd_straddling",
                world_size=ws,
                input_split_sizes_per_rank=odd_in,
                output_split_sizes_per_rank=odd_out,
                dst_index_per_rank=odd_dst,
                src_indices_per_rank=odd_src,
            )
            odd_in_tok = sum(odd_in[rank])
            odd_out_tok = sum(odd_splits)
            mm_shape_sets = (
                ((1, 24), (1, 16), (1, 8)),
                ((4, 192), (4, 128)),
            )
            odd_hdict: dict[str, GrpCollHandle | None] = {}
            for s_idx, mm_shapes in enumerate(mm_shape_sets):
                for in_dt, comm_dt, out_dt, tol in (
                    (torch.bfloat16, torch.bfloat16, torch.bfloat16, 6e-2),
                    (torch.float32, torch.bfloat16, torch.float32, 6e-2),
                    (torch.float32, torch.float32, torch.float32, 1e-4),
                ):
                    mm_inputs = [
                        self._make_seeded_tensor(
                            (odd_in_tok, *sh),
                            in_dt,
                            seed=1130000 + s_idx * 100 + rank * 5 + g,
                        )
                        for g, sh in enumerate(mm_shapes)
                    ]
                    mm_inits = [
                        self._make_seeded_tensor(
                            (odd_out_tok, *sh),
                            out_dt,
                            seed=1135000 + s_idx * 100 + rank * 5 + g,
                        )
                        for g, sh in enumerate(mm_shapes)
                    ]
                    for acc_mm in (False, True):
                        mm_ref, _ = self._run_exact_reduce_reference(
                            inputs=mm_inputs,
                            init_outputs=mm_inits if acc_mm else None,
                            input_lse=None,
                            init_output_lse=None,
                            reduce_op="sum",
                            acc_reduce=acc_mm,
                            comm_dtype=comm_dt,
                            route_case=odd_rc,
                        )
                        for async_mm, defer_mm in (
                            (False, None),
                            (True, False),
                            (True, True),
                        ):
                            kw_mm: dict[str, Any] = {}
                            if defer_mm is not None:
                                kw_mm["defer_epilogue"] = defer_mm
                            mm_out_arg = (
                                [t.clone() for t in mm_inits] if acc_mm else None
                            )
                            mm_got = group_reduce(
                                input=mm_inputs,
                                output=mm_out_arg,
                                input_split_sizes=odd_in[rank],
                                output_split_sizes=odd_splits,
                                dst_index=odd_dst[rank],
                                src_indices=odd_src[rank],
                                group=self.process_group,
                                async_op=async_mm,
                                reduce_op="sum",
                                acc_reduce=acc_mm,
                                comm_dtype=comm_dt,
                                deterministic=False,
                                native_grpcoll_handle_dict=odd_hdict,
                                **kw_mm,
                            ).wait_post_process()
                            self._assert_reduce_match(
                                mm_got,
                                None,
                                mm_ref,
                                None,
                                odd_out_tok,
                                f"unequal_mm_s{s_idx}/{in_dt}->{comm_dt}/acc={acc_mm}/async={async_mm}/defer={defer_mm}",
                                bitwise=False,
                                atol=tol,
                                rtol=tol,
                            )

        # 4. 1-hop use_direct_symm_out with allocate_symm_tensor of unequal MLA shapes.
        dir_in = mixed_case.input_split_sizes_per_rank[rank]
        dir_out = mixed_case.output_split_sizes_per_rank[rank]
        dir_dst = mixed_case.dst_index_per_rank[rank]
        dir_srcs = mixed_case.src_indices_per_rank[rank]
        dir_in_tok = sum(dir_in)
        dir_out_tok = sum(dir_out)
        max_dir_out = max(
            sum(mixed_case.output_split_sizes_per_rank[r]) for r in range(ws)
        )
        stride_per_rank = max_dir_out + 12
        total_rows = stride_per_rank * ws + 12
        rank_off = rank * stride_per_rank + 2
        mla_shapes = ((4, 192), (4, 128))
        dir_hdict: dict[str, GrpCollHandle | None] = {}
        try:
            for d_idx, (in_dt, out_dt, tol) in enumerate(
                (
                    (torch.bfloat16, torch.bfloat16, 4e-2),
                    (torch.float32, torch.bfloat16, 4e-2),
                    (torch.float32, torch.float32, 1e-4),
                )
            ):
                symm_pools = [
                    gr_buf.allocate_symm_tensor((total_rows, *sh), dtype=out_dt)
                    for sh in mla_shapes
                ]
                dir_inputs = [
                    self._make_seeded_tensor(
                        (dir_in_tok, *sh),
                        in_dt,
                        seed=1140000 + d_idx * 50 + rank * 5 + g,
                    )
                    for g, sh in enumerate(mla_shapes)
                ]
                dir_inits = [
                    self._make_seeded_tensor(
                        (dir_out_tok, *sh),
                        out_dt,
                        seed=1145000 + d_idx * 50 + rank * 5 + g,
                    )
                    for g, sh in enumerate(mla_shapes)
                ]
                dir_ref, _ = self._run_exact_reduce_reference(
                    inputs=dir_inputs,
                    init_outputs=dir_inits,
                    input_lse=None,
                    init_output_lse=None,
                    reduce_op="sum",
                    acc_reduce=True,
                    comm_dtype=out_dt,
                    route_case=mixed_case,
                )
                for async_d, defer_d in ((False, None), (True, False), (True, True)):
                    views = []
                    for g in range(2):
                        symm_pools[g].fill_(-6.25)
                        v_g = symm_pools[g][rank_off : rank_off + dir_out_tok]
                        v_g.copy_(dir_inits[g])
                        views.append(v_g)
                    kw_d: dict[str, Any] = {}
                    if defer_d is not None:
                        kw_d["defer_epilogue"] = defer_d
                    got_d = group_reduce(
                        input=dir_inputs,
                        output=views,
                        input_split_sizes=dir_in,
                        output_split_sizes=dir_out,
                        dst_index=dir_dst,
                        src_indices=dir_srcs,
                        group=self.process_group,
                        async_op=async_d,
                        reduce_op="sum",
                        acc_reduce=True,
                        comm_dtype=out_dt,
                        deterministic=False,
                        native_grpcoll_handle_dict=dir_hdict,
                        **kw_d,
                    ).wait_post_process()
                    self._assert_reduce_match(
                        got_d,
                        None,
                        dir_ref,
                        None,
                        dir_out_tok,
                        f"unequal_direct_symm/{in_dt}->{out_dt}/async={async_d}/defer={defer_d}",
                        bitwise=False,
                        atol=tol,
                        rtol=tol,
                    )
                    for g in range(2):
                        self.assertTrue(
                            bool(torch.all(symm_pools[g][:rank_off] == -6.25).item())
                        )
                        self.assertTrue(
                            bool(
                                torch.all(
                                    symm_pools[g][rank_off + dir_out_tok :] == -6.25
                                ).item()
                            )
                        )
                del symm_pools
                gr_buf.clear_symm_tensors()
        finally:
            gr_buf.clear_symm_tensors()

    def _execute_full_symm_reduce_suite(self) -> None:
        ws = self.world_size
        if self.rank == 0:
            print(
                f"[RUNNING] TestSymmGroupReduceWs{ws} full_symm_group_reduce_suite ws={ws}",
                flush=True,
            )

        reduce_cases = generate_symm_reduce_route_cases(ws)
        cast_cases = generate_symm_cast_route_cases(ws)
        with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
            "MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"
        ):
            self._run_fp64_bitwise_match_vs_a2av(reduce_cases)
            self._run_mixed_comm_dtype_and_rounding_matrix(
                reduce_cases[2], reduce_cases[1]
            )
            self._run_lse_heads_neg_inf_and_unaligned_slices(reduce_cases[2])
            self._run_paired_cast_reduce_and_shared_buffer_interleaving(cast_cases[2])
            self._run_barrier_watchdog_and_sync_debug(reduce_cases[0], reduce_cases[2])
            self._run_ws1_pure_self_1000_iter_bitwise()
            self._run_delayed_peer_phase_d_staggered_cross_stream(
                reduce_cases[2], reduce_cases[3]
            )
            self._run_negative_contracts_and_epoch_invariants(reduce_cases[2])
            self._run_deferred_epilogue_macro_chunk_and_determinism(reduce_cases[2])
            self._run_sync_fast_path_stream_switching_and_utmastg_readback(
                reduce_cases[2], reduce_cases[3]
            )
            self._run_multimem_single_hop_and_deterministic_toggle_matrix(
                reduce_cases[2], reduce_cases[3]
            )
            self._run_direct_symm_output_and_tma_bulk_optimizations(reduce_cases[2])
            self._run_unequal_width_multigroup_reduce_matrix(
                reduce_cases[2], reduce_cases[3]
            )

        dist.barrier(device_ids=[torch.cuda.current_device()])
        if self.rank == 0:
            print(
                f"[PASSED] TestSymmGroupReduceWs{ws} full_symm_group_reduce_suite ws={ws}",
                flush=True,
            )


class TestSymmGroupReduceWs1(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws1(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs2(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws2(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs3(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 3

    @skip_if_lt_x_gpu(3)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws3(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs4(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws4(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs5(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 5

    @skip_if_lt_x_gpu(5)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws5(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs6(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws6(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs7(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 7

    @skip_if_lt_x_gpu(7)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws7(self) -> None:
        self._execute_full_symm_reduce_suite()


class TestSymmGroupReduceWs8(TestSymmGroupReduceBase):
    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_group_reduce_ws8(self) -> None:
        self._execute_full_symm_reduce_suite()


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestHierSymmGroupCollectiveBase(LoopbackTcpStoreMixin, DistTestBase):
    """Hierarchical communication with intra-node grpcoll_symm across 2D meshes."""

    timeout: int = 600

    def init_pg(self) -> None:
        super().init_pg()
        mesh_shape = {
            2: (1, 2),
            4: (2, 2),
            6: (3, 2),
            8: (2, 4),
        }[self.world_size]
        device_mesh = init_device_mesh(
            device_type="cuda",
            mesh_shape=mesh_shape,
            mesh_dim_names=("inter", "intra"),
        )
        self.inter_group = device_mesh.get_group("inter")
        self.intra_group = device_mesh.get_group("intra")
        grpcoll_buffer_mgr.initialize(
            group=self.intra_group,
            config=GrpCollConfig(),
        )

    def destroy_pg(self) -> None:
        if getattr(self, "intra_group", None) is not None:
            grpcoll_buffer_mgr.release_group(self.intra_group)
        super().destroy_pg()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    @property
    def world_size(self) -> int:
        return 2

    def _make_seeded_tensor(
        self, shape: tuple[int, ...], dtype: torch.dtype, seed: int
    ) -> torch.Tensor:
        if shape[0] == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        return torch.randn(shape, dtype=dtype, device=self.device, generator=gen)

    def _assert_intra_slots_idle(self) -> None:
        for buf_name in (
            GrpCollBufferName.GroupCastDefault,
            GrpCollBufferName.GroupCastQO,
            GrpCollBufferName.GroupReduceDefault,
            GrpCollBufferName.GroupReduceQO,
        ):
            key = (self.intra_group, NativeGrpCollImpl.SYMM, buf_name.value)
            symm_buf = grpcoll_buffer_mgr._buffers.get(key)
            if isinstance(symm_buf, SymmGrpCollBuffer):
                for slot_idx in range(symm_buf.num_slots):
                    self.assertFalse(symm_buf.native_buffer.is_slot_in_use(slot_idx))

    def _execute_hier_symm_suite(self) -> None:
        ws = self.world_size
        rank = self.rank
        cast_cases = generate_symm_cast_route_cases(ws)
        self.assertTrue(
            any(ws in s for s in cast_cases[-1].src_index_per_rank),
            msg="Expected right-padded (0, world_size) case in cast_cases",
        )

        with (
            switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "1"),
            switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "symm"),
            switch_env("CUDA_DEVICE_MAX_CONNECTIONS", "8"),
        ):
            for rc_idx, rc in enumerate(cast_cases):
                in_splits = rc.input_split_sizes_per_rank[rank]
                out_splits = rc.output_split_sizes_per_rank[rank]
                dst_idxs = rc.dst_indices_per_rank[rank]
                src_idx = rc.src_index_per_rank[rank]
                in_tokens = sum(in_splits)
                out_tokens = sum(out_splits)
                ref_out_splits, ref_src_idx = strip_right_padded_output_splits(
                    out_splits, src_idx, ws
                )

                cast_solver = init_hier_group_cast_meta_solver(
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_idxs,
                    src_index=src_idx,
                    rank=rank,
                    world_size=ws,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    use_a2av_impl=False,
                )
                reduce_solver_det = (
                    HierGroupReduceMetaSolver.make_from_sym_hier_group_cast_meta_solver(
                        sym_hier_group_cast_meta_solver=cast_solver,
                        deterministic=True,
                    )
                )
                reduce_solver_nondet = init_hier_group_reduce_meta_solver(
                    input_split_sizes=out_splits,
                    output_split_sizes=in_splits,
                    dst_index=src_idx,
                    src_indices=dst_idxs,
                    rank=rank,
                    world_size=ws,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    use_a2av_impl=False,
                    deterministic=False,
                )

                for dtype in (torch.bfloat16, torch.float32, torch.float64):
                    x = self._make_seeded_tensor(
                        (in_tokens, 4, 64), dtype, 1000 + rc_idx * 17 + rank
                    )
                    ref_out = torch.empty(
                        (out_tokens, 4, 64), dtype=dtype, device=self.device
                    )
                    with switch_env(
                        "MAGI_ATTENTION_HIERARCHICAL_COMM", "0"
                    ), switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "0"):
                        ref_work = a2av_group_cast_impl(
                            input=x,
                            output=ref_out,
                            input_split_sizes=in_splits,
                            output_split_sizes=ref_out_splits,
                            dst_indices=dst_idxs,
                            src_index=ref_src_idx,
                            group=self.process_group,
                            async_op=False,
                        )
                        ref_out = ref_work.wait_post_process(ref_out)

                    for async_op in (True, False):
                        # Warmup first call + steady-state cached handle with zero all_gather_object.
                        for step in range(2):
                            out_buf = torch.empty(
                                (out_tokens, 4, 64), dtype=dtype, device=self.device
                            )
                            orig_ag = dist.all_gather_object
                            ag_count = 0

                            def _count_ag(*args: Any, **kwargs: Any) -> Any:
                                nonlocal ag_count
                                ag_count += 1
                                return orig_ag(*args, **kwargs)

                            if step == 1:
                                dist.all_gather_object = _count_ag  # type: ignore[assignment]
                            try:
                                w = group_cast(
                                    input=x,
                                    output=out_buf,
                                    input_split_sizes=in_splits,
                                    output_split_sizes=out_splits,
                                    dst_indices=dst_idxs,
                                    src_index=src_idx,
                                    group=self.process_group,
                                    async_op=async_op,
                                    intra_group=self.intra_group,
                                    inter_group=self.inter_group,
                                    hier_group_cast_meta_solver=cast_solver,
                                )
                                got = w.wait_post_process(out_buf)
                            finally:
                                dist.all_gather_object = orig_ag  # type: ignore[assignment]
                            if step == 1:
                                self.assertEqual(ag_count, 0)
                            assert_close(
                                got,
                                ref_out,
                                atol=1e-12 if dtype == torch.float64 else 1e-8,
                                rtol=1e-12 if dtype == torch.float64 else 1e-6,
                                test_case=f"hier_symm_cast/ws{ws}/{rc.name}/{dtype}/{async_op=}",
                            )
                            self._assert_intra_slots_idle()

                # Group reduce across dtypes, comm_dtype, and deterministic mode
                for in_dtype, comm_dt in (
                    (torch.bfloat16, None),
                    (torch.float32, torch.float32),
                    (torch.float32, torch.bfloat16),
                    (torch.bfloat16, torch.float32),
                    (torch.float64, None),
                ):
                    grad_in = self._make_seeded_tensor(
                        (out_tokens, 4, 64), in_dtype, 2000 + rc_idx * 19 + rank
                    )
                    init_out = self._make_seeded_tensor(
                        (in_tokens, 4, 64), in_dtype, 3000 + rc_idx * 23 + rank
                    )

                    ref_red = init_out.clone()
                    ref_in_cast = (
                        grad_in.to(comm_dt).to(in_dtype)
                        if comm_dt is not None
                        else grad_in
                    )
                    with switch_env(
                        "MAGI_ATTENTION_HIERARCHICAL_COMM", "0"
                    ), switch_env("MAGI_ATTENTION_NATIVE_GRPCOLL", "0"):
                        ref_w = a2av_group_reduce_impl(
                            input=ref_in_cast,
                            output=ref_red,
                            input_split_sizes=ref_out_splits,
                            output_split_sizes=in_splits,
                            dst_index=ref_src_idx,
                            src_indices=dst_idxs,
                            group=self.process_group,
                            async_op=False,
                            acc_reduce=True,
                            deterministic=True,
                        )
                        ref_red = ref_w.wait_post_process(ref_red)

                    for det in (False, True):
                        solver = reduce_solver_det if det else reduce_solver_nondet
                        prev_det_out: torch.Tensor | None = None
                        for step in range(2):
                            actual_out = init_out.clone()
                            orig_ag = dist.all_gather_object
                            ag_count = 0

                            def _count_ag_red(*args: Any, **kwargs: Any) -> Any:
                                nonlocal ag_count
                                ag_count += 1
                                return orig_ag(*args, **kwargs)

                            if step == 1:
                                dist.all_gather_object = _count_ag_red  # type: ignore[assignment]
                            try:
                                w_red = group_reduce(
                                    input=grad_in,
                                    output=actual_out,
                                    input_split_sizes=out_splits,
                                    output_split_sizes=in_splits,
                                    dst_index=src_idx,
                                    src_indices=dst_idxs,
                                    group=self.process_group,
                                    async_op=True,
                                    reduce_op="sum",
                                    acc_reduce=True,
                                    comm_dtype=comm_dt,
                                    deterministic=det,
                                    intra_group=self.intra_group,
                                    inter_group=self.inter_group,
                                    hier_group_reduce_meta_solver=solver,
                                )
                                actual_out = w_red.wait_post_process(actual_out)
                            finally:
                                dist.all_gather_object = orig_ag  # type: ignore[assignment]
                            if step == 1:
                                self.assertEqual(ag_count, 0)
                            is_lowp = (
                                in_dtype == torch.bfloat16 or comm_dt == torch.bfloat16
                            )
                            assert_close(
                                actual_out,
                                ref_red,
                                atol=1e-12
                                if in_dtype == torch.float64
                                else (5e-2 if is_lowp else 1e-4),
                                rtol=1e-12
                                if in_dtype == torch.float64
                                else (5e-2 if is_lowp else 1e-4),
                                test_case=f"hier_symm_reduce/ws{ws}/{rc.name}/{in_dtype}/{comm_dt}/{det=}",
                            )
                            if det:
                                if prev_det_out is None:
                                    prev_det_out = actual_out.clone()
                                else:
                                    self.assertTrue(
                                        torch.equal(prev_det_out, actual_out)
                                    )
                            self._assert_intra_slots_idle()

            # Multi-stage back-to-back accumulation into the same output buffer
            rc_multi = cast_cases[1 if len(cast_cases) > 1 else 0]
            in_sp = rc_multi.input_split_sizes_per_rank[rank]
            out_sp = rc_multi.output_split_sizes_per_rank[rank]
            dst_i = rc_multi.dst_indices_per_rank[rank]
            src_i = rc_multi.src_index_per_rank[rank]
            red_solver = init_hier_group_reduce_meta_solver(
                input_split_sizes=out_sp,
                output_split_sizes=in_sp,
                dst_index=src_i,
                src_indices=dst_i,
                rank=rank,
                world_size=ws,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                use_a2av_impl=False,
                deterministic=True,
            )
            g0 = self._make_seeded_tensor(
                (sum(out_sp), 4, 64), torch.float32, 4100 + rank
            )
            g1 = self._make_seeded_tensor(
                (sum(out_sp), 4, 64), torch.float32, 4200 + rank
            )
            base_acc = self._make_seeded_tensor(
                (sum(in_sp), 4, 64), torch.float32, 4300 + rank
            )

            ref_seq = base_acc.clone()
            with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
                "MAGI_ATTENTION_NATIVE_GRPCOLL", "0"
            ):
                for g in (g0, g1):
                    rw = a2av_group_reduce_impl(
                        input=g,
                        output=ref_seq,
                        input_split_sizes=out_sp,
                        output_split_sizes=in_sp,
                        dst_index=src_i,
                        src_indices=dst_i,
                        group=self.process_group,
                        async_op=False,
                        acc_reduce=True,
                        deterministic=True,
                    )
                    ref_seq = rw.wait_post_process(ref_seq)

            # 1) DistAttnRuntime protocol: wait all _wait_work() then sequential wait_post_process
            acc_batch = base_acc.clone()
            works = [
                group_reduce(
                    input=g,
                    output=acc_batch,
                    input_split_sizes=out_sp,
                    output_split_sizes=in_sp,
                    dst_index=src_i,
                    src_indices=dst_i,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=True,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    hier_group_reduce_meta_solver=red_solver,
                )
                for g in (g0, g1)
            ]
            for wk in works:
                wk._wait_work()
            for wk in works:
                acc_batch = wk.wait_post_process(acc_batch)
            assert_close(
                acc_batch,
                ref_seq,
                atol=1e-4,
                rtol=1e-4,
                test_case=f"hier_symm_multi_wait_first/ws{ws}",
            )

            # 2) Direct sequential wait_post_process after back-to-back async issues
            acc_interleaved = base_acc.clone()
            works2 = [
                group_reduce(
                    input=g,
                    output=acc_interleaved,
                    input_split_sizes=out_sp,
                    output_split_sizes=in_sp,
                    dst_index=src_i,
                    src_indices=dst_i,
                    group=self.process_group,
                    async_op=True,
                    reduce_op="sum",
                    acc_reduce=True,
                    deterministic=True,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    hier_group_reduce_meta_solver=red_solver,
                )
                for g in (g0, g1)
            ]
            for wk in works2:
                acc_interleaved = wk.wait_post_process(acc_interleaved)
            assert_close(
                acc_interleaved,
                ref_seq,
                atol=1e-4,
                rtol=1e-4,
                test_case=f"hier_symm_multi_interleaved/ws{ws}",
            )
            self._assert_intra_slots_idle()

            # A2.13: Explicit invalid non-zero sentinel with rank == world_size fails fast.
            with self.assertRaisesRegex(ValueError, "requires output_split_size=0"):
                HierGroupCastMetaSolver(
                    input_split_size_list=[],
                    output_split_size_list=[2],
                    dst_indices_list=[],
                    src_index_list=[ws],
                    rank=rank,
                    world_size=ws,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    use_a2av_impl=False,
                )
            with self.assertRaisesRegex(ValueError, "requires input_split_size=0"):
                HierGroupReduceMetaSolver(
                    input_split_size_list=[2],
                    output_split_size_list=[],
                    dst_index_list=[ws],
                    src_indices_list=[],
                    rank=rank,
                    world_size=ws,
                    intra_group=self.intra_group,
                    inter_group=self.inter_group,
                    use_a2av_impl=False,
                )

            # A2.13: Explicit (split_size == 0, rank == world_size) padding in both cast and reduce.
            in_sp_pad = [2] if rank == 0 else []
            dst_i_pad = [[ws - 1]] if rank == 0 else []
            out_sp_pad = [2, 0] if rank == ws - 1 else [0]
            src_i_pad = [0, ws] if rank == ws - 1 else [ws]
            pad_in = self._make_seeded_tensor(
                (sum(in_sp_pad), 4, 64), torch.bfloat16, 5100 + rank
            )
            pad_out = torch.empty(
                (sum(out_sp_pad), 4, 64), dtype=torch.bfloat16, device=self.device
            )
            w_pad_cast = group_cast(
                input=pad_in,
                output=pad_out,
                input_split_sizes=in_sp_pad,
                output_split_sizes=out_sp_pad,
                dst_indices=dst_i_pad,
                src_index=src_i_pad,
                group=self.process_group,
                async_op=True,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
            )
            pad_out = w_pad_cast.wait_post_process(pad_out)
            if rank == ws - 1:
                exp_pad_cast = self._make_seeded_tensor(
                    (2, 4, 64), torch.bfloat16, 5100
                )
                assert_close(pad_out, exp_pad_cast, atol=1e-8, rtol=1e-6)
            pad_red_in = self._make_seeded_tensor(
                (sum(out_sp_pad), 4, 64), torch.float32, 5200 + rank
            )
            pad_red_out = torch.zeros(
                (sum(in_sp_pad), 4, 64), dtype=torch.float32, device=self.device
            )
            w_pad_red = group_reduce(
                input=pad_red_in,
                output=pad_red_out,
                input_split_sizes=out_sp_pad,
                output_split_sizes=in_sp_pad,
                dst_index=src_i_pad,
                src_indices=dst_i_pad,
                group=self.process_group,
                async_op=True,
                reduce_op="sum",
                acc_reduce=True,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
            )
            pad_red_out = w_pad_red.wait_post_process(pad_red_out)
            if rank == 0:
                exp_pad_red = self._make_seeded_tensor(
                    (2, 4, 64), torch.float32, 5200 + (ws - 1)
                )
                assert_close(pad_red_out, exp_pad_red, atol=1e-6, rtol=1e-6)
            self._assert_intra_slots_idle()

            # A2.4: Async launch on stream_a, wait_post_process on stream_b with stream_a memory churn.
            rc_cs = cast_cases[2]
            in_cs = rc_cs.input_split_sizes_per_rank[rank]
            out_cs = rc_cs.output_split_sizes_per_rank[rank]
            dst_cs = rc_cs.dst_indices_per_rank[rank]
            src_cs = rc_cs.src_index_per_rank[rank]
            stream_a = torch.cuda.Stream(device=self.device)
            stream_b = torch.cuda.Stream(device=self.device)
            cs_solver = init_hier_group_reduce_meta_solver(
                input_split_sizes=out_cs,
                output_split_sizes=in_cs,
                dst_index=src_cs,
                src_indices=dst_cs,
                rank=rank,
                world_size=ws,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                use_a2av_impl=False,
                deterministic=True,
            )
            for cs_in_dt, cs_comm_dt in (
                (torch.bfloat16, None),
                (torch.float16, torch.float32),
            ):
                cs_grad = self._make_seeded_tensor(
                    (sum(out_cs), 4, 64), cs_in_dt, 5400 + rank
                )
                cs_init = self._make_seeded_tensor(
                    (sum(in_cs), 4, 64), cs_in_dt, 5500 + rank
                )
                cs_ref = cs_init.clone()
                with switch_env("MAGI_ATTENTION_HIERARCHICAL_COMM", "0"), switch_env(
                    "MAGI_ATTENTION_NATIVE_GRPCOLL", "0"
                ):
                    rw_cs = a2av_group_reduce_impl(
                        input=cs_grad,
                        output=cs_ref,
                        input_split_sizes=out_cs,
                        output_split_sizes=in_cs,
                        dst_index=src_cs,
                        src_indices=dst_cs,
                        group=self.process_group,
                        async_op=False,
                        acc_reduce=True,
                        deterministic=True,
                    )
                    cs_ref = rw_cs.wait_post_process(cs_ref)

                torch.cuda.synchronize()
                with torch.cuda.stream(stream_a):
                    cs_out = cs_init.clone()
                    w_cs = group_reduce(
                        input=cs_grad,
                        output=cs_out,
                        input_split_sizes=out_cs,
                        output_split_sizes=in_cs,
                        dst_index=src_cs,
                        src_indices=dst_cs,
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        comm_dtype=cs_comm_dt,
                        deterministic=True,
                        intra_group=self.intra_group,
                        inter_group=self.inter_group,
                        hier_group_reduce_meta_solver=cs_solver,
                    )
                    _ = torch.empty(
                        (max(1, sum(out_cs)), 4, 64),
                        dtype=torch.float32,
                        device=self.device,
                    ).zero_()
                with torch.cuda.stream(stream_b):
                    cs_out = w_cs.wait_post_process(cs_out)
                torch.cuda.current_stream(self.device).wait_stream(stream_a)
                torch.cuda.current_stream(self.device).wait_stream(stream_b)
                torch.cuda.synchronize()
                tol_cs = 5e-2 if cs_in_dt == torch.bfloat16 else 1e-2
                assert_close(
                    cs_out,
                    cs_ref,
                    atol=tol_cs,
                    rtol=tol_cs,
                    test_case=f"hier_symm_cross_stream/ws{ws}/{cs_in_dt}/{cs_comm_dt}",
                )
                self._assert_intra_slots_idle()

            # A2.12: Reusing a cached deterministic=False solver under deterministic=True or
            # MAGI_ATTENTION_DETERMINISTIC_MODE=1 rebuilds reduction determinism without mutating cache.
            rc_det = cast_cases[2]
            in_d = rc_det.input_split_sizes_per_rank[rank]
            out_d = rc_det.output_split_sizes_per_rank[rank]
            dst_d = rc_det.dst_indices_per_rank[rank]
            src_d = rc_det.src_index_per_rank[rank]
            cached_nondet = init_hier_group_reduce_meta_solver(
                input_split_sizes=out_d,
                output_split_sizes=in_d,
                dst_index=src_d,
                src_indices=dst_d,
                rank=rank,
                world_size=ws,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                use_a2av_impl=False,
                deterministic=False,
            )
            self.assertFalse(cached_nondet.deterministic)
            self.assertFalse(cached_nondet.range_reduce_kwargs_inter["deterministic"])

            rebuilt_det = init_hier_group_reduce_meta_solver(
                input_split_sizes=out_d,
                output_split_sizes=in_d,
                dst_index=src_d,
                src_indices=dst_d,
                rank=rank,
                world_size=ws,
                intra_group=self.intra_group,
                inter_group=self.inter_group,
                use_a2av_impl=False,
                deterministic=True,
                hier_group_reduce_meta_solver=cached_nondet,
            )
            self.assertIsNot(rebuilt_det, cached_nondet)
            self.assertTrue(rebuilt_det.deterministic)
            self.assertTrue(rebuilt_det.range_reduce_kwargs_inter["deterministic"])
            self.assertFalse(cached_nondet.deterministic)
            self.assertFalse(cached_nondet.range_reduce_kwargs_inter["deterministic"])

            g_det = self._make_seeded_tensor(
                (sum(out_d), 4, 64), torch.float32, 5700 + rank
            )
            b_det = self._make_seeded_tensor(
                (sum(in_d), 4, 64), torch.float32, 5800 + rank
            )
            for env_det in (False, True):
                prev_d: torch.Tensor | None = None
                ctx_env = (
                    switch_env("MAGI_ATTENTION_DETERMINISTIC_MODE", "1")
                    if env_det
                    else contextlib.nullcontext()
                )
                with ctx_env:
                    for _ in range(2):
                        cur_d = b_det.clone()
                        wd = group_reduce(
                            input=g_det,
                            output=cur_d,
                            input_split_sizes=out_d,
                            output_split_sizes=in_d,
                            dst_index=src_d,
                            src_indices=dst_d,
                            group=self.process_group,
                            async_op=True,
                            reduce_op="sum",
                            acc_reduce=True,
                            deterministic=not env_det,
                            intra_group=self.intra_group,
                            inter_group=self.inter_group,
                            hier_group_reduce_meta_solver=cached_nondet,
                        )
                        cur_d = wd.wait_post_process(cur_d)
                        if prev_d is None:
                            prev_d = cur_d.clone()
                        else:
                            self.assertTrue(torch.equal(prev_d, cur_d))
                        self._assert_intra_slots_idle()

            if ws >= 4:
                # A2.3: fp16 output initialized to -65504.0 with comm_dtype=fp32 and two
                # inter-node contributors each adding +32768.0 stays finite at 32.0 (no fp16 inf).
                intra_ws = dist.get_world_size(self.intra_group)
                c0, c1 = intra_ws, intra_ws + 1
                in_ov = [4] if rank in (c0, c1) else []
                dst_ov = [0] if rank in (c0, c1) else []
                out_ov = [4] if rank == 0 else []
                src_ov = [[c0, c1]] if rank == 0 else []
                grad_ov = (
                    torch.full(
                        (4, 4, 64), 32768.0, dtype=torch.float16, device=self.device
                    )
                    if rank in (c0, c1)
                    else torch.empty(
                        (0, 4, 64), dtype=torch.float16, device=self.device
                    )
                )
                for det_ov in (False, True):
                    out_ov_buf = (
                        torch.full(
                            (4, 4, 64),
                            -65504.0,
                            dtype=torch.float16,
                            device=self.device,
                        )
                        if rank == 0
                        else torch.empty(
                            (0, 4, 64), dtype=torch.float16, device=self.device
                        )
                    )
                    w_ov = group_reduce(
                        input=grad_ov,
                        output=out_ov_buf,
                        input_split_sizes=in_ov,
                        output_split_sizes=out_ov,
                        dst_index=dst_ov,
                        src_indices=src_ov,
                        group=self.process_group,
                        async_op=True,
                        reduce_op="sum",
                        acc_reduce=True,
                        comm_dtype=torch.float32,
                        deterministic=det_ov,
                        intra_group=self.intra_group,
                        inter_group=self.inter_group,
                    )
                    out_ov_buf = w_ov.wait_post_process(out_ov_buf)
                    if rank == 0:
                        self.assertTrue(
                            bool(torch.all(torch.isfinite(out_ov_buf)).item())
                        )
                        self.assertTrue(
                            torch.equal(out_ov_buf, torch.full_like(out_ov_buf, 32.0))
                        )
                    self._assert_intra_slots_idle()

                # A2.11: Swapped (intra_group, inter_group) fails fast before any collective.
                wrong_intra_ws = dist.get_world_size(self.inter_group)
                mismatch = (
                    rank % wrong_intra_ws != dist.get_rank(self.inter_group)
                ) or (rank // wrong_intra_ws != dist.get_rank(self.intra_group))
                all_mismatches: list[Any] = [None] * ws
                dist.all_gather_object(
                    all_mismatches, mismatch, group=self.process_group
                )
                self.assertTrue(any(all_mismatches))
                if mismatch:
                    with self.assertRaisesRegex(AssertionError, "row-major 2D"):
                        HierGroupCastMetaSolver(
                            input_split_size_list=[],
                            output_split_size_list=[],
                            dst_indices_list=[],
                            src_index_list=[],
                            rank=rank,
                            world_size=ws,
                            intra_group=self.inter_group,
                            inter_group=self.intra_group,
                            use_a2av_impl=False,
                        )
                dist.barrier(self.process_group, device_ids=[self.device.index])


class TestHierSymmGroupCollectiveWs2(TestHierSymmGroupCollectiveBase):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_hier_symm_group_collective_ws2(self) -> None:
        self._execute_hier_symm_suite()


class TestHierSymmGroupCollectiveWs4(TestHierSymmGroupCollectiveBase):
    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_hier_symm_group_collective_ws4(self) -> None:
        self._execute_hier_symm_suite()


class TestHierSymmGroupCollectiveWs6(TestHierSymmGroupCollectiveBase):
    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_hier_symm_group_collective_ws6(self) -> None:
        self._execute_hier_symm_suite()


class TestHierSymmGroupCollectiveWs8(TestHierSymmGroupCollectiveBase):
    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_hier_symm_group_collective_ws8(self) -> None:
        self._execute_hier_symm_suite()


if __name__ == "__main__":
    run_tests()
