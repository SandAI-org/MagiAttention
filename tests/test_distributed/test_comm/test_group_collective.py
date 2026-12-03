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

import datetime
import importlib.util
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

import magi_attention.magi_attn_comm_symm as symm
from magi_attention.api.functools import pad_at_dim
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._a2av_grpcoll_impl import (
    a2av_group_cast_impl,
)
from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._handle import (
    GrpCollHandle,
    GrpCollInterHandle,
    GrpCollIntraHandle,
    GrpCollSymmHandle,
)
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.comm.primitive.grpcoll._symm_buffer import GrpCollSymmCastResult
from magi_attention.comm.primitive.grpcoll.utils import (
    sanity_check_for_group_cast_meta_args_per_rank,
    sanity_check_for_group_reduce_meta_args_per_rank,
)
from magi_attention.common.enum import GrpCollBufferName
from magi_attention.magi_attn_ext import KernelBarrier
from magi_attention.testing import parameterize
from magi_attention.testing.dist_common import (
    DistTestBase,
    skip_if_world_size_filtered,
    with_comms,
)
from magi_attention.testing.grpcoll_symm_cases import (
    SymmCastRouteCase,
    generate_symm_cast_route_cases,
    strip_right_padded_output_splits,
)
from magi_attention.testing.precision import assert_close
from magi_attention.testing.utils import (
    switch_env,
    switch_envvar_context,
    switch_envvars,
)
from magi_attention.utils import wrap_to_list


class TestGroupCollective(DistTestBase):
    @property
    def backend(self) -> str:
        return "nccl"

    def _spawn_processes(self) -> None:
        # Hold a master TCPStore in the parent process across spawn to avoid port TOCTOU races
        # and c10d::FileStore flock EAGAIN on FUSE TMPDIR.
        self._tcp_master_store: dist.TCPStore | None = dist.TCPStore(
            "127.0.0.1",
            0,
            self.world_size,
            is_master=True,
            wait_for_workers=False,
        )
        Path(self.file_name).write_text(
            str(self._tcp_master_store.port), encoding="utf-8"
        )
        super()._spawn_processes()

    def tearDown(self) -> None:
        try:
            super().tearDown()
        finally:
            self._tcp_master_store = None

    def init_pg(self):
        tcp_port = int(Path(self.file_name).read_text(encoding="utf-8").strip())
        client_store = dist.TCPStore(
            "127.0.0.1",
            tcp_port,
            self.world_size,
            is_master=False,
            timeout=datetime.timedelta(minutes=30),
        )
        dist.init_process_group(
            backend=self.backend,
            store=client_store,
            world_size=self.world_size,
            rank=self.rank,
            timeout=datetime.timedelta(minutes=30),
        )
        torch.cuda.set_device(self.rank)
        self._set_random_seed()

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
        try:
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
            print(
                f"The NCCL group {self.process_group} cannot be registered due to error: \n{e}\n"
            )

    def destroy_pg(self) -> None:
        grpcoll_buffer_mgr.release_group(self.process_group)
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()

    @property
    def device(self) -> int:
        return torch.cuda.current_device()

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def process_group(self):
        return dist.distributed_c10d._get_default_group()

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
            return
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

        if test_kernel_barrier and not use_native_grpcoll:
            return

        if test_kernel_barrier:
            kernel_barrier = KernelBarrier(1)
        else:
            kernel_barrier = None

        # skip when enabling hier comm
        if use_hier_comm:
            # TODO: support hier comm as a sync op
            if not async_op:
                return
            # TODO: support hier comm with native grpcoll
            if use_native_grpcoll:
                return
            # TODO: support hier comm with cast_lse
            if cast_lse:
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
        if use_native_grpcoll:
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
        if use_native_grpcoll:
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
    @parameterize("use_native_grpcoll", [False, True])
    @parameterize("deterministic", [False, True])
    @parameterize("async_op", [False, True])
    def test_group_reduce(
        self,
        test_case: dict[str, Any],
        dtypes: tuple[torch.dtype, torch.dtype | None],  # (dtype, comm_dtype)
        use_hier_comm: bool,
        use_native_grpcoll: bool,
        deterministic: bool,
        async_op: bool,
    ):
        dtype, comm_dtype = dtypes
        use_native_grpcoll &= (
            self.native_grpcoll_registered and self.v1_grpcoll_available
        )
        reduce_op = test_case["reduce_op"]
        acc_reduce = test_case["acc_reduce"]
        is_lse_reduce = reduce_op == "lse"
        max_input_seqlen = test_case.get("max_input_seqlen", None)

        test_case_name = (
            f"{test_case['name']=} x {dtype=} x {comm_dtype=} x "
            f"{use_hier_comm=} x {use_native_grpcoll=} x "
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
            # TODO: support hier comm as a sync op
            if not async_op:
                return
            # TODO: support hier comm for other reduce ops
            if reduce_op != "sum":
                return
            # TODO: support hier comm with native grpcoll
            if use_native_grpcoll:
                return

        # skip when enabling grpcoll
        if use_native_grpcoll:
            # for now, native grpcoll is always deterministic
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
        if use_native_grpcoll:
            native_grpcoll_handle_dict = {"group_reduce": None}
        else:
            native_grpcoll_handle_dict = {}

        # switch the env flags
        switch_back = switch_envvars(
            envvar_name_list=[self.hier_comm_envvar, self.native_grpcoll_envvar],
            enable_dict={
                self.hier_comm_envvar: use_hier_comm,
                self.native_grpcoll_envvar: use_native_grpcoll,
            },
        )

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

        # switch the env flags back
        switch_back()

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
        if use_native_grpcoll:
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


class TestSymmGroupCastBase(DistTestBase):
    """Comprehensive ws = 1..8 symmetric-memory group_cast test suite."""

    timeout: int = 600

    @property
    def backend(self) -> str:
        return "nccl"

    def _spawn_processes(self) -> None:
        self._tcp_master_store: dist.TCPStore | None = dist.TCPStore(
            "127.0.0.1",
            0,
            self.world_size,
            is_master=True,
            wait_for_workers=False,
        )
        Path(self.file_name).write_text(
            str(self._tcp_master_store.port), encoding="utf-8"
        )
        super()._spawn_processes()

    def tearDown(self) -> None:
        try:
            super().tearDown()
        finally:
            self._tcp_master_store = None

    def init_pg(self) -> None:
        tcp_port = int(Path(self.file_name).read_text(encoding="utf-8").strip())
        client_store = dist.TCPStore(
            "127.0.0.1",
            tcp_port,
            self.world_size,
            is_master=False,
            timeout=datetime.timedelta(minutes=30),
        )
        dist.init_process_group(
            backend=self.backend,
            store=client_store,
            world_size=self.world_size,
            rank=self.rank,
            timeout=datetime.timedelta(minutes=30),
        )
        torch.cuda.set_device(self.rank)
        self._set_random_seed()
        grpcoll_buffer_mgr.initialize(group=self.process_group, config=GrpCollConfig())

    def destroy_pg(self) -> None:
        grpcoll_buffer_mgr.release_group(self.process_group)
        dist.barrier(device_ids=[torch.cuda.current_device()])
        dist.destroy_process_group()

    @property
    def process_group(self) -> dist.ProcessGroup:
        return dist.distributed_c10d._get_default_group()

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

        # Run 15 consecutive zero-copy epochs (>= 12, 5 full rotations of N_B=3 slots),
        # alternating release on default_stream (NULL stream 0) and non-default consumer_stream.
        for ep_iter in range(15):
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
                self.assertEqual(work.slot_idx, (work.epoch - 1) % 3)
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

        # 4. Unreleased zero-copy slot on fresh GroupCastQO (N_B = 3) at epoch N_B + 1 (= 4),
        # verifying epoch stays uncorrupted at 3, double-release raises RuntimeError, and retry succeeds!
        qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        self.assertEqual(qo_buf.num_slots, 3)
        self.assertEqual(qo_buf.epoch, 0)

        held_works: list[GrpCollSymmCastResult] = []
        for expected_ep in (1, 2, 3):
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

        self.assertEqual(qo_buf.epoch, 3)

        # Epoch 4 targets slot 0, which is still held by held_works[0] (epoch 1).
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
        self.assertEqual(qo_buf.epoch, 3)

        # Release slot 0 once; duplicate release must raise RuntimeError.
        held_works[0].release()
        with self.assertRaisesRegex(RuntimeError, "Duplicate release"):
            held_works[0].release()

        # Retry epoch 4 now succeeds cleanly on slot 0!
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
        self.assertEqual(w_ep4.epoch, 4)
        self.assertEqual(w_ep4.slot_idx, 0)
        self.assertEqual(qo_buf.epoch, 4)
        self._assert_bitwise_match(
            got_ep4, None, ref_outs, None, actual_out, "qo_retry_epoch_4"
        )

        # 5. Window growth while zero-copy slots (slots 1, 2, 0) are still in use must raise RuntimeError!
        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            qo_buf.ensure_window_capacity(qo_buf.slot_stride_bytes * 4)
        self.assertEqual(qo_buf.epoch, 4)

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
        # First release slot 1 so slot 1 itself is free for epoch 5, while slots 2 & 0 remain in use!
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
        # Epoch must still be 4 after failed growth check!
        self.assertEqual(qo_buf.epoch, 4)

        # Release remaining held slots (slot 2 and slot 0) across all ranks, then retry collective window growth!
        held_works[2].release()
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
        self.assertEqual(w_ep5.epoch, 5)
        self.assertEqual(w_ep5.slot_idx, 1)
        self.assertGreaterEqual(qo_buf.context.data_window_size(2), 6 * 1024 * 1024)
        self._assert_bitwise_match(
            got_big, None, big_ref_outs, None, big_tokens, "qo_big_growth_epoch_5"
        )
        w_ep5.release()

        # Verify symm_group_reduce_impl raises NotImplementedError.
        with self.assertRaises(NotImplementedError):
            group_reduce(
                input=x,
                output=torch.zeros_like(x),
                input_split_sizes=in_splits,
                output_split_sizes=in_splits,
                dst_index=[rank] * len(in_splits),
                src_indices=[[rank]] * len(in_splits),
                group=self.process_group,
            )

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
        self.assertEqual(qo_buf.context.active_slot_leases(2), 1)

        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            grpcoll_buffer_mgr.release_buffer(
                self.process_group, GrpCollBufferName.GroupCastQO
            )
        self.assertFalse(qo_buf.is_destroyed)
        self.assertIs(
            grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupCastQO
            ),
            qo_buf,
        )

        with self.assertRaisesRegex(RuntimeError, "while zero-copy slot"):
            grpcoll_buffer_mgr.release_group(self.process_group)
        self.assertIsNotNone(grpcoll_buffer_mgr.get_config(self.process_group))
        self.assertFalse(qo_buf.is_destroyed)

        with self.assertRaisesRegex(RuntimeError, "zero-copy slot lease"):
            qo_buf.context.deregister_data_window(2)
        with self.assertRaisesRegex(RuntimeError, "zero-copy slot lease"):
            qo_buf.context.close()

        w_held.release()
        self.assertEqual(qo_buf.context.active_slot_leases(2), 0)

        ctx_ref = qo_buf.context
        grpcoll_buffer_mgr.release_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        self.assertTrue(qo_buf.is_destroyed)
        self.assertFalse(ctx_ref.is_buffer_attached(2))
        self.assertEqual(ctx_ref.retired_epoch(2), expected_retired_ep)
        self.assertEqual(ctx_ref.retired_num_slots(2), 3)

        # Re-attaching with a mismatched num_slots after retiring at epoch > 0 must fail cleanly.
        with self.assertRaisesRegex(RuntimeError, "num_slots"):
            symm.SymmBuffer(ctx_ref, 2, 1)
        self.assertFalse(ctx_ref.is_buffer_attached(2))

        recreated_qo = grpcoll_buffer_mgr.get_symm_buffer(
            self.process_group, GrpCollBufferName.GroupCastQO
        )
        self.assertIsNot(recreated_qo, qo_buf)
        self.assertEqual(recreated_qo.epoch, expected_retired_ep)
        self.assertGreater(recreated_qo.slot_stride_bytes, 0)

        # Run 4 epochs (wrapping all 3 slots) with delayed rank-0 sender across CE and TMA
        # so any stale data_ready_epoch or released_from signal would corrupt the output.
        for rec_step in range(4):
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
            self.assertEqual(recreated_qo.context.active_slot_leases(2), 1)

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
        self.assertEqual(recreated_qo.context.active_slot_leases(2), 0)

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
                input_split_sizes=[1, 3],
                output_split_sizes=[1, 3],
                dst_indices=[[rank], [rank]],
                src_index=[rank, rank],
                group=self.process_group,
                native_grpcoll_handle_dict=route_hdict,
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

        # In-place mutation of caller dst_indices or handle lists must raise ValueError on reuse,
        # and a failed cast must not populate an empty handle_dict.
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
        mut_dst[1].clear()
        with self.assertRaisesRegex(ValueError, "Cached GrpCollSymmHandle"):
            group_cast(
                input=x_route,
                output=None,
                input_split_sizes=[2, 2],
                output_split_sizes=[2],
                dst_indices=mut_dst,
                src_index=[rank],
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


if __name__ == "__main__":
    run_tests()
