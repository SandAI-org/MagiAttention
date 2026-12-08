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

import importlib.util
import unittest
from typing import Any

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import run_tests

from magi_attention.api import calc_attn, dispatch, magi_attn_flex_key, undispatch
from magi_attention.api.magi_attn_interface import dist_attn_runtime_dict_mgr
from magi_attention.comm.primitive.grpcoll import group_cast, group_reduce
from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr
from magi_attention.comm.primitive.grpcoll._symm_buffer import SymmGrpCollBuffer
from magi_attention.common import AttnRanges
from magi_attention.common.enum import (
    AttnMaskType,
    AttnOverlapMode,
    GrpCollBufferName,
    NativeGrpCollImpl,
)
from magi_attention.config import DispatchConfig, DistAttnConfig, OverlapConfig
from magi_attention.dist_attn_runtime_mgr import (
    check_flag_comb,
    init_dist_attn_runtime_key,
)
from magi_attention.meta.collection.comm_meta import SymmGroupCollectiveArg
from magi_attention.meta.solver.dist_attn_solver import BaseDistAttnSolver
from magi_attention.testing import ref_attn_func
from magi_attention.testing.dist_common import (
    DistTestBase,
    skip_if_world_size_filtered,
    with_comms,
)
from magi_attention.testing.grpcoll_symm_cases import LoopbackTcpStoreMixin
from magi_attention.testing.precision import (
    EPSILON,
    MAX_MISMATCH_THRES,
    MISMATCH_THRES_RATIO,
    assert_close,
    extract_mismatch_threshold,
)
from magi_attention.testing.utils import switch_env
from magi_attention.utils import make_attn_mask_from_ffa_args

ALL_OVERLAP_DEGREES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmSequenceBase(LoopbackTcpStoreMixin, DistTestBase):
    """End-to-end distributed attention sequence suite for the symmetric group-collective backend."""

    @property
    def seed(self) -> int:
        return 20260403

    @property
    def world_size(self) -> int:
        return 1

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def destroy_pg(self) -> None:
        if dist.is_initialized():
            grpcoll_buffer_mgr.release_group(self.process_group)
        dist_attn_runtime_dict_mgr.clear()
        super().destroy_pg()

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(msg, flush=True)

    def _assert_all_symm_slots_idle(self) -> None:
        for buf_name in (
            GrpCollBufferName.GroupCastDefault,
            GrpCollBufferName.GroupReduceDefault,
            GrpCollBufferName.GroupCastQO,
            GrpCollBufferName.GroupReduceQO,
        ):
            key = (self.process_group, NativeGrpCollImpl.SYMM, buf_name.value)
            symm_buf = grpcoll_buffer_mgr._buffers.get(key)
            if isinstance(symm_buf, SymmGrpCollBuffer):
                for slot_idx in range(symm_buf.num_slots):
                    self.assertFalse(
                        symm_buf.native_buffer.is_slot_in_use(slot_idx),
                        msg=f"Expected {buf_name.value} slot {slot_idx} to be released",
                    )

    def _run_dist_attn_step(
        self,
        *,
        native_mode: str,
        q_global: torch.Tensor,
        k_global: torch.Tensor,
        v_global: torch.Tensor,
        do_global: torch.Tensor,
        q_ranges: AttnRanges,
        k_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        chunk_size: int,
        overlap_config: OverlapConfig,
        sink_global: torch.Tensor | None = None,
        return_max_logits: bool = False,
        extra_env: dict[str, str] | None = None,
        steady_no_sync_and_no_all_gather: bool = False,
        scalar_sum_backward: bool = False,
    ) -> dict[str, Any]:
        env_map: dict[str, str] = {"MAGI_ATTENTION_NATIVE_GRPCOLL": native_mode}
        if extra_env is not None:
            env_map.update(extra_env)

        total_sq = int(q_global.size(0))
        total_sk = int(k_global.size(0))
        nhq = int(q_global.size(1))
        nhk = int(k_global.size(1))
        d_qk = int(q_global.size(2))
        d_v = int(v_global.size(2))

        with switch_env(env_map):
            q_in = q_global.detach().clone().requires_grad_(True)
            k_in = k_global.detach().clone().requires_grad_(True)
            v_in = v_global.detach().clone().requires_grad_(True)
            sink_in = (
                sink_global.detach().clone().requires_grad_(True)
                if sink_global is not None
                else None
            )

            cfg = DistAttnConfig(
                dispatch_config=DispatchConfig(chunk_size=chunk_size),
                overlap_config=overlap_config,
                grpcoll_config=GrpCollConfig(),
            )
            key = magi_attn_flex_key(
                q_ranges=q_ranges,
                k_ranges=k_ranges,
                attn_mask_type=mask_types,
                total_seqlen_q=total_sq,
                total_seqlen_k=total_sk,
                num_heads_q=nhq,
                num_heads_kv=nhk,
                head_dim=d_qk,
                pad_size=0,
                cp_group_or_mesh=self.process_group,
                dist_attn_config=cfg,
                head_dim_v=d_v if d_v != d_qk else None,
            )
            mgr = dist_attn_runtime_dict_mgr.get(key)
            self.assertIsNotNone(mgr)
            assert mgr is not None
            runtime = mgr.dist_attn_runtime
            self.assertIs(runtime.cp_group_gc, self.process_group)
            self.assertIs(runtime.cp_group_gr, self.process_group)
            self.assertIs(runtime.cp_group_gc, runtime.cp_group_gr)

            lq = dispatch(q_in, key)
            lk = dispatch(k_in, key)
            lv = dispatch(v_in, key)
            ldo = dispatch(do_global, key)

            all_gather_calls = 0
            orig_all_gather_object = dist.all_gather_object

            def _counting_all_gather_object(*args: Any, **kwargs: Any) -> Any:
                nonlocal all_gather_calls
                all_gather_calls += 1
                return orig_all_gather_object(*args, **kwargs)

            if steady_no_sync_and_no_all_gather:
                torch.cuda.synchronize()
                dist.all_gather_object = _counting_all_gather_object  # type: ignore[assignment]
                torch.cuda.set_sync_debug_mode("error")

            try:
                local_out, meta = calc_attn(
                    lq,
                    lk,
                    lv,
                    key,
                    sink=sink_in,
                    return_max_logits=return_max_logits,
                )
                if native_mode == "symm":
                    self._assert_all_symm_slots_idle()
                if scalar_sum_backward:
                    local_out.sum().backward()
                else:
                    local_out.backward(ldo)
                if native_mode == "symm":
                    self._assert_all_symm_slots_idle()
            finally:
                if steady_no_sync_and_no_all_gather:
                    torch.cuda.set_sync_debug_mode(0)
                    dist.all_gather_object = orig_all_gather_object  # type: ignore[assignment]

            if steady_no_sync_and_no_all_gather:
                self.assertEqual(
                    all_gather_calls,
                    0,
                    msg="Expected zero all_gather_object calls during steady-state calc_attn + backward",
                )

            assert meta.lse is not None
            out_global = undispatch(local_out.detach(), key)
            lse_global = undispatch(meta.lse.detach(), key)
            assert (
                q_in.grad is not None
                and k_in.grad is not None
                and v_in.grad is not None
            )
            return {
                "out": out_global,
                "lse": lse_global,
                "local_lse": meta.lse.detach().clone(),
                "max_logits": (
                    meta.max_logits.detach().clone()
                    if meta.max_logits is not None
                    else None
                ),
                "dq": q_in.grad.detach().clone(),
                "dk": k_in.grad.detach().clone(),
                "dv": v_in.grad.detach().clone(),
                "dsink": (
                    sink_in.grad.detach().clone()
                    if sink_in is not None and sink_in.grad is not None
                    else None
                ),
                "key": key,
                "mgr": mgr,
                "save_tail_stage": runtime.save_tail_stage,
            }

    def _assert_matches_a2av_and_reference(
        self,
        *,
        case_name: str,
        symm_res: dict[str, Any],
        a2av_res: dict[str, Any],
        q_global: torch.Tensor,
        k_global: torch.Tensor,
        v_global: torch.Tensor,
        do_global: torch.Tensor,
        q_ranges: AttnRanges,
        k_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        sink_global: torch.Tensor | None = None,
        exact_fp64: bool = False,
    ) -> None:
        dtype = q_global.dtype
        if exact_fp64:
            for field in ("out", "lse", "dq", "dk", "dv"):
                assert_close(
                    symm_res[field],
                    a2av_res[field],
                    atol=1e-12,
                    rtol=1e-12,
                    test_case=f"{case_name} symm_vs_a2av => {field}",
                )
            return

        o_rtol = {torch.bfloat16: 0.05, torch.float16: 0.05}.get(dtype, 0.02)
        dq_rtol = {torch.bfloat16: 0.08, torch.float16: 0.05}.get(dtype, 0.03)
        dk_rtol = {torch.bfloat16: 0.15, torch.float16: 0.08}.get(dtype, 0.05)
        dv_rtol = {torch.bfloat16: 0.06, torch.float16: 0.05}.get(dtype, 0.03)

        attn_type_map = [
            {
                AttnMaskType.FULL: 0,
                AttnMaskType.CAUSAL: 1,
                AttnMaskType.INVCAUSAL: 2,
                AttnMaskType.BICAUSAL: 3,
            }[mt]
            for mt in mask_types
        ]
        mask = make_attn_mask_from_ffa_args(
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_type_map=attn_type_map,
            total_seqlen_q=int(q_global.size(0)),
            total_seqlen_k=int(k_global.size(0)),
            device=q_global.device,
        )

        q_hp = q_global.detach().clone().requires_grad_(True)
        k_hp = k_global.detach().clone().requires_grad_(True)
        v_hp = v_global.detach().clone().requires_grad_(True)
        sink_hp = (
            sink_global.detach().clone().requires_grad_(True)
            if sink_global is not None
            else None
        )
        out_hp, meta_hp = ref_attn_func(
            q=q_hp,
            k=k_hp,
            v=v_hp,
            mask=mask,
            sink=sink_hp,
            layout="thd",
            sink_layout="sh",
            backend="torch",
            high_precision=True,
            return_lse=True,
            online_softmax=True,
        )
        out_hp.backward(do_global)
        assert q_hp.grad is not None and k_hp.grad is not None and v_hp.grad is not None

        q_lp = q_global.detach().clone().requires_grad_(True)
        k_lp = k_global.detach().clone().requires_grad_(True)
        v_lp = v_global.detach().clone().requires_grad_(True)
        sink_lp = (
            sink_global.detach().clone().requires_grad_(True)
            if sink_global is not None
            else None
        )
        out_lp, meta_lp = ref_attn_func(
            q=q_lp,
            k=k_lp,
            v=v_lp,
            mask=mask,
            sink=sink_lp,
            layout="thd",
            sink_layout="sh",
            backend="torch",
            high_precision=False,
            return_lse=True,
            online_softmax=True,
        )
        out_lp.backward(do_global)
        assert q_lp.grad is not None and k_lp.grad is not None and v_lp.grad is not None

        checks: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float, float]
        ] = [
            ("o", symm_res["out"], out_lp, out_hp, EPSILON, o_rtol),
            ("dq", symm_res["dq"], q_lp.grad, q_hp.grad, EPSILON, dq_rtol),
            ("dk", symm_res["dk"], k_lp.grad, k_hp.grad, EPSILON, dk_rtol),
            ("dv", symm_res["dv"], v_lp.grad, v_hp.grad, EPSILON, dv_rtol),
        ]
        if meta_hp.lse is not None and meta_lp.lse is not None:
            checks.append(
                ("lse", symm_res["lse"], meta_lp.lse, meta_hp.lse, EPSILON, 0.01)
            )
        if (
            sink_global is not None
            and symm_res["dsink"] is not None
            and sink_hp is not None
            and sink_hp.grad is not None
            and sink_lp is not None
            and sink_lp.grad is not None
        ):
            checks.append(
                ("dsink", symm_res["dsink"], sink_lp.grad, sink_hp.grad, EPSILON, 0.05)
            )

        for name, actual, ref_lp, ref_hp, atol, rtol in checks:
            thres = extract_mismatch_threshold(
                actual=ref_lp,
                expected=ref_hp,
                atol=atol,
                rtol=rtol,
                mismatch_thres_ratio=MISMATCH_THRES_RATIO,
                min_mismatch_thres=0.0,
                max_mismatch_thres=MAX_MISMATCH_THRES,
            )
            assert_close(
                actual,
                ref_hp,
                atol=atol,
                rtol=rtol,
                mismatch_threshold=thres,
                test_case=f"{case_name} => {name}",
            )
            assert_close(
                actual,
                a2av_res[name if name != "o" else "out"],
                atol=max(atol, 2e-2),
                rtol=rtol,
                mismatch_threshold=max(thres, 0.02),
                test_case=f"{case_name} symm_vs_a2av => {name}",
            )

        if symm_res["max_logits"] is not None and a2av_res["max_logits"] is not None:
            assert_close(
                symm_res["max_logits"],
                a2av_res["max_logits"],
                atol=1e-3,
                rtol=1e-3,
                test_case=f"{case_name} => max_logits",
            )

    def _assert_matches_a2av_only(
        self,
        *,
        case_name: str,
        symm_res: dict[str, Any],
        a2av_res: dict[str, Any],
    ) -> None:
        tol_map = {
            "out": (2e-2, 0.05),
            "lse": (2e-2, 0.02),
            "dq": (3e-2, 0.08),
            "dk": (4e-2, 0.15),
            "dv": (3e-2, 0.06),
        }
        for field, (atol, rtol) in tol_map.items():
            self.assertTrue(
                torch.isfinite(symm_res[field]).all(),
                msg=f"Non-finite values in {field} for {case_name}",
            )
            assert_close(
                symm_res[field],
                a2av_res[field],
                atol=atol,
                rtol=rtol,
                mismatch_threshold=0.02,
                test_case=f"{case_name} symm_vs_a2av_only => {field}",
            )

    def _make_inputs(
        self,
        *,
        total_seqlen: int,
        nhq: int = 8,
        nhk: int = 2,
        d_qk: int = 128,
        d_v: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        seed_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + seed_offset)
        q = torch.randn(
            (total_seqlen, nhq, d_qk),
            generator=gen,
            device=self.device,
            dtype=dtype,
        )
        k = torch.randn(
            (total_seqlen, nhk, d_qk),
            generator=gen,
            device=self.device,
            dtype=dtype,
        )
        v = torch.randn(
            (total_seqlen, nhk, d_v),
            generator=gen,
            device=self.device,
            dtype=dtype,
        )
        do = torch.randn(
            (total_seqlen, nhq, d_v),
            generator=gen,
            device=self.device,
            dtype=dtype,
        )
        return q, k, v, do

    def _check_runtime_keys_solver_and_negative_contracts(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence runtime_keys_and_contracts ws={ws}"
        )
        q_r = AttnRanges.from_ranges([[0, 256 * ws]])
        k_r = AttnRanges.from_ranges([[0, 256 * ws]])
        cfg = DistAttnConfig(
            dispatch_config=DispatchConfig(chunk_size=32),
            overlap_config=OverlapConfig(
                mode=AttnOverlapMode.STATIC,
                degree=1,
                min_chunk_size=16,
                max_num_chunks=64,
            ),
        )

        keys: dict[str, Any] = {}
        for mode in ("0", "1", "symm"):
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": mode}):
                keys[mode] = init_dist_attn_runtime_key(
                    q_ranges=q_r,
                    k_ranges=k_r,
                    attn_mask_type=[AttnMaskType.FULL],
                    total_seqlen_q=256 * ws,
                    total_seqlen_k=256 * ws,
                    num_heads_q=8,
                    num_heads_kv=2,
                    head_dim=128,
                    pad_size=0,
                    chunk_size=32,
                    cp_group=self.process_group,
                    cp_mesh=None,
                    dist_attn_config=cfg,
                )

        self.assertIsNone(keys["0"].native_grpcoll_impl)
        self.assertEqual(keys["1"].native_grpcoll_impl, NativeGrpCollImpl.V1)
        self.assertEqual(keys["symm"].native_grpcoll_impl, NativeGrpCollImpl.SYMM)
        self.assertNotEqual(keys["0"], keys["1"])
        self.assertNotEqual(keys["0"], keys["symm"])
        self.assertNotEqual(keys["1"], keys["symm"])
        self.assertEqual(
            len({hash(keys["0"]), hash(keys["1"]), hash(keys["symm"])}),
            3,
        )

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            self.assertEqual(
                BaseDistAttnSolver.calc_split_alignment(
                    chunk_size=64,
                    num_heads=1,
                    head_dim=64,
                ),
                1,
            )

        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            }
        ):
            with self.assertRaisesRegex(AssertionError, "CUDA_DEVICE_MAX_CONNECTIONS"):
                check_flag_comb()

        probe = torch.zeros((4, 2, 128), device=self.device, dtype=torch.bfloat16)
        in_splits = [4] + [0] * (ws - 1)
        out_splits = [4] + [0] * (ws - 1)
        dst_indices = [[self.rank]] + [[] for _ in range(ws - 1)]
        src_index = [self.rank] + [ws] * (ws - 1)
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "0"}):
            with self.assertRaisesRegex(ValueError, "zero_copy=True"):
                group_cast(
                    input=probe,
                    output=None,
                    input_split_sizes=in_splits,
                    output_split_sizes=out_splits,
                    dst_indices=dst_indices,
                    src_index=src_index,
                    group=self.process_group,
                    zero_copy=True,
                )

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            with self.assertRaisesRegex(ValueError, "zero_copy=True"):
                group_reduce(
                    input=probe,
                    output=probe.clone(),
                    input_split_sizes=out_splits,
                    output_split_sizes=in_splits,
                    dst_index=src_index,
                    src_indices=dst_indices,
                    group=self.process_group,
                    zero_copy=True,
                )

        if ws == 1:
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                symm_arg = SymmGroupCollectiveArg(
                    input_split_size_list=[8],
                    output_split_size_list=[8],
                    dst_indices_list=[[0]],
                    src_index_list=[0],
                    rank=0,
                    world_size=1,
                    group=self.process_group,
                )
                self.assertEqual(symm_arg.symm_handle.world_size, 1)
                self.assertIs(
                    symm_arg.to_group_cast_args()["native_grpcoll_handle_dict"][
                        "group_cast"
                    ],
                    symm_arg.to_group_reduce_args()["native_grpcoll_handle_dict"][
                        "group_reduce"
                    ],
                )

    def _check_ws1_fast_path_and_parity(self) -> None:
        self._log("[RUNNING] symm_dist_attn_sequence ws1_fast_path_and_parity ws=1")
        total_sq = 512
        q, k, v, do = self._make_inputs(total_seqlen=total_sq, seed_offset=10)
        ov_cfg = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=1,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        for label, q_r, k_r, m_types in [
            (
                "ws1_full",
                AttnRanges.from_ranges([[0, total_sq]]),
                AttnRanges.from_ranges([[0, total_sq]]),
                [AttnMaskType.FULL],
            ),
            (
                "ws1_doc",
                AttnRanges.from_ranges([[0, 256], [256, 512]]),
                AttnRanges.from_ranges([[0, 256], [256, 512]]),
                [AttnMaskType.CAUSAL, AttnMaskType.FULL],
            ),
        ]:
            a2av_res = self._run_dist_attn_step(
                native_mode="0",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
                chunk_size=64,
                overlap_config=ov_cfg,
            )
            symm_res = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
                chunk_size=64,
                overlap_config=ov_cfg,
            )
            self.assertTrue(symm_res["mgr"].dist_attn_runtime.skip_comm)
            self._assert_matches_a2av_and_reference(
                case_name=label,
                symm_res=symm_res,
                a2av_res=a2av_res,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
            )

        q64, k64, v64, do64 = self._make_inputs(
            total_seqlen=128, dtype=torch.float64, seed_offset=15
        )
        qr64 = AttnRanges.from_ranges([[0, 128]])
        kr64 = AttnRanges.from_ranges([[0, 128]])
        a2av_64 = self._run_dist_attn_step(
            native_mode="0",
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL],
            chunk_size=16,
            overlap_config=ov_cfg,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        symm_64 = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL],
            chunk_size=16,
            overlap_config=ov_cfg,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        self._assert_matches_a2av_and_reference(
            case_name="ws1_fp64_sdpa",
            symm_res=symm_64,
            a2av_res=a2av_64,
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL],
            exact_fp64=True,
        )

    def _check_overlap_degrees_and_tail_reduce(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence overlap_degrees_1_to_8_and_tail ws={ws}"
        )
        total_sq = 512 * ws
        q, k, v, do = self._make_inputs(total_seqlen=total_sq, seed_offset=20 + ws)
        q_r = AttnRanges.from_ranges([[0, total_sq]])
        k_r = AttnRanges.from_ranges([[0, total_sq]])

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            grpcoll_buffer_mgr.initialize(
                group=self.process_group, config=GrpCollConfig()
            )
            gc_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupCastDefault
            )
            gr_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupReduceDefault
            )

        for hide_tail in ("0", "1"):
            for degree in ALL_OVERLAP_DEGREES:
                ov_cfg = OverlapConfig(
                    mode=AttnOverlapMode.STATIC,
                    degree=degree,
                    min_chunk_size=16,
                    max_num_chunks=64,
                )
                extra = {"MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail}
                a2av_res = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r,
                    k_ranges=k_r,
                    mask_types=[AttnMaskType.FULL],
                    chunk_size=64,
                    overlap_config=ov_cfg,
                    extra_env=extra,
                )
                gc_epoch_before = gc_def_buf.epoch
                gr_epoch_before = gr_def_buf.epoch
                symm_res = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r,
                    k_ranges=k_r,
                    mask_types=[AttnMaskType.FULL],
                    chunk_size=64,
                    overlap_config=ov_cfg,
                    extra_env=extra,
                )
                runtime = symm_res["mgr"].dist_attn_runtime
                self.assertEqual(runtime.overlap_degree, degree)
                self.assertEqual(symm_res["save_tail_stage"], hide_tail == "1")
                expected_gc_delta = (
                    (2 * degree - 1) if hide_tail == "1" else (2 * degree)
                )
                self.assertEqual(gc_def_buf.epoch - gc_epoch_before, expected_gc_delta)
                self.assertEqual(gr_def_buf.epoch - gr_epoch_before, degree)
                self._assert_matches_a2av_and_reference(
                    case_name=f"ws{ws}_d{degree}_tail{hide_tail}",
                    symm_res=symm_res,
                    a2av_res=a2av_res,
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r,
                    k_ranges=k_r,
                    mask_types=[AttnMaskType.FULL],
                )

        # Varlen multi-document routing ([CAUSAL, FULL, CAUSAL]) at degree >= 4 (4, 6, 8)
        # including steady-state zero-sync and debug watchdog verification.
        d1 = 128 * ws
        d2 = 384 * ws
        q_r_doc = AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]])
        k_r_doc = AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]])
        doc_masks = [AttnMaskType.CAUSAL, AttnMaskType.FULL, AttnMaskType.CAUSAL]
        for hide_tail in ("0", "1"):
            for degree in (4, 6, 8):
                ov_doc = OverlapConfig(
                    mode=AttnOverlapMode.STATIC,
                    degree=degree,
                    min_chunk_size=16,
                    max_num_chunks=64,
                )
                extra = {"MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail}
                a2av_doc = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r_doc,
                    k_ranges=k_r_doc,
                    mask_types=doc_masks,
                    chunk_size=64,
                    overlap_config=ov_doc,
                    extra_env=extra,
                )
                gc_epoch_before = gc_def_buf.epoch
                gr_epoch_before = gr_def_buf.epoch
                symm_doc = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r_doc,
                    k_ranges=k_r_doc,
                    mask_types=doc_masks,
                    chunk_size=64,
                    overlap_config=ov_doc,
                    extra_env=extra,
                )
                self.assertEqual(
                    symm_doc["mgr"].dist_attn_runtime.overlap_degree, degree
                )
                expected_gc_delta = (
                    (2 * degree - 1) if hide_tail == "1" else (2 * degree)
                )
                self.assertEqual(gc_def_buf.epoch - gc_epoch_before, expected_gc_delta)
                self.assertEqual(gr_def_buf.epoch - gr_epoch_before, degree)
                self._assert_matches_a2av_and_reference(
                    case_name=f"ws{ws}_varlen_doc_d{degree}_tail{hide_tail}",
                    symm_res=symm_doc,
                    a2av_res=a2av_doc,
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=q_r_doc,
                    k_ranges=k_r_doc,
                    mask_types=doc_masks,
                )

                if degree == 4:
                    symm_doc_steady = self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=q_r_doc,
                        k_ranges=k_r_doc,
                        mask_types=doc_masks,
                        chunk_size=64,
                        overlap_config=ov_doc,
                        extra_env=extra,
                        steady_no_sync_and_no_all_gather=True,
                    )
                    self._assert_matches_a2av_and_reference(
                        case_name=f"ws{ws}_varlen_doc_d4_tail{hide_tail}_steady",
                        symm_res=symm_doc_steady,
                        a2av_res=a2av_doc,
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=q_r_doc,
                        k_ranges=k_r_doc,
                        mask_types=doc_masks,
                    )
                    symm_doc_watchdog = self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=q_r_doc,
                        k_ranges=k_r_doc,
                        mask_types=doc_masks,
                        chunk_size=64,
                        overlap_config=ov_doc,
                        extra_env={
                            **extra,
                            "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000",
                        },
                    )
                    self._assert_matches_a2av_and_reference(
                        case_name=f"ws{ws}_varlen_doc_d4_tail{hide_tail}_watchdog",
                        symm_res=symm_doc_watchdog,
                        a2av_res=a2av_doc,
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=q_r_doc,
                        k_ranges=k_r_doc,
                        mask_types=doc_masks,
                    )

    def _check_masks_qo_comm_no_overlap_and_head_flatten(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence masks_qo_comm_no_overlap_flatten ws={ws}"
        )
        total_sq = 512 * ws
        q, k, v, do = self._make_inputs(total_seqlen=total_sq, seed_offset=40 + ws)
        sink_gen = torch.Generator(device=self.device)
        sink_gen.manual_seed(self.seed + 900 + ws)
        sink = (
            torch.randn(
                (2, 8), generator=sink_gen, device=self.device, dtype=torch.float32
            )
            * 0.25
        )

        d1 = 128 * ws
        d2 = 384 * ws
        ov3 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=64,
        )

        mask_cases: list[
            tuple[
                str,
                AttnRanges,
                AttnRanges,
                list[AttnMaskType],
                torch.Tensor | None,
                bool,
                dict[str, str],
            ]
        ] = [
            (
                f"ws{ws}_causal_sink",
                AttnRanges.from_ranges([[0, total_sq]]),
                AttnRanges.from_ranges([[0, total_sq]]),
                [AttnMaskType.CAUSAL],
                sink,
                False,
                {"MAGI_ATTENTION_DSINK_ALL_REDUCE_OP": "sum"},
            ),
            (
                f"ws{ws}_varlen_docs_ffa",
                AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]]),
                AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]]),
                [AttnMaskType.CAUSAL, AttnMaskType.FULL, AttnMaskType.CAUSAL],
                None,
                False,
                {},
            ),
            (
                f"ws{ws}_varlen_docs_max_logits",
                AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]]),
                AttnRanges.from_ranges([[0, d1], [d1, d2], [d2, total_sq]]),
                [AttnMaskType.CAUSAL, AttnMaskType.FULL, AttnMaskType.CAUSAL],
                None,
                True,
                {"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            ),
            (
                f"ws{ws}_skipped_remote_stages",
                AttnRanges.from_ranges([[0, 128]]),
                AttnRanges.from_ranges([[0, 128]]),
                [AttnMaskType.CAUSAL],
                None,
                False,
                {},
            ),
            (
                f"ws{ws}_flatten_head_groups_hp_reduce",
                AttnRanges.from_ranges([[0, d2], [d2, total_sq]]),
                AttnRanges.from_ranges([[0, d2], [d2, total_sq]]),
                [AttnMaskType.CAUSAL, AttnMaskType.FULL],
                None,
                False,
                {
                    "MAGI_ATTENTION_FLATTEN_HEAD_GROUPS": "1",
                    "MAGI_ATTENTION_BWD_HIGH_PRECISION_REDUCE": "1",
                },
            ),
        ]

        for label, q_r, k_r, m_types, sink_arg, ret_ml, extra in mask_cases:
            a2av_res = self._run_dist_attn_step(
                native_mode="0",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
                chunk_size=64,
                overlap_config=ov3,
                sink_global=sink_arg,
                return_max_logits=ret_ml,
                extra_env=extra,
            )
            symm_res = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
                chunk_size=64,
                overlap_config=ov3,
                sink_global=sink_arg,
                return_max_logits=ret_ml,
                extra_env=extra,
            )
            self._assert_matches_a2av_and_reference(
                case_name=label,
                symm_res=symm_res,
                a2av_res=a2av_res,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r,
                k_ranges=k_r,
                mask_types=m_types,
                sink_global=sink_arg,
            )

        q_r_doc = AttnRanges.from_ranges([[0, d2], [d2, total_sq]])
        k_r_doc = AttnRanges.from_ranges([[0, d2], [d2, total_sq]])
        for hp_flag in ("0", "1"):
            qo_env = {
                "MAGI_ATTENTION_QO_COMM": "1",
                "MAGI_ATTENTION_FWD_HIGH_PRECISION_REDUCE": hp_flag,
                "MAGI_ATTENTION_BWD_HIGH_PRECISION_REDUCE": hp_flag,
            }
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                gc_qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastQO
                )
                gr_qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupReduceQO
                )
            gc_qo_before = gc_qo_buf.epoch
            gr_qo_before = gr_qo_buf.epoch

            a2av_qo = self._run_dist_attn_step(
                native_mode="0",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=64,
                overlap_config=OverlapConfig(degree=1),
                extra_env=qo_env,
            )
            symm_qo = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=64,
                overlap_config=OverlapConfig(degree=1),
                extra_env=qo_env,
            )
            self.assertGreater(gc_qo_buf.epoch, gc_qo_before)
            self.assertGreater(gr_qo_buf.epoch, gr_qo_before)
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_qo_comm_hp{hp_flag}",
                symm_res=symm_qo,
                a2av_res=a2av_qo,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            )

            symm_qo_steady = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=64,
                overlap_config=OverlapConfig(degree=1),
                extra_env=qo_env,
                steady_no_sync_and_no_all_gather=True,
            )
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_qo_comm_hp{hp_flag}_steady",
                symm_res=symm_qo_steady,
                a2av_res=a2av_qo,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            )

            symm_qo_watchdog = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=64,
                overlap_config=OverlapConfig(degree=1),
                extra_env={
                    **qo_env,
                    "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000",
                },
            )
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_qo_comm_hp{hp_flag}_watchdog",
                symm_res=symm_qo_watchdog,
                a2av_res=a2av_qo,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=q_r_doc,
                k_ranges=k_r_doc,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            )

        # Scalar-loss backward (local_out.sum().backward()) supplies an expanded zero-stride
        # grad_output; verify qo_comm=1 with flatten_head_groups=0 normalizes contiguity cleanly.
        do_ones = torch.ones_like(do)
        scalar_qo_env = {
            "MAGI_ATTENTION_QO_COMM": "1",
            "MAGI_ATTENTION_FLATTEN_HEAD_GROUPS": "0",
        }
        a2av_scalar_qo = self._run_dist_attn_step(
            native_mode="0",
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do_ones,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=64,
            overlap_config=OverlapConfig(degree=1),
            extra_env=scalar_qo_env,
            scalar_sum_backward=True,
        )
        symm_scalar_qo = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do_ones,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=64,
            overlap_config=OverlapConfig(degree=1),
            extra_env=scalar_qo_env,
            scalar_sum_backward=True,
        )
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_qo_comm_scalar_sum_backward",
            symm_res=symm_scalar_qo,
            a2av_res=a2av_scalar_qo,
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do_ones,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
        )

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            gr_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupReduceDefault
            )
        gr_def_before = gr_def_buf.epoch
        a2av_no_ov = self._run_dist_attn_step(
            native_mode="0",
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=64,
            overlap_config=OverlapConfig(degree=0),
        )
        symm_no_ov = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=64,
            overlap_config=OverlapConfig(degree=0),
        )
        self.assertTrue(symm_no_ov["mgr"].dist_attn_runtime.no_overlap)
        self.assertGreater(gr_def_buf.epoch, gr_def_before)
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_no_overlap",
            symm_res=symm_no_ov,
            a2av_res=a2av_no_ov,
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do,
            q_ranges=q_r_doc,
            k_ranges=k_r_doc,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
        )

    def _check_no_grad_and_empty_route_presizing(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence no_grad_and_empty_route_presizing ws={ws}"
        )
        total_sq = 256 * ws
        q, k, v, do = self._make_inputs(total_seqlen=total_sq, seed_offset=55 + ws)
        qr = AttnRanges.from_ranges([[0, total_sq]])
        kr = AttnRanges.from_ranges([[0, total_sq]])

        # 1. Under torch.no_grad(), leaf inputs with requires_grad=True must NOT allocate
        # GroupReduceDefault on no_overlap or compile backward plans under qo_comm=1.
        dist_attn_runtime_dict_mgr.clear()
        grpcoll_buffer_mgr.release_group(self.process_group)

        sized_buf_indices: list[int] = []
        orig_ensure = SymmGrpCollBuffer.ensure_window_capacity

        def _spying_ensure_window_capacity(
            self: SymmGrpCollBuffer, min_slot_bytes: int
        ) -> int:
            sized_buf_indices.append(self.buf_idx)
            return orig_ensure(self, min_slot_bytes)

        SymmGrpCollBuffer.ensure_window_capacity = _spying_ensure_window_capacity  # type: ignore[method-assign]
        try:
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                q_leaf = q.detach().clone().requires_grad_(True)
                k_leaf = k.detach().clone().requires_grad_(True)
                v_leaf = v.detach().clone().requires_grad_(True)
                cfg_no_ov = DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=32),
                    overlap_config=OverlapConfig(degree=0),
                    grpcoll_config=GrpCollConfig(),
                )
                key_no_ov = magi_attn_flex_key(
                    q_ranges=qr,
                    k_ranges=kr,
                    attn_mask_type=[AttnMaskType.FULL],
                    total_seqlen_q=total_sq,
                    total_seqlen_k=total_sq,
                    num_heads_q=int(q.size(1)),
                    num_heads_kv=int(k.size(1)),
                    head_dim=int(q.size(2)),
                    pad_size=0,
                    cp_group_or_mesh=self.process_group,
                    dist_attn_config=cfg_no_ov,
                )
                lq = dispatch(q_leaf, key_no_ov)
                lk = dispatch(k_leaf, key_no_ov)
                lv = dispatch(v_leaf, key_no_ov)
                with torch.no_grad():
                    out_ng, _ = calc_attn(lq, lk, lv, key_no_ov)
                self.assertFalse(out_ng.requires_grad)
                self._assert_all_symm_slots_idle()

            gr_def_key = (
                self.process_group,
                NativeGrpCollImpl.SYMM,
                GrpCollBufferName.GroupReduceDefault.value,
            )
            self.assertNotIn(gr_def_key, grpcoll_buffer_mgr._buffers)
            self.assertNotIn(1, sized_buf_indices)

            with switch_env(
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                    "MAGI_ATTENTION_QO_COMM": "1",
                }
            ):
                q_leaf_qo = q.detach().clone().requires_grad_(True)
                k_leaf_qo = k.detach().clone().requires_grad_(True)
                v_leaf_qo = v.detach().clone().requires_grad_(True)
                cfg_qo = DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=32),
                    overlap_config=OverlapConfig(degree=1),
                    grpcoll_config=GrpCollConfig(),
                )
                key_qo = magi_attn_flex_key(
                    q_ranges=qr,
                    k_ranges=kr,
                    attn_mask_type=[AttnMaskType.CAUSAL],
                    total_seqlen_q=total_sq,
                    total_seqlen_k=total_sq,
                    num_heads_q=int(q.size(1)),
                    num_heads_kv=int(k.size(1)),
                    head_dim=int(q.size(2)),
                    pad_size=0,
                    cp_group_or_mesh=self.process_group,
                    dist_attn_config=cfg_qo,
                )
                lq_qo = dispatch(q_leaf_qo, key_qo)
                lk_qo = dispatch(k_leaf_qo, key_qo)
                lv_qo = dispatch(v_leaf_qo, key_qo)
                with torch.no_grad():
                    out_qo_ng, _ = calc_attn(lq_qo, lk_qo, lv_qo, key_qo)
                self.assertFalse(out_qo_ng.requires_grad)
                self._assert_all_symm_slots_idle()

                gc_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastDefault
                )
                gc_qo_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastQO
                )
                for _, sub_cache in gc_def_buf._plan_cache.values():
                    for sub_key in sub_cache:
                        self.assertEqual(sub_key[0], "cast")
                qo_sub_keys = [
                    sub_key
                    for _, sub_cache in gc_qo_buf._plan_cache.values()
                    for sub_key in sub_cache
                ]
                self.assertGreater(len(qo_sub_keys), 0)
                for sub_key in qo_sub_keys:
                    self.assertEqual(sub_key[0], "cast")
                    self.assertEqual(len(sub_key[1]), 1)
                    self.assertEqual(sub_key[2], 0)
        finally:
            SymmGrpCollBuffer.ensure_window_capacity = orig_ensure  # type: ignore[method-assign]

        # 2. Globally empty remote route (single chunk [0, 32) owned by one rank, so zero
        # cross-rank tokens and max_slot_bytes == 0 across all stages) must still pre-register
        # active buffer windows up front in ensure_symm_window_capacity before any collective runs.
        dist_attn_runtime_dict_mgr.clear()
        grpcoll_buffer_mgr.release_group(self.process_group)

        empty_qr = AttnRanges.from_ranges([[0, 32]])
        empty_kr = AttnRanges.from_ranges([[0, 32]])
        ov1 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=1,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            grpcoll_buffer_mgr.initialize(
                group=self.process_group, config=GrpCollConfig()
            )
            cfg_empty = DistAttnConfig(
                dispatch_config=DispatchConfig(chunk_size=32),
                overlap_config=ov1,
                grpcoll_config=GrpCollConfig(),
            )
            key_empty = magi_attn_flex_key(
                q_ranges=empty_qr,
                k_ranges=empty_kr,
                attn_mask_type=[AttnMaskType.FULL],
                total_seqlen_q=total_sq,
                total_seqlen_k=total_sq,
                num_heads_q=int(q.size(1)),
                num_heads_kv=int(k.size(1)),
                head_dim=int(q.size(2)),
                pad_size=0,
                cp_group_or_mesh=self.process_group,
                dist_attn_config=cfg_empty,
            )
            mgr_empty = dist_attn_runtime_dict_mgr.get(key_empty)
            self.assertIsNotNone(mgr_empty)
            assert mgr_empty is not None
            rt_empty = mgr_empty.dist_attn_runtime
            for kv_arg in rt_empty.comm_meta.kv_group_collective_args_list:
                self.assertEqual(sum(kv_arg.output_split_size_list), 0)

            lq_e = dispatch(q, key_empty)
            lk_e = dispatch(k, key_empty)
            lv_e = dispatch(v, key_empty)
            rt_empty.ensure_symm_window_capacity(
                local_q=lq_e,
                local_k=lk_e,
                local_v=lv_e,
                need_bwd=True,
            )
            gc_empty_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupCastDefault
            )
            gr_empty_buf = grpcoll_buffer_mgr.get_symm_buffer(
                self.process_group, GrpCollBufferName.GroupReduceDefault
            )
            self.assertEqual(gc_empty_buf.epoch, 0)
            self.assertGreater(gc_empty_buf.slot_stride_bytes, 0)
            self.assertEqual(gr_empty_buf.epoch, 0)
            self.assertGreater(gr_empty_buf.slot_stride_bytes, 0)

        self._run_dist_attn_step(
            native_mode="symm",
            q_global=q,
            k_global=k,
            v_global=v,
            do_global=do,
            q_ranges=empty_qr,
            k_ranges=empty_kr,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=ov1,
            steady_no_sync_and_no_all_gather=True,
        )

    def _check_fp64_exact_and_asymmetric_mla(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence fp64_exact_and_asymmetric_mla ws={ws}"
        )
        ov3 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=64,
        )

        sq64 = 128 * ws
        q64, k64, v64, do64 = self._make_inputs(
            total_seqlen=sq64,
            nhq=4,
            nhk=2,
            d_qk=64,
            d_v=64,
            dtype=torch.float64,
            seed_offset=60 + ws,
        )
        qr64 = AttnRanges.from_ranges([[0, sq64 // 2], [sq64 // 2, sq64]])
        kr64 = AttnRanges.from_ranges([[0, sq64 // 2], [sq64 // 2, sq64]])
        a2av_64 = self._run_dist_attn_step(
            native_mode="0",
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=16,
            overlap_config=ov3,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        symm_64 = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            chunk_size=16,
            overlap_config=ov3,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_fp64_sdpa",
            symm_res=symm_64,
            a2av_res=a2av_64,
            q_global=q64,
            k_global=k64,
            v_global=v64,
            do_global=do64,
            q_ranges=qr64,
            k_ranges=kr64,
            mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            exact_fp64=True,
        )

        sq_mla = 256 * ws
        q_m, k_m, v_m, do_m = self._make_inputs(
            total_seqlen=sq_mla,
            nhq=8,
            nhk=2,
            d_qk=192,
            d_v=128,
            dtype=torch.bfloat16,
            seed_offset=80 + ws,
        )
        qr_m = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        kr_m = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        for hide_tail in ("0", "1"):
            extra_mla = {
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail,
            }
            a2av_m = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=qr_m,
                k_ranges=kr_m,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov3,
                extra_env=extra_mla,
            )
            symm_m = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=qr_m,
                k_ranges=kr_m,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov3,
                extra_env=extra_mla,
            )
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_mla_192_128_tail{hide_tail}",
                symm_res=symm_m,
                a2av_res=a2av_m,
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=qr_m,
                k_ranges=kr_m,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
            )

        # MLA (d_qk=192, d_v=128) + qo_comm=1 with skipped remote stages on upper CP ranks
        # and multi-document active stages, plus copy-mode _fetch_remote_qo_do_lse shape check.
        mla_qo_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            "MAGI_ATTENTION_QO_COMM": "1",
        }
        qr_mla_skip = AttnRanges.from_ranges([[0, 64]])
        kr_mla_skip = AttnRanges.from_ranges([[0, 64]])
        for case_suffix, q_r_case, k_r_case, m_case in [
            ("skip_stage", qr_mla_skip, kr_mla_skip, [AttnMaskType.CAUSAL]),
            ("multi_doc", qr_m, kr_m, [AttnMaskType.CAUSAL, AttnMaskType.FULL]),
        ]:
            a2av_m_qo = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=q_r_case,
                k_ranges=k_r_case,
                mask_types=m_case,
                chunk_size=32,
                overlap_config=OverlapConfig(degree=1),
                extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            )
            symm_m_qo = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=q_r_case,
                k_ranges=k_r_case,
                mask_types=m_case,
                chunk_size=32,
                overlap_config=OverlapConfig(degree=1),
                extra_env=mla_qo_env,
            )
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_mla_192_128_qo_{case_suffix}",
                symm_res=symm_m_qo,
                a2av_res=a2av_m_qo,
                q_global=q_m,
                k_global=k_m,
                v_global=v_m,
                do_global=do_m,
                q_ranges=q_r_case,
                k_ranges=k_r_case,
                mask_types=m_case,
            )

            if case_suffix == "multi_doc":
                mla_rt = symm_m_qo["mgr"].dist_attn_runtime
                local_sq = sq_mla // ws
                with switch_env(
                    {"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **mla_qo_env}
                ):
                    sample_q = torch.zeros(
                        (local_sq, 8, 192), device=self.device, dtype=torch.bfloat16
                    )
                    sample_o = torch.zeros(
                        (local_sq, 8, 128), device=self.device, dtype=torch.bfloat16
                    )
                    sample_do = torch.zeros(
                        (local_sq, 8, 128), device=self.device, dtype=torch.bfloat16
                    )
                    sample_lse = torch.zeros(
                        (local_sq, 8), device=self.device, dtype=torch.float32
                    )
                    copy_work, copy_buf = mla_rt._fetch_remote_qo_do_lse(
                        local_qo_do=(sample_q, sample_o, sample_do),
                        local_lse=sample_lse,
                        overlap_stage=0,
                        zero_copy=False,
                        buffer_name=GrpCollBufferName.GroupCastQO,
                    )
                    ready_qo_do, _ = copy_work.wait_post_process(copy_buf)
                    self.assertEqual(
                        [int(t.size(-1)) for t in ready_qo_do], [192, 128, 128]
                    )

    def _check_deterministic_mode(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence deterministic_bitwise ws={ws}")
        total_sq = 512 * ws
        q, k, v, do = self._make_inputs(total_seqlen=total_sq, seed_offset=100 + ws)
        qr = AttnRanges.from_ranges([[0, total_sq // 2], [total_sq // 2, total_sq]])
        kr = AttnRanges.from_ranges([[0, total_sq // 2], [total_sq // 2, total_sq]])
        ov = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3 if ws >= 2 else 1,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        det_env = {"MAGI_ATTENTION_DETERMINISTIC_MODE": "1"}

        runs = [
            self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=qr,
                k_ranges=kr,
                mask_types=[AttnMaskType.CAUSAL, AttnMaskType.FULL],
                chunk_size=64,
                overlap_config=ov,
                extra_env=det_env,
            )
            for _ in range(3)
        ]
        for rep in (1, 2):
            for field in ("out", "lse", "dq", "dk", "dv"):
                self.assertTrue(
                    torch.equal(
                        runs[0][field].view(torch.uint8),
                        runs[rep][field].view(torch.uint8),
                    ),
                    msg=f"Deterministic mismatch on {field} at ws={ws} rep={rep}",
                )

    def _check_window_growth_zero_sync_and_watchdog(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence window_growth_zero_sync_watchdog ws={ws}"
        )
        dist_attn_runtime_dict_mgr.clear()
        grpcoll_buffer_mgr.release_group(self.process_group)

        ov3 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=128,
        )
        prev_stride = 0
        prev_gr_stride = 0
        last_inputs: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        last_a2av_res: dict[str, Any] | None = None
        # With nhk=8, d_qk=d_v=128 (4 KiB per KV token in bf16), mult=(128, 512, 1024)
        # crosses the 2 MiB window floor on step 1 (>2.25 MiB at ws=2) and doubles again
        # on step 2 (>4.1 MiB at ws=2), forcing genuine window re-registration at every ws>=2.
        for idx, mult in enumerate((128, 512, 1024)):
            sq = mult * ws
            q, k, v, do = self._make_inputs(
                total_seqlen=sq,
                nhq=16,
                nhk=8,
                d_qk=128,
                d_v=128,
                seed_offset=120 + ws * 10 + idx,
            )
            last_inputs = (q, k, v, do)
            qr = AttnRanges.from_ranges([[0, sq]])
            kr = AttnRanges.from_ranges([[0, sq]])

            a2av_growth = self._run_dist_attn_step(
                native_mode="0",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=qr,
                k_ranges=kr,
                mask_types=[AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov3,
            )
            last_a2av_res = a2av_growth

            gc_epoch_before = 0
            gr_epoch_before = 0
            if idx > 0:
                with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                    gc_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                        self.process_group, GrpCollBufferName.GroupCastDefault
                    )
                    gr_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                        self.process_group, GrpCollBufferName.GroupReduceDefault
                    )
                gc_epoch_before = gc_def_buf.epoch
                gr_epoch_before = gr_def_buf.epoch

            symm_res = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=qr,
                k_ranges=kr,
                mask_types=[AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov3,
            )
            self.assertEqual(symm_res["mgr"].dist_attn_runtime.overlap_degree, 3)
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                gc_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupCastDefault
                )
                gr_def_buf = grpcoll_buffer_mgr.get_symm_buffer(
                    self.process_group, GrpCollBufferName.GroupReduceDefault
                )
            cur_stride = gc_def_buf.slot_stride_bytes
            cur_gr_stride = gr_def_buf.slot_stride_bytes
            self.assertGreater(cur_stride, 0)
            self.assertGreater(cur_gr_stride, 0)
            if idx > 0:
                self.assertGreater(cur_stride, prev_stride)
                if idx > 1:
                    self.assertGreater(cur_gr_stride, prev_gr_stride)
                else:
                    self.assertGreaterEqual(cur_gr_stride, prev_gr_stride)
                expected_gc_delta = (
                    (2 * 3 - 1) if symm_res["save_tail_stage"] else (2 * 3)
                )
                self.assertEqual(gc_def_buf.epoch - gc_epoch_before, expected_gc_delta)
                self.assertEqual(gr_def_buf.epoch - gr_epoch_before, 3)
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_window_growth_step{idx}",
                symm_res=symm_res,
                a2av_res=a2av_growth,
                q_global=q,
                k_global=k,
                v_global=v,
                do_global=do,
                q_ranges=qr,
                k_ranges=kr,
                mask_types=[AttnMaskType.FULL],
            )
            prev_stride = cur_stride
            prev_gr_stride = cur_gr_stride

        assert last_inputs is not None and last_a2av_res is not None
        q_last, k_last, v_last, do_last = last_inputs
        sq_last = int(q_last.size(0))
        qr_last = AttnRanges.from_ranges([[0, sq_last]])
        kr_last = AttnRanges.from_ranges([[0, sq_last]])

        steady_res = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q_last,
            k_global=k_last,
            v_global=v_last,
            do_global=do_last,
            q_ranges=qr_last,
            k_ranges=kr_last,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=ov3,
            steady_no_sync_and_no_all_gather=True,
        )
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_steady_no_sync",
            symm_res=steady_res,
            a2av_res=last_a2av_res,
            q_global=q_last,
            k_global=k_last,
            v_global=v_last,
            do_global=do_last,
            q_ranges=qr_last,
            k_ranges=kr_last,
            mask_types=[AttnMaskType.FULL],
        )

        watchdog_res = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q_last,
            k_global=k_last,
            v_global=v_last,
            do_global=do_last,
            q_ranges=qr_last,
            k_ranges=kr_last,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=ov3,
            extra_env={"MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000"},
        )
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_debug_watchdog",
            symm_res=watchdog_res,
            a2av_res=last_a2av_res,
            q_global=q_last,
            k_global=k_last,
            v_global=v_last,
            do_global=do_last,
            q_ranges=qr_last,
            k_ranges=kr_last,
            mask_types=[AttnMaskType.FULL],
        )

        # Long-sequence multi-document acceptance cases (8,192 tokens/rank FULL_DOCUMENT &
        # CAUSAL_DOCUMENT at degree 2/3/4 with runtime-key transitions, plus 32,768 tokens/rank
        # CAUSAL_DOCUMENT at degree 6/8 and qo_comm=1, verified in normal and watchdog modes).
        sq_8k = 8192 * ws
        q_8k, k_8k, v_8k, do_8k = self._make_inputs(
            total_seqlen=sq_8k,
            nhq=4,
            nhk=1,
            d_qk=128,
            d_v=128,
            seed_offset=160 + ws,
        )
        b1_8k = sq_8k // 4
        b2_8k = (3 * sq_8k) // 4
        doc_r_8k = AttnRanges.from_ranges([[0, b1_8k], [b1_8k, b2_8k], [b2_8k, sq_8k]])
        alt_r_8k = AttnRanges.from_ranges([[0, sq_8k // 2], [sq_8k // 2, sq_8k]])
        for label_8k, qr_8, kr_8, masks_8, deg_8 in [
            (
                "d2_key_a",
                alt_r_8k,
                alt_r_8k,
                [AttnMaskType.CAUSAL, AttnMaskType.FULL],
                2,
            ),
            (
                "d2_key_b",
                doc_r_8k,
                doc_r_8k,
                [AttnMaskType.CAUSAL, AttnMaskType.CAUSAL, AttnMaskType.CAUSAL],
                2,
            ),
            (
                "full_doc_8k_d3",
                doc_r_8k,
                doc_r_8k,
                [AttnMaskType.FULL, AttnMaskType.FULL, AttnMaskType.FULL],
                3,
            ),
            (
                "full_doc_8k_d4",
                doc_r_8k,
                doc_r_8k,
                [AttnMaskType.FULL, AttnMaskType.FULL, AttnMaskType.FULL],
                4,
            ),
            (
                "causal_doc_8k_d3",
                doc_r_8k,
                doc_r_8k,
                [AttnMaskType.CAUSAL, AttnMaskType.CAUSAL, AttnMaskType.CAUSAL],
                3,
            ),
            (
                "causal_doc_8k_d4",
                doc_r_8k,
                doc_r_8k,
                [AttnMaskType.CAUSAL, AttnMaskType.CAUSAL, AttnMaskType.CAUSAL],
                4,
            ),
        ]:
            ov_8 = OverlapConfig(
                mode=AttnOverlapMode.STATIC,
                degree=deg_8,
                min_chunk_size=16,
                max_num_chunks=128,
            )
            a2av_8 = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_8k,
                k_global=k_8k,
                v_global=v_8k,
                do_global=do_8k,
                q_ranges=qr_8,
                k_ranges=kr_8,
                mask_types=masks_8,
                chunk_size=256,
                overlap_config=ov_8,
            )
            symm_8 = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_8k,
                k_global=k_8k,
                v_global=v_8k,
                do_global=do_8k,
                q_ranges=qr_8,
                k_ranges=kr_8,
                mask_types=masks_8,
                chunk_size=256,
                overlap_config=ov_8,
            )
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_{label_8k}",
                symm_res=symm_8,
                a2av_res=a2av_8,
            )
            symm_8_wd = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_8k,
                k_global=k_8k,
                v_global=v_8k,
                do_global=do_8k,
                q_ranges=qr_8,
                k_ranges=kr_8,
                mask_types=masks_8,
                chunk_size=256,
                overlap_config=ov_8,
                extra_env={"MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000"},
            )
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_{label_8k}_watchdog",
                symm_res=symm_8_wd,
                a2av_res=a2av_8,
            )

        sq_32k = 32768 * ws
        q_32k, k_32k, v_32k, do_32k = self._make_inputs(
            total_seqlen=sq_32k,
            nhq=4,
            nhk=1,
            d_qk=128,
            d_v=128,
            seed_offset=180 + ws,
        )
        c1_32k = sq_32k // 4
        c2_32k = (3 * sq_32k) // 4
        doc_r_32k = AttnRanges.from_ranges(
            [[0, c1_32k], [c1_32k, c2_32k], [c2_32k, sq_32k]]
        )
        causal_masks_32k = [
            AttnMaskType.CAUSAL,
            AttnMaskType.CAUSAL,
            AttnMaskType.CAUSAL,
        ]
        for label_32k, deg_32, extra_32 in [
            ("causal_doc_32k_d6", 6, {}),
            ("causal_doc_32k_d8", 8, {}),
            ("causal_doc_32k_qo", 1, {"MAGI_ATTENTION_QO_COMM": "1"}),
        ]:
            ov_32 = OverlapConfig(
                mode=AttnOverlapMode.STATIC,
                degree=deg_32,
                min_chunk_size=16,
                max_num_chunks=256,
            )
            a2av_32 = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_32k,
                k_global=k_32k,
                v_global=v_32k,
                do_global=do_32k,
                q_ranges=doc_r_32k,
                k_ranges=doc_r_32k,
                mask_types=causal_masks_32k,
                chunk_size=512,
                overlap_config=ov_32,
                extra_env=extra_32,
            )
            symm_32 = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_32k,
                k_global=k_32k,
                v_global=v_32k,
                do_global=do_32k,
                q_ranges=doc_r_32k,
                k_ranges=doc_r_32k,
                mask_types=causal_masks_32k,
                chunk_size=512,
                overlap_config=ov_32,
                extra_env=extra_32,
            )
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_{label_32k}",
                symm_res=symm_32,
                a2av_res=a2av_32,
            )
            symm_32_wd = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_32k,
                k_global=k_32k,
                v_global=v_32k,
                do_global=do_32k,
                q_ranges=doc_r_32k,
                k_ranges=doc_r_32k,
                mask_types=causal_masks_32k,
                chunk_size=512,
                overlap_config=ov_32,
                extra_env={
                    **extra_32,
                    "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000",
                },
            )
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_{label_32k}_watchdog",
                symm_res=symm_32_wd,
                a2av_res=a2av_32,
            )

    def _run_full_symm_sequence_suite(self) -> None:
        ws = self.world_size
        cls_name = self.__class__.__name__
        self._log(f"[RUNNING] {cls_name} full_symm_dist_attn_sequence_suite ws={ws}")
        self._check_runtime_keys_solver_and_negative_contracts()
        if ws == 1:
            self._check_ws1_fast_path_and_parity()
        else:
            self._check_overlap_degrees_and_tail_reduce()
            self._check_masks_qo_comm_no_overlap_and_head_flatten()
            self._check_no_grad_and_empty_route_presizing()
            self._check_fp64_exact_and_asymmetric_mla()
            self._check_window_growth_zero_sync_and_watchdog()
        self._check_deterministic_mode()
        self._log(f"[PASSED] {cls_name} full_symm_dist_attn_sequence_suite ws={ws}")


class TestGrpCollSymmSequenceWs1(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=1."""

    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs2(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=2."""

    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs3(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=3."""

    @property
    def world_size(self) -> int:
        return 3

    @skip_if_lt_x_gpu(3)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs4(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=4."""

    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs5(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=5."""

    @property
    def world_size(self) -> int:
        return 5

    @skip_if_lt_x_gpu(5)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs6(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=6."""

    @property
    def world_size(self) -> int:
        return 6

    @skip_if_lt_x_gpu(6)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs7(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=7."""

    @property
    def world_size(self) -> int:
        return 7

    @skip_if_lt_x_gpu(7)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs8(TestGrpCollSymmSequenceBase):
    """Symmetric distributed attention sequence suite at world_size=8."""

    @property
    def world_size(self) -> int:
        return 8

    @skip_if_lt_x_gpu(8)
    @skip_if_world_size_filtered
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


if __name__ == "__main__":
    run_tests()
