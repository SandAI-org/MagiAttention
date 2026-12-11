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
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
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
            for intra_grp in getattr(self, "_hier_intra_groups", []):
                grpcoll_buffer_mgr.release_group(intra_grp)
            grpcoll_buffer_mgr.release_group(self.process_group)
        dist_attn_runtime_dict_mgr.clear()
        super().destroy_pg()

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(msg, flush=True)

    @contextmanager
    def _track_direct_pool_reduces(self) -> Iterator[list[int]]:
        observed_bufs: list[int] = []
        orig_gr = SymmGrpCollBuffer.group_reduce

        def _spying_gr(buf_self: SymmGrpCollBuffer, *args: Any, **kwargs: Any) -> Any:
            inputs = kwargs["inputs"] if "inputs" in kwargs else args[0]
            outputs = kwargs.get("outputs", args[2] if len(args) > 2 else None)
            reduce_op = kwargs.get("reduce_op", args[3] if len(args) > 3 else "sum")
            acc_reduce = kwargs.get("acc_reduce", args[4] if len(args) > 4 else True)
            comm_dtype = kwargs.get("comm_dtype", args[5] if len(args) > 5 else None)
            deterministic = kwargs.get(
                "deterministic", args[10] if len(args) > 10 else False
            )
            if (
                buf_self.buf_idx in (1, 3)
                and reduce_op == "sum"
                and acc_reduce
                and not deterministic
                and outputs is not None
                and len(outputs) > 0
            ):
                pool = buf_self.ensure_direct_output_pool(1)
                base = pool.data_ptr()
                end = base + pool.numel()
                eff_c = inputs[0].dtype if comm_dtype is None else comm_dtype
                if eff_c == outputs[0].dtype:
                    in_pool = True
                    for g in outputs:
                        g_ptr = (
                            g.data_ptr()
                            if g.numel() > 0
                            else (
                                g.untyped_storage().data_ptr()
                                + g.storage_offset() * g.element_size()
                            )
                        )
                        if not (base <= g_ptr <= end):
                            in_pool = False
                            break
                    if in_pool:
                        observed_bufs.append(buf_self.buf_idx)
            return orig_gr(buf_self, *args, **kwargs)

        setattr(SymmGrpCollBuffer, "group_reduce", _spying_gr)
        try:
            yield observed_bufs
        finally:
            setattr(SymmGrpCollBuffer, "group_reduce", orig_gr)

    def _assert_all_symm_slots_idle(
        self, group: dist.ProcessGroup | None = None
    ) -> None:
        target_group = self.process_group if group is None else group
        for buf_name in (
            GrpCollBufferName.GroupCastDefault,
            GrpCollBufferName.GroupReduceDefault,
            GrpCollBufferName.GroupCastQO,
            GrpCollBufferName.GroupReduceQO,
        ):
            key = (target_group, NativeGrpCollImpl.SYMM, buf_name.value)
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
        uneven_shard: bool = False,
        cp_mesh: DeviceMesh | None = None,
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
                dispatch_config=DispatchConfig(
                    chunk_size=chunk_size, uneven_shard=uneven_shard
                ),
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
                cp_group_or_mesh=(
                    cp_mesh if cp_mesh is not None else self.process_group
                ),
                dist_attn_config=cfg,
                head_dim_v=d_v if d_v != d_qk else None,
            )
            mgr = dist_attn_runtime_dict_mgr.get(key)
            self.assertIsNotNone(mgr)
            assert mgr is not None
            runtime = mgr.dist_attn_runtime
            if cp_mesh is None:
                self.assertIs(runtime.cp_group_gc, self.process_group)
                self.assertIs(runtime.cp_group_gr, self.process_group)
            else:
                intra_grp = cp_mesh.get_group("intra")
                tracked = getattr(self, "_hier_intra_groups", [])
                if intra_grp not in tracked:
                    tracked.append(intra_grp)
                    self._hier_intra_groups = tracked
                if env_map.get("MAGI_ATTENTION_HIERARCHICAL_COMM") == "1":
                    self.assertTrue(runtime.is_hier_comm)
                    self.assertFalse(runtime.use_native_grpcoll)
                    self.assertFalse(runtime.use_symm_grpcoll)
                    if native_mode == "symm":
                        self.assertTrue(runtime.use_hier_symm_grpcoll)
                        self.assertGreater(runtime.fwd_sm_margin, 0)
                        self.assertGreater(runtime.bwd_sm_margin, 0)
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

            idle_group = (
                cp_mesh.get_group("intra")
                if cp_mesh is not None
                else self.process_group
            )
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
                    self._assert_all_symm_slots_idle(idle_group)
                if scalar_sum_backward:
                    local_out.sum().backward()
                else:
                    local_out.backward(ldo)
                if native_mode == "symm":
                    self._assert_all_symm_slots_idle(idle_group)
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
                "fuse_asymmetric_kv_on_head_dim": runtime.fuse_asymmetric_kv_on_head_dim,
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

        fp_atol = 1e-5 if dtype == torch.float32 else EPSILON
        checks: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float, float]
        ] = [
            ("o", symm_res["out"], out_lp, out_hp, fp_atol, o_rtol),
            ("dq", symm_res["dq"], q_lp.grad, q_hp.grad, fp_atol, dq_rtol),
            ("dk", symm_res["dk"], k_lp.grad, k_hp.grad, fp_atol, dk_rtol),
            ("dv", symm_res["dv"], v_lp.grad, v_hp.grad, fp_atol, dv_rtol),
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
        allow_neginf_lse: bool = False,
    ) -> None:
        tol_map = {
            "out": (2e-2, 0.05),
            "lse": (2e-2, 0.02),
            "dq": (3e-2, 0.08),
            "dk": (4e-2, 0.15),
            "dv": (3e-2, 0.06),
        }
        for field, (atol, rtol) in tol_map.items():
            if field == "lse" and allow_neginf_lse:
                symm_lse = symm_res[field]
                a2av_lse = a2av_res[field]
                self.assertTrue(
                    (torch.isfinite(symm_lse) | torch.isneginf(symm_lse)).all(),
                    msg=f"Expected finite or -inf lse for {case_name}",
                )
                self.assertTrue(
                    torch.equal(torch.isneginf(symm_lse), torch.isneginf(a2av_lse)),
                    msg=f"-inf lse mask mismatch for {case_name}",
                )
                finite_mask = torch.isfinite(symm_lse)
                if finite_mask.any():
                    assert_close(
                        symm_lse[finite_mask],
                        a2av_lse[finite_mask],
                        atol=atol,
                        rtol=rtol,
                        mismatch_threshold=0.02,
                        test_case=f"{case_name} symm_vs_a2av_only => lse",
                    )
                continue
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

    def _check_mla_asymmetric_symm_zero_copy(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence mla_asymmetric_zero_copy ws={ws}")
        sq_mla = 256 * ws
        nhq, nhk, d_qk, d_v = 8, 2, 192, 128
        ov3 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        qr_m = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        kr_m = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        masks_m = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        q_bf16, k_bf16, v_bf16, do_bf16 = self._make_inputs(
            total_seqlen=sq_mla,
            nhq=nhq,
            nhk=nhk,
            d_qk=d_qk,
            d_v=d_v,
            dtype=torch.bfloat16,
            seed_offset=210 + ws,
        )
        q_fp32, k_fp32, v_fp32, do_fp32 = self._make_inputs(
            total_seqlen=sq_mla,
            nhq=nhq,
            nhk=nhk,
            d_qk=d_qk,
            d_v=d_v,
            dtype=torch.float32,
            seed_offset=230 + ws,
        )

        # Wrap torch.cat to prove native symm MLA never fuses K/V or dK/dV along head_dim.
        head_dim_cat_calls: list[tuple[tuple[int, ...], ...]] = []
        orig_cat = torch.cat

        def _spying_cat(tensors: Any, dim: int = 0, *args: Any, **kwargs: Any) -> Any:
            t_list = list(tensors)
            if (
                len(t_list) == 2
                and all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in t_list)
                and (dim == -1 or dim == 2)
                and {int(t_list[0].size(-1)), int(t_list[1].size(-1))} == {d_qk, d_v}
            ):
                head_dim_cat_calls.append(tuple(tuple(t.shape) for t in t_list))
            return orig_cat(tensors, dim=dim, *args, **kwargs)

        def _assert_direct_pool_reduces(
            *,
            label: str,
            q_g: torch.Tensor,
            k_g: torch.Tensor,
            v_g: torch.Tensor,
            do_g: torch.Tensor,
            ov_cfg: OverlapConfig,
            extra_env: dict[str, str],
            expect_direct: bool,
            steady_second_run: bool,
        ) -> None:
            a2av_ref = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_g,
                k_global=k_g,
                v_global=v_g,
                do_global=do_g,
                q_ranges=qr_m,
                k_ranges=kr_m,
                mask_types=masks_m,
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            )

            torch.cat = _spying_cat  # type: ignore[assignment]
            try:
                with self._track_direct_pool_reduces() as observed_direct_bufs:
                    head_dim_cat_calls.clear()
                    symm_res = self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q_g,
                        k_global=k_g,
                        v_global=v_g,
                        do_global=do_g,
                        q_ranges=qr_m,
                        k_ranges=kr_m,
                        mask_types=masks_m,
                        chunk_size=32,
                        overlap_config=ov_cfg,
                        extra_env=extra_env,
                    )
                    self.assertEqual(
                        head_dim_cat_calls,
                        [],
                        msg=f"{label} called head_dim torch.cat",
                    )
                    rt = symm_res["mgr"].dist_attn_runtime
                    self.assertFalse(symm_res["fuse_asymmetric_kv_on_head_dim"])
                    self.assertIsNone(rt._asym_fused_local_dkv)
                    self._assert_all_symm_slots_idle()
                    if expect_direct:
                        self.assertIn(
                            1,
                            observed_direct_bufs,
                            msg=f"{label} missed direct pool on dkv",
                        )

                    if steady_second_run:
                        observed_direct_bufs.clear()
                        head_dim_cat_calls.clear()
                        symm_steady = self._run_dist_attn_step(
                            native_mode="symm",
                            q_global=q_g,
                            k_global=k_g,
                            v_global=v_g,
                            do_global=do_g,
                            q_ranges=qr_m,
                            k_ranges=kr_m,
                            mask_types=masks_m,
                            chunk_size=32,
                            overlap_config=ov_cfg,
                            extra_env=extra_env,
                            steady_no_sync_and_no_all_gather=True,
                        )
                        self.assertEqual(head_dim_cat_calls, [])
                        self._assert_all_symm_slots_idle()
                        if expect_direct:
                            self.assertIn(1, observed_direct_bufs)
                        symm_check = symm_steady
                    else:
                        symm_check = symm_res
            finally:
                torch.cat = orig_cat  # type: ignore[assignment]

            self._assert_matches_a2av_and_reference(
                case_name=label,
                symm_res=symm_check,
                a2av_res=a2av_ref,
                q_global=q_g,
                k_global=k_g,
                v_global=v_g,
                do_global=do_g,
                q_ranges=qr_m,
                k_ranges=kr_m,
                mask_types=masks_m,
            )

        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_bf16_default",
            q_g=q_bf16,
            k_g=k_bf16,
            v_g=v_bf16,
            do_g=do_bf16,
            ov_cfg=ov3,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            expect_direct=False,
            steady_second_run=True,
        )
        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_bf16_bwd_hp",
            q_g=q_bf16,
            k_g=k_bf16,
            v_g=v_bf16,
            do_g=do_bf16,
            ov_cfg=ov3,
            extra_env={
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            },
            expect_direct=False,
            steady_second_run=True,
        )
        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_bf16_qo_comm",
            q_g=q_bf16,
            k_g=k_bf16,
            v_g=v_bf16,
            do_g=do_bf16,
            ov_cfg=OverlapConfig(degree=1),
            extra_env={
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_QO_COMM": "1",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            },
            expect_direct=False,
            steady_second_run=True,
        )
        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_bf16_tail_hp",
            q_g=q_bf16,
            k_g=k_bf16,
            v_g=v_bf16,
            do_g=do_bf16,
            ov_cfg=ov3,
            extra_env={
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            },
            expect_direct=False,
            steady_second_run=True,
        )
        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_fp32_direct",
            q_g=q_fp32,
            k_g=k_fp32,
            v_g=v_fp32,
            do_g=do_fp32,
            ov_cfg=ov3,
            extra_env={
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            },
            expect_direct=True,
            steady_second_run=True,
        )
        _assert_direct_pool_reduces(
            label=f"ws{ws}_mla_sdpa_bf16_no_overlap",
            q_g=q_bf16,
            k_g=k_bf16,
            v_g=v_bf16,
            do_g=do_bf16,
            ov_cfg=OverlapConfig(degree=0),
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            expect_direct=False,
            steady_second_run=False,
        )

    def _check_multilayer_autograd_isolation_and_direct_symm_out(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence multilayer_autograd_isolation ws={ws}"
        )
        ov3 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=64,
        )

        # Uneven shard total_seqlen where chunks do not divide evenly across ranks.
        sq_uneven = 256 * ws + 32
        qr_u = AttnRanges.from_ranges(
            [[0, sq_uneven // 2], [sq_uneven // 2, sq_uneven]]
        )
        kr_u = AttnRanges.from_ranges(
            [[0, sq_uneven // 2], [sq_uneven // 2, sq_uneven]]
        )
        masks_u = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        cases: list[tuple[str, torch.dtype, OverlapConfig, dict[str, str], bool]] = [
            (
                f"ws{ws}_ffa_bf16_bwd_hp_uneven",
                torch.bfloat16,
                ov3,
                {"MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1"},
                False,
            ),
            (
                f"ws{ws}_sdpa_fp32_qo_uneven",
                torch.float32,
                OverlapConfig(degree=1),
                {
                    "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                    "MAGI_ATTENTION_QO_COMM": "1",
                    "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                },
                True,
            ),
        ]

        for label, dtype, ov_cfg, extra_env, check_qo in cases:
            q1, k1, v1, do1 = self._make_inputs(
                total_seqlen=sq_uneven,
                nhq=8,
                nhk=2,
                d_qk=128,
                d_v=128,
                dtype=dtype,
                seed_offset=310 + ws,
            )
            q2, k2, v2, do2 = self._make_inputs(
                total_seqlen=sq_uneven,
                nhq=8,
                nhk=2,
                d_qk=128,
                d_v=128,
                dtype=dtype,
                seed_offset=340 + ws,
            )

            a2av_1 = self._run_dist_attn_step(
                native_mode="0",
                q_global=q1,
                k_global=k1,
                v_global=v1,
                do_global=do1,
                q_ranges=qr_u,
                k_ranges=kr_u,
                mask_types=masks_u,
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env=extra_env,
                uneven_shard=True,
            )
            a2av_2 = self._run_dist_attn_step(
                native_mode="0",
                q_global=q2,
                k_global=k2,
                v_global=v2,
                do_global=do2,
                q_ranges=qr_u,
                k_ranges=kr_u,
                mask_types=masks_u,
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env=extra_env,
                uneven_shard=True,
            )

            # Warm up runtime & direct_out_windows_ first so the two-layer sequence runs steady-state.
            self._run_dist_attn_step(
                native_mode="symm",
                q_global=q1,
                k_global=k1,
                v_global=v1,
                do_global=do1,
                q_ranges=qr_u,
                k_ranges=kr_u,
                mask_types=masks_u,
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env=extra_env,
                uneven_shard=True,
            )

            env_map = {"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **extra_env}

            with switch_env(env_map):
                cfg = DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=32, uneven_shard=True),
                    overlap_config=ov_cfg,
                    grpcoll_config=GrpCollConfig(),
                )
                key = magi_attn_flex_key(
                    q_ranges=qr_u,
                    k_ranges=kr_u,
                    attn_mask_type=masks_u,
                    total_seqlen_q=sq_uneven,
                    total_seqlen_k=sq_uneven,
                    num_heads_q=8,
                    num_heads_kv=2,
                    head_dim=128,
                    pad_size=0,
                    cp_group_or_mesh=self.process_group,
                    dist_attn_config=cfg,
                )

                q1_in = q1.detach().clone().requires_grad_(True)
                k1_in = k1.detach().clone().requires_grad_(True)
                v1_in = v1.detach().clone().requires_grad_(True)
                q2_in = q2.detach().clone().requires_grad_(True)
                k2_in = k2.detach().clone().requires_grad_(True)
                v2_in = v2.detach().clone().requires_grad_(True)

                lq1, lk1, lv1, ldo1 = (
                    dispatch(q1_in, key),
                    dispatch(k1_in, key),
                    dispatch(v1_in, key),
                    dispatch(do1, key),
                )
                lq2, lk2, lv2, ldo2 = (
                    dispatch(q2_in, key),
                    dispatch(k2_in, key),
                    dispatch(v2_in, key),
                    dispatch(do2, key),
                )

                all_gather_calls = 0
                orig_all_gather = dist.all_gather_object

                def _counting_ag(*args: Any, **kwargs: Any) -> Any:
                    nonlocal all_gather_calls
                    all_gather_calls += 1
                    return orig_all_gather(*args, **kwargs)

                torch.cuda.synchronize()
                dist.all_gather_object = _counting_ag  # type: ignore[assignment]
                torch.cuda.set_sync_debug_mode("error")
                try:
                    with self._track_direct_pool_reduces() as observed_direct_bufs:
                        # Interleaved 2-layer forward then reverse backward on shared SymmContext.
                        out1, _ = calc_attn(lq1, lk1, lv1, key)
                        out2, _ = calc_attn(lq2, lk2, lv2, key)
                        self._assert_all_symm_slots_idle()

                        out2.backward(ldo2)
                        self._assert_all_symm_slots_idle()
                        assert (
                            q2_in.grad is not None
                            and k2_in.grad is not None
                            and v2_in.grad is not None
                        )
                        dq2_snap = q2_in.grad.detach().clone()
                        dk2_snap = k2_in.grad.detach().clone()
                        dv2_snap = v2_in.grad.detach().clone()

                        out1.backward(ldo1)
                        self._assert_all_symm_slots_idle()
                finally:
                    torch.cuda.set_sync_debug_mode(0)
                    dist.all_gather_object = orig_all_gather  # type: ignore[assignment]

                self.assertEqual(
                    all_gather_calls, 0, msg=f"{label} called all_gather_object"
                )
                self.assertIn(
                    1,
                    observed_direct_bufs,
                    msg=f"{label} did not trigger direct symm dkv",
                )
                if check_qo:
                    self.assertIn(
                        3,
                        observed_direct_bufs,
                        msg=f"{label} did not trigger direct symm dq",
                    )

                # Layer 2 grads must remain bitwise identical after Layer 1 backward runs.
                self.assertTrue(
                    torch.equal(q2_in.grad, dq2_snap), msg=f"{label} q2.grad mutated"
                )
                self.assertTrue(
                    torch.equal(k2_in.grad, dk2_snap), msg=f"{label} k2.grad mutated"
                )
                self.assertTrue(
                    torch.equal(v2_in.grad, dv2_snap), msg=f"{label} v2.grad mutated"
                )

                for g_t, a2_t, g_name in (
                    (q1_in.grad, a2av_1["dq"], "dq1"),
                    (k1_in.grad, a2av_1["dk"], "dk1"),
                    (v1_in.grad, a2av_1["dv"], "dv1"),
                    (q2_in.grad, a2av_2["dq"], "dq2"),
                    (k2_in.grad, a2av_2["dk"], "dk2"),
                    (v2_in.grad, a2av_2["dv"], "dv2"),
                ):
                    assert g_t is not None
                    assert_close(
                        g_t,
                        a2_t,
                        atol=2e-2 if dtype == torch.bfloat16 else 1e-4,
                        rtol=0.05 if dtype == torch.bfloat16 else 1e-3,
                        mismatch_threshold=0.02 if dtype == torch.bfloat16 else 0.0,
                        test_case=f"{label} => {g_name}",
                    )

        # Also verify uneven_shard where at least one rank owns 0 local tokens (total_seqlen < ws * chunk_size).
        sq_zero = 32 * (ws - 1)
        q_z, k_z, v_z, do_z = self._make_inputs(
            total_seqlen=sq_zero,
            nhq=8,
            nhk=2,
            d_qk=128,
            d_v=128,
            dtype=torch.float32,
            seed_offset=380 + ws,
        )
        qr_z = AttnRanges.from_ranges([[0, sq_zero]])
        kr_z = AttnRanges.from_ranges([[0, sq_zero]])
        zero_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
        }
        a2av_z = self._run_dist_attn_step(
            native_mode="0",
            q_global=q_z,
            k_global=k_z,
            v_global=v_z,
            do_global=do_z,
            q_ranges=qr_z,
            k_ranges=kr_z,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=OverlapConfig(degree=1),
            extra_env=zero_env,
            uneven_shard=True,
        )
        self._run_dist_attn_step(
            native_mode="symm",
            q_global=q_z,
            k_global=k_z,
            v_global=v_z,
            do_global=do_z,
            q_ranges=qr_z,
            k_ranges=kr_z,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=OverlapConfig(degree=1),
            extra_env=zero_env,
            uneven_shard=True,
        )
        symm_z = self._run_dist_attn_step(
            native_mode="symm",
            q_global=q_z,
            k_global=k_z,
            v_global=v_z,
            do_global=do_z,
            q_ranges=qr_z,
            k_ranges=kr_z,
            mask_types=[AttnMaskType.FULL],
            chunk_size=32,
            overlap_config=OverlapConfig(degree=1),
            extra_env=zero_env,
            uneven_shard=True,
            steady_no_sync_and_no_all_gather=True,
        )
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_uneven_zero_token_rank_sdpa_fp32",
            symm_res=symm_z,
            a2av_res=a2av_z,
            q_global=q_z,
            k_global=k_z,
            v_global=v_z,
            do_global=do_z,
            q_ranges=qr_z,
            k_ranges=kr_z,
            mask_types=[AttnMaskType.FULL],
        )

    def _check_astra_phase1_3_regressions(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence astra_regressions ws={ws}")

        # 1. Fix A1.7: Non-contiguous sliced MLA (K, V) views passed into calc_attn + backward.
        sq_mla = 256 * ws
        nhq_mla, nhk_mla, d_qk_mla, d_v_mla = 8, 2, 192, 128
        ov_mla = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=3,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        qr_mla = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        kr_mla = AttnRanges.from_ranges([[0, sq_mla // 2], [sq_mla // 2, sq_mla]])
        masks_mla = [AttnMaskType.CAUSAL, AttnMaskType.FULL]
        q_s, k_s, v_s, do_s = self._make_inputs(
            total_seqlen=sq_mla,
            nhq=nhq_mla,
            nhk=nhk_mla,
            d_qk=d_qk_mla,
            d_v=d_v_mla,
            dtype=torch.bfloat16,
            seed_offset=410 + ws,
        )
        a2av_sliced = self._run_dist_attn_step(
            native_mode="0",
            q_global=q_s,
            k_global=k_s,
            v_global=v_s,
            do_global=do_s,
            q_ranges=qr_mla,
            k_ranges=kr_mla,
            mask_types=masks_mla,
            chunk_size=32,
            overlap_config=ov_mla,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            }
        ):
            cfg_mla = DistAttnConfig(
                dispatch_config=DispatchConfig(chunk_size=32),
                overlap_config=ov_mla,
                grpcoll_config=GrpCollConfig(),
            )
            key_mla = magi_attn_flex_key(
                q_ranges=qr_mla,
                k_ranges=kr_mla,
                attn_mask_type=masks_mla,
                total_seqlen_q=sq_mla,
                total_seqlen_k=sq_mla,
                num_heads_q=nhq_mla,
                num_heads_kv=nhk_mla,
                head_dim=d_qk_mla,
                pad_size=0,
                cp_group_or_mesh=self.process_group,
                dist_attn_config=cfg_mla,
                head_dim_v=d_v_mla,
            )
            q_sl_in = q_s.detach().clone().requires_grad_(True)
            kv_proj_global = (
                torch.cat([k_s, v_s], dim=-1).detach().clone().requires_grad_(True)
            )
            lq_sl = dispatch(q_sl_in, key_mla)
            lkv_proj = dispatch(kv_proj_global, key_mla)
            lk_view, lv_view = lkv_proj.split([d_qk_mla, d_v_mla], dim=-1)
            self.assertFalse(lk_view.is_contiguous())
            self.assertFalse(lv_view.is_contiguous())
            ldo_sl = dispatch(do_s, key_mla)
            out_sl, meta_sl = calc_attn(lq_sl, lk_view, lv_view, key_mla)
            out_sl.backward(ldo_sl)
            self._assert_all_symm_slots_idle()
            assert meta_sl.lse is not None
            assert q_sl_in.grad is not None and kv_proj_global.grad is not None
            dk_sl, dv_sl = kv_proj_global.grad.split([d_qk_mla, d_v_mla], dim=-1)
            symm_sliced = {
                "out": undispatch(out_sl.detach(), key_mla),
                "lse": undispatch(meta_sl.lse.detach(), key_mla),
                "max_logits": None,
                "dq": q_sl_in.grad.detach().clone(),
                "dk": dk_sl.detach().clone(),
                "dv": dv_sl.detach().clone(),
                "dsink": None,
            }
        self._assert_matches_a2av_and_reference(
            case_name=f"ws{ws}_mla_sliced_noncontiguous_kv",
            symm_res=symm_sliced,
            a2av_res=a2av_sliced,
            q_global=q_s,
            k_global=k_s,
            v_global=v_s,
            do_global=do_s,
            q_ranges=qr_mla,
            k_ranges=kr_mla,
            mask_types=masks_mla,
        )

        # 2. Fix A1.8: Non-16B-per-group asymmetric MLA widths whose sum is 16B-aligned
        # (fp32, nhq=1, nhk=1, d_qk=14, d_v=2 for full SDPA end-to-end where d_v is a
        # power of 2 for correct_attn_out_lse, plus fp32 d_qk=17, d_v=23 on plan
        # compilation, presizing, and KV group_cast).
        sq_odd = 128 * ws
        qr_odd = AttnRanges.from_ranges([[0, sq_odd // 2], [sq_odd // 2, sq_odd]])
        kr_odd = AttnRanges.from_ranges([[0, sq_odd // 2], [sq_odd // 2, sq_odd]])
        masks_odd = [AttnMaskType.CAUSAL, AttnMaskType.FULL]
        q_odd, k_odd, v_odd, do_odd = self._make_inputs(
            total_seqlen=sq_odd,
            nhq=1,
            nhk=1,
            d_qk=14,
            d_v=2,
            dtype=torch.float32,
            seed_offset=430 + ws,
        )
        ov_odd = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=2,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        for hide_tail in ("0", "1"):
            odd_env = {
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail,
            }
            a2av_odd = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_odd,
                k_global=k_odd,
                v_global=v_odd,
                do_global=do_odd,
                q_ranges=qr_odd,
                k_ranges=kr_odd,
                mask_types=masks_odd,
                chunk_size=32,
                overlap_config=ov_odd,
                extra_env=odd_env,
            )
            self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_odd,
                k_global=k_odd,
                v_global=v_odd,
                do_global=do_odd,
                q_ranges=qr_odd,
                k_ranges=kr_odd,
                mask_types=masks_odd,
                chunk_size=32,
                overlap_config=ov_odd,
                extra_env=odd_env,
            )
            symm_odd = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_odd,
                k_global=k_odd,
                v_global=v_odd,
                do_global=do_odd,
                q_ranges=qr_odd,
                k_ranges=kr_odd,
                mask_types=masks_odd,
                chunk_size=32,
                overlap_config=ov_odd,
                extra_env=odd_env,
                steady_no_sync_and_no_all_gather=True,
            )
            odd_rt = symm_odd["mgr"].dist_attn_runtime
            self.assertFalse(odd_rt._use_multigroup_asymmetric_kv(torch.float32))
            self.assertTrue(
                odd_rt._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )
            self._assert_matches_a2av_and_reference(
                case_name=f"ws{ws}_odd_mla_14_2_fp32_sdpa_tail{hide_tail}",
                symm_res=symm_odd,
                a2av_res=a2av_odd,
                q_global=q_odd,
                k_global=k_odd,
                v_global=v_odd,
                do_global=do_odd,
                q_ranges=qr_odd,
                k_ranges=kr_odd,
                mask_types=masks_odd,
            )

        q_17_23, k_17_23, v_17_23, _ = self._make_inputs(
            total_seqlen=sq_odd,
            nhq=1,
            nhk=1,
            d_qk=17,
            d_v=23,
            dtype=torch.float32,
            seed_offset=440 + ws,
        )
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            }
        ):
            cfg_17_23 = DistAttnConfig(
                dispatch_config=DispatchConfig(chunk_size=32),
                overlap_config=ov_odd,
                grpcoll_config=GrpCollConfig(),
            )
            key_17_23 = magi_attn_flex_key(
                q_ranges=qr_odd,
                k_ranges=kr_odd,
                attn_mask_type=masks_odd,
                total_seqlen_q=sq_odd,
                total_seqlen_k=sq_odd,
                num_heads_q=1,
                num_heads_kv=1,
                head_dim=17,
                pad_size=0,
                cp_group_or_mesh=self.process_group,
                dist_attn_config=cfg_17_23,
                head_dim_v=23,
            )
            mgr_17_23 = dist_attn_runtime_dict_mgr.get(key_17_23)
            self.assertIsNotNone(mgr_17_23)
            assert mgr_17_23 is not None
            rt_17_23 = mgr_17_23.dist_attn_runtime
            self.assertFalse(rt_17_23._use_multigroup_asymmetric_kv(torch.float32))
            self.assertTrue(
                rt_17_23._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )
            lq_17_23 = dispatch(q_17_23, key_17_23)
            lk_17_23 = dispatch(k_17_23, key_17_23)
            lv_17_23 = dispatch(v_17_23, key_17_23)
            rt_17_23.ensure_symm_window_capacity(
                local_q=lq_17_23,
                local_k=lk_17_23,
                local_v=lv_17_23,
                global_sink=None,
                need_bwd=True,
            )
            kv_work_17_23, kv_buf_17_23 = rt_17_23._fetch_remote_kv(
                local_kv=(lk_17_23, lv_17_23),
                overlap_stage=0,
                buffer_name=GrpCollBufferName.GroupCastDefault,
                zero_copy=False,
            )
            rem_k_17_23, rem_v_17_23 = kv_work_17_23.wait_post_process(kv_buf_17_23)
            self.assertEqual(rem_k_17_23.shape[-1], 17)
            self.assertEqual(rem_v_17_23.shape[-1], 23)
            self._assert_all_symm_slots_idle()

        # 3. Fix A1.3: Cross-stream sequential backwards on two distinct non-default
        # CUDA streams sharing the same ProcessGroup and direct symmetric gradient pool.
        sq_cs = 256 * ws
        qr_cs = AttnRanges.from_ranges([[0, sq_cs // 2], [sq_cs // 2, sq_cs]])
        kr_cs = AttnRanges.from_ranges([[0, sq_cs // 2], [sq_cs // 2, sq_cs]])
        masks_cs = [AttnMaskType.CAUSAL, AttnMaskType.FULL]
        for qo_flag in ("0", "1"):
            cs_env = {
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                "MAGI_ATTENTION_QO_COMM": qo_flag,
            }
            ov_cs = OverlapConfig(
                mode=AttnOverlapMode.STATIC,
                degree=1 if qo_flag == "1" else 2,
                min_chunk_size=16,
                max_num_chunks=64,
            )
            qa, ka, va, doa = self._make_inputs(
                total_seqlen=sq_cs,
                nhq=8,
                nhk=2,
                d_qk=128,
                d_v=128,
                dtype=torch.bfloat16,
                seed_offset=450 + ws,
            )
            qb, kb, vb, dob = self._make_inputs(
                total_seqlen=sq_cs,
                nhq=8,
                nhk=2,
                d_qk=128,
                d_v=128,
                dtype=torch.bfloat16,
                seed_offset=470 + ws,
            )
            a2av_a = self._run_dist_attn_step(
                native_mode="0",
                q_global=qa,
                k_global=ka,
                v_global=va,
                do_global=doa,
                q_ranges=qr_cs,
                k_ranges=kr_cs,
                mask_types=masks_cs,
                chunk_size=32,
                overlap_config=ov_cs,
                extra_env=cs_env,
            )
            a2av_b = self._run_dist_attn_step(
                native_mode="0",
                q_global=qb,
                k_global=kb,
                v_global=vb,
                do_global=dob,
                q_ranges=qr_cs,
                k_ranges=kr_cs,
                mask_types=masks_cs,
                chunk_size=32,
                overlap_config=ov_cs,
                extra_env=cs_env,
            )
            self._run_dist_attn_step(
                native_mode="symm",
                q_global=qa,
                k_global=ka,
                v_global=va,
                do_global=doa,
                q_ranges=qr_cs,
                k_ranges=kr_cs,
                mask_types=masks_cs,
                chunk_size=32,
                overlap_config=ov_cs,
                extra_env=cs_env,
            )

            s1 = torch.cuda.Stream(device=self.device)
            s2 = torch.cuda.Stream(device=self.device)
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **cs_env}):
                cfg_cs = DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=32),
                    overlap_config=ov_cs,
                    grpcoll_config=GrpCollConfig(),
                )
                key_cs = magi_attn_flex_key(
                    q_ranges=qr_cs,
                    k_ranges=kr_cs,
                    attn_mask_type=masks_cs,
                    total_seqlen_q=sq_cs,
                    total_seqlen_k=sq_cs,
                    num_heads_q=8,
                    num_heads_kv=2,
                    head_dim=128,
                    pad_size=0,
                    cp_group_or_mesh=self.process_group,
                    dist_attn_config=cfg_cs,
                )
                qa_in = qa.detach().clone().requires_grad_(True)
                ka_in = ka.detach().clone().requires_grad_(True)
                va_in = va.detach().clone().requires_grad_(True)
                qb_in = qb.detach().clone().requires_grad_(True)
                kb_in = kb.detach().clone().requires_grad_(True)
                vb_in = vb.detach().clone().requires_grad_(True)

                lqa, lka, lva, ldoa = (
                    dispatch(qa_in, key_cs),
                    dispatch(ka_in, key_cs),
                    dispatch(va_in, key_cs),
                    dispatch(doa, key_cs),
                )
                lqb, lkb, lvb, ldob = (
                    dispatch(qb_in, key_cs),
                    dispatch(kb_in, key_cs),
                    dispatch(vb_in, key_cs),
                    dispatch(dob, key_cs),
                )
                s1.wait_stream(torch.cuda.current_stream(self.device))
                s2.wait_stream(torch.cuda.current_stream(self.device))
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    with self._track_direct_pool_reduces() as observed_direct:
                        with torch.cuda.stream(s1):
                            out_a, _ = calc_attn(lqa, lka, lva, key_cs)
                        with torch.cuda.stream(s2):
                            out_b, _ = calc_attn(lqb, lkb, lvb, key_cs)
                        # Sequential backwards across distinct streams with no barrier between them.
                        with torch.cuda.stream(s1):
                            out_a.backward(ldoa)
                        with torch.cuda.stream(s2):
                            out_b.backward(ldob)
                finally:
                    torch.cuda.set_sync_debug_mode(0)
                torch.cuda.current_stream(self.device).wait_stream(s1)
                torch.cuda.current_stream(self.device).wait_stream(s2)
                torch.cuda.synchronize()
                self._assert_all_symm_slots_idle()
                self.assertIn(1, observed_direct)
                if qo_flag == "1":
                    self.assertIn(3, observed_direct)

                for g_t, a2_t, g_name in (
                    (qa_in.grad, a2av_a["dq"], "dqa"),
                    (ka_in.grad, a2av_a["dk"], "dka"),
                    (va_in.grad, a2av_a["dv"], "dva"),
                    (qb_in.grad, a2av_b["dq"], "dqb"),
                    (kb_in.grad, a2av_b["dk"], "dkb"),
                    (vb_in.grad, a2av_b["dv"], "dvb"),
                ):
                    assert g_t is not None
                    assert_close(
                        g_t,
                        a2_t,
                        atol=2e-2,
                        rtol=0.05,
                        mismatch_threshold=0.02,
                        test_case=f"ws{ws}_cross_stream_qo{qo_flag} => {g_name}",
                    )

        # 4. Fix A1.1: SDPA_OL with bf16 + bwd_hp_reduce=1 + save_tail_stage=1 where at least
        # one rank skips a remote stage while another rank computes it (>= 8 MiB payload).
        sq_skip = 512 * ws
        qr_skip = AttnRanges.from_ranges(
            [[0, 512], *[[512 * r, 512 * (r + 1)] for r in range(1, ws)]]
        )
        kr_skip = AttnRanges.from_ranges(
            [[512, 1024], *[[512 * r, 512 * (r + 1)] for r in range(1, ws)]]
        )
        masks_skip = [AttnMaskType.FULL] * ws
        q_sk, k_sk, v_sk, do_sk = self._make_inputs(
            total_seqlen=sq_skip,
            nhq=64,
            nhk=64,
            d_qk=128,
            d_v=128,
            dtype=torch.bfloat16,
            seed_offset=490 + ws,
        )
        skip_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
            "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
        }
        a2av_skip_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
            "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
        }
        ov_skip = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=1,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        a2av_skip = self._run_dist_attn_step(
            native_mode="0",
            q_global=q_sk,
            k_global=k_sk,
            v_global=v_sk,
            do_global=do_sk,
            q_ranges=qr_skip,
            k_ranges=kr_skip,
            mask_types=masks_skip,
            chunk_size=512,
            overlap_config=ov_skip,
            extra_env=a2av_skip_env,
        )
        with self._track_direct_pool_reduces() as observed_skip_direct:
            symm_skip = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_sk,
                k_global=k_sk,
                v_global=v_sk,
                do_global=do_sk,
                q_ranges=qr_skip,
                k_ranges=kr_skip,
                mask_types=masks_skip,
                chunk_size=512,
                overlap_config=ov_skip,
                extra_env=skip_env,
            )
        self.assertEqual(observed_skip_direct, [])
        self.assertTrue(symm_skip["save_tail_stage"])
        local_skips = [
            arg.can_skip(is_bwd=True)
            for arg in symm_skip[
                "mgr"
            ].dist_attn_runtime.calc_meta.remote_attn_args_list
        ]
        all_rank_skips: list[Any] = [None] * ws
        dist.all_gather_object(all_rank_skips, local_skips, group=self.process_group)
        self.assertTrue(
            any(
                len({bool(rank_skips[st]) for rank_skips in all_rank_skips}) == 2
                for st in range(len(local_skips))
            ),
            msg=f"Expected cross-rank bwd skip divergence across stages, got {all_rank_skips}",
        )
        self._assert_matches_a2av_only(
            case_name=f"ws{ws}_sdpa_ol_bf16_tail_hp_asym_skip",
            symm_res=symm_skip,
            a2av_res=a2av_skip,
        )

    def _check_hier_symm_dist_attn_sequence(self) -> None:
        ws = self.world_size
        mesh_shapes = {
            2: [(1, 2)],
            4: [(2, 2)],
            6: [(3, 2)],
            8: [(2, 4), (4, 2)],
        }[ws]
        self._log(
            f"[RUNNING] symm_dist_attn_sequence hier_symm ws={ws} meshes={mesh_shapes}"
        )

        # Free non-hier SymmContext before testing 2D intra-node meshes.
        dist_attn_runtime_dict_mgr.clear()
        grpcoll_buffer_mgr.release_group(self.process_group)

        ov_d2 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=2,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        ov_d1 = OverlapConfig(
            mode=AttnOverlapMode.STATIC,
            degree=1,
            min_chunk_size=16,
            max_num_chunks=64,
        )
        ov_no = OverlapConfig(degree=0)

        for inter_sz, intra_sz in mesh_shapes:
            cp_mesh = init_device_mesh(
                device_type="cuda",
                mesh_shape=(inter_sz, intra_sz),
                mesh_dim_names=("inter", "intra"),
            )
            intra_grp = cp_mesh.get_group("intra")
            tag = f"ws{ws}_mesh{inter_sz}x{intra_sz}"
            try:
                # 1) Warmup + steady-state zero-sync/zero-all_gather with bwd_hp_reduce=1 & 0
                sq = 256 * ws
                q, k, v, do = self._make_inputs(
                    total_seqlen=sq,
                    nhq=8,
                    nhk=2,
                    d_qk=128,
                    d_v=128,
                    seed_offset=600 + ws * 10 + inter_sz,
                )
                qr = AttnRanges.from_ranges([[0, sq]])
                kr = AttnRanges.from_ranges([[0, sq]])
                masks = [AttnMaskType.CAUSAL]

                for hp_flag in ("1", "0"):
                    hier_env = {
                        "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                        "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": hp_flag,
                        "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "0",
                    }
                    a2av_hier = self._run_dist_attn_step(
                        native_mode="0",
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=qr,
                        k_ranges=kr,
                        mask_types=masks,
                        chunk_size=64,
                        overlap_config=ov_d2,
                        extra_env=hier_env,
                        cp_mesh=cp_mesh,
                    )
                    # Warmup step initializes SymmContext & window capacity on intra_group.
                    self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=qr,
                        k_ranges=kr,
                        mask_types=masks,
                        chunk_size=64,
                        overlap_config=ov_d2,
                        extra_env=hier_env,
                        cp_mesh=cp_mesh,
                    )
                    # Steady-state step must issue 0 all_gather_object calls and 0 device syncs.
                    symm_hier = self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=qr,
                        k_ranges=kr,
                        mask_types=masks,
                        chunk_size=64,
                        overlap_config=ov_d2,
                        extra_env=hier_env,
                        steady_no_sync_and_no_all_gather=True,
                        cp_mesh=cp_mesh,
                    )
                    self._assert_matches_a2av_and_reference(
                        case_name=f"{tag}_hp{hp_flag}",
                        symm_res=symm_hier,
                        a2av_res=a2av_hier,
                        q_global=q,
                        k_global=k,
                        v_global=v,
                        do_global=do,
                        q_ranges=qr,
                        k_ranges=kr,
                        mask_types=masks,
                    )

                # 2) save_tail_stage + bwd_hp_reduce=1
                tail_env = {
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                    "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                    "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
                }
                a2av_tail = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=tail_env,
                    cp_mesh=cp_mesh,
                )
                symm_tail = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=tail_env,
                    cp_mesh=cp_mesh,
                )
                self.assertTrue(symm_tail["save_tail_stage"])
                self._assert_matches_a2av_and_reference(
                    case_name=f"{tag}_tail_reduce",
                    symm_res=symm_tail,
                    a2av_res=a2av_tail,
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                )

                # 3) uneven_shard=True
                sq_un = 256 * ws + 37
                qu, ku, vu, dou = self._make_inputs(
                    total_seqlen=sq_un,
                    nhq=8,
                    nhk=2,
                    d_qk=128,
                    d_v=128,
                    seed_offset=640 + ws * 10 + inter_sz,
                )
                qru = AttnRanges.from_ranges([[0, sq_un]])
                kru = AttnRanges.from_ranges([[0, sq_un]])
                un_env = {
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                    "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                }
                a2av_un = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=qu,
                    k_global=ku,
                    v_global=vu,
                    do_global=dou,
                    q_ranges=qru,
                    k_ranges=kru,
                    mask_types=[AttnMaskType.FULL],
                    chunk_size=64,
                    overlap_config=ov_d1,
                    extra_env=un_env,
                    uneven_shard=True,
                    cp_mesh=cp_mesh,
                )
                symm_un = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=qu,
                    k_global=ku,
                    v_global=vu,
                    do_global=dou,
                    q_ranges=qru,
                    k_ranges=kru,
                    mask_types=[AttnMaskType.FULL],
                    chunk_size=64,
                    overlap_config=ov_d1,
                    extra_env=un_env,
                    uneven_shard=True,
                    cp_mesh=cp_mesh,
                )
                self._assert_matches_a2av_and_reference(
                    case_name=f"{tag}_uneven_shard",
                    symm_res=symm_un,
                    a2av_res=a2av_un,
                    q_global=qu,
                    k_global=ku,
                    v_global=vu,
                    do_global=dou,
                    q_ranges=qru,
                    k_ranges=kru,
                    mask_types=[AttnMaskType.FULL],
                )

                # 4) MLA asymmetric K/V (d_qk=192, d_v=128)
                qm, km, vm, dom = self._make_inputs(
                    total_seqlen=sq,
                    nhq=8,
                    nhk=2,
                    d_qk=192,
                    d_v=128,
                    seed_offset=680 + ws * 10 + inter_sz,
                )
                mla_env = {
                    "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                    "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                }
                a2av_mla = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=qm,
                    k_global=km,
                    v_global=vm,
                    do_global=dom,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=mla_env,
                    cp_mesh=cp_mesh,
                )
                symm_mla = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=qm,
                    k_global=km,
                    v_global=vm,
                    do_global=dom,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=mla_env,
                    cp_mesh=cp_mesh,
                )
                self.assertTrue(symm_mla["fuse_asymmetric_kv_on_head_dim"])
                self._assert_matches_a2av_only(
                    case_name=f"{tag}_mla_asym",
                    symm_res=symm_mla,
                    a2av_res=a2av_mla,
                )

                # 5) no_overlap + deterministic_mode=1 repeatability
                det_env = {
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                    "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                    "MAGI_ATTENTION_DETERMINISTIC_MODE": "1",
                }
                a2av_det = self._run_dist_attn_step(
                    native_mode="0",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_no,
                    extra_env=det_env,
                    cp_mesh=cp_mesh,
                )
                symm_det1 = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=det_env,
                    cp_mesh=cp_mesh,
                )
                symm_det2 = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_d2,
                    extra_env=det_env,
                    cp_mesh=cp_mesh,
                )
                for field_name in ("out", "lse", "dq", "dk", "dv"):
                    self.assertTrue(
                        torch.equal(symm_det1[field_name], symm_det2[field_name]),
                        msg=f"{tag} deterministic mismatch on {field_name}",
                    )
                symm_no = self._run_dist_attn_step(
                    native_mode="symm",
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                    chunk_size=64,
                    overlap_config=ov_no,
                    extra_env=det_env,
                    cp_mesh=cp_mesh,
                )
                self._assert_matches_a2av_and_reference(
                    case_name=f"{tag}_no_overlap_det",
                    symm_res=symm_no,
                    a2av_res=a2av_det,
                    q_global=q,
                    k_global=k,
                    v_global=v,
                    do_global=do,
                    q_ranges=qr,
                    k_ranges=kr,
                    mask_types=masks,
                )

                # 6) Fix A2.1 (hier + symm): no_overlap SDPA_OL bf16 bwd_hp_reduce=1 with
                # cross-rank merged_attn_arg.can_skip(is_bwd=True) divergence.
                if ws >= 4:
                    sq_nsk = 512 * ws
                    qr_nsk = AttnRanges.from_ranges([[0, 512]])
                    kr_nsk = AttnRanges.from_ranges([[512, 1024]])
                    masks_nsk = [AttnMaskType.FULL]
                    q_nsk, k_nsk, v_nsk, do_nsk = self._make_inputs(
                        total_seqlen=sq_nsk,
                        nhq=16,
                        nhk=16,
                        d_qk=128,
                        d_v=128,
                        dtype=torch.bfloat16,
                        seed_offset=720 + ws * 10 + inter_sz,
                    )
                    hier_a2av_nsk_env = {
                        "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
                        "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                        "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                        "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
                    }
                    hier_symm_nsk_env = {
                        "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
                        "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
                        "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                        "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
                    }
                    a2av_nsk_h = self._run_dist_attn_step(
                        native_mode="0",
                        q_global=q_nsk,
                        k_global=k_nsk,
                        v_global=v_nsk,
                        do_global=do_nsk,
                        q_ranges=qr_nsk,
                        k_ranges=kr_nsk,
                        mask_types=masks_nsk,
                        chunk_size=512,
                        overlap_config=ov_no,
                        extra_env=hier_a2av_nsk_env,
                        cp_mesh=cp_mesh,
                    )
                    symm_nsk_h = self._run_dist_attn_step(
                        native_mode="symm",
                        q_global=q_nsk,
                        k_global=k_nsk,
                        v_global=v_nsk,
                        do_global=do_nsk,
                        q_ranges=qr_nsk,
                        k_ranges=kr_nsk,
                        mask_types=masks_nsk,
                        chunk_size=512,
                        overlap_config=ov_no,
                        extra_env=hier_symm_nsk_env,
                        cp_mesh=cp_mesh,
                    )
                    merged_h = symm_nsk_h[
                        "mgr"
                    ].dist_attn_runtime.calc_meta.merged_attn_arg
                    assert merged_h is not None
                    all_h_skips: list[Any] = [None] * ws
                    dist.all_gather_object(
                        all_h_skips,
                        bool(merged_h.can_skip(is_bwd=True)),
                        group=self.process_group,
                    )
                    self.assertEqual(len(set(all_h_skips)), 2, msg=f"{all_h_skips=}")
                    self._assert_matches_a2av_only(
                        case_name=f"{tag}_no_overlap_sdpa_ol_bf16_bwd_skip",
                        symm_res=symm_nsk_h,
                        a2av_res=a2av_nsk_h,
                        allow_neginf_lse=True,
                    )
            finally:
                dist_attn_runtime_dict_mgr.clear()
                grpcoll_buffer_mgr.release_group(intra_grp)
                if intra_grp in getattr(self, "_hier_intra_groups", []):
                    self._hier_intra_groups.remove(intra_grp)

    def _check_astra_phase2_regressions(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence astra_phase2_regressions ws={ws}")

        # Fix A2.7: Under torch.enable_grad(), rank 0 passes requires_grad=False local
        # tensors while peers pass requires_grad=True tensors; all ranks must still
        # agree on need_bwd so first-forward collective window sizing never hangs and
        # subsequent backward runs without additional resize/all_gather_object.
        for ov_cfg in (
            OverlapConfig(degree=0),
            OverlapConfig(
                mode=AttnOverlapMode.STATIC,
                degree=1,
                min_chunk_size=16,
                max_num_chunks=64,
            ),
        ):
            sq_rg = 128 * ws
            q_rg, k_rg, v_rg, do_rg = self._make_inputs(
                total_seqlen=sq_rg,
                nhq=8,
                nhk=2,
                d_qk=128,
                d_v=128,
                dtype=torch.bfloat16,
                seed_offset=520 + ws + (ov_cfg.degree or 0),
            )
            qr_rg = AttnRanges.from_ranges([[0, sq_rg]])
            kr_rg = AttnRanges.from_ranges([[0, sq_rg]])
            rg_env = {
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            }
            a2av_rg = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_rg,
                k_global=k_rg,
                v_global=v_rg,
                do_global=do_rg,
                q_ranges=qr_rg,
                k_ranges=kr_rg,
                mask_types=[AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env=rg_env,
            )
            dist_attn_runtime_dict_mgr.clear()
            grpcoll_buffer_mgr.release_group(self.process_group)

            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **rg_env}):
                cfg_rg = DistAttnConfig(
                    dispatch_config=DispatchConfig(chunk_size=32),
                    overlap_config=ov_cfg,
                    grpcoll_config=GrpCollConfig(),
                )
                key_rg = magi_attn_flex_key(
                    q_ranges=qr_rg,
                    k_ranges=kr_rg,
                    attn_mask_type=[AttnMaskType.FULL],
                    total_seqlen_q=sq_rg,
                    total_seqlen_k=sq_rg,
                    num_heads_q=8,
                    num_heads_kv=2,
                    head_dim=128,
                    pad_size=0,
                    cp_group_or_mesh=self.process_group,
                    dist_attn_config=cfg_rg,
                )
                req_grad_this_rank = self.rank != 0
                lq_rg = (
                    dispatch(q_rg, key_rg)
                    .detach()
                    .clone()
                    .requires_grad_(req_grad_this_rank)
                )
                lk_rg = (
                    dispatch(k_rg, key_rg)
                    .detach()
                    .clone()
                    .requires_grad_(req_grad_this_rank)
                )
                lv_rg = (
                    dispatch(v_rg, key_rg)
                    .detach()
                    .clone()
                    .requires_grad_(req_grad_this_rank)
                )
                with torch.enable_grad():
                    out_rg, _ = calc_attn(lq_rg, lk_rg, lv_rg, key_rg)
                self.assertEqual(out_rg.requires_grad, req_grad_this_rank)
                self._assert_all_symm_slots_idle()
                dist.barrier(self.process_group, device_ids=[self.device.index])

            # Run a full fwd+bwd step reusing the already-sized buffers with steady checks.
            symm_rg = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_rg,
                k_global=k_rg,
                v_global=v_rg,
                do_global=do_rg,
                q_ranges=qr_rg,
                k_ranges=kr_rg,
                mask_types=[AttnMaskType.FULL],
                chunk_size=32,
                overlap_config=ov_cfg,
                extra_env=rg_env,
                steady_no_sync_and_no_all_gather=True,
            )
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_need_bwd_mixed_requires_grad_deg{ov_cfg.degree}",
                symm_res=symm_rg,
                a2av_res=a2av_rg,
            )

        # Fix A2.1 (1D symm): no_overlap SDPA_OL bf16 bwd_hp_reduce=1 with >= 8 MiB
        # payload and cross-rank merged_attn_arg.can_skip(is_bwd=True) divergence.
        if ws >= 4:
            sq_no = 512 * ws
            qr_no = AttnRanges.from_ranges([[0, 512]])
            kr_no = AttnRanges.from_ranges([[512, 1024]])
            masks_no = [AttnMaskType.FULL]
            q_no, k_no, v_no, do_no = self._make_inputs(
                total_seqlen=sq_no,
                nhq=64,
                nhk=64,
                d_qk=128,
                d_v=128,
                dtype=torch.bfloat16,
                seed_offset=550 + ws,
            )
            ov_no = OverlapConfig(degree=0)
            a2av_no_env = {
                "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
            }
            symm_no_env = {
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
            }
            a2av_no_skip = self._run_dist_attn_step(
                native_mode="0",
                q_global=q_no,
                k_global=k_no,
                v_global=v_no,
                do_global=do_no,
                q_ranges=qr_no,
                k_ranges=kr_no,
                mask_types=masks_no,
                chunk_size=512,
                overlap_config=ov_no,
                extra_env=a2av_no_env,
            )
            symm_no_skip = self._run_dist_attn_step(
                native_mode="symm",
                q_global=q_no,
                k_global=k_no,
                v_global=v_no,
                do_global=do_no,
                q_ranges=qr_no,
                k_ranges=kr_no,
                mask_types=masks_no,
                chunk_size=512,
                overlap_config=ov_no,
                extra_env=symm_no_env,
            )
            merged_arg = symm_no_skip["mgr"].dist_attn_runtime.calc_meta.merged_attn_arg
            assert merged_arg is not None
            all_merged_skips: list[Any] = [None] * ws
            dist.all_gather_object(
                all_merged_skips,
                bool(merged_arg.can_skip(is_bwd=True)),
                group=self.process_group,
            )
            self.assertEqual(len(set(all_merged_skips)), 2, msg=f"{all_merged_skips=}")
            self._assert_matches_a2av_only(
                case_name=f"ws{ws}_no_overlap_sdpa_ol_bf16_bwd_skip",
                symm_res=symm_no_skip,
                a2av_res=a2av_no_skip,
                allow_neginf_lse=True,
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
            self._check_mla_asymmetric_symm_zero_copy()
            self._check_multilayer_autograd_isolation_and_direct_symm_out()
            self._check_window_growth_zero_sync_and_watchdog()
            self._check_astra_phase1_3_regressions()
            self._check_astra_phase2_regressions()
        self._check_deterministic_mode()
        if ws in (2, 4, 6, 8):
            self._check_hier_symm_dist_attn_sequence()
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
