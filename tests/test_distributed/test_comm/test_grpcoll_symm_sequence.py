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
    should_run_world_size,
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

_Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
ALL_OVERLAP_DEGREES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
WATCHDOG_ENV: dict[str, str] = {
    "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS": "5000"
}
SYMM_GRPCOLL_AVAILABLE = (
    importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is not None
)


def _static_ov(degree: int, max_chunks: int = 64) -> OverlapConfig:
    return OverlapConfig(
        mode=AttnOverlapMode.STATIC,
        degree=degree,
        min_chunk_size=16,
        max_num_chunks=max_chunks,
    )


def _ranges(*spans: tuple[int, int]) -> AttnRanges:
    return AttnRanges.from_ranges([list(s) for s in spans])


@unittest.skipUnless(SYMM_GRPCOLL_AVAILABLE, "magi_attn_comm_symm not available")
class TestGrpCollSymmSequenceBase(LoopbackTcpStoreMixin, DistTestBase):
    """End-to-end distributed attention sequence suite for the symmetric group-collective backend."""

    _world_size: int = 1

    @property
    def seed(self) -> int:
        return 20260403

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def setUp(self) -> None:
        if not should_run_world_size(self.world_size):
            self.skipTest(f"world_size={self.world_size} filtered out")
        if not (
            torch.cuda.is_available() and torch.cuda.device_count() >= self.world_size
        ):
            self.skipTest(f"Requires >= {self.world_size} CUDA GPUs")
        super().setUp()

    def _reset_symm_state(self, group: dist.ProcessGroup | None = None) -> None:
        dist_attn_runtime_dict_mgr.clear()
        grpcoll_buffer_mgr.release_group(self.process_group if group is None else group)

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
                and outputs
            ):
                pool = buf_self.ensure_direct_output_pool(1)
                base, end = pool.data_ptr(), pool.data_ptr() + pool.numel()
                eff_c = inputs[0].dtype if comm_dtype is None else comm_dtype
                if eff_c == outputs[0].dtype and all(
                    base
                    <= (
                        g.data_ptr()
                        if g.numel() > 0
                        else g.untyped_storage().data_ptr()
                        + g.storage_offset() * g.element_size()
                    )
                    <= end
                    for g in outputs
                ):
                    observed_bufs.append(buf_self.buf_idx)
            return orig_gr(buf_self, *args, **kwargs)

        setattr(SymmGrpCollBuffer, "group_reduce", _spying_gr)
        try:
            yield observed_bufs
        finally:
            setattr(SymmGrpCollBuffer, "group_reduce", orig_gr)

    @contextmanager
    def _steady_zero_sync_and_no_all_gather(
        self, enabled: bool = True
    ) -> Iterator[None]:
        if not enabled:
            yield
            return
        all_gather_calls = 0
        orig_ag = dist.all_gather_object

        def _counting_ag(*args: Any, **kwargs: Any) -> Any:
            nonlocal all_gather_calls
            all_gather_calls += 1
            return orig_ag(*args, **kwargs)

        torch.cuda.synchronize()
        dist.all_gather_object = _counting_ag  # type: ignore[assignment]
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode(0)
            dist.all_gather_object = orig_ag  # type: ignore[assignment]
        self.assertEqual(
            all_gather_calls,
            0,
            msg="Expected zero all_gather_object calls during steady-state execution",
        )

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
            symm_buf = grpcoll_buffer_mgr._buffers.get(
                (target_group, NativeGrpCollImpl.SYMM, buf_name.value)
            )
            if isinstance(symm_buf, SymmGrpCollBuffer):
                for slot_idx in range(symm_buf.num_slots):
                    self.assertFalse(
                        symm_buf.native_buffer.is_slot_in_use(slot_idx),
                        msg=f"Expected {buf_name.value} slot {slot_idx} to be released",
                    )

    def _make_flex_key(
        self,
        inputs: _Inputs,
        q_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        chunk_size: int,
        overlap_config: OverlapConfig,
        *,
        k_ranges: AttnRanges | None = None,
        uneven_shard: bool = False,
        cp_mesh: DeviceMesh | None = None,
    ) -> Any:
        q, k, v, _ = inputs
        d_qk, d_v = int(q.size(2)), int(v.size(2))
        cfg = DistAttnConfig(
            dispatch_config=DispatchConfig(
                chunk_size=chunk_size, uneven_shard=uneven_shard
            ),
            overlap_config=overlap_config,
            grpcoll_config=GrpCollConfig(),
        )
        return magi_attn_flex_key(
            q_ranges=q_ranges,
            k_ranges=q_ranges if k_ranges is None else k_ranges,
            attn_mask_type=mask_types,
            total_seqlen_q=int(q.size(0)),
            total_seqlen_k=int(k.size(0)),
            num_heads_q=int(q.size(1)),
            num_heads_kv=int(k.size(1)),
            head_dim=d_qk,
            pad_size=0,
            cp_group_or_mesh=cp_mesh if cp_mesh is not None else self.process_group,
            dist_attn_config=cfg,
            head_dim_v=d_v if d_v != d_qk else None,
        )

    def _run_dist_attn_step(
        self,
        native_mode: str,
        inputs: _Inputs,
        q_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        chunk_size: int,
        overlap_config: OverlapConfig,
        *,
        k_ranges: AttnRanges | None = None,
        sink_global: torch.Tensor | None = None,
        return_max_logits: bool = False,
        extra_env: dict[str, str] | None = None,
        steady_no_sync_and_no_all_gather: bool = False,
        scalar_sum_backward: bool = False,
        uneven_shard: bool = False,
        cp_mesh: DeviceMesh | None = None,
    ) -> dict[str, Any]:
        q_global, k_global, v_global, do_global = inputs
        env_map = {"MAGI_ATTENTION_NATIVE_GRPCOLL": native_mode, **(extra_env or {})}
        with switch_env(env_map):
            q_in = q_global.detach().clone().requires_grad_(True)
            k_in = k_global.detach().clone().requires_grad_(True)
            v_in = v_global.detach().clone().requires_grad_(True)
            sink_in = (
                sink_global.detach().clone().requires_grad_(True)
                if sink_global is not None
                else None
            )

            key = self._make_flex_key(
                (q_in, k_in, v_in, do_global),
                q_ranges,
                mask_types,
                chunk_size,
                overlap_config,
                k_ranges=k_ranges,
                uneven_shard=uneven_shard,
                cp_mesh=cp_mesh,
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
                    self.assertFalse(
                        runtime.use_native_grpcoll or runtime.use_symm_grpcoll
                    )
                    if native_mode == "symm":
                        self.assertTrue(runtime.use_hier_symm_grpcoll)
                        self.assertGreater(runtime.fwd_sm_margin, 0)
                        self.assertGreater(runtime.bwd_sm_margin, 0)
            self.assertIs(runtime.cp_group_gc, runtime.cp_group_gr)

            lq, lk, lv, ldo = (
                dispatch(q_in, key),
                dispatch(k_in, key),
                dispatch(v_in, key),
                dispatch(do_global, key),
            )
            idle_group = (
                cp_mesh.get_group("intra")
                if cp_mesh is not None
                else self.process_group
            )
            with self._steady_zero_sync_and_no_all_gather(
                steady_no_sync_and_no_all_gather
            ):
                local_out, meta = calc_attn(
                    lq, lk, lv, key, sink=sink_in, return_max_logits=return_max_logits
                )
                if native_mode == "symm":
                    self._assert_all_symm_slots_idle(idle_group)
                if scalar_sum_backward:
                    local_out.sum().backward()
                else:
                    local_out.backward(ldo)
                if native_mode == "symm":
                    self._assert_all_symm_slots_idle(idle_group)

            assert meta.lse is not None
            assert (
                q_in.grad is not None
                and k_in.grad is not None
                and v_in.grad is not None
            )
            return {
                "out": undispatch(local_out.detach(), key),
                "lse": undispatch(meta.lse.detach(), key),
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
        case_name: str,
        symm_res: dict[str, Any],
        a2av_res: dict[str, Any],
        inputs: _Inputs,
        q_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        *,
        k_ranges: AttnRanges | None = None,
        sink_global: torch.Tensor | None = None,
        exact_fp64: bool = False,
    ) -> None:
        q_global, k_global, v_global, do_global = inputs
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

        type_code = {
            AttnMaskType.FULL: 0,
            AttnMaskType.CAUSAL: 1,
            AttnMaskType.INVCAUSAL: 2,
            AttnMaskType.BICAUSAL: 3,
        }
        mask = make_attn_mask_from_ffa_args(
            q_ranges=q_ranges,
            k_ranges=q_ranges if k_ranges is None else k_ranges,
            mask_types=[type_code[mt] for mt in mask_types],
            total_seqlen_q=int(q_global.size(0)),
            total_seqlen_k=int(k_global.size(0)),
            device=q_global.device,
        )

        def _run_ref(high_precision: bool) -> tuple[Any, ...]:
            q_r, k_r, v_r = (
                t.detach().clone().requires_grad_(True)
                for t in (q_global, k_global, v_global)
            )
            s_r = (
                sink_global.detach().clone().requires_grad_(True)
                if sink_global is not None
                else None
            )
            out_r, meta_r = ref_attn_func(
                q=q_r,
                k=k_r,
                v=v_r,
                mask=mask,
                sink=s_r,
                layout="thd",
                sink_layout="sh",
                backend="torch",
                high_precision=high_precision,
                return_lse=True,
                online_softmax=True,
            )
            out_r.backward(do_global)
            assert (
                q_r.grad is not None and k_r.grad is not None and v_r.grad is not None
            )
            return (
                out_r,
                meta_r,
                q_r.grad,
                k_r.grad,
                v_r.grad,
                getattr(s_r, "grad", None),
            )

        out_hp, meta_hp, dq_hp, dk_hp, dv_hp, dsink_hp = _run_ref(True)
        out_lp, meta_lp, dq_lp, dk_lp, dv_lp, dsink_lp = _run_ref(False)

        fp_atol = 1e-5 if dtype == torch.float32 else EPSILON
        checks: list[
            tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float, float]
        ] = [
            ("o", symm_res["out"], out_lp, out_hp, fp_atol, o_rtol),
            ("dq", symm_res["dq"], dq_lp, dq_hp, fp_atol, dq_rtol),
            ("dk", symm_res["dk"], dk_lp, dk_hp, fp_atol, dk_rtol),
            ("dv", symm_res["dv"], dv_lp, dv_hp, fp_atol, dv_rtol),
        ]
        if meta_hp.lse is not None and meta_lp.lse is not None:
            checks.append(
                ("lse", symm_res["lse"], meta_lp.lse, meta_hp.lse, EPSILON, 0.01)
            )
        if (
            sink_global is not None
            and symm_res["dsink"] is not None
            and dsink_hp is not None
            and dsink_lp is not None
        ):
            checks.append(
                ("dsink", symm_res["dsink"], dsink_lp, dsink_hp, EPSILON, 0.05)
            )

        for name, actual, ref_lp, ref_hp, atol, rtol in checks:
            thres = extract_mismatch_threshold(
                ref_lp,
                ref_hp,
                atol,
                rtol,
                MISMATCH_THRES_RATIO,
                0.0,
                MAX_MISMATCH_THRES,
            )
            assert_close(
                actual,
                ref_hp,
                atol=atol,
                rtol=rtol,
                mismatch_threshold=thres,
                test_case=f"{case_name} => {name}",
            )
            a2av_t = a2av_res["out" if name == "o" else name]
            assert_close(
                actual,
                a2av_t,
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
        case_name: str,
        symm_res: dict[str, Any],
        a2av_res: dict[str, Any],
        *,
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
                symm_lse, a2av_lse = symm_res[field], a2av_res[field]
                self.assertTrue(
                    (torch.isfinite(symm_lse) | torch.isneginf(symm_lse)).all(),
                    msg=f"Expected finite or -inf lse for {case_name}",
                )
                self.assertTrue(
                    torch.equal(torch.isneginf(symm_lse), torch.isneginf(a2av_lse)),
                    msg=f"-inf lse mask mismatch for {case_name}",
                )
                finite = torch.isfinite(symm_lse)
                if finite.any():
                    assert_close(
                        symm_lse[finite],
                        a2av_lse[finite],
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

    def _verify_parity_case(
        self,
        case_name: str,
        inputs: _Inputs,
        q_ranges: AttnRanges,
        mask_types: list[AttnMaskType],
        chunk_size: int,
        overlap_config: OverlapConfig,
        *,
        k_ranges: AttnRanges | None = None,
        sink: torch.Tensor | None = None,
        return_max_logits: bool = False,
        extra_env: dict[str, str] | None = None,
        a2av_env: dict[str, str] | None = None,
        scalar_sum_backward: bool = False,
        uneven_shard: bool = False,
        cp_mesh: DeviceMesh | None = None,
        exact_fp64: bool = False,
        a2av_only: bool = False,
        allow_neginf_lse: bool = False,
        warmup_before_steady: bool = False,
        steady: bool = False,
        also_run_steady: bool = False,
        also_run_watchdog: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        def _step(
            mode: str, env_override: dict[str, str] | None, is_steady: bool = False
        ) -> dict[str, Any]:
            return self._run_dist_attn_step(
                mode,
                inputs,
                q_ranges,
                mask_types,
                chunk_size,
                overlap_config,
                k_ranges=k_ranges,
                sink_global=sink,
                return_max_logits=return_max_logits,
                extra_env=env_override,
                steady_no_sync_and_no_all_gather=is_steady,
                scalar_sum_backward=scalar_sum_backward,
                uneven_shard=uneven_shard,
                cp_mesh=cp_mesh,
            )

        def _compare(
            tag: str, symm_out: dict[str, Any], a2av_out: dict[str, Any]
        ) -> None:
            if a2av_only:
                self._assert_matches_a2av_only(
                    tag, symm_out, a2av_out, allow_neginf_lse=allow_neginf_lse
                )
            else:
                self._assert_matches_a2av_and_reference(
                    tag,
                    symm_out,
                    a2av_out,
                    inputs,
                    q_ranges,
                    mask_types,
                    k_ranges=k_ranges,
                    sink_global=sink,
                    exact_fp64=exact_fp64,
                )

        a2av_res = _step("0", extra_env if a2av_env is None else a2av_env)
        if warmup_before_steady:
            _step("symm", extra_env, is_steady=False)
        symm_res = _step("symm", extra_env, is_steady=steady)
        _compare(case_name, symm_res, a2av_res)

        if also_run_steady:
            _compare(f"{case_name}_steady", _step("symm", extra_env, True), a2av_res)
        if also_run_watchdog:
            wd_env = {**(extra_env or {}), **WATCHDOG_ENV}
            _compare(f"{case_name}_watchdog", _step("symm", wd_env, False), a2av_res)
        return symm_res, a2av_res

    def _verify_steady_and_watchdog(
        self,
        prefix: str,
        a2av_res: dict[str, Any],
        inputs: _Inputs,
        rng: AttnRanges,
        masks: list[AttnMaskType],
        chunk_size: int,
        ov: OverlapConfig,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        base_env = extra_env or {}
        for suffix, env_s, steady_s in (
            ("steady", extra_env, True),
            ("watchdog", {**base_env, **WATCHDOG_ENV}, False),
        ):
            res_s = self._run_dist_attn_step(
                "symm",
                inputs,
                rng,
                masks,
                chunk_size,
                ov,
                extra_env=env_s,
                steady_no_sync_and_no_all_gather=steady_s,
            )
            self._assert_matches_a2av_and_reference(
                f"{prefix}_{suffix}", res_s, a2av_res, inputs, rng, masks
            )

    def _make_inputs(
        self,
        total_seqlen: int,
        nhq: int = 8,
        nhk: int = 2,
        d_qk: int = 128,
        d_v: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        seed_offset: int = 0,
    ) -> _Inputs:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + seed_offset)
        q, k, v, do = (
            torch.randn(
                (total_seqlen, h, d), generator=gen, device=self.device, dtype=dtype
            )
            for h, d in ((nhq, d_qk), (nhk, d_qk), (nhk, d_v), (nhq, d_v))
        )
        return q, k, v, do

    def _prepare_dual_grad_runs(
        self,
        warmup_label: str,
        sq: int,
        rng: AttnRanges,
        masks: list[AttnMaskType],
        ov_cfg: OverlapConfig,
        extra_env: dict[str, str],
        seed_a: int,
        seed_b: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        uneven_shard: bool = False,
    ) -> tuple[_Inputs, _Inputs, dict[str, Any], dict[str, Any]]:
        in1 = self._make_inputs(sq, dtype=dtype, seed_offset=seed_a)
        in2 = self._make_inputs(sq, dtype=dtype, seed_offset=seed_b)
        _, a2av_1 = self._verify_parity_case(
            warmup_label,
            in1,
            rng,
            masks,
            32,
            ov_cfg,
            extra_env=extra_env,
            uneven_shard=uneven_shard,
        )
        a2av_2 = self._run_dist_attn_step(
            "0",
            in2,
            rng,
            masks,
            32,
            ov_cfg,
            extra_env=extra_env,
            uneven_shard=uneven_shard,
        )
        return in1, in2, a2av_1, a2av_2

    def _dispatch_grad_inputs(
        self, inputs: _Inputs, key: Any
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], _Inputs]:
        q, k, v, do = inputs
        q_in = q.detach().clone().requires_grad_(True)
        k_in = k.detach().clone().requires_grad_(True)
        v_in = v.detach().clone().requires_grad_(True)
        local = (
            dispatch(q_in, key),
            dispatch(k_in, key),
            dispatch(v_in, key),
            dispatch(do, key),
        )
        return (q_in, k_in, v_in), local

    def _assert_pair_grads_close(
        self,
        case_name: str,
        qkv_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        a2av_a: dict[str, Any],
        qkv_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        a2av_b: dict[str, Any],
        *,
        is_bf16: bool = True,
    ) -> None:
        atol = 2e-2 if is_bf16 else 1e-4
        rtol = 0.05 if is_bf16 else 1e-3
        thres = 0.02 if is_bf16 else 0.0
        for leaf, ref_t, g_name in (
            (qkv_a[0], a2av_a["dq"], "dq1"),
            (qkv_a[1], a2av_a["dk"], "dk1"),
            (qkv_a[2], a2av_a["dv"], "dv1"),
            (qkv_b[0], a2av_b["dq"], "dq2"),
            (qkv_b[1], a2av_b["dk"], "dk2"),
            (qkv_b[2], a2av_b["dv"], "dv2"),
        ):
            assert leaf.grad is not None
            assert_close(
                leaf.grad,
                ref_t,
                atol=atol,
                rtol=rtol,
                mismatch_threshold=thres,
                test_case=f"{case_name} => {g_name}",
            )

    def _get_symm_buf(
        self, name: GrpCollBufferName, group: dist.ProcessGroup | None = None
    ) -> SymmGrpCollBuffer:
        target = self.process_group if group is None else group
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            return grpcoll_buffer_mgr.get_symm_buffer(target, name)

    def _check_runtime_keys_solver_and_negative_contracts(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence runtime_keys_and_contracts ws={ws}"
        )
        r_full = _ranges((0, 256 * ws))
        cfg = DistAttnConfig(
            dispatch_config=DispatchConfig(chunk_size=32),
            overlap_config=_static_ov(1),
        )

        keys: dict[str, Any] = {}
        for mode in ("0", "1", "symm"):
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": mode}):
                keys[mode] = init_dist_attn_runtime_key(
                    q_ranges=r_full,
                    k_ranges=r_full,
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
        self.assertEqual(len({keys["0"], keys["1"], keys["symm"]}), 3)
        self.assertEqual(len({hash(keys["0"]), hash(keys["1"]), hash(keys["symm"])}), 3)

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            self.assertEqual(
                BaseDistAttnSolver.calc_split_alignment(
                    chunk_size=64, num_heads=1, head_dim=64
                ),
                1,
            )

        with (
            switch_env(
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                }
            ),
            self.assertRaisesRegex(AssertionError, "CUDA_DEVICE_MAX_CONNECTIONS"),
        ):
            check_flag_comb()

        probe = torch.zeros((4, 2, 128), device=self.device, dtype=torch.bfloat16)
        sp, dsts = [4] + [0] * (ws - 1), [[self.rank]] + [[] for _ in range(ws - 1)]
        srcs, pg = [self.rank] + [ws] * (ws - 1), self.process_group
        with (
            switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "0"}),
            self.assertRaisesRegex(ValueError, "zero_copy=True"),
        ):
            group_cast(probe, None, sp, sp, dsts, srcs, group=pg, zero_copy=True)
        with (
            switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}),
            self.assertRaises(TypeError),
        ):
            group_reduce(  # type: ignore[call-overload]
                probe, probe.clone(), sp, sp, srcs, dsts, group=pg, zero_copy=True
            )

        if ws == 1:
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
                symm_arg = SymmGroupCollectiveArg([8], [8], [[0]], [0], 0, 1, pg)
                self.assertEqual(symm_arg.symm_handle.world_size, 1)
                c_hd = symm_arg.to_group_cast_args()["native_grpcoll_handle_dict"]
                r_hd = symm_arg.to_group_reduce_args()["native_grpcoll_handle_dict"]
                self.assertIs(c_hd["group_cast"], r_hd["group_reduce"])

    def _check_ws1_fast_path_and_parity(self) -> None:
        self._log("[RUNNING] symm_dist_attn_sequence ws1_fast_path_and_parity ws=1")
        inputs = self._make_inputs(512, seed_offset=10)
        ov1 = _static_ov(1)
        for label, r_q, masks in (
            ("ws1_full", _ranges((0, 512)), [AttnMaskType.FULL]),
            (
                "ws1_doc",
                _ranges((0, 256), (256, 512)),
                [AttnMaskType.CAUSAL, AttnMaskType.FULL],
            ),
        ):
            symm_res, _ = self._verify_parity_case(label, inputs, r_q, masks, 64, ov1)
            self.assertTrue(symm_res["mgr"].dist_attn_runtime.skip_comm)

        in_64 = self._make_inputs(128, dtype=torch.float64, seed_offset=15)
        self._verify_parity_case(
            "ws1_fp64_sdpa",
            in_64,
            _ranges((0, 128)),
            [AttnMaskType.CAUSAL],
            16,
            ov1,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            exact_fp64=True,
        )

    def _check_overlap_degrees_and_tail_reduce(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence overlap_degrees_1_to_8_and_tail ws={ws}"
        )
        total_sq = 512 * ws
        inputs = self._make_inputs(total_sq, seed_offset=20 + ws)
        r_full = _ranges((0, total_sq))
        r_doc = _ranges((0, 128 * ws), (128 * ws, 384 * ws), (384 * ws, total_sq))
        doc_masks = [AttnMaskType.CAUSAL, AttnMaskType.FULL, AttnMaskType.CAUSAL]

        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            grpcoll_buffer_mgr.initialize(
                group=self.process_group, config=GrpCollConfig()
            )
        gc_def_buf = self._get_symm_buf(GrpCollBufferName.GroupCastDefault)
        gr_def_buf = self._get_symm_buf(GrpCollBufferName.GroupReduceDefault)

        for prefix, rng, masks, degrees, check_d4_steady in (
            (f"ws{ws}", r_full, [AttnMaskType.FULL], ALL_OVERLAP_DEGREES, False),
            (f"ws{ws}_varlen_doc", r_doc, doc_masks, (4, 6, 8), True),
        ):
            for hide_tail in ("0", "1"):
                extra = {"MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail}
                for degree in degrees:
                    ov_d = _static_ov(degree)
                    gc_before, gr_before = gc_def_buf.epoch, gr_def_buf.epoch
                    symm_res, a2av_res = self._verify_parity_case(
                        f"{prefix}_d{degree}_tail{hide_tail}",
                        inputs,
                        rng,
                        masks,
                        64,
                        ov_d,
                        extra_env=extra,
                    )
                    self.assertEqual(
                        symm_res["mgr"].dist_attn_runtime.overlap_degree, degree
                    )
                    self.assertEqual(symm_res["save_tail_stage"], hide_tail == "1")
                    exp_gc = (2 * degree - 1) if hide_tail == "1" else (2 * degree)
                    self.assertEqual(gc_def_buf.epoch - gc_before, exp_gc)
                    self.assertEqual(gr_def_buf.epoch - gr_before, degree)

                    if check_d4_steady and degree == 4:
                        self._verify_steady_and_watchdog(
                            f"{prefix}_d4_tail{hide_tail}",
                            a2av_res,
                            inputs,
                            rng,
                            masks,
                            64,
                            ov_d,
                            extra,
                        )

    def _check_masks_qo_comm_no_overlap_and_head_flatten(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence masks_qo_comm_no_overlap_flatten ws={ws}"
        )
        total_sq = 512 * ws
        inputs = self._make_inputs(total_sq, seed_offset=40 + ws)
        sink_gen = torch.Generator(device=self.device)
        sink_gen.manual_seed(self.seed + 900 + ws)
        sink = (
            torch.randn(
                (2, 8), generator=sink_gen, device=self.device, dtype=torch.float32
            )
            * 0.25
        )

        d1, d2 = 128 * ws, 384 * ws
        r_full = _ranges((0, total_sq))
        r_3doc = _ranges((0, d1), (d1, d2), (d2, total_sq))
        r_2doc = _ranges((0, d2), (d2, total_sq))
        m_full, m_causal = AttnMaskType.FULL, AttnMaskType.CAUSAL
        m_3doc, m_2doc = [m_causal, m_full, m_causal], [m_causal, m_full]
        ov3 = _static_ov(3)
        flat_hp_env = {
            "MAGI_ATTENTION_FLATTEN_HEAD_GROUPS": "1",
            "MAGI_ATTENTION_BWD_HIGH_PRECISION_REDUCE": "1",
        }
        sink_env = {"MAGI_ATTENTION_DSINK_ALL_REDUCE_OP": "sum"}
        sdpa_env = {"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"}

        for suffix, rng, m_types, sink_arg, ret_ml, extra in (
            ("causal_sink", r_full, [m_causal], sink, False, sink_env),
            ("varlen_docs_ffa", r_3doc, m_3doc, None, False, {}),
            ("varlen_docs_max_logits", r_3doc, m_3doc, None, True, sdpa_env),
            ("skipped_remote_stages", _ranges((0, 128)), [m_causal], None, False, {}),
            ("flatten_head_groups_hp_reduce", r_2doc, m_2doc, None, False, flat_hp_env),
        ):
            self._verify_parity_case(
                f"ws{ws}_{suffix}",
                inputs,
                rng,
                m_types,
                64,
                ov3,
                sink=sink_arg,
                return_max_logits=ret_ml,
                extra_env=extra,
            )

        gc_qo_buf = self._get_symm_buf(GrpCollBufferName.GroupCastQO)
        gr_qo_buf = self._get_symm_buf(GrpCollBufferName.GroupReduceQO)
        for hp_flag in ("0", "1"):
            qo_env = {
                "MAGI_ATTENTION_QO_COMM": "1",
                "MAGI_ATTENTION_FWD_HIGH_PRECISION_REDUCE": hp_flag,
                "MAGI_ATTENTION_BWD_HIGH_PRECISION_REDUCE": hp_flag,
            }
            gc_qo_before, gr_qo_before = gc_qo_buf.epoch, gr_qo_buf.epoch
            self._verify_parity_case(
                f"ws{ws}_qo_comm_hp{hp_flag}",
                inputs,
                r_2doc,
                m_2doc,
                64,
                OverlapConfig(degree=1),
                extra_env=qo_env,
                also_run_steady=True,
                also_run_watchdog=True,
            )
            self.assertGreater(gc_qo_buf.epoch, gc_qo_before)
            self.assertGreater(gr_qo_buf.epoch, gr_qo_before)

        q, k, v, do = inputs
        self._verify_parity_case(
            f"ws{ws}_qo_comm_scalar_sum_backward",
            (q, k, v, torch.ones_like(do)),
            r_2doc,
            m_2doc,
            64,
            OverlapConfig(degree=1),
            extra_env={
                "MAGI_ATTENTION_QO_COMM": "1",
                "MAGI_ATTENTION_FLATTEN_HEAD_GROUPS": "0",
            },
            scalar_sum_backward=True,
        )

        gr_def_buf = self._get_symm_buf(GrpCollBufferName.GroupReduceDefault)
        gr_def_before = gr_def_buf.epoch
        symm_no_ov, _ = self._verify_parity_case(
            f"ws{ws}_no_overlap", inputs, r_2doc, m_2doc, 64, OverlapConfig(degree=0)
        )
        self.assertTrue(symm_no_ov["mgr"].dist_attn_runtime.no_overlap)
        self.assertGreater(gr_def_buf.epoch, gr_def_before)

    def _check_no_grad_and_empty_route_presizing(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence no_grad_and_empty_route_presizing ws={ws}"
        )
        total_sq = 256 * ws
        inputs = self._make_inputs(total_sq, seed_offset=55 + ws)
        q, k, v, _ = inputs
        r_full = _ranges((0, total_sq))

        # 1. Under torch.no_grad(), leaf inputs with requires_grad=True must NOT allocate
        # GroupReduceDefault on no_overlap or compile backward plans under qo_comm=1.
        self._reset_symm_state()

        sized_buf_indices: list[int] = []
        orig_ensure = SymmGrpCollBuffer.ensure_window_capacity

        def _spying_ensure(self: SymmGrpCollBuffer, min_slot_bytes: int) -> int:
            sized_buf_indices.append(self.buf_idx)
            return orig_ensure(self, min_slot_bytes)

        SymmGrpCollBuffer.ensure_window_capacity = _spying_ensure  # type: ignore[method-assign]
        try:

            def _run_no_grad_fwd(
                ov_cfg: OverlapConfig, mask: AttnMaskType, env: dict[str, str]
            ) -> None:
                with switch_env(env):
                    key = self._make_flex_key(inputs, r_full, [mask], 32, ov_cfg)
                    _, (lq, lk, lv, _) = self._dispatch_grad_inputs(inputs, key)
                    with torch.no_grad():
                        out_ng, _ = calc_attn(lq, lk, lv, key)
                    self.assertFalse(out_ng.requires_grad)
                    self._assert_all_symm_slots_idle()

            _run_no_grad_fwd(
                OverlapConfig(degree=0),
                AttnMaskType.FULL,
                {"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"},
            )
            gr_def_key = (
                self.process_group,
                NativeGrpCollImpl.SYMM,
                GrpCollBufferName.GroupReduceDefault.value,
            )
            self.assertNotIn(gr_def_key, grpcoll_buffer_mgr._buffers)
            self.assertNotIn(1, sized_buf_indices)

            _run_no_grad_fwd(
                OverlapConfig(degree=1),
                AttnMaskType.CAUSAL,
                {
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                    "MAGI_ATTENTION_QO_COMM": "1",
                },
            )
            gc_def_buf = self._get_symm_buf(GrpCollBufferName.GroupCastDefault)
            gc_qo_buf = self._get_symm_buf(GrpCollBufferName.GroupCastQO)
            for _, sub_cache in gc_def_buf._plan_cache.values():
                for sub_key in sub_cache:
                    self.assertEqual(sub_key[0], "cast")
            qo_sub_keys = [
                sk
                for _, sub_cache in gc_qo_buf._plan_cache.values()
                for sk in sub_cache
            ]
            self.assertGreater(len(qo_sub_keys), 0)
            for sk in qo_sub_keys:
                self.assertEqual((sk[0], len(sk[1]), sk[2]), ("cast", 1, 0))
        finally:
            SymmGrpCollBuffer.ensure_window_capacity = orig_ensure  # type: ignore[method-assign]

        # 2. Globally empty remote route must pre-register active buffer windows up front.
        self._reset_symm_state()

        empty_r = _ranges((0, 32))
        ov1 = _static_ov(1)
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            grpcoll_buffer_mgr.initialize(
                group=self.process_group, config=GrpCollConfig()
            )
            key_empty = self._make_flex_key(
                inputs, empty_r, [AttnMaskType.FULL], 32, ov1
            )
            mgr_empty = dist_attn_runtime_dict_mgr.get(key_empty)
            assert mgr_empty is not None
            rt_empty = mgr_empty.dist_attn_runtime
            for kv_arg in rt_empty.comm_meta.kv_group_collective_args_list:
                self.assertEqual(sum(kv_arg.output_split_size_list), 0)

            rt_empty.ensure_symm_window_capacity(
                local_q=dispatch(q, key_empty),
                local_k=dispatch(k, key_empty),
                local_v=dispatch(v, key_empty),
                need_bwd=True,
            )
            for buf_name in (
                GrpCollBufferName.GroupCastDefault,
                GrpCollBufferName.GroupReduceDefault,
            ):
                b = self._get_symm_buf(buf_name)
                self.assertEqual(b.epoch, 0)
                self.assertGreater(b.slot_stride_bytes, 0)

        self._run_dist_attn_step(
            "symm",
            inputs,
            empty_r,
            [AttnMaskType.FULL],
            32,
            ov1,
            steady_no_sync_and_no_all_gather=True,
        )

    def _check_fp64_exact_and_asymmetric_mla(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence fp64_exact_and_asymmetric_mla ws={ws}"
        )
        ov3 = _static_ov(3)
        m_2doc = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        sq64 = 128 * ws
        in_64 = self._make_inputs(sq64, 4, 2, 64, 64, torch.float64, 60 + ws)
        self._verify_parity_case(
            f"ws{ws}_fp64_sdpa",
            in_64,
            _ranges((0, sq64 // 2), (sq64 // 2, sq64)),
            m_2doc,
            16,
            ov3,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            exact_fp64=True,
        )

        sq_mla = 256 * ws
        in_mla = self._make_inputs(sq_mla, 8, 2, 192, 128, torch.bfloat16, 80 + ws)
        r_m = _ranges((0, sq_mla // 2), (sq_mla // 2, sq_mla))
        for hide_tail in ("0", "1"):
            self._verify_parity_case(
                f"ws{ws}_mla_192_128_tail{hide_tail}",
                in_mla,
                r_m,
                m_2doc,
                32,
                ov3,
                extra_env={
                    "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                    "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail,
                },
            )

        mla_qo_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            "MAGI_ATTENTION_QO_COMM": "1",
        }
        for suffix, rng_case, m_case in (
            ("skip_stage", _ranges((0, 64)), [AttnMaskType.CAUSAL]),
            ("multi_doc", r_m, m_2doc),
        ):
            symm_m_qo, _ = self._verify_parity_case(
                f"ws{ws}_mla_192_128_qo_{suffix}",
                in_mla,
                rng_case,
                m_case,
                32,
                OverlapConfig(degree=1),
                extra_env=mla_qo_env,
                a2av_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
            )
            if suffix == "multi_doc":
                mla_rt = symm_m_qo["mgr"].dist_attn_runtime
                lsq, dev = sq_mla // ws, self.device
                with switch_env(
                    {"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **mla_qo_env}
                ):
                    z192 = torch.zeros((lsq, 8, 192), device=dev, dtype=torch.bfloat16)
                    z128 = torch.zeros((lsq, 8, 128), device=dev, dtype=torch.bfloat16)
                    zlse = torch.zeros((lsq, 8), device=dev, dtype=torch.float32)
                    cw, cb = mla_rt._fetch_remote_qo_do_lse(
                        local_qo_do=(z192, z128, z128.clone()),
                        local_lse=zlse,
                        overlap_stage=0,
                        zero_copy=False,
                        buffer_name=GrpCollBufferName.GroupCastQO,
                    )
                    ready_qo_do, _ = cw.wait_post_process(cb)
                    self.assertEqual(
                        [int(t.size(-1)) for t in ready_qo_do], [192, 128, 128]
                    )

    def _verify_deterministic_runs(
        self,
        tag: str,
        n_runs: int,
        inputs: _Inputs,
        rng: AttnRanges,
        masks: list[AttnMaskType],
        ov: OverlapConfig,
        extra_env: dict[str, str],
        cp_mesh: DeviceMesh | None = None,
    ) -> None:
        runs = [
            self._run_dist_attn_step(
                "symm", inputs, rng, masks, 64, ov, extra_env=extra_env, cp_mesh=cp_mesh
            )
            for _ in range(n_runs)
        ]
        for rep in range(1, n_runs):
            for field in ("out", "lse", "dq", "dk", "dv"):
                self.assertTrue(
                    torch.equal(
                        runs[0][field].view(torch.uint8),
                        runs[rep][field].view(torch.uint8),
                    ),
                    msg=f"{tag} deterministic mismatch on {field} rep={rep}",
                )

    def _check_deterministic_mode(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence deterministic_bitwise ws={ws}")
        total_sq = 512 * ws
        self._verify_deterministic_runs(
            f"ws{ws}",
            3,
            self._make_inputs(total_sq, seed_offset=100 + ws),
            _ranges((0, total_sq // 2), (total_sq // 2, total_sq)),
            [AttnMaskType.CAUSAL, AttnMaskType.FULL],
            _static_ov(3 if ws >= 2 else 1),
            {"MAGI_ATTENTION_DETERMINISTIC_MODE": "1"},
        )

    def _check_window_growth_zero_sync_and_watchdog(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence window_growth_zero_sync_watchdog ws={ws}"
        )
        self._reset_symm_state()

        ov3 = _static_ov(3, max_chunks=128)
        prev_stride, prev_gr_stride = 0, 0
        for idx, mult in enumerate((128, 512, 1024)):
            sq = mult * ws
            in_g = self._make_inputs(
                sq, 16, 8, 128, 128, seed_offset=120 + ws * 10 + idx
            )
            r_sq = _ranges((0, sq))
            gc_before = (
                self._get_symm_buf(GrpCollBufferName.GroupCastDefault).epoch
                if idx > 0
                else 0
            )
            gr_before = (
                self._get_symm_buf(GrpCollBufferName.GroupReduceDefault).epoch
                if idx > 0
                else 0
            )

            symm_res, a2av_growth = self._verify_parity_case(
                f"ws{ws}_window_growth_step{idx}",
                in_g,
                r_sq,
                [AttnMaskType.FULL],
                32,
                ov3,
            )
            self.assertEqual(symm_res["mgr"].dist_attn_runtime.overlap_degree, 3)
            gc_def_buf = self._get_symm_buf(GrpCollBufferName.GroupCastDefault)
            gr_def_buf = self._get_symm_buf(GrpCollBufferName.GroupReduceDefault)
            cur_stride, cur_gr_stride = (
                gc_def_buf.slot_stride_bytes,
                gr_def_buf.slot_stride_bytes,
            )
            self.assertTrue(cur_stride > 0 and cur_gr_stride > 0)
            if idx > 0:
                self.assertGreater(cur_stride, prev_stride)
                if idx > 1:
                    self.assertGreater(cur_gr_stride, prev_gr_stride)
                else:
                    self.assertGreaterEqual(cur_gr_stride, prev_gr_stride)
                exp_gc = (2 * 3 - 1) if symm_res["save_tail_stage"] else (2 * 3)
                self.assertEqual(gc_def_buf.epoch - gc_before, exp_gc)
                self.assertEqual(gr_def_buf.epoch - gr_before, 3)
            prev_stride, prev_gr_stride = cur_stride, cur_gr_stride

            if idx == 2:
                self._verify_steady_and_watchdog(
                    f"ws{ws}_growth",
                    a2av_growth,
                    in_g,
                    r_sq,
                    [AttnMaskType.FULL],
                    32,
                    ov3,
                )

        # Long-sequence multi-document acceptance cases (8k/rank and 32k/rank).
        m_2cf = [AttnMaskType.CAUSAL, AttnMaskType.FULL]
        m_3f, m_3c = [AttnMaskType.FULL] * 3, [AttnMaskType.CAUSAL] * 3
        no_f: dict[str, str] = {}
        qo1 = {"MAGI_ATTENTION_QO_COMM": "1"}
        cases_8k = (
            ("d2_key_a", True, m_2cf, 2, no_f),
            ("d2_key_b", False, m_3c, 2, no_f),
            ("full_doc_8k_d3", False, m_3f, 3, no_f),
            ("full_doc_8k_d4", False, m_3f, 4, no_f),
            ("causal_doc_8k_d3", False, m_3c, 3, no_f),
            ("causal_doc_8k_d4", False, m_3c, 4, no_f),
        )
        cases_32k = (
            ("causal_doc_32k_d6", False, m_3c, 6, no_f),
            ("causal_doc_32k_d8", False, m_3c, 8, no_f),
            ("causal_doc_32k_qo", False, m_3c, 1, qo1),
        )
        for tok_per_rank, chunk_sz, max_ch, seed_base, subcases in (
            (8192, 256, 128, 160, cases_8k),
            (32768, 512, 256, 180, cases_32k),
        ):
            sq_long = tok_per_rank * ws
            in_long = self._make_inputs(
                sq_long, 4, 1, 128, 128, seed_offset=seed_base + ws
            )
            doc_3 = _ranges(
                (0, sq_long // 4),
                (sq_long // 4, (3 * sq_long) // 4),
                ((3 * sq_long) // 4, sq_long),
            )
            doc_2 = _ranges((0, sq_long // 2), (sq_long // 2, sq_long))
            for sub_lbl, use_2doc, m_sub, deg_sub, env_sub in subcases:
                self._verify_parity_case(
                    f"ws{ws}_{sub_lbl}",
                    in_long,
                    doc_2 if use_2doc else doc_3,
                    m_sub,
                    chunk_sz,
                    _static_ov(deg_sub, max_ch),
                    extra_env=env_sub,
                    a2av_only=True,
                    also_run_watchdog=True,
                )

    def _check_mla_asymmetric_symm_zero_copy(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence mla_asymmetric_zero_copy ws={ws}")
        sq_mla, d_qk, d_v = 256 * ws, 192, 128
        ov3 = _static_ov(3)
        r_m = _ranges((0, sq_mla // 2), (sq_mla // 2, sq_mla))
        masks_m = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        bf16_in = self._make_inputs(sq_mla, 8, 2, d_qk, d_v, torch.bfloat16, 210 + ws)
        fp32_in = self._make_inputs(sq_mla, 8, 2, d_qk, d_v, torch.float32, 230 + ws)

        head_dim_cat_calls: list[tuple[tuple[int, ...], ...]] = []
        orig_cat = torch.cat

        def _spying_cat(tensors: Any, dim: int = 0, *args: Any, **kwargs: Any) -> Any:
            t_list = list(tensors)
            if (
                len(t_list) == 2
                and all(isinstance(t, torch.Tensor) and t.ndim == 3 for t in t_list)
                and dim in (-1, 2)
                and {int(t_list[0].size(-1)), int(t_list[1].size(-1))} == {d_qk, d_v}
            ):
                head_dim_cat_calls.append(tuple(tuple(t.shape) for t in t_list))
            return orig_cat(tensors, dim=dim, *args, **kwargs)

        sdpa_base = {"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"}
        bwd_hp = {**sdpa_base, "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1"}
        qo_hp = {**bwd_hp, "MAGI_ATTENTION_QO_COMM": "1"}
        tail_hp = {**bwd_hp, "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1"}
        ov1, ov0 = OverlapConfig(degree=1), OverlapConfig(degree=0)
        for suffix, inputs, ov_cfg, extra_env, expect_direct, steady_second in (
            ("bf16_default", bf16_in, ov3, sdpa_base, False, True),
            ("bf16_bwd_hp", bf16_in, ov3, bwd_hp, False, True),
            ("bf16_qo_comm", bf16_in, ov1, qo_hp, False, True),
            ("bf16_tail_hp", bf16_in, ov3, tail_hp, False, True),
            ("fp32_direct", fp32_in, ov3, bwd_hp, True, True),
            ("bf16_no_overlap", bf16_in, ov0, sdpa_base, False, False),
        ):
            label = f"ws{ws}_mla_sdpa_{suffix}"
            a2av_ref = self._run_dist_attn_step(
                "0", inputs, r_m, masks_m, 32, ov_cfg, extra_env=sdpa_base
            )
            torch.cat = _spying_cat  # type: ignore[assignment]
            try:
                with self._track_direct_pool_reduces() as observed_direct:
                    for is_steady in (False, True) if steady_second else (False,):
                        observed_direct.clear()
                        head_dim_cat_calls.clear()
                        symm_check = self._run_dist_attn_step(
                            "symm",
                            inputs,
                            r_m,
                            masks_m,
                            32,
                            ov_cfg,
                            extra_env=extra_env,
                            steady_no_sync_and_no_all_gather=is_steady,
                        )
                        self.assertEqual(
                            head_dim_cat_calls,
                            [],
                            msg=f"{label} called head_dim torch.cat",
                        )
                        self.assertFalse(symm_check["fuse_asymmetric_kv_on_head_dim"])
                        self.assertIsNone(
                            symm_check["mgr"].dist_attn_runtime._asym_fused_local_dkv
                        )
                        self._assert_all_symm_slots_idle()
                        if expect_direct:
                            self.assertIn(1, observed_direct, msg=label)
            finally:
                torch.cat = orig_cat  # type: ignore[assignment]

            self._assert_matches_a2av_and_reference(
                label, symm_check, a2av_ref, inputs, r_m, masks_m
            )

    def _check_multilayer_autograd_isolation_and_direct_symm_out(self) -> None:
        ws = self.world_size
        self._log(
            f"[RUNNING] symm_dist_attn_sequence multilayer_autograd_isolation ws={ws}"
        )
        sq_uneven = 256 * ws + 32
        r_u = _ranges((0, sq_uneven // 2), (sq_uneven // 2, sq_uneven))
        masks_u = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        for label, dtype, ov_cfg, extra_env, check_qo in (
            (
                f"ws{ws}_ffa_bf16_bwd_hp_uneven",
                torch.bfloat16,
                _static_ov(3),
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
        ):
            in1, in2, a2av_1, a2av_2 = self._prepare_dual_grad_runs(
                f"{label}_warmup",
                sq_uneven,
                r_u,
                masks_u,
                ov_cfg,
                extra_env,
                310 + ws,
                340 + ws,
                dtype=dtype,
                uneven_shard=True,
            )

            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **extra_env}):
                key = self._make_flex_key(
                    in1, r_u, masks_u, 32, ov_cfg, uneven_shard=True
                )
                qkv1, (lq1, lk1, lv1, ldo1) = self._dispatch_grad_inputs(in1, key)
                qkv2, (lq2, lk2, lv2, ldo2) = self._dispatch_grad_inputs(in2, key)

                with (
                    self._steady_zero_sync_and_no_all_gather(True),
                    self._track_direct_pool_reduces() as observed_direct_bufs,
                ):
                    out1, _ = calc_attn(lq1, lk1, lv1, key)
                    out2, _ = calc_attn(lq2, lk2, lv2, key)
                    self._assert_all_symm_slots_idle()

                    out2.backward(ldo2)
                    self._assert_all_symm_slots_idle()
                    snaps = tuple(
                        t.grad.detach().clone() for t in qkv2 if t.grad is not None
                    )
                    self.assertEqual(len(snaps), 3)
                    out1.backward(ldo1)
                    self._assert_all_symm_slots_idle()

                self.assertIn(1, observed_direct_bufs, msg=label)
                if check_qo:
                    self.assertIn(3, observed_direct_bufs, msg=label)
                for leaf2, snap_g in zip(qkv2, snaps):
                    assert leaf2.grad is not None
                    self.assertTrue(
                        torch.equal(leaf2.grad, snap_g),
                        msg=f"{label} layer2 grad mutated",
                    )
                self._assert_pair_grads_close(
                    label, qkv1, a2av_1, qkv2, a2av_2, is_bf16=(dtype == torch.bfloat16)
                )

        # Uneven shard where at least one rank owns 0 local tokens.
        sq_zero = 32 * (ws - 1)
        in_z = self._make_inputs(sq_zero, dtype=torch.float32, seed_offset=380 + ws)
        self._verify_parity_case(
            f"ws{ws}_uneven_zero_token_rank_sdpa_fp32",
            in_z,
            _ranges((0, sq_zero)),
            [AttnMaskType.FULL],
            32,
            OverlapConfig(degree=1),
            extra_env={
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            },
            uneven_shard=True,
            warmup_before_steady=True,
            steady=True,
        )

    def _check_astra_phase1_3_regressions(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence astra_regressions ws={ws}")
        m_2doc = [AttnMaskType.CAUSAL, AttnMaskType.FULL]

        # 1. Fix A1.7: Non-contiguous sliced MLA (K, V) views passed into calc_attn + backward.
        sq_mla, d_qk_mla, d_v_mla = 256 * ws, 192, 128
        ov_mla = _static_ov(3)
        r_mla = _ranges((0, sq_mla // 2), (sq_mla // 2, sq_mla))
        in_s = self._make_inputs(
            sq_mla, 8, 2, d_qk_mla, d_v_mla, torch.bfloat16, 410 + ws
        )
        q_s, k_s, v_s, do_s = in_s
        a2av_sliced = self._run_dist_attn_step(
            "0",
            in_s,
            r_mla,
            m_2doc,
            32,
            ov_mla,
            extra_env={"MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
        )
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            }
        ):
            key_mla = self._make_flex_key(in_s, r_mla, m_2doc, 32, ov_mla)
            q_sl_in = q_s.detach().clone().requires_grad_(True)
            kv_proj_global = (
                torch.cat([k_s, v_s], dim=-1).detach().clone().requires_grad_(True)
            )
            lk_view, lv_view = dispatch(kv_proj_global, key_mla).split(
                [d_qk_mla, d_v_mla], dim=-1
            )
            self.assertFalse(lk_view.is_contiguous() or lv_view.is_contiguous())
            out_sl, meta_sl = calc_attn(
                dispatch(q_sl_in, key_mla), lk_view, lv_view, key_mla
            )
            out_sl.backward(dispatch(do_s, key_mla))
            self._assert_all_symm_slots_idle()
            assert (
                meta_sl.lse is not None
                and q_sl_in.grad is not None
                and kv_proj_global.grad is not None
            )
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
            f"ws{ws}_mla_sliced_noncontiguous_kv",
            symm_sliced,
            a2av_sliced,
            in_s,
            r_mla,
            m_2doc,
        )

        # 2. Fix A1.8: Non-16B-per-group asymmetric MLA widths whose sum is 16B-aligned.
        sq_odd = 128 * ws
        r_odd = _ranges((0, sq_odd // 2), (sq_odd // 2, sq_odd))
        in_odd = self._make_inputs(sq_odd, 1, 1, 14, 2, torch.float32, 430 + ws)
        ov_odd = _static_ov(2)
        for hide_tail in ("0", "1"):
            symm_odd, _ = self._verify_parity_case(
                f"ws{ws}_odd_mla_14_2_fp32_sdpa_tail{hide_tail}",
                in_odd,
                r_odd,
                m_2doc,
                32,
                ov_odd,
                extra_env={
                    "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
                    "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": hide_tail,
                },
                warmup_before_steady=True,
                steady=True,
            )
            odd_rt = symm_odd["mgr"].dist_attn_runtime
            self.assertFalse(odd_rt._use_multigroup_asymmetric_kv(torch.float32))
            self.assertTrue(
                odd_rt._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )

        in_17 = self._make_inputs(sq_odd, 1, 1, 17, 23, torch.float32, 440 + ws)
        with switch_env(
            {
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa",
            }
        ):
            key_17 = self._make_flex_key(in_17, r_odd, m_2doc, 32, ov_odd)
            mgr_17 = dist_attn_runtime_dict_mgr.get(key_17)
            assert mgr_17 is not None
            rt_17 = mgr_17.dist_attn_runtime
            self.assertFalse(rt_17._use_multigroup_asymmetric_kv(torch.float32))
            self.assertTrue(rt_17._should_fuse_asymmetric_kv_on_head_dim(torch.float32))
            lq_17, lk_17, lv_17 = (dispatch(t, key_17) for t in in_17[:3])
            rt_17.ensure_symm_window_capacity(
                local_q=lq_17,
                local_k=lk_17,
                local_v=lv_17,
                global_sink=None,
                need_bwd=True,
            )
            kv_w17, kv_b17 = rt_17._fetch_remote_kv(
                local_kv=(lk_17, lv_17),
                overlap_stage=0,
                buffer_name=GrpCollBufferName.GroupCastDefault,
                zero_copy=False,
            )
            rem_k_17, rem_v_17 = kv_w17.wait_post_process(kv_b17)
            self.assertEqual((rem_k_17.shape[-1], rem_v_17.shape[-1]), (17, 23))
            self._assert_all_symm_slots_idle()

        # 3. Fix A1.3: Cross-stream sequential backwards on two non-default CUDA streams.
        sq_cs = 256 * ws
        r_cs = _ranges((0, sq_cs // 2), (sq_cs // 2, sq_cs))
        for qo_flag in ("0", "1"):
            cs_env = {
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
                "MAGI_ATTENTION_QO_COMM": qo_flag,
            }
            ov_cs = _static_ov(1 if qo_flag == "1" else 2)
            in_a, in_b, a2av_a, a2av_b = self._prepare_dual_grad_runs(
                f"ws{ws}_cross_stream_warmup_qo{qo_flag}",
                sq_cs,
                r_cs,
                m_2doc,
                ov_cs,
                cs_env,
                450 + ws,
                470 + ws,
            )

            s1, s2 = torch.cuda.Stream(device=self.device), torch.cuda.Stream(
                device=self.device
            )
            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **cs_env}):
                key_cs = self._make_flex_key(in_a, r_cs, m_2doc, 32, ov_cs)
                qkv_a, (lqa, lka, lva, ldoa) = self._dispatch_grad_inputs(in_a, key_cs)
                qkv_b, (lqb, lkb, lvb, ldob) = self._dispatch_grad_inputs(in_b, key_cs)
                cur_s = torch.cuda.current_stream(self.device)
                s1.wait_stream(cur_s)
                s2.wait_stream(cur_s)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    with self._track_direct_pool_reduces() as observed_direct:
                        with torch.cuda.stream(s1):
                            out_a, _ = calc_attn(lqa, lka, lva, key_cs)
                        with torch.cuda.stream(s2):
                            out_b, _ = calc_attn(lqb, lkb, lvb, key_cs)
                        with torch.cuda.stream(s1):
                            out_a.backward(ldoa)
                        with torch.cuda.stream(s2):
                            out_b.backward(ldob)
                finally:
                    torch.cuda.set_sync_debug_mode(0)
                cur_s.wait_stream(s1)
                cur_s.wait_stream(s2)
                torch.cuda.synchronize()
                self._assert_all_symm_slots_idle()
                self.assertIn(1, observed_direct)
                if qo_flag == "1":
                    self.assertIn(3, observed_direct)
                self._assert_pair_grads_close(
                    f"ws{ws}_cross_stream_qo{qo_flag}", qkv_a, a2av_a, qkv_b, a2av_b
                )

        # 4. Fix A1.1: SDPA_OL bf16 + bwd_hp_reduce=1 + save_tail_stage=1 with cross-rank skip divergence.
        qr_skip = AttnRanges.from_ranges(
            [[0, 512], *[[512 * r, 512 * (r + 1)] for r in range(1, ws)]]
        )
        kr_skip = AttnRanges.from_ranges(
            [[512, 1024], *[[512 * r, 512 * (r + 1)] for r in range(1, ws)]]
        )
        in_sk = self._make_inputs(512 * ws, 64, 64, 128, 128, torch.bfloat16, 490 + ws)
        skip_common = {
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
            "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
        }
        with self._track_direct_pool_reduces() as observed_skip_direct:
            symm_skip, _ = self._verify_parity_case(
                f"ws{ws}_sdpa_ol_bf16_tail_hp_asym_skip",
                in_sk,
                qr_skip,
                [AttnMaskType.FULL] * ws,
                512,
                _static_ov(1),
                k_ranges=kr_skip,
                extra_env={**skip_common, "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol"},
                a2av_env={**skip_common, "MAGI_ATTENTION_KERNEL_BACKEND": "ffa"},
                a2av_only=True,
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
                len({bool(rs[st]) for rs in all_rank_skips}) == 2
                for st in range(len(local_skips))
            ),
            msg=f"Expected cross-rank bwd skip divergence, got {all_rank_skips}",
        )

    def _verify_no_overlap_bwd_skip_divergence(
        self,
        case_name: str,
        nh: int,
        seed_offset: int,
        extra_flags: dict[str, str],
        cp_mesh: DeviceMesh | None = None,
    ) -> None:
        ws = self.world_size
        in_n = self._make_inputs(
            512 * ws, nh, nh, 128, 128, torch.bfloat16, seed_offset
        )
        common = {
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_MIN_CHUNKS_PER_RANK": "1",
            **extra_flags,
        }
        symm_nsk, _ = self._verify_parity_case(
            case_name,
            in_n,
            _ranges((0, 512)),
            [AttnMaskType.FULL],
            512,
            OverlapConfig(degree=0),
            k_ranges=_ranges((512, 1024)),
            extra_env={**common, "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol"},
            a2av_env={**common, "MAGI_ATTENTION_KERNEL_BACKEND": "ffa"},
            cp_mesh=cp_mesh,
            a2av_only=True,
            allow_neginf_lse=True,
        )
        merged = symm_nsk["mgr"].dist_attn_runtime.calc_meta.merged_attn_arg
        assert merged is not None
        all_skips: list[Any] = [None] * ws
        dist.all_gather_object(
            all_skips, bool(merged.can_skip(is_bwd=True)), group=self.process_group
        )
        self.assertEqual(len(set(all_skips)), 2, msg=f"{all_skips=}")

    def _check_hier_symm_dist_attn_sequence(self) -> None:
        ws = self.world_size
        mesh_shapes = {2: [(1, 2)], 4: [(2, 2)], 6: [(3, 2)], 8: [(2, 4), (4, 2)]}[ws]
        self._log(
            f"[RUNNING] symm_dist_attn_sequence hier_symm ws={ws} meshes={mesh_shapes}"
        )
        self._reset_symm_state()

        ov_d2, ov_d1, ov_no = _static_ov(2), _static_ov(1), OverlapConfig(degree=0)
        hier_base = {"MAGI_ATTENTION_HIERARCHICAL_COMM": "1"}

        for inter_sz, intra_sz in mesh_shapes:
            cp_mesh = init_device_mesh(
                device_type="cuda",
                mesh_shape=(inter_sz, intra_sz),
                mesh_dim_names=("inter", "intra"),
            )
            intra_grp = cp_mesh.get_group("intra")
            tag = f"ws{ws}_mesh{inter_sz}x{intra_sz}"
            try:
                sq = 256 * ws
                in_base = self._make_inputs(sq, seed_offset=600 + ws * 10 + inter_sz)
                r_sq = _ranges((0, sq))
                masks = [AttnMaskType.CAUSAL]
                bwd_hp1 = {"MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1"}

                def _hier_case(
                    suffix: str,
                    flags: dict[str, str],
                    *,
                    inp: _Inputs = in_base,
                    rng: AttnRanges = r_sq,
                    m_t: list[AttnMaskType] = masks,
                    ov: OverlapConfig = ov_d2,
                    **kw: Any,
                ) -> dict[str, Any]:
                    return self._verify_parity_case(
                        f"{tag}_{suffix}",
                        inp,
                        rng,
                        m_t,
                        64,
                        ov,
                        extra_env={**hier_base, **flags},
                        cp_mesh=cp_mesh,
                        **kw,
                    )[0]

                for hp_flag in ("1", "0"):
                    _hier_case(
                        f"hp{hp_flag}",
                        {
                            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": hp_flag,
                            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "0",
                        },
                        warmup_before_steady=True,
                        steady=True,
                    )

                symm_tail = _hier_case(
                    "tail_reduce",
                    {**bwd_hp1, "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1"},
                )
                self.assertTrue(symm_tail["save_tail_stage"])

                sq_un = 256 * ws + 37
                in_un = self._make_inputs(sq_un, seed_offset=640 + ws * 10 + inter_sz)
                _hier_case(
                    "uneven_shard",
                    bwd_hp1,
                    inp=in_un,
                    rng=_ranges((0, sq_un)),
                    m_t=[AttnMaskType.FULL],
                    ov=ov_d1,
                    uneven_shard=True,
                )

                in_mla = self._make_inputs(
                    sq, d_qk=192, d_v=128, seed_offset=680 + ws * 10 + inter_sz
                )
                symm_mla = _hier_case(
                    "mla_asym",
                    {**bwd_hp1, "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa"},
                    inp=in_mla,
                    a2av_only=True,
                )
                self.assertTrue(symm_mla["fuse_asymmetric_kv_on_head_dim"])

                det_flags = {**bwd_hp1, "MAGI_ATTENTION_DETERMINISTIC_MODE": "1"}
                self._verify_deterministic_runs(
                    tag,
                    2,
                    in_base,
                    r_sq,
                    masks,
                    ov_d2,
                    {**hier_base, **det_flags},
                    cp_mesh=cp_mesh,
                )
                _hier_case("no_overlap_det", det_flags, ov=ov_no)

                if ws >= 4:
                    self._verify_no_overlap_bwd_skip_divergence(
                        f"{tag}_no_overlap_sdpa_ol_bf16_bwd_skip",
                        16,
                        720 + ws * 10 + inter_sz,
                        hier_base,
                        cp_mesh=cp_mesh,
                    )
            finally:
                self._reset_symm_state(intra_grp)
                if intra_grp in getattr(self, "_hier_intra_groups", []):
                    self._hier_intra_groups.remove(intra_grp)

    def _check_astra_phase2_regressions(self) -> None:
        ws = self.world_size
        self._log(f"[RUNNING] symm_dist_attn_sequence astra_phase2_regressions ws={ws}")

        # Fix A2.7: Rank 0 passes requires_grad=False while peers pass requires_grad=True.
        rg_env = {
            "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
        }
        for ov_cfg in (OverlapConfig(degree=0), _static_ov(1)):
            sq_rg = 128 * ws
            in_rg = self._make_inputs(
                sq_rg, seed_offset=520 + ws + (ov_cfg.degree or 0)
            )
            r_rg = _ranges((0, sq_rg))
            a2av_rg = self._run_dist_attn_step(
                "0", in_rg, r_rg, [AttnMaskType.FULL], 32, ov_cfg, extra_env=rg_env
            )
            self._reset_symm_state()

            with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm", **rg_env}):
                key_rg = self._make_flex_key(
                    in_rg, r_rg, [AttnMaskType.FULL], 32, ov_cfg
                )
                req_grad = self.rank != 0
                lq_rg, lk_rg, lv_rg = (
                    dispatch(t, key_rg).detach().clone().requires_grad_(req_grad)
                    for t in in_rg[:3]
                )
                with torch.enable_grad():
                    out_rg, _ = calc_attn(lq_rg, lk_rg, lv_rg, key_rg)
                self.assertEqual(out_rg.requires_grad, req_grad)
                self._assert_all_symm_slots_idle()
                dist.barrier(self.process_group, device_ids=[self.device.index])

            symm_rg = self._run_dist_attn_step(
                "symm",
                in_rg,
                r_rg,
                [AttnMaskType.FULL],
                32,
                ov_cfg,
                extra_env=rg_env,
                steady_no_sync_and_no_all_gather=True,
            )
            self._assert_matches_a2av_only(
                f"ws{ws}_need_bwd_mixed_requires_grad_deg{ov_cfg.degree}",
                symm_rg,
                a2av_rg,
            )

        # Fix A2.1 (1D symm): no_overlap SDPA_OL bf16 bwd_hp_reduce=1 skip divergence (>= 8 MiB).
        if ws >= 4:
            self._verify_no_overlap_bwd_skip_divergence(
                f"ws{ws}_no_overlap_sdpa_ol_bf16_bwd_skip", 64, 550 + ws, {}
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
    @with_comms
    def test_symm_dist_attn_sequence(self) -> None:
        self._run_full_symm_sequence_suite()


class TestGrpCollSymmSequenceWs2(TestGrpCollSymmSequenceWs1):
    _world_size = 2


class TestGrpCollSymmSequenceWs3(TestGrpCollSymmSequenceWs1):
    _world_size = 3


class TestGrpCollSymmSequenceWs4(TestGrpCollSymmSequenceWs1):
    _world_size = 4


class TestGrpCollSymmSequenceWs5(TestGrpCollSymmSequenceWs1):
    _world_size = 5


class TestGrpCollSymmSequenceWs6(TestGrpCollSymmSequenceWs1):
    _world_size = 6


class TestGrpCollSymmSequenceWs7(TestGrpCollSymmSequenceWs1):
    _world_size = 7


class TestGrpCollSymmSequenceWs8(TestGrpCollSymmSequenceWs1):
    _world_size = 8


if __name__ == "__main__":
    run_tests()
