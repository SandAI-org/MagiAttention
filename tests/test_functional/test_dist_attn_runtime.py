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

import unittest
from types import SimpleNamespace
from unittest import TestCase, mock

import torch

from magi_attention.common import AttnMaskType, AttnRanges
from magi_attention.common.enum import (
    MagiAttentionKernelBackend,
    MagiAttentionPrecision,
)
from magi_attention.config import DistAttnConfig
from magi_attention.dist_attn_runtime_mgr import (
    check_flag_comb,
    init_dist_attn_runtime_key,
)
from magi_attention.functional import dist_attn
from magi_attention.functional import dist_attn_runtime as dist_attn_runtime_mod
from magi_attention.functional.dist_attn import DistAttnFunc
from magi_attention.functional.dist_attn_runtime import DistAttnRuntime
from magi_attention.meta.collection.calc_meta import AttnArg
from magi_attention.testing import assert_equal, parameterize
from magi_attention.testing.utils import switch_env
from magi_attention.utils.arch import is_blackwell


class TestRuntimeForwardChecks(TestCase):
    def test_invalid_options_fail_before_communication_or_kernel_setup(self):
        cases = (
            ("FA4", dict(backend=MagiAttentionKernelBackend.FA4, max_logits=True)),
            ("attn sink", dict(flatten=True, sink=torch.empty(0))),
            ("return_max_logits", dict(flatten=True, max_logits=True)),
            ("overlap_degree", dict(no_overlap=True, degree=2)),
            ("qo_comm", dict(no_overlap=True, qo=True)),
        )
        for reason, options in cases:
            runtime = object.__new__(DistAttnRuntime)
            runtime.no_overlap = options.get("no_overlap", False)
            runtime.skip_comm = False
            runtime.overlap_degree = options.get("degree", 1)
            with (
                self.subTest(reason=reason),
                mock.patch.object(
                    DistAttnRuntime,
                    "kernel_backend",
                    new_callable=mock.PropertyMock,
                    return_value=options.get("backend", MagiAttentionKernelBackend.FFA),
                ),
                mock.patch.object(
                    DistAttnRuntime,
                    "flatten_head_groups",
                    new_callable=mock.PropertyMock,
                    return_value=options.get("flatten", False),
                ),
                mock.patch.object(
                    DistAttnRuntime,
                    "enable_qo_comm",
                    new_callable=mock.PropertyMock,
                    return_value=options.get("qo", False),
                ),
                mock.patch.object(dist_attn, "create_kernel_barrier") as barrier,
                mock.patch.object(
                    DistAttnFunc, "_no_overlap_forward"
                ) as no_overlap_forward,
                mock.patch.object(runtime, "get_curr_q_kv_and_fetch_next") as fetch,
            ):
                with self.assertRaisesRegex(AssertionError, reason):
                    DistAttnFunc.forward(
                        None,
                        None,
                        None,
                        None,
                        options.get("sink"),
                        runtime,
                        return_max_logits=options.get("max_logits", False),
                    )
                barrier.assert_not_called()
                no_overlap_forward.assert_not_called()
                fetch.assert_not_called()

    def test_supported_options_and_single_rank_no_overlap_are_allowed(self):
        runtime = object.__new__(DistAttnRuntime)
        runtime.no_overlap, runtime.skip_comm, runtime.overlap_degree = True, True, 0
        with (
            mock.patch.object(
                DistAttnRuntime,
                "kernel_backend",
                new_callable=mock.PropertyMock,
                return_value=MagiAttentionKernelBackend.FFA,
            ),
            mock.patch.object(
                DistAttnRuntime,
                "flatten_head_groups",
                new_callable=mock.PropertyMock,
                return_value=False,
            ),
        ):
            runtime._check_forward_args(None, return_max_logits=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_symm_contiguous_misaligned_inputs_are_aligned_at_forward_and_backward(
        self,
    ) -> None:
        tokens, nh, hd = 4, 2, 16
        # storage[1:].view(...) produces a contiguous CUDA tensor whose data_ptr() % 16 != 0.
        raw_q = torch.randn(tokens * nh * hd + 1, dtype=torch.bfloat16, device="cuda")
        raw_k = torch.randn(tokens * nh * hd + 1, dtype=torch.bfloat16, device="cuda")
        raw_v = torch.randn(tokens * nh * hd + 1, dtype=torch.bfloat16, device="cuda")
        raw_do = torch.randn(tokens * nh * hd + 1, dtype=torch.bfloat16, device="cuda")
        bad_q = raw_q[1:].view(tokens, nh, hd)
        bad_k = raw_k[1:].view(tokens, nh, hd)
        bad_v = raw_v[1:].view(tokens, nh, hd)
        bad_do = raw_do[1:].view(tokens, nh, hd)
        for t in (bad_q, bad_k, bad_v, bad_do):
            self.assertTrue(t.is_contiguous())
            self.assertNotEqual(t.data_ptr() % 16, 0)

        for use_symm, use_hier_symm in ((True, False), (False, True)):
            runtime = object.__new__(DistAttnRuntime)
            runtime.no_overlap = True
            runtime.skip_comm = False
            runtime.overlap_degree = 1
            captured: dict[str, torch.Tensor] = {}

            def _capture_no_overlap_fwd(*_args, **kwargs):
                captured["fwd_q"] = kwargs["local_q"]
                captured["fwd_k"] = kwargs["local_k"]
                captured["fwd_v"] = kwargs["local_v"]
                return bad_q.clone(), torch.empty(0), None

            def _capture_no_overlap_bwd(_ctx, grad_output, *_args):
                captured["bwd_do"] = grad_output
                return (None,) * 9

            ctx_obj = SimpleNamespace(dist_attn_runtime=runtime)
            with (
                mock.patch.object(
                    DistAttnRuntime,
                    "use_symm_grpcoll",
                    new_callable=mock.PropertyMock,
                    return_value=use_symm,
                ),
                mock.patch.object(
                    DistAttnRuntime,
                    "use_hier_symm_grpcoll",
                    new_callable=mock.PropertyMock,
                    return_value=use_hier_symm,
                ),
                mock.patch.object(runtime, "_check_forward_args"),
                mock.patch.object(
                    runtime, "ensure_symm_window_capacity"
                ) as mock_presize,
                mock.patch.object(
                    DistAttnFunc,
                    "_no_overlap_forward",
                    side_effect=_capture_no_overlap_fwd,
                ),
                mock.patch.object(
                    DistAttnFunc,
                    "_no_overlap_backward",
                    side_effect=_capture_no_overlap_bwd,
                ),
            ):
                DistAttnFunc.forward(ctx_obj, bad_q, bad_k, bad_v, None, runtime)
                presize_kw = mock_presize.call_args.kwargs
                for name in ("local_q", "local_k", "local_v"):
                    t_norm = presize_kw[name]
                    self.assertTrue(t_norm.is_contiguous())
                    self.assertEqual(t_norm.data_ptr() % 16, 0)
                for name in ("fwd_q", "fwd_k", "fwd_v"):
                    t_fwd = captured[name]
                    self.assertTrue(t_fwd.is_contiguous())
                    self.assertEqual(t_fwd.data_ptr() % 16, 0)

                DistAttnFunc.backward(ctx_obj, bad_do)
                self.assertTrue(captured["bwd_do"].is_contiguous())
                self.assertEqual(captured["bwd_do"].data_ptr() % 16, 0)

                # Already 16-byte aligned inputs stay zero-copy.
                aligned_q = bad_q.clone()
                self.assertEqual(aligned_q.data_ptr() % 16, 0)
                DistAttnFunc.forward(ctx_obj, aligned_q, bad_k, bad_v, None, runtime)
                self.assertIs(captured["fwd_q"], aligned_q)


class TestRuntimeNvtxLabels(TestCase):
    def test_attention_labels_preserve_full_reproducible_ranges(self):
        arg = object.__new__(AttnArg)
        arg.q_ranges = AttnRanges.from_ranges([[0, 16], [32, 48]])
        arg.k_ranges = AttnRanges.from_ranges([[0, 64], [0, 64]])
        arg.q_ranges_bwd = AttnRanges.from_ranges([[32, 48], [0, 16]])
        arg.k_ranges_bwd = AttnRanges.from_ranges([[0, 64], [0, 64]])
        arg.total_area = 2048
        self.assertIn(
            "attn/fwd | area=2,048 | ranges=2 | q_ranges=[0:16,32:48]",
            arg.get_nvtx_event_name(),
        )
        self.assertIn(
            "attn/bwd | area=2,048 | ranges=2 | q_ranges=[32:48,0:16]",
            arg.get_nvtx_event_name(is_bwd=True),
        )
        arg.q_ranges = AttnRanges.from_ranges([[i, i + 1] for i in range(20)])
        message = arg.get_nvtx_event_name()
        fields = dict(field.split("=", 1) for field in message.split(" | ")[1:])
        self.assertEqual(
            [
                list(map(int, bounds.split(":")))
                for bounds in fields["q_ranges"][1:-1].split(",")
            ],
            [[i, i + 1] for i in range(20)],
        )
        self.assertEqual(
            [
                list(map(int, bounds.split(":")))
                for bounds in fields["k_ranges"][1:-1].split(",")
            ],
            [[0, 64], [0, 64]],
        )

    def test_collective_label_counts_tuple_payload_and_lse(self):
        runtime = object.__new__(DistAttnRuntime)
        # Different K/V widths exercise tuple payload accounting.
        k = torch.empty(16, 2, 8, dtype=torch.bfloat16)
        v = torch.empty(16, 2, 4, dtype=torch.bfloat16)
        lse = torch.empty(16, 2, dtype=torch.float32)
        label = runtime._grpcoll_nvtx_event_name(
            "group_cast",
            input=(k, v),
            output=(k, v),
            comm_tokens=4,
            rdma_tokens=2,
            input_lse=lse,
            output_lse=lse,
        )
        self.assertIn("bytes=224 | rdma=112", label)
        self.assertIn("16x2x8:bfloat16, 16x2x4:bfloat16", label)
        self.assertIn("lse=[16x2:float32", label)
        fused = torch.empty(48, 2, 8, dtype=torch.bfloat16)
        self.assertIn(
            "bytes=128",
            runtime._grpcoll_nvtx_event_name(
                "group_reduce",
                input=fused,
                output=fused,
                comm_tokens=4,
            ),
        )


class TestAttentionPrecision(TestCase):
    def test_casts_preserve_gradients_output_dtype_and_metadata(self):
        for precision in (
            None,
            MagiAttentionPrecision.BF16,
            MagiAttentionPrecision.FP16,
            MagiAttentionPrecision.FP64,
        ):
            with self.subTest(precision=precision):
                inputs = [
                    torch.ones(2, 1, 4, dtype=torch.float32, requires_grad=True)
                    for _ in range(3)
                ]
                sink = torch.zeros(2, dtype=torch.float32)
                lse = torch.zeros(2, dtype=torch.float32)
                max_logits = torch.ones(1, dtype=torch.float32)
                runtime = mock.Mock(kernel_backend=MagiAttentionKernelBackend.SDPA)
                compute_dtype = (
                    torch.float32 if precision is None else precision.to_torch_dtype()
                )

                def apply(q, k, v, passed_sink, *args):
                    self.assertEqual((q.dtype, k.dtype, v.dtype), (compute_dtype,) * 3)
                    self.assertIs(passed_sink, sink)
                    if precision is None:
                        for value, original in zip((q, k, v), inputs):
                            self.assertIs(value, original)
                    return q + k + v, lse, max_logits

                with (
                    mock.patch.object(
                        dist_attn.env.general, "precision", return_value=precision
                    ),
                    mock.patch.object(DistAttnFunc, "apply", side_effect=apply),
                ):
                    out, meta = dist_attn.dist_attn_func(
                        *inputs, runtime, sink=sink, return_max_logits=True
                    )
                self.assertEqual(out.dtype, torch.float32)
                self.assertIs(meta.lse, lse)
                self.assertIs(meta.max_logits, max_logits)
                assert_equal(out, torch.full_like(inputs[0], 3))
                for grad in torch.autograd.grad(out.sum(), inputs):
                    assert_equal(grad, torch.ones_like(inputs[0]))

    def test_invalid_precision_fails_before_apply(self):
        value = torch.ones(2, 1, 4, dtype=torch.float16)
        runtime = mock.Mock(kernel_backend=MagiAttentionKernelBackend.FFA)
        with (
            mock.patch.object(
                dist_attn.env.general,
                "precision",
                return_value=MagiAttentionPrecision.FP32,
            ),
            mock.patch.object(DistAttnFunc, "apply") as apply,
        ):
            with self.assertRaisesRegex(AssertionError, "not supported"):
                dist_attn.dist_attn_func(value, value, value, runtime)
            apply.assert_not_called()

    def test_attention_exception_propagates_without_output_or_global_state_changes(
        self,
    ):
        value = torch.ones(2, 1, 4, dtype=torch.float32)
        default_dtype = torch.get_default_dtype()
        runtime = mock.Mock(kernel_backend=MagiAttentionKernelBackend.SDPA)
        with (
            mock.patch.object(
                dist_attn.env.general,
                "precision",
                return_value=MagiAttentionPrecision.BF16,
            ),
            mock.patch.object(
                DistAttnFunc, "apply", side_effect=RuntimeError("attention failed")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "attention failed"):
                dist_attn.dist_attn_func(value, value, value, runtime)
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(torch.get_default_dtype(), default_dtype)


class TestCheckFlagComb(unittest.TestCase):
    """Environment flag combinations that ``check_flag_comb`` validates before
    a dist-attn runtime is built; no device work."""

    _BASE_FLAGS = {
        "MAGI_ATTENTION_DETERMINISTIC_MODE": "0",
        "MAGI_ATTENTION_HIERARCHICAL_COMM": "0",
        "MAGI_ATTENTION_NATIVE_GRPCOLL": "0",
        "MAGI_ATTENTION_QO_COMM": "0",
        "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "0",
        "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0",
        "MAGI_ATTENTION_CATGQA": "0",
        "MAGI_ATTENTION_BWD_PACK_FACTOR": "1",
    }

    @parameterize("backend", ["sdpa", "sdpa_ol", "fa4"])
    def test_bwd_pack_factor_requires_cutedsl(self, backend: str):
        flags = {**self._BASE_FLAGS, "MAGI_ATTENTION_KERNEL_BACKEND": backend}
        with switch_env({**flags, "MAGI_ATTENTION_BWD_PACK_FACTOR": "1"}):
            check_flag_comb()
        with switch_env({**flags, "MAGI_ATTENTION_BWD_PACK_FACTOR": "4"}):
            with self.assertRaisesRegex(
                AssertionError, "MAGI_ATTENTION_BWD_PACK_FACTOR > 1 requires"
            ):
                check_flag_comb()

    @unittest.skipUnless(is_blackwell(), "requires Blackwell")
    def test_bwd_pack_factor_rejects_cat_gqa(self):
        flags = {
            **self._BASE_FLAGS,
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_FFA_BACKEND": "cutedsl",
            "MAGI_ATTENTION_CATGQA": "1",
        }
        with switch_env({**flags, "MAGI_ATTENTION_BWD_PACK_FACTOR": "1"}):
            check_flag_comb()
        with switch_env({**flags, "MAGI_ATTENTION_BWD_PACK_FACTOR": "2"}):
            with self.assertRaisesRegex(AssertionError, "MAGI_ATTENTION_CATGQA=1"):
                check_flag_comb()

    def test_hierarchical_comm_flag_combinations(self):
        base = {
            **self._BASE_FLAGS,
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        }
        with switch_env({**base, "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            check_flag_comb()
        with switch_env({**base, "MAGI_ATTENTION_NATIVE_GRPCOLL": "1"}):
            with self.assertRaisesRegex(
                AssertionError,
                "Hierarchical comm is not compatible with native grpcoll V1",
            ):
                check_flag_comb()
        with switch_env(
            {
                **base,
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            }
        ):
            with self.assertRaisesRegex(AssertionError, "CUDA_DEVICE_MAX_CONNECTIONS"):
                check_flag_comb()
        with switch_env(
            {
                **base,
                "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
                "MAGI_ATTENTION_QO_COMM": "1",
            }
        ):
            with self.assertRaisesRegex(AssertionError, "qo comm"):
                check_flag_comb()


class TestSymmDirectGradPolicy(unittest.TestCase):
    def _make_runtime(
        self,
        *,
        is_asymmetric_kv: bool = False,
        head_dim: int = 128,
        head_dim_v: int | None = None,
        num_heads_kv: int = 2,
        skip_comm: bool = False,
        no_overlap: bool = False,
        overlap_degree: int = 2,
        det_arg_kv: bool = False,
        det_arg_qo: bool = False,
    ) -> DistAttnRuntime:
        rt = object.__new__(DistAttnRuntime)
        rt.is_asymmetric_kv = is_asymmetric_kv
        rt.skip_comm = skip_comm
        rt.no_overlap = no_overlap
        rt.overlap_degree = overlap_degree
        rt.comm_meta = SimpleNamespace(  # type: ignore[assignment]
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            num_heads_kv=num_heads_kv,
            kv_group_collective_args_list=[
                SimpleNamespace(deterministic=det_arg_kv)
                for _ in range(max(1, overlap_degree))
            ],
            qo_group_collective_args_list=[
                SimpleNamespace(deterministic=det_arg_qo)
                for _ in range(max(1, overlap_degree))
            ],
        )
        return rt

    def test_fuse_asymmetric_kv_on_head_dim_gated_by_symm_grpcoll(self):
        asym_rt = self._make_runtime(
            is_asymmetric_kv=True, head_dim=192, head_dim_v=128, num_heads_kv=2
        )
        odd_asym_rt = self._make_runtime(
            is_asymmetric_kv=True, head_dim=17, head_dim_v=23, num_heads_kv=1
        )
        symm_rt = self._make_runtime(is_asymmetric_kv=False)
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "0"}):
            self.assertTrue(asym_rt.fuse_asymmetric_kv_on_head_dim)
            self.assertTrue(
                asym_rt._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )
            self.assertFalse(symm_rt.fuse_asymmetric_kv_on_head_dim)
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "1"}):
            self.assertTrue(asym_rt.fuse_asymmetric_kv_on_head_dim)
            self.assertTrue(
                asym_rt._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )
            self.assertFalse(symm_rt.fuse_asymmetric_kv_on_head_dim)
        with switch_env({"MAGI_ATTENTION_NATIVE_GRPCOLL": "symm"}):
            self.assertFalse(asym_rt.fuse_asymmetric_kv_on_head_dim)
            self.assertTrue(asym_rt._use_multigroup_asymmetric_kv(torch.bfloat16))
            self.assertFalse(
                asym_rt._should_fuse_asymmetric_kv_on_head_dim(torch.bfloat16)
            )
            self.assertFalse(odd_asym_rt._use_multigroup_asymmetric_kv(torch.float32))
            self.assertTrue(
                odd_asym_rt._should_fuse_asymmetric_kv_on_head_dim(torch.float32)
            )
            self.assertFalse(symm_rt.fuse_asymmetric_kv_on_head_dim)

    def test_resolve_symm_direct_grad_dtype_matrix(self):
        rt = self._make_runtime()
        base_env = {
            "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_QO_COMM": "1",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_DETERMINISTIC_MODE": "0",
            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "0",
        }
        with switch_env(base_env):
            self.assertEqual(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True),
                torch.float32,
            )
            self.assertEqual(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=False),
                torch.float32,
            )
        with switch_env({**base_env, "MAGI_ATTENTION_QO_COMM": "0"}):
            self.assertIsNone(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=False)
            )
        with switch_env(
            {**base_env, "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0"}
        ):
            self.assertIsNone(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
        with switch_env(
            {
                **base_env,
                "MAGI_ATTENTION_KERNEL_BACKEND": "fa4",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0",
            }
        ):
            fa4_rt = self._make_runtime()
            self.assertEqual(
                fa4_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True),
                torch.bfloat16,
            )
        with switch_env(
            {
                **base_env,
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
                "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "0",
            }
        ):
            sdpa_rt = self._make_runtime()
            self.assertIsNone(
                sdpa_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
            self.assertEqual(
                sdpa_rt._resolve_symm_direct_grad_dtype(torch.float32, is_dkv=True),
                torch.float32,
            )
        with switch_env(
            {
                **base_env,
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
                "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "1",
            }
        ):
            self.assertIsNone(
                sdpa_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
            self.assertEqual(
                sdpa_rt._resolve_symm_direct_grad_dtype(torch.float32, is_dkv=True),
                torch.float32,
            )
        odd_asym_rt = self._make_runtime(
            is_asymmetric_kv=True, head_dim=17, head_dim_v=23, num_heads_kv=1
        )
        with switch_env(
            {
                **base_env,
                "MAGI_ATTENTION_KERNEL_BACKEND": "sdpa_ol",
            }
        ):
            self.assertIsNone(
                odd_asym_rt._resolve_symm_direct_grad_dtype(torch.float32, is_dkv=True)
            )
        with switch_env({**base_env, "MAGI_ATTENTION_DETERMINISTIC_MODE": "1"}):
            self.assertIsNone(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
        det_rt = self._make_runtime(det_arg_kv=True)
        with switch_env(base_env):
            self.assertIsNone(
                det_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
            self.assertEqual(
                det_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=False),
                torch.float32,
            )
        for bad_rt in (
            self._make_runtime(skip_comm=True),
            self._make_runtime(no_overlap=True),
            self._make_runtime(overlap_degree=0),
        ):
            with switch_env(base_env):
                self.assertIsNone(
                    bad_rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
                )

    def test_hierarchical_symm_runtime_flags_and_sm_margins(self):
        rt = self._make_runtime(
            is_asymmetric_kv=True, head_dim=192, head_dim_v=128, num_heads_kv=2
        )
        hier_env = {
            "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
            "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_QO_COMM": "0",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            "MAGI_ATTENTION_DETERMINISTIC_MODE": "0",
            "MAGI_ATTENTION_BWD_HIDE_TAIL_REDUCE": "0",
        }
        with switch_env(hier_env):
            self.assertTrue(rt.is_hier_comm)
            self.assertTrue(rt.use_hier_symm_grpcoll)
            self.assertFalse(rt.use_native_grpcoll)
            self.assertFalse(rt.use_symm_grpcoll)
            self.assertTrue(rt.fuse_asymmetric_kv_on_head_dim)
            self.assertTrue(rt._should_fuse_asymmetric_kv_on_head_dim(torch.bfloat16))
            self.assertIsNone(
                rt._resolve_symm_direct_grad_dtype(torch.bfloat16, is_dkv=True)
            )
            self.assertGreater(rt.fwd_sm_margin, 0)
            self.assertGreater(rt.bwd_sm_margin, 0)
            self.assertTrue(rt.prefetch_stage_by_stage)
            self.assertFalse(rt.bwd_local_dkv_lp_init)

        with switch_env(
            {
                **hier_env,
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0",
                "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "0",
            }
        ):
            self.assertTrue(rt.bwd_local_dkv_lp_init)
            self.assertFalse(rt.fwd_local_out_lp_init)
            self.assertFalse(rt.bwd_local_dq_lp_init)

    def test_runtime_key_distinguishes_hp_reduce_flags(self):
        base = {
            **TestCheckFlagComb._BASE_FLAGS,
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
            "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
            "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        }
        q_r = AttnRanges.from_ranges([[0, 128]])
        k_r = AttnRanges.from_ranges([[0, 128]])
        fake_pg = object()
        key_args = dict(
            q_ranges=q_r,
            k_ranges=k_r,
            attn_mask_type=[AttnMaskType.FULL],
            total_seqlen_q=128,
            total_seqlen_k=128,
            num_heads_q=8,
            num_heads_kv=2,
            head_dim=128,
            pad_size=0,
            chunk_size=64,
            cp_group=fake_pg,
            cp_mesh=None,
            dist_attn_config=DistAttnConfig(),
        )
        with switch_env(
            {
                **base,
                "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "0",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            }
        ):
            k_bwd_hp = init_dist_attn_runtime_key(**key_args)  # type: ignore[arg-type]
        with switch_env(
            {
                **base,
                "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "0",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "0",
            }
        ):
            k_bwd_lp = init_dist_attn_runtime_key(**key_args)  # type: ignore[arg-type]
        with switch_env(
            {
                **base,
                "MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE": "1",
                "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
            }
        ):
            k_fwd_hp = init_dist_attn_runtime_key(**key_args)  # type: ignore[arg-type]

        self.assertNotEqual(k_bwd_hp, k_bwd_lp)
        self.assertNotEqual(hash(k_bwd_hp), hash(k_bwd_lp))
        self.assertNotEqual(k_bwd_hp, k_fwd_hp)
        self.assertNotEqual(hash(k_bwd_hp), hash(k_fwd_hp))

    def test_hier_symm_omits_kernel_barrier_for_comm_calls(self):
        rt = self._make_runtime(
            is_asymmetric_kv=False, head_dim=128, head_dim_v=128, num_heads_kv=2
        )
        rt.concat_kv = True
        rt.concat_dkv = True
        rt.cp_group_gc = object()  # type: ignore[assignment]
        rt.cp_group_gr = rt.cp_group_gc
        arg_stub = SimpleNamespace(
            to_group_cast_args=lambda: {"dummy": True},
            to_group_reduce_args=lambda: {"dummy": True},
            group_cast_comm_tokens=8,
            group_reduce_comm_tokens=8,
            deterministic=False,
        )
        rt.comm_meta = SimpleNamespace(  # type: ignore[assignment]
            head_dim=128,
            head_dim_v=None,
            num_heads_kv=2,
            num_remote_kv_tokens_per_stage=[8, 8],
            num_remote_qo_tokens_per_stage=[8, 8],
            kv_group_collective_args_list=[arg_stub, arg_stub],
            qo_group_collective_args_list=[arg_stub, arg_stub],
            out_lse_group_collective_args_list=[arg_stub, arg_stub],
        )
        dummy_kb = object()
        t_kv = torch.zeros((8, 2, 128), dtype=torch.bfloat16)
        t_q = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
        t_lse = torch.zeros((4, 8), dtype=torch.float32)

        hier_env = {
            **TestCheckFlagComb._BASE_FLAGS,
            "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
            "MAGI_ATTENTION_HIERARCHICAL_COMM": "1",
            "MAGI_ATTENTION_NATIVE_GRPCOLL": "symm",
            "MAGI_ATTENTION_QO_COMM": "0",
            "MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE": "1",
        }
        with (
            switch_env(hier_env),
            mock.patch.object(dist_attn_runtime_mod, "group_cast") as m_gc,
            mock.patch.object(dist_attn_runtime_mod, "group_reduce") as m_gr,
        ):
            m_gc.return_value = SimpleNamespace(post_process_fn=lambda x: x)
            m_gr.return_value = SimpleNamespace(post_process_fn=lambda x: x)
            rt._fetch_remote_kv(
                local_kv=t_kv,
                overlap_stage=0,
                kernel_barrier=dummy_kb,  # type: ignore[arg-type]
            )
            rt._reduce_partial_dkv(
                partial_remote_dkv=t_kv.float(),
                partial_local_dkv=t_kv.float(),
                ref_remote_dkv=t_kv,
                overlap_stage=0,
                kernel_barrier=dummy_kb,  # type: ignore[arg-type]
            )
            self.assertIsNone(m_gc.call_args.kwargs["kernel_barrier"])
            self.assertIsNone(m_gr.call_args.kwargs["kernel_barrier"])

        with (
            switch_env(
                {
                    **TestCheckFlagComb._BASE_FLAGS,
                    "MAGI_ATTENTION_KERNEL_BACKEND": "ffa",
                    "MAGI_ATTENTION_HIERARCHICAL_COMM": "0",
                    "MAGI_ATTENTION_NATIVE_GRPCOLL": "0",
                    "MAGI_ATTENTION_QO_COMM": "1",
                }
            ),
            mock.patch.object(dist_attn_runtime_mod, "group_cast") as m_gc,
            mock.patch.object(dist_attn_runtime_mod, "group_reduce") as m_gr,
        ):
            m_gc.return_value = SimpleNamespace(post_process_fn=lambda x: x)
            m_gr.return_value = SimpleNamespace(post_process_fn=lambda x: x)
            rt._fetch_remote_q(
                local_q=t_q,
                overlap_stage=0,
                kernel_barrier=dummy_kb,  # type: ignore[arg-type]
            )
            rt._reduce_partial_out_lse(
                partial_remote_out=t_q,
                partial_remote_lse=t_lse,
                partial_local_out=t_q,
                partial_local_lse=t_lse,
                ref_remote_out=t_q,
                overlap_stage=0,
                kernel_barrier=dummy_kb,  # type: ignore[arg-type]
            )
            rt._reduce_partial_dq(
                partial_remote_dq=t_q,
                partial_local_dq=t_q,
                ref_remote_dq=t_q,
                overlap_stage=0,
                kernel_barrier=dummy_kb,  # type: ignore[arg-type]
            )
            self.assertIsNone(m_gc.call_args.kwargs["kernel_barrier"])
            for call in m_gr.call_args_list:
                self.assertIsNone(call.kwargs["kernel_barrier"])


if __name__ == "__main__":
    unittest.main()
