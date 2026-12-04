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
from collections.abc import Callable
from functools import partial

import torch

from magi_attention.common.enum import FFABackend
from magi_attention.functional import flex_flash_attn_func as _ffa_func
from magi_attention.functional import flex_flash_attn_func as native_ffa
from magi_attention.functional._flex_flash_attn_jit import get_ffa_uri
from magi_attention.testing import assert_close
from magi_attention.testing.cutedsl_utils import is_sm100_family
from magi_attention.utils.arch import is_hopper

cutedsl_ffa = partial(_ffa_func, ffa_backend=FFABackend.CUTEDSL)


class TestNativeFFABackwardCache(unittest.TestCase):
    def test_dlse_backward_has_its_own_artifact_name(self) -> None:
        artifact_name = partial(
            get_ffa_uri,
            arch_sm_num="90",
            head_dim=64,
            compute_dtype=torch.bfloat16,
            softcap=False,
            disable_atomic_reduction=True,
            disable_dq_atomic_reduction=False,
            deterministic=False,
            kblock_m=None,
            kblock_n=None,
            range_merge=False,
            swap_ab=False,
            pack_gqa=False,
            cat_gqa=False,
            pack_gqa_factor=1,
            block_sparse=False,
            index_sparse=False,
            bwd_inner_loop_k=False,
            profile_mode=False,
            return_max_logits=False,
        )

        self.assertEqual(
            artifact_name(direction="fwd", output_dtype=torch.bfloat16),
            "flex_flash_attn_sm_90_fwd_64hd_compute_bfloat16_out_bfloat16",
        )
        self.assertEqual(
            artifact_name(
                direction="bwd",
                output_dtype=None,
                dq_dtype=torch.bfloat16,
                dkv_dtype=torch.bfloat16,
            ),
            "flex_flash_attn_sm_90_bwd_dlse_64hd_compute_bfloat16_dq_bfloat16_dkv_bfloat16",
        )


class _LSEGradientChecks(unittest.TestCase):
    def check_lse_gradient(
        self,
        ffa: Callable,
        *,
        use_sink: bool,
        include_out_gradient: bool,
    ) -> None:
        generator = torch.Generator(device="cuda").manual_seed(90)

        def samples(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.randn(*shape, dtype=dtype, device="cuda", generator=generator)

        inputs = [samples(33, 2, 64), samples(47, 2, 64), samples(47, 2, 64)]
        if use_sink:
            inputs.append(samples(3, 2, dtype=torch.float32))
        actual = [tensor.detach().requires_grad_() for tensor in inputs]
        expected = [tensor.detach().float().requires_grad_() for tensor in inputs]
        q_ranges = torch.tensor([[0, 33]], dtype=torch.int32, device="cuda")
        k_ranges = torch.tensor([[0, 47]], dtype=torch.int32, device="cuda")
        out, meta = ffa(
            *actual[:3],
            sink=actual[3] if use_sink else None,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            lse_requires_grad=True,
        )
        self.assertTrue(meta.lse.requires_grad)
        scores = torch.einsum("qhd,khd->qhk", expected[0], expected[1]) / 8.0
        if use_sink:
            sinks = expected[3].transpose(0, 1).unsqueeze(0).expand(33, -1, -1)
            scores = torch.cat((scores, sinks), dim=-1)
        ref_lse = scores.logsumexp(dim=-1)
        ref_out = torch.einsum(
            "qhk,khd->qhd", scores.softmax(dim=-1)[..., :47], expected[2]
        )
        # sum() supplies an expanded, non-contiguous dLSE. Without an output
        # edge the backward must still update Q, K and any sink logits.
        if include_out_gradient:
            dout = samples(33, 2, 64)
            (out.mul(dout).sum() + meta.lse.sum()).backward()
            (ref_out.mul(dout.float()).sum() + ref_lse.sum()).backward()
        else:
            meta.lse.sum().backward()
            ref_lse.sum().backward()
        for got, ref in zip(actual, expected, strict=True):
            grad = ref.grad if ref.grad is not None else torch.zeros_like(ref)
            assert_close(got.grad.float(), grad, atol=4e-3, rtol=2e-2)


@unittest.skipUnless(
    is_sm100_family(), "requires the SM100-family CuTeDSL range backend"
)
class TestCuTeDSLLSEGrad(_LSEGradientChecks):
    def test_lse_only_with_sink(self) -> None:
        self.check_lse_gradient(cutedsl_ffa, use_sink=True, include_out_gradient=False)

    def test_output_and_lse_with_sink(self) -> None:
        self.check_lse_gradient(cutedsl_ffa, use_sink=True, include_out_gradient=True)


@unittest.skipUnless(is_hopper(), "requires Hopper native FFA")
class TestNativeLSEGrad(_LSEGradientChecks):
    def test_lse_only_with_sink(self) -> None:
        self.check_lse_gradient(native_ffa, use_sink=True, include_out_gradient=False)

    def test_output_and_lse_with_sink(self) -> None:
        self.check_lse_gradient(
            native_ffa,
            use_sink=True,
            include_out_gradient=True,
        )

    def test_separate_backward_ranges_with_lse_gradient(self) -> None:
        self.check_lse_gradient(
            partial(
                native_ffa,
                bwd_q_ranges=torch.tensor(
                    [[0, 33], [0, 33]], dtype=torch.int32, device="cuda"
                ),
                bwd_k_ranges=torch.tensor(
                    [[0, 23], [23, 47]], dtype=torch.int32, device="cuda"
                ),
                range_merge=True,
            ),
            use_sink=True,
            include_out_gradient=True,
        )


if __name__ == "__main__":
    unittest.main()
