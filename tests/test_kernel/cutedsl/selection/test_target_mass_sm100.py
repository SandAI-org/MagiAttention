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

"""Selected-key attention mass on Blackwell."""

import unittest
from unittest import TestCase

import torch

from magi_attention.functional.selection import selected_target_mass
from magi_attention.kernel.triton.selection.target_mass import (
    triton_selected_target_mass,
)
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_close
from magi_attention.utils.arch import is_sm

_IS_BLACKWELL = is_sm(100, 103)
if _IS_BLACKWELL:
    from magi_attention.kernel.cutedsl.selection.target_mass_sm100 import (
        selected_target_mass_sm100,
        selected_target_mass_sm100_supported,
    )


def _inputs(C, M, H, G, S, K, p_valid=0.8, h_alloc=None):
    dev = torch.device("cuda", torch.cuda.current_device())
    # h_alloc > H: q is a head slice of a wider tensor (non-contiguous view)
    q = torch.randn(C, M, h_alloc or H, 128, device=dev, dtype=torch.bfloat16)
    q = q[:, :, :H]
    k = torch.randn(S, G, 128, device=dev, dtype=torch.bfloat16)
    valid = torch.rand(C, M, device=dev) < p_valid
    valid[0] = False
    idx = torch.randint(0, S, (C, G, K), device=dev)
    return q, valid, k, idx


def _triton(q, valid, k, idx):
    return triton_selected_target_mass(q, valid, k, idx)


@unittest.skipUnless(_IS_BLACKWELL, "the CuTe-DSL target-mass kernel needs Blackwell")
class TestSelectedTargetMassSm100(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @parameterize(
        "shape",
        [
            # C, M, H, G, S, K
            (4, 128, 1, 1, 4096, 512),  # full 128-row tile, K % 256 == 0
            (4, 128, 3, 3, 4096, 384),  # one head per group, G > 1
            (5, 16, 8, 1, 4096, 300),  # hpg * M = 128, ragged K
            (3, 15, 1, 1, 1000, 77),  # partial tile, K < one key tile
            (3, 64, 4, 2, 1000, 1000),  # hpg = 2
            (200, 128, 1, 1, 8192, 256),  # more (tile, group) items than SMs
        ],
    )
    def test_matches_triton_and_eager(self, shape):
        q, valid, k, idx = _inputs(*shape)
        self.assertTrue(selected_target_mass_sm100_supported(q, k, idx))
        out = selected_target_mass_sm100(q, valid, k, idx)
        self.assertTrue(torch.all(out[0] == 0))
        # Reduce the per-query softmax over valid tokens and the heads sharing a key.
        groups = idx.shape[1]
        query = q.unflatten(2, (groups, -1))
        keys = k[idx, torch.arange(groups, device=k.device)[None, :, None]]
        logits = torch.einsum("cmghd,cgkd->cmghk", query, keys)
        probs = (logits.float() * q.shape[-1] ** -0.5).softmax(-1)
        mass = (probs * valid[:, :, None, None, None]).sum((1, 3))
        for ref in (_triton(q, valid, k, idx), mass):
            assert_close(out, ref, atol=1e-5, rtol=1e-5)

    def test_head_slice_view(self):
        q, valid, k, idx = _inputs(6, 128, 3, 3, 4096, 512, h_alloc=6)
        self.assertFalse(q.is_contiguous())
        out = selected_target_mass(q, valid, k, idx)
        assert_close(out, _triton(q, valid, k, idx), atol=1e-5, rtol=1e-5)
