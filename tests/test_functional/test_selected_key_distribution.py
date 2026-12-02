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

"""Check normalization of the attention target used by the tile indexer."""

import unittest
from unittest import TestCase

import torch

from magi_attention.testing import assert_close
from magi_attention.utils.arch import is_blackwell

# isort: split
from magi_attention.functional.selection import (
    selected_key_distribution,
    selected_key_mass_reference,
)


@unittest.skipUnless(is_blackwell(), "checks Blackwell target dispatch")
class TestTileIndexerTarget(TestCase):
    def test_normalizes_grouped_and_per_head_targets(self):
        torch.manual_seed(42)
        q = torch.randn(4, 32, 4, 128, device="cuda", dtype=torch.bfloat16)
        valid = torch.rand(4, 32, device=q.device) < 0.8
        valid[0] = False
        k = torch.randn(2048, 2, 128, device=q.device, dtype=q.dtype)
        idx = torch.randint(2048, (4, 2, 256), device=q.device)
        # per-head keys and fp16 have no CuTe-DSL path: the Triton kernel runs
        k_per_head = torch.randn(2048, 4, 128, device=q.device, dtype=q.dtype)
        for qq, kk in ((q, k), (q, k_per_head), (q.half(), k.half())):
            got = selected_key_distribution(qq, valid, kk, idx)
            ref = selected_key_mass_reference(qq, valid, kk, idx)
            ref = ref / ref.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            assert_close(got, ref, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
