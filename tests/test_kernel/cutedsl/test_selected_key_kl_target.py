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

"""Check selected-key KL targets against grouped softmax."""

import unittest

import torch

from magi_attention.kernel.cutedsl.selected_key_kl_target_sm100 import (
    selected_key_kl_target_sm100,
    supports_selected_key_kl_target_sm100,
)
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_close
from magi_attention.utils.arch import is_blackwell


def _inputs(
    clusters: int,
    queries: int,
    heads: int,
    groups: int,
    keys: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = torch.device("cuda", torch.cuda.current_device())
    q = torch.randn(clusters, queries, heads, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(keys, groups, 128, device=dev, dtype=torch.bfloat16)
    valid = torch.rand(clusters, queries, device=dev) < 0.8
    valid[0] = False
    idx = torch.randint(0, keys, (clusters, groups, width), device=dev)
    return q, valid, k, idx


def _reference(
    q: torch.Tensor, valid: torch.Tensor, k: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """Sum the selected-key softmax over valid queries and query heads."""
    groups = idx.shape[1]
    query = q.unflatten(2, (groups, -1))
    keys = k[idx, torch.arange(groups, device=k.device)[None, :, None]]
    logits = torch.einsum("cmghd,cgkd->cmghk", query, keys)
    probs = (logits.float() * q.shape[-1] ** -0.5).softmax(-1)

    return (probs * valid[:, :, None, None, None]).sum((1, 3))


@unittest.skipUnless(is_blackwell(), "requires Blackwell")
class TestSelectedKeyKLTargetSm100(unittest.TestCase):
    def setUp(self) -> None:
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
    def test_matches_reference(
        self, shape: tuple[int, int, int, int, int, int]
    ) -> None:
        q, valid, k, idx = _inputs(*shape)
        self.assertTrue(supports_selected_key_kl_target_sm100(q, k, idx))
        out = selected_key_kl_target_sm100(q, valid, k, idx)
        self.assertTrue(torch.all(out[0] == 0))
        assert_close(out, _reference(q, valid, k, idx), atol=1e-5, rtol=1e-5)

    def test_ragged_indices_with_key_bases(self) -> None:
        q, valid, k, _ = _inputs(2, 32, 2, 1, 1024, 1)
        valid[0, 0] = True
        row_indices = (
            torch.arange(91, device=q.device, dtype=torch.int32),
            torch.arange(129, device=q.device, dtype=torch.int32),
        )
        key_bases = (17, 503)
        indices = torch.cat(row_indices).view(1, 1, -1)
        offsets = torch.tensor([0, 91, 220], device=q.device, dtype=torch.int32)
        bases = torch.tensor(key_bases, device=q.device, dtype=torch.int32)

        out = selected_key_kl_target_sm100(
            q, valid, k, indices, row_offsets=offsets, max_width=129, key_bases=bases
        )

        expected = [
            _reference(
                q[row : row + 1], valid[row : row + 1], k, (idx + base).view(1, 1, -1)
            ).flatten()
            for row, (idx, base) in enumerate(zip(row_indices, key_bases))
        ]
        assert_close(out.flatten(), torch.cat(expected), atol=1e-5, rtol=1e-5)

    def test_noncontiguous_query_heads(self) -> None:
        q, valid, k, idx = _inputs(6, 128, 6, 3, 4096, 512)
        q = q[:, :, :3]
        self.assertFalse(q.is_contiguous())
        self.assertTrue(supports_selected_key_kl_target_sm100(q, k, idx))

        out = selected_key_kl_target_sm100(q, valid, k, idx)
        assert_close(out, _reference(q, valid, k, idx), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
