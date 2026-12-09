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

"""Test selected-key targets and row-wise KL derivatives."""

import unittest

import torch

from magi_attention.functional.indexer_kl import (
    IndexedDotProductPanels,
    KLTargetBackend,
    build_selected_key_kl_target,
    normalize_kl_target_,
    selected_kl_loss_and_score_grad,
    varlen_indexed_dot_product_backward,
)
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_close
from magi_attention.utils.arch import is_blackwell


class TestIndexerKL(unittest.TestCase):
    def test_cpu_auto_uses_reference(self):
        q = torch.randn(2, 3, 4, 16)
        valid = torch.tensor([[True, False, True], [False, False, False]])
        k = torch.randn(8, 2, 16)
        idx = torch.randint(8, (2, 2, 4))
        queries = q.view(2, 3, 2, 2, 16)
        keys = k[idx, torch.arange(2)[None, :, None]]
        logits = torch.einsum("cmghd,cgkd->cmghk", queries, keys) * 16**-0.5
        expected = (logits.softmax(-1) * valid[:, :, None, None, None]).sum((1, 3))

        assert_close(
            build_selected_key_kl_target(q, valid, k, idx, normalize=False), expected
        )
        with self.assertRaisesRegex(ValueError, "needs CUDA"):
            build_selected_key_kl_target(q, valid, k, idx, backend="triton")

    @parameterize("device", ["cpu", "cuda"])
    def test_fixed_width_loss_and_grad(self, device: str) -> None:
        logits = torch.randn(2, 83, device=device)
        target = torch.rand_like(logits)
        target[0].zero_()
        expected_target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        normalized = target.clone()
        normalize_kl_target_(normalized)
        assert_close(normalized, expected_target)

        loss, grad = selected_kl_loss_and_score_grad(logits, normalized)
        reused_loss, reused_grad = selected_kl_loss_and_score_grad(
            logits, target, normalize_target=True, out_score_grad=target
        )
        self.assertIs(reused_grad, target)
        logq = logits.log_softmax(dim=-1)
        expected_loss = (normalized * (normalized.clamp_min(1e-30).log() - logq)).sum(
            -1
        )
        expected_grad = logq.exp() * normalized.sum(-1, keepdim=True) - normalized
        assert_close(loss, expected_loss)
        assert_close(grad, expected_grad)
        assert_close(reused_loss, loss)
        assert_close(reused_grad, grad)

    @parameterize("backend", ["auto", "triton"])
    def test_varlen_target_with_key_offsets(self, backend: str) -> None:
        queries = torch.randn(2, 3, 4, 128, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(32, 2, 128, device=queries.device, dtype=queries.dtype)
        valid = torch.tensor(
            [[True, False, True], [False, False, False]], device=queries.device
        )
        widths = (3, 7, 4, 8)
        bases = (0, 5, 2, 11)
        offsets = torch.tensor(
            [0, 3, 10, 14, 22], dtype=torch.int32, device=queries.device
        )
        indices = torch.cat(
            [torch.arange(n, dtype=torch.int32, device=queries.device) for n in widths]
        )
        output = build_selected_key_kl_target(
            queries,
            valid,
            keys,
            indices,
            normalize=False,
            backend=backend,
            row_offsets=offsets,
            max_width=max(widths),
            key_offsets=torch.tensor(bases, dtype=torch.int32, device=queries.device),
        )
        expected = []
        for row, (n, base) in enumerate(zip(widths, bases, strict=True)):
            c, g = divmod(row, 2)
            ids = base + torch.arange(n, device=queries.device).view(1, 1, n)
            expected.append(
                build_selected_key_kl_target(
                    queries[c : c + 1, :, 2 * g : 2 * g + 2],
                    valid[c : c + 1],
                    keys[:, g : g + 1],
                    ids,
                    backend="torch",
                    normalize=False,
                ).flatten()
            )
        assert_close(output, torch.cat(expected), atol=1e-5, rtol=1e-5)

    @parameterize("backend", ["auto", "triton"])
    def test_varlen_indexed_feature_gradients(self, backend: str) -> None:
        generator = torch.Generator(device="cuda").manual_seed(631)

        def metadata(values: list[int] | list[list[int]]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device="cuda")

        # Rows 0, 1 participate in two panels, and row 2 in a shorter group.
        width, features = 2304, 128
        query = torch.randn((3, features), device="cuda", generator=generator)
        key = torch.randn((3, width, features), device="cuda", generator=generator)
        grad = torch.randn(9, device="cuda", generator=generator)
        indices = metadata([0, 1280, width, 2, width + 5, 10, 127, 1210, 2255])
        offsets = metadata([0, 3, 5, 9])
        panel_rows = metadata([0, 1, 0, 1, 2])
        panels = IndexedDotProductPanels(
            query_rows=panel_rows,
            panel_indices=metadata([0, 0, 1, 1, 2]),
            key_offsets=metadata([0, width, 0]),
            query_indptr=metadata([0, 2, 4, 5]),
            row_groups=metadata([0, 0, 1]),
            row_group_starts=metadata([0, 0, 2]),
            group_panel_ranges=metadata([[0, 2, 2], [4, 1, 1]]),
        )
        key_storage = key.clone()
        dq, dk = varlen_indexed_dot_product_backward(
            grad,
            indices,
            query,
            key_storage,
            row_offsets=offsets,
            panels=panels,
            max_selected_keys=4,
            columns_per_chunk=1152,
            out_key_grad=key_storage,
            max_query_rows=2,
            backend=backend,
        )
        expected_q, expected_k = torch.zeros_like(query), torch.zeros_like(key)
        for row, (start, stop) in enumerate(((0, 3), (3, 5), (5, 9))):
            col = indices[start:stop].long()
            panel = col // width if row < 2 else torch.full_like(col, 2)
            col = col % width
            expected_q[row] = (grad[start:stop, None] * key[panel, col]).sum(0)
            expected_k[panel, col] += grad[start:stop, None] * query[row]
        assert_close(dq, expected_q, rtol=2e-3, atol=5e-3)
        assert_close(dk, expected_k, rtol=2e-3, atol=5e-3)

    @parameterize("widths", [(3, 9), (65_537, 17)])
    def test_varlen_loss_reuses_target(self, widths: tuple[int, int]) -> None:
        first, second = widths
        logits = torch.randn(first + second, device="cuda")
        target = torch.rand_like(logits)
        offsets = torch.tensor(
            [0, first, first + second], device=logits.device, dtype=torch.int32
        )
        expected_losses, expected_grads = [], []
        for scores, mass in zip(
            logits.split(widths), target.split(widths), strict=True
        ):
            p = mass / mass.sum()
            logq = scores.log_softmax(dim=-1)
            expected_losses.append((p * (p.clamp_min(1e-30).log() - logq)).sum())
            expected_grads.append(logq.exp() * p.sum() - p)
        losses, grads = selected_kl_loss_and_score_grad(
            logits,
            target,
            row_offsets=offsets,
            max_width=max(widths),
            normalize_target=True,
            out_score_grad=target,
        )
        self.assertIs(grads, target)
        assert_close(losses, torch.stack(expected_losses), atol=1e-5, rtol=1e-5)
        assert_close(grads, torch.cat(expected_grads), atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(is_blackwell(), "requires Blackwell")
    def test_normalizes_grouped_and_per_head_targets(self):
        torch.manual_seed(42)
        q = torch.randn(4, 32, 4, 128, device="cuda", dtype=torch.bfloat16)
        valid = torch.rand(4, 32, device=q.device) < 0.8
        valid[0] = False
        k = torch.randn(2048, 2, 128, device=q.device, dtype=q.dtype)
        idx = torch.randint(2048, (4, 2, 256), device=q.device)
        # per-head keys and fp16 have no CuTe-DSL path: the Triton kernel runs
        k_per_head = torch.randn(2048, 4, 128, device=q.device, dtype=q.dtype)
        cases: tuple[tuple[torch.Tensor, torch.Tensor, KLTargetBackend], ...] = (
            (q, k, "cutedsl"),
            (q, k_per_head, "triton"),
            (q.half(), k.half(), "triton"),
        )
        for qq, kk, backend in cases:
            got = build_selected_key_kl_target(qq, valid, kk, idx)
            ref = build_selected_key_kl_target(
                qq, valid, kk, idx, backend="torch", normalize=False
            )
            ref = ref / ref.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            assert_close(got, ref, atol=1e-5, rtol=1e-4)
            self.assertTrue(
                torch.equal(
                    got,
                    build_selected_key_kl_target(qq, valid, kk, idx, backend=backend),
                )
            )
            assert_close(
                build_selected_key_kl_target(qq, valid, kk, idx, backend="torch"), ref
            )

        with self.assertRaisesRegex(ValueError, "does not support"):
            build_selected_key_kl_target(
                q.half(), valid, k.half(), idx, backend="cutedsl"
            )


if __name__ == "__main__":
    unittest.main()
