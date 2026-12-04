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

"""Test feature derivatives of selected dot products."""

import unittest

import torch

from magi_attention.functional.indexed_dot_product import (
    IndexedDotProductPanels,
    indexed_dot_product_backward,
    indexed_dot_product_query_grad,
    varlen_indexed_dot_product_backward,
)
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_equal
from magi_attention.utils.arch import is_blackwell


class TestIndexedDotProduct(unittest.TestCase):
    def test_fixed_width_with_repeated_indices(self) -> None:
        device = torch.device("cuda")
        queries = (
            torch.randint(-3, 4, (3, 2, 32), device=device).float().requires_grad_()
        )
        keys = torch.randint(-3, 4, (9, 2, 32), device=device).float().requires_grad_()
        indices = torch.tensor([[0, 4, 4], [2, 3, 8]], device=device).expand(3, -1, -1)
        scores = torch.einsum("rgf,kgf->rgk", queries, keys).gather(-1, indices)
        score_grad = torch.randint(-3, 4, scores.shape, device=device).float()
        expected_query, expected_key = torch.autograd.grad(
            scores, (queries, keys), score_grad
        )

        actual_query, actual_key = indexed_dot_product_backward(
            score_grad, indices, queries, keys, rows_per_chunk=2
        )
        assert_equal(actual_query, expected_query)
        assert_equal(actual_key, expected_key.transpose(0, 1))
        query_only = indexed_dot_product_query_grad(
            score_grad, indices, keys.bfloat16()
        )
        assert_equal(query_only, expected_query)

    @unittest.skipUnless(is_blackwell(), "requires Blackwell grouped matmul")
    @parameterize("stream_features", [False, True])
    def test_varlen_panel_stripes_reuse_key_output(self, stream_features: bool) -> None:
        device = torch.device("cuda")

        def metadata(values: list[int] | list[list[int]]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device=device)

        queries = torch.randint(-3, 4, (3, 32), device=device).float()
        keys = torch.randint(-3, 4, (3, 128, 32), device=device).float()
        selections = ([0, 65, 131], [7, 127, 178], [2, 44])
        score_grad = torch.tensor(
            [1, 3, -2, 2, 4, 1, -3, 2], device=device, dtype=torch.float32
        )
        indices = metadata([index for row in selections for index in row])
        row_offsets = metadata([0, 3, 6, 8])
        row_info = metadata([[0, 0], [0, 0], [1, 2]])
        panels = IndexedDotProductPanels(
            query_rows=metadata([0, 1, 0, 1, 2]),
            panel_indices=metadata([0, 0, 1, 1, 2]),
            key_offsets=metadata([[0, 0], [0, 128], [0, 0]])[:, 1],
            query_indptr=metadata([0, 2, 4, 5]),
            row_groups=row_info[:, 0],
            row_group_starts=row_info[:, 1],
            group_panel_ranges=metadata([[0, 2, 2], [4, 1, 1]]),
        )
        expected_query = torch.zeros_like(queries)
        expected_key = torch.zeros_like(keys)
        start = 0
        for row, selected in enumerate(selections):
            for index in selected:
                panel, column = divmod(index, 128)
                panel += 2 if row == 2 else 0
                expected_query[row] += score_grad[start] * keys[panel, column]
                expected_key[panel, column] += score_grad[start] * queries[row]
                start += 1

        def load_stripe(first: int, end: int) -> torch.Tensor:
            return keys[:, first:end]

        output = (
            torch.empty_like(keys, dtype=torch.bfloat16) if stream_features else keys
        )
        query_grad, key_grad = varlen_indexed_dot_product_backward(
            score_grad,
            indices,
            queries,
            load_stripe if stream_features else keys,
            row_offsets=row_offsets,
            panels=panels,
            max_selected_keys=3,
            columns_per_chunk=64,
            out_key_grad=output,
        )
        self.assertIs(key_grad, output)
        assert_equal(query_grad, expected_query)
        assert_equal(key_grad, expected_key.to(key_grad.dtype))


if __name__ == "__main__":
    unittest.main()
