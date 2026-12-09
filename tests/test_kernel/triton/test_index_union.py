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

import torch

from magi_attention.kernel.triton.index_union import (
    RaggedIndexUnionLayout,
    compact_index_union,
    grouped_index_union,
    ragged_index_union,
)
from magi_attention.testing import assert_equal


class TestIndexUnion(unittest.TestCase):
    @staticmethod
    def _indices(values: list) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def _check_rows(
        self, result: tuple[torch.Tensor, torch.Tensor], expected: list[list[int]]
    ) -> None:
        indices, lengths = result
        width = indices.shape[-1]
        assert_equal(
            indices[0],
            self._indices([row + [-1] * (width - len(row)) for row in expected]),
        )
        assert_equal(lengths[:, 0], self._indices([len(row) for row in expected]))

    def test_compact_union(self) -> None:
        out = torch.empty((2, 8), dtype=torch.int32, device="cuda")
        lengths = torch.empty_like(out[:, :1])
        self._check_rows(
            compact_index_union(
                selected=self._indices([[[2, -1, 1]], [[-1, -1, -1]]]),
                runs=self._indices([[[16, 2, 3], [23, 1, 5]], [[21, 1, 3], [0, 0, 0]]]),
                offset=7,
                max_run_length=2,
                out=out,
                lens=lengths,
            ),
            [[9, 8, 16, 17, 23], [21]],
        )

    def test_ragged_union(self) -> None:
        shared = self._indices([1, -1, 4, 2, 3, 1, 6])
        first = shared[:4].view(2, 1, 2)
        second = shared[4:].view(1, 1, 3)
        layout = RaggedIndexUnionLayout(
            runs=self._indices([17, 2, 2, 13, 1, 2, 28, 1, 3]),
            samples=self._indices([[0, 10, 0, 1, 2], [2, 20, 6, 1, 3]]),
            pool_indptr=self._indices([0, 1, 2]),
            pool_specs=self._indices([[2, 0, 0], [3, 4, 1]]),
            block_width=4096,
        )
        out = torch.empty((3, 8), dtype=torch.int32, device="cuda")
        lengths = torch.empty_like(out[:, :1])
        self._check_rows(
            ragged_index_union(
                selected=shared,
                layout=layout,
                pools=(first, second),
                seqlen_k=48,
                sort_indices=True,
                out=out,
                lens=lengths,
            ),
            [[11, 17, 18], [12, 13, 14], [22, 24, 27, 28]],
        )

    def test_grouped_union_preserves_padding_with_pool_offsets(self) -> None:
        out = torch.empty((2, 8), dtype=torch.int32, device="cuda")
        lengths = torch.empty_like(out[:, :1])
        self._check_rows(
            grouped_index_union(
                pools=(
                    self._indices([[[1, -1, 4], [2, -1, 3]]]),
                    self._indices([[[1, -1], [2, -1]]]),
                ),
                tables=(self._indices([[[17, 2, 5]]]),),
                kv_starts=(10,),
                row_starts=(0, 2),
                pool_starts=((0, 12),),
                kv_heads=2,
                seqlen_k=64,
                max_run_length=2,
                sort_indices=True,
                out=out,
                lens=lengths,
            ),
            [[11, 14, 17, 18, 23], [76, 77, 81, 82, 88]],
        )

    def test_wide_ragged_union(self) -> None:
        width = 16_385
        shared = torch.arange(3, width + 3, dtype=torch.int32, device="cuda")
        layout = RaggedIndexUnionLayout(
            runs=self._indices([0, 3, width]),
            samples=self._indices([[0, 0, 0, 1, width]]),
            pool_indptr=self._indices([0, 1]),
            pool_specs=self._indices([[width, 0, 0]]),
            block_width=32_768,
        )
        out = torch.empty((1, width + 4), dtype=torch.int32, device="cuda")
        lengths = torch.empty_like(out[:, :1])
        indices, lengths = ragged_index_union(
            selected=shared,
            layout=layout,
            pools=(shared.view(1, 1, -1),),
            seqlen_k=20_000,
            sort_indices=True,
            out=out,
            lens=lengths,
        )
        expected = torch.arange(width + 4, dtype=torch.int32, device="cuda")
        expected[-1] = -1
        assert_equal(indices.flatten(), expected)
        assert_equal(lengths, self._indices([[width + 3]]))


if __name__ == "__main__":
    unittest.main()
