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

"""Test radix selection and Top-K from thresholded or queued scores."""

import unittest
from itertools import product

import torch

from magi_attention.kernel.cutedsl.candidate_topk import (
    row_kth_largest,
    select_topk_from_candidates,
    select_topk_from_queued_scores,
)
from magi_attention.kernel.cutedsl.radix_topk import radix_topk
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_close, assert_equal

_shapes = [
    # (batch, n, k)
    (1, 64, 8),
    (1, 256, 32),
    (2, 1024, 64),
    (4, 4096, 256),
    (8, 8192, 512),
    (4, 32000, 256),
    (2, 65536, 1024),
    (1, 100000, 5000),
    # Multi-CTA rows (n > SMEM capacity), including batches larger than the
    # number of CTA groups so each group loops over several rows.
    (2, 300000, 30000),
    (40, 300000, 3072),
    # Row lengths that are not a multiple of the 16-byte vector width.
    (3, 7, 3),
    (2, 1001, 100),
    (2, 300001, 3000),
]

_dtypes = [torch.float32, torch.float16, torch.bfloat16]

_cases = list(product(_shapes, _dtypes))

_tie_cases = list(product([(4, 4096, 256), (3, 300000, 30000)], _dtypes))


def _verify_topk_indices(x: torch.Tensor, k: int, indices: torch.Tensor) -> None:
    """Assert that *indices* identify the correct top-k elements of *x*."""
    ref_values = torch.topk(x, k, dim=-1, sorted=True).values.float()
    gathered = (
        torch.gather(x.float(), -1, indices.long()).sort(dim=-1, descending=True).values
    )
    assert_close(
        gathered,
        ref_values,
        atol=1e-5,
        rtol=1e-5,
        test_case="radix_topk values",
    )


def _lowest_index_topk_ref(x: torch.Tensor, k: int) -> torch.Tensor:
    """Ascending top-k indices where ties at the k-th value keep the lowest indices."""
    kth = torch.topk(x, k, dim=-1).values[..., -1:]
    gt = x > kth
    eq = x == kth
    need_eq = k - gt.sum(dim=-1, keepdim=True)
    selected = gt | (eq & (eq.cumsum(dim=-1) <= need_eq))
    return selected.nonzero()[:, -1].view(*x.shape[:-1], k)


class TestRadixTopK(unittest.TestCase):
    @parameterize("case", _cases)
    def test_values(self, case: tuple[tuple[int, int, int], torch.dtype]) -> None:
        (batch, n, k), dtype = case

        generator = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randn(batch, n, dtype=dtype, device="cuda", generator=generator)

        indices = radix_topk(x, k, sorted=False)
        _verify_topk_indices(x, k, indices)
        self.assertTrue(
            bool((indices[:, 1:] > indices[:, :-1]).all()),
            "rows not strictly ascending",
        )
        assert_equal(indices, radix_topk(x, k), test_case="radix_topk default args")
        indices_i32 = radix_topk(x, k, out_dtype=torch.int32)
        self.assertEqual(indices_i32.dtype, torch.int32)
        assert_equal(
            indices_i32.long(),
            indices,
            test_case="radix_topk int32 indices",
        )

    @parameterize("case", _tie_cases)
    def test_ties(self, case: tuple[tuple[int, int, int], torch.dtype]) -> None:
        """Heavy ties at the pivot: the kernel must keep the lowest tied indices."""
        (batch, n, k), dtype = case

        generator = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randint(0, 16, (batch, n), device="cuda", generator=generator).to(
            dtype
        )

        indices = radix_topk(x, k)
        assert_equal(
            indices,
            _lowest_index_topk_ref(x, k),
            test_case="radix_topk lowest-index ties",
        )

    @parameterize("dtype", _dtypes)
    def test_misaligned_base(self, dtype: torch.dtype) -> None:
        """A contiguous view that starts one element into its storage."""
        batch, n, k = 4, 4096, 256

        generator = torch.Generator(device="cuda").manual_seed(42)
        storage = torch.randn(
            batch * n + 1, dtype=dtype, device="cuda", generator=generator
        )
        x = storage[1:].view(batch, n)
        self.assertTrue(x.data_ptr() % 16)

        _verify_topk_indices(x, k, radix_topk(x, k))

    @parameterize("dtype", _dtypes)
    def test_concurrent_streams(self, dtype: torch.dtype) -> None:
        """Multi-CTA launches overlapping on two streams must not share gstate."""
        batch, n, k = 4, 300000, 3000
        num_iters = 20

        generator = torch.Generator(device="cuda").manual_seed(42)
        inputs = [
            torch.randn(batch, n, dtype=dtype, device="cuda", generator=generator)
            for _ in range(2)
        ]
        refs = [_lowest_index_topk_ref(x, k) for x in inputs]
        # JIT-compile before the timed window below.
        radix_topk(inputs[0], k)

        main_stream = torch.cuda.current_stream()
        streams = [torch.cuda.Stream() for _ in range(2)]
        outputs: list[list[torch.Tensor]] = [[], []]
        # Hold both streams until every launch is queued so the kernels overlap.
        torch.cuda._sleep(100_000_000)
        for s in streams:
            s.wait_stream(main_stream)
        for _ in range(num_iters):
            for i, s in enumerate(streams):
                with torch.cuda.stream(s):
                    outputs[i].append(radix_topk(inputs[i], k))
        for s in streams:
            main_stream.wait_stream(s)
        torch.cuda.synchronize()

        for i in range(2):
            for out in outputs[i]:
                assert_equal(
                    out, refs[i], test_case=f"radix_topk concurrent stream {i}"
                )

    def test_restores_batch_dimensions(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randn(3, 2, 64, device="cuda", generator=generator).transpose(0, 1)
        indices = radix_topk(x, 8)

        self.assertEqual(indices.shape, (2, 3, 8))
        _verify_topk_indices(x, 8, indices)

    def test_rejects_sorted(self) -> None:
        x = torch.randn(2, 1024, device="cuda")
        with self.assertRaises(ValueError):
            radix_topk(x, 8, sorted=True)


class TestCandidateTopK(unittest.TestCase):
    def test_row_kth_largest(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(42)
        scores = torch.randn(5, 193, device="cuda", generator=generator)
        expected = scores.topk(9).values[:, -1].contiguous()

        exact = row_kth_largest(scores, m=9, lanes=512)
        upper_bits = row_kth_largest(scores, m=9, lanes=512, passes=2)

        assert_equal(exact, expected)
        self.assertTrue(bool((upper_bits <= expected).all()))

    def test_candidates_and_queued_scores(self) -> None:
        k, cap = 4, 1024
        scores = torch.tensor(
            [[7, -1, 5, 13, 0, 3, 1, 6], [2, 9, -8, 8, 3, 0, 4, 2]],
            dtype=torch.float32,
            device="cuda",
        )
        # Row 0 has all eight candidates. Row 1 has too few and must be queued.
        candidates = torch.empty((2, cap + 128), dtype=torch.int64, device="cuda")
        indices = torch.arange(scores.shape[1], device="cuda")
        candidates[:, : scores.shape[1]] = (indices << 32) | (
            scores.view(torch.int32).long() & 0xFFFFFFFF
        )
        counts = torch.tensor([8, 2], dtype=torch.int32, device="cuda")
        tile_counts = counts.view(1, -1)
        tile_bases = torch.zeros_like(tile_counts)
        out_indices = torch.full((2, k), -1, dtype=torch.int32, device="cuda")
        out_values = torch.empty((2, k), dtype=torch.float32, device="cuda")
        flags = torch.empty_like(counts)
        row_slots = torch.full_like(counts, -1)
        slot_count = torch.zeros(1, dtype=torch.int32, device="cuda")
        slot_rows = torch.full_like(slot_count, -1)

        select_topk_from_candidates(
            cand=candidates,
            count=counts,
            tile_cnt=tile_counts,
            tile_base=tile_bases,
            k=k,
            cap=cap,
            tier=cap,
            bn=128,
            out_i=out_indices,
            out_v=out_values,
            flag=flags,
            slot=slot_count,
            row_slot=row_slots,
            slot_row=slot_rows,
            queue_capacity=1,
        )
        self.assertEqual(flags.tolist(), [0, 1])
        self.assertEqual(slot_count.item(), 1)
        self.assertEqual(row_slots.tolist(), [-1, 0])
        self.assertEqual(slot_rows.item(), 1)
        self.assertEqual(out_indices[1].tolist(), [-1] * k)

        select_topk_from_queued_scores(
            scratch=scores[1:],
            slot=slot_count,
            slot_row=slot_rows,
            out_i=out_indices,
            out_v=out_values,
            k=k,
            queue_capacity=1,
        )

        expected = scores.topk(k)
        assert_equal(
            out_indices.long().sort(dim=-1).values, expected.indices.sort(dim=-1).values
        )
        assert_equal(out_values, scores.gather(-1, out_indices.long()))


if __name__ == "__main__":
    unittest.main()
