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

"""Test score-based and fused top-k selection."""

import unittest

import torch

from magi_attention.functional.topk_indexer import (
    ExcludedKeys,
    VarlenTopKLayout,
    fused_score_topk,
    select_topk,
    upload_table_to_device,
    varlen_exclusion_bitmap,
    varlen_fused_score_topk,
)
from magi_attention.kernel.triton.varlen_topk import (
    estimate_threshold_kernel,
    rescore_rows_kernel,
)
from magi_attention.testing import parameterize
from magi_attention.testing.precision import assert_equal
from magi_attention.utils.arch import is_blackwell, is_hopper


def _mask_key_interval(scores: torch.Tensor, intervals: torch.Tensor) -> None:
    key = torch.arange(scores.shape[-1], device=scores.device)
    start, end = intervals[:, 0, :].unbind(-1)
    scores.masked_fill_((key >= start[:, None]) & (key < end[:, None]), -torch.inf)


class TestTopKIndexer(unittest.TestCase):
    @parameterize("backend", ["triton", "radix", "stream", "torch"])
    def test_select_from_scores(self, backend):
        generator = torch.Generator(device="cuda").manual_seed(631)
        generator_scores = torch.rand(2, 4, 128, generator=generator, device="cuda")
        scores = generator_scores.argsort(dim=-1).to(torch.bfloat16)
        expected = scores.topk(8, dim=-1, sorted=False).indices
        indices = select_topk(scores, 8, backend=backend, out_dtype=torch.int32)
        self.assertEqual(indices.dtype, torch.int32)
        if backend in ("triton", "torch"):
            assert_equal(indices, expected.int())
        else:
            assert_equal(indices, expected.sort(dim=-1).values.int())

    @unittest.skipUnless(is_hopper(), "requires Hopper")
    def test_quantized_features(self):
        gen = torch.Generator(device="cuda").manual_seed(631)
        query = torch.randint(125, 132, (64, 128), device="cuda", generator=gen)
        key = torch.randint(125, 132, (2048, 128), device="cuda", generator=gen)
        scales = tuple(torch.ones(len(x), device="cuda") for x in (query, key))
        expected = query.float() @ key.float().T
        indices, values = fused_score_topk(query.byte(), key.byte(), 32, scales=scales)
        assert_equal(indices, expected.topk(32, dim=-1, sorted=False).indices)
        assert_equal(values, expected.gather(-1, indices))

    @unittest.skipUnless(is_hopper(), "requires Hopper")
    def test_tf32_fused_selector_with_exclusions(self):
        rows, keys, features, topk = 40, 2048, 1024, 64
        rng = torch.Generator(device="cuda").manual_seed(631)
        q = torch.randint(-2, 3, (rows, features), device="cuda", generator=rng).float()
        k = torch.randint(-2, 3, (keys, features), device="cuda", generator=rng).float()
        starts = torch.arange(rows, device=q.device, dtype=torch.int32)
        intervals = torch.stack((starts, starts + 117), -1).unsqueeze(1)
        ids, scores = fused_score_topk(
            q,
            k,
            topk,
            tile=(128, 160, 32, False),
            exclude=ExcludedKeys(intervals, keys, tile_width=160),
        )
        expected_scores = q @ k.T
        _mask_key_interval(expected_scores, intervals)
        expected = expected_scores.argsort(dim=-1, descending=True, stable=True)[
            :, :topk
        ]
        assert_equal(ids.sort(dim=-1).values, expected.sort(dim=-1).values)
        assert_equal(scores, expected_scores.gather(1, ids))

    @unittest.skipUnless(is_hopper(), "requires Hopper")
    def test_tf32_fused_selector_with_wide_ordered_capacity(self):
        # Even when the threshold leaves few candidates, the maximum width
        # determines the ordered selector's shared-memory allocation.
        keys, features, topk = 32768, 32, 13108
        q = torch.ones((1, features), device="cuda")
        key_ids = torch.arange(keys, device=q.device)
        k = torch.zeros((keys, features), device=q.device)
        # Split the score into TF32-representable terms without introducing ties.
        k[:, 0] = key_ids % 256
        k[:, 1] = (key_ids // 256) * 256
        ids, scores = fused_score_topk(q, k, topk)
        expected_scores = q @ k.T
        expected = expected_scores.topk(topk, dim=-1).indices
        assert_equal(ids.sort(dim=-1).values, expected.sort(dim=-1).values)
        assert_equal(scores, expected_scores.gather(1, ids))

    @parameterize("case", [(98_304, 512, 46), (524_288, 1311, 22)])
    def test_wide_sample_threshold_matches_sort(self, case):
        keys, topk, rank = case
        rows = 4
        plan = VarlenTopKLayout.build((rows,), (keys,), (topk,), torch.device("cuda"))
        samples = plan.sample_count
        self.assertEqual(samples, 4096)

        # The first two rows have distinct scores within a single coarse radix bin.
        close_scores = 1 + torch.arange(samples, device="cuda") * 1e-6
        scores = torch.stack((close_scores, -close_scores, close_scores, close_scores))
        scores[2].fill_(1.003)
        ends = torch.tensor([0, 2048, 4096, keys], device="cuda", dtype=torch.int32)
        runs = torch.stack((torch.zeros_like(ends), ends), -1).unsqueeze(1)
        excluded = ExcludedKeys(runs, keys, tile_width=128)
        sample_mask = plan.sample_columns[None, :] < ends[:, None]
        # The smaller pool uses the rank margin. The 512k pool hits the capacity bound.
        expected = (
            scores.masked_fill(sample_mask, -torch.inf)
            .sort(descending=True)
            .values[:, rank - 1]
        )

        actual = torch.empty_like(expected)
        estimate_threshold_kernel[(rows,)](
            scores,
            excluded.words.flatten(),
            plan.row_info,
            plan.sample_columns,
            actual,
            samples,
            plan.candidate_capacity,
            plan.one_percent_sampling,
        )

        assert_equal(actual, expected)

    @parameterize(
        "case",
        [
            ((204288, 131072, 81920), (2043, 1311, 820), True, 4096),
            ((96000, 82048, 67072), (1920, 1641, 1341), False, 4096),
            ((204288, 131072, 81920), (2043, 1311, 1638), False, 4096),
            ((204288,), (2043,), True, 6144),
        ],
    )
    def test_wide_sampling_preserves_row_wave_count(self, case):
        keys, widths, specialized, capacity = case
        state = torch.random.get_rng_state()
        plan = VarlenTopKLayout.build(
            (768,) * len(keys), keys, widths, torch.device("cuda")
        )
        self.assertEqual(plan.one_percent_sampling, specialized)
        self.assertEqual(plan.candidate_capacity, capacity)
        self.assertEqual(len(plan.score_waves), 1)
        assert_equal(torch.random.get_rng_state(), state)
        if not specialized:
            strata = 2 * torch.arange(4096, device="cuda") + 1
            midpoints = torch.cat([strata * n // 8192 for n in keys]).int()
            assert_equal(plan.sample_columns, midpoints)

    def test_correction_reuses_keys_across_interleaved_failed_rows(self):
        rows, keys, features = 29, 257, 128
        generator = torch.Generator(device="cuda").manual_seed(631)
        query = torch.randint(
            -3, 4, (rows, features), device="cuda", generator=generator
        ).float()
        key = torch.randint(
            -3, 4, (2 * keys, features), device="cuda", generator=generator
        ).float()
        info = torch.zeros(rows, 6, device="cuda", dtype=torch.int32)
        info[::2, 0] = keys
        info[:, 1] = keys
        info[::2, 1] -= 53
        bitmap = torch.zeros(12, device="cuda", dtype=torch.int32)
        bitmap[0] = 1
        queue = torch.randperm(
            rows, device="cuda", dtype=torch.int32, generator=generator
        )
        count = torch.tensor([23], device="cuda", dtype=torch.int32)
        scratch = torch.full((rows, keys), torch.nan, device="cuda")

        rescore_rows_kernel[(8,)](
            query,
            key,
            queue,
            count,
            bitmap,
            info,
            scratch,
            0,
            rows,
            keys,
            features,
            128,
        )
        expected = query @ key[:keys].T
        expected[::2] = query[::2] @ key[keys:].T
        expected[::2, keys - 53 :] = -torch.inf
        expected[:, 0] = -torch.inf
        assert_equal(scratch[:23], expected[queue[:23].long()])
        self.assertTrue(scratch[23:].isnan().all().item())

    @unittest.skipUnless(is_blackwell(), "requires Blackwell")
    @parameterize("case", [(131_073, False), (262_145, False), (524_288, True)])
    def test_wide_sm100_selector_preserves_score_and_key_order(self, case):
        keys, tied = case
        rows, topk, window = 96, 8192, 128
        generator = torch.Generator(device="cuda").manual_seed(632)
        query = torch.randn(rows, 1024, device="cuda", generator=generator)
        if tied:
            # More than the candidate capacity are tied at the kth score.
            query.zero_()
        key = torch.randn(
            keys, 1024, device="cuda", dtype=torch.bfloat16, generator=generator
        ).float()
        start = torch.arange(rows, device="cuda", dtype=torch.int32) * 513
        runs = torch.stack((start, start + window), -1)[:, None].contiguous()
        exclusion = ExcludedKeys(runs, keys, tile_width=128)

        previous = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            scores = query @ key.T
            _mask_key_interval(scores, runs)
            expected_ids = select_topk(scores, topk)
            ids, values = fused_score_topk(query, key, topk, exclude=exclusion)
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous
        assert_equal(ids, expected_ids)
        assert_equal(values, scores.gather(-1, expected_ids))

    @parameterize("backend", ["auto", "triton"])
    @parameterize(
        "case",
        [
            ((17, 35), (516, 1936), (40, 128)),
            ((32, 64), (4093, 32768), (100, 328)),
            ((71,), (131073,), (1337,)),
        ],
    )
    def test_no_exclusions_matches_empty_window(self, case, backend):
        rows, keys, widths = case
        device = torch.device("cuda")
        plan = VarlenTopKLayout.build(rows, keys, widths, device)
        generator = torch.Generator(device=device).manual_seed(631)
        query = torch.randint(
            -2, 3, (sum(rows), 128), generator=generator, device=device
        ).float()
        query[::31].zero_()
        key = torch.randint(
            -2, 3, (plan.key_starts[-1], 128), generator=generator, device=device
        ).float()
        empty_window = torch.zeros(plan.bitmap_words, device=device, dtype=torch.int32)
        expected_ids, expected_scores = varlen_fused_score_topk(
            query, key, empty_window, plan, backend=backend
        )
        actual_ids, actual_scores = varlen_fused_score_topk(
            query, key, None, plan, backend=backend
        )
        assert_equal(actual_ids, expected_ids)
        assert_equal(actual_scores, expected_scores)

    @parameterize("backend", ["auto", "triton"])
    @parameterize("tied", [False, True])
    def test_fp16_packed_selection_matches_exact_scores(self, tied, backend):
        rows, keys, topk = 257, 32775, 512
        plan = VarlenTopKLayout.build((rows,), (keys,), (topk,), torch.device("cuda"))
        self.assertIsNone(plan.small_scores)
        generator = torch.Generator(device="cuda").manual_seed(631)
        query = torch.randint(
            -2, 3, (rows, 1024), device="cuda", generator=generator
        ).half()
        key = torch.randint(
            -2, 3, (plan.key_starts[-1], 1024), device="cuda", generator=generator
        ).half()
        if tied:
            # Nonzero tied scores overflow the filtered buffer and require exact correction.
            key[:] = key[:1].clone()
        starts = torch.arange(rows, device="cuda", dtype=torch.int32) * 17
        runs = torch.stack((starts, starts + 127), -1)[:, None].contiguous()
        scores = torch.mm(query, key[:keys].T, out_dtype=torch.float32)
        _mask_key_interval(scores, runs)
        expected = select_topk(scores, topk).int()

        indices, values = varlen_fused_score_topk(
            query,
            key,
            ExcludedKeys(runs, keys, tile_width=128).words.flatten(),
            plan,
            return_scores=False,
            backend=backend,
        )
        self.assertIsNone(values)
        assert_equal(indices.view_as(expected), expected)

    @parameterize("backend", ["auto", "triton"])
    @parameterize(
        "case",
        [
            ((413, 513, 217), (12534, 19230, 28012), (2048, 8192, 4096), False),
            ((11, 37, 63), (1664, 6816, 11328), (509, 2048, 6700), True),
            ((71,), (131073,), (1337,), False),
        ],
    )
    def test_ragged_selection_scatter_preserves_each_pool_and_ties(self, case, backend):
        rows, keys, widths, small_scores = case
        plan = VarlenTopKLayout.build(rows, keys, widths, torch.device("cuda"))
        self.assertEqual(plan.small_scores is not None, small_scores)
        if not small_scores and len(rows) > 1:
            self.assertGreater(len(plan.score_waves), 1)
        generator = torch.Generator(device="cuda").manual_seed(632)
        # Small integers make the reference dot product exact on every TF32 backend.
        query = torch.randint(
            -2, 3, (sum(rows), 128), device="cuda", generator=generator
        ).float()
        query[::31].zero_()
        key = torch.randint(
            -2, 3, (plan.key_starts[-1], 128), device="cuda", generator=generator
        ).float()
        excluded = []
        interval_offsets = []
        expected_ids, expected_scores = [], []
        row = 0
        for i, (r, n, k) in enumerate(zip(rows, keys, widths, strict=True)):
            start = torch.arange(r, device="cuda", dtype=torch.int32) % 317
            intervals = torch.stack((start, start + 127), -1).unsqueeze(1)
            excluded.append(intervals.view(-1, 2))
            interval_offsets.append((row, 1))
            scores = (
                query[row : row + r]
                @ key[plan.key_starts[i] : plan.key_starts[i] + n].T
            )
            _mask_key_interval(scores, intervals)
            indices = select_topk(scores, k)
            expected_ids.append(indices.int().flatten())
            expected_scores.append(scores.gather(1, indices).flatten())
            row += r
        bitmap = varlen_exclusion_bitmap(
            plan,
            torch.cat(excluded),
            upload_table_to_device(interval_offsets, query.device),
        )
        actual_ids, actual_scores = varlen_fused_score_topk(
            query, key, bitmap, plan, backend=backend
        )
        assert_equal(actual_ids, torch.cat(expected_ids))
        assert_equal(actual_scores, torch.cat(expected_scores))
        indices_only, values = varlen_fused_score_topk(
            query, key, bitmap, plan, return_scores=False, backend=backend
        )
        self.assertIsNone(values)
        assert_equal(indices_only, actual_ids)


if __name__ == "__main__":
    unittest.main()
