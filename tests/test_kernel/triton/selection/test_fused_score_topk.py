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

"""Exercise the wide SM100 selector scan and exact fallback."""

import unittest

import torch

from magi_attention.kernel.triton.selection.fused_score_topk import (
    ExcludedKeys,
    fused_score_topk,
)
from magi_attention.kernel.triton.selection.range_mask import fill_window_runs_
from magi_attention.kernel.triton.selection.row_topk import select_topk_indices
from magi_attention.kernel.triton.selection.varlen_topk import (
    RaggedPools,
    _correction_scores,
    _estimate_threshold,
    select_varlen_pools,
)
from magi_attention.testing import assert_equal, parameterize
from magi_attention.utils.arch import is_blackwell


@unittest.skipUnless(is_blackwell(), "requires Blackwell")
class TestSM100FusedSelector(unittest.TestCase):
    def test_wide_sample_threshold_matches_sort(self):
        rows, keys, topk = 4, 98_304, 512
        plan = RaggedPools.build((rows,), (keys,), (topk,), torch.device("cuda"))
        samples = plan.sample_count
        self.assertEqual(samples, 4096)

        # The first two rows have distinct scores within a single coarse radix bin.
        close_scores = 1 + torch.arange(samples, device="cuda") * 1e-6
        scores = torch.stack((close_scores, -close_scores, close_scores, close_scores))
        scores[2].fill_(1.003)
        ends = torch.tensor([0, 2048, 4096, keys], device="cuda", dtype=torch.int32)
        runs = torch.stack((torch.zeros_like(ends), ends), -1).unsqueeze(1)
        excluded = ExcludedKeys(runs, keys, bn=128)
        sample_mask = plan.sample_columns[None, :] < ends[:, None]
        # ceil(topk * samples / keys) is 22, so the small-μ margin selects rank 46.
        expected = (
            scores.masked_fill(sample_mask, -torch.inf)
            .sort(descending=True)
            .values[:, 45]
        )

        actual = torch.empty_like(expected)
        _estimate_threshold[(rows,)](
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
        plan = RaggedPools.build((768,) * len(keys), keys, widths, torch.device("cuda"))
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

        _correction_scores[(8,)](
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
        exclusion = ExcludedKeys(runs, keys, bn=128)

        previous = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        try:
            scores = query @ key.T
            fill_window_runs_(scores[:, None], runs, window)
            expected_ids = select_topk_indices(scores, topk)
            ids, values = fused_score_topk(
                query, key, topk, exclude=exclusion, sm100=True
            )
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous
        assert_equal(ids, expected_ids)
        assert_equal(values, scores.gather(-1, expected_ids))

    @parameterize("tied", [False, True])
    def test_fp16_packed_selection_matches_exact_scores(self, tied):
        rows, keys, topk = 257, 32775, 512
        plan = RaggedPools.build((rows,), (keys,), (topk,), torch.device("cuda"))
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
        fill_window_runs_(scores[:, None], runs, 127)
        expected = select_topk_indices(scores, topk).int()

        indices, values = select_varlen_pools(
            query,
            key,
            ExcludedKeys(runs, keys, bn=128).words.flatten(),
            plan,
            return_scores=False,
        )
        self.assertIsNone(values)
        assert_equal(indices.view_as(expected), expected)

    @parameterize(
        "case",
        [
            ((413, 513, 217), (12534, 19230, 28012), (2048, 8192, 4096), False),
            ((11, 37, 63), (1664, 6816, 11328), (509, 2048, 6700), True),
            ((71,), (131073,), (1337,), False),
        ],
    )
    def test_ragged_selection_scatter_preserves_each_pool_and_ties(self, case):
        rows, keys, widths, small_scores = case
        plan = RaggedPools.build(rows, keys, widths, torch.device("cuda"))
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
        expected_ids, expected_scores = [], []
        row = 0
        for i, (r, n, k) in enumerate(zip(rows, keys, widths, strict=True)):
            start = torch.arange(r, device="cuda", dtype=torch.int32) % 317
            intervals = torch.stack((start, start + 127), -1).unsqueeze(1)
            excluded.append(ExcludedKeys(intervals, n, bn=128).words.flatten())
            scores = (
                query[row : row + r]
                @ key[plan.key_starts[i] : plan.key_starts[i] + n].T
            )
            fill_window_runs_(scores[:, None], intervals, 127)
            indices = select_topk_indices(scores, k)
            expected_ids.append(indices.int().flatten())
            expected_scores.append(scores.gather(1, indices).flatten())
            row += r
        actual_ids, actual_scores = select_varlen_pools(
            query, key, torch.cat(excluded), plan
        )
        assert_equal(actual_ids, torch.cat(expected_ids))
        assert_equal(actual_scores, torch.cat(expected_scores))
        indices_only, values = select_varlen_pools(
            query, key, torch.cat(excluded), plan, return_scores=False
        )
        self.assertIsNone(values)
        assert_equal(indices_only, actual_ids)


if __name__ == "__main__":
    unittest.main()
