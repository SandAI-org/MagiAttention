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

from magi_attention.functional import correct_attn_out_lse
from magi_attention.kernel.triton.attn_correction import (
    PackedAttnLayout,
    pack_output_gradients,
)
from magi_attention.testing import assert_close, assert_equal


class TestPackedAttnCorrection(unittest.TestCase):
    @staticmethod
    def _layout() -> PackedAttnLayout:
        return PackedAttnLayout(
            row_indices=torch.tensor([2, -1, 0, 0], dtype=torch.int32, device="cuda"),
            tile_offsets=torch.tensor([0, 0, 2, 0], dtype=torch.int32, device="cuda"),
            num_tokens=4,
            heads_per_group=2,
        )

    def test_packed_correction_matches_sequence_correction(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(636)
        out = torch.randn(5, 4, 8, device="cuda", generator=generator)
        lse = torch.randn(4, 5, device="cuda", generator=generator).T
        packed_out = torch.randn(4, 4, 8, device="cuda", generator=generator)
        packed_lse = torch.randn(4, 4, device="cuda", generator=generator)
        bias = torch.tensor([0.0, -0.3, 0.2, 0.4], device="cuda")
        layout = self._layout()

        tokens = [0, 2, 3]
        rows = layout.row_indices[tokens, None] + torch.arange(4, device="cuda") // 2
        slots = layout.tile_offsets[tokens, None] + torch.arange(4, device="cuda") % 2
        ref_out, ref_lse = correct_attn_out_lse(
            out[tokens],
            lse[tokens],
            packed_out[rows, slots],
            packed_lse[rows, slots] + bias,
        )

        for inplace in (False, True):
            seq_out, seq_lse = out.clone(), lse.clone()
            actual_out, actual_lse = correct_attn_out_lse(
                seq_out,
                seq_lse,
                packed_out,
                packed_lse,
                inplace=inplace,
                packed_layout=layout,
                logit_bias=bias,
            )
            self.assertEqual(actual_out is seq_out, inplace)
            self.assertEqual(actual_lse is seq_lse, inplace)
            assert_close(actual_out[tokens], ref_out, atol=1e-6, rtol=1e-6)
            assert_close(actual_lse[tokens], ref_lse, atol=1e-6, rtol=1e-6)
            assert_equal(actual_out[[1, 4]], out[[1, 4]])
            assert_equal(actual_lse[[1, 4]], lse[[1, 4]])
            if not inplace:
                assert_equal(seq_out, out)
                assert_equal(seq_lse, lse)

            seq_out, seq_lse = out.clone(), lse.clone()
            actual_out, actual_lse = correct_attn_out_lse(
                seq_out,
                seq_lse,
                packed_out,
                packed_lse,
                inplace=inplace,
                packed_layout=layout,
                logit_bias=bias,
                update_lse=False,
            )
            self.assertEqual(actual_out is seq_out, inplace)
            self.assertIs(actual_lse, seq_lse)
            assert_equal(actual_lse, lse)
            assert_close(actual_out[tokens], ref_out, atol=1e-6, rtol=1e-6)
            assert_equal(actual_out[[1, 4]], out[[1, 4]])

    def test_repack_final_rows(self) -> None:
        out = torch.arange(128, device="cuda", dtype=torch.float32).view(4, 4, 8)
        dout = -out
        lse = out[:, :, 0]
        layout = self._layout()
        packed = pack_output_gradients(
            out, lse, dout, layout.row_indices, layout.tile_offsets, 2, (4, 4)
        )

        expected_out = torch.zeros_like(out)
        expected_dout = torch.zeros_like(dout)
        expected_lse = torch.full_like(lse, float("inf"))
        tokens = [0, 2, 3]
        rows = layout.row_indices[tokens, None] + torch.arange(4, device="cuda") // 2
        slots = layout.tile_offsets[tokens, None] + torch.arange(4, device="cuda") % 2
        expected_out[rows, slots] = out[tokens]
        expected_dout[rows, slots] = dout[tokens]
        expected_lse[rows, slots] = lse[tokens]
        for actual, expected in zip(
            packed, (expected_out, expected_lse, expected_dout), strict=True
        ):
            assert_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
