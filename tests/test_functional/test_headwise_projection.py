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

"""Test headwise projection features and weight gradients."""

import unittest

import torch

from magi_attention.functional.headwise_projection import (
    project_headwise,
    project_headwise_mean,
    project_headwise_mean_weight_grad,
    project_headwise_weight_grad,
)
from magi_attention.testing.precision import assert_equal


class TestHeadwiseProjection(unittest.TestCase):
    def test_features_and_weight_derivatives(self) -> None:
        dev = torch.device("cuda")
        generator = torch.Generator(device=dev).manual_seed(42)

        def samples(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.randint(
                -2, 3, shape, device=dev, generator=generator
            ).bfloat16()

        blocks = samples((3, 4, 2, 32))
        first = samples((2, 32, 16)).requires_grad_()
        second = samples((2, 16, 32)).requires_grad_()
        tokens = blocks.flatten(0, 1)
        intermediate = torch.einsum("shd,hdr->shr", tokens, first).relu()
        projected = torch.einsum("shr,hrf->shf", intermediate, second)
        expected_tokens = projected.relu().float()
        expected_maxima = expected_tokens.amax(dim=-1)
        actual = project_headwise(tokens, first, second, return_row_max=True)
        assert isinstance(actual, tuple)
        assert_equal(actual[0], expected_tokens)
        assert_equal(actual[1], expected_maxima)
        token_grad = samples(expected_tokens.shape).float()
        token_weights = project_headwise_weight_grad(tokens, first, second, token_grad)
        expected = torch.autograd.grad(
            expected_tokens, (first, second), token_grad, retain_graph=True
        )
        for weight, reference in zip(token_weights, expected, strict=True):
            assert_equal(weight, reference.float())

        valid = torch.tensor(
            [[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]], device=dev, dtype=torch.bool
        )
        scale = 0.25
        projected_blocks = (projected.view(3, 4, 2, 32).float() * scale).relu()
        expected_means = (projected_blocks * valid[..., None, None]).sum(1)
        expected_means = expected_means / valid.sum(1).clamp_min(1)[:, None, None]
        means = project_headwise_mean(blocks, valid, first, second, scale)
        assert_equal(means, expected_means)
        grad = samples(means.shape).float()
        mean_weights = project_headwise_mean_weight_grad(
            blocks, valid, first, second, scale, grad
        )
        expected = torch.autograd.grad(expected_means, (first, second), grad)
        for weight, reference in zip(mean_weights, expected, strict=True):
            assert_equal(weight, reference.float())


if __name__ == "__main__":
    unittest.main()
