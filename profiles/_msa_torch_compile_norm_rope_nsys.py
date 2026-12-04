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

from __future__ import annotations

import argparse
import gc

import torch

from extensions.tests.test_msa_distributed import (
    _torch_compiled_rmsnorm_rope,
    _torch_rmsnorm_rope,
)

NUM_TOKENS = 8192


def _make_inputs(device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(
            NUM_TOKENS,
            16,
            128,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.randn(
            NUM_TOKENS,
            1,
            128,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.randn(
            NUM_TOKENS,
            128,
            256,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.randn(
            NUM_TOKENS,
            1,
            256,
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.arange(NUM_TOKENS, dtype=torch.int64, device=device),
        torch.ones(128, dtype=torch.bfloat16, device=device),
        torch.ones(128, dtype=torch.bfloat16, device=device),
        torch.ones(256, dtype=torch.bfloat16, device=device),
        torch.ones(256, dtype=torch.bfloat16, device=device),
    )


def _forward(
    norm_rope_func,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    index_q, index_k, sparse_q, sparse_k, position_ids, *norm_weights = inputs
    index_q = index_q.detach().requires_grad_(True)
    index_k = index_k.detach().requires_grad_(True)
    sparse_q = sparse_q.detach().requires_grad_(True)
    sparse_k = sparse_k.detach().requires_grad_(True)
    norm_weights = tuple(
        weight.detach().requires_grad_(True) for weight in norm_weights
    )

    index_outputs = norm_rope_func(
        index_q,
        index_k,
        position_ids,
        norm_weights[0],
        norm_weights[1],
    )
    sparse_outputs = norm_rope_func(
        sparse_q,
        sparse_k,
        position_ids,
        norm_weights[2],
        norm_weights[3],
    )
    leaves = (index_q, index_k, sparse_q, sparse_k, *norm_weights)
    return (*index_outputs, *sparse_outputs), leaves


def _warmup(norm_rope_func, inputs: tuple[torch.Tensor, ...]) -> None:
    outputs, leaves = _forward(norm_rope_func, inputs)
    output_grads = tuple(torch.randn_like(output) for output in outputs)
    torch.autograd.backward(outputs, output_grads)
    del outputs, leaves, output_grads
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--implementation",
        choices=("eager", "compiled"),
        required=True,
    )
    parser.add_argument(
        "--phase",
        choices=("forward", "backward"),
        required=True,
    )
    args = parser.parse_args()

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.manual_seed(1234)
    inputs = _make_inputs(device)

    # Compile both shape specializations and populate allocator pools outside capture.
    _warmup(_torch_rmsnorm_rope, inputs)
    _warmup(_torch_compiled_rmsnorm_rope, inputs)
    _warmup(_torch_compiled_rmsnorm_rope, inputs)
    torch.cuda.synchronize()

    norm_rope_func = (
        _torch_rmsnorm_rope
        if args.implementation == "eager"
        else _torch_compiled_rmsnorm_rope
    )
    if args.phase == "backward":
        outputs, leaves = _forward(norm_rope_func, inputs)
        output_grads = tuple(torch.randn_like(output) for output in outputs)
        torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    if args.phase == "forward":
        outputs, leaves = _forward(norm_rope_func, inputs)
    else:
        torch.autograd.backward(outputs, output_grads)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()

    del outputs, leaves
    if args.phase == "backward":
        del output_grads


if __name__ == "__main__":
    main()
