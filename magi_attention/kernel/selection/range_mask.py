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

"""Build key exclusion masks from half-open intervals."""
import torch
import triton
import triton.language as tl


def window_mask_from_runs(runs: torch.Tensor, seqlen: int) -> torch.Tensor:
    """[n, NR, 2] runs -> [n, seqlen] bool (True = window key)."""
    n, nr, _ = runs.shape
    dev = runs.device
    mask = torch.zeros(n, seqlen + 1, dtype=torch.bool, device=dev)
    if n == 0:
        return mask[:, :seqlen]
    s = runs[..., 0].to(torch.int64)
    e = runs[..., 1].to(torch.int64)
    lmax = int((e - s).max().item()) if nr else 0
    if lmax <= 0:
        return mask[:, :seqlen]
    ar = torch.arange(lmax, device=dev, dtype=torch.int64)
    for r in range(nr):
        idx = s[:, r : r + 1] + ar
        idx = torch.where(idx < e[:, r : r + 1], idx, seqlen)
        mask.scatter_(1, idx, True)
    return mask[:, :seqlen]


@triton.jit
def _fill_runs_kernel(
    s_ptr,
    runs_ptr,
    stride_c,
    stride_g,
    G,
    NR,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)  # c * G + g
    r = tl.program_id(1)
    blk = tl.program_id(2)
    c = row // G
    g = row % G
    base = (c * NR + r) * 2
    start = tl.load(runs_ptr + base)
    end = tl.load(runs_ptr + base + 1)
    offs = start + blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < end
    val = tl.full([BLOCK], float("-inf"), s_ptr.dtype.element_ty)
    ptr = s_ptr + c.to(tl.int64) * stride_c + g.to(tl.int64) * stride_g + offs
    tl.store(ptr, val, mask=m)


def fill_window_runs_(
    scores: torch.Tensor, runs: torch.Tensor, max_run_len: int | None = None
) -> torch.Tensor:
    """scores [C, G, S] (unit stride along S): set every window key of tile c to -inf.

    ``max_run_len``: a host-side bound on the longest run (e.g. the pool's
    max_window_keys); without it the bound is read from ``runs`` (a sync)."""
    C, G, S = scores.shape
    if runs.shape[0] != C:
        raise ValueError(f"runs for {runs.shape[0]} tiles, scores for {C}")
    if C == 0 or runs.shape[1] == 0:
        return scores
    if scores.is_cuda and scores.stride(-1) == 1:
        lmax = (
            int((runs[..., 1] - runs[..., 0]).max().item())
            if max_run_len is None
            else min(int(max_run_len), S)
        )
        if lmax <= 0:
            return scores
        BLOCK = 1024
        grid = (C * G, runs.shape[1], triton.cdiv(lmax, BLOCK))
        _fill_runs_kernel[grid](
            scores,
            runs.contiguous(),
            scores.stride(0),
            scores.stride(1),
            G,
            runs.shape[1],
            BLOCK=BLOCK,
        )
        return scores
    mask = window_mask_from_runs(runs, S)
    scores.masked_fill_(mask[:, None, :], float("-inf"))
    return scores
