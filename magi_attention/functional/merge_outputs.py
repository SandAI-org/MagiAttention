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

"""Merge partially normalized attention outputs over disjoint key sets."""
import torch
import torch.nn.functional as F

from .utils import calc_lse_rescale_weight, correct_attn_lse, correct_attn_out


def _safe_lse_subtract(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    sub = a - b
    both_neg_inf = (a == b) & (a == float("-inf"))
    return torch.where(both_neg_inf, torch.full_like(sub, float("-inf")), sub)


@torch.compile(dynamic=True)
def _compiled_lse_merge_forward(
    out_v: torch.Tensor,
    lse_v: torch.Tensor,
    out_t: torch.Tensor,
    lse_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    min_lse = torch.minimum(lse_v, lse_t).to(torch.float32)
    max_lse = torch.maximum(lse_v, lse_t).to(torch.float32)
    lse_new = max_lse + F.softplus(_safe_lse_subtract(min_lse, max_lse))
    lse_new = lse_new.to(lse_v.dtype)
    w_v = torch.exp(_safe_lse_subtract(lse_v, lse_new)).unsqueeze(-1)
    w_t = torch.exp(_safe_lse_subtract(lse_t, lse_new)).unsqueeze(-1)
    out = (w_v * out_v + w_t * out_t).to(out_v.dtype)
    return out, w_v, w_t


@torch.compile(dynamic=True)
def _compiled_lse_merge_out_lse(
    out_v: torch.Tensor,
    lse_v: torch.Tensor,
    out_t: torch.Tensor,
    lse_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    min_lse = torch.minimum(lse_v, lse_t).to(torch.float32)
    max_lse = torch.maximum(lse_v, lse_t).to(torch.float32)
    lse_new = max_lse + F.softplus(_safe_lse_subtract(min_lse, max_lse))
    w_v = torch.exp(_safe_lse_subtract(lse_v, lse_new)).unsqueeze(-1)
    w_t = torch.exp(_safe_lse_subtract(lse_t, lse_new)).unsqueeze(-1)
    out = (w_v * out_v + w_t * out_t).to(out_v.dtype)
    return out, lse_new


def merge_outputs_with_lse(
    out_v: torch.Tensor,
    lse_v: torch.Tensor,
    out_t: torch.Tensor,
    lse_t: torch.Tensor,
    use_compiled_lse_merge: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward of `MergeAttentionOutputs` that also returns the merged fp32 lse."""
    lse_v, lse_t = lse_v.float(), lse_t.float()
    if use_compiled_lse_merge:
        return _compiled_lse_merge_out_lse(out_v, lse_v, out_t, lse_t)
    lse_new = correct_attn_lse(lse_v, lse_t)
    return correct_attn_out(out_v, lse_v, out_t, lse_t, lse_new), lse_new


class MergeAttentionOutputs(torch.autograd.Function):
    """Merge two disjoint-KV attention outputs via LSE-weighted sum.

    Forward:
        lse_new = logsumexp(lse_v, lse_t)          (numerically stable)
        w_v     = exp(lse_v - lse_new)  ∈ [0, 1]
        w_t     = exp(lse_t - lse_new)  ∈ [0, 1]
        out     = w_v * out_v + w_t * out_t

    Positions with lse = −inf get weight 0 (safe edge case).

    Backward:
        d_out_v = d_out * w_v
        d_out_t = d_out * w_t
        d_lse_i = w_i * sum(d_out * (out_i - out), dim=-1)
    """

    @staticmethod
    def forward(ctx, out_v, lse_v, out_t, lse_t, use_compiled_lse_merge: bool):
        if use_compiled_lse_merge:
            out, w_v, w_t = _compiled_lse_merge_forward(out_v, lse_v, out_t, lse_t)
        else:
            lse_new = correct_attn_lse(lse_v, lse_t)
            w_v = calc_lse_rescale_weight(lse_v, lse_new)
            w_t = calc_lse_rescale_weight(lse_t, lse_new)
            out = correct_attn_out(out_v, lse_v, out_t, lse_t, lse_new)
        ctx.save_for_backward(w_v, w_t, out_v, out_t, out)
        return out

    @staticmethod
    def backward(ctx, d_out):
        w_v, w_t, out_v, out_t, out = ctx.saved_tensors
        d_out_f = d_out.to(torch.float32)
        out_f = out.to(torch.float32)
        d_lse_v = w_v.squeeze(-1) * (d_out_f * (out_v.to(torch.float32) - out_f)).sum(
            dim=-1
        )
        d_lse_t = w_t.squeeze(-1) * (d_out_f * (out_t.to(torch.float32) - out_f)).sum(
            dim=-1
        )
        return d_out * w_v, d_lse_v, d_out * w_t, d_lse_t, None
