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


class _LSEMergeN(torch.autograd.Function):
    """N-way LSE-weighted merge on the first V rows.

    outs[0] / lses[0] cover all S rows (the full-length branch, [S, H, D] / [S, H]);
    outs[i>0] / lses[i>0] cover rows [0, V).  Returns [S, H, D]: rows < V are
    sum_i exp(lse_i - logsumexp_j lse_j) * out_i, rows >= V are outs[0]'s.
    Saves only the weights and the inputs (which their producers keep for
    their own backward anyway); the merged rows are recomputed in backward.
    """

    @staticmethod
    def _merged(w, outs, V):
        acc = w[0, ..., None] * outs[0][:V].to(torch.float32)
        for i in range(1, len(outs)):
            acc = acc + w[i, ..., None] * outs[i].to(torch.float32)
        return acc

    @staticmethod
    def forward(ctx, n: int, V: int, *tensors):
        outs, lses = tensors[:n], tensors[n:]
        lse = torch.stack(
            [lses[0][:V].to(torch.float32)] + [x.to(torch.float32) for x in lses[1:]]
        )  # [n, V, H]
        lse_new = torch.logsumexp(lse, dim=0)
        w = torch.exp(lse - lse_new)
        w = torch.where(torch.isfinite(lse_new)[None], w, torch.zeros_like(w))
        out = outs[0].clone()
        out[:V] = _LSEMergeN._merged(w, outs, V).to(out.dtype)
        ctx.n, ctx.V = n, V
        ctx.save_for_backward(w, *outs)
        return out

    @staticmethod
    def backward(ctx, d_out):
        w, *outs = ctx.saved_tensors
        n, V = ctx.n, ctx.V
        merged = _LSEMergeN._merged(w, outs, V).to(outs[0].dtype).to(torch.float32)
        d_v = d_out[:V].to(torch.float32)
        d_outs, d_lses = [], []
        for i in range(n):
            o_i = (outs[i][:V] if i == 0 else outs[i]).to(torch.float32)
            g_out = (d_v * w[i, ..., None]).to(outs[i].dtype)
            g_lse = w[i] * (d_v * (o_i - merged)).sum(dim=-1)
            if i == 0:
                full = d_out.clone()
                full[:V] = g_out
                g_out = full
                full_l = torch.zeros(
                    d_out.shape[:2], dtype=torch.float32, device=d_out.device
                )
                full_l[:V] = g_lse
                g_lse = full_l
            d_outs.append(g_out)
            d_lses.append(g_lse)
        return (None, None, *d_outs, *d_lses)


def merge_attention_outputs(
    outs: list[torch.Tensor], lses: list[torch.Tensor], rows: int | None = None
) -> torch.Tensor:
    """Merge on the first ``rows`` rows (default: all) of outs[0]; see _LSEMergeN."""
    if len(outs) != len(lses) or not outs:
        raise ValueError(
            "merge_attention_outputs needs matching non-empty out / lse lists"
        )
    if len(outs) == 1:
        return outs[0]
    V = outs[0].shape[0] if rows is None else int(rows)
    return _LSEMergeN.apply(len(outs), V, *outs, *lses)
