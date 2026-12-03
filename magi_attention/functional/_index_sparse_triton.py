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

"""Combine FFA sparse forward with indexed Triton backward."""
import torch

from magi_attention.functional import flex_flash_attn_func
from magi_attention.kernel.triton import dsa_sparse_attn_bwd
from magi_attention.utils import nvtx


class _FFASparseAttnTritonBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_map: torch.Tensor,
        softmax_scale: float | None,
        pack_gqa: bool,
        index_sparse_indices: torch.Tensor,
    ):
        softmax_scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        with nvtx.record("DSA/ffa_triton_index_sparse_forward"):
            out, meta = flex_flash_attn_func(
                q,
                k,
                v,
                index_sparse_indices=index_sparse_indices,
                merge_lse_grad=True,
                swap_bwd_qk_loop=None if pack_gqa else False,
                softmax_scale=softmax_scale,
                pack_gqa=pack_gqa,
            )
        assert meta.lse is not None
        lse = meta.lse.to(torch.float32).contiguous()
        sq, nhq, _ = q.shape
        _, nhkv, _ = k.shape
        group_size = nhq // nhkv
        lse_saved = lse.view(sq, nhkv, group_size).permute(1, 0, 2).contiguous()
        ctx.save_for_backward(q, k, v, index_map, out, lse_saved)
        ctx.softmax_scale = softmax_scale
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse: torch.Tensor | None):
        q, k, v, index_map, out, lse_saved = ctx.saved_tensors
        with nvtx.record("DSA/ffa_triton_backward"):
            dq, dk, dv = dsa_sparse_attn_bwd(
                q,
                k,
                v,
                index_map,
                out,
                lse_saved,
                dout.contiguous(),
                dlse,
                ctx.softmax_scale,
            )
        return dq, dk, dv, None, None, None, None


def _ffa_with_triton_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    *,
    index_sparse_indices: torch.Tensor,
    softmax_scale: float | None = None,
    pack_gqa: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run indexed FFA forward and Triton backward over the same KV rows."""
    if v.shape[-1] != q.shape[-1]:
        raise ValueError(
            "ffa_triton_bwd requires head_dim_v == head_dim; "
            f"got {v.shape[-1]} vs {q.shape[-1]}"
        )
    return _FFASparseAttnTritonBwd.apply(
        q,
        k,
        v,
        index_map,
        softmax_scale,
        pack_gqa,
        index_sparse_indices,
    )
