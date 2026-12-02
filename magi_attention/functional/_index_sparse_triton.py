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


def _index_map_to_ranges(
    index_map: torch.Tensor, skv: int
) -> tuple[torch.Tensor, torch.Tensor]:
    nhkv, sq, topk = index_map.shape
    q_idx = (
        torch.arange(nhkv * sq, device=index_map.device, dtype=torch.int32)
        .view(nhkv, sq, 1)
        .expand(nhkv, sq, topk)
        .reshape(-1)
    )
    head_offsets = (
        torch.arange(nhkv, device=index_map.device, dtype=torch.int32) * skv
    ).view(nhkv, 1, 1)
    k_idx = (index_map.to(torch.int32) + head_offsets).reshape(-1)
    q_ranges = torch.stack((q_idx, q_idx + 1), dim=-1).contiguous()
    k_ranges = torch.stack((k_idx, k_idx + 1), dim=-1).contiguous()
    return q_ranges, k_ranges


class _FFASparseAttnTritonBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_map: torch.Tensor,
        softmax_scale: float | None,
        ref_block_size: tuple[int, int] | None,
        pack_gqa: bool,
        q_ranges: torch.Tensor | None,
        k_ranges: torch.Tensor | None,
        index_sparse_indices: torch.Tensor | None,
    ):
        softmax_scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        if index_sparse_indices is not None:
            with torch.no_grad():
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
        else:
            if q_ranges is None or k_ranges is None:
                with nvtx.record("DSA/ffa_triton_index_map_to_ranges"):
                    q_ranges, k_ranges = _index_map_to_ranges(index_map, k.shape[0])
            with torch.no_grad():
                with nvtx.record("DSA/ffa_triton_native_ffa_forward"):
                    out, meta = flex_flash_attn_func(
                        q,
                        k,
                        v,
                        q_ranges=q_ranges,
                        k_ranges=k_ranges,
                        softmax_scale=softmax_scale,
                        range_merge=True,
                        block_sparse=True,
                        sparse_k_block_size=1,
                        pack_gqa=pack_gqa,
                        ref_block_size=ref_block_size,
                        bwd_q_ranges=q_ranges,
                        bwd_k_ranges=k_ranges,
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
        return dq, dk, dv, None, None, None, None, None, None, None


def _ffa_with_triton_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    ref_block_size: tuple[int, int] | None = None,
    pack_gqa: bool = True,
    q_ranges: torch.Tensor | None = None,
    k_ranges: torch.Tensor | None = None,
    index_sparse_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run an FFA sparse forward and a Triton index-map backward.

    index_map is local to each KV head: [nhkv, sq, topk].  For the current
    DSA cluster-packed FFA path nhkv is 1, so the map stores flattened
    KV positions directly.

    When index_sparse_indices is given, the forward runs on the FFA IndexSparse
    kernel (the map fed straight to the kernel); otherwise it falls back to the
    range-based sparse-load path.  The Triton backward always reads index_map.
    """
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
        ref_block_size,
        pack_gqa,
        q_ranges,
        k_ranges,
        index_sparse_indices,
    )
