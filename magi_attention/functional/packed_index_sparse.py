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

"""Prepare packed query tiles and launch native indexed attention."""
import torch
import torch.nn.functional as F

from magi_attention.kernel.cutedsl.ffa_bwd_sm100_index import (
    ffa_bwd_sm100_index,
    num_k_passes_default,
)
from magi_attention.kernel.cutedsl.ffa_fwd_sm100_index import (
    FFAFwdSm100Index,
    ffa_fwd_sm100_index,
)
from magi_attention.kernel.triton import sparse_gqa_packed_attn
from magi_attention.utils import nvtx

from ._index_sparse_triton import _ffa_with_triton_backward
from .flex_flash_attn import flex_flash_attn_func
from .sparse_attention import INDEX_SPARSE_TILE_SIZE


def index_map_to_index_sparse_indices(index_map: torch.Tensor) -> torch.Tensor:
    """Convert the packed DSA index_map into FFA IndexSparse indices.

    index_map is [1, q_rows, topk] holding flat row offsets into the packed
    k/v ([nh_kv * skv, 1, hd]).  The kernel sees a single KV head, so those
    offsets are already the physical rows it needs; only the layout differs:
    IndexSparse wants [total_q, num_kv_heads, max_topk] with ``-1`` padding
    contiguous at the tail of each row.
    """
    idx = index_map.permute(1, 0, 2)  # [q_rows, 1, topk], kernel-side nhk == 1
    pad = (-idx.shape[-1]) % INDEX_SPARSE_TILE_SIZE
    if pad:
        idx = F.pad(idx, (0, pad), value=-1)
    return idx.to(torch.int32).contiguous()


def cutedsl_index_sparse_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_sparse_indices: torch.Tensor,
    softmax_scale: float,
    index_sparse_lengths: torch.Tensor | None = None,
    *,
    assume_valid_prefix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IndexSparse forward on [q_rows, tile_m, hd] q, one index row per q row.

    The 128 packed rows act as q heads (q_block_size=1).  Returns
    (out [q_rows, tile_m, hd], lse fp32 [q_rows, tile_m]).
    """
    kwargs = (
        {}
        if index_sparse_lengths is None
        else {"index_sparse_lengths": index_sparse_lengths}
    )
    if assume_valid_prefix:
        kwargs["assume_valid_prefix"] = True
    return ffa_fwd_sm100_index(
        q,
        k,
        v,
        index_sparse_indices,
        softmax_scale=softmax_scale,
        q_block_size=1,
        **kwargs,
    )


def cutedsl_index_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    index_sparse_indices: torch.Tensor,
    softmax_scale: float,
    rows_sorted: bool,
    dlse: torch.Tensor | None = None,
    index_sparse_lengths: torch.Tensor | None = None,
    *,
    num_k_passes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IndexSparse backward matching `cutedsl_index_sparse_fwd`.

    Folds the 128 packed heads into consecutive q rows and runs with
    q_block_size=128.  ``out`` / ``lse`` may be those of a larger attention
    this one is part of (disjoint KV); the gradients are then this part's
    share.  dlse reaches the preprocess as dPsum = sum(out * dout) - dlse.
    """
    q_rows, q_tile, head_dim = q.shape
    rows = q_rows * q_tile
    kwargs = (
        {}
        if index_sparse_lengths is None
        else {"index_sparse_lengths": index_sparse_lengths}
    )
    dq, dk, dv = ffa_bwd_sm100_index(
        q.reshape(rows, 1, head_dim),
        k,
        v,
        out.reshape(rows, 1, head_dim),
        dout.to(out.dtype).reshape(rows, 1, head_dim),
        lse.reshape(rows, 1),
        index_sparse_indices,
        softmax_scale=softmax_scale,
        q_block_size=q_tile,
        dlse=None if dlse is None else dlse.float().reshape(rows, 1),
        index_sparse_rows_sorted=rows_sorted,
        num_k_passes=num_k_passes if rows_sorted else 1,
        **kwargs,
    )
    return dq.view(q_rows, q_tile, head_dim), dk, dv


def cutedsl_index_sparse_inputs(
    q: torch.Tensor, index_map: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed q / index_map -> the CuteDSL IndexSparse kernel inputs.

    q          [q_rows, q_tile_padded, hd] -> [q_rows, tile_m, hd]
    index_map  [1, q_rows, topk]           -> int32 [q_rows, 1, topk_aligned]
    """
    if torch.cuda.get_device_capability(q.device)[0] != 10:
        raise RuntimeError(
            "CuTeDSL indexed attention needs an SM100 GPU (B200/B300), got "
            f"compute capability {torch.cuda.get_device_capability(q.device)}"
        )
    head_dim = FFAFwdSm100Index.head_dim
    if q.shape[-1] != head_dim:
        raise ValueError(
            f"CuTeDSL indexed attention needs head_dim == head_dim_v == {head_dim}; "
            f"got {q.shape[-1]}"
        )
    # One index row has to fill a whole 128-row Q tile.
    return pad_rows_to_tile(q), cutedsl_index_sparse_indices(index_map)


def cutedsl_index_sparse_indices(index_map: torch.Tensor) -> torch.Tensor:
    """index_map [1, q_rows, topk] -> int32 [q_rows, 1, topk_aligned]."""
    topk = index_map.shape[-1]
    idx = index_map.permute(1, 0, 2)  # [q_rows, 1, topk], kernel-side nhk == 1
    pad = (-topk) % FFAFwdSm100Index.topk_align
    if pad:
        idx = F.pad(idx, (0, pad), value=-1)
    return idx.to(torch.int32).contiguous()


def pad_rows_to_tile(x: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Pad dim 1 of a packed [q_rows, q_tile_padded, ...] tensor to tile_m."""
    tile_m = FFAFwdSm100Index.tile_m
    pad = tile_m - x.shape[1]
    if pad <= 0:
        return x
    return F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad), value=value)


def choose_index_sparse_passes(
    k: torch.Tensor, padded_topk: int, max_kv_span: int | None
) -> int | None:
    if max_kv_span is None:
        return None
    total_k, kv_heads, head_dim = k.shape
    default_passes = num_k_passes_default(
        total_k,
        kv_heads,
        head_dim,
        k.element_size(),
        padded_topk,
        torch.cuda.get_device_properties(k.device).L2_cache_size,
        rows_sorted=True,
    )
    # TODO: Improve the backward K-pass heuristic.
    # - Default multi-pass: budget about half of L2 per sorted K/V chunk,
    #   including FP32 dK/dV. Skip splitting when top-k per pass is too small.
    #   Extra passes add launches, Q/dO reloads, and partial dQ accumulation.
    # - Single-pass override: use one pass if every sample's KV span is at
    #   most one chunk wide. Actual index locality and L2 contention between
    #   concurrently processed samples can differ from that estimate.
    # - Follow-up: estimate the active KV working set from both factors and
    #   weigh the expected cache reuse against the cost of splitting.
    chunk_size = (total_k + default_passes - 1) // default_passes
    return 1 if default_passes > 1 and max_kv_span <= chunk_size else None


def sparse_gqa_packed_torch_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed indexed GQA reference: gather selected KV, then SDPA in fp32.

    q          [q_rows, q_tile, hd]
    k / v      [sk, 1, hd]
    index_map  [1, q_rows, topk]  (``-1`` = pad)

    ``S = Q @ K^T * scale + bias``, ``LSE = logsumexp(S)``,
    ``P = exp(S - LSE)``, ``O = P @ V``.
    """
    assert k.shape[1] == v.shape[1] == 1 and index_map.shape[0] == 1

    idx = index_map[0]
    sk = k.shape[0]
    valid = (idx >= 0) & (idx < sk)
    safe = idx.long().clamp(0, max(sk - 1, 0))
    qf = q.float()
    kf = k[safe, 0].float()
    vf = v[safe, 0].float()

    attn_bias = torch.zeros(
        qf.shape[0], 1, idx.shape[-1], dtype=qf.dtype, device=q.device
    )
    attn_bias.masked_fill_(~valid[:, None, :], float("-inf"))

    attn_weight = qf @ kf.transpose(-2, -1) * softmax_scale
    attn_weight = attn_weight + attn_bias
    lse = attn_weight.logsumexp(dim=-1, keepdim=True)
    attn_weight = torch.exp(attn_weight - lse)
    attn_weight = attn_weight.masked_fill(~valid[:, None, :], 0)
    out = attn_weight @ vf
    return out.to(q.dtype).contiguous(), lse.squeeze(-1).contiguous()


def sparse_gqa_packed_triton_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
    BK_FWD: int,
    BK_BWD: int,
    BWD_AUTOTUNE: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if v.shape[-1] != q.shape[-1]:
        raise ValueError(
            "Packed Triton DSA sparse backend requires head_dim_v == head_dim; "
            f"got {v.shape[-1]} vs {q.shape[-1]}"
        )
    out, lse_log2 = sparse_gqa_packed_attn(
        q, k, v, index_map, softmax_scale, BK_FWD, BK_BWD, BWD_AUTOTUNE
    )
    return out, lse_log2 * 0.6931471805599453


def packed_ffa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
    *,
    use_index_sparse: bool,
    triton_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply FFA to packed query tiles and flattened KV rows selected by index_map."""
    topk = index_map.shape[-1]
    q_rows = q.shape[0]
    q_tile_padded = q.shape[1]
    if topk == 0:
        out = q.new_zeros(q_rows, q_tile_padded, v.shape[-1])
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    pack_gqa = q_tile_padded > 1

    if use_index_sparse:
        with nvtx.record("DSA/index_sparse_convert"):
            index_sparse_indices = index_map_to_index_sparse_indices(index_map)

        if triton_backward:
            return _ffa_with_triton_backward(
                q,
                k,
                v,
                index_map,
                softmax_scale=softmax_scale,
                pack_gqa=pack_gqa,
                index_sparse_indices=index_sparse_indices,
            )

        with nvtx.record("DSA/ffa_index_sparse_forward"):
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
        return out, meta.lse

    ref_block_size = (64, 128) if q_tile_padded <= 64 else (128, 128)

    if triton_backward:
        return _ffa_with_triton_backward(
            q,
            k,
            v,
            index_map,
            softmax_scale=softmax_scale,
            pack_gqa=pack_gqa,
            ref_block_size=ref_block_size,
        )

    with nvtx.record("DSA/range_build"):
        k_idx = index_map.reshape(-1)
        q_idx = (
            torch.arange(q_rows, device=q.device, dtype=torch.int32)
            .view(-1, 1)
            .expand(q_rows, topk)
            .reshape(-1)
        )

        valid_k = (k_idx >= 0) & (k_idx < k.shape[0])
        q_idx = q_idx[valid_k]
        k_idx = k_idx[valid_k]
    if q_idx.numel() == 0:
        out = q.new_zeros(q_rows, q_tile_padded, v.shape[-1])
        lse = q.new_full((q_rows, q_tile_padded), float("-inf"), dtype=torch.float32)
        return out, lse

    with nvtx.record("DSA/ffa_bwd_ranges_forward"):
        q_ranges = torch.stack((q_idx, q_idx + 1), dim=-1).contiguous()
        k_ranges = torch.stack((k_idx, k_idx + 1), dim=-1).contiguous()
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
    return out, meta.lse
