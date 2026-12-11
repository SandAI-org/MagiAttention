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

"""Select key indices from score tensors or projected query and key features."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Literal, TypeAlias

import torch
import triton
from quack.gemm_interface import gemm

from magi_attention.common.enum import IndexerKernelBackend
from magi_attention.kernel.cutedsl.candidate_topk import (
    row_kth_largest,
    select_topk_from_candidates,
    select_topk_from_queued_scores,
)
from magi_attention.kernel.cutedsl.fused_score_topk_sm90 import (
    _DEFAULT_CLUSTER_U8,
    _DEFAULT_TILE_U8,
    fused_score_topk_sm90,
)
from magi_attention.kernel.cutedsl.fused_score_topk_sm100 import fused_score_topk_sm100
from magi_attention.kernel.cutedsl.radix_topk import radix_topk as radix_topk_cutedsl
from magi_attention.kernel.cutedsl.stream_topk import stream_topk
from magi_attention.kernel.triton import fused_score_topk as score_kernels
from magi_attention.kernel.triton import varlen_topk as varlen_kernels
from magi_attention.kernel.triton.fused_score_topk import tf32_round
from magi_attention.kernel.triton.radix_topk import (
    _SAMPLE_NB,
    _SAMPLE_SB,
    candidate_cap,
)
from magi_attention.kernel.triton.radix_topk import radix_topk as radix_topk_triton
from magi_attention.utils.arch import is_blackwell, is_hopper

_FB_SLOTS = 256
_FB_SCORE_BLOCK = 64
_FB_SCORE_COLS = 8
_CAND_WARPS = 16
_EPI_MODE = "wordasm"
_TILE = (128, 160, 32, True)
_CLUSTER = (2, 1, 1)
_THRESH_PASSES = 3
_THRESH_M_TARGET = 192
_THRESH_CHUNK_BYTES = 512 << 20
_SAMPLE_IDX_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


TopKBackend: TypeAlias = Literal["triton", "radix", "stream", "torch"]


# ---------------------------------------------------------------------------
# Selection from materialized scores
# ---------------------------------------------------------------------------


def select_topk(
    scores: torch.Tensor,
    k: int,
    *,
    backend: TopKBackend = "triton",
    sorted: bool = False,
    out_dtype: torch.dtype = torch.int64,
    end: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select the k highest-scoring indices along the last dimension.

    Args:
        scores: Tensor of scores, with keys on the last dimension.
        k: Number of indices to select per row.
        backend: Triton radix selection preserves PyTorch's index order for
            FP32 and BF16. The CuTeDSL radix and stream implementations emit
            indices in ascending order and break ties by key index. Stream
            takes FP16 and BF16 scores.
        sorted: Order selected indices by descending score (Triton, radix, or Torch).
        out_dtype: Index dtype, int32 or int64.
        end: Optional valid prefix length per row for the stream backend.

    Returns:
        Key indices with shape [*scores.shape[:-1], k].
    """
    if out_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Unsupported top-k index dtype {out_dtype!r}")
    if end is not None and backend != "stream":
        raise ValueError("Per-row prefix lengths require the stream top-k backend")

    match backend:
        case "triton":
            shape = scores.shape
            rows = scores.reshape(math.prod(shape[:-1]), shape[-1])
            indices = radix_topk_triton(rows, k).reshape(*shape[:-1], k).to(out_dtype)
        case "radix":
            indices = radix_topk_cutedsl(scores, k, out_dtype=out_dtype)
        case "stream":
            if sorted:
                raise ValueError(
                    "The stream top-k backend returns indices in key order"
                )
            indices = stream_topk(scores, k, end=end, out_dtype=out_dtype)
        case "torch":
            return scores.topk(k, dim=-1, sorted=sorted).indices.to(out_dtype)
        case _:
            raise ValueError(f"Unsupported top-k backend {backend!r}")

    if sorted:
        order = (
            scores.gather(-1, indices.long())
            .sort(dim=-1, descending=True, stable=True)
            .indices
        )
        indices = indices.gather(-1, order)

    return indices


# ---------------------------------------------------------------------------
# Fused score selection for one query and key group
# ---------------------------------------------------------------------------


def _threshold_sub_stride(S: int) -> int:
    """Choose a stride that samples at most 8,192 keys."""
    return max(1, -(-S // (_SAMPLE_NB * _SAMPLE_SB)))


def _adaptive_sub_stride(
    S: int, k: int, alpha: float, m_target: int | None = None
) -> int:
    """Increase the sample when the expected candidate count is too small."""
    m_target = _THRESH_M_TARGET if m_target is None else int(m_target)
    base = _threshold_sub_stride(S)
    if m_target <= 0 or alpha <= -1.0:
        return base
    want = int(math.ceil(m_target * S / ((1.0 + alpha) * k)))
    if want <= _SAMPLE_NB * _SAMPLE_SB:
        return base
    want = min(want, S)
    return max(1, S // want)  # ceil(S / sub) >= want


def _threshold_sample_indices(S: int, sub: int, device: torch.device) -> torch.Tensor:
    """Sample a deterministic offset per stratum to avoid aliasing periodic scores."""
    key = (S, sub, device)
    idx = _SAMPLE_IDX_CACHE.get(key)
    if idx is None:
        n = -(-S // sub)
        j = torch.arange(n, dtype=torch.int64)
        if sub == 1:
            idx = j * sub
        else:
            h = (j * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
            h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
            h = h ^ (h >> 16)
            width = torch.clamp(S - j * sub, max=sub)  # the last stratum may be short
            idx = j * sub + h % width
        idx = idx.to(device)
        if len(_SAMPLE_IDX_CACHE) >= 256:
            _SAMPLE_IDX_CACHE.pop(next(iter(_SAMPLE_IDX_CACHE)))
        _SAMPLE_IDX_CACHE[key] = idx
    return idx


def _mask_bitmap_samples(
    scores: torch.Tensor, exclude: ExcludedKeys, sample_keys: torch.Tensor
) -> None:
    rows, columns = exclude.words.shape[0], sample_keys.numel()
    score_kernels.mask_sample_bitmap_kernel[(rows, triton.cdiv(columns, 256))](
        scores,
        exclude.words,
        sample_keys,
        rows,
        columns,
        scores.stride(0),
        exclude.words.shape[1],
        256,
    )


def supports_fused_score_topk(
    rows: int,
    keys: int,
    k: int,
    *,
    device: torch.device,
) -> bool:
    """Check single-pool row, key, and top-k limits for the given device."""
    if device.type != "cuda":
        return False
    if is_hopper(device):
        return rows > 0 and 0 < k < keys

    return is_blackwell(device) and (
        64 <= rows
        and 32768 <= keys <= 524288
        and 0 < k <= 8192
        and k % 256 == 0
        and k < keys
    )


def fused_score_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    k: int,
    *,
    alpha: float = 0.5,
    cap: int | None = None,
    sub: int | None = None,
    debug: dict[str, object] | None = None,
    tile: tuple[int, int, int, bool] | None = None,
    cluster: tuple[int, int, int] | None = None,
    packed: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    order: Literal["key", "buffer"] = "key",
    a_is_tf32: bool = False,
    thresh_passes: int | None = None,
    exclude: ExcludedKeys | None = None,
    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select keys from projected dot products without writing a full score matrix.

    Args:
        query: CUDA features with shape [query rows, feature width].
        key: CUDA features with shape [key rows, feature width].
        k: Number of keys to select per query row.
        alpha: Oversampling factor for the candidate threshold.
        cap: Candidate capacity per row.
        sub: Optional stride of the key samples used to find the cutoff.
        debug: Optional dictionary for device-side candidate diagnostics.
        tile: Optional Hopper GEMM tile.
        cluster: Optional Hopper GEMM cluster shape.
        packed: Index encoding as (key offset, group count, group stride).
            When supplied, only indices are returned.
        out: Optional contiguous int32 output of shape [query rows, k] for packed indices.
        order: Packed index order, by key or by candidate buffer position.
        a_is_tf32: Whether the FP32 query features are already rounded to TF32.
        thresh_passes: Optional radix pass count for the sample threshold.
        exclude: Per-query key intervals excluded from selection.
        scales: Optional per-row scales for uint8 features on Hopper. Key scales
            must be shared by all rows within each GEMM key tile.

    Returns:
        Top-k indices and, outside packed mode, the corresponding FP32 scores.
    """
    A, kf = query, key
    if A.ndim != 2 or kf.ndim != 2 or A.shape[1] != kf.shape[1]:
        raise ValueError(
            f"Expected query/key matrices with a shared feature width, got {A.shape} and {kf.shape}"
        )
    if not A.is_cuda or A.device != kf.device:
        raise ValueError("Query and key features must be on the same CUDA device")
    sm100 = is_blackwell(A.device)
    if not sm100 and not is_hopper(A.device):
        raise ValueError("Fused score top-k requires Hopper or Blackwell")

    lowprec = scales is not None
    dtype = torch.uint8 if lowprec else torch.float32
    if A.dtype != dtype or kf.dtype != dtype:
        raise ValueError(f"Fused score top-k expects {dtype} query and key features")
    sa = sk = None
    if scales is not None:
        sa, sk = scales
        if (
            sa.shape != (A.shape[0],)
            or sk.shape != (kf.shape[0],)
            or sa.device != A.device
            or sk.device != A.device
        ):
            raise ValueError(
                "Expected one scale per query and key row on the feature device"
            )
        sa, sk = sa.contiguous(), sk.contiguous()
        cluster = cluster or _DEFAULT_CLUSTER_U8
    if exclude is not None and lowprec:
        raise ValueError("fused_score_topk: exclude= is fp32-only")
    thresh_passes = _THRESH_PASSES if thresh_passes is None else int(thresh_passes)

    R, K = A.shape
    S = kf.shape[0]
    if sm100 and (
        lowprec
        or K != 1024
        or debug is not None
        or not supports_fused_score_topk(R, S, k, device=A.device)
    ):
        raise ValueError("Unsupported SM100 score-filter shape or diagnostic mode")
    if K & (K - 1) or K < (128 if lowprec else 32) or K > 1024:
        raise ValueError(
            f"fused_score_topk: K={K} must be a power of two in [32, 1024] (128 for u8)"
        )
    if not (1 <= k < S):
        raise ValueError(f"fused_score_topk: k={k} must be in [1, S={S})")
    if cap is None:
        cap = candidate_cap(k)
    if cap < k or cap & (cap - 1):
        raise ValueError(f"cap must be a power of two >= k, got {cap}")
    tile = tile or (_DEFAULT_TILE_U8 if lowprec else _TILE)
    cluster = cluster or _CLUSTER
    BN = 128 if sm100 else tile[1]
    dev = A.device
    A = A.contiguous() if (lowprec or a_is_tf32) else tf32_round(A)
    kf = kf.contiguous()

    # 1. threshold from the sub-sampled keys (u8: from the dequantized operands)
    if sub is None:
        sub = _adaptive_sub_stride(S, k, alpha)
    S_sub = -(-S // sub)
    sidx = _threshold_sample_indices(S, sub, dev)
    # contiguous and 8-aligned, otherwise cuBLAS picks a slow strided kernel
    kf_sub = torch.empty(-(-S_sub // 8) * 8, K, dtype=torch.float32, device=dev)
    kf_sub[S_sub:].zero_()
    if sa is not None and sk is not None:
        kf_sub[:S_sub] = (
            kf.index_select(0, sidx).float() * sk.index_select(0, sidx)[:, None]
        )
        A_est = A.float() * sa[:, None]
    else:
        torch.index_select(kf, 0, sidx, out=kf_sub[:S_sub])
        A_est = A
    cols = None
    if exclude is not None:
        if (
            exclude.words.shape != (R, triton.cdiv(S, BN) * BN // 32)
            or exclude.num_keys != S
        ):
            raise ValueError(
                f"Exclusion bitmap {tuple(exclude.words.shape)} for {exclude.num_keys} keys "
                f"does not match {R} query rows, {S} keys, and key tile width {BN}"
            )
        # the threshold must come from the non-excluded keys: their sampled
        # columns -> -inf (else the window keys, the highest scores of a row,
        # lift the threshold above the k-th non-window score: count < k, fallback)
        if not sm100:
            cols = exclude.sample_cols(sidx, sub)
    m = int(math.ceil((1.0 + alpha) * k * S_sub / S))
    m = max(1, min(m, S_sub))
    if S_sub > _SAMPLE_NB * _SAMPLE_SB:
        # F1 wide sample (wider than the 8192-lane kernels): the sample scores
        # in row chunks, the exact m-th largest per row by torch.topk (NaN
        # counts as the largest, as in the radix select)
        t = torch.empty(R, dtype=torch.float32, device=dev)
        rc = max(1, min(R, _THRESH_CHUNK_BYTES // (kf_sub.shape[0] * 4)))
        for r0 in range(0, R, rc):
            r1 = min(R, r0 + rc)
            sc_sub = torch.matmul(
                A_est[r0:r1], kf_sub.T
            )  # TF32 (allow_tf32) or fp32: an estimate either way
            if sm100 and exclude is not None:
                score_kernels.mask_sample_bitmap_kernel[
                    (r1 - r0, triton.cdiv(S_sub, 256))
                ](
                    sc_sub,
                    exclude.words[r0:r1],
                    sidx,
                    r1 - r0,
                    S_sub,
                    sc_sub.stride(0),
                    exclude.words.shape[1],
                    256,
                )
            if cols is not None and cols.shape[1]:
                score_kernels.mask_sample_columns_kernel[(r1 - r0,)](
                    sc_sub,
                    cols[r0:r1],
                    sc_sub.stride(0),
                    cols.shape[1],
                    BLOCK=256,
                    num_warps=4,
                )
            t[r0:r1] = torch.topk(
                sc_sub[:, :S_sub], m, dim=1, largest=True, sorted=True
            ).values[:, m - 1]
            del sc_sub
    else:
        sc_sub = torch.matmul(
            A_est, kf_sub.T
        )  # TF32 (allow_tf32) or fp32: an estimate either way
        if sm100 and exclude is not None:
            _mask_bitmap_samples(sc_sub, exclude, sidx)
        if cols is not None and cols.shape[1]:
            score_kernels.mask_sample_columns_kernel[(R,)](
                sc_sub, cols, sc_sub.stride(0), cols.shape[1], BLOCK=256, num_warps=4
            )

        # the exact m-th largest of the sample (radix select, one CTA per row),
        # or its lower bound with fewer passes
        t = row_kth_largest(sc_sub[:, :S_sub], m, 8192, passes=thresh_passes)

    # 2. GEMM + filter
    num_n = triton.cdiv(S, BN)
    stride = cap + BN
    cand = torch.empty(R, stride, dtype=torch.int64, device=dev)
    count = torch.zeros(R, dtype=torch.int32, device=dev)
    tile_base = torch.empty(num_n, R, dtype=torch.int32, device=dev)
    tile_cnt = torch.empty(num_n, R, dtype=torch.int32, device=dev)
    tile_off = torch.empty(num_n, R, dtype=torch.int32, device=dev)
    # the CuTe selection finds the runs in the buffer: the GEMM skips the
    # per-(tile, row) records unless the Triton selection (or a debug caller) reads them
    max_cute_tiles = 4096 if sm100 else 1024
    cute_sel = num_n <= max_cute_tiles
    records = not cute_sel or debug is not None
    if sm100:
        fused_score_topk_sm100(
            A, kf, t, cand, count, cap, exclude.words if exclude is not None else None
        )
    else:
        fused_score_topk_sm90(
            A,
            kf,
            t,
            cand,
            count,
            tile_base,
            tile_cnt,
            cap,
            tile,
            _EPI_MODE,
            cluster,
            scales=(sa, sk) if lowprec else None,
            records=records,
            win=exclude.words if exclude is not None else None,
        )
    # 3. candidate selection
    flag = torch.empty(R, dtype=torch.int32, device=dev)
    if packed is not None:
        if not cute_sel:
            raise ValueError(
                "fused_score_topk packed=: needs the CuTe candidate selection "
                f"(at most {max_cute_tiles} column tiles)"
            )
        if out is None:
            out = torch.empty(R, k, dtype=torch.int32, device=dev)
        elif out.shape != (R, k) or out.dtype != torch.int32 or not out.is_contiguous():
            raise ValueError(
                f"fused_score_topk packed=: out must be a contiguous int32 [{R}, {k}], got {tuple(out.shape)} {out.dtype}"
            )
        out_i = out
        out_v = torch.empty(0, dtype=torch.float32, device=dev)  # not written
    else:
        out_i = torch.empty(R, k, dtype=torch.int64, device=dev)
        out_v = torch.empty(R, k, dtype=torch.float32, device=dev)
    # Hopper's ordered CuTe selector keeps the candidate keys and packed
    # output staging in shared memory. Queue wider rows for exact selection.
    ordered = packed is None or order == "key"
    select_cap = min(cap, 32768) if cute_sel and not sm100 and ordered else cap
    # rows with at most cap / 2 candidates (the usual case: cap >= 4 k, count
    # ~ (1 + alpha) k) on half the lanes; 16 warps (more warps make the 31
    # cross-warp reductions of the bisection slower)
    tier = select_cap // 2 if 2 * k <= select_cap // 2 and select_cap >= 2048 else 0
    slot = torch.zeros(1, dtype=torch.int32, device=dev)
    row_slot = torch.empty(R, dtype=torch.int32, device=dev)
    slot_row = torch.empty(
        R, dtype=torch.int32, device=dev
    )  # every flagged row, in slot order
    if cute_sel:
        select_topk_from_candidates(
            cand,
            count,
            tile_cnt,
            tile_base,
            k,
            select_cap,
            tier,
            BN,
            out_i,
            out_v,
            flag,
            slot,
            row_slot,
            slot_row,
            R,
            packed=packed,
            order=order,
        )
    else:
        score_kernels.candidate_offsets_kernel[(R,)](
            tile_cnt, tile_off, R, num_n, NT=1024, num_warps=4
        )
        score_kernels.select_candidates_kernel[(R,)](
            cand,
            count,
            tile_cnt,
            tile_off,
            tile_base,
            flag,
            slot,
            row_slot,
            slot_row,
            out_i,
            out_v,
            R,
            num_n,
            k,
            BN=BN,
            CAP=cap,
            STRIDE=stride,
            FB_SLOTS=R,
            TIER=tier,
            num_warps=_CAND_WARPS,
        )

    # 4. fallback: the flagged rows' scores recomputed into L2-resident slots
    # (grid exits at once when nothing is flagged), then the exact selection.
    # F2: the slots are reused in rounds of FB_SLOTS flagged rows (round r:
    # slot_row[r FB_SLOTS:]); every round is an unconditional pair of
    # early-exit launches (no host sync), so the rounds cover all R rows.
    fb_slots = max(1, min(_FB_SLOTS, R))
    scratch = torch.empty(fb_slots, S, dtype=torch.float32, device=dev)
    lp_kw = dict(LOWPREC=True, sa_ptr=sa, sk_ptr=sk) if lowprec else {}
    if exclude is not None:
        lp_kw = dict(win_ptr=exclude.words, NWR=exclude.words.shape[1], WIN=True)
    rounds = triton.cdiv(R, fb_slots)
    # A 64-column FP32 tile with 1024 features alone exceeds Hopper SMEM.
    fb_block, fb_cols = (
        (32, 4) if sm100 or K == 1024 else (_FB_SCORE_BLOCK, _FB_SCORE_COLS)
    )
    fb_grid = triton.cdiv(S, fb_block * fb_cols)
    for rnd in range(rounds):
        base = rnd * fb_slots
        score_kernels.rescore_rows_kernel[(fb_grid,)](
            A,
            kf,
            slot,
            slot_row,
            scratch,
            R,
            S,
            fb_slots,
            K=K,
            BLOCK=fb_block,
            num_warps=4,
            num_stages=1,
            COLS=fb_cols,
            slot_base=base,
            **lp_kw,
        )

        select_topk_from_queued_scores(
            scratch,
            slot,
            slot_row,
            out_i,
            out_v,
            k,
            fb_slots,
            packed=packed,
            slot_base=base,
        )
    covered = rounds * fb_slots
    if debug is not None:
        debug.update(
            threshold=t,
            count=count,
            flag=flag,
            m=m,
            cap=cap,
            sub=sub,
            slots=slot,
            row_slot=row_slot,
            tile_base=tile_base,
            tile_cnt=tile_cnt,
            fb_rounds=rounds,
            fb_covered=covered,
        )
    if packed is not None:
        return out_i, None
    return out_i, out_v


# ---------------------------------------------------------------------------
# Fused score selection for packed query and key groups
# ---------------------------------------------------------------------------


def _select_wide_pools(
    query: torch.Tensor,
    key: torch.Tensor,
    bitmap: torch.Tensor | None,
    plan: VarlenTopKLayout,
    ids: torch.Tensor,
    scores: torch.Tensor | None,
) -> None:
    """Score and select groups whose candidate budget exceeds the fused capacity."""
    rows = len(query)
    topk = max(plan.widths)
    max_keys = max(plan.keys)
    slots = min(rows, max(1, (512 << 20) // (4 * max_keys)))
    scratch = query.new_empty((slots, max_keys), dtype=torch.float32)
    slot_rows = torch.arange(rows, dtype=torch.int32, device=query.device)
    count = torch.full((1,), rows, dtype=torch.int32, device=query.device)
    for first in range(0, rows, slots):
        _score_varlen_rows(
            query,
            key,
            bitmap,
            plan,
            scratch,
            width=max_keys,
            first=first,
            rows=min(slots, rows - first),
        )
        select_topk_from_queued_scores(
            scratch,
            count,
            slot_rows,
            ids,
            scores,
            topk,
            slots,
            slot_base=first,
            row_offsets=plan.offsets,
        )


def supports_varlen_fused_score_topk(device: torch.device) -> bool:
    """Whether a packed score filter is available on the requested device."""
    return device.type == "cuda" and (is_hopper(device) or is_blackwell(device))


def _score_varlen_rows(
    query: torch.Tensor,
    key: torch.Tensor,
    bitmap: torch.Tensor | None,
    plan: VarlenTopKLayout,
    output: torch.Tensor,
    *,
    width: int,
    first: int = 0,
    rows: int | None = None,
    offsets: torch.Tensor | None = None,
    thresholds: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    sample_keys: bool = False,
) -> None:
    """Launch one scored tile grid for a band of packed query rows."""
    rows = len(query) if rows is None else rows
    block_m, block_n = 16, 128
    varlen_kernels.score_varlen_rows_kernel[
        (triton.cdiv(rows, block_m), triton.cdiv(width, block_n))
    ](
        query,
        key,
        bitmap,
        plan.row_info,
        plan.cu_rows,
        output,
        first,
        rows,
        output.shape[-1] if counts is not None else width,
        query.shape[-1],
        64,
        block_m,
        block_n,
        offsets,
        thresholds,
        counts,
        plan.candidate_capacity if counts is not None else 0,
        sample_keys,
        num_warps=4,
        num_stages=1,
    )


def varlen_fused_score_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    bitmap: torch.Tensor | None,
    plan: VarlenTopKLayout,
    *,
    return_scores: bool = True,
    backend: IndexerKernelBackend = "auto",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select keys for independent groups with a fused score filter.

    Args:
        query: Feature rows concatenated in group order.
        key: Features arranged in the padded key panels of the plan.
        bitmap: Packed per-query key exclusions, or None if all candidates are eligible.
        plan: Query and key group layout and flat output offsets.
        return_scores: Also return one FP32 score per selected index.
        backend: Auto uses the native Blackwell filter or the Triton filter on Hopper.

    Returns:
        Flat int32 indices in group-local coordinates and optional flat scores.
        Use the plan's offsets to recover the selections for each query.
    """
    fp16 = query.dtype == torch.float16
    if query.device != key.device or (
        bitmap is not None and query.device != bitmap.device
    ):
        raise ValueError("Query, key, and exclusion bitmap must be on the same device")
    if not supports_varlen_fused_score_topk(query.device):
        raise ValueError("Varlen fused score top-k requires Hopper or Blackwell")
    match backend:
        case "auto":
            use_triton = is_hopper(query.device)
        case "triton":
            use_triton = True
        case "cutedsl" if is_blackwell(query.device):
            use_triton = False
        case _:
            raise ValueError(f"Unsupported varlen score filter backend {backend!r}")

    q = query if fp16 else tf32_round(query)
    f = q.shape[-1]
    r = len(q)
    total = sum(n * k for n, k in zip(plan.rows, plan.widths, strict=True))
    ids = torch.empty(total, dtype=torch.int32, device=q.device)
    scores = q.new_empty(total, dtype=torch.float32) if return_scores else None
    if plan.small_scores is not None:
        panel_ids, offsets, size = plan.small_scores
        scratch = q.new_empty(size)
        if use_triton:
            _score_varlen_rows(
                q, key, bitmap, plan, scratch, width=max(plan.keys), offsets=offsets
            )
        else:
            a = q.index_select(0, plan.panel_queries)
            b = key.view(-1, plan.panel_width, f)
            stripe = max(128, (16 * 1024**2 // (4 * f * len(b) * 128)) * 128)
            for first in range(0, plan.panel_width, stripe):
                width = min(stripe, plan.panel_width - first)
                # Keep the exact SM100 tensor-core score accumulation at close cutoffs.
                vals = gemm(
                    a,
                    b[:, first : first + width].float().mT,
                    cu_seqlens_m=plan.cu_panel_rows,
                    tuned=False,
                )
                varlen_kernels.store_score_stripe_kernel[
                    (len(a), triton.cdiv(width, 256))
                ](
                    vals,
                    bitmap,
                    plan.row_info,
                    plan.panels,
                    panel_ids,
                    plan.panel_queries,
                    offsets,
                    scratch,
                    first,
                    width,
                    256,
                )
        varlen_kernels.select_short_rows_kernel[(r,)](
            scratch, plan.row_info, offsets, plan.offsets, ids, scores, num_warps=8
        )
        return ids, scores
    if plan.candidate_capacity > 32768:
        _select_wide_pools(q, key, bitmap, plan, ids, scores)
        return ids, scores
    rectangular = not return_scores and len(plan.keys) == 1
    sampled = key.index_select(0, plan.sampled_keys)
    sampled_bytes = sampled.numel() * sampled.element_size()
    if use_triton:
        sample_scores = q.new_empty((r, plan.sample_count), dtype=torch.float32)
        _score_varlen_rows(
            q,
            sampled,
            bitmap,
            plan,
            sample_scores,
            width=plan.sample_count,
            sample_keys=True,
        )
    elif rectangular:
        sample_mm_kwargs = {"out_dtype": torch.float32} if fp16 else {}
        sample_scores = torch.mm(q, sampled.T, **sample_mm_kwargs)
    else:
        sampled = sampled.view(len(plan.keys), plan.sample_count, f)
        sample_scores = gemm(q, sampled.mT, cu_seqlens_m=plan.cu_rows, tuned=False)
    thresholds = q.new_empty(r, dtype=torch.float32)
    varlen_kernels.estimate_threshold_kernel[(r,)](
        sample_scores,
        bitmap,
        plan.row_info,
        plan.sample_columns,
        thresholds,
        plan.sample_count,
        plan.candidate_capacity,
        plan.one_percent_sampling,
    )
    del sampled, sample_scores
    topk = max(plan.widths)
    cap = plan.candidate_capacity
    counts = torch.zeros(r, dtype=torch.int32, device=q.device)
    flags = torch.empty_like(counts)
    row_slot = torch.empty_like(counts)
    state = counts.new_zeros(4)
    counter = state[:1]
    slot_row = torch.empty_like(counts)
    max_keys = max(plan.keys)
    buf = torch.empty(
        max(len(output) for output, *_ in plan.score_waves),
        cap + 128,
        dtype=torch.int64,
        device=q.device,
    )
    if use_triton:
        rows = torch.arange(r, dtype=torch.int32, device=q.device)
        waves = tuple((output, None, None, None) for output in rows.split(len(buf)))
    else:
        waves = plan.score_waves
    first = 0
    for output, tiles, qids, cu in waves:
        n = len(output)
        candidates = buf[:n]
        counts[:n].zero_()
        if use_triton:
            _score_varlen_rows(
                q,
                key,
                bitmap,
                plan,
                candidates,
                width=max_keys,
                first=first,
                rows=n,
                thresholds=thresholds,
                counts=counts[:n],
            )
        elif rectangular:
            # A single pool has contiguous Q rows per wave and a contiguous
            # valid K prefix. Reuse the bounded candidate buffer across waves.
            rows = slice(first, first + n)
            fused_score_topk_sm100(
                q[rows],
                key[:max_keys],
                thresholds[rows],
                candidates,
                counts[:n],
                cap,
                bitmap.view(r, -1)[rows] if bitmap is not None else None,
            )
        else:
            fused_score_topk_sm100(
                q.index_select(0, qids),
                key.view(-1, plan.panel_width, f),
                thresholds.index_select(0, output),
                candidates,
                counts[:n],
                cap,
                bitmap,
                panels=tiles,
                cu_rows=cu,
            )
        first += n
        select_topk_from_candidates(
            candidates,
            counts[:n],
            counter,
            counter,
            topk,
            cap,
            0,
            128,
            ids,
            scores,
            flags,
            counter,
            row_slot,
            slot_row,
            r,
            output_rows=output,
            row_offsets=plan.offsets,
            key_tiles=triton.cdiv(max(plan.keys), 128),
        )
    # Valid zero-query rows tie at every non-window key, a common stress
    # case for a newly initialized or fully masked query. Reuse the retired
    # flag/slot arrays for exact tie completion and remaining correction work.
    varlen_kernels.check_zero_queries_kernel[(r,)](q, slot_row, state, flags, f)
    grid = (2 * torch.cuda.get_device_properties(q.device).multi_processor_count,)
    varlen_kernels.check_finite_keys_kernel[grid](key, key.numel(), state, 2048)
    varlen_kernels.finish_zero_queries_kernel[(r,)](
        slot_row,
        flags,
        state,
        row_slot,
        bitmap,
        plan.row_info,
        plan.offsets,
        ids,
        scores,
        512,
    )
    slot_row = row_slot
    counter = state[3:]
    # All filtering has finished. Reuse the candidate allocation for the
    # exact correction. The device count gates every round without a host read.
    reusable_slots = buf.numel() * 2 // max_keys
    # If sampling already used more storage than filtering, use that budget
    # for a wider correction wave. The sampled keys and candidates are dead.
    slots = min(r, max(1, reusable_slots, sampled_bytes // (4 * max_keys)))
    if slots <= reusable_slots:
        scratch = (
            buf.view(torch.float32).flatten()[: slots * max_keys].view(slots, max_keys)
        )
    else:
        del candidates, buf
        scratch = q.new_empty((slots, max_keys), dtype=torch.float32)
    # Each wave reuses the full GPU and the same bounded scratch. The device
    # queue length gates the work, including on CUDA graph replay.
    for first_slot in range(0, r, slots):
        varlen_kernels.rescore_rows_kernel[grid](
            q,
            key,
            slot_row,
            counter,
            bitmap,
            plan.row_info,
            scratch,
            first_slot,
            slots,
            max_keys,
            f,
            128,
            num_warps=4,
            num_stages=1,
        )
        select_topk_from_queued_scores(
            scratch,
            counter,
            slot_row,
            ids,
            scores,
            topk,
            slots,
            slot_base=first_slot,
            row_offsets=plan.offsets,
        )
    return ids, scores


# ---------------------------------------------------------------------------
# Fused selection layouts and exclusion maps
# ---------------------------------------------------------------------------


def upload_table_to_device(
    values: torch.Tensor | Sequence[int | Sequence[int]],
    device: torch.device,
) -> torch.Tensor:
    """Copy an integer metadata table to the target device from pinned memory."""
    return (
        torch.as_tensor(values, dtype=torch.int32)
        .pin_memory()
        .to(device, non_blocking=True)
    )


def _candidate_capacity(topk: int) -> int:
    return max(4096, 2 * triton.next_power_of_2(topk))


@dataclass
class VarlenTopKLayout:
    """Packed row counts, key counts, and selected widths for each group."""

    rows: tuple[int, ...]
    keys: tuple[int, ...]
    widths: tuple[int, ...]
    panel_width: int
    key_starts: tuple[int, ...]
    cu_rows: torch.Tensor
    cu_panel_rows: torch.Tensor
    panels: torch.Tensor
    row_info: torch.Tensor
    bitmap_words: int
    offsets: torch.Tensor
    panel_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sample_columns: torch.Tensor
    score_waves: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
    ]
    sample_count: int
    key_bases: torch.Tensor
    small_scores: tuple[torch.Tensor, torch.Tensor, int] | None
    uniform_workspace: int
    candidate_capacity: int
    one_percent_sampling: bool

    @classmethod
    def build(
        cls,
        rows: Sequence[int],
        keys: Sequence[int],
        widths: Sequence[int],
        device: torch.device,
    ) -> VarlenTopKLayout:
        """Plan a padded key panel layout and packed selection offsets.

        Args:
            rows: Query row count per group.
            keys: Number of valid keys per group.
            widths: Number of selected keys per query in each group.
            device: CUDA device for the metadata tables.
        """
        if not rows or len(rows) != len(keys) or len(rows) != len(widths):
            raise ValueError("Expected one row count, key count and top-k per group")
        if any(
            r < 0 or not 0 < k <= n for r, n, k in zip(rows, keys, widths, strict=True)
        ) or not sum(rows):
            raise ValueError(
                "Expected at least one query row and 0 < top-k <= keys for each group"
            )

        # A key panel is the N dimension of a grouped GEMM. Balance the
        # unused last panel against repeated Q features at panel boundaries.
        panel_sizes = sorted(
            {triton.cdiv(n, 128 * k) * 128 for n in keys for k in range(1, 17)}
        )
        panel = min(
            panel_sizes,
            key=lambda size: sum(
                triton.cdiv(n, size) * (size + r)
                for r, n in zip(rows, keys, strict=True)
            ),
        )
        cu = list(accumulate(rows, initial=0))
        n_panels = [triton.cdiv(n, panel) for n in keys]
        starts = list(accumulate((p * panel for p in n_panels), initial=0))
        panels, counts, q_indices, records, out_offsets, sampled, sample_cols = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        bit_offset = out = 0
        ns = 4096 if max(keys) > 65536 else 1024
        cap = _candidate_capacity(max(widths))
        # Pool budgets are integral. Match 1% rounded up or down, and keep
        # mixed-budget packs on the ordinary midpoint sampler.
        one_percent_sampling = (
            ns == 4096
            and cap <= 32768
            and all(
                n // 100 <= k <= triton.cdiv(n, 100)
                for n, k in zip(keys, widths, strict=True)
            )
        )
        strata = torch.arange(ns, dtype=torch.int64)
        if one_percent_sampling:
            # Midpoints can repeatedly hit the same phase of a structured KV
            # layout. Jitter within each stratum without consuming training RNG.
            generator = torch.Generator(device="cpu").manual_seed(0)
            scale = 1 << 16
            sample_positions = strata * scale + torch.randint(
                scale, (ns,), generator=generator
            )
        else:
            scale = 2
            sample_positions = strata * scale + 1
        for i, (r, n, k) in enumerate(zip(rows, keys, widths, strict=True)):
            words = triton.cdiv(n, 128) * 4
            # Deterministic stratified samples only estimate a threshold.
            # Both overfull and underfull candidate sets are corrected on device.
            col = sample_positions * n // (scale * ns)
            sampled.append(col + starts[i])
            sample_cols.append(col)
            for offset in range(0, n, panel):
                panels.append(
                    (cu[i], r, offset, min(n - offset, panel), bit_offset, words)
                )
                counts.append(r)
                q_indices.append(torch.arange(cu[i], cu[i + 1], dtype=torch.int32))
            # Per-row fields: key base, key count, bitmap offset, top-k,
            # pool index, and first query row of this pool.
            rec = torch.empty((r, 6), dtype=torch.int32)
            rec[:, 0] = starts[i]
            rec[:, 1] = n
            rec[:, 2] = bit_offset + torch.arange(r, dtype=torch.int32) * words
            rec[:, 3] = k
            rec[:, 4] = i
            rec[:, 5] = cu[i]
            records.append(rec)
            out_offsets.append(out + torch.arange(r, dtype=torch.int32) * k)
            out += r * k
            bit_offset += r * words

        def put(v: torch.Tensor | Sequence[int | Sequence[int]]) -> torch.Tensor:
            return upload_table_to_device(v, device)

        # Reuse candidate scratch across contiguous row bands. The cap is on
        # live candidates, independent of pool boundaries and sample count.
        largest = max(r * n for r, n in zip(rows, keys, strict=True))
        # Uniform groups can reuse a larger candidate workspace across row bands.
        uniform_workspace = (
            min(256 << 20, 4 * out) if len(set(zip(rows, keys, widths))) == 1 else 0
        )
        scratch_bytes = min(512 << 20, max(80 << 20, largest // 2, uniform_workspace))

        def wave_count(capacity: int) -> int:
            band = max(128, (scratch_bytes // ((capacity + 128) * 8 * 128)) * 128)
            return triton.cdiv(cu[-1], band)

        num_waves = wave_count(cap)
        if one_percent_sampling:
            # Widen only within the original wave count and scratch budget.
            wider = min(32768, triton.cdiv(3 * max(widths), 1024) * 1024)
            if wider > cap and wave_count(wider) == num_waves:
                cap = wider
        waves = []
        for i in range(num_waves):
            output = []
            tiles = []
            qids = []
            lens = []
            for pool, r in enumerate(rows):
                lo = i * r // num_waves
                hi = (i + 1) * r // num_waves
                output.append(
                    torch.arange(cu[pool] + lo, cu[pool] + hi, dtype=torch.int32)
                )
            out_base = 0
            for pool, (r, n) in enumerate(zip(rows, keys, strict=True)):
                lo = i * r // num_waves
                hi = (i + 1) * r // num_waves
                nf = triton.cdiv(n, panel)
                for params in panels[
                    starts[pool] // panel : starts[pool] // panel + nf
                ]:
                    base, _, col, valid, bit, words = params
                    tiles.append(
                        (out_base, hi - lo, col, valid, bit + lo * words, words)
                    )
                    qids.append(torch.arange(base + lo, base + hi, dtype=torch.int32))
                    lens.append(hi - lo)
                out_base += hi - lo
            waves.append(
                (
                    put(torch.cat(output)),
                    put(tiles),
                    put(torch.cat(qids)),
                    put(list(accumulate(lens, initial=0))),
                )
            )
        # For a short local query shard, the entire compact score array can
        # cost less than expanding losslessly BF16-valued key features to FP32.
        # Bound this alternative by both the saved bytes and a fixed 32 MiB.
        score_count = sum(r * n for r, n in zip(rows, keys, strict=True))
        small_scores = None
        if 4 * score_count <= min(32 << 20, 2 * 1024 * sum(keys)):
            panel_ids = torch.repeat_interleave(
                torch.arange(len(counts)), torch.tensor(counts)
            )
            row_offsets: list[int] = []
            offset = 0
            for r, n in zip(rows, keys, strict=True):
                row_offsets.extend(offset + j * n for j in range(r))
                offset += r * n
            small_scores = put(panel_ids), put(row_offsets), score_count
        return cls(
            rows=tuple(rows),
            keys=tuple(keys),
            widths=tuple(widths),
            panel_width=panel,
            key_starts=tuple(starts),
            cu_rows=put(cu),
            cu_panel_rows=put(list(accumulate(counts, initial=0))),
            panels=put(panels),
            row_info=put(torch.cat(records)),
            bitmap_words=bit_offset,
            offsets=put(torch.cat((*out_offsets, torch.tensor([out])))),
            panel_queries=put(torch.cat(q_indices)),
            sampled_keys=put(torch.cat(sampled)),
            sample_columns=put(torch.cat(sample_cols)),
            score_waves=tuple(waves),
            sample_count=ns,
            key_bases=put(torch.cat(records)[:, 0].contiguous()),
            small_scores=small_scores,
            uniform_workspace=uniform_workspace,
            candidate_capacity=cap,
            one_percent_sampling=one_percent_sampling,
        )


def varlen_exclusion_bitmap(
    plan: VarlenTopKLayout,
    runs: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    """Pack per-row key intervals into one bitmap across all groups."""
    words = runs.new_empty(plan.bitmap_words, dtype=torch.int32)
    varlen_kernels.ranges_to_bitmap_kernel[
        (sum(plan.rows), triton.cdiv(max(plan.keys), 8192))
    ](runs, table, plan.row_info, words, 256)
    return words


class ExcludedKeys:
    """Per-row excluded key intervals and their packed bitmap.

    Args:
        runs: Group-local half-open intervals with shape [rows, runs, 2].
        num_keys: Number of keys available per row.
        tile_width: Key tile width used to pad each bitmap row. Defaults to the device's fused score tile width.
    """

    def __init__(
        self,
        runs: torch.Tensor,
        num_keys: int,
        tile_width: int | None = None,
    ) -> None:
        if tile_width is None:
            tile_width = 128 if is_blackwell(runs.device) else 160
        R, NR, _ = runs.shape
        self.num_keys = num_keys
        self.runs = runs.contiguous().to(torch.int32)
        nwr = triton.cdiv(num_keys, tile_width) * tile_width // 32
        self.words = torch.empty(R, nwr, dtype=torch.int32, device=runs.device)
        if R:
            score_kernels.ranges_to_bitmap_kernel[(R, triton.cdiv(nwr, 256))](
                self.runs, self.words, nwr, NR=NR, BLOCK=256, num_warps=4
            )
        self._sample_cols: dict[tuple, torch.Tensor] = {}

    def sample_cols(self, sidx: torch.Tensor, sub: int) -> torch.Tensor:
        """[R, L] int32 sample columns j (sidx[j] in a run of the row), -1-padded."""
        key = (sidx.data_ptr(), sidx.numel(), sub)
        c = self._sample_cols.get(key)
        if c is None:
            R = self.runs.shape[0]
            s = self.runs[..., 0].long()
            e = self.runs[..., 1].long()
            lo = torch.searchsorted(sidx, s.reshape(-1)).view_as(s)  # first sample >= s
            hi = torch.searchsorted(sidx, e.reshape(-1)).view_as(e)  # first sample >= e
            n = (hi - lo).clamp(min=0)
            L = int(n.sum(-1).max().item()) if R else 0
            c = torch.full((R, max(L, 0)), -1, dtype=torch.int32, device=sidx.device)
            if L:
                off = torch.cumsum(n, -1) - n  # [R, NR] start of each run's columns
                lmax = int(n.max().item())
                ar = torch.arange(lmax, device=sidx.device)
                pos = off[..., None] + ar  # [R, NR, lmax]
                val = lo[..., None] + ar
                ok = ar < n[..., None]
                rows = torch.arange(R, device=sidx.device)[:, None, None].expand_as(pos)
                c[rows[ok], pos[ok]] = val[ok].to(torch.int32)
            self._sample_cols[key] = c
        return c
