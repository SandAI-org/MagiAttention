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

"""Select exact top-k keys without storing the full indexer score matrix."""
import math

import torch
import triton
import triton.language as tl

from magi_attention.kernel.triton.exact_topk import (
    _SAMPLE_NB,
    _SAMPLE_SB,
    _kth_largest,
    candidate_cap,
)
from magi_attention.kernel.triton.exact_topk import ordered_fp32_bits as _ordered

# Limit resident scratch rows; extra batches reuse the same allocation.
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
_SAMPLE_IDX_CACHE: dict = {}


def threshold_sub_stride(S: int) -> int:
    """Stratum width of the threshold sample: ceil(S / 8192) (1 when S <= 8192:
    the whole row)."""
    return max(1, -(-S // (_SAMPLE_NB * _SAMPLE_SB)))


def adaptive_sub_stride(
    S: int, k: int, alpha: float, m_target: int | None = None
) -> int:
    """Stratum width of the threshold sample for a target sample rank m (F1):
    S_sub ~ clamp(m (S / ((1 + alpha) k)), 8192, S) keys, i.e. the sample's
    m-th largest estimates the row's (1 + alpha) k-th largest from m >=
    m_target order statistics instead of ~(1 + alpha) k 8192 / S (26 at S =
    950k, k = 2048).  Falls back to threshold_sub_stride when that sample
    already has m_target (the former shapes: unchanged) or m_target <= 0."""
    m_target = _THRESH_M_TARGET if m_target is None else int(m_target)
    base = threshold_sub_stride(S)
    if m_target <= 0 or alpha <= -1.0:
        return base
    want = int(math.ceil(m_target * S / ((1.0 + alpha) * k)))
    if want <= _SAMPLE_NB * _SAMPLE_SB:
        return base
    want = min(want, S)
    return max(1, S // want)  # ceil(S / sub) >= want


def threshold_sample_index(S: int, sub: int, device) -> torch.Tensor:
    """Sample a deterministic offset per stratum to avoid aliasing periodic scores."""
    key = (S, sub, str(device))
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
        _SAMPLE_IDX_CACHE[key] = idx
    return idx


@triton.jit(do_not_specialize=["n"])
def _tf32_rne_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    b = x.to(tl.int32, bitcast=True)
    lsb = (b >> 13) & 1
    r = (b + 0xFFF + lsb) & -8192  # ~0x1FFF
    # NaN / inf: keep (the rounding could carry into the exponent of a NaN)
    r = tl.where((b & 0x7F800000) == 0x7F800000, b, r)
    tl.store(y_ptr + offs, r.to(tl.float32, bitcast=True), mask=m)


def tf32_round(x: torch.Tensor) -> torch.Tensor:
    """x rounded to TF32 (10 mantissa bits, round to nearest even) as fp32."""
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        _tf32_rne_kernel[(triton.cdiv(n, 4096),)](x, y, n, BLOCK=4096, num_warps=4)
    return y


@triton.jit(do_not_specialize=["M", "num_n", "FB_SLOTS"])
def _candidate_topk_kernel(
    cand_ptr,
    count_ptr,
    tc_ptr,
    toff_ptr,
    tb_ptr,
    flag_ptr,
    slot_ptr,
    row_slot_ptr,
    slot_row_ptr,
    oi_ptr,
    ov_ptr,
    M,
    num_n,
    K,
    BN: tl.constexpr,
    CAP: tl.constexpr,
    STRIDE: tl.constexpr,
    FB_SLOTS,  # runtime: the caller passes R, a constexpr recompiled the kernel for every new row count
    TIER: tl.constexpr = 0,
):
    """TIER > 0: rows with at most TIER candidates run on TIER lanes instead of CAP.
    A flagged row takes a fallback slot (its scores are recomputed there)."""
    row = tl.program_id(0)
    n = tl.load(count_ptr + row)
    good = (n >= K) & (n <= CAP)
    tl.store(flag_ptr + row, 1 - good.to(tl.int32))
    if good:
        if TIER > 0:
            if n <= TIER:
                _select_run_candidates(
                    cand_ptr,
                    tc_ptr,
                    toff_ptr,
                    tb_ptr,
                    oi_ptr,
                    ov_ptr,
                    row,
                    n,
                    M,
                    num_n,
                    K,
                    BN,
                    STRIDE,
                    TIER,
                )
            else:
                _select_run_candidates(
                    cand_ptr,
                    tc_ptr,
                    toff_ptr,
                    tb_ptr,
                    oi_ptr,
                    ov_ptr,
                    row,
                    n,
                    M,
                    num_n,
                    K,
                    BN,
                    STRIDE,
                    CAP,
                )
        else:
            _select_run_candidates(
                cand_ptr,
                tc_ptr,
                toff_ptr,
                tb_ptr,
                oi_ptr,
                ov_ptr,
                row,
                n,
                M,
                num_n,
                K,
                BN,
                STRIDE,
                CAP,
            )
    else:
        slot = tl.atomic_add(slot_ptr, 1)
        tl.store(row_slot_ptr + row, slot)
        if slot < FB_SLOTS:
            tl.store(slot_row_ptr + slot, row)


@triton.jit(do_not_specialize=["M", "num_n"])
def _tile_offsets_kernel(tc_ptr, toff_ptr, M, num_n, NT: tl.constexpr):
    """toff[tile, row] = key-ordered start of the tile's run = exclusive scan
    of the per-tile candidate counts (a small kernel: the scan is cheaper on
    4 warps than inside the 16-warp selection kernel).  NT is a fixed chunk
    width (the scan loops over the num_n tiles with a carry): a constexpr
    next_power_of_2(num_n) recompiled the kernel for every key-count octave."""
    row = tl.program_id(0)
    carry = tl.zeros([], dtype=tl.int32)
    for t0 in range(0, num_n, NT):
        tiles = t0 + tl.arange(0, NT)
        tm = tiles < num_n
        tc = tl.load(tc_ptr + tiles.to(tl.int64) * M + row, mask=tm, other=0)
        tl.store(
            toff_ptr + tiles.to(tl.int64) * M + row,
            carry + tl.cumsum(tc, axis=0) - tc,
            mask=tm,
        )
        carry += tl.sum(tc, axis=0)


@triton.jit
def _select_run_candidates(
    cand_ptr,
    tc_ptr,
    toff_ptr,
    tb_ptr,
    oi_ptr,
    ov_ptr,
    row,
    n,
    M,
    num_n,
    K,
    BN: tl.constexpr,
    STRIDE: tl.constexpr,
    LANES: tl.constexpr,
):
    """The exact top-K of the n (<= LANES) candidates of a row, in torch's
    order.  The candidates sit in the buffer as one run per column tile in
    tile-processing order (ascending key within a run): they are first
    permuted in place into key order (run starts from _tile_offsets_kernel)."""
    cbase = row.to(tl.int64) * STRIDE
    offs = tl.arange(0, LANES)
    valid = offs < n
    p = tl.load(cand_ptr + cbase + offs, mask=valid, other=0)
    tile = (p >> 32).to(tl.int32) // BN
    tb = tl.load(tb_ptr + tile * M + row, mask=valid, other=0)
    to = tl.load(toff_ptr + tile * M + row, mask=valid, other=0)
    q = to + (offs - tb)
    tl.debug_barrier()  # every lane has read its entry before the in-place permute
    tl.store(cand_ptr + cbase + q, p, mask=valid)
    tl.debug_barrier()
    p = tl.load(cand_ptr + cbase + offs, mask=valid, other=0)
    idx = (p >> 32).to(tl.int32)
    bits = (p & 0xFFFFFFFF).to(tl.int32)
    x = bits.to(tl.float32, bitcast=True)
    o = _ordered(x, bits)
    o = tl.where(valid, o, -2147483648)
    kth = _kth_largest(o, K)
    gt = (o > kth) & valid
    eq = (o == kth) & valid
    gti = gt.to(tl.int32)
    eqi = eq.to(tl.int32)
    packed = gti | (eqi << 16)
    c = tl.cumsum(packed, axis=0)
    n_gt = tl.sum(gti, axis=0)
    pos_gt = (c & 0xFFFF) - gti
    pos_eq = n_gt + (c >> 16) - eqi
    pos = tl.where(gt, pos_gt, pos_eq)
    w = gt | (eq & (pos_eq < K))
    obase = row.to(tl.int64) * K
    tl.store(oi_ptr + obase + pos, idx.to(tl.int64), mask=w)
    tl.store(ov_ptr + obase + pos, x, mask=w)


@triton.jit(do_not_specialize=["M", "S", "FB_SLOTS", "slot_base", "NWR", "pool_rows"])
def _fb_scores_kernel(
    a_ptr,
    b_ptr,
    slot_ptr,
    slot_row_ptr,
    scratch_ptr,
    M,
    S,
    FB_SLOTS,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    LOWPREC: tl.constexpr = False,
    sa_ptr=None,
    sk_ptr=None,
    COLS: tl.constexpr = 1,
    win_ptr=None,
    NWR=0,
    WIN: tl.constexpr = False,
    slot_base=0,
    pool_rows=1,
    POOL_BATCH: tl.constexpr = False,
):
    """scratch[s, :] = scores of the flagged rows slot_row[slot_base + s], s <
    FB_SLOTS (one round of the slots; TF32 dot, bitwise the GEMM's: the same
    wgmma sequence, K in order; LOWPREC: the u8 int32 dot with the kernel's
    scaling).  Grid (S / (BLOCK * COLS),), a loop over the groups of 16 slots
    in use (none, normally) and the COLS column blocks."""
    n_slots = tl.minimum(tl.maximum(tl.load(slot_ptr) - slot_base, 0), FB_SLOTS)
    if POOL_BATCH:
        pool = tl.program_id(1)
        b_ptr = b_ptr + pool.to(tl.int64) * S * K
    for gc in range(0, ((n_slots + 15) // 16) * COLS):
        g = gc // COLS
        si = g * 16 + tl.arange(0, 16)
        sm = si < n_slots
        rows = tl.load(slot_row_ptr + slot_base + si, mask=sm, other=0)
        if POOL_BATCH:
            sm = sm & (rows // pool_rows == pool)
        kk = tl.arange(0, K)
        cols = (tl.program_id(0) * COLS + gc % COLS) * BLOCK + tl.arange(0, BLOCK)
        cm = cols < S
        if LOWPREC:
            a16 = (
                tl.load(a_ptr + rows[:, None].to(tl.int64) * K + kk[None, :]).to(
                    tl.int32
                )
                - 128
            )
            sa = tl.load(sa_ptr + rows, mask=sm, other=1.0)
            acc = _u8_scores(
                a16.to(tl.int8), tl.sum(a16, axis=1), sa, b_ptr, sk_ptr, cols, cm, K
            )
        else:
            a16 = tl.load(a_ptr + rows[:, None].to(tl.int64) * K + kk[None, :])
            b = tl.load(
                b_ptr + cols[:, None].to(tl.int64) * K + kk[None, :],
                mask=cm[:, None],
                other=0.0,
            )
            acc = tl.dot(a16, b.T, input_precision="tf32")  # [16, BLOCK]
        if WIN:
            # excluded keys of the slot's row -> -inf
            wd = tl.load(
                win_ptr + rows[:, None].to(tl.int64) * NWR + (cols[None, :] >> 5),
                mask=sm[:, None] & cm[None, :],
                other=0,
            )
            acc = tl.where(((wd >> (cols[None, :] & 31)) & 1) != 0, float("-inf"), acc)
        tl.store(
            scratch_ptr + si[:, None].to(tl.int64) * S + cols[None, :],
            acc,
            mask=sm[:, None] & cm[None, :],
        )


@triton.jit
def _row_scores(a16, b_ptr, cols, cmask, K: tl.constexpr, BLOCK: tl.constexpr):
    """TF32 scores of row 0 of a16 [16, K] against the keys ``cols`` of kf
    [S, K] (fp32 row-major) -> [BLOCK] fp32, bitwise the GEMM's."""
    kk = tl.arange(0, K)
    b = tl.load(
        b_ptr + cols[:, None].to(tl.int64) * K + kk[None, :],
        mask=cmask[:, None],
        other=0.0,
    )
    acc = tl.dot(a16, b.T, input_precision="tf32")  # [16, BLOCK]
    ri = tl.arange(0, 16)
    bits = tl.sum(tl.where(ri[:, None] == 0, acc.to(tl.int32, bitcast=True), 0), axis=0)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _u8_scores(a16s, asum, sa, b_ptr, sk_ptr, cols, cmask, K: tl.constexpr):
    """u8 scores of the rows of a16s [16, K] (int8: the u8 codes minus 128;
    asum [16] their row sums) against the u8 keys ``cols`` of kf [S, K] ->
    [16, BLOCK] fp32, bitwise the fused u8 kernel's: the int32 dot product of
    the codes is exact ((a-128)(b-128) + 128(a-128) + 128(b-128) + 128^2 per
    term), then float32(acc) * (sk[col] * sa[row])."""
    kk = tl.arange(0, K)
    b = (
        tl.load(
            b_ptr + cols[:, None].to(tl.int64) * K + kk[None, :],
            mask=cmask[:, None],
            other=0,
        ).to(tl.int32)
        - 128
    )
    bs = b.to(tl.int8)
    bsum = tl.sum(b, axis=1)  # [BLOCK]
    acc = tl.dot(a16s, bs.T)  # [16, BLOCK] int32, exact
    acc = acc + 128 * (asum[:, None] + bsum[None, :]) + 128 * 128 * K
    sk = tl.load(sk_ptr + cols, mask=cmask, other=0.0)
    return acc.to(tl.float32) * (sk[None, :] * sa[:, None])


@triton.jit
def _fb_load(
    a16,
    b_ptr,
    s_ptr,
    cols,
    cmask,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOTTED: tl.constexpr,
    LOWPREC: tl.constexpr = False,
    asum=None,
    sa=None,
    sk_ptr=None,
    wrow_ptr=None,
    WIN: tl.constexpr = False,
):
    """SLOTTED is a compile-time switch: the slotted kernel must not carry the
    tl.dot of the on-the-fly recompute (its registers / smem made a single
    slotted row cost 6 ms)."""
    if SLOTTED:
        x = tl.load(s_ptr + cols, mask=cmask, other=0.0)
    elif LOWPREC:
        sc16 = _u8_scores(a16, asum, sa, b_ptr, sk_ptr, cols, cmask, K)
        ri = tl.arange(0, 16)
        x = tl.sum(tl.where(ri[:, None] == 0, sc16, 0.0), axis=0)
    else:
        x = _row_scores(a16, b_ptr, cols, cmask, K, BLOCK)
        if WIN:
            # excluded keys -> -inf, as the
            # slotted path's masked scratch
            wd = tl.load(wrow_ptr + (cols >> 5), mask=cmask, other=0)
            x = tl.where(((wd >> (cols & 31)) & 1) != 0, float("-inf"), x)
    return x


@triton.jit
def _fb_histogram(
    a16,
    b_ptr,
    s_ptr,
    S,
    prefix,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOTTED: tl.constexpr,
    LOWPREC: tl.constexpr = False,
    asum=None,
    sa=None,
    sk_ptr=None,
    wrow_ptr=None,
    WIN: tl.constexpr = False,
):
    hist = tl.zeros([512], dtype=tl.int32)
    for s0 in range(0, S, BLOCK):
        offs = s0 + tl.arange(0, BLOCK)
        mask = offs < S
        x = _fb_load(
            a16,
            b_ptr,
            s_ptr,
            offs,
            mask,
            K,
            BLOCK,
            SLOTTED,
            LOWPREC,
            asum,
            sa,
            sk_ptr,
            wrow_ptr,
            WIN,
        )
        u = _ordered(x, x.to(tl.int32, bitcast=True)) ^ (-2147483648)
        if FIRST:
            match = mask
        else:
            match = ((u >> (SHIFT + 8)) == (prefix >> (SHIFT + 8))) & mask
        d = tl.where(match, (u >> SHIFT) & 0xFF, 256)
        hist += tl.histogram(d, 512)
    return hist


@triton.jit(do_not_specialize=["stride", "L"])
def _fill_cols_kernel(x_ptr, cols_ptr, stride, L, BLOCK: tl.constexpr):
    """x[row, cols[row, j]] = -inf for the cols >= 0 (-1 = pad)."""
    row = tl.program_id(0)
    for j0 in range(0, L, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        m = j < L
        c = tl.load(cols_ptr + row.to(tl.int64) * L + j, mask=m, other=-1)
        tl.store(
            x_ptr + row.to(tl.int64) * stride + c, float("-inf"), mask=m & (c >= 0)
        )


@triton.jit(do_not_specialize=["NWR", "NR"])
def _runs_bitmap_kernel(runs_ptr, words_ptr, NWR, NR, BLOCK: tl.constexpr):
    """words[row, w] bit j = key 32 w + j lies in one of the row's runs [s, e).
    NR is a runtime loop bound (MoE SR S2: a constexpr NR recompiled the kernel for every sample's run count).
    """
    row = tl.program_id(0)
    w = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = w < NWR
    c0 = w * 32
    acc = tl.zeros([BLOCK], dtype=tl.int64)
    for r in range(NR):
        s = tl.load(runs_ptr + (row * NR + r) * 2).to(tl.int64)
        e = tl.load(runs_ptr + (row * NR + r) * 2 + 1).to(tl.int64)
        lo = tl.minimum(tl.maximum(s - c0, 0), 32)
        hi = tl.minimum(tl.maximum(e - c0, 0), 32)
        hi = tl.maximum(hi, lo)
        acc = acc | (((1 << hi) - 1) ^ ((1 << lo) - 1))
    tl.store(
        words_ptr + row.to(tl.int64) * NWR + w,
        acc.to(tl.uint32).to(tl.int32, bitcast=True),
        mask=m,
    )


@triton.jit
def _mask_sample_bitmap(
    Scores, Words, Indices, Rows, Columns, Stride, NWords, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(Indices + col, col < Columns, 0)
    word = tl.load(Words + row * NWords + key // 32, (row < Rows) & (col < Columns), 0)
    excluded = (word >> (key % 32)) & 1
    tl.store(
        Scores + row * Stride + col,
        -float("inf"),
        (row < Rows) & (col < Columns) & (excluded != 0),
    )


def _mask_bitmap_samples(scores, exclude, sample_keys):
    rows, columns = exclude.words.shape[0], sample_keys.numel()
    _mask_sample_bitmap[(rows, triton.cdiv(columns, 256))](
        scores,
        exclude.words,
        sample_keys,
        rows,
        columns,
        scores.stride(0),
        exclude.words.shape[1],
        256,
    )


def sm100_score_topk_supported(
    rows: int, keys: int, k: int, *, packed: bool = False
) -> bool:
    """Check the SM100 selector envelope, including 4,096 tiles of 128 keys."""
    return (
        64 <= rows
        and (12288 if packed else 32768) <= keys <= 524288
        and (not packed or 2 * k <= keys)
        and 0 < k <= 8192
        and k % 256 == 0
        and k < keys
    )


def packed_sm100_score_topk(q, key, bitmap, topk):
    """Select independent equal-shape pools with a single score/filter launch."""
    from magi_attention.kernel.selection.row_select import (
        fallback_select,
        row_kth_value,
        select_candidates,
    )
    from magi_attention.kernel.selection.score_filter_sm100 import (
        score_filter_gemm_sm100,
    )

    pools, rows, feature = q.shape
    keys = key.shape[1]
    total_rows = pools * rows
    query = tf32_round(q.flatten(0, 1)).view_as(q)
    cap, tile = candidate_cap(topk) // 2, 128
    # Threshold quality affects the fallback rate only. Keep the sampling
    # width inside the CuTe radix kernel even for the largest KV pools.
    sub = max(adaptive_sub_stride(keys, topk, 0.5), triton.cdiv(keys, 8192))
    sidx = threshold_sample_index(keys, sub, q.device)
    rows_sampled = sidx.numel()
    key_sample = key.new_empty(pools, triton.cdiv(rows_sampled, 8) * 8, feature)
    key_sample[:, rows_sampled:].zero_()
    torch.index_select(key, 1, sidx, out=key_sample[:, :rows_sampled])
    sampled = torch.bmm(query, key_sample.transpose(1, 2)).flatten(0, 1)
    _mask_sample_bitmap[(total_rows, triton.cdiv(rows_sampled, 256))](
        sampled,
        bitmap,
        sidx,
        total_rows,
        rows_sampled,
        sampled.stride(0),
        bitmap.shape[1],
        256,
    )
    threshold_rank = min(
        rows_sampled, max(1, math.ceil(1.5 * topk * rows_sampled / keys))
    )
    threshold = row_kth_value(
        sampled[:, :rows_sampled], threshold_rank, 8192, passes=_THRESH_PASSES
    )
    del sampled, key_sample
    cand = torch.empty((total_rows, cap + tile), device=q.device, dtype=torch.int64)
    counts = torch.zeros(total_rows, device=q.device, dtype=torch.int32)
    flags = torch.empty_like(counts)
    slot = torch.zeros(1, device=q.device, dtype=torch.int32)
    row_slot = torch.empty_like(counts)
    slot_row = torch.empty_like(counts)
    score_filter_gemm_sm100(query, key, threshold, cand, counts, cap, bitmap)
    # CuTe infers the number of column tiles from the records shape.
    records = torch.empty(
        triton.cdiv(keys, tile), total_rows, device=q.device, dtype=torch.int32
    )
    ids = torch.empty(total_rows, topk, device=q.device, dtype=torch.int32)
    scores = torch.empty(total_rows, topk, device=q.device, dtype=torch.float32)
    select_candidates(
        cand,
        counts,
        records,
        records,
        topk,
        cap,
        0,
        tile,
        ids,
        scores,
        flags,
        slot,
        row_slot,
        slot_row,
        total_rows,
    )
    fb_rows = min(total_rows, pools * _FB_SLOTS, (128 << 20) // (4 * keys))
    scratch = torch.empty(fb_rows, keys, device=q.device, dtype=torch.float32)
    for base in range(0, total_rows, fb_rows):
        _fb_scores_kernel[(triton.cdiv(keys, 128), pools)](
            query,
            key,
            slot,
            slot_row,
            scratch,
            total_rows,
            keys,
            fb_rows,
            K=feature,
            BLOCK=32,
            COLS=4,
            num_warps=4,
            slot_base=base,
            WIN=True,
            win_ptr=bitmap,
            NWR=bitmap.shape[1],
            pool_rows=rows,
            POOL_BATCH=True,
        )
        fallback_select(
            scratch,
            slot,
            slot_row,
            ids,
            scores,
            topk,
            fb_rows,
            packed=None,
            slot_base=base,
        )
    return ids.view(pools, rows, topk), scores.view(pools, rows, topk)


class ExcludedKeys:
    """Per-row excluded key sets of fused_score_topk(exclude=) as the union of
    token runs ``runs`` [R, NR, 2] int32 ([s, e) key coordinates, (0, 0) =
    empty): a bitmap [R, num_n * BN / 32] int32 the filter epilogue reads (one
    word per 32 keys; ~73 MB at R = 4320, S = 134k) and, per threshold sample,
    the sample columns inside the runs.  Built once per sample (the same for
    every layer)."""

    def __init__(self, runs: torch.Tensor, S: int, bn: int | None = None):
        bn = bn or _TILE[1]
        R, NR, _ = runs.shape
        self.S = int(S)
        self.runs = runs.contiguous().to(torch.int32)
        nwr = triton.cdiv(self.S, bn) * bn // 32
        self.words = torch.empty(R, nwr, dtype=torch.int32, device=runs.device)
        if R:
            _runs_bitmap_kernel[(R, triton.cdiv(nwr, 256))](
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


_available = None
_unavailable_reason = None


def fused_score_topk_available() -> bool:
    """The CuTe-DSL kernel can be built on this machine (Hopper, cutlass DSL + quack installed)."""
    global _available, _unavailable_reason
    if _available is None:
        try:
            if (
                not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] != 9
            ):
                raise RuntimeError("needs an sm_90 GPU")
            from magi_attention.kernel.selection import score_filter_sm90  # noqa: F401

            _available = True
        except Exception as e:  # pragma: no cover - environment dependent
            _available, _unavailable_reason = False, f"{type(e).__name__}: {e}"
    return _available


def fused_score_topk_unavailable_reason():
    fused_score_topk_available()
    return _unavailable_reason


def fused_score_topk(
    A: torch.Tensor,  # [R, K] fp32 (any value; rounded to TF32 here)
    kf: torch.Tensor,  # [S, K] fp32, TF32-representable (bf16-valued)
    k: int,
    *,
    alpha: float = 0.5,
    cap: int | None = None,
    sub: int | None = None,
    debug: dict | None = None,
    tile=None,
    cluster=None,
    packed: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    order: str = "key",
    a_is_tf32: bool = False,
    thresh_passes: int | None = None,
    exclude=None,
    sm100=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """-> (idx [R, k] int64, val [R, k] fp32): ``torch.topk(A @ kf.T, k,
    sorted=False)`` of the TF32 cuBLAS GEMM, indices bitwise and values the
    scores at them, without the [R, S] matrix.

    ``alpha``: candidate over-sampling (negative forces the fallback, test
    hook); ``cap``: candidate buffer width; ``sub``: key sub-sampling stride
    of the threshold estimate; ``debug``: receives device-side diagnostics.

    ``packed=(k_start, G, S)`` (inference): -> (idx [R, k] int32, None): the
    selected keys as the packed kernel index map, i.e. ``key + k_start +
    (row % G) * S`` (ties at the k-th value: the lowest keys, as torch.topk),
    without the selected scores; ``order="key"``: torch's order (the int64
    lists bitwise), ``"buffer"``: the cheaper set mode (any order, see
    cute_row_select).  ``out`` (packed only): the preallocated int32 [R, k]
    result.

    ``exclude``: an ExcludedKeys of per-row excluded keys
    (exclusion_bitmap): the result is that of the scores with the excluded
    keys set to -inf (they are never selected; k must not exceed any row's
    number of non-excluded keys).  The filter epilogue, the threshold sample
    and both fallback paths drop them.
    """
    if A.dtype != torch.float32 or kf.dtype != torch.float32 or not A.is_cuda:
        raise ValueError("fused_score_topk needs CUDA fp32 A and kf")
    return _fused_score_topk(
        A,
        kf,
        None,
        None,
        k,
        alpha=alpha,
        cap=cap,
        sub=sub,
        debug=debug,
        tile=tile,
        cluster=cluster,
        packed=packed,
        out=out,
        order=order,
        a_is_tf32=a_is_tf32,
        thresh_passes=thresh_passes,
        exclude=exclude,
        sm100=sm100,
    )


def fused_score_topk_u8(
    qa,  # lowprec_quant.Quantized of the tile features: codes uint8 [R, K], scale fp32 [R]
    qk,  # Quantized of the key features: codes uint8 [S, K], scale fp32 [S]
    k: int,
    *,
    alpha: float = 0.5,
    cap: int | None = None,
    sub: int | None = None,
    debug: dict | None = None,
    tile=None,
    cluster=None,
    packed: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    order: str = "key",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The u8 selection: ``torch.topk(lowprec_quant.reference_scores_u8(qa, qk),
    k, sorted=False)`` bitwise (indices and the scores at them) -- the exact
    int32 dot of the codes, (float32(acc) * scale_k) * scale_a.
    ``packed`` / ``out``: as fused_score_topk."""
    from magi_attention.kernel.selection.score_filter_sm90 import (
        _DEFAULT_CLUSTER_U8,
        _DEFAULT_TILE_U8,
    )

    if qa.codes.dtype != torch.uint8 or qk.codes.dtype != torch.uint8:
        raise ValueError("fused_score_topk_u8 needs uint8 codes")
    tile = tile or _DEFAULT_TILE_U8
    if getattr(qk, "block", 1) != tile[1]:
        raise ValueError(
            f"Expected key quantization block {tile[1]} for the N tile, got {getattr(qk, 'block', 1)}"
        )
    if getattr(qa, "block", 1) != 1:
        raise ValueError(
            "fused_score_topk_u8: the tile features are quantized per row (block=1)"
        )
    return _fused_score_topk(
        qa.codes,
        qk.codes,
        qa.scale.contiguous(),
        qk.scale.contiguous(),
        k,
        alpha=alpha,
        cap=cap,
        sub=sub,
        debug=debug,
        tile=tile,
        cluster=cluster or _DEFAULT_CLUSTER_U8,
        packed=packed,
        out=out,
        order=order,
    )


def _fused_score_topk(
    A,
    kf,
    sa,
    sk,
    k,
    *,
    alpha,
    cap,
    sub,
    debug,
    tile,
    cluster,
    packed=None,
    out=None,
    order="key",
    a_is_tf32=False,
    thresh_passes=None,
    exclude=None,
    sm100=False,
):
    lowprec = sa is not None
    if exclude is not None and lowprec:
        raise ValueError("fused_score_topk: exclude= is fp32-only")
    thresh_passes = _THRESH_PASSES if thresh_passes is None else int(thresh_passes)
    from magi_attention.kernel.selection.score_filter_sm90 import (
        _DEFAULT_TILE_U8,
        score_filter_gemm,
    )

    if A.dim() != 2 or kf.dim() != 2 or A.shape[1] != kf.shape[1]:
        raise ValueError(
            f"fused_score_topk: A {tuple(A.shape)} vs kf {tuple(kf.shape)}"
        )
    R, K = A.shape
    S = kf.shape[0]
    if sm100 and (
        lowprec
        or K != 1024
        or debug is not None
        or not sm100_score_topk_supported(R, S, k)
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
        sub = adaptive_sub_stride(S, k, alpha)
    S_sub = -(-S // sub)
    sidx = threshold_sample_index(S, sub, dev)
    # contiguous and 8-aligned, otherwise cuBLAS picks a slow strided kernel
    kf_sub = torch.empty(-(-S_sub // 8) * 8, K, dtype=torch.float32, device=dev)
    kf_sub[S_sub:].zero_()
    if lowprec:
        kf_sub[:S_sub] = (
            kf.index_select(0, sidx).float() * sk.index_select(0, sidx)[:, None]
        )
        A_est = A.float() * sa[:, None]
    else:
        torch.index_select(kf, 0, sidx, out=kf_sub[:S_sub])
        A_est = A
    cols = None
    if exclude is not None:
        if exclude.words.shape != (R, triton.cdiv(S, BN) * BN // 32) or exclude.S != S:
            raise ValueError(
                f"fused_score_topk: exclusion bitmap {tuple(exclude.words.shape)} / S={exclude.S} vs R={R}, S={S}, BN={BN}"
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
                _mask_sample_bitmap[(r1 - r0, triton.cdiv(S_sub, 256))](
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
                _fill_cols_kernel[(r1 - r0,)](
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
            _fill_cols_kernel[(R,)](
                sc_sub, cols, sc_sub.stride(0), cols.shape[1], BLOCK=256, num_warps=4
            )
        from magi_attention.kernel.selection.row_select import row_kth_value

        # the exact m-th largest of the sample (radix select, one CTA per row),
        # or its lower bound with fewer passes
        t = row_kth_value(sc_sub[:, :S_sub], m, 8192, passes=thresh_passes)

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
        from magi_attention.kernel.selection.score_filter_sm100 import (
            score_filter_gemm_sm100,
        )

        score_filter_gemm_sm100(
            A, kf, t, cand, count, cap, exclude.words if exclude is not None else None
        )
    else:
        score_filter_gemm(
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
    # rows with at most cap / 2 candidates (the usual case: cap >= 4 k, count
    # ~ (1 + alpha) k) on half the lanes; 16 warps (more warps make the 31
    # cross-warp reductions of the bisection slower)
    tier = cap // 2 if (2 * k <= cap // 2 and cap >= 2048) else 0
    slot = torch.zeros(1, dtype=torch.int32, device=dev)
    row_slot = torch.empty(R, dtype=torch.int32, device=dev)
    slot_row = torch.empty(
        R, dtype=torch.int32, device=dev
    )  # every flagged row, in slot order
    if cute_sel:
        from magi_attention.kernel.selection.row_select import select_candidates

        select_candidates(
            cand,
            count,
            tile_cnt,
            tile_base,
            k,
            cap,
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
        _tile_offsets_kernel[(R,)](tile_cnt, tile_off, R, num_n, NT=1024, num_warps=4)
        _candidate_topk_kernel[(R,)](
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
    fb_block, fb_cols = (32, 4) if sm100 else (_FB_SCORE_BLOCK, _FB_SCORE_COLS)
    fb_grid = triton.cdiv(S, fb_block * fb_cols)
    for rnd in range(rounds):
        base = rnd * fb_slots
        _fb_scores_kernel[(fb_grid,)](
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
            COLS=fb_cols,
            slot_base=base,
            **lp_kw,
        )
        from magi_attention.kernel.selection.row_select import fallback_select

        fallback_select(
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
