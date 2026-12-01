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

"""Threshold-filtered exact selection from a materialized CUDA score matrix.

The selected set and ordering match the gather path of ``torch.topk(sorted=False)``.
The sample threshold bounds candidate scratch. Rows outside the candidate bounds
are selected from the full score row on device.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

DEFAULT_THRESHOLD_BITS = 24

# torch.topk's sort-based path: num_slices <= 10 and slice_size >= 100000.
_TORCH_SORT_PATH_ROWS = 10

_INT_MIN = -2147483648  # below every ordered float (the min is -inf -> 0x807FFFFF)


@triton.jit
def ordered_fp32_bits(x, bits):
    # Monotone map of float32 bits to int32 (as TopKTypeConfig<float>::convert
    # up to a constant offset): negative floats flip the magnitude bits,
    # every NaN is the maximum.
    s = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return tl.where(x != x, 0x7FFFFFFF, s)


@triton.jit
def _count_ge(o, v):
    return tl.sum((o >= v).to(tl.int32), axis=0)


@triton.jit
def _kth_largest(o, k):
    """Largest v with count(o >= v) >= k (o: 1-D int32 ordered values in registers).

    Signed int32 order: decide the sign bit first, then bits 30..0 (within a
    sign, magnitude order is the unsigned order).  k > numel(o) gives INT_MIN.
    """
    return _kth_largest_bits(o, k, 31)


@triton.jit
def _kth_largest_bits(o, k, ROUNDS: tl.constexpr):
    """_kth_largest deciding only the sign bit and the top ROUNDS magnitude
    bits: the result is the lower edge of the k-th largest value's bucket
    (<= the k-th largest; == it for ROUNDS == 31)."""
    prefix = tl.where(_count_ge(o, 0) >= k, 0, -2147483648).to(tl.int32)
    for b in tl.static_range(30, 30 - ROUNDS, -1):
        cand = prefix | (1 << b)
        prefix = tl.where(_count_ge(o, cand) >= k, cand, prefix)
    return prefix


@triton.jit
def _ordered_to_float(o):
    """Inverse of ordered_fp32_bits (any NaN -> the canonical NaN, INT_MIN -> -inf)."""
    bits = tl.where(o >= 0, o, o ^ 0x7FFFFFFF)
    bits = tl.where(o == 0x7FFFFFFF, 0x7FC00000, bits)
    bits = tl.where(o == -2147483648, -8388608, bits)  # 0xFF800000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _sample_threshold_kernel(
    x_ptr,
    t_ptr,
    S,
    stride_row,
    sample_stride,
    m,
    NB: tl.constexpr,
    SB: tl.constexpr,
    ROUNDS: tl.constexpr = 31,
):
    row = tl.program_id(0)
    i = tl.arange(0, NB * SB)
    offs = (i // SB) * sample_stride + (i % SB)
    mask = offs < S
    x = tl.load(x_ptr + row.to(tl.int64) * stride_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    o = ordered_fp32_bits(x, x.to(tl.int32, bitcast=True))
    o = tl.where(mask, o, -2147483648)
    kth = _kth_largest_bits(o, m, ROUNDS)
    tl.store(t_ptr + row, _ordered_to_float(kth))


@triton.jit
def _filter_popc_kernel(
    x_ptr,
    t_ptr,
    cand_v_ptr,
    cand_i_ptr,
    count_ptr,
    S,
    stride_row,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """_filter_kernel with the compaction positions from popcounts: the block
    is viewed as BLOCK/32 words of 32 elements, a word's candidate mask is one
    reduction, the position of a candidate is the running count + the
    exclusive scan of the word popcounts (a 1-D scan of BLOCK/32 lanes) + the
    popcount of its word below its bit.  Same candidate buffers as
    _filter_kernel, bitwise."""
    row = tl.program_id(0)
    t = tl.load(t_ptr + row)
    base = x_ptr + row.to(tl.int64) * stride_row
    vbase = cand_v_ptr + row.to(tl.int64) * CAP
    ibase = cand_i_ptr + row.to(tl.int64) * CAP
    run = tl.zeros([], dtype=tl.int32)
    j = tl.arange(0, 32)
    lowmask = (1 << j) - 1
    for s0 in range(0, S, BLOCK):
        offs = tl.reshape(s0 + tl.arange(0, BLOCK), [BLOCK // 32, 32])
        mask = offs < S
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        m = ((x >= t) | (x != x)) & mask
        w = tl.sum(tl.where(m, 1 << j[None, :], 0), axis=1)  # [BLOCK // 32]
        pc = libdevice.popc(w)
        nb = tl.sum(pc, axis=0)
        # blocks without a candidate (most of them when the scores are
        # spatially clustered, as the indexer's are) skip the compaction
        if nb > 0:
            pre = tl.cumsum(pc, axis=0) - pc
            pos = run + pre[:, None] + libdevice.popc(w[:, None] & lowmask[None, :])
            wr = m & (pos < CAP)
            tl.store(vbase + pos, x, mask=wr)
            tl.store(ibase + pos, offs, mask=wr)
            run += nb
    tl.store(count_ptr + row, run)


@triton.jit
def _select_candidates(
    cand_v_ptr, cand_i_ptr, out_ptr, row, n, K, CAP: tl.constexpr, LANES: tl.constexpr
):
    """The exact top-K of the first n (<= LANES <= CAP) candidates of a row,
    in torch's order: > k-th by ascending index, then == k-th until K."""
    offs = tl.arange(0, LANES)
    valid = offs < n
    cbase = row.to(tl.int64) * CAP
    x = tl.load(cand_v_ptr + cbase + offs, mask=valid, other=0.0)
    o = ordered_fp32_bits(x, x.to(tl.int32, bitcast=True))
    o = tl.where(valid, o, -2147483648)
    kth = _kth_largest(o, K)
    idx = tl.load(cand_i_ptr + cbase + offs, mask=valid, other=0)
    gt = (o > kth) & valid
    eq = (o == kth) & valid
    gti = gt.to(tl.int32)
    eqi = eq.to(tl.int32)
    # one scan for both counters (each < 2^16)
    packed = gti | (eqi << 16)
    c = tl.cumsum(packed, axis=0)
    n_gt = tl.sum(gti, axis=0)
    pos_gt = (c & 0xFFFF) - gti
    pos_eq = n_gt + (c >> 16) - eqi
    pos = tl.where(gt, pos_gt, pos_eq)
    w = gt | (eq & (pos_eq < K))
    tl.store(out_ptr + row.to(tl.int64) * K + pos, idx.to(tl.int64), mask=w)


@triton.jit
def _candidate_topk_kernel(
    cand_v_ptr,
    cand_i_ptr,
    count_ptr,
    flag_ptr,
    out_ptr,
    K,
    CAP: tl.constexpr,
    TIER: tl.constexpr = 0,
):
    """TIER > 0: rows with at most TIER candidates run the selection on TIER
    lanes instead of CAP (the common case at k <= CAP / 4)."""
    row = tl.program_id(0)
    n = tl.load(count_ptr + row)
    good = (n >= K) & (n <= CAP)
    tl.store(flag_ptr + row, 1 - good.to(tl.int32))
    if good:
        if TIER > 0:
            if n <= TIER:
                _select_candidates(
                    cand_v_ptr, cand_i_ptr, out_ptr, row, n, K, CAP, TIER
                )
            else:
                _select_candidates(cand_v_ptr, cand_i_ptr, out_ptr, row, n, K, CAP, CAP)
        else:
            _select_candidates(cand_v_ptr, cand_i_ptr, out_ptr, row, n, K, CAP, CAP)


@triton.jit
def _radix_histogram(
    base, S, prefix, SHIFT: tl.constexpr, FIRST: tl.constexpr, BLOCK: tl.constexpr
):
    """Histogram (512 bins; 256 = outside the current bucket) of the 8-bit
    digit at SHIFT of u = ordered ^ INT_MIN over the elements whose higher
    digits equal ``prefix``.  Unsigned order; the arithmetic shifts are
    masked, so the sign does not matter."""
    hist = tl.zeros([512], dtype=tl.int32)
    for s0 in range(0, S, BLOCK):
        offs = s0 + tl.arange(0, BLOCK)
        mask = offs < S
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = ordered_fp32_bits(x, x.to(tl.int32, bitcast=True)) ^ (-2147483648)
        if FIRST:
            match = mask
        else:
            match = ((u >> (SHIFT + 8)) == (prefix >> (SHIFT + 8))) & mask
        d = tl.where(match, (u >> SHIFT) & 0xFF, 256)
        hist += tl.histogram(d, 512)
    return hist


@triton.jit
def _fallback_exact_kernel(
    x_ptr,
    flag_ptr,
    out_ptr,
    S,
    K,
    stride_row,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    flag = tl.load(flag_ptr + row)
    if flag != 0:
        base = x_ptr + row.to(tl.int64) * stride_row
        bins = tl.arange(0, 256)
        bins2 = tl.arange(0, 512)
        # 8-bit radix select, 4 streaming rounds.
        prefix = tl.zeros([], dtype=tl.int32)
        krem = K
        for r in tl.static_range(4):
            hist = _radix_histogram(base, S, prefix, 24 - 8 * r, r == 0, BLOCK)
            # suf[b] = elements of the current bucket with digit >= b
            sel = (bins2[None, :] >= bins[:, None]) & (bins2[None, :] < 256)
            suf = tl.sum(tl.where(sel, hist[None, :], 0), axis=1)
            b = tl.max(tl.where(suf >= krem, bins, -1), axis=0)
            above = tl.sum(tl.where((bins2 > b) & (bins2 < 256), hist, 0), axis=0)
            krem = krem - above
            prefix = prefix | (b << (24 - 8 * r))
        kth = prefix ^ (-2147483648)
        # torch's order: > k-th by ascending index, then == k-th until K.
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for s0 in range(0, S, BLOCK):
            offs = s0 + tl.arange(0, BLOCK)
            mask = offs < S
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            o = ordered_fp32_bits(x, x.to(tl.int32, bitcast=True))
            acc += ((o > kth) & mask).to(tl.int32)
        n_gt = tl.sum(acc, axis=0)
        obase = out_ptr + row.to(tl.int64) * K
        run_gt = tl.zeros([], dtype=tl.int32)
        run_eq = tl.zeros([], dtype=tl.int32)
        for s0 in range(0, S, BLOCK):
            offs = s0 + tl.arange(0, BLOCK)
            mask = offs < S
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            o = ordered_fp32_bits(x, x.to(tl.int32, bitcast=True))
            gt = (o > kth) & mask
            eq = (o == kth) & mask
            gti = gt.to(tl.int32)
            eqi = eq.to(tl.int32)
            packed = gti | (eqi << 16)
            c = tl.cumsum(packed, axis=0)
            pos_gt = run_gt + (c & 0xFFFF) - gti
            pos_eq = n_gt + run_eq + (c >> 16) - eqi
            pos = tl.where(gt, pos_gt, pos_eq)
            w = gt | (eq & (pos_eq < K))
            tl.store(obase + pos, offs.to(tl.int64), mask=w)
            run_gt += tl.sum(gti, axis=0)
            run_eq += tl.sum(eqi, axis=0)


# Sub-sample geometry: NB blocks of SB contiguous elements (16-byte loads).
_SAMPLE_NB = 2048
_SAMPLE_SB = 4
_SAMPLE_WARPS = 16
_CAND_WARPS = 16  # per 8192 candidates


def candidate_cap(k: int) -> int:
    """Candidate buffer width per row: >= 4k and >= 8192, a power of two.

    The expected candidate count is (1 + alpha) k = 1.5 k, so 4 k leaves a
    2.7x margin for the count (2 k, the former cap at k = 4096, left 1.33x:
    8055-8132 of 8192 were observed with spatially smooth scores); the rows
    with at most cap / 2 candidates (all of them, normally) run the selection
    on cap / 2 lanes, so the wider buffer costs no time, only memory
    (4320 x 16384 x 8 B = 566 MB at k = 4096 instead of 283 MB)."""
    return max(4 * triton.next_power_of_2(k), 8192)


def exact_filter_topk_indices(
    x: torch.Tensor,
    k: int,
    *,
    alpha: float = 0.5,
    cap: int | None = None,
    debug: dict | None = None,
    threshold_bits: int | None = None,
) -> torch.Tensor:
    """== ``x.topk(k, dim=-1, sorted=False).indices`` for a CUDA fp32 or bf16 [R, S] matrix.

    ``alpha``: candidate over-sampling (expected candidates ~ (1 + alpha) k);
    a negative value forces the fallback (test hook).  ``cap``: candidate
    buffer width (default candidate_cap(k)).  ``debug``: receives the
    per-row thresholds, candidate counts and fallback flags (device tensors,
    no sync).  ``threshold_bits``: magnitude bits decided by the threshold
    bisection (31 = the exact m-th largest of the sample; fewer bits take
    the lower edge of its bucket, a slightly lower threshold, for a cheaper
    estimate -- the result is exact either way; default DEFAULT_THRESHOLD_BITS).
    """
    if threshold_bits is None:
        threshold_bits = DEFAULT_THRESHOLD_BITS
    if x.dim() != 2 or x.dtype not in (torch.float32, torch.bfloat16) or not x.is_cuda:
        raise ValueError(
            "exact_filter_topk_indices needs a CUDA fp32 / bf16 [rows, S] tensor"
        )
    R, S = x.shape
    if k >= S or k < 1 or R == 0 or (R <= _TORCH_SORT_PATH_ROWS and S >= 100000):
        # k == S is a permutation torch writes in its own (sort-path) order;
        # <= 10 long rows take torch's sort path, whose tie order differs.
        return x.topk(k, dim=-1, sorted=False).indices
    if cap is None:
        cap = candidate_cap(k)
    if cap < k or cap & (cap - 1):
        raise ValueError(f"cap must be a power of two >= k, got {cap}")
    if x.stride(1) != 1:
        x = x.contiguous()
    dev = x.device

    # Sample: NB blocks of SB elements at stride max(SB, ceil(S / NB)); when
    # the row is shorter than NB * SB the sample is the whole row (f = 1).
    sample_stride = max(_SAMPLE_SB, -(-S // _SAMPLE_NB))
    f = _SAMPLE_SB / sample_stride
    m = int(math.ceil((1.0 + alpha) * k * f))
    m = max(1, min(m, _SAMPLE_NB * _SAMPLE_SB))

    t = torch.empty(R, dtype=torch.float32, device=dev)
    cand_v = torch.empty(R, cap, dtype=torch.float32, device=dev)
    cand_i = torch.empty(R, cap, dtype=torch.int32, device=dev)
    count = torch.empty(R, dtype=torch.int32, device=dev)
    flag = torch.empty(R, dtype=torch.int32, device=dev)
    out = torch.empty(R, k, dtype=torch.int64, device=dev)

    _sample_threshold_kernel[(R,)](
        x,
        t,
        S,
        x.stride(0),
        sample_stride,
        m,
        NB=_SAMPLE_NB,
        SB=_SAMPLE_SB,
        ROUNDS=max(1, min(31, int(threshold_bits))),
        num_warps=_SAMPLE_WARPS,
    )
    _filter_popc_kernel[(R,)](
        x,
        t,
        cand_v,
        cand_i,
        count,
        S,
        x.stride(0),
        CAP=cap,
        BLOCK=1024,
        num_warps=4,
    )
    # 16 warps per 8192 candidates (a power of two in [4, 32]); rows with at
    # most cap / 2 candidates (the usual case when 2 k <= cap / 2) on half the lanes
    cand_warps = min(32, max(4, _CAND_WARPS * cap // 8192))
    tier = cap // 2 if (2 * k <= cap // 2 and cap >= 2048) else 0
    _candidate_topk_kernel[(R,)](
        cand_v, cand_i, count, flag, out, k, CAP=cap, TIER=tier, num_warps=cand_warps
    )
    _fallback_exact_kernel[(R,)](
        x, flag, out, S, k, x.stride(0), BLOCK=2048, num_warps=8
    )
    if debug is not None:
        debug.update(threshold=t, count=count, flag=flag, m=m, cap=cap, f=f, tier=tier)
    return out
