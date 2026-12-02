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

"""Pack sparse indices, partition valid keys by interval, and merge selected prefixes."""

import itertools
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_index_kernel(
    idx_ptr,
    extra_ptr,
    out_ptr,
    G,
    seqlen_k,
    k_start,
    K,
    E,
    KP,
    BK: tl.constexpr,
    BE: tl.constexpr,
    BP: tl.constexpr,
):
    row = tl.program_id(0)
    g = row % G
    off = k_start + g * seqlen_k
    offs = tl.arange(0, BK)
    mk = offs < K
    idx = tl.load(idx_ptr + row.to(tl.int64) * K + offs, mask=mk, other=-1)
    valid = idx >= 0
    v32 = valid.to(tl.int32)
    pos = tl.cumsum(v32, axis=0) - 1
    n = tl.sum(v32, axis=0)
    out_row = out_ptr + row.to(tl.int64) * KP
    tl.store(out_row + pos, (idx + off).to(tl.int32), mask=valid & mk)
    if E > 0:
        offs_e = tl.arange(0, BE)
        me = offs_e < E
        ex = tl.load(extra_ptr + offs_e, mask=me, other=0)
        tl.store(out_row + n + offs_e, (ex + g * seqlen_k).to(tl.int32), mask=me)
    tail = n + E
    for p0 in range(0, KP, BP):
        p = p0 + tl.arange(0, BP)
        tl.store(out_row + p, tl.full([BP], -1, tl.int32), mask=(p >= tail) & (p < KP))


def _pack_index_torch(
    idx: torch.Tensor,
    extra: Optional[torch.Tensor],
    seqlen_k: int,
    k_start: int,
    KP: int,
) -> torch.Tensor:
    C, G, K = idx.shape
    off = (
        k_start
        + torch.arange(G, device=idx.device, dtype=torch.int64).view(1, G, 1) * seqlen_k
    )
    valid = idx >= 0
    lists = torch.where(
        valid, idx.long() + off, torch.full_like(idx, -1, dtype=torch.int64)
    )
    if extra is not None and extra.numel():
        ex = extra.long().view(1, 1, -1) + (off - k_start)
        lists = torch.cat([lists, ex.expand(C, G, -1)], dim=-1)
        valid = torch.cat(
            [valid, torch.ones_like(ex, dtype=torch.bool).expand(C, G, -1)], -1
        )
    # stable: real entries keep their order, pads move to the end
    order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
    lists = lists.gather(-1, order)
    if KP > lists.shape[-1]:
        lists = torch.nn.functional.pad(lists, (0, KP - lists.shape[-1]), value=-1)
    return lists.reshape(C * G, KP).to(torch.int32)


def pack_index_lists(
    idx: torch.Tensor,  # [C, G, K] int32 / int64, -1 = pad
    seqlen_k: int,
    k_start: int = 0,
    extra: Optional[torch.Tensor] = None,  # [E] int32 absolute key positions
    pad_to: int = 1,
) -> torch.Tensor:
    """-> [C * G, KP] int32, KP = round_up(K + E, pad_to); see module doc."""
    C, G, K = idx.shape
    E = 0 if extra is None else int(extra.numel())
    KP = -(-(K + E) // pad_to) * pad_to
    if not idx.is_cuda:
        return _pack_index_torch(idx, extra, seqlen_k, k_start, KP)
    idx = idx.contiguous()
    out = torch.empty(C * G, KP, dtype=torch.int32, device=idx.device)
    if C * G == 0:
        return out
    if extra is not None and E:
        extra = extra.to(torch.int32).contiguous()
    _pack_index_kernel[(C * G,)](
        idx,
        extra if E else idx,
        out,
        G,
        seqlen_k,
        k_start,
        K,
        E,
        KP,
        BK=triton.next_power_of_2(max(K, 16)),
        BE=triton.next_power_of_2(max(E, 16)),
        BP=1024,
        num_warps=8,
    )
    return out


@triton.jit
def _write_sample_index_rows(
    src,
    dst,
    n_rows,
    kv_heads,
    src_width,
    dst_width,
    dst_stride,
    stride_cluster,
    stride_head,
    stride_key,
    kv_start,
    seqlen_k,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // dst_width, pos % dst_width
    head = row % kv_heads
    offset = row // kv_heads * stride_cluster + head * stride_head + col * stride_key
    ids = tl.load(src + offset, mask=(row < n_rows) & (col < src_width), other=-1)
    ids = tl.where(ids >= 0, ids + kv_start + head * seqlen_k, -1).to(tl.int32)
    tl.store(dst + row * dst_stride + col, ids, mask=row < n_rows)


def write_sample_index_rows(
    indices: torch.Tensor, out: torch.Tensor, kv_start: int, seqlen_k: int
) -> None:
    """Write one pool into a possibly strided slice of the pack index map."""
    clusters, heads, src_width = indices.shape
    rows = clusters * heads
    dst_width = out.shape[-1]
    _write_sample_index_rows[(triton.cdiv(rows * dst_width, 512),)](
        indices,
        out,
        rows,
        heads,
        src_width,
        dst_width,
        out.stride(0),
        *indices.stride(),
        kv_start,
        seqlen_k,
        BLOCK=512,
    )


@triton.jit
def _write_window_runs(
    runs,
    insertions,
    out,
    heads,
    seqlen_k,
    nr,
    width,
    selected_width,
    BLOCK: tl.constexpr,
    PER_RUN: tl.constexpr = True,
):
    row, run, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    base = (row // heads * nr + run) * 3
    start = tl.load(runs + base)
    length = tl.load(runs + base + 1)
    column = tl.load(runs + base + 2) - selected_width
    offset = row * nr + run if PER_RUN else row
    column += tl.load(insertions + offset)
    off = block * BLOCK + tl.arange(0, BLOCK)
    kv_base = (row % heads) * seqlen_k
    tl.store(
        out + row.to(tl.int64) * width + column + off,
        kv_base + start + off,
        mask=off < length,
    )


_RUN_MERGE_MAX_POOLS = 4
# Longest ascending tail merged in place: torch.topk's tail is the selected
# keys tied with the k-th value, normally one.
_RUN_MERGE_TAIL = 32


@triton.jit
def _sort_prefix_row(row_ptr, lengths, row, width, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    ids = tl.load(row_ptr + col, mask=col < width, other=-1)
    pad = 2147483647
    ordered = tl.sort(tl.where(ids >= 0, ids, pad), descending=False)
    tl.store(row_ptr + col, tl.where(ordered != pad, ordered, -1), mask=col < width)
    tl.store(lengths + row, tl.sum((ids >= 0).to(tl.int32), axis=0))


@triton.jit
def _sort_index_prefixes(indices, lengths, stride, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row_ptr = indices + row.to(tl.int64) * stride
    _sort_prefix_row(row_ptr, lengths, row, width, BLOCK)


@triton.jit
def _pool_run_split(row_ptr, c0, c1, BLOCK: tl.constexpr):
    """(x, main mask, tail start b, descents, pads) of the slice [c0, c1)."""
    o = tl.arange(0, BLOCK)
    n = c1 - c0
    m = o < n
    x = tl.load(row_ptr + c0 + o, mask=m, other=0)
    has_next = (o + 1) < n
    y = tl.load(row_ptr + c0 + o + 1, mask=has_next, other=0)
    desc = (x > y) & has_next
    b = tl.min(tl.where(desc, o + 1, n), axis=0)
    descents = tl.sum(desc.to(tl.int32), axis=0)
    pads = tl.sum(((x < 0) & m).to(tl.int32), axis=0)
    return x, o < b, b, descents, pads


@triton.jit
def _pool_runs_ok(row_ptr, c0, c1, BLOCK: tl.constexpr, TAIL: tl.constexpr):
    _, _, b, descents, pads = _pool_run_split(row_ptr, c0, c1, BLOCK)
    return (pads == 0) & (descents <= 1) & (c1 - c0 - b <= TAIL)


@triton.jit
def _merge_pool_tail(row_ptr, c0, c1, BLOCK: tl.constexpr, TAIL: tl.constexpr):
    """Sort the slice [c0, c1) = an ascending run [c0, c0 + b) followed by an
    ascending tail of t <= TAIL keys: each main key moves right by the tail
    keys below it, tail key j lands after the main keys <= it."""
    x, main, b, _, _ = _pool_run_split(row_ptr, c0, c1, BLOCK)
    t = c1 - c0 - b
    if t > 0:
        jt = tl.arange(0, TAIL)
        tail = jt < t
        tail_ids = tl.load(row_ptr + c0 + b + jt, mask=tail, other=0)
        shift = tl.zeros([BLOCK], dtype=tl.int32)
        tail_pos = jt
        for j in range(t):
            key = tl.sum(tl.where(jt == j, tail_ids, 0), axis=0)
            shift += (key < x).to(tl.int32)
            below = tl.sum(((x <= key) & main).to(tl.int32), axis=0)
            tail_pos = tl.where(jt == j, j + below, tail_pos)
        # Each row belongs to one CTA. Complete loads before scattering within that row.
        tl.debug_barrier()
        o = tl.arange(0, BLOCK)
        tl.store(row_ptr + c0 + o + shift, x, mask=main)
        tl.store(row_ptr + c0 + tail_pos, tail_ids, mask=tail)


@triton.jit
def _sort_selected_runs(
    indices,
    lengths,
    stride,
    width,
    b1,
    b2,
    b3,
    NP: tl.constexpr,
    BLOCK: tl.constexpr,
    POOL_BLOCK: tl.constexpr,
    TAIL: tl.constexpr,
):
    """_sort_index_prefixes for a prefix of NP pool lists [0, b1), [b1, b2), ...
    ([b_{NP-1}, width) the last) whose key ranges ascend pool by pool: when
    every list is one ascending run plus an ascending tail of at most TAIL
    keys (torch.topk's order) and no slot is -1, the lists are merged in
    place; any other row takes the sort."""
    row = tl.program_id(0)
    row_ptr = indices + row.to(tl.int64) * stride
    ok = _pool_runs_ok(row_ptr, 0, b1, POOL_BLOCK, TAIL)
    if NP > 1:
        ok = ok & _pool_runs_ok(row_ptr, b1, b2, POOL_BLOCK, TAIL)
    if NP > 2:
        ok = ok & _pool_runs_ok(row_ptr, b2, b3, POOL_BLOCK, TAIL)
    if NP > 3:
        ok = ok & _pool_runs_ok(row_ptr, b3, width, POOL_BLOCK, TAIL)
    if ok:
        _merge_pool_tail(row_ptr, 0, b1, POOL_BLOCK, TAIL)
        if NP > 1:
            _merge_pool_tail(row_ptr, b1, b2, POOL_BLOCK, TAIL)
        if NP > 2:
            _merge_pool_tail(row_ptr, b2, b3, POOL_BLOCK, TAIL)
        if NP > 3:
            _merge_pool_tail(row_ptr, b3, width, POOL_BLOCK, TAIL)
        tl.store(lengths + row, width)
    else:
        _sort_prefix_row(row_ptr, lengths, row, width, BLOCK)


@triton.jit
def _window_insertions(
    indices,
    lengths,
    runs,
    insertions,
    heads,
    seqlen_k,
    stride,
    nr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    run = tl.arange(0, BLOCK)
    base = (row // heads * nr + run) * 3
    low = tl.full((BLOCK,), 0, tl.int32)
    high = tl.full((BLOCK,), 0, tl.int32) + tl.load(lengths + row)
    key_start = tl.load(runs + base, mask=run < nr, other=0)
    key_start += (row % heads) * seqlen_k
    index_base = indices + row.to(tl.int64) * stride
    for _ in range(SEARCH_STEPS):
        mid = (low + high) // 2
        val = tl.load(index_base + mid, mask=(low < high) & (run < nr), other=0)
        right = (low < high) & (val < key_start)
        low = tl.where(right, mid + 1, low)
        high = tl.where((low < high) & ~right, mid, high)
    tl.store(insertions + row * nr + run, low, mask=run < nr)


@triton.jit
def _shift_selected_indices(
    indices,
    lengths,
    runs,
    insertions,
    heads,
    stride,
    nr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    row_length = tl.load(lengths + row)
    row_base = indices + row.to(tl.int64) * stride
    ids = tl.load(row_base + col, mask=col < row_length, other=-1)
    shift = tl.full((BLOCK,), 0, tl.int32)
    added = 0
    for run in range(nr):
        run_size = tl.load(runs + (row // heads * nr + run) * 3 + 1)
        insertion = tl.load(insertions + row * nr + run)
        shift += tl.where(insertion <= col, run_size, 0)
        added += run_size
    # Each row belongs to one CTA. Complete loads before scattering within that row.
    tl.debug_barrier()
    tl.store(row_base + col + shift, ids, mask=col < row_length)
    tl.store(lengths + row, row_length + added)


def merge_window_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    runs: torch.Tensor,
    heads: int,
    seqlen_k: int,
    selected_width: int,
    max_run_length: int,
    pool_widths: tuple[int, ...] | None = None,
) -> None:
    """Sort the selected prefix, then insert each disjoint window run.

    ``pool_widths``: the prefix is these pools' lists side by side, the pools'
    key ranges ascending and disjoint; rows in torch.topk's order are then
    merged instead of sorted (same result)."""
    rows, stride = indices.shape
    sort_block = triton.next_power_of_2(selected_width)
    if (
        pool_widths
        and len(pool_widths) <= _RUN_MERGE_MAX_POOLS
        and sum(pool_widths) == selected_width
    ):
        bounds = list(itertools.accumulate(pool_widths))
        bounds += [selected_width] * (_RUN_MERGE_MAX_POOLS - len(bounds))
        _sort_selected_runs[(rows,)](
            indices,
            lengths,
            stride,
            selected_width,
            *bounds[:3],
            NP=len(pool_widths),
            BLOCK=sort_block,
            POOL_BLOCK=triton.next_power_of_2(max(pool_widths)),
            TAIL=_RUN_MERGE_TAIL,
            num_warps=8,
        )
    else:
        _sort_index_prefixes[(rows,)](
            indices,
            lengths,
            stride,
            selected_width,
            BLOCK=sort_block,
            num_warps=8,
        )
    if not max_run_length:
        return
    nr = runs.shape[1]
    insertions = torch.empty((rows, nr), dtype=torch.int32, device=indices.device)
    _window_insertions[(rows,)](
        indices,
        lengths,
        runs,
        insertions,
        heads,
        seqlen_k,
        stride,
        nr,
        SEARCH_STEPS=selected_width.bit_length(),
        BLOCK=triton.next_power_of_2(max(32, nr)),
    )
    _shift_selected_indices[(rows,)](
        indices,
        lengths,
        runs,
        insertions,
        heads,
        stride,
        nr,
        BLOCK=sort_block,
        num_warps=8,
    )
    _write_window_runs[(rows, nr, triton.cdiv(max_run_length, 256))](
        runs,
        insertions,
        indices,
        heads,
        seqlen_k,
        nr,
        stride,
        selected_width,
        BLOCK=256,
    )


@triton.jit
def _compact_selected_prefix(
    indices,
    lengths,
    selected_lengths,
    runs,
    heads,
    stride,
    width,
    nr,
    BLOCK: tl.constexpr,
    RUN_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    row_ptr = indices + row.to(tl.int64) * stride
    ids = tl.load(row_ptr + col, mask=col < width, other=-1)
    valid = ids >= 0
    offsets = tl.cumsum(valid.to(tl.int32)) - 1
    count = tl.sum(valid.to(tl.int32), axis=0)
    tl.debug_barrier()
    tl.store(row_ptr + offsets, ids, mask=valid)
    tl.store(row_ptr + col, -1, mask=(col >= count) & (col < width))
    if RUN_BLOCK:
        run = tl.arange(0, RUN_BLOCK)
        base = (row // heads * nr + run) * 3
        sizes = tl.load(runs + base + 1, mask=run < nr, other=0)
        tl.store(selected_lengths + row, count)
        count += tl.sum(sizes, axis=0)
    tl.store(lengths + row, count)


def append_window_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    runs: torch.Tensor,
    heads: int,
    seqlen_k: int,
    selected_width: int,
    max_run_length: int,
) -> None:
    """Compact the selected indices and append disjoint window runs."""
    rows, stride = indices.shape
    nr = runs.shape[1]
    selected_lengths = torch.empty_like(lengths) if max_run_length else lengths
    _compact_selected_prefix[(rows,)](
        indices,
        lengths,
        selected_lengths,
        runs,
        heads,
        stride,
        selected_width,
        nr,
        BLOCK=triton.next_power_of_2(selected_width),
        RUN_BLOCK=triton.next_power_of_2(nr) if max_run_length else 0,
        num_warps=8,
    )
    if not max_run_length:
        return
    _write_window_runs[(rows, nr, triton.cdiv(max_run_length, 256))](
        runs,
        selected_lengths,
        indices,
        heads,
        seqlen_k,
        nr,
        stride,
        selected_width,
        BLOCK=256,
        PER_RUN=False,
    )


# ---------------------------------------------------------------------------
# fused unpack_packed_output + LSE merge
# ---------------------------------------------------------------------------
# Packed sparse output: out_flat [q_rows, QT(+pad), D], lse_flat [q_rows, QT],
# q_row = c * nh_kv + g, tile row t = m * hpk + j for query head h = g * hpk + j
# of the token at cluster position (c, m).  Per token s the maps hold
# qrow0[s] = c * nh_kv and t0[s] = m * hpk (-1 / 0 for non-video tokens).
#
# Forward (per token s, head h): lse_v / out_v gathered from the packed tensors
# (-inf / 0 for non-video tokens), then exactly the ops of
# attention._compiled_lse_merge_forward.  Backward: _LSEMerge.backward with the
# packed scatter of index_copy / index_select / permute folded in.


@triton.jit
def _own_split_kernel(
    src_ptr,  # [R, K] int32 (R = C * G), -1 = pad
    rng_ptr,  # [C, 2] int32 [start, end) of the tile's own stream
    own_ptr,  # [R, KO] int32
    oth_ptr,  # [R, KO] int32
    cnt_ptr,  # [R, 3] int32 (n_first, n_second, first_is_own)
    K,
    KO,
    G,
    src_goff,  # group offset contained in src (key = x - g * src_goff)
    dst_goff,  # group offset added to the outputs
    BLOCK: tl.constexpr,
    SWAP: tl.constexpr,
):
    row = tl.program_id(0)
    c = row // G
    g = row % G
    lo = tl.load(rng_ptr + c * 2)
    hi = tl.load(rng_ptr + c * 2 + 1)
    i = tl.arange(0, BLOCK)
    m = i < K
    x = tl.load(src_ptr + row.to(tl.int64) * K + i, mask=m, other=-1)
    valid = m & (x >= 0)
    key = x - g * src_goff
    own = valid & (key >= lo) & (key < hi)
    oth = valid & (~own)
    own_i = own.to(tl.int32)
    oth_i = oth.to(tl.int32)
    po = tl.cumsum(own_i, axis=0) - 1
    pt = tl.cumsum(oth_i, axis=0) - 1
    n_own = tl.sum(own_i, axis=0)
    n_oth = tl.sum(oth_i, axis=0)
    val = key + g * dst_goff
    base = row.to(tl.int64) * KO
    # SWAP: the first output takes the row's larger part (own on a tie), the
    # second the smaller one (short -1 tails for the trimmed IndexSparse calls)
    first_own = n_own >= n_oth
    if not SWAP:
        first_own = n_own >= 0
    in_first = (own & first_own) | (oth & (~first_own))
    in_second = (own & (~first_own)) | (oth & first_own)
    pos = tl.where(own, po, pt)
    tl.store(own_ptr + base + pos, val, mask=in_first)
    tl.store(oth_ptr + base + pos, val, mask=in_second)
    n1 = tl.where(first_own, n_own, n_oth)
    n2 = tl.where(first_own, n_oth, n_own)
    mo = i < KO
    tl.store(own_ptr + base + i, tl.full([BLOCK], -1, tl.int32), mask=mo & (i >= n1))
    tl.store(oth_ptr + base + i, tl.full([BLOCK], -1, tl.int32), mask=mo & (i >= n2))
    tl.store(cnt_ptr + row * 3, n1)
    tl.store(cnt_ptr + row * 3 + 1, n2)
    tl.store(cnt_ptr + row * 3 + 2, first_own.to(tl.int32))


def partition_index_rows(
    src: torch.Tensor,  # [R, K] int32 (R = C * G); entries key + g * src_goff, -1 = pad
    stream_range: torch.Tensor,  # [C, 2] int32
    groups: int,
    *,
    src_goff: int = 0,
    dst_goff: int = 0,
    out: Optional[tuple] = None,  # (first, second, cnt) preallocated
    pad_to: int = 128,
    swap: bool = False,
):
    """-> (first [R, KO], second [R, KO], cnt [R, 3]) int32, KO = K rounded up
    to ``pad_to``: the stable own-stream / other partition of every row, -1
    tail, entries ``key + g * dst_goff``.  swap=False: first = own, second =
    other; swap=True: per row, first = the larger part (own on a tie), second
    = the smaller one.  cnt = (n_first, n_second, first_is_own)."""
    R, K = src.shape
    KO = -(-K // pad_to) * pad_to
    if out is None:
        own = torch.empty(R, KO, dtype=torch.int32, device=src.device)
        oth = torch.empty(R, KO, dtype=torch.int32, device=src.device)
        cnt = torch.empty(R, 3, dtype=torch.int32, device=src.device)
    else:
        own, oth, cnt = out
        assert own.shape == (R, KO) and oth.shape == (R, KO) and cnt.shape == (R, 3)
    if R == 0:
        return own, oth, cnt
    src = src.contiguous()
    rng = stream_range.to(device=src.device, dtype=torch.int32).contiguous()
    assert rng.shape[0] * groups == R, (rng.shape, groups, R)
    BLOCK = triton.next_power_of_2(max(K, KO))
    _own_split_kernel[(R,)](
        src,
        rng,
        own,
        oth,
        cnt,
        K,
        KO,
        groups,
        int(src_goff),
        int(dst_goff),
        BLOCK=BLOCK,
        SWAP=bool(swap),
        num_warps=8 if BLOCK >= 2048 else 4,
    )
    return own, oth, cnt
