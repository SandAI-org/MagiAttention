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

"""Select exact top-k indices from per-row candidates or fallback scores."""
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Int32, Int64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor
from quack.utils import elem_pointer


def _threads_for(lanes: int) -> int:
    return 1024 if lanes >= 8192 else 512


RADIX = 256
# histogram copies of the radix select (warp w counts into copy w % HCOPIES);
# the bin totals sum the copies
HCOPIES = 1


@dsl_user_op
def _u32_gt(a: Int32, b: Int32, *, loc=None, ip=None) -> Boolean:
    from cutlass._mlir.dialects import arith as _arith

    return Boolean(
        _arith.CmpIOp(
            _arith.CmpIPredicate.ugt,
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ).result
    )


@dsl_user_op
def _u32_shr(a: Int32, s: Int32, *, loc=None, ip=None) -> Int32:
    from cutlass._mlir.dialects import arith as _arith

    return Int32(
        _arith.ShRUIOp(
            a.ir_value(loc=loc, ip=ip),
            Int32(s).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ).result
    )


@dsl_user_op
def _clz(a: Int32, *, loc=None, ip=None) -> Int32:
    from cutlass._mlir.dialects import llvm

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_div(a: Int32, b: int, *, loc=None, ip=None) -> Int32:
    """a // b for a >= 0 and a compile-time b (unsigned: a multiply-shift, no floor fix-up)."""
    from cutlass._mlir.dialects import arith as _arith

    return Int32(
        _arith.DivUIOp(
            a.ir_value(loc=loc, ip=ip),
            Int32(b).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ).result
    )


@dsl_user_op
def _bits_to_f32(a: Int32, *, loc=None, ip=None) -> Float32:
    from cutlass._mlir.dialects import arith as _arith

    return Float32(
        _arith.BitcastOp(T.f32(), a.ir_value(loc=loc, ip=ip), loc=loc, ip=ip).result
    )


@dsl_user_op
def _f32_to_bits(a: Float32, *, loc=None, ip=None) -> Int32:
    from cutlass._mlir.dialects import arith as _arith

    return Int32(
        _arith.BitcastOp(T.i32(), a.ir_value(loc=loc, ip=ip), loc=loc, ip=ip).result
    )


@cute.jit
def _ordered_u32(bits: Int32) -> Int32:
    """torch's TopKTypeConfig<float> order as an unsigned int: negative floats
    flip the magnitude bits, every NaN is the maximum; then ^ 0x80000000 so
    that unsigned comparisons give the signed order.  0 is never produced
    (padding sentinel)."""
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    o = Int32(cutlass.select_(bits >= 0, bits, bits ^ 0x7FFFFFFF))
    o = Int32(cutlass.select_(is_nan, Int32(0x7FFFFFFF), o))
    return o ^ Int32(-2147483648)


@cute.jit
def _warp_totals(s_warp: cute.Tensor, off: int, nw: int, warp: Int32, lane: Int32):
    """From the nw warp totals at s_warp[off:]: (sum of those before ``warp``,
    sum of all), one shared load per lane and a shuffle scan (instead of nw
    loads per thread)."""
    v = Int32(0)
    if lane < nw:
        v = s_warp[off + lane]
    inc = v
    for i in cutlass.range_constexpr(5):
        sh = 1 << i
        other = cute.arch.shuffle_sync_up(inc, offset=sh, mask_and_clamp=0)
        if lane >= sh:
            inc = inc + other
    before = cute.arch.shuffle_sync(inc - v, warp)
    total = cute.arch.shuffle_sync(inc, nw - 1)
    return before, total


@cute.jit
def _block_scan_excl(
    s_warp: cute.Tensor, val: Int32, tidx: Int32, region: int, WARPS: int
):
    """Exclusive scan of one Int32 per thread over the CTA (packed fields
    welcome: no field overflows) -> (exclusive prefix, CTA total).
    s_warp[region * WARPS:]: the warp totals (callers alternate regions, so no
    barrier protects the previous reads).  One barrier."""
    lane = tidx & 31
    warp = tidx >> 5
    inc = val
    for i in cutlass.range_constexpr(5):
        off = 1 << i
        other = cute.arch.shuffle_sync_up(inc, offset=off, mask_and_clamp=0)
        if lane >= off:
            inc = inc + other
    if lane == 31:
        s_warp[region * WARPS + warp] = inc
    cute.arch.barrier()
    base, total = _warp_totals(s_warp, region * WARPS, WARPS, warp, lane)
    return base + inc - val, total


@cute.jit
def _radix_select(
    s_hist: cute.Tensor,
    s_warp: cute.Tensor,
    s_sel: cute.Tensor,
    u,
    rk: Int32,
    tidx: Int32,
    passes: int,
    wact: Boolean,
    skip: Int32 = None,
    prefix0: Int32 = None,
):
    """The rk-th largest of the nonzero u (unsigned order) over the CTA: an
    8-bit radix select, ``passes`` rounds from the top byte (fewer than 4:
    the found prefix, zeros below).  One shared histogram (HCOPIES; zero on
    entry, zero again on exit: each bin is cleared by the thread that sums
    it; the former 16 warp-private copies made the per-round sum and clear
    the shared-memory bottleneck), the bin scan's warp totals and the
    selection in alternating regions (parity of the round): three barriers
    per round.  ``skip`` (CTA-uniform):
    the number of top bytes every element shares (``prefix0``), whose rounds
    are skipped (their digit is known and the rank unchanged).
    -> (prefix, rank left)."""
    lane = tidx & 31
    warp = tidx >> 5
    prefix = Int32(0)
    if const_expr(skip is not None):
        prefix = prefix0
    for ps in cutlass.range_constexpr(passes):
        if const_expr(skip is None):
            prefix, rk = _radix_round(
                s_hist, s_warp, s_sel, u, rk, prefix, ps, wact, warp, lane, tidx
            )
        elif skip <= ps:
            prefix, rk = _radix_round(
                s_hist, s_warp, s_sel, u, rk, prefix, ps, wact, warp, lane, tidx
            )
    return prefix, rk


@cute.jit
def _radix_round(
    s_hist: cute.Tensor,
    s_warp: cute.Tensor,
    s_sel: cute.Tensor,
    u,
    rk: Int32,
    prefix: Int32,
    ps: int,
    wact: Boolean,
    warp: Int32,
    lane: Int32,
    tidx: Int32,
):
    """Round ps of _radix_select (digit bits 24 - 8 ps ..) -> (prefix, rk)."""
    sh = 24 - 8 * ps
    if wact:  # warp-uniform: a warp past the row's elements has nothing to count
        for i in cutlass.range_constexpr(len(u)):
            if const_expr(ps == 0):
                m = u[i] != 0
            else:
                m = (_u32_shr(u[i], sh + 8) == _u32_shr(prefix, sh + 8)) & (u[i] != 0)
            if m:
                d = _u32_shr(u[i], sh) & 0xFF
                cute.arch.atomic_add(
                    elem_pointer(s_hist, (warp % HCOPIES) * RADIX + d), Int32(1)
                )
    cute.arch.barrier()
    return _radix_pick(s_hist, s_warp, s_sel, rk, prefix, ps, lane, warp, tidx)


@cute.jit
def _radix_pick(
    s_hist: cute.Tensor,
    s_warp: cute.Tensor,
    s_sel: cute.Tensor,
    rk: Int32,
    prefix: Int32,
    ps: int,
    lane: Int32,
    warp: Int32,
    tidx: Int32,
):
    """The digit of round ps from the counted histogram (after a barrier):
    -> (prefix with the digit, rank left within it); clears the histogram."""
    WARPS = RADIX // 32  # s_warp regions 0 / 1 hold the bin scan's warp totals (8)
    sh = 24 - 8 * ps
    par = ps % 2
    # bin b = 255 - t: its total over the copies (clearing them), then an
    # inclusive scan ascending in t = the count of digits >= b
    tot = Int32(0)
    inc = Int32(0)
    if tidx < RADIX:
        b = RADIX - 1 - tidx
        for w in cutlass.range_constexpr(HCOPIES):
            tot = tot + s_hist[w * RADIX + b]
            s_hist[w * RADIX + b] = Int32(0)
        inc = tot
        for i in cutlass.range_constexpr(5):
            off = 1 << i
            other = cute.arch.shuffle_sync_up(inc, offset=off, mask_and_clamp=0)
            if lane >= off:
                inc = inc + other
        if lane == 31:
            s_warp[par * WARPS + warp] = inc
    cute.arch.barrier()
    if tidx < RADIX:
        base, _t = _warp_totals(s_warp, par * WARPS, RADIX // 32, warp, lane)
        cge = base + inc  # digits >= b
        cgt = cge - tot  # digits > b
        if (cge >= rk) & (cgt < rk):
            s_sel[2 * par] = RADIX - 1 - tidx
            s_sel[2 * par + 1] = rk - cgt
    cute.arch.barrier()
    prefix = prefix | (s_sel[2 * par] << sh)
    rk = s_sel[2 * par + 1]
    return prefix, rk


class _ThreadSlots:
    """key[i] of the calling thread, kept in shared memory at i * THREADS + tidx."""

    def __init__(self, t, tidx, threads):
        self.t, self.tidx, self.threads = t, tidx, threads

    def __getitem__(self, i):
        return self.t[i * self.threads + self.tidx]


class RowSelect:
    """LANES: candidates per row (E = LANES / THREADS per thread); VALUES_ONLY:
    the m-th largest value of fp32 rows (threshold); otherwise the full
    candidate selection."""

    def __init__(
        self,
        lanes: int,
        values_only: bool,
        packed: bool = False,
        buffer_order: bool = False,
        passes: int = 4,
        stage_k: int = 0,
        bn: int = 0,
        threads: int = 512,
        tile_capacity: int = 1024,
    ):
        assert lanes % threads == 0 and threads >= RADIX
        self.THREADS = threads
        self.WARPS = threads // 32
        # Wide ordered candidate rows need room for the per-tile scan.
        default_min_blocks = 2 if threads >= 1024 or lanes > 8 * threads else 3
        if tile_capacity > 1024 and lanes >= 24576 and not buffer_order:
            default_min_blocks = 1
        self.MIN_BLOCKS = default_min_blocks
        self.TILE_CAPACITY = tile_capacity
        assert packed or not buffer_order
        assert 1 <= passes <= 4 and (passes == 4 or values_only)
        self.LANES = lanes
        self.E = lanes // threads
        self.VALUES_ONLY = values_only
        # PASSES < 4 (threshold estimate only): the radix select stops after
        # PASSES bytes; the result is the found prefix with zero low bits, i.e.
        # <= the true m-th largest (a lower threshold -> a few more candidates,
        # never fewer), one histogram round cheaper per skipped pass.
        self.PASSES = passes
        # PACKED (inference): the selected keys as int32 packed keys (key +
        # k_start + (row % G) * S), no values.  BUFFER_ORDER: the set mode of
        # the module doc (buffer order, no per-tile order pass); otherwise
        # torch's order as the int64 kernel.  The == k-th ties are the lowest
        # keys in every mode.
        self.PACKED = packed
        self.SET_MODE = buffer_order
        # STAGE_K > 0 (packed, key order, k <= STAGE_K): the output row is
        # assembled in shared memory and stored coalesced
        self.STAGE_K = stage_k
        # the column-tile width as a compile-time constant (key // BN: a
        # multiply-shift instead of an integer division)
        self.BN = bn

    @cute.jit
    def __call__(
        self,
        mIn: cute.Tensor,  # values: [R, n] fp32 | candidates: [R, STRIDE] int64
        mCount: cute.Tensor,  # [R] int32 (unused for values)
        mTileCnt: cute.Tensor,  # [num_n * R] int32
        mTileBase: cute.Tensor,  # [num_n * R] int32
        mOutI: cute.Tensor,  # [R * k] int64 | values: [R] fp32 (the m-th largest)
        mOutV: cute.Tensor,  # [R * k] fp32
        mFlag: cute.Tensor,  # [R] int32
        mSlot: cute.Tensor,  # [1] int32 (fallback slot counter)
        mRowSlot: cute.Tensor,  # [R] int32
        mSlotRow: cute.Tensor,  # [FB_SLOTS] int32
        k: Int32,
        n_min: Int32,  # rows with n_min < count <= n_max are handled by this launch
        n_max: Int32,
        cap: Int32,  # rows with count > cap (or < k) are flagged (by the launch with n_min == 0)
        num_n: Int32,
        bn: Int32,
        fb_slots: Int32,
        k_start: Int32,  # SET_MODE: packed key offset k_start + (row % G) * S
        G: Int32,
        S: Int32,
        output_rows,
        row_offsets,
        stream,
    ):
        self.kernel(
            mIn,
            mCount,
            mTileCnt,
            mTileBase,
            mOutI,
            mOutV,
            mFlag,
            mSlot,
            mRowSlot,
            mSlotRow,
            k,
            n_min,
            n_max,
            cap,
            num_n,
            bn,
            fb_slots,
            k_start,
            G,
            S,
            output_rows,
            row_offsets,
        ).launch(
            grid=[mIn.shape[0], 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.MIN_BLOCKS,
        )

    @cute.kernel
    def kernel(
        self,
        mIn,
        mCount,
        mTileCnt,
        mTileBase,
        mOutI,
        mOutV,
        mFlag,
        mSlot,
        mRowSlot,
        mSlotRow,
        k,
        n_min,
        n_max,
        cap,
        num_n,
        bn,
        fb_slots,
        k_start,
        G,
        S,
        output_rows,
        row_offsets,
    ):
        E = self.E
        LANES = self.LANES
        THREADS = const_expr(self.THREADS)
        WARPS = const_expr(self.WARPS)
        VALUES_ONLY = const_expr(self.VALUES_ONLY)
        SET_MODE = const_expr(self.SET_MODE)
        PACKED = const_expr(self.PACKED)
        tidx = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]

        output_row = row
        if const_expr(output_rows is not None):
            output_row = output_rows[row]
        if const_expr(row_offsets is not None):
            k = row_offsets[output_row + 1] - row_offsets[output_row]

        smem = cutlass.utils.SmemAllocator()
        s_hist = smem.allocate_tensor(
            Int32, cute.make_layout(HCOPIES * RADIX), byte_alignment=16
        )
        # warp totals: regions 0 / 1 for the radix rounds, 2 / 3 for the block scans
        s_warp = smem.allocate_tensor(
            Int32, cute.make_layout(4 * WARPS), byte_alignment=16
        )  # >= 2 * 8 + 2 * WARPS
        s_sel = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
        s_mm = smem.allocate_tensor(
            Int32, cute.make_layout(2 * WARPS), byte_alignment=16
        )
        ORDERED = const_expr(not VALUES_ONLY and not SET_MODE)
        STAGED = const_expr(ORDERED and self.PACKED and self.STAGE_K > 0)
        BN = const_expr(self.BN)
        TPT = const_expr((self.TILE_CAPACITY + THREADS - 1) // THREADS)
        if const_expr(ORDERED):
            # per column tile: the run's buffer-order scan at its start / end
            s_lo = smem.allocate_tensor(
                Int32, cute.make_layout(TPT * THREADS), byte_alignment=16
            )
            s_hi = smem.allocate_tensor(
                Int32, cute.make_layout(TPT * THREADS), byte_alignment=16
            )
        if const_expr(ORDERED):
            # the candidates' keys, thread-private (element i of thread t at
            # i * THREADS + t: conflict-free, no barrier), out of the registers
            s_key = smem.allocate_tensor(
                Int32, cute.make_layout(LANES), byte_alignment=16
            )
        if const_expr(STAGED):
            s_out = smem.allocate_tensor(
                Int32, cute.make_layout(self.STAGE_K), byte_alignment=16
            )

        if const_expr(VALUES_ONLY):
            n = Int32(mIn.shape[1])
            good = Boolean(True)
        else:
            n = mCount[row]
            good = (n >= k) & (n <= n_max) & (n > n_min)
            if n_min == 0:
                # the first launch of a row: its flag and fallback slot (a row
                # above this launch's tier but within the cap is served by the
                # next launch, not by the fallback)
                if tidx == 0:
                    if (n >= k) & (n <= cap):
                        mFlag[output_row] = Int32(0)
                    else:
                        mFlag[output_row] = Int32(1)
                        slot = cute.arch.atomic_add(
                            elem_pointer(mSlot, Int32(0)), Int32(1)
                        )
                        mRowSlot[output_row] = slot
                        if slot < fb_slots:
                            mSlotRow[slot] = output_row
        if good:
            c = tidx
            while c < HCOPIES * RADIX:
                s_hist[c] = Int32(0)
                c = c + THREADS
            if const_expr(ORDERED):
                for it in cutlass.range_constexpr(TPT):
                    s_lo[tidx + it * THREADS] = Int32(0)
                    s_hi[tidx + it * THREADS] = Int32(0)
            # ---- load: thread-contiguous chunk j = tidx * E + i
            u = []
            key = []
            for i in cutlass.range_constexpr(E):
                j = tidx * E + i
                ui = Int32(0)
                ki = Int32(0)
                if j < n:
                    if const_expr(VALUES_ONLY):
                        ui = _ordered_u32(_f32_to_bits(mIn[row, j]))
                    else:
                        p = mIn[row, j]
                        ki = (p >> 32).to(Int32)
                        ui = _ordered_u32((p & Int64(0xFFFFFFFF)).to(Int32))
                u.append(ui)
                if const_expr(ORDERED):
                    s_key[i * THREADS + tidx] = ki
                else:
                    key.append(ki)
            if const_expr(ORDERED):
                key = _ThreadSlots(s_key, tidx, THREADS)
                # the keys next to this warp's chunk (run edges), -1: none
                k_edge_prev = Int32(-1)
                k_edge_next = Int32(-1)
                if (tidx & 31) == 0:
                    if (tidx > 0) & (tidx * E <= n):
                        k_edge_prev = (mIn[row, tidx * E - 1] >> 32).to(Int32)
                if (tidx & 31) == 31:
                    if tidx * E + E < n:
                        k_edge_next = (mIn[row, tidx * E + E] >> 32).to(Int32)
            wact = (tidx >> 5) * (32 * E) < n  # this warp holds elements
            if const_expr(not VALUES_ONLY):
                # the row's min / max (signed view of the unsigned order) per warp
                mn = Int32(0x7FFFFFFF)
                mx = Int32(-2147483648)
                for i in cutlass.range_constexpr(E):
                    sv = u[i] ^ Int32(-2147483648)
                    mn = Int32(cutlass.select_((u[i] != 0) & (sv < mn), sv, mn))
                    mx = Int32(cutlass.select_((u[i] != 0) & (sv > mx), sv, mx))
                mn = cute.arch.warp_redux_sync(mn, "min")
                mx = cute.arch.warp_redux_sync(mx, "max")
                if (tidx & 31) == 0:
                    s_mm[tidx >> 5] = mn
                    s_mm[WARPS + (tidx >> 5)] = mx
            cute.arch.barrier()  # s_hist zeroed, s_mm written
            skip = None
            prefix0 = None
            if const_expr(not VALUES_ONLY):
                # the top bytes shared by every candidate: their radix rounds are skipped
                lane_ = tidx & 31
                vmn = Int32(0x7FFFFFFF)
                vmx = Int32(-2147483648)
                if lane_ < WARPS:
                    vmn = s_mm[lane_]
                    vmx = s_mm[WARPS + lane_]
                umin = cute.arch.warp_redux_sync(vmn, "min") ^ Int32(-2147483648)
                umax = cute.arch.warp_redux_sync(vmx, "max") ^ Int32(-2147483648)
                skip = _clz(umin ^ umax) >> 3
                keep = Int32(
                    cutlass.select_(skip == 0, Int32(0), Int32(-1) << (32 - 8 * skip))
                )
                prefix0 = umin & keep
            # ---- k-th largest: radix select
            kth, _rk = _radix_select(
                s_hist, s_warp, s_sel, u, k, tidx, self.PASSES, wact, skip, prefix0
            )
            if const_expr(VALUES_ONLY):
                if tidx == 0:
                    mOutI[row] = _bits_to_f32(_ordered_u32_inv(kth))
            elif const_expr(SET_MODE):
                # ---- flags (packed gt | eq << 16) and their exclusive scan in buffer order
                local = Int32(0)
                pk = []
                for i in cutlass.range_constexpr(E):
                    g = _u32_gt(u[i], kth).to(Int32)
                    e = (u[i] == kth).to(Int32)
                    pk.append(g | (e << 16))
                    local = local + pk[i]
                base, total = _block_scan_excl(s_warp, local, tidx, 2, WARPS)
                n_gt = total & 0xFFFF
                n_eq = _u32_shr(total, 16)
                k_eq = k - n_gt  # >= 1: the == k-th elements to take (lowest keys)
                # u2: the ties in inverted key order (larger = lower key; 0 = not a tie)
                u2 = []
                for i in cutlass.range_constexpr(E):
                    u2.append(
                        Int32(
                            cutlass.select_(
                                u[i] == kth, Int32(0x7FFFFFFF) - key[i], Int32(0)
                            )
                        )
                    )
                t2 = Int32(0)
                if n_eq > k_eq:
                    # more ties than slots (rows of duplicate keys): the k_eq-th
                    # largest u2 by the same radix select -> ties with u2 >= t2
                    # are exactly the k_eq lowest keys
                    t2, _rk2 = _radix_select(
                        s_hist, s_warp, s_sel, u2, k_eq, tidx, 4, wact
                    )
                # ---- the selected ties and their exclusive scan (t2 == 0: every tie)
                local2 = Int32(0)
                se = []
                for i in cutlass.range_constexpr(E):
                    si = ((u[i] == kth) & (u2[i] >= t2)).to(Int32)
                    se.append(si)
                    local2 = local2 + si
                base2, _t2 = _block_scan_excl(s_warp, local2, tidx, 3, WARPS)
                # ---- write: > k-th in buffer order, then the selected ties
                run = base
                run2 = base2
                obase = row.to(Int64) * k.to(Int64)
                if const_expr(row_offsets is not None):
                    obase = row_offsets[output_row].to(Int64)
                off = k_start + (row % G) * S
                for i in cutlass.range_constexpr(E):
                    if (pk[i] & 0xFFFF) != 0:
                        mOutI[obase + (run & 0xFFFF).to(Int64)] = key[i] + off
                    elif se[i] != 0:
                        mOutI[obase + (n_gt + run2).to(Int64)] = key[i] + off
                    run = run + pk[i]
                    run2 = run2 + se[i]
            else:
                # ---- flags and their exclusive scan in buffer order (packed gt | eq << 16)
                local = Int32(0)
                for i in cutlass.range_constexpr(E):
                    local = local + (
                        _u32_gt(u[i], kth).to(Int32) | ((u[i] == kth).to(Int32) << 16)
                    )
                base, total = _block_scan_excl(s_warp, local, tidx, 2, WARPS)
                n_gt = total & 0xFFFF
                # ---- the runs: one per column tile with candidates, contiguous
                # in the buffer, ascending key within; a run starts (ends)
                # where the tile of the neighbouring element differs.
                # s_lo[tile] / s_hi[tile]: the buffer-order scan at its start / end
                j0 = tidx * E
                lane = tidx & 31

                # tile of element i (-1: past the row's candidates)
                def tile_of(i):
                    return Int32(
                        cutlass.select_(j0 + i < n, _u32_div(key[i], BN), Int32(-1))
                    )

                t_first = tile_of(0)
                t_last = tile_of(E - 1)
                # the neighbours' tiles: from the adjacent lanes, at the warp
                # edges from the buffer (loaded with the candidates)
                tprev = cute.arch.shuffle_sync_up(t_last, offset=1, mask_and_clamp=0)
                tnext = cute.arch.shuffle_sync_down(t_first, offset=1)
                if lane == 0:
                    tprev = Int32(
                        cutlass.select_(
                            k_edge_prev >= 0, _u32_div(k_edge_prev, BN), Int32(-1)
                        )
                    )
                if lane == 31:
                    tnext = Int32(
                        cutlass.select_(
                            k_edge_next >= 0, _u32_div(k_edge_next, BN), Int32(-1)
                        )
                    )
                run = base
                tp = tprev
                ti = t_first
                for i in cutlass.range_constexpr(E):
                    pki = _u32_gt(u[i], kth).to(Int32) | ((u[i] == kth).to(Int32) << 16)
                    tn = tnext
                    if const_expr(i < E - 1):
                        tn = tile_of(i + 1)
                    if (ti >= 0) & (tp != ti):
                        s_lo[ti] = run
                    if (ti >= 0) & (tn != ti):
                        s_hi[ti] = run + pki
                    run = run + pki
                    tp = ti
                    ti = tn
                cute.arch.barrier()
                # ---- per tile (key order): selected counts of its run and the
                # key-order offsets; thread t holds the tiles [t TPT, (t + 1) TPT);
                # s_lo / s_hi become the gt / eq deltas buffer order -> key order
                cnts = []
                los = []
                tsum = Int32(0)
                for it in cutlass.range_constexpr(TPT):
                    t = tidx * TPT + it
                    lo = s_lo[t]
                    cnt = s_hi[t] - lo
                    cnts.append(cnt)
                    los.append(lo)
                    tsum = tsum + cnt
                off, _t3 = _block_scan_excl(s_warp, tsum, tidx, 3, WARPS)
                for it in cutlass.range_constexpr(TPT):
                    t = tidx * TPT + it
                    s_lo[t] = (off & 0xFFFF) - (los[it] & 0xFFFF)
                    s_hi[t] = _u32_shr(off, 16) - _u32_shr(los[it], 16)
                    off = off + cnts[it]
                cute.arch.barrier()
                # ---- the selected elements (STAGED: through smem, then coalesced stores)
                run = base
                obase = row.to(Int64) * k.to(Int64)
                if const_expr(row_offsets is not None):
                    obase = row_offsets[output_row].to(Int64)
                for i in cutlass.range_constexpr(E):
                    g = _u32_gt(u[i], kth)
                    e = u[i] == kth
                    if g | e:
                        tile = _u32_div(key[i], BN)
                        pos = Int32(0)
                        if g:
                            pos = s_lo[tile] + (run & 0xFFFF)
                        else:
                            pos = n_gt + s_hi[tile] + _u32_shr(run, 16)
                        if pos < k:
                            if const_expr(STAGED):
                                s_out[pos] = key[i]
                            elif const_expr(PACKED):
                                mOutI[obase + pos.to(Int64)] = key[i] + (
                                    k_start + (row % G) * S
                                )
                            else:
                                mOutI[obase + pos.to(Int64)] = key[i].to(
                                    mOutI.element_type
                                )
                                if const_expr(mOutV is not None):
                                    mOutV[obase + pos.to(Int64)] = _bits_to_f32(
                                        _ordered_u32_inv(u[i])
                                    )
                    run = run + (g.to(Int32) | (e.to(Int32) << 16))
                if const_expr(STAGED):
                    cute.arch.barrier()
                    koff = k_start + (row % G) * S
                    c = tidx
                    while c < k:
                        mOutI[obase + c.to(Int64)] = s_out[c] + koff
                        c = c + THREADS


class FallbackSelect:
    """Exact top-k of the flagged rows whose scores are in the fallback
    scratch (slots < fb_slots, see fused_score_topk), torch's order: per row
    a 1024-thread CTA streams the row's S scores (L2-resident) through the
    same 8-bit radix select (4 rounds), then two warp-segmented passes write
    the > k-th keys by ascending key and the == k-th ones until k (ballot
    ranks; one block scan of the warp counts).  Persistent over the slots:
    with nothing flagged every CTA reads the slot count and exits.  ~0.05 ms
    per row at S = 128520 (the Triton kernel: ~1 ms, its tl.histogram)."""

    THREADS = 1024
    WARPS = 32

    def __init__(self, packed: bool, grid: int):
        self.PACKED = packed
        self.GRID = grid

    @cute.jit
    def __call__(
        self,
        mScr: cute.Tensor,
        mSlot: cute.Tensor,
        mSlotRow: cute.Tensor,
        mOutI: cute.Tensor,
        mOutV: cute.Tensor,
        k: Int32,
        S: Int32,
        fb_slots: Int32,
        k_start: Int32,
        G: Int32,
        SK: Int32,
        slot_base: Int32,
        row_offsets,
        stream,
    ):
        self.kernel(
            mScr,
            mSlot,
            mSlotRow,
            mOutI,
            mOutV,
            k,
            S,
            fb_slots,
            k_start,
            G,
            SK,
            slot_base,
            row_offsets,
        ).launch(
            grid=[self.GRID, 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mScr,
        mSlot,
        mSlotRow,
        mOutI,
        mOutV,
        k,
        S,
        fb_slots,
        k_start,
        G,
        SK,
        slot_base,
        row_offsets,
    ):
        THREADS = const_expr(self.THREADS)
        WARPS = const_expr(self.WARPS)
        PACKED = const_expr(self.PACKED)
        tidx = cute.arch.thread_idx()[0]
        lane = tidx & 31
        warp = tidx >> 5
        smem = cutlass.utils.SmemAllocator()
        s_hist = smem.allocate_tensor(
            Int32, cute.make_layout(HCOPIES * RADIX), byte_alignment=16
        )
        # warp totals: [0, 16) the radix rounds, [32, 64) / [64, 96) the > / == counts
        s_warp = smem.allocate_tensor(
            Int32, cute.make_layout(4 * WARPS), byte_alignment=16
        )
        s_sel = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
        # one round of the slots: flagged rows slot_row[slot_base + sl], sl < fb_slots
        n_slots = mSlot[0] - slot_base
        if n_slots > fb_slots:
            n_slots = fb_slots
        sl = cute.arch.block_idx()[0]
        if sl < n_slots:
            c = tidx
            while c < HCOPIES * RADIX:
                s_hist[c] = Int32(0)
                c = c + THREADS
            cute.arch.barrier()
        seg = ((S + WARPS - 1) // WARPS + 31) // 32 * 32  # keys per warp segment
        lt = (Int32(1) << lane) - 1
        while sl < n_slots:
            row = mSlotRow[slot_base + sl]
            if const_expr(row_offsets is not None):
                k = row_offsets[row + 1] - row_offsets[row]
            sbase = sl.to(Int64) * S.to(Int64)
            # ---- the k-th largest: radix select streaming the row
            prefix = Int32(0)
            rk = k
            for ps in cutlass.range_constexpr(4):
                sh = 24 - 8 * ps
                c = tidx
                while c < S:
                    u = _ordered_u32(_f32_to_bits(mScr[sbase + c.to(Int64)]))
                    m = Boolean(True)
                    if const_expr(ps > 0):
                        m = _u32_shr(u, sh + 8) == _u32_shr(prefix, sh + 8)
                    if m:
                        cute.arch.atomic_add(
                            elem_pointer(
                                s_hist,
                                (warp % HCOPIES) * RADIX + (_u32_shr(u, sh) & 0xFF),
                            ),
                            Int32(1),
                        )
                    c = c + THREADS
                cute.arch.barrier()
                prefix, rk = _radix_pick(
                    s_hist, s_warp, s_sel, rk, prefix, ps, lane, warp, tidx
                )
            kth = prefix
            n_gt = k - rk  # rk: the == k-th elements to take
            # ---- per warp segment [lo, hi): its > / == counts
            lo = warp * seg
            hi = lo + seg
            if hi > S:
                hi = S
            cg = Int32(0)
            ce = Int32(0)
            c = lo + lane
            while c - lane < hi:
                g = Boolean(False)
                e = Boolean(False)
                if c < hi:
                    u = _ordered_u32(_f32_to_bits(mScr[sbase + c.to(Int64)]))
                    g = _u32_gt(u, kth)
                    e = u == kth
                cg = cg + cute.arch.popc(cute.arch.vote_ballot_sync(g))
                ce = ce + cute.arch.popc(cute.arch.vote_ballot_sync(e))
                c = c + 32
            if lane == 0:
                s_warp[WARPS + warp] = cg
                s_warp[2 * WARPS + warp] = ce
            cute.arch.barrier()
            rg, _tg = _warp_totals(s_warp, WARPS, WARPS, warp, lane)
            re, _te = _warp_totals(s_warp, 2 * WARPS, WARPS, warp, lane)
            # ---- write: rank = selected elements of lower key
            obase = row.to(Int64) * k.to(Int64)
            if const_expr(row_offsets is not None):
                obase = row_offsets[row].to(Int64)
            koff = k_start + (row % G) * SK
            c = lo + lane
            while c - lane < hi:
                g = Boolean(False)
                e = Boolean(False)
                bits = Int32(0)
                if c < hi:
                    bits = _f32_to_bits(mScr[sbase + c.to(Int64)])
                    u = _ordered_u32(bits)
                    g = _u32_gt(u, kth)
                    e = u == kth
                mg = cute.arch.vote_ballot_sync(g)
                me = cute.arch.vote_ballot_sync(e)
                pos = Int32(-1)
                if g:
                    pos = rg + cute.arch.popc(mg & lt)
                elif e:
                    pos = n_gt + re + cute.arch.popc(me & lt)
                if (pos >= 0) & (pos < k):
                    if const_expr(PACKED):
                        mOutI[obase + pos.to(Int64)] = c + koff
                    else:
                        mOutI[obase + pos.to(Int64)] = c.to(mOutI.element_type)
                        if const_expr(mOutV is not None):
                            mOutV[obase + pos.to(Int64)] = _bits_to_f32(bits)
                rg = rg + cute.arch.popc(mg)
                re = re + cute.arch.popc(me)
                c = c + 32
            sl = sl + self.GRID


@cute.jit
def _ordered_u32_inv(o: Int32) -> Int32:
    """Inverse of _ordered_u32 for non-NaN values (the fp32 bits); NaN gives
    the canonical NaN."""
    s = o ^ Int32(-2147483648)
    bits = Int32(cutlass.select_(s >= 0, s, s ^ 0x7FFFFFFF))
    return Int32(cutlass.select_(s == 0x7FFFFFFF, Int32(0x7FC00000), bits))


@lru_cache(maxsize=None)
def _compile(
    lanes: int,
    values_only: bool,
    packed: bool = False,
    buffer_order: bool = False,
    passes: int = 4,
    stage_k: int = 0,
    bn: int = 0,
    threads: int = 512,
    tile_capacity: int = 1024,
    int32_output: bool = False,
    ragged: bool = False,
    write_values: bool = True,
):
    op = RowSelect(
        lanes,
        values_only,
        packed,
        buffer_order,
        passes,
        stage_k,
        bn,
        threads,
        tile_capacity=tile_capacity,
    )
    sym = cute.sym_int
    if values_only:
        mIn = make_fake_tensor(Float32, (sym(), sym()), leading_dim=1, divisibility=1)
        mOutI = make_fake_tensor(Float32, (sym(),), leading_dim=0, divisibility=1)
    elif packed or int32_output:
        mIn = make_fake_tensor(Int64, (sym(), sym()), leading_dim=1, divisibility=2)
        mOutI = make_fake_tensor(Int32, (sym(),), leading_dim=0, divisibility=4)
    else:
        mIn = make_fake_tensor(Int64, (sym(), sym()), leading_dim=1, divisibility=2)
        mOutI = make_fake_tensor(Int64, (sym(),), leading_dim=0, divisibility=2)

    def i32():
        return make_fake_tensor(Int32, (sym(),), leading_dim=0, divisibility=1)

    fn = cute.compile(
        op,
        mIn,
        i32(),
        i32(),
        i32(),
        mOutI,
        (
            make_fake_tensor(Float32, (sym(),), leading_dim=0, divisibility=1)
            if write_values
            else None
        ),
        i32(),
        i32(),
        i32(),
        i32(),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(0),
        i32() if ragged else None,
        i32() if ragged else None,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    return fn


def select_candidates(
    cand,
    count,
    tile_cnt,
    tile_base,
    k,
    cap,
    tier,
    bn,
    out_i,
    out_v,
    flag,
    slot,
    row_slot,
    slot_row,
    fb_slots,
    packed=None,
    order="key",
    row_offsets=None,
    key_tiles=None,
    output_rows=None,
):
    """cand [R, stride] int64; records [num_n, R]; writes out_i [R, k] int32 or int64, out_v [R, k] fp32, flag, slots.
    Rows with count <= tier run on tier lanes (one launch), the others on cap lanes (a second launch);
    a 1024-thread tier is preceded by a 512-thread one at 7/8 of its width.
    ``packed=(k_start, G, S)``: out_i [R, k] int32 holds the same selected keys as the packed
    index map (``key + k_start + (row % G) * S``, no -1), out_v is not written; ``order="key"``
    keeps torch's order (the int64 kernel's lists bitwise), ``order="buffer"`` is the set mode
    (buffer order, no per-tile order pass)."""
    R, stride = cand.shape
    num_n = tile_cnt.shape[0] if key_tiles is None else key_tiles
    assert num_n <= 4096 and cap % 1024 == 0 and k < 65536
    tile_capacity = next(
        capacity for capacity in (1024, 2048, 4096) if num_n <= capacity
    )
    is_packed = packed is not None
    if is_packed:
        k_start, G, S = (int(x) for x in packed)
        assert out_i.dtype == torch.int32 and k % 4 == 0
        assert order in ("key", "buffer"), order
    else:
        k_start, G, S = 0, 1, 0
        assert out_i.dtype in (torch.int32, torch.int64)
    tiers = [(0, tier, tier), (tier, cap, cap)] if 0 < tier < cap else [(0, cap, cap)]
    # Stage short packed rows in shared memory with a smaller thread block.
    mid = tiers[0][2] * 7 // 8
    if (
        is_packed
        and order == "key"
        and _threads_for(tiers[0][2]) > 512
        and _threads_for(mid) == 512
        and k <= mid
        and mid % 512 == 0
    ):
        tiers = [(0, mid, mid), (mid,) + tiers[0][1:]] + tiers[1:]
    for n_min, n_max, lanes in tiers:
        stage_k = (
            lanes // 2 if (is_packed and order == "key" and k <= lanes // 2) else 0
        )
        if (
            is_packed
            and order == "key"
            and lanes // 2 < k
            and (lanes + k) * 4 <= 45 * 1024
        ):
            stage_k = k  # (the s_key + s_out staging fits the static smem)
        fn = _compile(
            lanes,
            False,
            is_packed,
            is_packed and order == "buffer",
            stage_k=stage_k,
            bn=int(bn),
            threads=_threads_for(lanes),
            tile_capacity=tile_capacity,
            int32_output=not is_packed and out_i.dtype == torch.int32,
            ragged=row_offsets is not None,
            write_values=out_v is not None,
        )
        fn(
            cand,
            count,
            tile_cnt.view(-1),
            tile_base.view(-1),
            out_i.view(-1),
            out_v.view(-1) if out_v is not None else None,
            flag,
            slot,
            row_slot,
            slot_row,
            Int32(k),
            Int32(n_min),
            Int32(n_max),
            Int32(cap),
            Int32(num_n),
            Int32(bn),
            Int32(fb_slots),
            Int32(k_start),
            Int32(G),
            Int32(S),
            output_rows,
            row_offsets,
        )


def row_kth_value(x, m, lanes, passes=4):
    """[R, n] fp32 -> [R] fp32: the m-th largest of every row (n <= lanes).
    ``passes`` < 4: a lower bound of it (the top ``8 * passes`` bits of its
    ordered representation, zeros below), one radix round per pass."""
    R, n = x.shape
    threads = _threads_for(lanes)
    assert n <= lanes and lanes % threads == 0 and x.stride(1) == 1
    out = torch.empty(R, dtype=torch.float32, device=x.device)
    d32 = torch.empty(1, dtype=torch.int32, device=x.device)
    flag = torch.empty(R, dtype=torch.int32, device=x.device)
    fn = _compile(lanes, True, passes=passes, threads=threads)
    fn(
        x,
        d32,
        d32,
        d32,
        out,
        out,
        flag,
        d32,
        d32,
        d32,
        Int32(m),
        Int32(0),
        Int32(n),
        Int32(n),
        Int32(0),
        Int32(1),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(0),
        None,
        None,
    )
    return out


@lru_cache(maxsize=None)
def _compile_fallback(
    packed: bool,
    grid: int,
    int32_output: bool = False,
    ragged: bool = False,
    write_values: bool = True,
):
    op = FallbackSelect(packed, grid)
    sym = cute.sym_int

    def i32():
        return make_fake_tensor(Int32, (sym(),), leading_dim=0, divisibility=1)

    mOutI = make_fake_tensor(
        Int32 if (packed or int32_output) else Int64,
        (sym(),),
        leading_dim=0,
        divisibility=1,
    )
    return cute.compile(
        op,
        make_fake_tensor(Float32, (sym(),), leading_dim=0, divisibility=1),
        i32(),
        i32(),
        mOutI,
        (
            make_fake_tensor(Float32, (sym(),), leading_dim=0, divisibility=1)
            if write_values
            else None
        ),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(0),
        Int32(0),
        i32() if ragged else None,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def fallback_select(
    scratch,
    slot,
    slot_row,
    out_i,
    out_v,
    k,
    fb_slots,
    packed=None,
    grid=None,
    slot_base=0,
    row_offsets=None,
):
    """The flagged rows' exact top-k from their scores in ``scratch`` [fb_slots, S]
    (rows slot_row[slot_base:slot_base + clamp(slot - slot_base, 0, fb_slots)], one
    round of the slots) into out_i / out_v (``packed=(k_start, G, S)``: int32 packed
    keys, out_v unused)."""
    S = scratch.shape[1]
    if grid is None:
        grid = (
            2 * torch.cuda.get_device_properties(scratch.device).multi_processor_count
        )
    k_start, G, SK = (int(x) for x in packed) if packed is not None else (0, 1, 0)
    fn = _compile_fallback(
        packed is not None,
        int(grid),
        packed is None and out_i.dtype == torch.int32,
        row_offsets is not None,
        out_v is not None,
    )
    fn(
        scratch.view(-1),
        slot,
        slot_row,
        out_i.view(-1),
        out_v.view(-1) if out_v is not None else None,
        Int32(k),
        Int32(S),
        Int32(fb_slots),
        Int32(k_start),
        Int32(G),
        Int32(SK),
        Int32(slot_base),
        row_offsets,
    )
