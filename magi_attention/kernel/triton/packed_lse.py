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

"""Unpack sparse query rows and merge sparse and window outputs by LSE."""
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _mul_rn(a, b):
    # an explicit (unfused) fp32 multiply: the eager merge rounds each product
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _hybrid_merge_kernel(
    out_ptr,  # [S, H, D] window out, rows < V merged in place
    lse_w_ptr,
    out_flat_ptr,
    lse_flat_ptr,
    qrow0_ptr,
    t0_ptr,
    bias_ptr,
    lse_out_ptr,  # [S, H] fp32, lse_w's strides: the merged lse, if HAS_LSE_OUT
    n_rows,  # V * H
    H,
    hpk,
    s_o_s,
    s_o_h,
    s_lw_s,
    s_lw_h,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_LSE_OUT: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = (r // H).to(tl.int64)
    h = r % H
    g = h // hpk
    j = h % hpk
    qrow0 = tl.load(qrow0_ptr + s, mask=mr, other=-1)
    t0 = tl.load(t0_ptr + s, mask=mr, other=0)
    ok = mr & (qrow0 >= 0)
    qrow = (qrow0 + g).to(tl.int64)
    t = (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    lw = tl.load(lse_w_ptr + s * s_lw_s + h * s_lw_h, mask=ok, other=0.0)
    ls = tl.load(lse_flat_ptr + qrow * s_lf_q + t * s_lf_t, mask=ok, other=0.0)
    if HAS_BIAS:
        ls = ls + tl.load(bias_ptr + h, mask=ok, other=0.0)
    # torch.logsumexp over the two: m = max (0 if +-inf), log(sum exp(x - m)) + m
    m = tl.maximum(lw, ls)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    ssum = libdevice.exp(lw - m) + libdevice.exp(ls - m)
    lse = libdevice.log(ssum) + m
    w0 = libdevice.exp(lw - lse)
    w1 = libdevice.exp(ls - lse)
    fin = (lse == lse) & (tl.abs(lse) != float("inf"))
    w0 = tl.where(fin, w0, 0.0)
    w1 = tl.where(fin, w1, 0.0)
    po = s[:, None] * s_o_s + h.to(tl.int64)[:, None] * s_o_h + d[None, :]
    ow = tl.load(out_ptr + po, mask=ok[:, None], other=0.0).to(tl.float32)
    osp = tl.load(
        out_flat_ptr + (qrow * s_of_q + t * s_of_t)[:, None] + d[None, :],
        mask=ok[:, None],
        other=0.0,
    ).to(tl.float32)
    acc = _mul_rn(tl.broadcast_to(w0[:, None], [BR, D]), ow) + _mul_rn(
        tl.broadcast_to(w1[:, None], [BR, D]), osp
    )
    tl.store(out_ptr + po, acc.to(out_ptr.dtype.element_ty), mask=ok[:, None])
    if HAS_LSE_OUT:
        tl.store(lse_out_ptr + s * s_lw_s + h * s_lw_h, lse, mask=ok)


_MERGE_BR = 16


def merge_into(
    out_w, lse_w, out_flat, lse_flat, qrow0, t0, V, hpk, bias=None, lse_out=None
):
    """out_w[:V] = _LSEMergeN([out_w, unpack(out_flat)], [lse_w, unpack(lse_flat) (+ bias)]) in place.

    ``lse_out`` (lse_w's strides): gets the merged lse on the merged rows."""
    S, H, D = out_w.shape
    assert out_w.stride(-1) == 1 and out_flat.stride(-1) == 1
    if lse_out is not None:
        assert lse_out.dtype == torch.float32 and lse_out.stride() == lse_w.stride()
    n_rows = V * H
    if n_rows == 0:
        return out_w
    _hybrid_merge_kernel[(triton.cdiv(n_rows, _MERGE_BR),)](
        out_w,
        lse_w,
        out_flat,
        lse_flat,
        qrow0,
        t0,
        bias if bias is not None else lse_flat,
        lse_out if lse_out is not None else lse_flat,
        n_rows,
        H,
        hpk,
        out_w.stride(0),
        out_w.stride(1),
        lse_w.stride(0),
        lse_w.stride(1),
        out_flat.stride(0),
        out_flat.stride(1),
        lse_flat.stride(0),
        lse_flat.stride(1),
        D=D,
        BR=_MERGE_BR,
        HAS_BIAS=bias is not None,
        HAS_LSE_OUT=lse_out is not None,
        num_warps=4,
    )
    return out_w


@triton.jit
def _packed_merge_bwd_kernel(
    dout_ptr,  # [S, H, D] grad of the merged output
    out_w_ptr,  # [S, H, D]
    lse_w_ptr,  # [S, H] fp32
    out_flat_ptr,  # [R, T, D] packed sparse output
    lse_flat_ptr,  # [R, T] fp32
    qrow0_ptr,
    t0_ptr,
    bias_ptr,
    d_out_w_ptr,  # [S, H, D]
    d_lse_w_ptr,  # [S, H] fp32
    d_out_flat_ptr,  # [R, T, D] (pre-zeroed)
    d_lse_flat_ptr,  # [R, T] fp32 (pre-zeroed)
    d_lse_rows_ptr,  # [V, H] fp32: d lse_s per row (bias grad), if HAS_BIAS
    n_rows,  # S * H
    V,
    H,
    hpk,
    s_do_s,
    s_do_h,
    s_o_s,
    s_o_h,
    s_lw_s,
    s_lw_h,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = (r // H).to(tl.int64)
    h = r % H
    g = h // hpk
    j = h % hpk
    inv = mr & (s < V)
    qrow0 = tl.load(qrow0_ptr + s, mask=inv, other=-1)
    t0 = tl.load(t0_ptr + s, mask=inv, other=0)
    ok = inv & (qrow0 >= 0)
    qrow = (qrow0 + g).to(tl.int64)
    t = (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    lw = tl.load(lse_w_ptr + s * s_lw_s + h * s_lw_h, mask=ok, other=0.0)
    ls = tl.load(lse_flat_ptr + qrow * s_lf_q + t * s_lf_t, mask=ok, other=0.0)
    if HAS_BIAS:
        ls = ls + tl.load(bias_ptr + h, mask=ok, other=0.0)
    m = tl.maximum(lw, ls)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    ssum = libdevice.exp(lw - m) + libdevice.exp(ls - m)
    lse = libdevice.log(ssum) + m
    w0 = libdevice.exp(lw - lse)
    w1 = libdevice.exp(ls - lse)
    fin = (lse == lse) & (tl.abs(lse) != float("inf"))
    w0 = tl.where(fin, w0, 0.0)
    w1 = tl.where(fin, w1, 0.0)
    po = s[:, None] * s_o_s + h.to(tl.int64)[:, None] * s_o_h + d[None, :]
    pdo = s[:, None] * s_do_s + h.to(tl.int64)[:, None] * s_do_h + d[None, :]
    pf = (qrow * s_of_q + t * s_of_t)[:, None] + d[None, :]
    dg = tl.load(dout_ptr + pdo, mask=mr[:, None], other=0.0).to(tl.float32)
    ow = tl.load(out_w_ptr + po, mask=ok[:, None], other=0.0).to(tl.float32)
    osp = tl.load(out_flat_ptr + pf, mask=ok[:, None], other=0.0).to(tl.float32)
    w0b = tl.broadcast_to(w0[:, None], [BR, D])
    w1b = tl.broadcast_to(w1[:, None], [BR, D])
    merged = (
        (_mul_rn(w0b, ow) + _mul_rn(w1b, osp))
        .to(out_w_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g_ow = _mul_rn(dg, w0b)
    g_os = _mul_rn(dg, w1b)
    g_lw = w0 * tl.sum(dg * (ow - merged), axis=1)
    g_ls = w1 * tl.sum(dg * (osp - merged), axis=1)
    # rows without a merge (tail / pad / outside the clusters): pass-through
    g_ow = tl.where(ok[:, None], g_ow, dg)
    g_lw = tl.where(ok, g_lw, 0.0)
    tl.store(d_out_w_ptr + po, g_ow.to(d_out_w_ptr.dtype.element_ty), mask=mr[:, None])
    tl.store(d_lse_w_ptr + s * s_lw_s + h * s_lw_h, g_lw, mask=mr)
    tl.store(
        d_out_flat_ptr + pf, g_os.to(d_out_flat_ptr.dtype.element_ty), mask=ok[:, None]
    )
    tl.store(d_lse_flat_ptr + qrow * s_lf_q + t * s_lf_t, g_ls, mask=ok)
    if HAS_BIAS:
        tl.store(d_lse_rows_ptr + s * H + h, g_ls, mask=ok)


_BR = 16


class _PackedLSEMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out_w, lse_w, out_flat, lse_flat, bias, qrow0, t0, V, hpk):
        out = out_w.clone()
        merge_into(
            out,
            lse_w,
            out_flat,
            lse_flat,
            qrow0,
            t0,
            V,
            hpk,
            bias.detach().float().contiguous() if bias is not None else None,
        )
        ctx.save_for_backward(out_w, lse_w, out_flat, lse_flat, bias, qrow0, t0)
        ctx.V, ctx.hpk = V, hpk
        return out

    @staticmethod
    def backward(ctx, dout):
        out_w, lse_w, out_flat, lse_flat, bias, qrow0, t0 = ctx.saved_tensors
        S, H, D = out_w.shape
        dout = dout.contiguous()

        # Backward indexes each gradient with the strides of its saved input.
        def _like(x, dtype, zero):
            t = torch.empty_strided(x.shape, x.stride(), dtype=dtype, device=x.device)
            return t.zero_() if zero else t

        d_out_w = _like(out_w, out_w.dtype, False)
        d_lse_w = _like(lse_w, torch.float32, False)
        d_out_flat = _like(out_flat, out_flat.dtype, True)
        d_lse_flat = _like(lse_flat, torch.float32, True)
        has_b = bias is not None
        b = bias.detach().float().contiguous() if has_b else lse_flat
        d_rows = (
            torch.zeros(ctx.V, H, dtype=torch.float32, device=dout.device)
            if has_b
            else lse_flat
        )
        n_rows = S * H
        _packed_merge_bwd_kernel[(triton.cdiv(n_rows, _BR),)](
            dout,
            out_w,
            lse_w,
            out_flat,
            lse_flat,
            qrow0,
            t0,
            b,
            d_out_w,
            d_lse_w,
            d_out_flat,
            d_lse_flat,
            d_rows,
            n_rows,
            ctx.V,
            H,
            ctx.hpk,
            dout.stride(0),
            dout.stride(1),
            out_w.stride(0),
            out_w.stride(1),
            lse_w.stride(0),
            lse_w.stride(1),
            out_flat.stride(0),
            out_flat.stride(1),
            lse_flat.stride(0),
            lse_flat.stride(1),
            D=D,
            BR=_BR,
            HAS_BIAS=has_b,
            num_warps=4,
        )
        d_bias = (
            d_rows.sum(0).to(bias.dtype) if has_b and ctx.needs_input_grad[4] else None
        )
        return d_out_w, d_lse_w, d_out_flat, d_lse_flat, d_bias, None, None, None, None


def packed_lse_merge(
    out_w: torch.Tensor,  # [S, H, D] window branch
    lse_w: torch.Tensor,  # [S, H] fp32
    out_flat: torch.Tensor,  # [C * G, T, D] packed IndexSparse output
    lse_flat: torch.Tensor,  # [C * G, T] fp32
    qrow0: torch.Tensor,  # [S] int32 (DSAClusterIndex.packed_token_map)
    t0: torch.Tensor,
    V: int,
    heads_per_group: int,
    bias: Optional[torch.Tensor] = None,  # [H] fp32 added to lse_flat
) -> torch.Tensor:
    """_LSEMergeN([out_w, unpack(out_flat)], [lse_w, unpack(lse_flat) (+ bias)], rows=V)."""
    _check_merge_inputs(out_w, out_flat)
    return _PackedLSEMerge.apply(
        out_w, lse_w, out_flat, lse_flat, bias, qrow0, t0, int(V), int(heads_per_group)
    )


def _check_merge_inputs(out_w: torch.Tensor, out_flat: torch.Tensor) -> None:
    if out_w.stride(-1) != 1 or out_flat.stride(-1) != 1:
        raise ValueError("packed_lse_merge needs unit-stride head_dim")
    D = out_w.shape[-1]
    if D & (D - 1):
        raise ValueError(f"packed_lse_merge: head_dim {D} must be a power of two")


def packed_lse_merged(
    out_w: torch.Tensor,
    lse_w: torch.Tensor,
    out_flat: torch.Tensor,
    lse_flat: torch.Tensor,
    qrow0: torch.Tensor,
    t0: torch.Tensor,
    V: int,
    heads_per_group: int,
    bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """packed_lse_merge's forward without autograd: new (out, fp32 lse)
    tensors (the final merge of final_out.finish_final)."""
    _check_merge_inputs(out_w, out_flat)
    out = out_w.detach().clone()
    lse_w = lse_w.detach().float().contiguous()
    lse = lse_w.clone()
    merge_into(
        out,
        lse_w,
        out_flat.detach(),
        lse_flat.detach(),
        qrow0,
        t0,
        int(V),
        int(heads_per_group),
        bias.detach().float().contiguous() if bias is not None else None,
        lse_out=lse,
    )
    return out, lse


__all__ = ["packed_lse_merge", "packed_lse_merged"]


@triton.jit
def _merge3_load(
    s,
    h,
    mr,
    H,
    hpk,
    lse_w_ptr,
    ox_ptr,
    lx_ptr,
    oy_ptr,
    ly_ptr,
    oz_ptr,
    lz_ptr,
    zslot_ptr,
    qrow0_ptr,
    t0_ptr,
    flag_ptr,
    bias_ptr,
    s_lw_s,
    s_lw_h,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    HAS_Y: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_FLAG: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    g = h // hpk
    j = h % hpk
    qrow0 = tl.load(qrow0_ptr + s, mask=mr, other=-1)
    t0 = tl.load(t0_ptr + s, mask=mr, other=0)
    ok = mr & (qrow0 >= 0)
    qrow = (qrow0 + g).to(tl.int64)
    t = (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    lw = tl.load(lse_w_ptr + s * s_lw_s + h * s_lw_h, mask=ok, other=0.0)
    pl = qrow * s_lf_q + t * s_lf_t
    pf = (qrow * s_of_q + t * s_of_t)[:, None] + d[None, :]
    lx = tl.load(lx_ptr + pl, mask=ok, other=float("-inf"))
    fx = (lx == lx) & (tl.abs(lx) != float("inf"))
    ox = tl.load(ox_ptr + pf, mask=(ok & fx)[:, None], other=0.0).to(tl.float32)
    # the row's second part: the Y call, or (zslot >= 0) row zslot of the Z call
    # over the few rows whose second part is wider than Y's lists
    inz = ok & (ok == 0)
    pz = pl
    pfz = pf
    if HAS_Z:
        zs = tl.load(zslot_ptr + qrow, mask=ok, other=-1).to(tl.int64)
        inz = ok & (zs >= 0)
        pz = zs * s_lf_q + t * s_lf_t
        pfz = (zs * s_of_q + t * s_of_t)[:, None] + d[None, :]
    if HAS_Y:
        iny = ok & (~inz)
        ly = tl.load(ly_ptr + pl, mask=iny, other=float("-inf"))
        if HAS_Z:
            ly = tl.where(inz, tl.load(lz_ptr + pz, mask=inz, other=float("-inf")), ly)
        fy = (ly == ly) & (tl.abs(ly) != float("inf"))
        oy = tl.load(oy_ptr + pf, mask=(iny & fy)[:, None], other=0.0).to(tl.float32)
        if HAS_Z:
            oz = tl.load(oz_ptr + pfz, mask=(inz & fy)[:, None], other=0.0).to(
                tl.float32
            )
            oy = tl.where(inz[:, None], oz, oy)
    else:
        ly = tl.full(lx.shape, float("-inf"), tl.float32)
        fy = lx != lx  # all False (lx finite or -inf / the masked -inf)
        fy = fy & (lx == lx)
        oy = tl.zeros(ox.shape, tl.float32)
    if HAS_FLAG:
        xo = tl.load(flag_ptr + qrow * 3 + 2, mask=ok, other=1) != 0
    else:
        xo = ok | (~ok)
    # roles: a = own (biased), b = other
    la = tl.where(xo, lx, ly)
    lb = tl.where(xo, ly, lx)
    xo2 = xo[:, None]
    oa = tl.where(xo2, ox, oy)
    ob = tl.where(xo2, oy, ox)
    fa = tl.where(xo, fx, fy)
    fb = tl.where(xo, fy, fx)
    if HAS_BIAS:
        la = la + tl.load(bias_ptr + h, mask=ok, other=0.0)
    # torch.logsumexp over the stacked three: m = amax (0 if +-inf),
    # log(sum exp(x - m)) + m, the sum reduced as ((e0 + e1) + e2)
    m = tl.maximum(tl.maximum(lw, la), lb)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    ssum = (libdevice.exp(lw - m) + libdevice.exp(la - m)) + libdevice.exp(lb - m)
    lse = libdevice.log(ssum) + m
    w0 = libdevice.exp(lw - lse)
    w1 = libdevice.exp(la - lse)
    w2 = libdevice.exp(lb - lse)
    fin = (lse == lse) & (tl.abs(lse) != float("inf"))
    w0 = tl.where(fin, w0, 0.0)
    w1 = tl.where(fin, w1, 0.0)
    w2 = tl.where(fin, w2, 0.0)
    return ok, qrow, t, pl, pf, xo, fa, fb, oa, ob, w0, w1, w2, inz, pz, pfz, lse


@triton.jit
def _merge3_fwd_kernel(
    out_ptr,  # [S, H, D] window out, rows < V merged in place
    lse_w_ptr,
    ox_ptr,
    lx_ptr,
    oy_ptr,
    ly_ptr,
    oz_ptr,
    lz_ptr,
    zslot_ptr,
    qrow0_ptr,
    t0_ptr,
    flag_ptr,
    bias_ptr,
    lse_out_ptr,  # [S, H] fp32, lse_w's strides: the merged lse, if HAS_LSE_OUT
    n_rows,  # V * H
    H,
    hpk,
    s_o_s,
    s_o_h,
    s_lw_s,
    s_lw_h,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
    HAS_Y: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_FLAG: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_LSE_OUT: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = (r // H).to(tl.int64)
    h = r % H
    (
        ok,
        qrow,
        t,
        pl,
        pf,
        xo,
        fa,
        fb,
        oa,
        ob,
        w0,
        w1,
        w2,
        inz,
        pz,
        pfz,
        lse,
    ) = _merge3_load(
        s,
        h,
        mr,
        H,
        hpk,
        lse_w_ptr,
        ox_ptr,
        lx_ptr,
        oy_ptr,
        ly_ptr,
        oz_ptr,
        lz_ptr,
        zslot_ptr,
        qrow0_ptr,
        t0_ptr,
        flag_ptr,
        bias_ptr,
        s_lw_s,
        s_lw_h,
        s_of_q,
        s_of_t,
        s_lf_q,
        s_lf_t,
        D,
        HAS_Y,
        HAS_Z,
        HAS_FLAG,
        HAS_BIAS,
    )
    d = tl.arange(0, D)
    po = s[:, None] * s_o_s + h.to(tl.int64)[:, None] * s_o_h + d[None, :]
    ow = tl.load(out_ptr + po, mask=ok[:, None], other=0.0).to(tl.float32)
    acc = (
        _mul_rn(tl.broadcast_to(w0[:, None], [BR, D]), ow)
        + _mul_rn(tl.broadcast_to(w1[:, None], [BR, D]), oa)
    ) + _mul_rn(tl.broadcast_to(w2[:, None], [BR, D]), ob)
    tl.store(out_ptr + po, acc.to(out_ptr.dtype.element_ty), mask=ok[:, None])
    if HAS_LSE_OUT:
        tl.store(lse_out_ptr + s * s_lw_s + h * s_lw_h, lse, mask=ok)


_BR = 16


def merge3_into(
    out_w,
    lse_w,
    out_x,
    lse_x,
    out_y,
    lse_y,
    qrow0,
    t0,
    V,
    hpk,
    bias=None,
    flag=None,
    out_z=None,
    lse_z=None,
    zslot=None,
    lse_out=None,
):
    """out_w[:V] = _LSEMergeN([out_w, own, other], [lse_w, lse_own (+ bias),
    lse_other]) in place; own / other = unpack(X / Y) by ``flag`` (cnt [R, 3]
    of partition_index_rows, None: X = own), rows of non-finite lse -> output 0;
    out_y None: no other call (lse -inf); out_z / lse_z / zslot: the rows with
    zslot[row] >= 0 take their second part from row zslot of Z instead of Y.
    ``lse_out`` (lse_w's strides): gets the merged lse on the merged rows."""
    S, H, D = out_w.shape
    if lse_out is not None:
        assert lse_out.dtype == torch.float32 and lse_out.stride() == lse_w.stride()
    has_y = out_y is not None
    has_z = out_z is not None
    assert has_y or not has_z
    assert out_w.stride(-1) == 1 and out_x.stride(-1) == 1
    if has_y:
        assert out_x.stride() == out_y.stride() and lse_x.stride() == lse_y.stride()
    if has_z:
        assert out_z.stride()[1:] == out_x.stride()[1:] and out_z.stride(
            0
        ) == out_x.stride(0)
        assert lse_z.stride()[1:] == lse_x.stride()[1:] and lse_z.stride(
            0
        ) == lse_x.stride(0)
    n_rows = V * H
    if n_rows == 0:
        return out_w
    _merge3_fwd_kernel[(triton.cdiv(n_rows, _BR),)](
        out_w,
        lse_w,
        out_x,
        lse_x,
        out_y if has_y else out_x,
        lse_y if has_y else lse_x,
        out_z if has_z else out_x,
        lse_z if has_z else lse_x,
        zslot if has_z else qrow0,
        qrow0,
        t0,
        flag if flag is not None else qrow0,
        bias if bias is not None else lse_x,
        lse_out if lse_out is not None else lse_x,
        n_rows,
        H,
        hpk,
        out_w.stride(0),
        out_w.stride(1),
        lse_w.stride(0),
        lse_w.stride(1),
        out_x.stride(0),
        out_x.stride(1),
        lse_x.stride(0),
        lse_x.stride(1),
        D=D,
        BR=_BR,
        HAS_Y=has_y,
        HAS_Z=has_z,
        HAS_FLAG=flag is not None,
        HAS_BIAS=bias is not None,
        HAS_LSE_OUT=lse_out is not None,
        num_warps=4,
    )
    return out_w


@triton.jit
def _merge3_bwd_kernel(
    dout_ptr,
    out_w_ptr,
    lse_w_ptr,
    ox_ptr,
    lx_ptr,
    oy_ptr,
    ly_ptr,
    oz_ptr,
    lz_ptr,
    zslot_ptr,
    qrow0_ptr,
    t0_ptr,
    flag_ptr,
    bias_ptr,
    d_out_w_ptr,
    d_lse_w_ptr,
    d_ox_ptr,
    d_lx_ptr,
    d_oy_ptr,
    d_ly_ptr,
    d_oz_ptr,
    d_lz_ptr,  # pre-zeroed, packed
    d_rows_ptr,  # [V, H] fp32 d lse_own per row (bias grad), if HAS_BIAS
    n_rows,  # S * H
    V,
    H,
    hpk,
    s_do_s,
    s_do_h,
    s_o_s,
    s_o_h,
    s_lw_s,
    s_lw_h,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
    HAS_Y: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_FLAG: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = (r // H).to(tl.int64)
    h = r % H
    inv = mr & (s < V)
    ok, qrow, t, pl, pf, xo, fa, fb, oa, ob, w0, w1, w2, inz, pz, pfz, _ = _merge3_load(
        s,
        h,
        inv,
        H,
        hpk,
        lse_w_ptr,
        ox_ptr,
        lx_ptr,
        oy_ptr,
        ly_ptr,
        oz_ptr,
        lz_ptr,
        zslot_ptr,
        qrow0_ptr,
        t0_ptr,
        flag_ptr,
        bias_ptr,
        s_lw_s,
        s_lw_h,
        s_of_q,
        s_of_t,
        s_lf_q,
        s_lf_t,
        D,
        HAS_Y,
        HAS_Z,
        HAS_FLAG,
        HAS_BIAS,
    )
    d = tl.arange(0, D)
    po = s[:, None] * s_o_s + h.to(tl.int64)[:, None] * s_o_h + d[None, :]
    pdo = s[:, None] * s_do_s + h.to(tl.int64)[:, None] * s_do_h + d[None, :]
    dg = tl.load(dout_ptr + pdo, mask=mr[:, None], other=0.0).to(tl.float32)
    ow = tl.load(out_w_ptr + po, mask=ok[:, None], other=0.0).to(tl.float32)
    w0b = tl.broadcast_to(w0[:, None], [BR, D])
    w1b = tl.broadcast_to(w1[:, None], [BR, D])
    w2b = tl.broadcast_to(w2[:, None], [BR, D])
    merged = (
        ((_mul_rn(w0b, ow) + _mul_rn(w1b, oa)) + _mul_rn(w2b, ob))
        .to(out_w_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g_ow = _mul_rn(dg, w0b)
    g_oa = _mul_rn(dg, w1b)
    g_ob = _mul_rn(dg, w2b)
    g_lw = w0 * tl.sum(dg * (ow - merged), axis=1)
    g_la = w1 * tl.sum(dg * (oa - merged), axis=1)
    g_lb = w2 * tl.sum(dg * (ob - merged), axis=1)
    g_ow = tl.where(ok[:, None], g_ow, dg)
    g_lw = tl.where(ok, g_lw, 0.0)
    tl.store(d_out_w_ptr + po, g_ow.to(d_out_w_ptr.dtype.element_ty), mask=mr[:, None])
    tl.store(d_lse_w_ptr + s * s_lw_s + h * s_lw_h, g_lw, mask=mr)
    # back to X / Y; the reference's where(isfinite(lse), o, 0): no output
    # gradient on rows without a key
    xo2 = xo[:, None]
    g_ox = tl.where(xo2, g_oa, g_ob)
    g_lx = tl.where(xo, g_la, g_lb)
    fx = tl.where(xo, fa, fb)
    tl.store(d_ox_ptr + pf, g_ox.to(d_ox_ptr.dtype.element_ty), mask=(ok & fx)[:, None])
    tl.store(d_lx_ptr + pl, g_lx, mask=ok)
    if HAS_Y:
        g_oy = tl.where(xo2, g_ob, g_oa)
        g_ly = tl.where(xo, g_lb, g_la)
        fy = tl.where(xo, fb, fa)
        iny = ok & (~inz)
        tl.store(
            d_oy_ptr + pf, g_oy.to(d_oy_ptr.dtype.element_ty), mask=(iny & fy)[:, None]
        )
        tl.store(d_ly_ptr + pl, g_ly, mask=iny)
        if HAS_Z:
            tl.store(
                d_oz_ptr + pfz,
                g_oy.to(d_oz_ptr.dtype.element_ty),
                mask=(inz & fy)[:, None],
            )
            tl.store(d_lz_ptr + pz, g_ly, mask=inz)
    if HAS_BIAS:
        tl.store(d_rows_ptr + s * H + h, g_la, mask=ok)


class _PackedLSEMerge3(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        out_w,
        lse_w,
        out_x,
        lse_x,
        out_y,
        lse_y,
        out_z,
        lse_z,
        zslot,
        bias,
        flag,
        qrow0,
        t0,
        V,
        hpk,
    ):
        out = out_w.clone()
        merge3_into(
            out,
            lse_w,
            out_x,
            lse_x,
            out_y,
            lse_y,
            qrow0,
            t0,
            V,
            hpk,
            bias.detach().float().contiguous() if bias is not None else None,
            flag,
            out_z,
            lse_z,
            zslot,
        )
        ctx.has_y = out_y is not None
        ctx.has_z = out_z is not None
        ctx.save_for_backward(
            out_w,
            lse_w,
            out_x,
            lse_x,
            out_y,
            lse_y,
            out_z,
            lse_z,
            zslot,
            bias,
            flag,
            qrow0,
            t0,
        )
        ctx.V, ctx.hpk = V, hpk
        return out

    @staticmethod
    def backward(ctx, dout):
        (
            out_w,
            lse_w,
            out_x,
            lse_x,
            out_y,
            lse_y,
            out_z,
            lse_z,
            zslot,
            bias,
            flag,
            qrow0,
            t0,
        ) = ctx.saved_tensors
        S, H, D = out_w.shape
        has_y, has_z = ctx.has_y, ctx.has_z
        dout = dout.contiguous()
        d_out_w = torch.empty_like(out_w)
        d_lse_w = torch.empty(lse_w.shape, dtype=torch.float32, device=lse_w.device)
        d_ox = torch.zeros_like(out_x)
        d_lx = torch.zeros(lse_x.shape, dtype=torch.float32, device=lse_x.device)
        d_oy = torch.zeros_like(out_y) if has_y else None
        d_ly = (
            torch.zeros(lse_y.shape, dtype=torch.float32, device=lse_y.device)
            if has_y
            else None
        )
        d_oz = torch.zeros_like(out_z) if has_z else None
        d_lz = (
            torch.zeros(lse_z.shape, dtype=torch.float32, device=lse_z.device)
            if has_z
            else None
        )
        has_b = bias is not None
        b = bias.detach().float().contiguous() if has_b else lse_x
        d_rows = (
            torch.zeros(ctx.V, H, dtype=torch.float32, device=dout.device)
            if has_b
            else lse_x
        )
        n_rows = S * H
        _merge3_bwd_kernel[(triton.cdiv(n_rows, _BR),)](
            dout,
            out_w,
            lse_w,
            out_x,
            lse_x,
            out_y if has_y else out_x,
            lse_y if has_y else lse_x,
            out_z if has_z else out_x,
            lse_z if has_z else lse_x,
            zslot if has_z else qrow0,
            qrow0,
            t0,
            flag if flag is not None else qrow0,
            b,
            d_out_w,
            d_lse_w,
            d_ox,
            d_lx,
            d_oy if has_y else d_ox,
            d_ly if has_y else d_lx,
            d_oz if has_z else d_ox,
            d_lz if has_z else d_lx,
            d_rows,
            n_rows,
            ctx.V,
            H,
            ctx.hpk,
            dout.stride(0),
            dout.stride(1),
            out_w.stride(0),
            out_w.stride(1),
            lse_w.stride(0),
            lse_w.stride(1),
            out_x.stride(0),
            out_x.stride(1),
            lse_x.stride(0),
            lse_x.stride(1),
            D=D,
            BR=_BR,
            HAS_Y=has_y,
            HAS_Z=has_z,
            HAS_FLAG=flag is not None,
            HAS_BIAS=has_b,
            num_warps=4,
        )
        d_bias = (
            d_rows.sum(0).to(bias.dtype) if has_b and ctx.needs_input_grad[9] else None
        )
        return (
            d_out_w,
            d_lse_w,
            d_ox,
            d_lx,
            d_oy,
            d_ly,
            d_oz,
            d_lz,
            None,
            d_bias,
            None,
            None,
            None,
            None,
            None,
        )


def merge_partitioned_attn(
    out_w: torch.Tensor,
    lse_w: torch.Tensor,
    out_x: torch.Tensor,
    lse_x: torch.Tensor,
    out_y: torch.Tensor | None,
    lse_y: torch.Tensor | None,
    qrow0: torch.Tensor,
    t0: torch.Tensor,
    V: int,
    heads_per_group: int,
    bias: torch.Tensor | None = None,
    flag: torch.Tensor | None = None,
    out_z: torch.Tensor | None = None,
    lse_z: torch.Tensor | None = None,
    zslot: torch.Tensor | None = None,
) -> torch.Tensor:
    """_LSEMergeN([out_w, own, other], [lse_w, lse_own (+ bias), lse_other],
    rows=V) with own / other = unpack(X / Y) by ``flag`` (see merge3_into),
    rows of non-finite lse -> output 0 (autograd; out_y None = no Y call)."""
    D = out_w.shape[-1]
    if D & (D - 1):
        raise ValueError(f"merge_partitioned_attn: head_dim {D} must be a power of two")
    # the backward writes the packed gradients with the inputs' strides into
    # zeros_like buffers: keep every packed input dense (FFA returns a row
    # slice when the q tile is padded)
    out_x, lse_x = out_x.contiguous(), lse_x.contiguous()
    if out_y is not None:
        assert lse_y is not None
        out_y, lse_y = out_y.contiguous(), lse_y.contiguous()
    if out_z is not None:
        assert lse_z is not None
        out_z, lse_z = out_z.contiguous(), lse_z.contiguous()
    return _PackedLSEMerge3.apply(
        out_w,
        lse_w,
        out_x,
        lse_x,
        out_y,
        lse_y,
        out_z,
        lse_z,
        zslot,
        bias,
        flag,
        qrow0,
        t0,
        int(V),
        int(heads_per_group),
    )


def merge_partitioned_attn_with_lse(
    out_w: torch.Tensor,
    lse_w: torch.Tensor,
    out_x: torch.Tensor,
    lse_x: torch.Tensor,
    out_y: torch.Tensor | None,
    lse_y: torch.Tensor | None,
    qrow0: torch.Tensor,
    t0: torch.Tensor,
    V: int,
    heads_per_group: int,
    bias: torch.Tensor | None = None,
    flag: torch.Tensor | None = None,
    out_z: torch.Tensor | None = None,
    lse_z: torch.Tensor | None = None,
    zslot: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """merge_partitioned_attn's forward without autograd: new (out, fp32 lse)
    tensors (the final merge of final_out.finish_final)."""
    D = out_w.shape[-1]
    if D & (D - 1):
        raise ValueError(
            f"merge_partitioned_attn_with_lse: head_dim {D} must be a power of two"
        )
    out_x, lse_x = out_x.detach().contiguous(), lse_x.detach().contiguous()
    if out_y is not None:
        assert lse_y is not None
        out_y, lse_y = out_y.detach().contiguous(), lse_y.detach().contiguous()
    if out_z is not None:
        assert lse_z is not None
        out_z, lse_z = out_z.detach().contiguous(), lse_z.detach().contiguous()
    out = out_w.detach().clone()
    lse_w = lse_w.detach().float().contiguous()
    lse = lse_w.clone()
    merge3_into(
        out,
        lse_w,
        out_x,
        lse_x,
        out_y,
        lse_y,
        qrow0,
        t0,
        int(V),
        int(heads_per_group),
        bias.detach().float().contiguous() if bias is not None else None,
        flag,
        out_z,
        lse_z,
        zslot,
        lse_out=lse,
    )
    return out, lse
