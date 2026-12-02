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

        # The kernel indexes every grad with its input's strides, so each grad
        # gets exactly those strides.  The FFA backend returns row-sliced views
        # (out[:, :64] of a 128-row tile when q_tile <= 64, e.g. MHA + M 32):
        # empty_like / zeros_like / torch.empty would make them contiguous ->
        # out-of-bounds writes (illegal memory access, MoE S1 smoke).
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
