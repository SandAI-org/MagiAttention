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

"""Scatter packed output rows, merge normalized branches, and propagate LSE gradients."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _safe_sub(a, b):
    sub = a - b
    both = (a == b) & (a == float("-inf"))
    return tl.where(both, float("-inf"), sub)


@triton.jit
def _merge_weights(lse_v, lse_t):
    mn = tl.minimum(lse_v, lse_t)
    mx = tl.maximum(lse_v, lse_t)
    x = _safe_sub(mn, mx)
    # F.softplus(x) (beta 1, threshold 20); x <= 0 here
    # libdevice (accurate) exp / log1p as Inductor emits for the compiled merge
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    lse_new = mx + sp
    w_v = libdevice.exp(_safe_sub(lse_v, lse_new))
    w_t = libdevice.exp(_safe_sub(lse_t, lse_new))
    return w_v, w_t


@triton.jit
def _merge_fwd_kernel(
    out_flat_ptr,
    lse_flat_ptr,
    out_t_ptr,
    lse_t_ptr,
    qrow0_ptr,
    t0_ptr,
    out_ptr,
    n_rows,
    H,
    hpk,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = r // H
    h = r % H
    g = h // hpk
    j = h % hpk
    qrow0 = tl.load(qrow0_ptr + s, mask=mr, other=-1)
    t0 = tl.load(t0_ptr + s, mask=mr, other=0)
    video = (qrow0 >= 0) & mr
    qrow = (qrow0 + g).to(tl.int64)
    t = (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    lse_v = tl.load(
        lse_flat_ptr + qrow * s_lf_q + t * s_lf_t, mask=video, other=float("-inf")
    )
    lse_t = tl.load(lse_t_ptr + r, mask=mr, other=float("-inf"))
    w_v, w_t = _merge_weights(lse_v, lse_t)
    ov = tl.load(
        out_flat_ptr + (qrow * s_of_q + t * s_of_t)[:, None] + d[None, :],
        mask=video[:, None],
        other=0.0,
    ).to(tl.float32)
    rD = r.to(tl.int64)[:, None] * D + d[None, :]
    # rows without dense keys (lse_t == -inf) have w_t == 0 exactly: their
    # out_t rows are never read (the tail-dense forward leaves them
    # unwritten, tail_dense.zero_gaps); 0 in their place is what the zero
    # fill gave, so the fma below is bitwise the same.
    has_t = mr & (lse_t != float("-inf"))
    ot = tl.load(out_t_ptr + rD, mask=has_t[:, None], other=0.0).to(tl.float32)
    # explicit fma: the contraction LLVM applies to Inductor's `w_v*ov + w_t*ot`
    # (bitwise the compiled merge)
    o = tl.fma(w_v[:, None], ov, w_t[:, None] * ot)
    tl.store(out_ptr + rD, o.to(out_ptr.dtype.element_ty), mask=mr[:, None])


@triton.jit
def _merge_bwd_kernel(
    d_out_ptr,
    out_ptr,
    out_flat_ptr,
    lse_flat_ptr,
    out_t_ptr,
    lse_t_ptr,
    qrow0_ptr,
    t0_ptr,
    d_out_flat_ptr,
    d_lse_flat_ptr,
    d_out_t_ptr,
    d_lse_t_ptr,
    n_rows,
    H,
    hpk,
    s_of_q,
    s_of_t,
    s_lf_q,
    s_lf_t,
    s_dof_q,
    s_dof_t,
    s_dlf_q,
    s_dlf_t,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    s = r // H
    h = r % H
    g = h // hpk
    j = h % hpk
    qrow0 = tl.load(qrow0_ptr + s, mask=mr, other=-1)
    t0 = tl.load(t0_ptr + s, mask=mr, other=0)
    video = (qrow0 >= 0) & mr
    qrow = (qrow0 + g).to(tl.int64)
    t = (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    lse_v = tl.load(
        lse_flat_ptr + qrow * s_lf_q + t * s_lf_t, mask=video, other=float("-inf")
    )
    lse_t = tl.load(lse_t_ptr + r, mask=mr, other=float("-inf"))
    w_v, w_t = _merge_weights(lse_v, lse_t)
    rD = r.to(tl.int64)[:, None] * D + d[None, :]
    do = tl.load(d_out_ptr + rD, mask=mr[:, None], other=0.0).to(tl.float32)
    o = tl.load(out_ptr + rD, mask=mr[:, None], other=0.0).to(tl.float32)
    # see _merge_fwd_kernel: out_t rows with lse_t == -inf are unread (w_t == 0)
    has_t = mr & (lse_t != float("-inf"))
    ot = tl.load(out_t_ptr + rD, mask=has_t[:, None], other=0.0).to(tl.float32)
    tl.store(
        d_out_t_ptr + rD,
        (do * w_t[:, None]).to(d_out_t_ptr.dtype.element_ty),
        mask=mr[:, None],
    )
    tl.store(d_lse_t_ptr + r, w_t * tl.sum(do * (ot - o), axis=1), mask=mr)
    pv = (qrow * s_of_q + t * s_of_t)[:, None] + d[None, :]
    ov = tl.load(out_flat_ptr + pv, mask=video[:, None], other=0.0).to(tl.float32)
    tl.store(
        d_out_flat_ptr + (qrow * s_dof_q + t * s_dof_t)[:, None] + d[None, :],
        (do * w_v[:, None]).to(d_out_flat_ptr.dtype.element_ty),
        mask=video[:, None],
    )
    tl.store(
        d_lse_flat_ptr + qrow * s_dlf_q + t * s_dlf_t,
        w_v * tl.sum(do * (ov - o), axis=1),
        mask=video,
    )


_MERGE_BR = 32  # rows per program of the backward merge
_MERGE_FWD_BR = 16


class FusedUnpackLSEMerge(torch.autograd.Function):
    """out = LSE-merge(unpack(out_flat, lse_flat), (out_t, lse_t)) in one kernel.

    out_flat [q_rows, QTp, D] (any row / tile stride, unit D stride),
    lse_flat [q_rows, QTp] fp32, out_t [sq, H, D], lse_t [sq, H] fp32,
    qrow0 / t0 [sq] int32 (DSAClusterIndex.packed_token_map).
    Rows of out_t whose lse_t is -inf are never read (forward or backward),
    so the tail-dense forward may leave them unwritten.
    """

    @staticmethod
    def forward(ctx, out_flat, lse_flat, out_t, lse_t, qrow0, t0, hpk):
        assert out_flat.stride(-1) == 1
        out_t = out_t.contiguous()
        lse_t = lse_t.contiguous()
        sq, H, D = out_t.shape
        out = torch.empty_like(out_t)
        n_rows = sq * H
        grid = (triton.cdiv(n_rows, _MERGE_FWD_BR),)
        _merge_fwd_kernel[grid](
            out_flat,
            lse_flat,
            out_t,
            lse_t,
            qrow0,
            t0,
            out,
            n_rows,
            H,
            hpk,
            out_flat.stride(0),
            out_flat.stride(1),
            lse_flat.stride(0),
            lse_flat.stride(1),
            D=D,
            BR=_MERGE_FWD_BR,
            num_warps=4,
        )
        ctx.save_for_backward(out_flat, lse_flat, out_t, lse_t, qrow0, t0, out)
        ctx.hpk = hpk
        return out

    @staticmethod
    def backward(ctx, d_out):
        out_flat, lse_flat, out_t, lse_t, qrow0, t0, out = ctx.saved_tensors
        d_out = d_out.contiguous()
        sq, H, D = out_t.shape
        d_out_flat = torch.zeros_like(out_flat)
        d_lse_flat = torch.zeros_like(lse_flat)
        d_out_t = torch.empty_like(out_t)
        d_lse_t = torch.empty_like(lse_t)
        n_rows = sq * H
        grid = (triton.cdiv(n_rows, _MERGE_BR),)
        _merge_bwd_kernel[grid](
            d_out,
            out,
            out_flat,
            lse_flat,
            out_t,
            lse_t,
            qrow0,
            t0,
            d_out_flat,
            d_lse_flat,
            d_out_t,
            d_lse_t,
            n_rows,
            H,
            ctx.hpk,
            out_flat.stride(0),
            out_flat.stride(1),
            lse_flat.stride(0),
            lse_flat.stride(1),
            d_out_flat.stride(0),
            d_out_flat.stride(1),
            d_lse_flat.stride(0),
            d_lse_flat.stride(1),
            D=D,
            BR=_MERGE_BR,
            num_warps=4,
        )
        return d_out_flat, d_lse_flat, d_out_t, d_lse_t, None, None, None


# ---------------------------------------------------------------------------
# lse-gradient folding for a FlashAttention backward that takes no dlse
# ---------------------------------------------------------------------------


@triton.jit
def _fold_lse_grad_kernel(
    out_ptr,
    dout_ptr,
    dlse_ptr,
    res_ptr,
    n_rows,
    D: tl.constexpr,
    DP: tl.constexpr,
    BR: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r < n_rows
    d = tl.arange(0, DP)
    m = mr[:, None] & (d < D)[None, :]
    off = r.to(tl.int64)[:, None] * D + d[None, :]
    do = tl.load(dout_ptr + off, mask=m, other=0.0).to(tl.float32)
    o = tl.load(out_ptr + off, mask=m, other=0.0).to(tl.float32)
    g = tl.load(dlse_ptr + r, mask=mr, other=0.0).to(tl.float32)
    denom = tl.sum(do * do, axis=1)
    corr = tl.where(denom > 0, g / tl.maximum(denom, 1.1754943508222875e-38), 0.0)
    tl.store(
        res_ptr + off,
        (o - corr[:, None] * do).to(res_ptr.dtype.element_ty),
        mask=m,
    )


def fold_lse_grad(
    out: torch.Tensor, dout: torch.Tensor, dlse: torch.Tensor | None
) -> torch.Tensor:
    """flex_flash_attn._out_for_bwd_with_lse_grad in one pass: an `out` whose
    rowsum(dout * out) is delta - dlse, so a backward that only forms
    delta = rowsum(dout * out) also applies the lse gradient.
    out / dout [..., D] contiguous, dlse [...] (None = out)."""
    if dlse is None:
        return out
    D = out.shape[-1]
    out = out.contiguous()
    dout = dout.contiguous()
    dlse = dlse.contiguous()
    res = torch.empty_like(out)
    n_rows = out.numel() // D
    BR = 32
    _fold_lse_grad_kernel[(triton.cdiv(n_rows, BR),)](
        out,
        dout,
        dlse,
        res,
        n_rows,
        D=D,
        DP=triton.next_power_of_2(D),
        BR=BR,
        num_warps=4,
    )
    return res


_BR = 16


@triton.jit
def _pack_final_kernel(
    out_ptr,  # [V, H, D] final out
    lse_ptr,  # [V, H] fp32 final lse
    dout_ptr,  # [V, H, D]
    qrow0_ptr,
    t0_ptr,
    out_p_ptr,  # [R, T, D] contiguous (pre-zeroed)
    lse_p_ptr,  # [R, T] contiguous fp32 (pre-filled +inf)
    dout_p_ptr,  # [R, T, D] contiguous (pre-zeroed)
    n_rows,  # V * H
    H,
    hpk,
    T,
    s_o_s,
    s_o_h,
    s_l_s,
    s_l_h,
    s_do_s,
    s_do_h,
    D: tl.constexpr,
    BR: tl.constexpr,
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
    p = (qrow0 + g).to(tl.int64) * T + (t0 + j).to(tl.int64)
    d = tl.arange(0, D)
    hh = h.to(tl.int64)[:, None]
    o = tl.load(
        out_ptr + s[:, None] * s_o_s + hh * s_o_h + d[None, :], mask=ok[:, None]
    )
    do = tl.load(
        dout_ptr + s[:, None] * s_do_s + hh * s_do_h + d[None, :], mask=ok[:, None]
    )
    lse = tl.load(lse_ptr + s * s_l_s + h * s_l_h, mask=ok)
    tl.store(out_p_ptr + p[:, None] * D + d[None, :], o, mask=ok[:, None])
    tl.store(dout_p_ptr + p[:, None] * D + d[None, :], do, mask=ok[:, None])
    tl.store(lse_p_ptr + p, lse, mask=ok)


def pack_output_gradients(
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    row_indices: torch.Tensor,
    tile_offsets: torch.Tensor,
    heads_per_group: int,
    shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter final output, LSE and output gradients into packed tiles."""
    R, T = shape
    H, D = out.shape[1], out.shape[2]
    if D & (D - 1):
        raise ValueError(f"pack_final: head_dim {D} must be a power of two")
    out_p = out.new_zeros(R, T, D)
    dout_p = dout.new_zeros(R, T, D)
    lse_p = lse.new_full((R, T), float("inf"))
    n_rows = out.shape[0] * H
    if n_rows:
        _pack_final_kernel[(triton.cdiv(n_rows, _BR),)](
            out,
            lse,
            dout,
            row_indices,
            tile_offsets,
            out_p,
            lse_p,
            dout_p,
            n_rows,
            H,
            heads_per_group,
            T,
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            lse.stride(1),
            dout.stride(0),
            dout.stride(1),
            D=D,
            BR=_BR,
            num_warps=4,
        )
    return out_p, lse_p, dout_p
