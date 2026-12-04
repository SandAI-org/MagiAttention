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

"""Triton kernels for LSE correction and packed attention outputs."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _safe_subtract_exp(a, b):
    val = tl.exp(a - b)
    return tl.where(val != val, 0.0, val)  # nan -> 0.0


@triton.jit
def correct_out_lse_kernel(
    input_ptr,
    input_lse_ptr,
    output_ptr,
    output_lse_ptr,
    output_stride_s,
    output_stride_nh,
    output_stride_hd,
    input_stride_s,
    input_stride_nh,
    input_stride_hd,
    output_lse_stride_s,
    output_lse_stride_nh,
    input_lse_stride_s,
    input_lse_stride_nh,
    M,
    M_BLOCK: tl.constexpr,
    N_BLOCK: tl.constexpr,
    reduce_dtype: tl.constexpr,
):
    row_block_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    curr_m_start = row_block_idx * M_BLOCK
    cols = tl.arange(0, N_BLOCK)[None, :]
    rows = tl.arange(0, M_BLOCK)[:, None]
    row_mask = curr_m_start + rows < M

    out_idx = curr_m_start * output_stride_s + head_idx * output_stride_nh
    curr_out_ptr = output_ptr + out_idx
    out_offs = rows * output_stride_s + cols * output_stride_hd

    inp_idx = curr_m_start * input_stride_s + head_idx * input_stride_nh
    curr_inp_ptr = input_ptr + inp_idx
    inp_offs = rows * input_stride_s + cols * input_stride_hd

    out_lse_idx = curr_m_start * output_lse_stride_s + head_idx * output_lse_stride_nh
    curr_out_lse_ptr = output_lse_ptr + out_lse_idx
    out_lse_offs = rows * output_lse_stride_s

    inp_lse_idx = curr_m_start * input_lse_stride_s + head_idx * input_lse_stride_nh
    curr_inp_lse_ptr = input_lse_ptr + inp_lse_idx
    inp_lse_offs = rows * input_lse_stride_s

    # load output
    out = tl.load(
        curr_out_ptr + out_offs,
        mask=row_mask,
    ).to(reduce_dtype)

    # load output lse
    out_lse = tl.load(
        curr_out_lse_ptr + out_lse_offs,
        mask=row_mask,
    ).to(reduce_dtype)

    # load input
    inp = tl.load(
        curr_inp_ptr + inp_offs,
        mask=row_mask,
    ).to(reduce_dtype)

    # load input lse
    inp_lse = tl.load(
        curr_inp_lse_ptr + inp_lse_offs,
        mask=row_mask,
    ).to(reduce_dtype)

    # correct lse
    # formula derivation:
    # reduced_lse = log(exp(lse1) + exp(lse2))
    #             = lse1 + log(1 + exp(lse2 - lse1))
    #             = max_lse + log(1 + exp(min_lse - max_lse))
    #             = max_lse + log1p(exp(min_lse - max_lse))
    min_lse = tl.minimum(inp_lse, out_lse)
    max_lse = tl.maximum(inp_lse, out_lse)
    reduced_lse = max_lse + libdevice.log1p(_safe_subtract_exp(min_lse, max_lse))

    # get reduce weights: exp(lse_i - reduced_lse)
    out_weight = _safe_subtract_exp(out_lse, reduced_lse)
    inp_weight = _safe_subtract_exp(inp_lse, reduced_lse)

    # reduce output: w1 * out + w2 * inp
    out = out_weight * out + inp_weight * inp

    # reduce output lse
    out_lse = reduced_lse

    # store reduced output
    tl.store(curr_out_ptr + out_offs, out, mask=row_mask)

    # store reduced output lse
    tl.store(curr_out_lse_ptr + out_lse_offs, out_lse, mask=row_mask)


# ---------------------------------------------------------------------------
# Packed query layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedAttnLayout:
    """Map a sequence prefix to a packed attention partial.

    Attributes:
        row_indices: Base packed row for each token in the prefix. A negative
            value leaves that token unchanged. The KV group adds to this row.
        tile_offsets: First query-head slot within the tile for each token.
        num_tokens: Number of sequence tokens covered by the mapping.
        heads_per_group: Number of query heads for each packed KV group.
    """

    row_indices: torch.Tensor
    tile_offsets: torch.Tensor
    num_tokens: int
    heads_per_group: int


@dataclass(frozen=True)
class PackedAttnPartition:
    """Additional operands for correction with two packed partials.

    Attributes:
        second: Output and LSE of the second packed partial, if present.
        first_bias_rows: One boolean flag per packed row. True applies the
            logit bias to the first partial, and false applies it to the
            second. By default the first partial receives the bias.
        replacement: Output and LSE that replace selected rows of the second
            partial.
        replacement_rows: Maps each row of the second partial to a row of
            the replacement. A negative entry selects the second partial.
    """

    second: tuple[torch.Tensor, torch.Tensor] | None
    first_bias_rows: torch.Tensor | None = None
    replacement: tuple[torch.Tensor, torch.Tensor] | None = None
    replacement_rows: torch.Tensor | None = None


_PACKED_ROW_BLOCK = 16


@triton.jit
def _correct_packed_out_lse_kernel(
    out_ptr,  # [S, H, D] sequence-layout output
    lse_ptr,
    out_flat_ptr,
    lse_flat_ptr,
    qrow0_ptr,
    t0_ptr,
    bias_ptr,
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
    UPDATE_LSE: tl.constexpr,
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
    lw = tl.load(lse_ptr + s * s_lw_s + h * s_lw_h, mask=ok, other=0.0)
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
    acc = libdevice.mul_rn(
        tl.broadcast_to(w0[:, None], [BR, D]), ow
    ) + libdevice.mul_rn(tl.broadcast_to(w1[:, None], [BR, D]), osp)
    tl.store(out_ptr + po, acc.to(out_ptr.dtype.element_ty), mask=ok[:, None])
    if UPDATE_LSE:
        tl.store(lse_ptr + s * s_lw_s + h * s_lw_h, lse, mask=ok)


def correct_packed_out_lse_(
    out: torch.Tensor,
    lse: torch.Tensor,
    packed_out: torch.Tensor,
    packed_lse: torch.Tensor,
    layout: PackedAttnLayout,
    logit_bias: torch.Tensor | None = None,
    *,
    update_lse: bool = True,
) -> None:
    """Merge packed rows into the sequence prefix without materializing a gather."""
    _, heads, head_dim = out.shape
    if out.stride(-1) != 1 or packed_out.stride(-1) != 1:
        raise ValueError("Packed attention correction requires unit-stride head_dim")
    if head_dim & (head_dim - 1):
        raise ValueError("Packed attention correction requires a power-of-two head_dim")
    n_rows = layout.num_tokens * heads
    if n_rows == 0:
        return

    _correct_packed_out_lse_kernel[(triton.cdiv(n_rows, _PACKED_ROW_BLOCK),)](
        out,
        lse,
        packed_out,
        packed_lse,
        layout.row_indices,
        layout.tile_offsets,
        logit_bias if logit_bias is not None else packed_lse,
        n_rows,
        heads,
        layout.heads_per_group,
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        packed_out.stride(0),
        packed_out.stride(1),
        packed_lse.stride(0),
        packed_lse.stride(1),
        D=head_dim,
        BR=_PACKED_ROW_BLOCK,
        HAS_BIAS=logit_bias is not None,
        UPDATE_LSE=update_lse,
        num_warps=4,
    )


@triton.jit
def load_partitioned_attn(
    s,
    h,
    mr,
    bias_row_stride,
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
    first_bias_rows_ptr,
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
    HAS_BIAS_ROWS: tl.constexpr,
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
    # A nonnegative replacement row takes the place of the second partial.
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
        fy = tl.full(lx.shape, False, tl.int1)
        oy = tl.zeros(ox.shape, tl.float32)
    if HAS_BIAS_ROWS:
        xo = (
            tl.load(first_bias_rows_ptr + qrow * bias_row_stride, mask=ok, other=1) != 0
        )
    else:
        xo = tl.full(ok.shape, True, tl.int1)
    # Keep the biased partial before the unbiased partial in the reduction.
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
def _correct_partitioned_out_lse_kernel(
    out_ptr,  # [S, H, D], prefix updated in place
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
    first_bias_rows_ptr,
    bias_ptr,
    n_rows,  # V * H
    H,
    hpk,
    bias_row_stride,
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
    HAS_BIAS_ROWS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    UPDATE_LSE: tl.constexpr,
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
    ) = load_partitioned_attn(
        s,
        h,
        mr,
        bias_row_stride,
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
        first_bias_rows_ptr,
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
        HAS_BIAS_ROWS,
        HAS_BIAS,
    )
    d = tl.arange(0, D)
    po = s[:, None] * s_o_s + h.to(tl.int64)[:, None] * s_o_h + d[None, :]
    ow = tl.load(out_ptr + po, mask=ok[:, None], other=0.0).to(tl.float32)
    acc = (
        libdevice.mul_rn(tl.broadcast_to(w0[:, None], [BR, D]), ow)
        + libdevice.mul_rn(tl.broadcast_to(w1[:, None], [BR, D]), oa)
    ) + libdevice.mul_rn(tl.broadcast_to(w2[:, None], [BR, D]), ob)
    tl.store(out_ptr + po, acc.to(out_ptr.dtype.element_ty), mask=ok[:, None])
    if UPDATE_LSE:
        tl.store(lse_w_ptr + s * s_lw_s + h * s_lw_h, lse, mask=ok)


def correct_partitioned_out_lse_(
    out: torch.Tensor,
    lse: torch.Tensor,
    packed_out: torch.Tensor,
    packed_lse: torch.Tensor,
    layout: PackedAttnLayout,
    partition: PackedAttnPartition,
    logit_bias: torch.Tensor | None = None,
    *,
    update_lse: bool = True,
) -> None:
    """Merge a sequence partial and two packed partials in one launch."""
    _, heads, head_dim = out.shape
    if out.stride(-1) != 1 or head_dim & (head_dim - 1):
        raise ValueError(
            "Partitioned attention correction needs contiguous power-of-two heads"
        )
    has_second = partition.second is not None
    has_replacement = partition.replacement is not None
    if has_replacement != (partition.replacement_rows is not None) or (
        has_replacement and not has_second
    ):
        raise ValueError(
            "Replacement rows need a second partial and a replacement partial"
        )
    n_rows = layout.num_tokens * heads
    if n_rows == 0:
        return

    packed_out, packed_lse = packed_out.contiguous(), packed_lse.contiguous()
    second_out, second_lse = (
        (packed_out, packed_lse)
        if partition.second is None
        else (partition.second[0].contiguous(), partition.second[1].contiguous())
    )
    replacement_out, replacement_lse = (
        (packed_out, packed_lse)
        if partition.replacement is None
        else (
            partition.replacement[0].contiguous(),
            partition.replacement[1].contiguous(),
        )
    )
    if any(
        t.stride() != base.stride()
        for t, base in (
            (second_out, packed_out),
            (second_lse, packed_lse),
            (replacement_out, packed_out),
            (replacement_lse, packed_lse),
        )
    ):
        raise ValueError("Packed partials must have the same tile layout")

    first_bias_rows = partition.first_bias_rows
    _correct_partitioned_out_lse_kernel[(triton.cdiv(n_rows, _PACKED_ROW_BLOCK),)](
        out,
        lse,
        packed_out,
        packed_lse,
        second_out,
        second_lse,
        replacement_out,
        replacement_lse,
        partition.replacement_rows,
        layout.row_indices,
        layout.tile_offsets,
        first_bias_rows,
        logit_bias,
        n_rows,
        heads,
        layout.heads_per_group,
        first_bias_rows.stride(0) if first_bias_rows is not None else 0,
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        packed_out.stride(0),
        packed_out.stride(1),
        packed_lse.stride(0),
        packed_lse.stride(1),
        D=head_dim,
        BR=_PACKED_ROW_BLOCK,
        HAS_Y=has_second,
        HAS_Z=has_replacement,
        HAS_BIAS_ROWS=first_bias_rows is not None,
        HAS_BIAS=logit_bias is not None,
        UPDATE_LSE=update_lse,
        num_warps=4,
    )


@triton.jit
def _packed_logit_bias_grad_kernel(
    out_ptr,
    lse_ptr,
    dout_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    row_indices_ptr,
    tile_offsets_ptr,
    bias_ptr,
    biased_rows_ptr,
    partial_row_map_ptr,
    grad_ptr,
    num_tokens,
    heads_per_group,
    out_strides,
    lse_strides,
    dout_strides,
    partial_out_strides,
    partial_lse_strides,
    BLOCK_TOKENS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_BIASED_ROWS: tl.constexpr,
    HAS_PARTIAL_ROW_MAP: tl.constexpr,
):
    block, head = tl.program_id(0), tl.program_id(1)
    token = (block * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)).to(tl.int64)
    valid = token < num_tokens
    row = tl.load(row_indices_ptr + token, mask=valid, other=-1)
    valid = valid & (row >= 0)
    row = row + head // heads_per_group
    if HAS_PARTIAL_ROW_MAP:
        row = tl.load(partial_row_map_ptr + row, mask=valid, other=-1)
        valid = valid & (row >= 0)
    if HAS_BIASED_ROWS:
        valid = valid & tl.load(biased_rows_ptr + row, mask=valid, other=False)
    row = row.to(tl.int64)
    tile = tl.load(tile_offsets_ptr + token, mask=valid, other=0)
    tile = tile + head % heads_per_group

    partial_lse = tl.load(
        partial_lse_ptr + row * partial_lse_strides[0] + tile * partial_lse_strides[1],
        mask=valid,
        other=-float("inf"),
    )
    lse = tl.load(
        lse_ptr + token * lse_strides[0] + head * lse_strides[1],
        mask=valid,
        other=-float("inf"),
    )
    valid = valid & (tl.abs(partial_lse) < float("inf")) & (tl.abs(lse) < float("inf"))
    weight = libdevice.exp(partial_lse + tl.load(bias_ptr + head) - lse)
    dim = tl.arange(0, HEAD_DIM)
    partial_out = tl.load(
        partial_out_ptr
        + (row * partial_out_strides[0] + tile * partial_out_strides[1])[:, None]
        + dim[None, :] * partial_out_strides[2],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.load(
        out_ptr
        + (token * out_strides[0] + head * out_strides[1])[:, None]
        + dim[None, :] * out_strides[2],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    dout = tl.load(
        dout_ptr
        + (token * dout_strides[0] + head * dout_strides[1])[:, None]
        + dim[None, :] * dout_strides[2],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    grad = tl.where(valid, weight * tl.sum(dout * (partial_out - out), axis=1), 0.0)
    tl.store(grad_ptr + block * tl.num_programs(1) + head, tl.sum(grad, axis=0))


def packed_logit_bias_grad(
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    packed_out: torch.Tensor,
    packed_lse: torch.Tensor,
    layout: PackedAttnLayout,
    logit_bias: torch.Tensor,
    *,
    biased_rows: torch.Tensor | None = None,
    partial_row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce the gradient of a per-head logit offset for one packed partial.

    The output is the mass of this partial in the merged softmax times the
    dot product of its output difference with the output gradient, summed
    over queries. If provided, the row map maps layout rows to partial rows
    (-1 for missing rows), and the bias mask is indexed in partial row order.
    """
    if layout.num_tokens == 0:
        return torch.zeros_like(logit_bias)

    _, heads, head_dim = out.shape
    block_tokens = 16
    blocks = triton.cdiv(layout.num_tokens, block_tokens)
    partial_grads = out.new_empty(blocks, heads, dtype=torch.float32)
    _packed_logit_bias_grad_kernel[(blocks, heads)](
        out,
        lse,
        dout,
        packed_out,
        packed_lse,
        layout.row_indices,
        layout.tile_offsets,
        logit_bias,
        biased_rows,
        partial_row_map,
        partial_grads,
        layout.num_tokens,
        layout.heads_per_group,
        out.stride(),
        lse.stride(),
        dout.stride(),
        packed_out.stride(),
        packed_lse.stride(),
        BLOCK_TOKENS=block_tokens,
        HEAD_DIM=head_dim,
        HAS_BIASED_ROWS=biased_rows is not None,
        HAS_PARTIAL_ROW_MAP=partial_row_map is not None,
    )

    return partial_grads.sum(dim=0).to(logit_bias.dtype)


@triton.jit
def _pack_output_gradients_kernel(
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
    """Scatter final output, LSE and output gradients into packed tiles.

    Each input query uses the same row and tile mapping as packed attention
    correction. Unmapped tile entries get zero output and gradient and
    positive-infinity LSE.
    """
    R, T = shape
    H, D = out.shape[1], out.shape[2]
    if D & (D - 1):
        raise ValueError(f"pack_output_gradients: head_dim {D} must be a power of two")
    out_p = out.new_zeros(R, T, D)
    dout_p = dout.new_zeros(R, T, D)
    lse_p = lse.new_full((R, T), float("inf"))
    n_rows = out.shape[0] * H
    if n_rows:
        _pack_output_gradients_kernel[(triton.cdiv(n_rows, _PACKED_ROW_BLOCK),)](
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
            BR=_PACKED_ROW_BLOCK,
            num_warps=4,
        )
    return out_p, lse_p, dout_p
