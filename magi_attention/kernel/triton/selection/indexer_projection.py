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

"""Compute clustered query and per-key features for the learned tile indexer."""
from typing import Optional

import torch
import triton
import triton.language as tl

from magi_attention.utils.arch import is_blackwell


@triton.jit
def _selected_kl_rows_kernel(
    scores,
    target,
    rows,
    dscore,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    valid = col < WIDTH
    score = tl.load(scores + offset, valid, float("-inf")).to(tl.float32)
    p = tl.load(target + offset, valid, 0.0)
    if NORMALIZE:
        p /= tl.maximum(tl.sum(p, axis=0), 1e-30)
    shifted = score - tl.max(score, axis=0)
    exp = tl.exp(shifted)
    normalizer = tl.sum(exp, axis=0)
    log_q = tl.where(valid, shifted - tl.log(normalizer), 0.0)
    row_kl = tl.sum(p * (tl.log(tl.maximum(p, 1e-30)) - log_q), axis=0)
    grad = exp / normalizer * tl.sum(p, axis=0) - p
    tl.store(rows + row, row_kl)
    tl.store(dscore + offset, grad, valid)


def selected_kl_rows(scores: torch.Tensor, target: torch.Tensor, *, consume_mass=False):
    """KL and score gradient for contiguous CUDA rows of detached targets."""
    width = scores.shape[-1]
    rows = torch.empty(scores.shape[:-1], device=scores.device, dtype=torch.float32)
    # Raw target mass is private scratch and can be overwritten after normalization.
    score_grad = target if consume_mass else torch.empty_like(target)
    block = triton.next_power_of_2(width)
    _selected_kl_rows_kernel[(rows.numel(),)](
        scores,
        target,
        rows,
        score_grad,
        width,
        block,
        NORMALIZE=consume_mass,
        num_warps=8 if block >= 2048 else 4,
    )
    return rows, score_grad


@triton.jit
def _load_w(w_ptr, h, sw_h, sw_d, sw_r, scale, rows, cols, W_FP32: tl.constexpr):
    """[rows, cols] bf16 weight of head h: the stored bf16 weight, or the fp32
    parameter times ``scale`` rounded to bf16 in-kernel (bitwise the eager
    ``(p * scale).to(bfloat16)``)."""
    w = tl.load(w_ptr + h * sw_h + rows[:, None] * sw_d + cols[None, :] * sw_r)
    if W_FP32:
        w = (w * scale).to(tl.bfloat16)
    return w


# Keep runtime row counts unspecialized across input shapes.
@triton.jit(do_not_specialize=["C", "M"])
def _tile_feature_kernel(
    q_ptr,
    valid_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    sq_c,
    sq_m,
    sq_h,
    sq_d,
    sv_c,
    sv_m,
    sw1_h,
    sw1_d,
    sw1_r,
    sw2_h,
    sw2_d,
    sw2_r,
    so_c,
    so_h,
    so_r,
    C,
    M,
    scale,
    w_scale,
    MB: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    TPB: tl.constexpr,
    W_FP32: tl.constexpr,
    GATHER: tl.constexpr = False,
    tok_ptr=None,
    qc_ptr=None,
    sqc_c=0,
    sqc_m=0,
    sqc_h=0,
    TF32_OUT: tl.constexpr = False,
):
    """GATHER: q is the sequence-layout q [sq, H, D] (sq_c unused, sq_m = its
    token stride) read through the cluster token table tok [C * M] (int64);
    the gathered tile is also written to qc [C, M, H, D] (the packed q the
    sparse kernel reads), so the index_select pass is folded in.  TF32_OUT:
    the feature is rounded to TF32 (RNE) before the store, bitwise
    fused_score_topk.tf32_round."""
    c0 = tl.program_id(0).to(tl.int64) * TPB
    h = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, MB)
    rmask = rows < M
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    # the weights once per program, TPB tiles each with the same per-tile ops
    w1 = _load_w(w1_ptr, h, sw1_h, sw1_d, sw1_r, w_scale, d, hid, W_FP32)
    w2 = _load_w(w2_ptr, h, sw2_h, sw2_d, sw2_r, w_scale, hid, r, W_FP32)
    for i in range(TPB):
        c = c0 + i
        if c < C:
            if GATHER:
                tok = tl.load(tok_ptr + c * M + rows, mask=rmask, other=0)
                q = tl.load(
                    q_ptr + tok[:, None] * sq_m + h * sq_h + d[None, :] * sq_d,
                    mask=rmask[:, None],
                    other=0.0,
                )  # [MB, D] bf16
                tl.store(
                    qc_ptr + c * sqc_c + h * sqc_h + rows[:, None] * sqc_m + d[None, :],
                    q,
                    mask=rmask[:, None],
                )
            else:
                q = tl.load(
                    q_ptr
                    + c * sq_c
                    + h * sq_h
                    + rows[:, None] * sq_m
                    + d[None, :] * sq_d,
                    mask=rmask[:, None],
                    other=0.0,
                )  # [MB, D] bf16
            # relu commutes with the bf16 rounding; the bf16 cast is where the
            # eager einsum rounds its output.
            x = tl.maximum(tl.dot(q, w1), 0.0).to(tl.bfloat16)  # [MB, HID]
            y = tl.dot(x, w2).to(tl.bfloat16).to(tl.float32) * scale  # [MB, R]
            y = tl.maximum(y, 0.0)
            v = tl.load(valid_ptr + c * sv_c + rows * sv_m, mask=rmask, other=0).to(
                tl.float32
            )
            acc = tl.sum(y * v[:, None], axis=0)  # [R]
            cnt = tl.maximum(tl.sum(v, axis=0), 1.0)
            a = acc / cnt
            if TF32_OUT:
                b = a.to(tl.int32, bitcast=True)
                lsb = (b >> 13) & 1
                rr = (b + 0xFFF + lsb) & -8192
                rr = tl.where((b & 0x7F800000) == 0x7F800000, b, rr)
                a = rr.to(tl.float32, bitcast=True)
            tl.store(
                out_ptr + c * so_c + h * so_h + r * so_r, a.to(out_ptr.dtype.element_ty)
            )


# Keep runtime row counts unspecialized across input shapes.
@triton.jit(do_not_specialize=["S"])
def _key_feature_kernel(
    k_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    amax_ptr,
    sk_s,
    sk_h,
    sk_d,
    sw1_h,
    sw1_d,
    sw1_r,
    sw2_h,
    sw2_d,
    sw2_r,
    so_s,
    so_h,
    so_r,
    S,
    w_scale,
    BS: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    NBLK: tl.constexpr,
    W_FP32: tl.constexpr,
    AMAX: tl.constexpr,
):
    s0 = tl.program_id(0).to(tl.int64) * (BS * NBLK)
    h = tl.program_id(1).to(tl.int64)
    H = tl.num_programs(1)
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    w1 = _load_w(w1_ptr, h, sw1_h, sw1_d, sw1_r, w_scale, d, hid, W_FP32)
    w2 = _load_w(w2_ptr, h, sw2_h, sw2_d, sw2_r, w_scale, hid, r, W_FP32)
    for i in range(NBLK):
        rows = s0 + i * BS + tl.arange(0, BS)
        rmask = rows < S
        k = tl.load(
            k_ptr + h * sk_h + rows[:, None] * sk_s + d[None, :] * sk_d,
            mask=rmask[:, None],
            other=0.0,
        )  # [BS, D] bf16
        x = tl.maximum(tl.dot(k, w1), 0.0).to(tl.bfloat16)
        y = tl.maximum(tl.dot(x, w2).to(tl.bfloat16).to(tl.float32), 0.0)
        tl.store(
            out_ptr + h * so_h + rows[:, None] * so_s + r[None, :] * so_r,
            y.to(out_ptr.dtype.element_ty),
            mask=rmask[:, None],
        )
        if AMAX:
            # the row's max feature (the u8 quantizer's block scales): y is
            # bf16-valued, so the max of the stored features whatever out_dtype
            tl.store(amax_ptr + rows * H + h, tl.max(y, axis=1), mask=rmask)


def _check_pow2(name: str, n: int) -> None:
    if n < 16 or n & (n - 1):
        raise ValueError(f"indexer kernels need {name} a power of two >= 16, got {n}")


_TILES_PER_PROGRAM = 16
_KEY_BLOCKS_PER_PROGRAM = 8


def plain_fp32_weight(w: torch.Tensor) -> bool:
    """A plain (non-DTensor) fp32 CUDA tensor / parameter the kernels can scale in-kernel."""
    return (
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.dtype == torch.float32
        and w.is_cuda
    )


def _weight_args(
    w: torch.Tensor, scale: float, name: str
) -> tuple[torch.Tensor, float, bool]:
    """(tensor, scale, fp32) for a weight handed to the kernels: a bf16 weight
    as is (scale already applied), or a plain contiguous fp32 parameter with
    ``scale`` applied in-kernel."""
    if w.dtype == torch.bfloat16:
        return w, 1.0, False
    if plain_fp32_weight(w):
        return w, float(scale), True
    raise ValueError(
        f"{name}: expected a bf16 weight or a plain fp32 CUDA parameter, got {type(w).__name__} {w.dtype}"
    )


@torch.no_grad
def tile_features(
    q_cluster: torch.Tensor,  # [C, M, H, D] bf16
    valid: torch.Tensor,  # [C, M] bool
    w1: torch.Tensor,  # [H, D, HID] bf16 (lr_mult applied) or fp32 parameter
    w2: torch.Tensor,  # [H, HID, R] bf16 or fp32 parameter
    scale: float,
    out_dtype: torch.dtype = torch.float32,
    w_scale: float = 1.0,
    tiles_per_program: int = _TILES_PER_PROGRAM,
    gather: Optional[tuple] = None,
    tf32_out: bool = False,
) -> torch.Tensor:
    """Mean query feature of every (tile, head) -> [C, H, R] in out_dtype.

    fp32 weights are scaled by ``w_scale`` and rounded to bf16 in the kernel
    (bitwise the eager ``(p * w_scale).to(bfloat16)``), saving the casts.

    ``gather=(q, token_idx)``: q_cluster is the [C, M, H, D] bf16 OUTPUT the
    kernel fills from the sequence-layout q [sq, H, D] through token_idx
    [C * M] int64 (the index_select folded in; same values).  ``tf32_out``:
    fp32 features rounded to TF32 in-kernel (bitwise tf32_round)."""
    C, M, H, D = q_cluster.shape
    HID, R = w1.shape[2], w2.shape[2]
    if q_cluster.dtype != torch.bfloat16:
        raise ValueError("tile_features expects bf16 q")
    if tf32_out and out_dtype != torch.float32:
        raise ValueError("tile_features: tf32_out needs fp32 output")
    if M > 128:
        raise ValueError(f"tile_features: tile of {M} rows exceeds 128")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    w1, s1, f1 = _weight_args(w1, w_scale, "tile_features w1")
    w2, s2, f2 = _weight_args(w2, w_scale, "tile_features w2")
    if f1 != f2:
        raise ValueError("tile_features: w1 and w2 must both be bf16 or both fp32")
    MB = max(16, triton.next_power_of_2(M))
    out = torch.empty(C, H, R, dtype=out_dtype, device=q_cluster.device)
    if C == 0:
        return out
    TPB = max(1, int(tiles_per_program))
    g_kw = {}
    q_in = q_cluster
    q_strides = q_cluster.stride()
    if gather is not None:
        q_seq, tok = gather
        if (
            q_seq.dtype != torch.bfloat16
            or q_seq.shape[1:] != (H, D)
            or q_seq.stride(-1) != 1
        ):
            raise ValueError(
                "tile_features gather: q must be [sq, H, D] bf16 with unit last stride"
            )
        if (
            tok.dtype != torch.int64
            or tok.numel() != C * M
            or not q_cluster.is_contiguous()
        ):
            raise ValueError(
                "tile_features gather: token_idx [C * M] int64, contiguous q_cluster output"
            )
        q_in = q_seq
        q_strides = (0, q_seq.stride(0), q_seq.stride(1), q_seq.stride(2))
        g_kw = dict(
            GATHER=True,
            tok_ptr=tok,
            qc_ptr=q_cluster,
            sqc_c=q_cluster.stride(0),
            sqc_m=q_cluster.stride(1),
            sqc_h=q_cluster.stride(2),
        )
    _tile_feature_kernel[(triton.cdiv(C, TPB), H)](
        q_in,
        valid,
        w1,
        w2,
        out,
        *q_strides,
        *valid.stride(),
        *w1.stride(),
        *w2.stride(),
        *out.stride(),
        C,
        M,
        scale,
        s1,
        MB=MB,
        D=D,
        HID=HID,
        R=R,
        TPB=TPB,
        W_FP32=f1,
        TF32_OUT=tf32_out,
        num_warps=4,
        num_stages=2,
        **g_kw,
    )
    return out


@torch.no_grad
def key_features(
    k: torch.Tensor,  # [S, H, D] bf16 (an expanded view with head stride 0 is fine)
    w1: torch.Tensor,  # [H, D, HID] bf16 (lr_mult applied) or fp32 parameter
    w2: torch.Tensor,  # [H, HID, R] bf16 or fp32 parameter
    out_dtype: torch.dtype = torch.float32,
    block: int = 64,
    w_scale: float = 1.0,
    blocks_per_program: int = _KEY_BLOCKS_PER_PROGRAM,
    row_amax: bool = False,
):
    """Key feature of every (key, head) -> [S, H, R] in out_dtype (weights as
    in tile_features); ``row_amax``: also the max feature of every (key, head)
    -> (features, amax [S, H] fp32), for the u8 quantizer's block scales."""
    S, H, D = k.shape
    HID, R = w1.shape[2], w2.shape[2]
    if k.dtype != torch.bfloat16:
        raise ValueError("key_features expects bf16 k")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    w1, s1, f1 = _weight_args(w1, w_scale, "key_features w1")
    w2, s2, f2 = _weight_args(w2, w_scale, "key_features w2")
    if f1 != f2:
        raise ValueError("key_features: w1 and w2 must both be bf16 or both fp32")
    out = torch.empty(S, H, R, dtype=out_dtype, device=k.device)
    amax = torch.empty(S, H, dtype=torch.float32, device=k.device) if row_amax else out
    if S == 0:
        return (out, amax) if row_amax else out
    NBLK = max(1, int(blocks_per_program))
    _key_feature_kernel[(triton.cdiv(S, block * NBLK), H)](
        k,
        w1,
        w2,
        out,
        amax,
        *k.stride(),
        *w1.stride(),
        *w2.stride(),
        *out.stride(),
        S,
        s1,
        BS=block,
        D=D,
        HID=HID,
        R=R,
        NBLK=NBLK,
        W_FP32=f1,
        AMAX=row_amax,
        num_warps=4,
        num_stages=2,
    )
    return (out, amax) if row_amax else out


# Keep runtime row counts unspecialized across input shapes.
@triton.jit(do_not_specialize=["S", "blocks_per_prog"])
def _key_feature_bwd_kernel(
    k_ptr,
    w1_ptr,
    w2_ptr,
    g_ptr,
    dw1_ptr,
    dw2_ptr,
    sk_s,
    sk_h,
    sk_d,
    sw1_h,
    sw1_d,
    sw1_r,
    sw2_h,
    sw2_d,
    sw2_r,
    sg_s,
    sg_g,
    sg_j,
    sg_r,
    S,
    blocks_per_prog,
    pool_layout,
    HPG: tl.constexpr,  # query heads per group: head h -> (h // HPG, h % HPG)
    WHICH: tl.constexpr,  # 0: both gradients; 1: dW1; 2: dW2
    BS: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pool = tl.program_id(2).to(tl.int64)
    if pool_layout is not None:
        rows_in_pool = tl.load(pool_layout + 4 * pool)
        blocks_per_prog = tl.load(pool_layout + 4 * pool + 1)
    else:
        rows_in_pool = S
    first = (
        tl.load(pool_layout + 4 * pool + 2).to(tl.int64)
        if pool_layout is not None
        else pool * S
    )
    k_ptr += first * sk_s
    g_ptr += first * sg_s
    g_off = (h // HPG) * sg_g + (h % HPG) * sg_j
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    w1 = tl.load(w1_ptr + h * sw1_h + d[:, None] * sw1_d + hid[None, :] * sw1_r)
    w2 = tl.load(w2_ptr + h * sw2_h + hid[:, None] * sw2_d + r[None, :] * sw2_r)
    if WHICH != 2:
        w2t = tl.trans(w2)  # [R, HID]
        dw1 = tl.zeros([D, HID], tl.float32)
    if WHICH != 1:
        dw2 = tl.zeros([HID, R], tl.float32)
    for b in range(blocks_per_prog):
        rows = (pid * blocks_per_prog + b) * BS + tl.arange(0, BS)
        rmask = rows < rows_in_pool
        k = tl.load(
            k_ptr + h * sk_h + rows[:, None] * sk_s + d[None, :] * sk_d,
            mask=rmask[:, None],
            other=0.0,
        )  # [BS, D] bf16
        x1 = tl.maximum(tl.dot(k, w1), 0.0).to(tl.bfloat16)  # [BS, HID]
        y = tl.dot(x1, w2).to(tl.bfloat16)  # [BS, R]
        g = tl.load(
            g_ptr + g_off + rows[:, None] * sg_s + r[None, :] * sg_r,
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        dy = tl.where(y > 0, g, 0.0).to(tl.bfloat16)
        if WHICH != 1:
            dw2 += tl.dot(tl.trans(x1), dy)
        if WHICH != 2:
            da1 = tl.dot(dy, w2t).to(tl.bfloat16)  # [BS, HID]
            dx1 = tl.where(x1 > 0, da1, 0.0).to(tl.bfloat16)
            dw1 += tl.dot(tl.trans(k), dx1)
    base = ((pool * tl.num_programs(0) + pid) * tl.num_programs(1) + h).to(tl.int64)
    if WHICH != 2:
        tl.store(dw1_ptr + base * (D * HID) + d[:, None] * HID + hid[None, :], dw1)
    if WHICH != 1:
        tl.store(dw2_ptr + base * (HID * R) + hid[:, None] * R + r[None, :], dw2)


# Keep runtime row counts unspecialized across input shapes.
@triton.jit(do_not_specialize=["C", "M", "tiles_per_prog"])
def _tile_feature_bwd_kernel(
    q_ptr,
    valid_ptr,
    w1_ptr,
    w2_ptr,
    g_ptr,
    dw1_ptr,
    dw2_ptr,
    sq_c,
    sq_m,
    sq_h,
    sq_d,
    sv_c,
    sv_m,
    sw1_h,
    sw1_d,
    sw1_r,
    sw2_h,
    sw2_d,
    sw2_r,
    sg_c,
    sg_h,
    sg_r,
    C,
    M,
    scale,
    tiles_per_prog,
    pool_layout,
    WHICH: tl.constexpr,  # 1: accumulate dW1; 2: dW2
    MB: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    HB: tl.constexpr,  # dW1 hidden columns per program (grid axis 2)
):
    pid = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    subtiles: tl.constexpr = HID // HB
    pool = (tl.program_id(2) // subtiles).to(tl.int64)
    if pool_layout is not None:
        row_count = tl.load(pool_layout + 4 * pool)
        tiles_per_prog = tl.load(pool_layout + 4 * pool + 1)
    else:
        row_count = C
    first = (
        tl.load(pool_layout + 4 * pool + 2).to(tl.int64)
        if pool_layout is not None
        else pool * C
    )
    q_ptr += first * sq_c
    valid_ptr += first * sv_c
    g_ptr += first * sg_c
    rows = tl.arange(0, MB)
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    w1 = tl.load(w1_ptr + h * sw1_h + d[:, None] * sw1_d + hid[None, :] * sw1_r)
    w2 = tl.load(w2_ptr + h * sw2_h + hid[:, None] * sw2_d + r[None, :] * sw2_r)
    if WHICH == 1:
        if HB == HID:
            hidb = hid
            w2t = tl.trans(w2)
        else:
            # Blackwell: four 128-column MMA results do not fit in the
            # 512-column TMEM, so each program owns HB columns of dW1 and
            # recomputes its slice of x1.
            hidb = (tl.program_id(2) % subtiles) * HB + tl.arange(0, HB)
            w1b = tl.load(
                w1_ptr + h * sw1_h + d[:, None] * sw1_d + hidb[None, :] * sw1_r
            )
            w2t = tl.load(
                w2_ptr + h * sw2_h + hidb[None, :] * sw2_d + r[:, None] * sw2_r
            )  # [R, HB]
        acc = tl.zeros([D, HB], tl.float32)
    else:
        acc = tl.zeros([HID, R], tl.float32)
    for t in range(tiles_per_prog):
        c = pid * tiles_per_prog + t
        cmask = c < row_count
        rmask = (rows < M) & cmask
        q = tl.load(
            q_ptr + c * sq_c + h * sq_h + rows[:, None] * sq_m + d[None, :] * sq_d,
            mask=rmask[:, None],
            other=0.0,
        )  # [MB, D] bf16
        x1 = tl.maximum(tl.dot(q, w1), 0.0).to(tl.bfloat16)  # [MB, HID]
        y = tl.dot(x1, w2).to(tl.bfloat16).to(tl.float32) * scale  # [MB, R]
        v = tl.load(valid_ptr + c * sv_c + rows * sv_m, mask=rmask, other=0).to(
            tl.float32
        )
        cnt = tl.maximum(tl.sum(v, axis=0), 1.0)
        ga = tl.load(
            g_ptr + c * sg_c + h * sg_h + r * sg_r, mask=cmask & (r >= 0), other=0.0
        )
        # mean backward: (dA / cnt) broadcast over the rows, times valid
        dfq = (ga / cnt)[None, :] * v[:, None]  # [MB, R] fp32
        dy = (tl.where(y > 0, dfq, 0.0) * scale).to(tl.bfloat16)
        if WHICH == 2:
            acc += tl.dot(tl.trans(x1), dy)
        else:
            if HB == HID:
                x1b = x1
            else:
                x1b = tl.maximum(tl.dot(q, w1b), 0.0).to(tl.bfloat16)  # [MB, HB]
            da1 = tl.dot(dy, w2t).to(tl.bfloat16)  # [MB, HB]
            dx1 = tl.where(x1b > 0, da1, 0.0).to(tl.bfloat16)
            acc += tl.dot(tl.trans(q), dx1)
    base = ((pool * tl.num_programs(0) + pid) * tl.num_programs(1) + h).to(tl.int64)
    if WHICH == 1:
        tl.store(dw1_ptr + base * (D * HID) + d[:, None] * HID + hidb[None, :], acc)
    else:
        tl.store(dw2_ptr + base * (HID * R) + hid[:, None] * R + r[None, :], acc)


KEY_BWD_CFG = dict(block=32, num_progs=66, num_warps=4, num_stages=2)
TILE_BWD_CFG = dict(num_progs=66, num_warps=4, num_stages=2)


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 -> fp32: the eager graph's bf16 weight-gradient rounding."""
    return x.to(torch.bfloat16).to(torch.float32)


@triton.jit(do_not_specialize=["num_partials"])
def _reduce_projection_partials(
    partial1,
    partial2,
    grad1,
    grad2,
    layout,
    width1,
    width2,
    num_partials,
    REDUCE: tl.constexpr,
    COLS: tl.constexpr,
):
    pool = tl.program_id(1)
    tile = tl.program_id(0)
    # Each weight has an independent output shape.
    first_tiles = tl.cdiv(width1, COLS)
    if tile < first_tiles:
        source, dest, width = partial1, grad1, width1
    else:
        source, dest, width = partial2, grad2, width2
        tile -= first_tiles
    active = tl.load(layout + 4 * pool + 3)
    parts = tl.arange(0, REDUCE)
    cols = tile * COLS + tl.arange(0, COLS)
    offset = (pool.to(tl.int64) * num_partials + parts)[:, None] * width + cols[None, :]
    values = tl.load(
        source + offset, (parts[:, None] < active) & (cols[None, :] < width), other=0.0
    )
    rounded = tl.sum(values, 0).to(tl.bfloat16).to(tl.float32)
    tl.store(dest + pool.to(tl.int64) * width + cols, rounded, cols < width)


def _reduce_ragged_projection_grads(first, second, layout, dtype=torch.float32):
    pools, num_partials = first.shape[:2]
    outputs = tuple(
        v.new_empty((pools, *v.shape[2:]), dtype=dtype) for v in (first, second)
    )
    width1, width2 = (v.numel() // pools for v in outputs)
    cols = 64
    grid = (triton.cdiv(width1, cols) + triton.cdiv(width2, cols), pools)
    _reduce_projection_partials[grid](
        first,
        second,
        *outputs,
        layout,
        width1,
        width2,
        num_partials,
        REDUCE=triton.next_power_of_2(num_partials),
        COLS=cols,
    )
    return outputs


def _projection_layout(lengths, starts, row_block, max_programs, device):
    blocks = [triton.cdiv(n, row_block) for n in lengths]
    spans = [triton.cdiv(n, min(n, max_programs)) for n in blocks]
    counts = [triton.cdiv(n, span) for n, span in zip(blocks, spans, strict=True)]
    # Row count, blocks per partial, first row, and active partial count.
    table = torch.tensor(
        list(zip(lengths, spans, starts, counts, strict=True)),
        dtype=torch.int32,
        pin_memory=True,
    ).to(device, non_blocking=True)
    return table, max(counts)


def packed_projection_layouts(rows, keys, key_starts, device):
    from itertools import accumulate

    pools = len(rows)
    query_layout = _projection_layout(
        rows,
        tuple(accumulate((0, *rows)))[:-1],
        1,
        triton.cdiv(TILE_BWD_CFG["num_progs"], pools),
        device,
    )
    key_layout = _projection_layout(
        keys,
        key_starts,
        KEY_BWD_CFG["block"],
        triton.cdiv(KEY_BWD_CFG["num_progs"], pools),
        device,
    )
    return query_layout, key_layout


@torch.no_grad
def key_features_backward(
    k: torch.Tensor,  # [S, H, D] bf16 (expanded view fine)
    w1: torch.Tensor,  # [H, D, HID] bf16
    w2: torch.Tensor,  # [H, HID, R] bf16
    dkf: torch.Tensor,  # [S, H, R] or [S, G, H // G, R] fp32 grad of key_features (any strides)
    block: Optional[int] = None,
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    pools: int = 1,
    pool_lengths: tuple[int, ...] | None = None,
    projection_layout=None,
    projection_dtype=torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (dW1 [H, D, HID], dW2 [H, HID, R]) fp32, bf16-rounded like the eager graph."""
    total, H, D = k.shape
    S = total // pools
    HID, R = w1.shape[2], w2.shape[2]
    if k.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16:
        raise ValueError("key_features_backward expects bf16 k and weights")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if dkf.dim() == 3:
        dkf = dkf.unsqueeze(1)  # [S, 1, H, R]
    if dkf.shape[0] != total or dkf.shape[1] * dkf.shape[2] != H or dkf.shape[3] != R:
        raise ValueError(
            f"dkf shape {tuple(dkf.shape)} does not match [S={total}, H={H}, R={R}]"
        )
    hpg = dkf.shape[2]
    if dkf.dtype != torch.bfloat16:
        dkf = dkf.float()
    cfg = KEY_BWD_CFG
    block = block or cfg["block"]
    # Each pool already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], pools)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    nblk = triton.cdiv(S, block)
    nprog = max(1, min(num_progs, nblk))
    bpp = triton.cdiv(nblk, nprog)
    nprog = triton.cdiv(nblk, bpp)
    pool_layout = None
    if projection_layout is not None:
        pool_layout, nprog = projection_layout
    elif pool_lengths is not None:
        pool_layout, nprog = _projection_layout(
            pool_lengths, range(0, pools * S, S), block, num_progs, k.device
        )
    p1 = torch.empty(pools, nprog, H, D, HID, dtype=torch.float32, device=k.device)
    p2 = torch.empty(pools, nprog, H, HID, R, dtype=torch.float32, device=k.device)
    if S == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 can reuse the key projection intermediates for both weight gradients.
    fused_weights = (
        D == HID == R == 128
        and block == 32
        and num_warps == 4
        and is_blackwell(k.device)
    )
    for which in (0,) if fused_weights else (1, 2):
        _key_feature_bwd_kernel[(nprog, H, pools)](
            k,
            w1,
            w2,
            dkf,
            p1,
            p2,
            *k.stride(),
            *w1.stride(),
            *w2.stride(),
            dkf.stride(0),
            *dkf.stride()[1:],
            S,
            bpp,
            pool_layout,
            HPG=hpg,
            WHICH=which,
            BS=block,
            D=D,
            HID=HID,
            R=R,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if pools == 1 and pool_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if pool_layout is not None:
        return _reduce_ragged_projection_grads(p1, p2, pool_layout, projection_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))


@torch.no_grad
def tile_features_backward(
    q_cluster: torch.Tensor,  # [C, M, H, D] bf16
    valid: torch.Tensor,  # [C, M] bool
    w1: torch.Tensor,  # [H, D, HID] bf16
    w2: torch.Tensor,  # [H, HID, R] bf16
    scale: float,
    dA: torch.Tensor,  # [C, H, R] fp32 gradient of tile_features
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    pools: int = 1,
    pool_lengths: tuple[int, ...] | None = None,
    projection_layout=None,
    projection_dtype=torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (dW1 [H, D, HID], dW2 [H, HID, R]) fp32, bf16-rounded like the eager graph."""
    total, M, H, D = q_cluster.shape
    C = total // pools
    HID, R = w1.shape[2], w2.shape[2]
    if q_cluster.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16:
        raise ValueError("tile_features_backward expects bf16 q and weights")
    if M > 128:
        raise ValueError(f"tile_features_backward: tile of {M} rows exceeds 128")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if dA.shape != (total, H, R):
        raise ValueError(f"dA shape {tuple(dA.shape)} != {(total, H, R)}")
    dA = dA.float()
    cfg = TILE_BWD_CFG
    # Each pool already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], pools)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    MB = max(16, triton.next_power_of_2(M))
    nprog = max(1, min(num_progs, C))
    tpp = triton.cdiv(C, nprog)
    nprog = triton.cdiv(C, tpp) if C else 1
    pool_layout = None
    if projection_layout is not None:
        pool_layout, nprog = projection_layout
    elif pool_lengths is not None:
        pool_layout, nprog = _projection_layout(
            pool_lengths, range(0, pools * C, C), 1, num_progs, q_cluster.device
        )
    p1 = torch.empty(
        pools, nprog, H, D, HID, dtype=torch.float32, device=q_cluster.device
    )
    p2 = torch.empty(
        pools, nprog, H, HID, R, dtype=torch.float32, device=q_cluster.device
    )
    if C == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 accumulates tcgen05 MMAs in 512 TMEM columns per CTA.
    tmem_limited = torch.cuda.get_device_capability(q_cluster.device)[0] == 10
    for which in (1, 2):
        hb = min(HID, 64) if which == 1 and tmem_limited else HID
        _tile_feature_bwd_kernel[(nprog, H, pools * (HID // hb))](
            q_cluster,
            valid,
            w1,
            w2,
            dA,
            p1,
            p2,
            *q_cluster.stride(),
            *valid.stride(),
            *w1.stride(),
            *w2.stride(),
            *dA.stride(),
            C,
            M,
            scale,
            tpp,
            pool_layout,
            WHICH=which,
            MB=MB,
            D=D,
            HID=HID,
            R=R,
            HB=hb,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if pools == 1 and pool_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if pool_layout is not None:
        return _reduce_ragged_projection_grads(p1, p2, pool_layout, projection_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))


DA_GATHER_CFG = dict(block=16, num_warps=1, num_stages=3, f_block=256)


@triton.jit
def _selected_da_gather_kernel(
    idx_ptr,
    g_ptr,
    kf_ptr,
    out_ptr,
    si_c,
    si_g,
    si_k,
    sg_c,
    sg_g,
    sg_k,
    skf_s,
    skf_g,
    skf_f,
    so_c,
    so_g,
    so_f,
    K,
    F: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    f = tl.program_id(2) * F + tl.arange(0, F)
    jj = tl.arange(0, BK)
    acc = tl.zeros([F], tl.float32)
    for j0 in range(0, K, BK):
        jcol = j0 + jj
        if EVEN_K:
            sel = tl.load(idx_ptr + c * si_c + g * si_g + jcol * si_k)
            gv = tl.load(g_ptr + c * sg_c + g * sg_g + jcol * sg_k)
            rows = tl.load(
                kf_ptr + sel[:, None] * skf_s + g * skf_g + f[None, :] * skf_f
            )
        else:
            jm = jcol < K
            sel = tl.load(idx_ptr + c * si_c + g * si_g + jcol * si_k, mask=jm, other=0)
            gv = tl.load(g_ptr + c * sg_c + g * sg_g + jcol * sg_k, mask=jm, other=0.0)
            rows = tl.load(
                kf_ptr + sel[:, None] * skf_s + g * skf_g + f[None, :] * skf_f,
                mask=jm[:, None],
                other=0.0,
            )
        acc += tl.sum(rows.to(tl.float32) * gv[:, None], 0)
    tl.store(out_ptr + c * so_c + g * so_g + f * so_f, acc)


def selected_da_gather_block(f: int) -> int:
    """Feature columns per program: the largest power of two <= f_block dividing f (0: unsupported)."""
    fb = min(DA_GATHER_CFG["f_block"], f)
    while fb >= 16 and (f % fb or fb & (fb - 1)):
        fb //= 2
    return fb if fb >= 16 else 0


@torch.no_grad
def selected_da_gather(
    idx: torch.Tensor,  # [C, G, K] long
    grad: torch.Tensor,  # [C, G, K] fp32
    kf: torch.Tensor,  # [S, G, f] bf16
) -> torch.Tensor:
    """-> dA [C, G, f] fp32 (see above)."""
    C, G, K = idx.shape
    f = kf.shape[2]
    fb = selected_da_gather_block(f)
    if fb == 0:
        raise ValueError(
            f"selected_da_gather: no power-of-two column block divides f={f}"
        )
    cfg = DA_GATHER_CFG
    out = torch.empty(C, G, f, dtype=torch.float32, device=idx.device)
    if C == 0:
        return out
    grad = grad.float()
    _selected_da_gather_kernel[(C, G, f // fb)](
        idx,
        grad,
        kf,
        out,
        *idx.stride(),
        *grad.stride(),
        *kf.stride(),
        *out.stride(),
        K,
        F=fb,
        BK=cfg["block"],
        EVEN_K=K % cfg["block"] == 0,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


@triton.jit(do_not_specialize=["rows", "keys", "chunk", "start", "count"])
def _scatter_score_grad(
    gradients,
    indices,
    scratch,
    rows,
    keys,
    chunk,
    start,
    count,
    TOPK: tl.constexpr,
    CLEAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pool = tl.program_id(1).to(tl.int64)
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    within = offsets < count * TOPK
    source = (pool * rows + start) * TOPK + offsets
    key = tl.load(indices + source, mask=within, other=0).to(tl.int64)
    value = 0.0
    if not CLEAR:
        value = tl.load(gradients + source, mask=within, other=0)
    target = (pool * chunk + offsets // TOPK) * keys + key
    # Every selected list contains distinct keys.
    tl.store(scratch + target, value, mask=within)


def _ragged_score_feature_gradients(
    dscores, indices, qf, kf, query_lengths, key_lengths, chunk_rows
):
    pools, rows, topk = dscores.shape
    keys, feature = kf.shape[1:]
    max_chunk = min(rows, chunk_rows)
    score_buffer = dscores.new_empty(max_chunk * keys)
    key_buffer = dscores.new_empty(keys, feature)
    dquery = dscores.new_empty(pools, rows, feature)
    dkey = dscores.new_empty(pools, keys, feature, dtype=torch.bfloat16)
    for pool, (query_count, key_count) in enumerate(
        zip(query_lengths, key_lengths, strict=True)
    ):
        chunk = min(query_count, chunk_rows)
        scratch = score_buffer[: chunk * key_count].view(1, chunk, key_count)
        scratch.zero_()
        key_grad = key_buffer[:key_count].unsqueeze(0)
        key_grad.zero_()
        for start in range(0, query_count, chunk):
            stop = min(start + chunk, query_count)
            count = stop - start
            grid = (triton.cdiv(count * topk, 512), 1)
            _scatter_score_grad[grid](
                dscores[pool],
                indices[pool],
                scratch,
                rows,
                key_count,
                chunk,
                start,
                count,
                TOPK=topk,
                CLEAR=False,
                BLOCK=512,
            )
            active = scratch[:, :count]
            torch.bmm(
                active,
                kf[pool : pool + 1, :key_count],
                out=dquery[pool : pool + 1, start:stop],
            )
            key_grad.baddbmm_(active.transpose(1, 2), qf[pool : pool + 1, start:stop])
            if stop < query_count:
                _scatter_score_grad[grid](
                    dscores[pool],
                    indices[pool],
                    scratch,
                    rows,
                    key_count,
                    chunk,
                    start,
                    count,
                    TOPK=topk,
                    CLEAR=True,
                    BLOCK=512,
                )
        # The projection backward already casts the complete key-feature
        # gradient to BF16 before applying its ReLU mask.
        dkey[pool, :key_count].copy_(key_grad[0])
    return dquery, dkey


def selected_feature_gradients(
    dscores: torch.Tensor,
    indices: torch.Tensor,
    q_features: torch.Tensor,
    k_features: torch.Tensor,
    lengths: tuple[int, ...] | None,
    key_lengths: tuple[int, ...] | None,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate query and key feature gradients independently for each pool."""
    pools, rows, topk = dscores.shape
    keys, feature = k_features.shape[1:]
    lengths = (rows,) * pools if lengths is None else lengths
    key_lengths = (keys,) * pools if key_lengths is None else key_lengths
    if any(n != rows for n in lengths) or any(n != keys for n in key_lengths):
        return _ragged_score_feature_gradients(
            dscores, indices, q_features, k_features, lengths, key_lengths, chunk_rows
        )
    chunk = min(rows, chunk_rows)
    scratch = dscores.new_zeros(pools, chunk, keys)
    dquery = dscores.new_empty(pools, rows, feature)
    dkey = dscores.new_zeros(pools, keys, feature)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        n = stop - start
        dst = scratch[:, :n]
        block = 512
        grid = (triton.cdiv(n * topk, block), pools)
        _scatter_score_grad[grid](
            dscores,
            indices,
            scratch,
            rows,
            keys,
            chunk,
            start,
            n,
            TOPK=topk,
            CLEAR=False,
            BLOCK=block,
        )
        torch.bmm(dst, k_features, out=dquery[:, start:stop])
        dkey.baddbmm_(dst.transpose(1, 2), q_features[:, start:stop])
        if stop < rows:
            _scatter_score_grad[grid](
                dscores,
                indices,
                scratch,
                rows,
                keys,
                chunk,
                start,
                n,
                TOPK=topk,
                CLEAR=True,
                BLOCK=block,
            )
    return dquery, dkey
