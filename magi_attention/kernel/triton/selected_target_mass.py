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

"""Compute selected-key attention mass for the indexer KL target."""
import functools

import torch
import triton
import triton.language as tl

from magi_attention.utils.arch import is_blackwell


@functools.cache
def _load_sm100_kernel():
    """Load the CuTe-DSL kernel on supported devices."""
    if not is_blackwell():
        return None
    from magi_attention.kernel.cutedsl import selected_target_mass_sm100

    return selected_target_mass_sm100


@triton.jit
def _selected_target_kernel(
    q_ptr,
    k_ptr,
    idx_ptr,
    valid_ptr,
    out_ptr,
    sq_c,
    sq_m,
    sq_h,
    sq_d,
    sk_s,
    sk_h,
    sk_d,
    si_c,
    si_g,
    si_k,
    sv_c,
    sv_m,
    so_c,
    so_g,
    so_k,
    M,
    K,
    scale,
    HPG: tl.constexpr,  # query heads per group
    HK: tl.constexpr,  # key heads per group: 1 (shared) or HPG (per head)
    HB: tl.constexpr,  # query heads per row block = HPG // HK
    HBP: tl.constexpr,  # HB padded to a power of two
    MB: tl.constexpr,  # M padded to a power of two (>= 16)
    D: tl.constexpr,
    BK: tl.constexpr,
    ROUND: tl.constexpr,  # round logits to the input dtype (bf16 / fp16 inputs)
    EVEN_K: tl.constexpr,  # K % BK == 0: unmasked list / key loads and stores
    FAST: tl.constexpr,  # pass 2 transposed (k . q^T) with fused scale-and-shift:
    # ~10% faster, the column sums differ from the reference order at fp32
    # rounding (~1e-7 relative); False keeps the reference op order bitwise.
):
    c = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    RB: tl.constexpr = HBP * MB
    rows = tl.arange(0, RB)
    hl = rows // MB  # head within the block
    mm = rows % MB  # query within the tile
    rmask = (hl < HB) & (mm < M)
    dcol = tl.arange(0, D)
    jj = tl.arange(0, BK)
    vrow = tl.load(valid_ptr + c * sv_c + mm * sv_m, mask=rmask, other=0)
    vf = vrow.to(tl.float32)
    idx_base = idx_ptr + c * si_c + g * si_g
    for hb in tl.static_range(HK):
        kh = g * HK + hb
        qh = g * HPG + hb * HB + hl
        q_blk = tl.load(
            q_ptr
            + c * sq_c
            + mm[:, None] * sq_m
            + qh[:, None] * sq_h
            + dcol[None, :] * sq_d,
            mask=rmask[:, None],
            other=0,
        )  # [RB, D]
        if FAST:
            qT = tl.trans(q_blk)  # [D, RB], once per tile
        # pass 1: row max / row sum (online)
        m_i = tl.full([RB], float("-inf"), tl.float32)
        l_i = tl.zeros([RB], tl.float32)
        for j0 in range(0, K, BK):
            jcol = j0 + jj
            jmask = jcol < K
            if EVEN_K:
                sel = tl.load(idx_base + jcol * si_k)
                k_blk = tl.load(
                    k_ptr + sel[:, None] * sk_s + kh * sk_h + dcol[None, :] * sk_d
                )  # [BK, D]
            else:
                sel = tl.load(idx_base + jcol * si_k, mask=jmask, other=0)
                k_blk = tl.load(
                    k_ptr + sel[:, None] * sk_s + kh * sk_h + dcol[None, :] * sk_d,
                    mask=jmask[:, None],
                    other=0,
                )  # [BK, D]
            if ROUND:
                s = tl.dot(q_blk, tl.trans(k_blk)).to(q_blk.dtype).to(tl.float32)
            else:
                s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
            # the where also pins the op order (mul, then sub below: no FMA)
            s = tl.where(jmask[None, :], s * scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(p, 1)
            m_i = m_new
        w = tl.where(rmask, vf / l_i, 0.0)
        # pass 2: weighted column sums
        for j0 in range(0, K, BK):
            jcol = j0 + jj
            jmask = jcol < K
            if EVEN_K:
                sel = tl.load(idx_base + jcol * si_k)
                k_blk = tl.load(
                    k_ptr + sel[:, None] * sk_s + kh * sk_h + dcol[None, :] * sk_d
                )
            else:
                sel = tl.load(idx_base + jcol * si_k, mask=jmask, other=0)
                k_blk = tl.load(
                    k_ptr + sel[:, None] * sk_s + kh * sk_h + dcol[None, :] * sk_d,
                    mask=jmask[:, None],
                    other=0,
                )
            if FAST:
                if ROUND:
                    sT = tl.dot(k_blk, qT).to(q_blk.dtype).to(tl.float32)  # [BK, RB]
                else:
                    sT = tl.dot(k_blk, qT, input_precision="ieee")
                p = tl.exp(sT * scale - m_i[None, :]) * w[None, :]
                col = tl.sum(p, 1)  # [BK]
            else:
                if ROUND:
                    s = tl.dot(q_blk, tl.trans(k_blk)).to(q_blk.dtype).to(tl.float32)
                else:
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
                s = tl.where(jmask[None, :], s * scale, float("-inf"))
                p = tl.exp(s - m_i[:, None]) * w[:, None]
                col = tl.sum(p, 0)  # [BK]
            optr = out_ptr + c * so_c + g * so_g + jcol * so_k
            if EVEN_K:
                if hb > 0:
                    col += tl.load(optr)
                tl.store(optr, col)
            else:
                if hb > 0:
                    col += tl.load(optr, mask=jmask, other=0.0)
                tl.store(optr, col, mask=jmask)


# Use the row-wise accumulation order by default. The transposed second pass
# changes the FP32 reduction order.
TARGET_CFG = dict(block_k=64, num_warps=4, num_stages=3, fast=False)


@torch.no_grad
def selected_target_mass(
    q_cluster: torch.Tensor,  # [C, M, H, D]
    valid: torch.Tensor,  # [C, M] bool
    k: torch.Tensor,  # [S, H, D] or [S, G, D]
    idx: torch.Tensor,  # [C, G, K] long
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    fast: bool | None = None,
) -> torch.Tensor:
    """Sum selected-key softmax probabilities over valid queries and heads.

    Returns FP32 mass of shape [clusters, KV groups, selected keys]. An explicit
    Triton launch setting selects the Triton implementation.
    """
    triton_cfg = (block_k, num_warps, num_stages, fast)
    sm100 = _load_sm100_kernel() if q_cluster.is_cuda else None
    if (
        sm100 is not None
        and all(v is None for v in triton_cfg)
        and sm100.selected_target_mass_sm100_supported(q_cluster, k, idx)
    ):
        return sm100.selected_target_mass_sm100(q_cluster, valid, k, idx)
    block_k = block_k or TARGET_CFG["block_k"]
    num_warps = num_warps or TARGET_CFG["num_warps"]
    num_stages = num_stages or TARGET_CFG["num_stages"]
    fast = bool(TARGET_CFG["fast"]) if fast is None else fast
    C, M, H, D = q_cluster.shape
    Hk = k.shape[1]
    G, K = idx.shape[1], idx.shape[2]
    hpg = H // G
    hk = Hk // G
    assert hk in (1, hpg), (Hk, H, G)
    assert D & (D - 1) == 0 and D >= 16, D
    hb = hpg // hk
    hbp = triton.next_power_of_2(hb)
    mb = max(16, triton.next_power_of_2(M))
    out = torch.empty(C, G, K, dtype=torch.float32, device=q_cluster.device)
    vb = valid.view(torch.uint8)
    _selected_target_kernel[(C, G)](
        q_cluster,
        k,
        idx,
        vb,
        out,
        *q_cluster.stride(),
        *k.stride(),
        *idx.stride(),
        *vb.stride(),
        *out.stride(),
        M,
        K,
        D**-0.5,
        HPG=hpg,
        HK=hk,
        HB=hb,
        HBP=hbp,
        MB=mb,
        D=D,
        BK=block_k,
        ROUND=q_cluster.dtype != torch.float32,
        EVEN_K=K % block_k == 0,
        FAST=fast,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _normalize_mass(mass, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    location = mass + row.to(tl.int64) * width + col
    value = tl.load(location, mask=col < width, other=0.0)
    total = tl.maximum(tl.sum(value, axis=0), 1e-30)
    tl.store(location, value / total, mask=col < width)


def normalize_target_mass_(mass: torch.Tensor, rows: int, width: int) -> None:
    """Normalize contiguous rows of nonnegative mass in place."""
    _normalize_mass[(rows,)](
        mass, width, BLOCK=triton.next_power_of_2(width), num_warps=8
    )
