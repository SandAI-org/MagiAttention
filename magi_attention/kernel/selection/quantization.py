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

"""Quantize nonnegative row features with per-row or block scales for score GEMMs."""
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

U8_MAX = 255.0
E4M3_MAX = 448.0
# fp32(1) / fp32(255): the reciprocal torch multiplies by for ``x / 255``
_INV_U8_MAX = float(
    torch.tensor(1.0, dtype=torch.float32) / torch.tensor(U8_MAX, dtype=torch.float32)
)


class Quantized(NamedTuple):
    codes: torch.Tensor  # [N, F] uint8 | float8_e4m3fn
    scale: torch.Tensor  # [N] fp32 (block > 1: one value repeated over each block of rows)
    block: int = 1  # rows per scale


# ---------------------------------------------------------------------------
# torch reference (the spec)
# ---------------------------------------------------------------------------


def row_scale(x: torch.Tensor, qmax: float, block: int = 1) -> torch.Tensor:
    """amax / qmax per row (1.0 for all-zero rows), fp32: torch divides by a
    Python scalar as a multiply by the fp32 reciprocal (the Triton kernel
    mirrors that).  block > 1: the amax over each block of `block` consecutive
    rows (the last block may be shorter), repeated over its rows."""
    xf = x.float()
    if block > 1:
        N = xf.shape[0]
        amax_rows = xf.amax(dim=-1)
        nb = -(-N // block)
        padded = torch.zeros(nb * block, dtype=torch.float32, device=xf.device)
        padded[:N] = amax_rows
        amax = padded.view(nb, block).amax(dim=1).repeat_interleave(block)[:N]
    else:
        amax = xf.amax(dim=-1)
    return torch.where(amax > 0, amax / qmax, torch.ones_like(amax))


def quantize_u8_reference(x: torch.Tensor, block: int = 1) -> Quantized:
    xf = x.float()
    scale = row_scale(xf, U8_MAX, block)
    inv = torch.reciprocal(scale)  # IEEE fp32 1 / scale
    codes = torch.clamp(torch.round(xf * inv[:, None]), 0.0, U8_MAX).to(torch.uint8)
    return Quantized(codes, scale, block)


def quantize_e4m3(x: torch.Tensor) -> Quantized:
    xf = x.float()
    scale = row_scale(xf, E4M3_MAX)
    codes = (xf / scale[:, None]).to(torch.float8_e4m3fn)
    return Quantized(codes, scale)


def dequantize(q: Quantized) -> torch.Tensor:
    return q.codes.float() * q.scale[:, None]


def fake_quant_u8(x: torch.Tensor, block: int = 1) -> torch.Tensor:
    """dequantize(quantize_u8(x, block)) in x's dtype: what QAT applies to the
    features (block = 128 for the key features of the fused kernel)."""
    return dequantize(quantize_u8(x, block)).to(x.dtype)


def reference_scores_u8(qa: Quantized, qk: Quantized) -> torch.Tensor:
    """[R, S] fp32 scores of the u8 operands, exactly as the fused kernel
    computes them (exact int32 accumulation; fp64 here, exact up to 2^53)."""
    acc = qa.codes.double() @ qk.codes.double().T  # exact integers
    assert float(acc.abs().max()) < 2**31
    return acc.float() * (qk.scale[None, :] * qa.scale[:, None])


def reference_scores_e4m3(qa: Quantized, qk: Quantized) -> torch.Tensor:
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return dequantize(qa) @ dequantize(qk).T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


# ---------------------------------------------------------------------------
# Triton u8 quantizer (bitwise the reference; one pass over the input)
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_u8_kernel(
    x_ptr,
    c_ptr,
    s_ptr,
    N,
    stride_x,
    INV_QMAX: tl.constexpr,
    F: tl.constexpr,
    ROWS: tl.constexpr,
):
    r0 = tl.program_id(0) * ROWS
    rows = r0 + tl.arange(0, ROWS)
    cols = tl.arange(0, F)
    rm = rows < N
    x = tl.load(
        x_ptr + rows[:, None].to(tl.int64) * stride_x + cols[None, :],
        mask=rm[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(x, axis=1)
    scale = tl.where(amax > 0, amax * INV_QMAX, 1.0)
    inv = (1.0 / scale.to(tl.float64)).to(
        tl.float32
    )  # IEEE fp32 1 / scale (via fp64: no double rounding for a reciprocal, no subnormal flush)
    q = libdevice.rint(x * inv[:, None])
    q = tl.minimum(tl.maximum(q, 0.0), 255.0)
    tl.store(
        c_ptr + rows[:, None].to(tl.int64) * F + cols[None, :],
        q.to(tl.uint8),
        mask=rm[:, None],
    )
    tl.store(s_ptr + rows, scale, mask=rm)


@triton.jit
def _row_amax_kernel(x_ptr, a_ptr, N, stride_x, F: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, F)
    rm = rows < N
    x = tl.load(
        x_ptr + rows[:, None].to(tl.int64) * stride_x + cols[None, :],
        mask=rm[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(a_ptr + rows, tl.max(x, axis=1), mask=rm)


@triton.jit
def _quantize_u8_block_kernel(
    x_ptr,
    a_ptr,
    c_ptr,
    s_ptr,
    N,
    stride_x,
    INV_QMAX: tl.constexpr,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Codes of ROWS rows (ROWS | BLOCK) of one block, whose max is the max
    of the precomputed row maxima a[BLOCK * (row // BLOCK) + 0 .. BLOCK)."""
    tl.static_assert(BLOCK % ROWS == 0)
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, F)
    rm = rows < N
    brows = (pid * ROWS) // BLOCK * BLOCK + tl.arange(0, BLOCK)
    bmax = tl.max(tl.load(a_ptr + brows, mask=brows < N, other=0.0), axis=0)
    scale = tl.full([ROWS], 0.0, tl.float32) + tl.where(bmax > 0, bmax * INV_QMAX, 1.0)
    x = tl.load(
        x_ptr + rows[:, None].to(tl.int64) * stride_x + cols[None, :],
        mask=rm[:, None],
        other=0.0,
    ).to(tl.float32)
    inv = (1.0 / scale.to(tl.float64)).to(
        tl.float32
    )  # IEEE fp32 1 / scale (via fp64: no double rounding for a reciprocal, no subnormal flush)
    q = libdevice.rint(x * inv[:, None])
    q = tl.minimum(tl.maximum(q, 0.0), 255.0)
    tl.store(
        c_ptr + rows[:, None].to(tl.int64) * F + cols[None, :],
        q.to(tl.uint8),
        mask=rm[:, None],
    )
    tl.store(s_ptr + rows, scale, mask=rm)


def quantize_u8(
    x: torch.Tensor, block: int = 1, row_amax: torch.Tensor | None = None
) -> Quantized:
    """quantize_u8_reference, with the Triton kernels for CUDA fp32 / bf16
    inputs whose row length is a power of two in [16, 1024].  block > 1: the
    block maxima come from ``row_amax`` ([N] fp32, the max of every row, e.g.
    emitted by the key-feature kernel) when given, else from a first pass over
    x; then one pass writes the codes."""
    N, F = x.shape
    if (
        not x.is_cuda
        or x.dtype not in (torch.float32, torch.bfloat16)
        or F & (F - 1)
        or not 16 <= F <= 1024
        or (block > 1 and block & (block - 1))
    ):
        return quantize_u8_reference(x, block)
    if x.stride(1) != 1:
        x = x.contiguous()
    codes = torch.empty(N, F, dtype=torch.uint8, device=x.device)
    scale = torch.empty(N, dtype=torch.float32, device=x.device)
    if N:
        rows = max(1, 4096 // F)
        if block > 1:
            if row_amax is None:
                row_amax = torch.empty(N, dtype=torch.float32, device=x.device)
                _row_amax_kernel[(triton.cdiv(N, rows),)](
                    x, row_amax, N, x.stride(0), F=F, ROWS=rows, num_warps=4
                )
            rows = min(rows, block)
            _quantize_u8_block_kernel[(triton.cdiv(N, rows),)](
                x,
                row_amax.float(),
                codes,
                scale,
                N,
                x.stride(0),
                INV_QMAX=_INV_U8_MAX,
                F=F,
                BLOCK=block,
                ROWS=rows,
                num_warps=4,
            )
        else:
            _quantize_u8_kernel[(triton.cdiv(N, rows),)](
                x,
                codes,
                scale,
                N,
                x.stride(0),
                INV_QMAX=_INV_U8_MAX,
                F=F,
                ROWS=rows,
                num_warps=4,
            )
    return Quantized(codes, scale, block)
