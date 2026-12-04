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

"""Headwise two-layer ReLU projection with optional masked token means."""

from collections.abc import Sequence
from typing import Optional, TypeAlias

import torch
import triton

from magi_attention.kernel.triton.headwise_projection import (
    project_and_mean_kernel,
    project_and_mean_weight_grad_kernel,
    project_tokens_kernel,
    project_tokens_weight_grad_kernel,
    reduce_weight_grad_partials_kernel,
)
from magi_attention.utils.arch import get_dev_cap_num, is_blackwell

ProjectionGradLayout: TypeAlias = tuple[torch.Tensor, int]

_TILES_PER_PROGRAM = 16
_TOKEN_BLOCKS_PER_PROGRAM = 8
_TOKEN_GRAD_CONFIG = dict(block=32, num_progs=66, num_warps=4, num_stages=2)
_MEAN_GRAD_CONFIG = dict(num_progs=66, num_warps=4, num_stages=2)


def build_projection_grad_layout(
    lengths: Sequence[int],
    starts: Sequence[int],
    device: torch.device,
    *,
    reduce_tokens: bool,
) -> ProjectionGradLayout:
    """Build partial-reduction metadata for independent projection gradients.

    Args:
        lengths: Number of input rows in each reduction group.
        starts: Start row of each group in the packed input.
        device: Device on which to store the metadata.
        reduce_tokens: Whether the forward reduced tokens with a masked mean.

    Returns:
        A device table and the maximum number of active partials per group.
    """
    if not lengths or len(lengths) != len(starts):
        raise ValueError("Expected one start per group length")
    config = _MEAN_GRAD_CONFIG if reduce_tokens else _TOKEN_GRAD_CONFIG
    return _build_weight_grad_layout(
        lengths,
        starts,
        config.get("block", 1),
        triton.cdiv(config["num_progs"], len(lengths)),
        device,
    )


def _check_pow2(name: str, n: int) -> None:
    if n < 16 or n & (n - 1):
        raise ValueError(f"projection {name} must be a power of two >= 16, got {n}")


def supports_inline_weight_scaling(w: torch.Tensor) -> bool:
    """Check whether weights support FP32 scaling during the kernel load."""
    return (
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.dtype == torch.float32
        and w.is_cuda
    )


def _prepare_weight(
    w: torch.Tensor, scale: float, name: str
) -> tuple[torch.Tensor, float, bool]:
    """(tensor, scale, fp32) for a weight handed to the kernels: a bf16 weight
    as is (scale already applied), or a plain contiguous fp32 parameter with
    ``scale`` applied in-kernel."""
    if w.dtype == torch.bfloat16:
        return w, 1.0, False
    if supports_inline_weight_scaling(w):
        return w, float(scale), True
    raise ValueError(
        f"{name}: expected a bf16 weight or a plain fp32 CUDA parameter, got {type(w).__name__} {w.dtype}"
    )


@torch.no_grad
def project_headwise_mean(
    input_blocks: torch.Tensor,
    valid_rows: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    scale: float,
    output_dtype: torch.dtype = torch.float32,
    weight_scale: float = 1.0,
    tiles_per_program: int = _TILES_PER_PROGRAM,
    gather: tuple[torch.Tensor, torch.Tensor] | None = None,
    round_to_tf32: bool = False,
) -> torch.Tensor:
    """Apply two per-head ReLU projections and average the valid tokens.

    Args:
        input_blocks: BF16 tokens with shape [blocks, tokens, heads, input_dim].
        valid_rows: Boolean token mask with shape [blocks, tokens].
        input_weight: First weight with shape [heads, input_dim, hidden_dim].
        output_weight: Second weight with shape [heads, hidden_dim, output_dim].
        scale: Scale of the second projection before ReLU.
        output_dtype: Storage dtype of the projected means.
        weight_scale: Scale of FP32 weights before conversion to BF16.
            BF16 weights are used as supplied.
        tiles_per_program: Number of input blocks assigned to one program.
        gather: Optional (tokens, indices) of shape [sequence, heads, input_dim]
            and [blocks * tokens] int64. Writes the gathered tokens to input_blocks.
        round_to_tf32: Round FP32 means to TF32 before storing them.

    Returns:
        Means of shape [blocks, heads, output_dim].
    """
    C, M, H, D = input_blocks.shape
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if input_blocks.dtype != torch.bfloat16:
        raise ValueError("project_headwise_mean expects bf16 q")
    if round_to_tf32 and output_dtype != torch.float32:
        raise ValueError("project_headwise_mean: round_to_tf32 needs fp32 output")
    if M > 128:
        raise ValueError(f"project_headwise_mean: tile of {M} rows exceeds 128")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    input_weight, s1, f1 = _prepare_weight(
        input_weight, weight_scale, "project_headwise_mean input_weight"
    )
    output_weight, s2, f2 = _prepare_weight(
        output_weight, weight_scale, "project_headwise_mean output_weight"
    )
    if f1 != f2:
        raise ValueError(
            "project_headwise_mean: input_weight and output_weight must both be bf16 or both fp32"
        )
    MB = max(16, triton.next_power_of_2(M))
    out = torch.empty(C, H, R, dtype=output_dtype, device=input_blocks.device)
    if C == 0:
        return out
    TPB = max(1, int(tiles_per_program))
    g_kw = {}
    q_in = input_blocks
    q_strides = input_blocks.stride()
    if gather is not None:
        q_seq, tok = gather
        if (
            q_seq.dtype != torch.bfloat16
            or q_seq.shape[1:] != (H, D)
            or q_seq.stride(-1) != 1
        ):
            raise ValueError(
                "project_headwise_mean gather: q must be [sq, H, D] bf16 with unit last stride"
            )
        if (
            tok.dtype != torch.int64
            or tok.numel() != C * M
            or not input_blocks.is_contiguous()
        ):
            raise ValueError(
                "project_headwise_mean gather: token_idx [C * M] int64, contiguous input_blocks output"
            )
        q_in = q_seq
        q_strides = (0, q_seq.stride(0), q_seq.stride(1), q_seq.stride(2))
        g_kw = dict(
            GATHER=True,
            gather_indices=tok,
            gathered_tokens=input_blocks,
            gathered_block_stride=input_blocks.stride(0),
            gathered_token_stride=input_blocks.stride(1),
            gathered_head_stride=input_blocks.stride(2),
        )
    project_and_mean_kernel[(triton.cdiv(C, TPB), H)](
        q_in,
        valid_rows,
        input_weight,
        output_weight,
        out,
        *q_strides,
        *valid_rows.stride(),
        *input_weight.stride(),
        *output_weight.stride(),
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
        TF32_OUT=round_to_tf32,
        num_warps=4,
        num_stages=2,
        **g_kw,
    )
    return out


@torch.no_grad
def project_headwise(
    inputs: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
    block: int = 64,
    weight_scale: float = 1.0,
    blocks_per_program: int = _TOKEN_BLOCKS_PER_PROGRAM,
    return_row_max: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply two per-head projections with ReLU after each matmul.

    Args:
        inputs: BF16 tokens of shape [tokens, heads, input_dim].
        input_weight: First weight of shape [heads, input_dim, hidden_dim].
        output_weight: Second weight of shape [heads, hidden_dim, output_dim].
        output_dtype: Storage dtype of the projected features.
        block: Number of tokens in each matrix tile.
        weight_scale: Scale of FP32 weights before conversion to BF16.
            BF16 weights are used as supplied.
        blocks_per_program: Number of token tiles assigned to one program.
        return_row_max: Also return the FP32 maximum per token and head.

    Returns:
        Features of shape [tokens, heads, output_dim] and optional maxima
        of shape [tokens, heads].
    """
    S, H, D = inputs.shape
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if inputs.dtype != torch.bfloat16:
        raise ValueError("project_headwise expects bf16 inputs")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    input_weight, s1, f1 = _prepare_weight(
        input_weight, weight_scale, "project_headwise input_weight"
    )
    output_weight, s2, f2 = _prepare_weight(
        output_weight, weight_scale, "project_headwise output_weight"
    )
    if f1 != f2:
        raise ValueError(
            "project_headwise: input_weight and output_weight must both be bf16 or both fp32"
        )
    out = torch.empty(S, H, R, dtype=output_dtype, device=inputs.device)
    amax = (
        torch.empty(S, H, dtype=torch.float32, device=inputs.device)
        if return_row_max
        else out
    )
    if S == 0:
        return (out, amax) if return_row_max else out
    NBLK = max(1, int(blocks_per_program))
    project_tokens_kernel[(triton.cdiv(S, block * NBLK), H)](
        inputs,
        input_weight,
        output_weight,
        out,
        amax,
        *inputs.stride(),
        *input_weight.stride(),
        *output_weight.stride(),
        *out.stride(),
        S,
        s1,
        BS=block,
        D=D,
        HID=HID,
        R=R,
        NBLK=NBLK,
        W_FP32=f1,
        AMAX=return_row_max,
        num_warps=4,
        num_stages=2,
    )
    return (out, amax) if return_row_max else out


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 -> fp32: the eager graph's bf16 weight-gradient rounding."""
    return x.to(torch.bfloat16).to(torch.float32)


def _reduce_weight_grad_partials(
    first: torch.Tensor, second: torch.Tensor, layout: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum active partials and round the resulting weight gradients to BF16."""
    num_groups, num_partials = first.shape[:2]
    outputs = tuple(
        v.new_empty((num_groups, *v.shape[2:]), dtype=dtype) for v in (first, second)
    )
    width1, width2 = (v.numel() // num_groups for v in outputs)
    cols = 64
    grid = (triton.cdiv(width1, cols) + triton.cdiv(width2, cols), num_groups)
    reduce_weight_grad_partials_kernel[grid](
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


def _build_weight_grad_layout(
    lengths: Sequence[int],
    starts: Sequence[int],
    row_block: int,
    max_programs: int,
    device: torch.device,
) -> ProjectionGradLayout:
    """Pack valid row counts, partial sizes, first rows, and active partial counts."""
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


@torch.no_grad
def project_headwise_weight_grad(
    inputs: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    feature_grad: torch.Tensor,
    block: Optional[int] = None,
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    num_groups: int = 1,
    group_lengths: tuple[int, ...] | None = None,
    grad_layout: ProjectionGradLayout | None = None,
    grad_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate the two weights of the per-token projection.

    Args:
        inputs: BF16 tokens of shape [tokens, heads, input_dim].
        input_weight: First BF16 projection weight.
        output_weight: Second BF16 projection weight.
        feature_grad: Output derivatives with shape [tokens, heads, output_dim]
            or [tokens, groups, heads_per_group, output_dim].
        block: Number of tokens in each matrix tile.
        num_progs: Maximum program partials per group.
        num_warps: Warps per program.
        num_stages: Pipeline stages.
        num_groups: Number of independent reductions over tokens.
        group_lengths: Optional valid lengths within equally padded groups.
        grad_layout: Precomputed layout for variable-length groups.
        grad_dtype: Storage dtype for variable-length group gradients.

    Returns:
        The two weight gradients, rounded to BF16 before storage. Grouped
        reductions retain a leading group dimension.
    """
    total, H, D = inputs.shape
    S = total // num_groups
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if inputs.dtype != torch.bfloat16 or input_weight.dtype != torch.bfloat16:
        raise ValueError("project_headwise_weight_grad expects bf16 inputs and weights")
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if feature_grad.dim() == 3:
        feature_grad = feature_grad.unsqueeze(1)  # [S, 1, H, R]
    if (
        feature_grad.shape[0] != total
        or feature_grad.shape[1] * feature_grad.shape[2] != H
        or feature_grad.shape[3] != R
    ):
        raise ValueError(
            f"feature_grad shape {tuple(feature_grad.shape)} does not match [S={total}, H={H}, R={R}]"
        )
    hpg = feature_grad.shape[2]
    if feature_grad.dtype != torch.bfloat16:
        feature_grad = feature_grad.float()
    cfg = _TOKEN_GRAD_CONFIG
    block = block or cfg["block"]
    # Each group already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], num_groups)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    nblk = triton.cdiv(S, block)
    nprog = max(1, min(num_progs, nblk))
    bpp = triton.cdiv(nblk, nprog)
    nprog = triton.cdiv(nblk, bpp)
    group_layout = None
    if grad_layout is not None:
        group_layout, nprog = grad_layout
    elif group_lengths is not None:
        group_layout, nprog = _build_weight_grad_layout(
            group_lengths, range(0, num_groups * S, S), block, num_progs, inputs.device
        )
    p1 = torch.empty(
        num_groups, nprog, H, D, HID, dtype=torch.float32, device=inputs.device
    )
    p2 = torch.empty(
        num_groups, nprog, H, HID, R, dtype=torch.float32, device=inputs.device
    )
    if S == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 can reuse the key projection intermediates for both weight gradients.
    fused_weights = (
        D == HID == R == 128
        and block == 32
        and num_warps == 4
        and is_blackwell(inputs.device)
    )
    for which in (0,) if fused_weights else (1, 2):
        project_tokens_weight_grad_kernel[(nprog, H, num_groups)](
            inputs,
            input_weight,
            output_weight,
            feature_grad,
            p1,
            p2,
            *inputs.stride(),
            *input_weight.stride(),
            *output_weight.stride(),
            feature_grad.stride(0),
            *feature_grad.stride()[1:],
            S,
            bpp,
            group_layout,
            HPG=hpg,
            WHICH=which,
            BS=block,
            D=D,
            HID=HID,
            R=R,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if num_groups == 1 and group_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if group_layout is not None:
        return _reduce_weight_grad_partials(p1, p2, group_layout, grad_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))


@torch.no_grad
def project_headwise_mean_weight_grad(
    input_blocks: torch.Tensor,
    valid_rows: torch.Tensor,
    input_weight: torch.Tensor,
    output_weight: torch.Tensor,
    scale: float,
    feature_grad: torch.Tensor,
    num_progs: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    num_groups: int = 1,
    group_lengths: tuple[int, ...] | None = None,
    grad_layout: ProjectionGradLayout | None = None,
    grad_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate the two weights of the masked mean projection.

    Args:
        input_blocks: BF16 tokens of shape [blocks, tokens, heads, input_dim].
        valid_rows: Boolean token mask of shape [blocks, tokens].
        input_weight: First BF16 projection weight.
        output_weight: Second BF16 projection weight.
        scale: Scale of the second projection before ReLU.
        feature_grad: Derivatives of the means, shape [blocks, heads, output_dim].
        num_progs: Maximum program partials per group.
        num_warps: Warps per program.
        num_stages: Pipeline stages.
        num_groups: Number of independent reductions over blocks.
        group_lengths: Optional valid lengths within equally padded groups.
        grad_layout: Precomputed layout for variable-length groups.
        grad_dtype: Storage dtype for variable-length group gradients.

    Returns:
        The two weight gradients, rounded to BF16 before storage. Grouped
        reductions retain a leading group dimension.
    """
    total, M, H, D = input_blocks.shape
    C = total // num_groups
    HID, R = input_weight.shape[2], output_weight.shape[2]
    if input_blocks.dtype != torch.bfloat16 or input_weight.dtype != torch.bfloat16:
        raise ValueError("project_headwise_mean_weight_grad expects bf16 q and weights")
    if M > 128:
        raise ValueError(
            f"project_headwise_mean_weight_grad: tile of {M} rows exceeds 128"
        )
    for name, n in (("D", D), ("hidden", HID), ("rank", R)):
        _check_pow2(name, n)
    if feature_grad.shape != (total, H, R):
        raise ValueError(
            f"feature_grad shape {tuple(feature_grad.shape)} != {(total, H, R)}"
        )
    feature_grad = feature_grad.float()
    cfg = _MEAN_GRAD_CONFIG
    # Each group already has its own CTA grid. Share the default split
    # budget so the projection partials stay bounded as the pack grows.
    num_progs = num_progs or triton.cdiv(cfg["num_progs"], num_groups)
    num_warps = num_warps or cfg["num_warps"]
    num_stages = num_stages or cfg["num_stages"]
    MB = max(16, triton.next_power_of_2(M))
    nprog = max(1, min(num_progs, C))
    tpp = triton.cdiv(C, nprog)
    nprog = triton.cdiv(C, tpp) if C else 1
    group_layout = None
    if grad_layout is not None:
        group_layout, nprog = grad_layout
    elif group_lengths is not None:
        group_layout, nprog = _build_weight_grad_layout(
            group_lengths,
            range(0, num_groups * C, C),
            1,
            num_progs,
            input_blocks.device,
        )
    p1 = torch.empty(
        num_groups, nprog, H, D, HID, dtype=torch.float32, device=input_blocks.device
    )
    p2 = torch.empty(
        num_groups, nprog, H, HID, R, dtype=torch.float32, device=input_blocks.device
    )
    if C == 0:
        return p1.new_zeros(H, D, HID), p2.new_zeros(H, HID, R)
    # SM100 accumulates tcgen05 MMAs in 512 TMEM columns per CTA.
    tmem_limited = get_dev_cap_num(input_blocks.device) // 10 == 10
    for which in (1, 2):
        hb = min(HID, 64) if which == 1 and tmem_limited else HID
        project_and_mean_weight_grad_kernel[(nprog, H, num_groups * (HID // hb))](
            input_blocks,
            valid_rows,
            input_weight,
            output_weight,
            feature_grad,
            p1,
            p2,
            *input_blocks.stride(),
            *valid_rows.stride(),
            *input_weight.stride(),
            *output_weight.stride(),
            *feature_grad.stride(),
            C,
            M,
            scale,
            tpp,
            group_layout,
            WHICH=which,
            MB=MB,
            D=D,
            HID=HID,
            R=R,
            HB=hb,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if num_groups == 1 and group_layout is None:
        return _bf16_round(p1[0].sum(0)), _bf16_round(p2[0].sum(0))
    if group_layout is not None:
        return _reduce_weight_grad_partials(p1, p2, group_layout, grad_dtype)
    return _bf16_round(p1.sum(1)), _bf16_round(p2.sum(1))
