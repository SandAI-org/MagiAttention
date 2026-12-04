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

"""Shared attention math, validation and FFA launch preparation."""

import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch
import torch.nn.functional as F
import triton
from packaging import version

from magi_attention import env
from magi_attention.common.enum import AttnSinkLayout, FFABackend
from magi_attention.common.range_merge import merge_ranges
from magi_attention.env.general import is_profile_mode_enable, is_sanity_check_enable
from magi_attention.kernel.triton.attn_correction import (
    PackedAttnLayout,
    PackedAttnPartition,
    correct_out_lse_kernel,
    correct_packed_out_lse_,
    correct_partitioned_out_lse_,
)
from magi_attention.utils import nvtx
from magi_attention.utils.arch import get_dev_cap_num
from magi_attention.utils.dtype import max_fp_dtype, to_higher_fp_dtype, to_triton_dtype
from magi_attention.utils.sparse_utils import invert_index_sparse_indices

if TYPE_CHECKING:
    from magi_attention.kernel.cutedsl.range_merge import RangeMergePlan

# ---------------------------------------------------------------------------
# Softmax and gradient utilities
# ---------------------------------------------------------------------------


def safe_subtract(
    a: torch.Tensor,
    b: torch.Tensor,
    equal_inf_value: float | None = None,
) -> torch.Tensor:
    """Subtract tensors with zero gradients at replaced infinite entries.

    With ``equal_inf_value=None``, equal negative infinities produce ``-inf``
    and equal positive infinities produce ``nan``.
    An explicit value replaces the difference of equal infinities of either sign.
    """
    if equal_inf_value is None:
        equal_inf_mask = (a == b) & (a == float("-inf"))
        fill = float("-inf")
    else:
        equal_inf_mask = (a == b) & torch.isinf(a)
        fill = equal_inf_value

    return (a - b).masked_fill(equal_inf_mask, fill)


def safe_lse(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """Safely applies row-wise log-sum-exp to the input tensor,
    where all-``-inf`` rows's grad will be set to ``0``, instead of ``nan``

    NOTE: ``torch.logsumexp`` is numerically stabilized according to
    https://pytorch.org/docs/stable/generated/torch.logsumexp.html#torch-logsumexp

    and although all-``-inf`` rows will result in ``-inf`` correctly,
    yet the corr. gradients will result in ``nan``, similar to ``torch.nn.functional.softmax``'s backward behavior
    """
    all_neg_inf_mask = (x == float("-inf")).all(dim=dim, keepdim=keepdim)

    def safe_lse_bwd_hook(g):
        g.masked_fill_(all_neg_inf_mask, 0.0)
        return g

    if x.requires_grad:
        x.register_hook(safe_lse_bwd_hook)

    lse = torch.logsumexp(x, dim=dim, keepdim=keepdim)

    return lse.masked_fill(all_neg_inf_mask, float("-inf"))


def safe_softmax(
    x: torch.Tensor,
    lse: torch.Tensor | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Safely applies row-wise softmax to the input tensor,
    where all-``-inf`` rows will be set to all-zero rows
    as well as the corr. gradients will be set to zeros

    NOTE: ``torch.nn.functional.softmax`` has many limitations,
    and besides the safety operations mentioned above, it also has bugs
    when dtype is ``float64``, where the sum cannot be assured to ``1``

    Therefore, we recommend to use this function with ``lse`` given,
    where we will use the safer formula of softmax:
        ``softmax(x) = exp(x - lse)``

    NOTE: if ``lse`` is given, it requires to have the same ``ndim`` as ``x``
    and trivial size ``1`` at ``dim`` to be broadcastable to ``x``
    """

    if lse is not None:
        assert x.ndim == lse.ndim and lse.size(dim) == 1
        return torch.exp(safe_subtract(x, lse))

    all_neg_inf_mask = (x == float("-inf")).all(dim=dim, keepdim=True)

    def safe_softmax_bwd_hook(g):
        g.masked_fill_(all_neg_inf_mask, 0.0)
        return g

    if x.requires_grad:
        x.register_hook(safe_softmax_bwd_hook)

    sm = F.softmax(x, dim=dim)

    sm = sm.masked_fill(all_neg_inf_mask, 0.0)

    return sm


def softmax_bwd(dout: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Standard backward func for `out = softmax(inp)`"""

    diag_out = torch.diag_embed(out)
    outer_out = torch.einsum("...ij, ...ik -> ...ijk", out, out)
    dinp = torch.einsum("...ij, ...ijk -> ...ik", dout, diag_out - outer_out)

    return dinp


def sink_bwd(
    sink: torch.Tensor,
    lse: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    sink_layout: AttnSinkLayout = "sh",
    dsink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the backward pass for the gradient of sink tokens

    Args:
        sink (torch.Tensor): the sink tokens with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
        lse (torch.Tensor): log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
        o (torch.Tensor): output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
        do (torch.Tensor): the gradient of output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
        dsink (torch.Tensor | None, optional): the output buffer for the gradient of sink. Defaults to None.
        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh".

    Returns:
        torch.Tensor: the gradient of sink with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
    """

    # NOTE: all tensor reshaping uses native PyTorch ops instead of einops
    # because einops hashes tensor shape internally, which is incompatible
    # with SymInt under torch.compile(dynamic=True).

    # prepare sink, lse
    sink_dtype = sink.dtype
    match sink_layout:
        case "sh":
            assert sink.ndim == 2
            # [s_sink, hq] -> [hq, s_sink] -> [hq, 1, s_sink] -> [hq, sq, s_sink]
            sink = sink.permute(1, 0).unsqueeze(1).expand(-1, lse.size(0), -1)
        case "ssh":
            assert sink.ndim == 3 and sink.size(0) == lse.size(0)
            # [sq, s_sink, hq] -> [hq, sq, s_sink]
            sink = sink.permute(2, 0, 1)
        case "shd":
            raise NotImplementedError(f"sink_layout {sink_layout} is not supported yet")
        case _:
            raise ValueError(f"Invalid sink_layout {sink_layout}")
    sink = sink.to(lse.dtype)
    # [sq, hq] -> [hq, sq, 1]
    lse = lse.permute(1, 0).unsqueeze(2)

    # calculate delta = (o * do).sum(dim=-1)
    # where o.shape = [sq, nhq, d]
    #       do.shape = [sq, nhq, d]
    #       delta.shape = [nhq, sq, 1]
    delta = (o * do).to(lse.dtype).sum(dim=-1).permute(1, 0).unsqueeze(2)

    # calculat p_sink = exp(sink - lse)
    # where sink.shape = [nhq, sq, s_sink]
    #       lse.shape = [nhq, sq, 1]
    #       p_sink.shape = [nhq, sq, s_sink]
    p_sink = safe_softmax(sink, lse)

    match sink_layout:
        case "sh":
            # calculate dsink = p_sink.T x -delta
            # where p_sink.shape = [nhq, sq, s_sink]
            #       delta.shape = [nhq, sq, 1]
            #       dsink.shape = [s_sink, nhq]
            dsink_ = (p_sink * -delta).sum(dim=1).permute(1, 0)
        case "ssh":
            # calculate dsink = p_sink * -delta
            # where p_sink.shape = [nhq, sq, s_sink]
            #       delta.shape = [nhq, sq, 1]
            #       dsink.shape = [nhq, sq, s_sink] -> [sq, s_sink, nhq]
            dsink_ = (p_sink * -delta).permute(1, 2, 0)
        case "shd":
            raise NotImplementedError(f"sink_layout {sink_layout} is not supported yet")
        case _:
            raise ValueError(f"Invalid sink_layout {sink_layout}")

    # Copy to the output buffer if given
    if dsink is None:
        dsink = dsink_.to(sink_dtype)
    else:
        assert dsink.dtype == sink_dtype
        dsink.copy_(dsink_)

    return dsink


sink_bwd_compiled = torch.compile(dynamic=True)(sink_bwd)


# ---------------------------------------------------------------------------
# Partial attention and sink correction
# ---------------------------------------------------------------------------


def calc_lse_rescale_weight(
    lse_to_rescale: torch.Tensor,
    rescaled_lse: torch.Tensor,
) -> torch.Tensor:
    """Calculate the rescale weight to correct attention output
    given the lse to rescale (i.e. the old original lse)
    and the rescaled lse (i.e. the new lse)

    Args:
        lse_to_rescale (torch.Tensor): the old log-sum-exp tensor to rescale
            with shape: [seqlen_q, num_heads_q]
        rescaled_lse (torch.Tensor): the new rescaled log-sum-exp tensor
            with shape: [seqlen_q, num_heads_q]

    Returns:
        torch.Tensor: the rescale weight with shape: [seqlen_q, num_heads_q, 1]
    """
    # calculate the rescale weight with shape: [sq, nhq, 1]
    # formula: w = exp(lse_old - lse_new)
    return safe_subtract(lse_to_rescale, rescaled_lse).exp().unsqueeze(-1)


def calc_lse_sink(
    sink: torch.Tensor,
    seqlen_q: int,
    sink_layout: AttnSinkLayout = "sh",
) -> torch.Tensor:
    """Calculate the log-sum-exp of the sink tokens
    and repeat it to the given seqlen_q

    Args:
        sink (torch.Tensor): the sink tokens with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
        seqlen_q (int): the seqlen of the lse_sink
        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh".

    Returns:
        torch.Tensor: the log-sum-exp of the sink tokens with shape: [seqlen_q, num_heads_q]
    """

    match sink_layout:
        case "sh":
            assert sink.ndim == 2
            # calculate lse_sink and repeat to seqlen_q
            lse_sink = (
                # shape: [s_sink, nhq] -> [1, nhq]
                safe_lse(sink, dim=0, keepdim=True)
                # shape: [1, nhq] -> [sq, nhq]
                # NOTE: we had better not use `expand` here
                # to avoid view conflict when involving in-place operations
                # .expand_as(seqlen_q, -1)
                .repeat(seqlen_q, 1)
            )
        case "ssh":
            assert sink.ndim == 3 and sink.size(0) == seqlen_q
            # calculate lse_sink and repeat to seqlen_q
            lse_sink = (
                # shape: [seqlen_q, s_sink, nhq] -> [seqlen_q, nhq]
                safe_lse(sink, dim=1, keepdim=False)
            )
        case "shd":
            raise NotImplementedError(f"{sink_layout} is not supported yet")
        case _:
            raise ValueError(f"Invalid sink_layout: {sink_layout}")

    return lse_sink


calc_lse_sink_compiled = torch.compile(dynamic=True)(calc_lse_sink)


def correct_attn_lse(
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Corrects the log-sum-exp tensor for online attention.

    Args:
        lse1 (torch.Tensor): log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
        lse2 (torch.Tensor): log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
        inplace (bool, optional): whether to correct ``lse1`` inplace. Defaults to ``False``.

    Returns:
        torch.Tensor: corrected log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
    """

    assert lse1.dtype == lse2.dtype

    min_lse = to_higher_fp_dtype(torch.minimum(lse1, lse2), torch.float32)
    max_lse = to_higher_fp_dtype(torch.maximum(lse1, lse2), torch.float32)

    # formula derivation:
    # lse = log(exp(lse1) + exp(lse2))
    #     = lse1 + log(1 + exp(lse2 - lse1))
    #     = max_lse + log(1 + exp(min_lse - max_lse))
    #     = max_lse + log1p(exp(min_lse - max_lse))
    #     = max_lse + softplus(min_lse - max_lse)
    lse = max_lse + F.softplus(safe_subtract(min_lse, max_lse))

    return lse1.copy_(lse) if inplace else lse.to(lse1.dtype)


correct_attn_lse_compiled = torch.compile(dynamic=True)(correct_attn_lse)


def correct_attn_out(
    out1: torch.Tensor,
    lse1: torch.Tensor,
    out2: torch.Tensor,
    lse2: torch.Tensor,
    lse: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Corrects the output tensor for online attention.

    Args:
        out1 (torch.Tensor): local output tensor1, with shape: [seqlen_q, num_heads_q, head_dim]
        lse1 (torch.Tensor): local lse for out1, with shape: [seqlen_q, num_heads_q]
        out2 (torch.Tensor): local output tensor2, with shape: [seqlen_q, num_heads_q, head_dim]
        lse2 (torch.Tensor): local lse for out2, with shape: [seqlen_q, num_heads_q]
        lse (torch.Tensor): global lse, with shape: [seqlen_q, num_heads_q]
        inplace (bool, optional): whether to correct ``out1`` inplace. Defaults to ``False``.

    Returns:
        torch.Tensor: corrected global output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
    """
    assert out1.dtype == out2.dtype and lse1.dtype == lse2.dtype == lse.dtype

    # calculate the rescale weight for out1 and out2 resp.
    w1, w2 = [calc_lse_rescale_weight(lsei, lse) for lsei in (lse1, lse2)]

    # correct out
    # with formula: out = w1 * out1 + w2 * out2
    if inplace:
        out1 *= w1
        out = out1.add_(w2 * out2)
    else:
        out = w1 * out1 + w2 * out2
        out = out.to(out1.dtype)

    return out


correct_attn_out_compiled = torch.compile(dynamic=True)(correct_attn_out)


@nvtx.instrument
def correct_attn_out_lse(
    out1: torch.Tensor,
    lse1: torch.Tensor,
    out2: torch.Tensor,
    lse2: torch.Tensor,
    inplace: bool = False,
    *,
    packed_layout: PackedAttnLayout | None = None,
    packed_partition: PackedAttnPartition | None = None,
    logit_bias: torch.Tensor | None = None,
    update_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Corrects the attention result given all of the partial out and lse

    Args:
        out1 (torch.Tensor): the first partial out tensor to be corrected
        lse1 (torch.Tensor): the first partial lse tensor to be corrected
        out2 (torch.Tensor): the second partial out tensor to correct
        lse2 (torch.Tensor): the second partial lse tensor to correct
        inplace (bool, optional):
            whether to reduce the corrected results to ``out1`` and ``lse1`` inplace.
            Defaults to ``False``.
        packed_layout (PackedAttnLayout, optional):
            maps a prefix of ``out1`` to the packed query rows of ``out2``.
            Unmapped rows and the suffix keep their first partial. Packed
            correction leaves backward to the caller. Combined LSE is FP32,
            and writing it in place requires FP32 ``lse1``.
        packed_partition (PackedAttnPartition, optional):
            additional packed partial and its row mappings for a fused
            three-way correction. Requires ``packed_layout``.
        logit_bias (torch.Tensor, optional):
            per-query-head bias for the packed partial's logits.
        update_lse (bool, optional):
            whether to write the combined LSE. With a packed layout, setting
            this to ``False`` computes only the corrected output and returns
            ``lse1`` unchanged. Defaults to ``True``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the corrected out and lse

    Shape:
        out: [seqlen_q, num_heads_q, head_dim]
        lse: [seqlen_q, num_heads_q]
    """

    if packed_layout is not None:
        if update_lse and inplace and lse1.dtype != torch.float32:
            raise ValueError("In-place packed attention correction requires FP32 lse1")
        output = out1 if inplace else out1.detach().clone()
        output_lse = lse1
        if update_lse and not inplace:
            output_lse = lse1.detach().to(
                dtype=torch.float32, memory_format=torch.contiguous_format, copy=True
            )
        bias = None if logit_bias is None else logit_bias.detach().float().contiguous()
        if packed_partition is None:
            correct_packed_out_lse_(
                output,
                output_lse,
                out2,
                lse2,
                packed_layout,
                bias,
                update_lse=update_lse,
            )
        else:
            correct_partitioned_out_lse_(
                output,
                output_lse,
                out2,
                lse2,
                packed_layout,
                packed_partition,
                bias,
                update_lse=update_lse,
            )

        return output, output_lse
    if logit_bias is not None:
        raise ValueError("logit_bias requires a packed attention layout")
    if packed_partition is not None:
        raise ValueError("packed_partition requires a packed attention layout")
    if not update_lse:
        raise ValueError("update_lse=False requires a packed attention layout")

    # ---   calculate meta   --- #

    # Determine the reduce dtype
    reduce_dtype = max_fp_dtype(lse1.dtype, lse2.dtype, torch.float32)
    reduce_dtype = to_triton_dtype(reduce_dtype)

    # ---   pre-process input/output   --- #

    # Prepare buffer
    output, output_lse = (
        (out1, lse1)
        if inplace
        else (
            out1.clone(),
            lse1.clone(),
        )
    )
    input, input_lse = (out2, lse2)

    # Calculate stride
    output_stride_s, output_stride_nh, output_stride_hd = output.stride()
    output_lse_stride_s, output_lse_stride_nh = output_lse.stride()
    input_stride_s, input_stride_nh, input_stride_hd = input.stride()
    input_lse_stride_s, input_lse_stride_nh = input_lse.stride()

    # ---   calculate grid size   --- #

    M, H, N = input.size()  # seqlen_q, num_heads_q, head_dim
    assert (
        triton.next_power_of_2(N) == N
    ), "head_dim must be power of 2 for triton kernel"

    N_BLOCK = N  # N block size, where one head dim is always a single n block
    # Shard seqlen_q with M_BLOCK=128 on Hopper+ (CC major >= 9); use 64 on older
    # GPUs where the kernel's shared-memory usage at M_BLOCK=128 exceeds the limit.
    # Also drop to 64 when the head_dim tile is large (>=256): the kernel keeps
    # both the input and output tiles in shared memory as fp32, and
    # 128 * 256 * 4 (out) + 128 * 256 * 4 (inp) ~= 256 KiB which overflows even
    # Blackwell's per-SM SMEM.
    M_BLOCK = 64 if (get_dev_cap_num(out1.device) < 90 or N_BLOCK >= 256) else 128
    NUM_M_BLOCKS = triton.cdiv(M, M_BLOCK)  # number of M blocks along seqlen_q

    grid = (NUM_M_BLOCKS, H)

    # ---   launch kernel   --- #

    correct_out_lse_kernel[grid](
        input,
        input_lse,
        output,
        output_lse,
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
        M_BLOCK,
        N_BLOCK,
        reduce_dtype,
    )

    return output, output_lse


def correct_attn_lse_with_sink(
    lse: torch.Tensor,
    sink: torch.Tensor,
    sink_layout: AttnSinkLayout = "sh",
    inplace: bool = False,
) -> torch.Tensor:
    """
    Corrects the log-sum-exp tensor with sink tokens

    Args:
        lse (torch.Tensor): log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
        sink (torch.Tensor): the sink tokens with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh".
        inplace (bool, optional): whether to correct ``lse`` inplace. Defaults to ``False``.


    Returns:
        torch.Tensor: corrected log-sum-exp tensor, with shape: [seqlen_q, num_heads_q]
    """
    lse_sink = calc_lse_sink(
        sink=sink,
        seqlen_q=lse.size(0),
        sink_layout=sink_layout,
    )

    return correct_attn_lse(lse, lse_sink, inplace=inplace)


def correct_attn_out_with_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
    sink_layout: AttnSinkLayout = "sh",
    inplace: bool = False,
) -> torch.Tensor:
    """
    Corrects the output tensor with sink tokens

    Args:
        out (torch.Tensor): output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
        lse (torch.Tensor): lse tensor, with shape: [seqlen_q, num_heads_q]
        sink (torch.Tensor): the sink tokens with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh".
        inplace (bool, optional): whether to correct ``out`` inplace. Defaults to ``False``.

    Returns:
        torch.Tensor: corrected output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
    """
    lse_sink = calc_lse_sink(
        sink=sink,
        seqlen_q=lse.size(0),
        sink_layout=sink_layout,
    )

    # calculate the rescale weight with shape: [sq, nhq, 1]
    # formula derivation:
    # w = exp(lse_old - lse_new)
    #   = exp(lse - log(exp(lse) + exp(lse_sink)))
    #   = exp(lse) / (exp(lse) + exp(lse_sink))
    #   = 1 / (1 + exp(lse_sink - lse))
    w = torch.reciprocal(1 + calc_lse_rescale_weight(lse_sink, lse))

    return out.mul_(w) if inplace else (out * w).to(out.dtype)


def correct_attn_out_lse_with_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
    sink_layout: AttnSinkLayout = "sh",
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Corrects the output tensor and log-sum-exp tensor with sink tokens

    Args:
        out (torch.Tensor): output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
        lse (torch.Tensor): lse tensor, with shape: [seqlen_q, num_heads_q]
        sink (torch.Tensor): the sink tokens with shape specified by sink_layout:
            sh: [seqlen_sink, num_heads_q]
            shd: [seqlen_sink, num_heads_q, head_dim]
            ssh: [seqlen_q, seqlen_sink, num_heads_q]
        sink_layout (AttnSinkLayout, optional): the layout of the sink tokens.
            Defaults to "sh".
        inplace (bool, optional): whether to correct ``out`` inplace. Defaults to ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: corrected output and lse
            - out: corrected output tensor, with shape: [seqlen_q, num_heads_q, head_dim]
            - lse: corrected lse tensor, with shape: [seqlen_q, num_heads_q]
    """
    lse_sink = calc_lse_sink(
        sink=sink,
        seqlen_q=lse.size(0),
        sink_layout=sink_layout,
    )

    corr_lse = correct_attn_lse(lse, lse_sink, inplace=False)
    w = calc_lse_rescale_weight(lse, corr_lse)

    out = out.mul_(w) if inplace else (out * w).to(out.dtype)
    lse = lse.copy_(corr_lse) if inplace else corr_lse

    return out, lse


correct_attn_out_lse_with_sink_compiled = torch.compile(dynamic=True)(
    correct_attn_out_lse_with_sink
)

# ---------------------------------------------------------------------------
# FFA implementation selection
# ---------------------------------------------------------------------------


def resolve_ffa_backend(
    device: torch.device | str | int | None,
    backend: FFABackend | None = None,
    *,
    layout: Literal["local", "distributed", "packed_index"] = "local",
) -> FFABackend:
    """Select and validate an implementation for range or packed indexed FFA."""
    arch = get_dev_cap_num(device)
    backend = backend or env.general.ffa_backend()
    if backend is None:
        if arch == 90:
            backend = FFABackend.CUTLASS
        elif arch in (100, 103, 110):
            backend = FFABackend.CUTEDSL
        else:
            raise NotImplementedError(f"No default FFA implementation for SM{arch}")

    match backend:
        case FFABackend.CUTLASS:
            supported = arch == 90
        case FFABackend.CUTEDSL:
            if layout == "packed_index":
                supported = arch in (100, 103)
            elif layout == "distributed":
                supported = arch in (100, 103, 110)
            else:
                supported = arch // 10 in (8, 9, 10, 11, 12)
        case FFABackend.TRITON:
            supported = layout == "packed_index"
        case _:
            raise ValueError(f"Unsupported FFA implementation {backend!r}")
    if not supported:
        raise NotImplementedError(
            f"{backend.value!r} FFA does not support the {layout!r} layout on SM{arch}"
        )

    return backend


# ---------------------------------------------------------------------------
# FFA compiler compatibility
# ---------------------------------------------------------------------------


# copied from https://github.com/Dao-AILab/flash-attention/blob/v2.8.2/flash_attn/flash_attn_interface.py#L56-73
is_torch_compile_supported = version.parse(torch.__version__) >= version.parse("2.4.0")
if is_torch_compile_supported:
    torch_custom_op = torch.library.custom_op
    torch_register_fake = torch.library.register_fake
else:

    def noop_custom_op_wrapper(
        name, fn=None, /, *, mutates_args, device_types=None, schema=None
    ):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    torch_custom_op = noop_custom_op_wrapper
    torch_register_fake = noop_register_fake_wrapper

# ---------------------------------------------------------------------------
# FFA profiling
# ---------------------------------------------------------------------------


try:
    from magi_attention import magi_attn_ext  # type: ignore[attr-defined]
except ImportError:
    is_magi_attn_ext_installed = False
else:
    is_magi_attn_ext_installed = True


profile_mode = is_profile_mode_enable()
if profile_mode:
    assert (
        is_magi_attn_ext_installed
    ), "magi_attn_ext must be installed when profile mode is enabled."


@contextmanager
def maybe_profile_ffa_ctx(event_name: str):
    if profile_mode:
        magi_attn_ext.start_event(event_name)

    yield

    if profile_mode:
        magi_attn_ext.stop_event(event_name)


def start_ffa_prepare_event(event_name: str) -> None:
    """Start an event whose end is recorded by the kernel."""
    if profile_mode:
        magi_attn_ext.start_event(event_name)


# ---------------------------------------------------------------------------
# FFA range preparation
# ---------------------------------------------------------------------------


class FFARanges(NamedTuple):
    """Q/K range pairs and the optional mapping to unique outer ranges."""

    q: torch.Tensor | None
    k: torch.Tensor | None
    mask: torch.Tensor | None
    outer: torch.Tensor | None = None
    mapping: torch.Tensor | None = None
    unique_count: torch.Tensor | None = None


def prepare_ffa_ranges(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    mask_types: torch.Tensor | None,
    *,
    merge: bool,
    outer_q: bool,
    profile_label: str,
) -> FFARanges:
    """Prepare Q/K pairs in the order of the outer kernel loop."""
    if not merge:
        return FFARanges(q_ranges, k_ranges, mask_types)

    assert q_ranges is not None and k_ranges is not None
    outer, inner = (q_ranges, k_ranges) if outer_q else (k_ranges, q_ranges)
    with maybe_profile_ffa_ctx(profile_label):
        merged, sorted_outer, sorted_inner, mask, mapping, count = merge_ranges(
            outer, inner, mask_types
        )
    q, k = (sorted_outer, sorted_inner) if outer_q else (sorted_inner, sorted_outer)

    return FFARanges(q, k, mask, merged, mapping, count)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_range_layout(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    mask_types: torch.Tensor | None,
    *,
    phase: str,
) -> None:
    if q_ranges is None or k_ranges is None:
        raise ValueError(f"{phase} Q and K ranges must be provided together")
    if q_ranges.ndim != 2 or q_ranges.shape[1] != 2 or q_ranges.shape != k_ranges.shape:
        raise ValueError(f"{phase} Q and K ranges must have matching [N, 2] shapes")
    if mask_types is not None and mask_types.shape != (q_ranges.shape[0],):
        raise ValueError(f"{phase} mask_types must have one entry per range")


def validate_ffa_options(
    *,
    backend: FFABackend,
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    mask_types: torch.Tensor | int | None,
    bwd_q_ranges: torch.Tensor | None,
    bwd_k_ranges: torch.Tensor | None,
    bwd_mask_types: torch.Tensor | None,
    index_sparse_indices: torch.Tensor | None,
    index_sparse: bool,
    block_sparse: bool,
    swap_ab: bool,
    ref_block_size: tuple[int, int] | None,
    disable_bwd_dq_atomic_reduction: bool,
    swap_bwd_qk_loop: bool | None,
    range_merge: "bool | RangeMergePlan",
    has_flex_attn_args: bool,
    out_dtype: torch.dtype | None,
    lse_requires_grad: bool,
    return_lse: bool,
) -> None:
    """Check which launch options and mask layouts the implementation supports."""
    if lse_requires_grad and not return_lse:
        raise ValueError("lse_requires_grad requires return_lse=True")

    if backend == FFABackend.CUTEDSL:
        if (
            index_sparse
            or swap_ab
            or ref_block_size is not None
            or disable_bwd_dq_atomic_reduction
            or swap_bwd_qk_loop is not None
        ):
            raise ValueError("The requested FFA launch options require CUTLASS")
    else:
        if isinstance(mask_types, int) or not isinstance(range_merge, bool):
            raise ValueError("Scalar masks and precomputed range plans require CuTeDSL")
        if has_flex_attn_args or out_dtype is not None:
            raise ValueError("flex_attn_args and out_dtype require CuTeDSL")
        validate_ffa_mask(
            q_ranges,
            k_ranges,
            mask_types,
            index_sparse_indices,
            block_sparse=block_sparse,
            index_sparse=index_sparse,
            swap_ab=swap_ab,
        )

    validate_bwd_layout(
        bwd_q_ranges,
        bwd_k_ranges,
        bwd_mask_types,
        mask_types=mask_types if isinstance(mask_types, torch.Tensor) else None,
        index_sparse=index_sparse,
    )


def validate_ffa_mask(
    q_ranges: torch.Tensor | None,
    k_ranges: torch.Tensor | None,
    mask_types: torch.Tensor | None,
    index_sparse_indices: torch.Tensor | None,
    *,
    block_sparse: bool,
    index_sparse: bool,
    swap_ab: bool,
) -> None:
    """Validate mask representation and shapes without reading device values."""
    if index_sparse:
        if index_sparse_indices is None:
            raise ValueError("IndexSparse requires index_sparse_indices")
        if block_sparse or any(x is not None for x in (q_ranges, k_ranges, mask_types)):
            raise ValueError("IndexSparse and range masks are mutually exclusive")
    else:
        _validate_range_layout(q_ranges, k_ranges, mask_types, phase="Forward")
    if swap_ab and (block_sparse or index_sparse):
        raise ValueError("swap_ab is incompatible with block_sparse and index_sparse")


def validate_bwd_layout(
    bwd_q_ranges: torch.Tensor | None,
    bwd_k_ranges: torch.Tensor | None,
    bwd_mask_types: torch.Tensor | None,
    *,
    mask_types: torch.Tensor | None,
    index_sparse: bool,
) -> None:
    """Validate the optional backward traversal of a range mask."""
    if all(x is None for x in (bwd_q_ranges, bwd_k_ranges, bwd_mask_types)):
        return
    if index_sparse:
        raise ValueError("A separate backward layout requires an attention range mask")

    _validate_range_layout(bwd_q_ranges, bwd_k_ranges, bwd_mask_types, phase="Backward")
    if bwd_mask_types is None and mask_types is not None:
        raise ValueError("bwd_mask_types is required when mask_types is set")


def validate_index_sparse(
    indices: torch.Tensor,
    *,
    num_queries: int,
    num_kv_heads: int,
    q_block_size: int,
    sparse_k_block_size: int,
    tile_size: int,
) -> None:
    """Validate the logical index layout and effective K width."""
    if indices.ndim != 3 or indices.shape[:2] != (num_queries, num_kv_heads):
        raise ValueError("IndexSparse needs one index row per query token and KV head")
    if q_block_size != 1:
        raise ValueError(f"IndexSparse requires q_block_size=1, got {q_block_size!r}")
    if sparse_k_block_size < 1 or sparse_k_block_size & (sparse_k_block_size - 1):
        raise ValueError(
            f"sparse_k_block_size must be a positive power of 2, got {sparse_k_block_size!r}"
        )
    if (indices.shape[-1] * sparse_k_block_size) % tile_size:
        raise ValueError(
            f"IndexSparse K width must be a multiple of {tile_size}. Pad unused indices with -1."
        )


def validate_block_sparse(k_ranges: torch.Tensor, sparse_k_block_size: int) -> None:
    """Validate the host block size and optionally check range values for debugging."""
    if sparse_k_block_size < 1:
        raise ValueError(
            f"sparse_k_block_size must be positive, got {sparse_k_block_size!r}"
        )
    if is_sanity_check_enable() and k_ranges.shape[0]:
        # Opt-in diagnostics inspect GPU values and may synchronize.
        sizes = k_ranges[:, 1] - k_ranges[:, 0]
        if not (sizes == sizes[0]).all().item():
            warnings.warn(
                "block_sparse: non-uniform K ranges will be normalized by range merge",
                stacklevel=2,
            )


def validate_bwd_schedule(
    *, inner_loop_k: bool | None, deterministic: bool, disable_dkv_atomic: bool
) -> None:
    """Reject incompatible InnerLoopK options."""
    if inner_loop_k and (deterministic or disable_dkv_atomic):
        raise ValueError(
            "InnerLoopK is incompatible with deterministic backward and direct dK/dV stores"
        )


# ---------------------------------------------------------------------------
# Sparse launch policy
# ---------------------------------------------------------------------------


class SparseFFAFlags(NamedTuple):
    pack_gqa: bool
    inner_loop_k: bool | None
    disable_dkv_atomic: bool
    disable_dq_atomic: bool


def sparse_ffa_flags(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    block_sparse: bool,
    pack_gqa: bool,
    cat_gqa: bool,
    inner_loop_k: bool | None,
    sparse_k_block_size: int,
    disable_dkv_atomic: bool,
    disable_dq_atomic: bool,
) -> SparseFFAFlags:
    """Derive GQA packing, loop order and atomic-reduction flags for sparse FFA."""
    if block_sparse:
        # BlockSparse's range map assumes head packing for shared KV.
        pack_gqa = pack_gqa or (not cat_gqa and num_kv_heads == 1)
    else:
        # With scatter loads, InnerLoopK avoids traversing an almost-dense inverted index.
        if inner_loop_k is None and sparse_k_block_size < 128:
            inner_loop_k = True
        if inner_loop_k and pack_gqa and num_q_heads // num_kv_heads < 128:
            # One tile would mix index lists from different query rows.
            inner_loop_k = None

    gqa_safe = num_q_heads == num_kv_heads or pack_gqa or cat_gqa

    return SparseFFAFlags(
        pack_gqa,
        inner_loop_k,
        disable_dkv_atomic or (not inner_loop_k and gqa_safe),
        disable_dq_atomic or inner_loop_k is True,
    )


# ---------------------------------------------------------------------------
# Launch buffers
# ---------------------------------------------------------------------------


def contiguous_ffa_inputs(
    *tensors: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    """Ensure unit last-dimension stride for the runtime inputs."""
    return tuple(
        x.contiguous() if x is not None and x.stride(-1) != 1 else x for x in tensors
    )


def prepare_ffa_fwd_buffers(
    q: torch.Tensor,
    *,
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    max_logits: torch.Tensor | None,
    out_type: torch.dtype | None,
    disable_fwd_atomic_reduction: bool,
    return_max_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Initialize the forward outputs absent from the caller's buffers."""
    out = (
        torch.empty_like(
            q,
            dtype=out_type
            or (q.dtype if disable_fwd_atomic_reduction else torch.float32),
            device=q.device,
        )
        if out is None
        else out
    )
    lse = (
        torch.full(
            (q.size(0), q.size(1)),
            fill_value=float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
        if lse is None
        else lse
    )
    if return_max_logits and max_logits is None:
        max_logits = torch.full(
            (q.size(1),),
            fill_value=float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if return_max_logits:
        assert q.size(1) <= 128, (
            f"num_qheads ({q.size(1)}) must be <= 128 because the epilogue shmem "
            "for max_logits reduction is fixed at 128 in C++ code. You can increase "
            "the shmem size by increasing the `smem_max_logits` in `epilogue_fwd.hpp`."
        )

    return out, lse, max_logits


def prepare_ffa_bwd_buffers(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sink: torch.Tensor | None,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    dv: torch.Tensor | None,
    dsink: torch.Tensor | None,
    dq_type: torch.dtype | None,
    dk_type: torch.dtype | None,
    dv_type: torch.dtype | None,
    direct_dq: bool,
    direct_dkv: bool,
    inverted_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Initialize gradients and identify untouched keys for direct-store IndexSparse."""
    if dq is None:
        # InnerLoopK direct stores overwrite dQ. Inner-loop reductions need zeros.
        if direct_dq:
            dq = torch.empty_like(q, dtype=dq_type or q.dtype)
        else:
            dq = torch.zeros_like(q, dtype=dq_type or torch.float32)

    kv_covered_mask = None
    if dk is None and dv is None:
        if direct_dkv:
            dk = torch.empty_like(k, dtype=dk_type or k.dtype)
            dv = torch.empty_like(v, dtype=dv_type or v.dtype)
            if inverted_indices is not None:
                num_blocks = inverted_indices.size(0)
                covered = (inverted_indices.reshape(num_blocks, -1) >= 0).any(dim=1)
                kv_covered_mask = covered.repeat_interleave(k.size(0) // num_blocks)
        else:
            dk = torch.zeros_like(k, dtype=dk_type or torch.float32)
            dv = torch.zeros_like(v, dtype=dv_type or torch.float32)

    if sink is None:
        dsink = None
    elif dsink is None:
        dsink = torch.zeros_like(sink, dtype=torch.float32)

    return dq, dk, dv, dsink, kv_covered_mask


def prepare_index_sparse_bwd(
    indices: torch.Tensor,
    *,
    inner_loop_k: bool,
    inner_indices_cnt: int,
    num_kv_heads: int,
    seqlen_k: int,
    sparse_k_block_size: int,
) -> tuple[torch.Tensor, int]:
    """Use forward indices for InnerLoopK or invert them by K block for InnerLoopQ."""
    if inner_loop_k:
        return indices, inner_indices_cnt
    if sparse_k_block_size > 1 and num_kv_heads != 1:
        raise NotImplementedError(
            "IndexSparse InnerLoopQ requires one KV head when sparse_k_block_size > 1, "
            f"got {num_kv_heads!r}"
        )

    # The inversion uses a device scalar read to determine its padded width.
    inverted, width = invert_index_sparse_indices(
        indices,
        seqlen_k=seqlen_k,
        sparse_k_block_size=sparse_k_block_size,
        pad_multiple=64,
    )

    return inverted.contiguous(), width
