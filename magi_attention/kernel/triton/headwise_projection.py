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

"""Per-head two-layer ReLU projection kernels."""

import triton
import triton.language as tl


@triton.jit
def _load_weight_tile(
    weights: tl.tensor,
    h: tl.tensor,
    weight_head_stride: tl.tensor,
    weight_input_stride: tl.tensor,
    weight_output_stride: tl.tensor,
    scale: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    W_FP32: tl.constexpr,
) -> tl.tensor:
    """Load a per-head weight tile, scaling FP32 parameters before BF16 rounding."""
    w = tl.load(
        weights
        + h * weight_head_stride
        + rows[:, None] * weight_input_stride
        + cols[None, :] * weight_output_stride
    )
    if W_FP32:
        w = (w * scale).to(tl.bfloat16)
    return w


@triton.jit(do_not_specialize=["num_blocks", "tokens_per_block"])
def project_and_mean_kernel(
    input_blocks: tl.tensor,
    valid_rows: tl.tensor,
    first_weight: tl.tensor,
    second_weight: tl.tensor,
    features: tl.tensor,
    input_block_stride: tl.tensor,
    input_token_stride: tl.tensor,
    input_head_stride: tl.tensor,
    input_feature_stride: tl.tensor,
    mask_block_stride: tl.tensor,
    mask_token_stride: tl.tensor,
    first_weight_head_stride: tl.tensor,
    first_weight_input_stride: tl.tensor,
    first_weight_output_stride: tl.tensor,
    second_weight_head_stride: tl.tensor,
    second_weight_input_stride: tl.tensor,
    second_weight_output_stride: tl.tensor,
    output_block_stride: tl.tensor,
    output_head_stride: tl.tensor,
    output_feature_stride: tl.tensor,
    num_blocks: tl.tensor,
    tokens_per_block: tl.tensor,
    scale: tl.tensor,
    weight_scale: tl.tensor,
    MB: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    TPB: tl.constexpr,
    W_FP32: tl.constexpr,
    GATHER: tl.constexpr = False,
    gather_indices: tl.tensor | None = None,
    gathered_tokens: tl.tensor | None = None,
    gathered_block_stride: tl.tensor = 0,
    gathered_token_stride: tl.tensor = 0,
    gathered_head_stride: tl.tensor = 0,
    TF32_OUT: tl.constexpr = False,
) -> None:
    """Project tokens and reduce valid rows to one mean per block and head."""
    c0 = tl.program_id(0).to(tl.int64) * TPB
    h = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, MB)
    rmask = rows < tokens_per_block
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    # the weights once per program, TPB tiles each with the same per-tile ops
    input_weight = _load_weight_tile(
        first_weight,
        h,
        first_weight_head_stride,
        first_weight_input_stride,
        first_weight_output_stride,
        weight_scale,
        d,
        hid,
        W_FP32,
    )
    output_weight = _load_weight_tile(
        second_weight,
        h,
        second_weight_head_stride,
        second_weight_input_stride,
        second_weight_output_stride,
        weight_scale,
        hid,
        r,
        W_FP32,
    )
    for i in range(TPB):
        c = c0 + i
        if c < num_blocks:
            if GATHER:
                tok = tl.load(
                    gather_indices + c * tokens_per_block + rows, mask=rmask, other=0
                )
                q = tl.load(
                    input_blocks
                    + tok[:, None] * input_token_stride
                    + h * input_head_stride
                    + d[None, :] * input_feature_stride,
                    mask=rmask[:, None],
                    other=0.0,
                )  # [MB, D] bf16
                tl.store(
                    gathered_tokens
                    + c * gathered_block_stride
                    + h * gathered_head_stride
                    + rows[:, None] * gathered_token_stride
                    + d[None, :],
                    q,
                    mask=rmask[:, None],
                )
            else:
                q = tl.load(
                    input_blocks
                    + c * input_block_stride
                    + h * input_head_stride
                    + rows[:, None] * input_token_stride
                    + d[None, :] * input_feature_stride,
                    mask=rmask[:, None],
                    other=0.0,
                )  # [MB, D] bf16
            # relu commutes with the bf16 rounding; the bf16 cast is where the
            # eager einsum rounds its output.
            x = tl.maximum(tl.dot(q, input_weight), 0.0).to(tl.bfloat16)  # [MB, HID]
            y = (
                tl.dot(x, output_weight).to(tl.bfloat16).to(tl.float32) * scale
            )  # [MB, R]
            y = tl.maximum(y, 0.0)
            v = tl.load(
                valid_rows + c * mask_block_stride + rows * mask_token_stride,
                mask=rmask,
                other=0,
            ).to(tl.float32)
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
                features
                + c * output_block_stride
                + h * output_head_stride
                + r * output_feature_stride,
                a.to(features.dtype.element_ty),
            )


@triton.jit(do_not_specialize=["num_tokens"])
def project_tokens_kernel(
    input_tokens: tl.tensor,
    first_weight: tl.tensor,
    second_weight: tl.tensor,
    features: tl.tensor,
    row_maxima: tl.tensor,
    input_token_stride: tl.tensor,
    input_head_stride: tl.tensor,
    input_feature_stride: tl.tensor,
    first_weight_head_stride: tl.tensor,
    first_weight_input_stride: tl.tensor,
    first_weight_output_stride: tl.tensor,
    second_weight_head_stride: tl.tensor,
    second_weight_input_stride: tl.tensor,
    second_weight_output_stride: tl.tensor,
    output_token_stride: tl.tensor,
    output_head_stride: tl.tensor,
    output_feature_stride: tl.tensor,
    num_tokens: tl.tensor,
    weight_scale: tl.tensor,
    BS: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    NBLK: tl.constexpr,
    W_FP32: tl.constexpr,
    AMAX: tl.constexpr,
) -> None:
    """Project tokens per head and optionally return their maximum features."""
    s0 = tl.program_id(0).to(tl.int64) * (BS * NBLK)
    h = tl.program_id(1).to(tl.int64)
    H = tl.num_programs(1)
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    input_weight = _load_weight_tile(
        first_weight,
        h,
        first_weight_head_stride,
        first_weight_input_stride,
        first_weight_output_stride,
        weight_scale,
        d,
        hid,
        W_FP32,
    )
    output_weight = _load_weight_tile(
        second_weight,
        h,
        second_weight_head_stride,
        second_weight_input_stride,
        second_weight_output_stride,
        weight_scale,
        hid,
        r,
        W_FP32,
    )
    for i in range(NBLK):
        rows = s0 + i * BS + tl.arange(0, BS)
        rmask = rows < num_tokens
        k = tl.load(
            input_tokens
            + h * input_head_stride
            + rows[:, None] * input_token_stride
            + d[None, :] * input_feature_stride,
            mask=rmask[:, None],
            other=0.0,
        )  # [BS, D] bf16
        x = tl.maximum(tl.dot(k, input_weight), 0.0).to(tl.bfloat16)
        y = tl.maximum(tl.dot(x, output_weight).to(tl.bfloat16).to(tl.float32), 0.0)
        tl.store(
            features
            + h * output_head_stride
            + rows[:, None] * output_token_stride
            + r[None, :] * output_feature_stride,
            y.to(features.dtype.element_ty),
            mask=rmask[:, None],
        )
        if AMAX:
            # the row's max feature (the u8 quantizer's block scales): y is
            # bf16-valued, so the max of the stored features whatever out_dtype
            tl.store(row_maxima + rows * H + h, tl.max(y, axis=1), mask=rmask)


@triton.jit(do_not_specialize=["num_blocks", "tokens_per_block", "tiles_per_prog"])
def project_and_mean_weight_grad_kernel(
    input_blocks: tl.tensor,
    valid_rows: tl.tensor,
    first_weight: tl.tensor,
    second_weight: tl.tensor,
    feature_grad: tl.tensor,
    first_weight_partials: tl.tensor,
    second_weight_partials: tl.tensor,
    input_block_stride: tl.tensor,
    input_token_stride: tl.tensor,
    input_head_stride: tl.tensor,
    input_feature_stride: tl.tensor,
    mask_block_stride: tl.tensor,
    mask_token_stride: tl.tensor,
    first_weight_head_stride: tl.tensor,
    first_weight_input_stride: tl.tensor,
    first_weight_output_stride: tl.tensor,
    second_weight_head_stride: tl.tensor,
    second_weight_input_stride: tl.tensor,
    second_weight_output_stride: tl.tensor,
    grad_block_stride: tl.tensor,
    grad_head_stride: tl.tensor,
    grad_feature_stride: tl.tensor,
    num_blocks: tl.tensor,
    tokens_per_block: tl.tensor,
    scale: tl.tensor,
    tiles_per_prog: tl.tensor,
    group_layout: tl.tensor | None,
    WHICH: tl.constexpr,  # 1: accumulate dW1; 2: dW2
    MB: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
    HB: tl.constexpr,  # dW1 hidden columns per program (grid axis 2)
) -> None:
    """Compute partial weight gradients for masked mean projections."""
    pid = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    subtiles: tl.constexpr = HID // HB
    group = (tl.program_id(2) // subtiles).to(tl.int64)
    if group_layout is not None:
        row_count = tl.load(group_layout + 4 * group)
        tiles_per_prog = tl.load(group_layout + 4 * group + 1)
    else:
        row_count = num_blocks
    first = (
        tl.load(group_layout + 4 * group + 2).to(tl.int64)
        if group_layout is not None
        else group * num_blocks
    )
    input_blocks += first * input_block_stride
    valid_rows += first * mask_block_stride
    feature_grad += first * grad_block_stride
    rows = tl.arange(0, MB)
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    input_weight = tl.load(
        first_weight
        + h * first_weight_head_stride
        + d[:, None] * first_weight_input_stride
        + hid[None, :] * first_weight_output_stride
    )
    output_weight = tl.load(
        second_weight
        + h * second_weight_head_stride
        + hid[:, None] * second_weight_input_stride
        + r[None, :] * second_weight_output_stride
    )
    if WHICH == 1:
        if HB == HID:
            hidb = hid
            w2t = tl.trans(output_weight)
        else:
            # Blackwell: four 128-column MMA results do not fit in the
            # 512-column TMEM, so each program owns HB columns of dW1 and
            # recomputes its slice of x1.
            hidb = (tl.program_id(2) % subtiles) * HB + tl.arange(0, HB)
            w1b = tl.load(
                first_weight
                + h * first_weight_head_stride
                + d[:, None] * first_weight_input_stride
                + hidb[None, :] * first_weight_output_stride
            )
            w2t = tl.load(
                second_weight
                + h * second_weight_head_stride
                + hidb[None, :] * second_weight_input_stride
                + r[:, None] * second_weight_output_stride
            )  # [R, HB]
        acc = tl.zeros([D, HB], tl.float32)
    else:
        acc = tl.zeros([HID, R], tl.float32)
    for t in range(tiles_per_prog):
        c = pid * tiles_per_prog + t
        cmask = c < row_count
        rmask = (rows < tokens_per_block) & cmask
        q = tl.load(
            input_blocks
            + c * input_block_stride
            + h * input_head_stride
            + rows[:, None] * input_token_stride
            + d[None, :] * input_feature_stride,
            mask=rmask[:, None],
            other=0.0,
        )  # [MB, D] bf16
        x1 = tl.maximum(tl.dot(q, input_weight), 0.0).to(tl.bfloat16)  # [MB, HID]
        y = tl.dot(x1, output_weight).to(tl.bfloat16).to(tl.float32) * scale  # [MB, R]
        v = tl.load(
            valid_rows + c * mask_block_stride + rows * mask_token_stride,
            mask=rmask,
            other=0,
        ).to(tl.float32)
        cnt = tl.maximum(tl.sum(v, axis=0), 1.0)
        ga = tl.load(
            feature_grad
            + c * grad_block_stride
            + h * grad_head_stride
            + r * grad_feature_stride,
            mask=cmask & (r >= 0),
            other=0.0,
        )
        # mean backward: (feature_grad / cnt) broadcast over the rows, times valid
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
    base = ((group * tl.num_programs(0) + pid) * tl.num_programs(1) + h).to(tl.int64)
    if WHICH == 1:
        tl.store(
            first_weight_partials + base * (D * HID) + d[:, None] * HID + hidb[None, :],
            acc,
        )
    else:
        tl.store(
            second_weight_partials + base * (HID * R) + hid[:, None] * R + r[None, :],
            acc,
        )


@triton.jit(do_not_specialize=["num_tokens", "blocks_per_prog"])
def project_tokens_weight_grad_kernel(
    input_tokens: tl.tensor,
    first_weight: tl.tensor,
    second_weight: tl.tensor,
    feature_grad: tl.tensor,
    first_weight_partials: tl.tensor,
    second_weight_partials: tl.tensor,
    input_token_stride: tl.tensor,
    input_head_stride: tl.tensor,
    input_feature_stride: tl.tensor,
    first_weight_head_stride: tl.tensor,
    first_weight_input_stride: tl.tensor,
    first_weight_output_stride: tl.tensor,
    second_weight_head_stride: tl.tensor,
    second_weight_input_stride: tl.tensor,
    second_weight_output_stride: tl.tensor,
    grad_token_stride: tl.tensor,
    grad_group_stride: tl.tensor,
    grad_group_head_stride: tl.tensor,
    grad_feature_stride: tl.tensor,
    num_tokens: tl.tensor,
    blocks_per_prog: tl.tensor,
    group_layout: tl.tensor | None,
    HPG: tl.constexpr,  # query heads per group: head h -> (h // HPG, h % HPG)
    WHICH: tl.constexpr,  # 0: both gradients; 1: dW1; 2: dW2
    BS: tl.constexpr,
    D: tl.constexpr,
    HID: tl.constexpr,
    R: tl.constexpr,
) -> None:
    """Compute partial weight gradients for per-token projections."""
    pid = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    group = tl.program_id(2).to(tl.int64)
    if group_layout is not None:
        rows_in_group = tl.load(group_layout + 4 * group)
        blocks_per_prog = tl.load(group_layout + 4 * group + 1)
    else:
        rows_in_group = num_tokens
    first = (
        tl.load(group_layout + 4 * group + 2).to(tl.int64)
        if group_layout is not None
        else group * num_tokens
    )
    input_tokens += first * input_token_stride
    feature_grad += first * grad_token_stride
    g_off = (h // HPG) * grad_group_stride + (h % HPG) * grad_group_head_stride
    d = tl.arange(0, D)
    hid = tl.arange(0, HID)
    r = tl.arange(0, R)
    input_weight = tl.load(
        first_weight
        + h * first_weight_head_stride
        + d[:, None] * first_weight_input_stride
        + hid[None, :] * first_weight_output_stride
    )
    output_weight = tl.load(
        second_weight
        + h * second_weight_head_stride
        + hid[:, None] * second_weight_input_stride
        + r[None, :] * second_weight_output_stride
    )
    if WHICH != 2:
        w2t = tl.trans(output_weight)  # [R, HID]
        dw1 = tl.zeros([D, HID], tl.float32)
    if WHICH != 1:
        dw2 = tl.zeros([HID, R], tl.float32)
    for b in range(blocks_per_prog):
        rows = (pid * blocks_per_prog + b) * BS + tl.arange(0, BS)
        rmask = rows < rows_in_group
        k = tl.load(
            input_tokens
            + h * input_head_stride
            + rows[:, None] * input_token_stride
            + d[None, :] * input_feature_stride,
            mask=rmask[:, None],
            other=0.0,
        )  # [BS, D] bf16
        x1 = tl.maximum(tl.dot(k, input_weight), 0.0).to(tl.bfloat16)  # [BS, HID]
        y = tl.dot(x1, output_weight).to(tl.bfloat16)  # [BS, R]
        g = tl.load(
            feature_grad
            + g_off
            + rows[:, None] * grad_token_stride
            + r[None, :] * grad_feature_stride,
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
    base = ((group * tl.num_programs(0) + pid) * tl.num_programs(1) + h).to(tl.int64)
    if WHICH != 2:
        tl.store(
            first_weight_partials + base * (D * HID) + d[:, None] * HID + hid[None, :],
            dw1,
        )
    if WHICH != 1:
        tl.store(
            second_weight_partials + base * (HID * R) + hid[:, None] * R + r[None, :],
            dw2,
        )


@triton.jit(do_not_specialize=["num_partials"])
def reduce_weight_grad_partials_kernel(
    partial1: tl.tensor,
    partial2: tl.tensor,
    grad1: tl.tensor,
    grad2: tl.tensor,
    layout: tl.tensor,
    width1: tl.tensor,
    width2: tl.tensor,
    num_partials: tl.tensor,
    REDUCE: tl.constexpr,
    COLS: tl.constexpr,
) -> None:
    """Reduce the active partials for each group's two weight gradients."""
    group = tl.program_id(1)
    tile = tl.program_id(0)
    # Each weight has an independent output shape.
    first_tiles = tl.cdiv(width1, COLS)
    if tile < first_tiles:
        source, dest, width = partial1, grad1, width1
    else:
        source, dest, width = partial2, grad2, width2
        tile -= first_tiles
    active = tl.load(layout + 4 * group + 3)
    parts = tl.arange(0, REDUCE)
    cols = tile * COLS + tl.arange(0, COLS)
    offset = (group.to(tl.int64) * num_partials + parts)[:, None] * width + cols[
        None, :
    ]
    values = tl.load(
        source + offset, (parts[:, None] < active) & (cols[None, :] < width), other=0.0
    )
    rounded = tl.sum(values, 0).to(tl.bfloat16).to(tl.float32)
    tl.store(dest + group.to(tl.int64) * width + cols, rounded, cols < width)
