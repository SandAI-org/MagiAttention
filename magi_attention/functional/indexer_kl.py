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

"""Build grouped attention targets and evaluate selected-key KL."""

from typing import Literal, TypeAlias

import torch

from magi_attention.kernel.cutedsl.selected_key_kl_target_sm100 import (
    selected_key_kl_target_sm100,
    supports_selected_key_kl_target_sm100,
)
from magi_attention.kernel.triton.indexer_kl import (
    fixed_width_kl,
    normalize_probability_rows_,
    selected_key_softmax_sums,
    varlen_kl,
)

KLTargetBackend: TypeAlias = Literal["auto", "cutedsl", "triton", "torch"]


@torch.no_grad
def build_selected_key_kl_target(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    *,
    backend: KLTargetBackend = "auto",
    normalize: bool = True,
    clusters_per_batch: int = 64,
    row_offsets: torch.Tensor | None = None,
    max_width: int | None = None,
    key_offsets: torch.Tensor | None = None,
    aligned_widths: bool = False,
) -> torch.Tensor:
    """Gather reference keys, apply softmax per query, and sum within each group.

    Args:
        queries: Query features of shape [clusters, query_tokens, query_heads, dim].
        valid_queries: Boolean query token mask of shape [clusters, query_tokens].
        keys: Key features of shape [keys, key_heads, dim].
        indices: Fixed-width [clusters, groups, selected_keys] key indices,
            or a flat array of indices when row_offsets is supplied.
        backend: Auto chooses a kernel by device and input layout.
        normalize: Divide each fixed-width row by its summed probability mass.
            Varlen targets return raw sums for normalization in the KL calculation.
        clusters_per_batch: Number of query clusters per batch in the Torch implementation.
        row_offsets: Cumulative offsets for the flat index rows, in cluster/group order.
        max_width: Maximum selected length across variable-length rows.
        key_offsets: Optional int32 base indices on the query device, one per flat row.
        aligned_widths: Promise that every variable-length row is a multiple of
            256 and every index is valid, allowing the kernel to skip bounds masks.

    Returns:
        FP32 targets in the same layout as indices. Rows with no valid queries
        have zero mass.
    """
    if (
        queries.ndim != 4
        or keys.ndim != 3
        or queries.shape[-1] != keys.shape[-1]
        or valid_queries.shape != queries.shape[:2]
        or valid_queries.dtype != torch.bool
    ):
        raise ValueError(
            "Mismatched query, key, or valid-query shapes for the KL target"
        )
    if indices.dtype not in (torch.int32, torch.int64) or any(
        t.device != queries.device for t in (keys, valid_queries, indices)
    ):
        raise ValueError("Expected integer key indices and inputs on the same device")

    if row_offsets is not None:
        if normalize:
            raise ValueError("Varlen KL targets require normalize=False")
        if max_width is None or max_width <= 0:
            raise ValueError("Expected a positive max_width for varlen KL targets")
        if key_offsets is not None and (
            key_offsets.shape != (row_offsets.numel() - 1,)
            or key_offsets.device != queries.device
            or key_offsets.dtype != torch.int32
            or not key_offsets.is_contiguous()
        ):
            raise ValueError("Expected one contiguous int32 key offset per KL row")
        if backend not in (
            "auto",
            "cutedsl",
        ) or not supports_selected_key_kl_target_sm100(
            queries, keys, indices, row_offsets=row_offsets
        ):
            raise ValueError(
                "Varlen KL targets require a supported Blackwell BF16 layout"
            )

        return selected_key_kl_target_sm100(
            queries,
            valid_queries,
            keys,
            indices.view(1, 1, -1),
            row_offsets=row_offsets,
            max_width=max_width,
            key_bases=key_offsets,
            aligned_widths=aligned_widths,
        ).view_as(indices)

    if max_width is not None or key_offsets is not None or aligned_widths:
        raise ValueError("Varlen target metadata requires row_offsets")
    if indices.ndim != 3 or indices.shape[0] != queries.shape[0]:
        raise ValueError(
            "Expected key indices of shape [clusters, groups, selected_keys]"
        )
    num_groups = indices.shape[1]
    if (
        not num_groups
        or queries.shape[2] % num_groups
        or keys.shape[1] not in (num_groups, queries.shape[2])
    ):
        raise ValueError("Expected one key head per group or per query head")

    if backend == "auto" and not queries.is_cuda:
        backend = "torch"
    match backend:
        case "torch":
            target = _reference_selected_key_softmax_sums(
                queries, valid_queries, keys, indices, clusters_per_batch
            )
        case "auto" | "cutedsl" | "triton":
            if not queries.is_cuda:
                raise ValueError(f"KL target backend {backend!r} needs CUDA tensors")
            if backend != "triton" and supports_selected_key_kl_target_sm100(
                queries, keys, indices
            ):
                target = selected_key_kl_target_sm100(
                    queries, valid_queries, keys, indices
                )
            elif backend == "cutedsl":
                raise ValueError(
                    "CuTeDSL KL target does not support this device or input layout"
                )
            else:
                target = selected_key_softmax_sums(
                    queries, valid_queries, keys, indices
                )
        case _:
            raise ValueError(f"Unsupported KL target backend {backend!r}")

    if normalize:
        target.div_(target.sum(dim=-1, keepdim=True).clamp_min_(1e-30))

    return target


def normalize_kl_target_(target: torch.Tensor) -> None:
    """Normalize each fixed-width target row in place. Zero rows stay zero."""
    if target.numel() == 0:
        return
    if (
        target.is_cuda
        and target.is_contiguous()
        and target.dtype == torch.float32
        and target.shape[-1] <= 65536
    ):
        normalize_probability_rows_(target)
    else:
        target.div_(target.sum(dim=-1, keepdim=True).clamp_min_(1e-30))


@torch.no_grad
def selected_kl_loss_and_score_grad(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    row_offsets: torch.Tensor | None = None,
    max_width: int | None = None,
    normalize_target: bool = False,
    out_score_grad: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute KL(target || softmax(logits)) and its derivative for each row.

    Args:
        logits: Selected logits, with keys in the last dimension or in flat
            storage for variable-length rows. Valid entries must be finite.
        target: Nonnegative probabilities or raw probability sums in the same layout.
        row_offsets: Cumulative boundaries of nonempty rows in flat CUDA storage.
        max_width: Maximum row width when row_offsets is given.
        normalize_target: Divide raw target values by their row sums.
        out_score_grad: Optional FP32 output matching logits. It may be the
            target tensor when the caller no longer needs the target values.

    Returns:
        Row losses and derivatives with respect to logits, before weighting
        the loss across rows. An all-zero target gives zero loss and gradient.
    """
    if logits.shape != target.shape or logits.device != target.device:
        raise ValueError("KL logits and target must have the same shape and device")
    if out_score_grad is not None and (
        out_score_grad.shape != logits.shape
        or out_score_grad.device != logits.device
        or out_score_grad.dtype != torch.float32
    ):
        raise ValueError("Expected a float32 score gradient output matching logits")

    contiguous_cuda = (
        logits.is_cuda
        and logits.is_contiguous()
        and target.is_contiguous()
        and target.dtype == torch.float32
        and (out_score_grad is None or out_score_grad.is_contiguous())
    )
    if row_offsets is not None:
        if (
            not contiguous_cuda
            or logits.ndim != 1
            or row_offsets.ndim != 1
            or row_offsets.numel() == 0
            or row_offsets.device != logits.device
            or row_offsets.dtype not in (torch.int32, torch.int64)
            or not row_offsets.is_contiguous()
            or max_width is None
            or max_width <= 0
        ):
            raise ValueError(
                "Expected contiguous varlen KL rows on CUDA and a positive max_width"
            )
        losses = logits.new_empty(row_offsets.numel() - 1, dtype=torch.float32)
        score_grad = (
            logits.new_empty(logits.shape, dtype=torch.float32)
            if out_score_grad is None
            else out_score_grad
        )
        if losses.numel():
            varlen_kl(
                logits,
                target,
                row_offsets,
                max_width,
                losses,
                score_grad,
                normalize_target=normalize_target,
            )

        return losses, score_grad

    if max_width is not None:
        raise ValueError("max_width requires row_offsets")
    if contiguous_cuda and logits.numel() > 0 and logits.shape[-1] <= 16384:
        losses = logits.new_empty(logits.shape[:-1], dtype=torch.float32)
        score_grad = (
            logits.new_empty(logits.shape, dtype=torch.float32)
            if out_score_grad is None
            else out_score_grad
        )
        fixed_width_kl(
            logits, target, losses, score_grad, normalize_target=normalize_target
        )

        return losses, score_grad

    p = (
        target / target.sum(dim=-1, keepdim=True).clamp_min_(1e-30)
        if normalize_target
        else target
    )
    logq = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    losses = (p * (torch.log(p.clamp_min(1e-30)) - logq)).sum(dim=-1)
    score_grad = logq.exp_().mul_(p.sum(dim=-1, keepdim=True)).sub_(p)
    if out_score_grad is not None:
        score_grad = out_score_grad.copy_(score_grad)

    return losses, score_grad


@torch.no_grad
def _reference_selected_key_softmax_sums(
    queries: torch.Tensor,
    valid_queries: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    clusters_per_batch: int = 64,
) -> torch.Tensor:
    """Reference probability sum over valid query tokens and grouped heads."""
    C, M, H, D = queries.shape
    S, Hk = keys.shape[0], keys.shape[1]
    G, K = indices.shape[1], indices.shape[2]
    hpg = H // G
    hk = Hk // G  # key heads per group: hpg (per-head keys) or 1 (shared)
    scale = D**-0.5
    kg = keys.reshape(S, G, hk * D).transpose(0, 1).reshape(G * S, hk * D)
    qh = queries.transpose(1, 2).reshape(C, G, hk, hpg // hk * M, D)
    offs = (torch.arange(G, device=keys.device) * S).view(1, G, 1)
    vf = valid_queries.to(torch.float32)
    out = torch.empty(C, G, K, dtype=torch.float32, device=queries.device)
    for c0 in range(0, C, clusters_per_batch):
        c1 = min(c0 + clusters_per_batch, C)
        c = c1 - c0
        kc = kg.index_select(0, (indices[c0:c1] + offs).view(-1)).view(c * G, K, hk, D)
        per_head = [
            torch.bmm(
                qh[c0:c1, :, j].reshape(c * G, -1, D), kc[:, :, j].transpose(1, 2)
            )
            for j in range(hk)
        ]
        logits = per_head[0] if hk == 1 else torch.stack(per_head, dim=1)
        p = logits.float().mul_(scale).softmax(dim=-1).view(c, G, hpg, M, K)
        p *= vf[c0:c1, None, None, :, None]
        out[c0:c1] = p.sum(dim=(2, 3))

    return out
