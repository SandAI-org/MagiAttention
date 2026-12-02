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

"""Probability targets for selected-key attention."""
import torch

from magi_attention.kernel.triton.selection.target_mass import (
    triton_selected_target_mass,
)
from magi_attention.utils.arch import is_blackwell


@torch.no_grad
def selected_target_mass(
    q_cluster: torch.Tensor, valid: torch.Tensor, k: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """Sum selected-key probabilities over valid query tokens and heads."""
    if q_cluster.is_cuda and is_blackwell(q_cluster.device):
        # Importing the CuTeDSL backend validates its optional compiler installation.
        from magi_attention.kernel.cutedsl.selection.target_mass_sm100 import (
            selected_target_mass_sm100,
            selected_target_mass_sm100_supported,
        )

        if selected_target_mass_sm100_supported(q_cluster, k, idx):
            return selected_target_mass_sm100(q_cluster, valid, k, idx)
    return triton_selected_target_mass(q_cluster, valid, k, idx)


@torch.no_grad
def selected_key_distribution(
    q_cluster: torch.Tensor,  # [C, M, H, D]
    valid: torch.Tensor,  # [C, M] bool
    k: torch.Tensor,  # [S, H, D] or [S, G, D] (one KV head per group)
    idx: torch.Tensor,  # [C, G, K] int32 or int64
    chunk: int = 64,
) -> torch.Tensor:
    """Return normalized attention mass over selected keys per query cluster and KV group."""
    if q_cluster.is_cuda:
        out = selected_target_mass(q_cluster, valid, k, idx)
    else:
        out = selected_key_mass_reference(q_cluster, valid, k, idx, chunk)
    return out.div_(out.sum(dim=-1, keepdim=True).clamp_min_(1e-30))


@torch.no_grad
def selected_key_mass_reference(
    q_cluster: torch.Tensor,  # [C, M, H, D]
    valid: torch.Tensor,  # [C, M] bool
    k: torch.Tensor,  # [S, H, D] or [S, G, D] (one KV head per group)
    idx: torch.Tensor,  # [C, G, K] int32 or int64
    chunk: int = 64,
) -> torch.Tensor:
    """Sum selected-key softmax probabilities over valid queries and grouped heads."""
    C, M, H, D = q_cluster.shape
    S, Hk = k.shape[0], k.shape[1]
    G, K = idx.shape[1], idx.shape[2]
    hpg = H // G
    hk = Hk // G  # key heads per group: hpg (per-head keys) or 1 (shared)
    scale = D**-0.5
    kg = k.reshape(S, G, hk * D).transpose(0, 1).reshape(G * S, hk * D)
    qh = q_cluster.transpose(1, 2).reshape(C, G, hk, hpg // hk * M, D)
    offs = (torch.arange(G, device=k.device) * S).view(1, G, 1)
    vf = valid.to(torch.float32)
    out = torch.empty(C, G, K, dtype=torch.float32, device=q_cluster.device)
    for c0 in range(0, C, chunk):
        c1 = min(c0 + chunk, C)
        c = c1 - c0
        kc = kg.index_select(0, (idx[c0:c1] + offs).view(-1)).view(c * G, K, hk, D)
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
