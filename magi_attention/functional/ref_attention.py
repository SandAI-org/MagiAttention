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

"""Torch reference attention operators."""

import torch


def packed_index_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_map: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed indexed GQA reference: gather selected KV, then SDPA in fp32.

    q          [q_rows, q_tile, hd]
    k / v      [sk, 1, hd]
    index_map  [1, q_rows, topk]  (``-1`` = pad)

    ``S = Q @ K^T * scale + bias``, ``LSE = logsumexp(S)``,
    ``P = exp(S - LSE)``, ``O = P @ V``.
    """
    assert k.shape[1] == v.shape[1] == 1 and index_map.shape[0] == 1

    idx = index_map[0]
    sk = k.shape[0]
    valid = (idx >= 0) & (idx < sk)
    safe = idx.long().clamp(0, max(sk - 1, 0))
    qf = q.float()
    kf = k[safe, 0].float()
    vf = v[safe, 0].float()

    attn_bias = torch.zeros(
        qf.shape[0], 1, idx.shape[-1], dtype=qf.dtype, device=q.device
    )
    attn_bias.masked_fill_(~valid[:, None, :], float("-inf"))

    attn_weight = qf @ kf.transpose(-2, -1) * softmax_scale
    attn_weight = attn_weight + attn_bias
    lse = attn_weight.logsumexp(dim=-1, keepdim=True)
    attn_weight = torch.exp(attn_weight - lse)
    attn_weight = attn_weight.masked_fill(~valid[:, None, :], 0)
    out = attn_weight @ vf
    return out.to(q.dtype).contiguous(), lse.squeeze(-1).contiguous()
