# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Precision policy for scheduled MSA projection activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

MsaOperand = Literal["q", "k", "v", "shared_kv", "index_q", "index_k", "output"]


@dataclass(frozen=True, slots=True)
class MsaPrecisionTensor:
    """A compact forward payload paired with its projection autograd edge."""

    anchor: torch.Tensor
    payload: torch.Tensor

    def __post_init__(self) -> None:
        if self.anchor is self.payload:
            return
        if self.anchor.shape != self.payload.shape:
            raise ValueError("MSA precision anchor and payload shapes must match")
        if self.anchor.device != self.payload.device:
            raise ValueError("MSA precision anchor and payload devices must match")


class MsaPrecisionAdapter:
    """No-op BF16 policy; model integrations may override QAT behavior."""

    def quant(self, tensor: torch.Tensor, operand: MsaOperand) -> MsaPrecisionTensor:
        del operand
        return MsaPrecisionTensor(anchor=tensor, payload=tensor)

    def dequant(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def adapt_sparse_bwd_kwargs(
        self,
        kwargs: dict[str, object],
        *,
        q: torch.Tensor,
        kv: torch.Tensor,
    ) -> dict[str, object]:
        """Apply precision policy to the stable sparse-backward contract."""

        del q, kv
        return kwargs


DEFAULT_MSA_PRECISION_ADAPTER = MsaPrecisionAdapter()


__all__ = [
    "DEFAULT_MSA_PRECISION_ADAPTER",
    "MsaOperand",
    "MsaPrecisionAdapter",
    "MsaPrecisionTensor",
]
