# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""MSA kernel backends: shared protocol/registry plus one module per backend.

Importing this package registers the built-in backends.
"""

from ..types import MsaKernelBackend
from .base import (
    IndexerBackend,
    KlBackend,
    MsaBackend,
    MsaBackendState,
    SparseAttentionBackend,
    get_msa_backend,
    register_msa_backend,
)
from .msa_v1 import MSAv1Property
from .msa_v2 import MSAv2Property

_BACKEND_PROPERTIES: dict[
    MsaKernelBackend,
    type[MSAv1Property] | type[MSAv2Property],
] = {
    MsaKernelBackend.MSAV1: MSAv1Property,
    MsaKernelBackend.MSAV2: MSAv2Property,
}


def get_msa_backend_property(
    name: MsaKernelBackend,
) -> type[MSAv1Property] | type[MSAv2Property]:
    return _BACKEND_PROPERTIES[name]


__all__ = [
    "IndexerBackend",
    "KlBackend",
    "MSAv1Property",
    "MSAv2Property",
    "MsaBackend",
    "MsaBackendState",
    "SparseAttentionBackend",
    "get_msa_backend",
    "get_msa_backend_property",
    "register_msa_backend",
]
