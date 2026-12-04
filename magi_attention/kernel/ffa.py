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

"""Native FFA implementation selection for a CUDA device."""

from typing import Literal

import torch

from magi_attention import env
from magi_attention.common.enum import FFABackend
from magi_attention.utils.arch import get_dev_cap_num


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
