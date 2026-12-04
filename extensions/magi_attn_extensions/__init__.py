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

__all__: list[str] = []

try:
    from .fa2_interface_with_sink import (
        fa2_func_with_sink,
        fa2_kvpacked_func_with_sink,
        fa2_qkvpacked_func_with_sink,
        fa2_varlen_func_with_sink,
        fa2_varlen_kvpacked_func_with_sink,
        fa2_varlen_qkvpacked_func_with_sink,
    )

    __all__ += [
        "fa2_func_with_sink",
        "fa2_qkvpacked_func_with_sink",
        "fa2_kvpacked_func_with_sink",
        "fa2_varlen_func_with_sink",
        "fa2_varlen_qkvpacked_func_with_sink",
        "fa2_varlen_kvpacked_func_with_sink",
    ]
except ImportError:
    pass

try:
    from .fa4_interface_with_sink import fa4_func_with_sink, fa4_varlen_func_with_sink

    __all__ += ["fa4_func_with_sink", "fa4_varlen_func_with_sink"]
except ImportError:
    pass

try:
    from .fa3_interface_with_sink import (
        fa3_func_with_sink,
        fa3_qkvpacked_func_with_sink,
        fa3_varlen_func_with_sink,
    )

    __all__ += [
        "fa3_func_with_sink",
        "fa3_varlen_func_with_sink",
        "fa3_qkvpacked_func_with_sink",
    ]
except ImportError:
    pass

try:
    from .dsa_interface import dsa_attn_func  # noqa: F401

    __all__.append("dsa_attn_func")
except ImportError:
    pass

from .MSA import (
    DEFAULT_MSA_CHUNK_SIZE,
    DEFAULT_MSA_DISPATCH_CONFIG,
    DEFAULT_MSA_PRECISION_ADAPTER,
    MsaBackwardHandle,
    MsaConfig,
    MsaKernelBackend,
    MsaOperand,
    MsaPrecisionAdapter,
    MsaPrecisionTensor,
    MsaResult,
    MsaRuntimeKey,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    calc_msa,
    calc_msa_scheduled,
)
from .MSA import clear_cache as clear_msa_cache
from .MSA import dispatch as msa_dispatch
from .MSA import get_position_ids as get_msa_position_ids
from .MSA import make_magi_msa_key
from .MSA import undispatch as msa_undispatch

__all__ += [
    "DEFAULT_MSA_CHUNK_SIZE",
    "DEFAULT_MSA_DISPATCH_CONFIG",
    "DEFAULT_MSA_PRECISION_ADAPTER",
    "MsaBackwardHandle",
    "MsaConfig",
    "MsaKernelBackend",
    "MsaOperand",
    "MsaPrecisionAdapter",
    "MsaPrecisionTensor",
    "MsaResult",
    "MsaRuntimeKey",
    "MsaV1Inputs",
    "MsaV1ScheduleOps",
    "MsaV2Inputs",
    "MsaV2ScheduleOps",
    "calc_msa",
    "calc_msa_scheduled",
    "clear_msa_cache",
    "get_msa_position_ids",
    "make_magi_msa_key",
    "msa_dispatch",
    "msa_undispatch",
]

__version__ = "1.1.0"
