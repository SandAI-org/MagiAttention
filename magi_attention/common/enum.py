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

from enum import Enum
from typing import Literal, TypeAlias

import torch

GroupReduceOp: TypeAlias = Literal["sum", "avg", "lse"]

OutMaybeWithLSE: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]

AttnSinkLayout: TypeAlias = Literal["sh", "shd", "ssh"]
SinkGradReduceOp: TypeAlias = Literal["none", "sum", "avg"]
IndexerKernelBackend: TypeAlias = Literal["auto", "cutedsl", "triton"]


class AttnType(Enum):
    """The enum used to specify the type of attention calculation we support"""

    SELF_ATTN = "self_attn"
    CROSS_ATTN = "cross_attn"


class AttnRole(Enum):
    """The enum used to specify the tensor role in attention"""

    QUERY = "query"
    KEY = "key"
    VALUE = "value"


class AttnMaskType(Enum):
    """The enum used to specify the unit type of attention mask we support"""

    FULL = "full"
    CAUSAL = "causal"
    BICAUSAL = "bi_causal"
    INVCAUSAL = "inv_causal"

    _FROM_INT_MAP: dict[int, "AttnMaskType"]
    _TO_INT_MAP: dict["AttnMaskType", int]

    @classmethod
    def _lazy_init_from_int_map(cls) -> None:
        if "_FROM_INT_MAP" in cls.__dict__:
            return

        cls._FROM_INT_MAP = {
            0: cls.FULL,
            1: cls.CAUSAL,
            2: cls.INVCAUSAL,
            3: cls.BICAUSAL,
        }

    @classmethod
    def _lazy_init_to_int_map(cls) -> None:
        if "_TO_INT_MAP" in cls.__dict__:
            return

        cls._TO_INT_MAP = {
            cls.FULL: 0,
            cls.CAUSAL: 1,
            cls.INVCAUSAL: 2,
            cls.BICAUSAL: 3,
        }

    @classmethod
    def from_int_type(cls, int_type: int) -> "AttnMaskType":
        """Convert an integer to the corresponding AttnMaskType enum member.

        Args:
            int_type: Integer mask type (0=FULL, 1=CAUSAL, 2=INVCAUSAL, 3=BICAUSAL).

        Returns:
            The corresponding AttnMaskType enum member.
        """
        cls._lazy_init_from_int_map()
        return cls._FROM_INT_MAP[int_type]  # type: ignore[index]

    def to_int_type(self) -> int:
        """Convert this AttnMaskType to its integer representation.

        Returns:
            Integer mask type (0=FULL, 1=CAUSAL, 2=INVCAUSAL, 3=BICAUSAL).
        """
        self.__class__._lazy_init_to_int_map()
        return self._TO_INT_MAP[self]


class AttnOverlapMode(Enum):
    """The enum used to specify the overlap mode for multi-stage overlapping"""

    STATIC = "static"
    DYNAMIC = "dynamic"


class DispatchAlgType(Enum):
    """The enum used to specify the algorithm type for load-balanced dispatching"""

    LOWER_BOUND = "lower_bound"
    DYNAMIC_PROGRAMMING = "dynamic_programming"
    BINARY_SEARCH = "binary_search"
    MIN_HEAP = "min_heap"
    TOPP_HEAP = "topp_heap"
    BACKTRACKING_PRUNING = "backtracing_pruning"
    RANDOM_SELECT = "random_select"
    SEQUENTIAL_SELECT = "sequential_select"
    BATCH_TOPP_HEAP = "batch_topp_heap"
    SORTED_SEQUENTIAL_SELECT = "sorted_sequential_select"


class OverlapAlgType(Enum):
    """The enum used to specify the algorithm type for multi-stage overlapping"""

    UNIFORM = "uniform"
    GREEDY = "greedy"
    PIPELINE = "pipeline"


class DynamicAttnAlgType(Enum):
    """The enum used to specify the algorithm type for dynamic attn mask dispatching"""

    NON_COMMUNICATION_QO = "non_communication_qo"
    GREEDY_RANDOM_GRID = "greedy_random_grid"
    SIMPLEX_NETWORK_FLOW = "simplex_network_flow"
    FAST_SIMPLEX_NETWORK_FLOW = "fast_simplex_network_flow"
    BINARY_GREEDY = "binary_greedy"
    BINARY_GREEDY_PARALLEL = "binary_greedy_parallel"


class MagiAttentionKernelBackend(Enum):
    """The enum used to specify the kernel backend for attention computation"""

    FFA = "ffa"
    SDPA = "sdpa"
    SDPA_OL = "sdpa_ol"
    FA4 = "fa4"


class FFABackend(Enum):
    """Implementation of native Flex Flash Attention."""

    CUTEDSL = "cutedsl"
    CUTLASS = "cutlass"
    TRITON = "triton"

    @property
    def supports_out_lse_accumulation(self) -> bool:
        return self is FFABackend.CUTLASS

    @property
    def supports_bwd_pack_factor(self) -> bool:
        return self is FFABackend.CUTEDSL

    @property
    def requires_sorted_q_for_direct_store(self) -> bool:
        return self is FFABackend.CUTEDSL

    @property
    def prefers_fused_dkv_buffer(self) -> bool:
        return self is FFABackend.CUTLASS

    @property
    def uses_range_width_bounds(self) -> bool:
        return self is FFABackend.CUTEDSL


class MagiAttentionPrecision(Enum):
    """The enum used to specify the compute precision for attention.

    When set, input Q/K/V are cast to the specified dtype before computation,
    and the output is cast back to the original input dtype.
    """

    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"
    FP64 = "fp64"

    def to_torch_dtype(self) -> "torch.dtype":
        import torch

        return {
            MagiAttentionPrecision.BF16: torch.bfloat16,
            MagiAttentionPrecision.FP16: torch.float16,
            MagiAttentionPrecision.FP32: torch.float32,
            MagiAttentionPrecision.FP64: torch.float64,
        }[self]


class GrpCollBufferName(Enum):
    GroupCastDefault = "group_cast_default"
    GroupReduceDefault = "group_reduce_default"
    GroupCastQO = "group_cast_qo"
    GroupReduceQO = "group_reduce_qo"


class NativeGrpCollImpl(Enum):
    """The enum used to specify the native group-collective implementation."""

    V1 = "1"
    SYMM = "symm"
