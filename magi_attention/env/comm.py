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

"""Communication-related environment variables for magi_attention."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from magi_attention.env import ffa as ffa_env
from magi_attention.env import general as general_env

if TYPE_CHECKING:
    from magi_attention.common.enum import NativeGrpCollImpl

__all__ = [
    "is_hierarchical_comm_enable",
    "is_force_stage_by_stage_enable",
    "ffa_fwd_sm_margin_save_for_comm",
    "ffa_bwd_sm_margin_save_for_comm",
    "is_qo_comm_enable",
    "is_fwd_high_precision_reduce_enable",
    "is_bwd_high_precision_reduce_enable",
    "native_grpcoll_impl",
    "is_native_grpcoll_enable",
    "grpcoll_symm_debug_wait_timeout_ms",
    "dsink_all_reduce_op",
]


def is_force_stage_by_stage_enable() -> bool:
    """Force stage-by-stage remote prefetch in attention forward and backward.

    Set ``MAGI_ATTENTION_FORCE_STAGE_BY_STAGE=1`` to fetch only the next
    remote stage before computing the current stage. Defaults to ``0``.
    This does not disable mandatory stage-by-stage prefetch for native
    grpcoll or ``CUDA_DEVICE_MAX_CONNECTIONS=1``.
    Keep this value consistent across CP ranks and throughout each call.
    """
    return os.environ.get("MAGI_ATTENTION_FORCE_STAGE_BY_STAGE", "0") == "1"


def is_hierarchical_comm_enable() -> bool:
    """
    Toggle this env variable to ``1`` to enable hierarchical group-collective comm
    within 2-dim cp group (inter_node group + intra_node group)

    Default value is ``0``

    NOTE: this is for now a temporary solution to reduce the redundant inter-node comm
    and might be removed or updated in the future
    """
    return os.environ.get("MAGI_ATTENTION_HIERARCHICAL_COMM", "0") == "1"


def ffa_fwd_sm_margin_save_for_comm() -> int:
    """
    Set the value of this env variable to control
    the number of SMs of the ffa forward kernel saved for comm kernels

    Default value is ``4`` if "CUDA_DEVICE_MAX_CONNECTIONS" > ``1``, otherwise ``0``
    """
    sm_margin = os.environ.get(ffa_env.FORWARD_SM_MARGIN, None)
    if sm_margin is None:
        max_connections = general_env.cuda_device_max_connections()
        sm_margin = "4" if max_connections > 1 else "0"
    return int(sm_margin)


def ffa_bwd_sm_margin_save_for_comm() -> int:
    """
    Set the value of this env variable to control
    the number of SMs of the ffa backward kernel saved for comm kernels

    Default value is ``4`` if "CUDA_DEVICE_MAX_CONNECTIONS" > ``1``, otherwise ``0``
    """
    sm_margin = os.environ.get(ffa_env.BACKWARD_SM_MARGIN, None)
    if sm_margin is None:
        max_connections = general_env.cuda_device_max_connections()
        sm_margin = "4" if max_connections > 1 else "0"
    return int(sm_margin)


def is_qo_comm_enable() -> bool:
    """
    Toggle this env variable to ``1`` to enable query/output communication,
    including fetching remote q (fwd), reducing partial out and lse (fwd),
    fetching remote q,o,lse,do (bwd), reducing partial dq (bwd),
    to eliminate the restriction that communication is limited solely to key/value

    Default value is ``0``

    NOTE: this feature is experimental and under active development for now
    and not compatible with many other features,
    thus please do NOT enable it unless you know exactly what you are doing
    """
    return os.environ.get("MAGI_ATTENTION_QO_COMM", "0") == "1"


def is_fwd_high_precision_reduce_enable() -> bool:
    """
    Toggle this env variable to ``1`` to enable high-precision (fp32) reduce
    for partial out during dist-attn forward
    to trade-off double comm overhead for increased precision and less dtype-cast overhead

    Default value is ``0``

    NOTE:
    1. inside the ffa forward kernel, we always use high-precision (fp32) accumulation
            for partial out

    2. we always use high-precision (fp32) lse everywhere

    3. this feature works for out only when enabling qo comm
    """
    return os.environ.get("MAGI_ATTENTION_FORWARD_HIGH_PRECISION_REDUCE", "0") == "1"


def is_bwd_high_precision_reduce_enable() -> bool:
    """
    Toggle this env variable to ``1`` to enable high-precision (fp32) reduce
    for partial dq,dk,dv during dist-attn backward
    to trade-off double comm overhead for increased precision and less dtype-cast overhead

    Default value is ``0``

    NOTE:
    1. inside the ffa backward kernel, we always use high-precision (fp32) accumulation
        for partial dq,dk,dv

    2. this feature works for dq only when enabling qo comm
    """
    return os.environ.get("MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE", "0") == "1"


def native_grpcoll_impl() -> NativeGrpCollImpl | None:
    """Resolve the active native group-collective implementation from ``MAGI_ATTENTION_NATIVE_GRPCOLL``.

    Valid values:
    - ``"0"`` or ``""`` (default when unset): disabled (returns ``None``).
    - ``"1"``: ``NativeGrpCollImpl.V1``.
    - ``"symm"``: ``NativeGrpCollImpl.SYMM``.

    Raises:
        ValueError: If ``MAGI_ATTENTION_NATIVE_GRPCOLL`` is set to an unknown value.
    """
    from magi_attention.common.enum import NativeGrpCollImpl

    impl_map: dict[str, NativeGrpCollImpl | None] = {
        "": None,
        "0": None,
        NativeGrpCollImpl.V1.value: NativeGrpCollImpl.V1,
        NativeGrpCollImpl.SYMM.value: NativeGrpCollImpl.SYMM,
    }
    raw = os.environ.get("MAGI_ATTENTION_NATIVE_GRPCOLL", "0")
    if raw not in impl_map:
        raise ValueError(
            f"Invalid MAGI_ATTENTION_NATIVE_GRPCOLL={raw!r}; "
            "expected one of '', '0', '1', or 'symm'."
        )
    return impl_map[raw]


def is_native_grpcoll_enable() -> bool:
    """Return whether any native group-collective implementation (``"1"`` or ``"symm"``) is enabled."""
    return native_grpcoll_impl() is not None


_MAX_DEBUG_WAIT_TIMEOUT_MS = ((1 << 64) - 1) // 1_000_000


def grpcoll_symm_debug_wait_timeout_ms() -> int:
    """Return the watchdog timeout in milliseconds from ``MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS``.

    Defaults to ``0`` (disabled). Must be a base-10 integer string in ``[0, 18446744073709]``
    with no surrounding whitespace.

    Raises:
        ValueError: If ``MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS`` is out of range or not a clean integer.
    """
    raw = os.environ.get("MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS", None)
    if raw is None or raw == "0":
        return 0
    if not raw or raw != raw.strip():
        raise ValueError(
            "Invalid MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS="
            f"{raw!r}; expected a non-negative integer."
        )
    try:
        timeout_ms = int(raw, 10)
    except ValueError as exc:
        raise ValueError(
            "Invalid MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS="
            f"{raw!r}; expected a non-negative integer."
        ) from exc
    if timeout_ms < 0 or timeout_ms > _MAX_DEBUG_WAIT_TIMEOUT_MS:
        raise ValueError(
            "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS must be within "
            f"[0, {_MAX_DEBUG_WAIT_TIMEOUT_MS}], got {timeout_ms}."
        )
    return timeout_ms


def dsink_all_reduce_op() -> str:
    """
    Set the value of this env variable to control the all-reduce op
    for sink gradients within ``dist_attn_func`` when involving attention sink.

    Default value is ``none``. And options are within {``none``, ``sum``, ``avg``}.

    NOTE: When involving attention sink,
    for now we only accept global replicated sink tensor as input to feed into ``dist_attn_func``,
    and the gradients of sink in each cp rank are partial and requires to be sum-reduced across cp ranks.

    However, since sink tensor is learnable, it will be considered as a regular parameter in the model
    similar to ``bias`` in ``nn.Linear`` layer.

    So under some popular training frameworks, such as Megatron-LM, FSDP, the sum-reduction across cp ranks
    of the partial gradients of sink might be automatically applied within the whole ``dp x cp`` mesh.

    To avoid repeated reduction, we provide this environment variable
    to specify the all-reduce op for sink gradients within ``dist_attn_func``.

    Defaults to ``none`` to NOT apply any reduction to sink gradients by ``dist_attn_func`` and let the framework handle it.

    However, under the scenarios w/o any framework mechanism to reduce parameters across cp ranks,
    you have to specify this environment variable to ``sum``.

    And sometimes, ``avg`` might also be an option when you need to scale the sink gradients by ``1/cp``.
    """
    op = os.environ.get("MAGI_ATTENTION_DSINK_ALL_REDUCE_OP", "none")
    assert op in (
        "none",
        "sum",
        "avg",
    ), f"Invalid value of MAGI_ATTENTION_DSINK_ALL_REDUCE_OP: {op}"
    return op
