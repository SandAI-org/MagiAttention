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

"""C11 shared-library backend for hierarchical dispatch.

Python converts scalar buffers and handles generic numeric validation. Native
preparation validates builtin workloads, converts attention ranges and prepares
exact integer affinity groups. The library sweeps and coalesces dependency
intervals, retains compact bitsets, and owns placement, scoring and global repair.
The library is compiled when building the package and loaded on first use.
"""

from __future__ import annotations

import ctypes
import sys
import sysconfig
from array import array
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .dispatch_solver import HierarchicalDispatchAlg
    from .hierarchical import HierarchicalDispatchData

_PHASES = (
    "dependency_index",
    "node_init",
    "node_place",
    "rank_init",
    "rank_place",
    "repair",
    "native_total",
)


class _DependencySweep(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int),
        ("owners", ctypes.POINTER(ctypes.c_int32)),
        ("shifts", ctypes.POINTER(ctypes.c_int32)),
        ("lengths", ctypes.POINTER(ctypes.c_int64)),
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bits", ctypes.POINTER(ctypes.c_uint64)),
    ]


@lru_cache(maxsize=1)
def load_native() -> ctypes.CDLL:
    """Load the installed C library; runtime never invokes a compiler."""
    if sys.platform != "linux" or sys.byteorder != "little":
        raise RuntimeError("hierarchical dispatch requires little-endian Linux")
    library = Path(__file__).with_name(
        "_hierarchical" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    try:
        lib = ctypes.CDLL(str(library))
    except OSError as exc:
        raise RuntimeError(
            f"cannot load hierarchical C library at {library}; "
            "install a compatible MagiAttention wheel or rebuild from source with "
            "`pip install -e .` (requires a C11 compiler)"
        ) from exc
    lib.ma_hierarchical_abi.argtypes = []
    lib.ma_hierarchical_abi.restype = ctypes.c_int
    if lib.ma_hierarchical_abi() != 3:
        raise RuntimeError("incompatible hierarchical C backend ABI")
    i32 = ctypes.POINTER(ctypes.c_int32)
    i64 = ctypes.POINTER(ctypes.c_int64)
    u64 = ctypes.POINTER(ctypes.c_uint64)
    fp64 = ctypes.POINTER(ctypes.c_double)
    lib.ma_hierarchical_solve.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        fp64,
        ctypes.c_int,
        i32,
        i64,
        i64,
        u64,
        ctypes.c_int,
        i64,
        i32,
        i32,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        i32,
        i32,
        fp64,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_int,
        i32,
    ]
    lib.ma_hierarchical_solve.restype = ctypes.c_int
    lib.ma_dependency_sweep.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        i64,
        i64,
        i32,
        i32,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_int,
    ]
    lib.ma_dependency_sweep.restype = ctypes.POINTER(_DependencySweep)
    lib.ma_dependency_free.argtypes = [ctypes.POINTER(_DependencySweep)]
    lib.ma_dependency_free.restype = None
    return lib


def _pointer(
    values: array,
    scalar: type[ctypes.c_int32] | type[ctypes.c_int64] | type[ctypes.c_double],
):
    if not values:
        return (scalar * 1)()
    return (scalar * len(values)).from_buffer(values)


class DependencyBuffer:
    """Own a compact native dependency buffer until the solve finishes."""

    def __init__(self, lib: ctypes.CDLL, pointer) -> None:
        self.lib = lib
        self.pointer = pointer

    def __len__(self) -> int:
        return self.pointer.contents.count

    def close(self) -> None:
        if self.pointer:
            self.lib.ma_dependency_free(self.pointer)
            self.pointer = None

    def __del__(self) -> None:
        self.close()


def solve_prepared(
    workloads: list[float],
    pieces: DependencyBuffer,
    groups: Sequence[Sequence[int]] | tuple[bytes, bytes],
    supply_order: list[int] | bytes,
    ranks: int,
    alg: HierarchicalDispatchAlg,
) -> tuple[list[list[int]], dict[str, float]]:
    """Marshal validated geometry once; no Python callbacks from the solver."""
    n = len(workloads)
    if n > 2**31 - 64 or len(pieces) > 2**31 - 64 or len(groups) > 2**31 - 64:
        raise ValueError("native hierarchical dispatch dimensions exceed int32")
    if alg.max_refinement_steps > 2**31 - 1:
        raise ValueError("native refinement budget exceeds int32")
    if array("i").itemsize != 4 or array("q").itemsize != 8:
        raise RuntimeError("unsupported native integer array representation")
    lib = load_native()
    weights = array("d", workloads)
    sweep = pieces.pointer.contents
    owner_pointer, length_pointer = sweep.owners, sweep.lengths
    offset_pointer, bit_pointer, shifts = sweep.offsets, sweep.bits, sweep.shifts
    if isinstance(supply_order, bytes):
        group_offsets, group_jobs, order = array("q"), array("i"), array("i")
        packed_groups = cast(tuple[bytes, bytes], groups)
        group_offsets.frombytes(packed_groups[0])
        group_jobs.frombytes(packed_groups[1])
        order.frombytes(supply_order)
    else:
        group_offsets, group_jobs = array("q", [0]), array("i")
        for group in groups:
            group_jobs.extend(group)
            group_offsets.append(len(group_jobs))
        order = array("i", supply_order)
    partitions = array("i", [0]) * n
    part_offsets = array("i", [0]) * (ranks + 1)
    timings = (ctypes.c_double * len(_PHASES))()
    error = ctypes.create_string_buffer(1024)
    intra = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.intra_domain_bandwidth_gbps * 1e9
    )
    cross = alg.cost_model.kv_bytes_per_token / (
        alg.cost_model.cross_domain_bandwidth_gbps * 1e9
    )
    status = lib.ma_hierarchical_solve(
        n,
        ranks,
        alg.domain_size,
        _pointer(weights, ctypes.c_double),
        len(pieces),
        owner_pointer,
        length_pointer,
        offset_pointer,
        bit_pointer,
        len(group_offsets) - 1,
        _pointer(group_offsets, ctypes.c_int64),
        _pointer(group_jobs, ctypes.c_int32),
        _pointer(order, ctypes.c_int32),
        alg.max_refinement_steps,
        alg.repair_threshold,
        intra,
        cross,
        _pointer(partitions, ctypes.c_int32),
        _pointer(part_offsets, ctypes.c_int32),
        timings,
        error,
        len(error),
        shifts,
    )
    if status:
        message = error.value.decode("utf-8", errors="replace")
        if "traffic exceeds int64" in message:
            raise ValueError(message)
        raise RuntimeError(message)
    result = [
        partitions[part_offsets[r] : part_offsets[r + 1]].tolist() for r in range(ranks)
    ]
    return result, dict(zip(_PHASES, timings))


def dependency_buffer(
    data: HierarchicalDispatchData, *, equal_tokens: bool = False
) -> DependencyBuffer:
    """Sweep generic half-open attention ranges in C, preserving piece order."""
    from . import _hierarchical

    lib = load_native()
    address = _hierarchical.prepare_dependencies(
        len(data.jobs), data.job_attention_specs, equal_tokens
    )
    result = ctypes.cast(address, ctypes.POINTER(_DependencySweep))
    return DependencyBuffer(lib, result)


def dependency_pieces(data: HierarchicalDispatchData) -> list[tuple[int, int, int]]:
    """Materialize the compact native buffer for diagnostics and comparison."""
    buffer = dependency_buffer(data)
    try:
        sweep = buffer.pointer.contents
        if not sweep.count:
            return []
        size = sweep.offsets[sweep.count] * 8
        raw = (ctypes.c_ubyte * size).from_address(
            ctypes.addressof(sweep.bits.contents)
        )
        view = memoryview(raw).cast("B")
        pieces: dict[tuple[int, int], int] = {}
        for i in range(sweep.count):
            consumers = int.from_bytes(
                view[sweep.offsets[i] * 8 : sweep.offsets[i + 1] * 8], "little"
            )
            consumers <<= sweep.shifts[i]
            key = (sweep.owners[i], consumers)
            pieces[key] = pieces.get(key, 0) + sweep.lengths[i]
        return [(owner, needed, length) for (owner, needed), length in pieces.items()]
    finally:
        buffer.close()
