# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0.

"""Thin Python wrapper for the NCCL zero-CTA TorchBind runtime."""

from __future__ import annotations

import glob
import hashlib
import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from magi_attention.comm.work import GeneralWork, WorkWithPostProcessFn
from magi_attention.common.enum import GroupReduceOp

if TYPE_CHECKING:
    from magi_attention.meta.collection.comm_meta import ZeroCTACollectiveArg


_launch_lock = Lock()


def _source_content_hash(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    for path in paths:
        content = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()[:12]


def _nccl_include_and_library() -> tuple[str, str, str] | None:
    roots = [
        Path(value)
        for name in ("MAGI_NCCL_HOME", "NCCL_HOME")
        if (value := os.environ.get(name))
    ]
    roots.extend(Path(path) for path in sorted(glob.glob("/opt/nccl-*"), reverse=True))
    roots.extend((Path("/usr/local/cuda"), Path("/usr/local/cuda-13.0")))
    for root in roots:
        include = root / "include"
        library = root / "lib"
        if (include / "nccl.h").exists() and any(library.glob("libnccl.so*")):
            return str(include), str(library), str(root.resolve())
    return None


@lru_cache(maxsize=1)
def _get_extension():
    from torch.utils.cpp_extension import load

    source_dir = Path(__file__).with_name("zero_cta")
    source_files = tuple(
        source_dir / file
        for file in (
            "zero_cta_collective.cpp",
            "zero_cta_kernels.cu",
            "zero_cta_kernels.h",
        )
    )
    torch_include = Path(torch.__file__).resolve().parent / "include"
    internal_header = "torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp"
    if not (torch_include / internal_header).exists():
        raise RuntimeError("PyTorch does not provide NCCLSymmetricMemory.hpp")
    nccl = _nccl_include_and_library()
    if nccl is None:
        raise RuntimeError("set MAGI_NCCL_HOME to a NCCL build with RMA support")
    nccl_include, nccl_library, nccl_root = nccl
    cuda_include = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include"
    torch_version = torch.__version__.replace("+", "_").replace(".", "_")
    cuda_version = str(torch.version.cuda or "unknown").replace(".", "_")
    nccl_version = "_".join(str(part) for part in torch.cuda.nccl.version())
    root_id = hashlib.sha1(nccl_root.encode(), usedforsecurity=False).hexdigest()[:12]
    source_id = _source_content_hash(source_files)
    name = (
        f"magi_zero_cta_src{source_id}_{torch_version}_cuda{cuda_version}"
        f"_nccl{nccl_version}_root{root_id}"
    )
    aten_header = torch_include / "ATen" / "ATen.h"
    cxx_std = (
        "-std=c++20"
        if aten_header.is_file()
        and "C++20 or later" in aten_header.read_text(errors="ignore")
        else "-std=c++17"
    )
    load(
        name=name,
        sources=[str(path) for path in source_files[:2]],
        extra_cflags=["-O3", cxx_std, "-DUSE_NCCL=1", "-DUSE_C10D_NCCL=1"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-lineinfo"],
        extra_include_paths=[str(torch_include), nccl_include, str(cuda_include)],
        extra_ldflags=[
            f"-L{nccl_library}",
            "-lnccl",
            f"-L{Path(torch.__file__).resolve().parent / 'lib'}",
            "-ltorch_cuda",
            "-lc10_cuda",
            f"-Wl,-rpath,{nccl_library}",
        ],
        with_cuda=True,
        is_python_module=False,
        verbose=False,
    )
    return torch.ops.magi_zero_cta_full


def get_or_create_zero_cta_runtime(
    group: dist.ProcessGroup,
    max_per_peer_slot: int,
    nvl_domain_size: int,
    max_per_token_bytes: int,
    runtime_slot: int,
) -> Any:
    """Return one workspace runtime slot for this ProcessGroup."""

    group_arg = group.boxed() if hasattr(group, "boxed") else group
    return _get_extension().get_or_create_runtime(
        int(max_per_peer_slot),
        int(nvl_domain_size),
        int(max_per_token_bytes),
        int(runtime_slot),
        group_arg,
    )


def _make_device_metadata(values: Sequence[tuple[int, ...]], op: Any) -> torch.Tensor:
    host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
    return op(host)


def _make_device_tensor_gather_tiles(
    values: Sequence[tuple[int, ...]],
) -> torch.Tensor:
    return _make_device_metadata(
        values, _get_extension().make_device_tensor_gather_tiles
    )


def _make_device_symmetric_gather_tiles(
    values: Sequence[tuple[int, ...]],
) -> torch.Tensor:
    return _make_device_metadata(
        values, _get_extension().make_device_symmetric_gather_tiles
    )


def _make_device_reduce_ranges(
    values: Sequence[tuple[int, ...]],
) -> torch.Tensor:
    return _make_device_metadata(values, _get_extension().make_device_reduce_ranges)


def create_zero_cta_cast_plan(
    send_token_counts: tuple[int, ...],
    remote_wait_peers: tuple[int, ...],
    pack_gather_tiles: torch.Tensor,
    post_gather_tiles: torch.Tensor,
    local_ready_signal_peers: tuple[int, ...] = (),
    local_ready_wait_peers: tuple[int, ...] = (),
) -> Any:
    return _get_extension().create_cast_plan(
        send_token_counts,
        remote_wait_peers,
        pack_gather_tiles,
        post_gather_tiles,
        local_ready_signal_peers,
        local_ready_wait_peers,
    )


def create_zero_cta_reduce_plan(
    send_token_counts: tuple[int, ...],
    remote_wait_peers: tuple[int, ...],
    pack_gather_tiles: torch.Tensor,
    post_reduce_ranges: torch.Tensor,
    post_reduce_src_token_offsets: torch.Tensor,
    local_reduce_ranges: torch.Tensor | None = None,
    local_reduce_symmetric_srcs: torch.Tensor | None = None,
    local_ready_signal_peers: tuple[int, ...] = (),
    local_ready_wait_peers: tuple[int, ...] = (),
) -> Any:
    return _get_extension().create_reduce_plan(
        send_token_counts,
        remote_wait_peers,
        pack_gather_tiles,
        post_reduce_ranges,
        post_reduce_src_token_offsets,
        local_reduce_ranges,
        local_reduce_symmetric_srcs,
        local_ready_signal_peers,
        local_ready_wait_peers,
    )


def clear_zero_cta_cpp_state(group: dist.ProcessGroup | None = None) -> None:
    """Close C++ registry entries before their ProcessGroups are destroyed."""

    if _get_extension.cache_info().currsize == 0:
        return
    with _launch_lock:
        if group is None:
            _get_extension().close_all_runtimes()
        else:
            group_arg = group.boxed() if hasattr(group, "boxed") else group
            _get_extension().close_runtime(group_arg)


def _run(
    input: torch.Tensor,
    output: torch.Tensor,
    collective_arg: ZeroCTACollectiveArg,
    plan: Any,
    async_op: bool,
) -> WorkWithPostProcessFn:
    with _launch_lock:
        work = _get_extension().run(input, output, collective_arg.runtime, plan)
    return WorkWithPostProcessFn(
        work=GeneralWork(work=work),
        post_process_fn=lambda *_args, **_kwargs: output,
        async_op=async_op,
    )


def zero_cta_group_cast_impl(
    input: torch.Tensor,
    output: torch.Tensor | None,
    collective_arg: ZeroCTACollectiveArg,
    group: dist.ProcessGroup,
    async_op: bool = False,
    cast_lse: bool = False,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
) -> WorkWithPostProcessFn:
    if cast_lse or input_lse is not None or output_lse is not None:
        raise NotImplementedError("zero-CTA group-cast does not support LSE")
    if output is None:
        output = torch.empty(
            (sum(collective_arg.output_split_size_list), *input.shape[1:]),
            dtype=input.dtype,
            device=input.device,
        )
    return _run(input, output, collective_arg, collective_arg.cast_plan, async_op)


def zero_cta_group_reduce_impl(
    input: torch.Tensor,
    output: torch.Tensor | None,
    collective_arg: ZeroCTACollectiveArg,
    group: dist.ProcessGroup,
    async_op: bool = False,
    reduce_op: GroupReduceOp = "sum",
    acc_reduce: bool = True,
    comm_dtype: torch.dtype | None = None,
    input_lse: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
) -> WorkWithPostProcessFn:
    if reduce_op != "sum":
        raise NotImplementedError("zero-CTA group-reduce supports only sum")
    if not acc_reduce:
        raise NotImplementedError("zero-CTA group-reduce requires acc_reduce=True")
    if comm_dtype is not None and comm_dtype != input.dtype:
        raise NotImplementedError(
            "zero-CTA group-reduce does not support dtype conversion"
        )
    if input_lse is not None or output_lse is not None:
        raise NotImplementedError("zero-CTA group-reduce does not support LSE")
    if output is None:
        raise ValueError("zero-CTA group-reduce requires an output tensor")
    return _run(input, output, collective_arg, collective_arg.reduce_plan, async_op)


__all__ = [
    "clear_zero_cta_cpp_state",
    "get_or_create_zero_cta_runtime",
    "zero_cta_group_cast_impl",
    "zero_cta_group_reduce_impl",
]
