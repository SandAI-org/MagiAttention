# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Shared indexer/sparse workspace regression, including delayed cross-stream waits.

Run with torchrun --standalone --nproc_per_node=2 (direct), or with
NVL_DOMAIN_SIZE=2 and --nproc_per_node=4 (hierarchical).
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from magi_attn_extensions.MSA.comm import (
    MsaGroupCastWork,
    MsaGroupReduceWork,
    init_msa_index_k_group_collective_arg,
    init_msa_kv_group_collective_arg,
    launch_group_cast_required_k,
    launch_group_reduce_required_dk,
    wait_group_cast_required_k,
    wait_group_reduce_required_dk,
)
from magi_attn_extensions.MSA.types import MsaCommMeta, MsaKernelBackend

from magi_attention.comm.primitive.grpcoll._zero_cta_rma_grpcoll_impl import (
    clear_zero_cta_cpp_state,
)
from magi_attention.meta.collection.comm_meta import (
    GroupCollectiveArg,
    GroupCollectiveEntry,
)


def main() -> None:
    os.environ["MAGI_ATTENTION_ZERO_CTA_COMM"] = "1"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    options = dist.ProcessGroupNCCL.Options()
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    dist.init_process_group("nccl", pg_options=options, timeout=timedelta(seconds=120))
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    control_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=30))
    counts = [3 + owner for owner in range(world)]
    starts = [sum(counts[:owner]) for owner in range(world)]
    route = GroupCollectiveArg(
        input_split_size_list=[counts[rank]],
        output_split_size_list=counts,
        dst_indices_list=[list(range(world))],
        src_index_list=list(range(world)),
        rank=rank,
        world_size=world,
        group=group,
        hierarchy_meta=tuple(
            GroupCollectiveEntry(
                owner=owner,
                input_start=0,
                n_tokens=count,
                output_rank_starts=tuple(
                    (consumer, starts[owner]) for consumer in range(world)
                ),
            )
            for owner, count in enumerate(counts)
        ),
    )
    meta = MsaCommMeta(
        cp_size=world,
        local_q_tokens=counts[rank],
        calc_kv_tokens=sum(counts),
        max_total_seq_len=max(counts) * world,
        group_collective_arg=route,
    )
    streams = [torch.cuda.Stream() for _ in range(3)]
    for backend in (MsaKernelBackend.MSAV1, MsaKernelBackend.MSAV2):
        for high_precision in (False, True):
            # Each capacity configuration belongs to a fresh ProcessGroup;
            # symmetric-memory group registration outlives runtime cleanup.
            group = dist.new_group(pg_options=options, timeout=timedelta(seconds=120))
            meta = replace(meta, group_collective_arg=replace(route, group=group))
            calc = SimpleNamespace(
                kernel_backend=backend, high_precision_reduce=high_precision
            )
            index_arg = init_msa_index_k_group_collective_arg(
                meta, calc, runtime_slot=0
            )
            kv_arg = init_msa_kv_group_collective_arg(
                meta, calc, index_arg, runtime_slot=0
            )
            assert index_arg.runtime.runtime_id() == kv_arg.runtime.runtime_id()
            packed = 2 if backend is MsaKernelBackend.MSAV1 else 1
            kv_width = 512 if backend is MsaKernelBackend.MSAV1 else 256
            kv = torch.full(
                (counts[rank] * packed, kv_width), rank + 1.0, device="cuda"
            )
            index = torch.full((counts[rank], 128), rank + 2.0, device="cuda")
            # Capacity is sized for BF16 unless high-precision reduction is on.
            kv, index = kv.bfloat16(), index.bfloat16()
            # NCCL lazily connects its RMA channels on the first operation.
            # Warm up with every peer participating before delaying a peer.
            wait_group_cast_required_k(
                launch_group_cast_required_k(
                    kv, meta, kv_arg, group, packed_times=packed
                )
            )
            wait_group_cast_required_k(
                launch_group_cast_required_k(index, meta, index_arg, group)
            )
            # A remote peer withholds its launches until rank 0's caller stream
            # advances past BOTH casts. Pack and unpack must stay on the CP
            # ProcessGroup stream; a communication wait inserted back onto the
            # caller stream deadlocks this probe.
            torch.cuda.synchronize()
            dist.barrier(group=control_group)
            progress = torch.zeros(1, dtype=torch.int32)
            if rank != 0:
                dist.broadcast(progress, src=0, group=control_group)
            kv_work = launch_group_cast_required_k(
                kv, meta, kv_arg, group, packed_times=packed
            )
            index_work = launch_group_cast_required_k(index, meta, index_arg, group)
            if rank == 0:
                compute_progress = torch.cuda.Event()
                compute_progress.record()
                deadline = time.monotonic() + 5
                while not compute_progress.query() and time.monotonic() < deadline:
                    time.sleep(0.001)
                progress.fill_(int(compute_progress.query()))
                # Always release peers, even on failure, to avoid hanging cleanup.
                dist.broadcast(progress, src=0, group=control_group)
            dist.barrier(group=control_group)
            actual_index = wait_group_cast_required_k(index_work)
            actual_kv = wait_group_cast_required_k(kv_work)
            expected_index = torch.cat(
                [
                    torch.full(
                        (count, 128), owner + 2.0, dtype=torch.bfloat16, device="cuda"
                    )
                    for owner, count in enumerate(counts)
                ]
            )
            expected_kv = torch.cat(
                [
                    torch.full(
                        (count, kv_width),
                        owner + 1.0,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    for _ in range(packed)
                    for owner, count in enumerate(counts)
                ]
            )
            assert torch.equal(actual_index, expected_index)
            assert torch.equal(actual_kv, expected_kv)
            assert (
                progress.item() == 1
            ), "launch inserted a communication wait on the compute stream"
            # Plan uploads happen on the construction stream.
            for stream in streams:
                stream.wait_stream(torch.cuda.current_stream())
            results: list[
                tuple[
                    str,
                    MsaGroupCastWork | MsaGroupReduceWork,
                    torch.Tensor,
                    torch.cuda.Event,
                    torch.cuda.Stream,
                ]
            ] = []
            for step in range(8):
                # Covers cast->cast, cast->reduce, reduce->reduce, reduce->cast.
                for op, arg, packs, width in (
                    ("cast", index_arg, 1, 128),
                    ("cast", kv_arg, packed, kv_width),
                    ("reduce", kv_arg, packed, kv_width),
                    ("reduce", index_arg, 1, 128),
                ):
                    launch_stream = streams[len(results) % 3]
                    with torch.cuda.stream(launch_stream):
                        if rank == step % world:
                            torch.cuda._sleep(100_000)
                        if op == "cast":
                            dtype = torch.float8_e4m3fn if step % 2 else torch.bfloat16
                            local = torch.cat(
                                [
                                    torch.full(
                                        (counts[rank], width),
                                        rank + step + pack * 8,
                                        dtype=torch.bfloat16,
                                        device="cuda",
                                    )
                                    for pack in range(packs)
                                ]
                            ).to(dtype)
                            expected = torch.cat(
                                [
                                    torch.full(
                                        (count, width),
                                        owner + step + pack * 8,
                                        dtype=torch.bfloat16,
                                        device="cuda",
                                    )
                                    for pack in range(packs)
                                    for owner, count in enumerate(counts)
                                ]
                            ).to(dtype)
                            work = launch_group_cast_required_k(
                                local, meta, arg, group, packed_times=packs
                            )
                        else:
                            dtype = torch.float32 if high_precision else torch.bfloat16
                            local = torch.full(
                                (sum(counts) * packs, width),
                                rank + step + 1,
                                dtype=dtype,
                                device="cuda",
                            )
                            expected = torch.full(
                                (counts[rank] * packs, width),
                                world * (step + 1) + world * (world - 1) // 2,
                                dtype=dtype,
                                device="cuda",
                            )
                            work = launch_group_reduce_required_dk(
                                local, meta, arg, group, packed_times=packs
                            )
                        ready = torch.cuda.Event()
                        ready.record()
                        results.append((op, work, expected, ready, launch_stream))
            # Deliberately wait in reverse order, after every operation launched.
            # Auto-wait must not consume wrappers or apply reductions twice.
            for op, work, expected, ready, launch_stream in reversed(results):
                with torch.cuda.stream(launch_stream):
                    launch_stream.wait_event(ready)
                    actual = (
                        wait_group_cast_required_k(work)
                        if op == "cast"
                        else wait_group_reduce_required_dk(work)
                    )
                    assert torch.equal(
                        actual.view(torch.uint8), expected.view(torch.uint8)
                    )
            torch.cuda.synchronize()
            clear_zero_cta_cpp_state(group)
            dist.destroy_process_group(group)
            if rank == 0:
                print(
                    f"single-slot {backend.value} high_precision={high_precision}: PASS",
                    flush=True,
                )
    dist.destroy_process_group(control_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
