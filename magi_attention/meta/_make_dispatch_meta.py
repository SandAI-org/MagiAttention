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

from magi_attention.common import AttnRange, AttnRanges
from magi_attention.common.enum import AttnMaskType, AttnRole, AttnType
from magi_attention.meta.collection import DispatchMeta
from magi_attention.meta.container import AttnBucket, AttnChunk, AttnSlice
from magi_attention.meta.solver.dispatch_solver import (
    BatchToppHeapDispatchAlg,
    DispatchConfig,
    DispatchData,
    DispatchJob,
    DispatchSolution,
    DispatchSolver,
    HierarchicalDispatchAlg,
    IOUAffinity,
    SampleIDAffinity,
    SortedSequentialSelectAlg,
    ToppHeapDispatchAlg,
)
from magi_attention.utils import (
    flatten_nested_list,
    nvtx,
    perm_idxs2unperm_idxs,
    wrap_to_list,
)
from magi_attention.utils.general import argsort, ceil_div


def _compute_chunk_actual_sizes(
    total_seqlen: int,
    num_chunks: int,
    chunk_size: int,
) -> list[int]:
    """Per-chunk actual token counts when the last chunk may be smaller.

    Returns a list of length ``num_chunks`` where every element equals
    ``chunk_size`` except the last one which equals
    ``total_seqlen - (num_chunks - 1) * chunk_size``.
    """
    last = total_seqlen - (num_chunks - 1) * chunk_size
    return [chunk_size] * (num_chunks - 1) + [last]


@nvtx.instrument_nvtx
def make_dispatch_meta_from_qk_ranges(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: AttnMaskType | list[AttnMaskType],
    total_seqlen_q: int,
    total_seqlen_k: int,
    chunk_size: int,
    cp_size: int,
    cp_rank: int,
    dispatch_config: DispatchConfig,
    is_same_source: bool,
    is_q_permutable: bool,
    is_k_permutable: bool,
    uneven_shard: bool = False,
) -> tuple[DispatchMeta, DispatchMeta]:
    """Make dispatch meta from query and key ranges

    Args:
        q_ranges (AttnRanges): the global query ranges
        k_ranges (AttnRanges): the global key ranges
        attn_mask_type (AttnMaskType | list[AttnMaskType]): the global attn mask type (list)

        total_seqlen_q (int): the real total seqlen of query (un-padded)
        total_seqlen_k (int): the real total seqlen of key (un-padded)

        chunk_size (int): chunk size to chunk the permutable tensor

        cp_size (int): context-parallel world size
        cp_rank (int): context-parallel local rank, ranging in [0,  cp_size)

        dispatch_config (DispatchConfig): dispatch config

        is_same_source (bool): is query tensor and key tensor share the same source
        is_q_permutable (bool): is query tensor permutable
        is_k_permutable (bool): is key tensor permutable

        uneven_shard (bool): when True, ``total_seqlen`` need not be divisible
            by ``chunk_size * cp_size``.  The last chunk will be smaller and
            per-rank ``split_sizes`` handle the unequal scatter/gather.

        NOTE:
            1. for decoder-only transformer like gpt, it applies 'self-attn' as follows:
                a) is_same_source is True
                b) both q and k are permutable, as long as they are permuted in the same way.

            2. for encoder-decoder transformer like t5, it applies 'cross-attn' as follows:
                a) is_same_source is False
                b) q is permutable but k is not

            3. for multi-modal transformer with external encoders, it applies 'cross-attn' as follows:
                a) is_same_source is False
                b) q is unpermutable cuz of self-attn, but k is permutable even in a different way

    Returns:
        tuple[DispatchMeta, DispatchMeta]:
            dispatch_meta_q and dispatch_meta_k
    """

    # --------------      pre-check args       -------------- #

    if not uneven_shard:
        assert cp_size == 1 or (
            total_seqlen_q % chunk_size == 0 and total_seqlen_k % chunk_size == 0
        ), f"Both {total_seqlen_q=} and {total_seqlen_k=} should be divisible by {chunk_size=}."

    if uneven_shard:
        num_chunks_q = ceil_div(total_seqlen_q, chunk_size)
        num_chunks_k = ceil_div(total_seqlen_k, chunk_size)
    else:
        num_chunks_q = total_seqlen_q // chunk_size
        num_chunks_k = total_seqlen_k // chunk_size

    if not uneven_shard:
        assert cp_size == 1 or (
            num_chunks_q % cp_size == 0 and num_chunks_k % cp_size == 0
        ), f"Both {num_chunks_q=} and {num_chunks_k=} should be divisible by {cp_size=}."

    # shard_seqlen is a placeholder here; overridden per-rank after partition
    # when uneven_shard is True.
    shard_seqlen_q = total_seqlen_q // cp_size
    shard_seqlen_k = total_seqlen_k // cp_size

    assert len(q_ranges) == len(k_ranges), (
        f"The length of q_ranges and k_ranges (i.e. batch_size) should be the same, "
        f"but got {len(q_ranges)=}, {len(k_ranges)=}."
    )
    batch_size = len(q_ranges)

    attn_mask_type = wrap_to_list(attn_mask_type, broadcast_to_length=batch_size)
    assert len(attn_mask_type) == batch_size, (
        f"If attn_mask_type is a list, "
        f"its length ({len(attn_mask_type)}) should "
        f"be equal to batch_size ({batch_size})."
    )

    assert (
        dispatch_config.alg.is_partitions_returned
    ), f"Dispatch algorithm must return partitions, but got {dispatch_config.alg=}."
    if uneven_shard:
        assert not dispatch_config.alg.is_equal_num_workloads, (
            f"uneven_shard requires an algorithm that tolerates unequal chunk counts, "
            f"but got {dispatch_config.alg=}."
        )

    # calculate max valid ids for query and key to avoid padding tokens position ids overflow
    max_valid_ids_q = max(
        q_range.end
        for q_range, k_range in zip(q_ranges, k_ranges)
        if not (q_range.is_empty() or k_range.is_empty())
    )
    max_valid_ids_k = max(
        k_range.end
        for q_range, k_range in zip(q_ranges, k_ranges)
        if not (q_range.is_empty() or k_range.is_empty())
    )

    # --------------      calculate dispatch meta   -------------- #

    # TODO: for now, we seperate different settings in different functions
    # they had better be unified together in the future
    match is_same_source, is_q_permutable, is_k_permutable:
        case True, True, True:
            return _make_self_attn_dispatch_meta_from_qk_ranges(
                q_ranges=q_ranges,
                k_ranges=k_ranges,
                attn_mask_type=attn_mask_type,
                total_seqlen_q=total_seqlen_q,
                total_seqlen_k=total_seqlen_k,
                shard_seqlen_q=shard_seqlen_q,
                shard_seqlen_k=shard_seqlen_k,
                max_valid_ids_q=max_valid_ids_q,
                max_valid_ids_k=max_valid_ids_k,
                num_chunks_q=num_chunks_q,
                num_chunks_k=num_chunks_k,
                chunk_size=chunk_size,
                cp_size=cp_size,
                cp_rank=cp_rank,
                dispatch_config=dispatch_config,
                uneven_shard=uneven_shard,
            )
        case True, False, True | True, True, False:
            raise ValueError(
                "When is_same_source is True, "
                "is_q_permutable and is_k_permutable should be either both True or both False."
            )
        case True, False, False:
            raise NotImplementedError("A trivial case with no need to dispatch.")
        case False, True, True:
            raise NotImplementedError("An unknown case as a pure cross-attn setting.")
        case False, True, False:
            raise NotImplementedError(
                "A cross-attn setting for encoder-decoder transformer like T5."
            )
        case False, False, True:
            raise NotImplementedError(
                "A cross-attn setting for multi-modal transformer with external encoders."
            )
        case False, False, False:
            raise NotImplementedError("A trivial case with no need to dispatch.")
        case _:
            raise ValueError(
                f"Unknown case with {is_same_source=}, {is_q_permutable=}, {is_k_permutable=}."
            )


def _make_self_attn_dispatch_meta_from_qk_ranges(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: list[AttnMaskType],
    total_seqlen_q: int,
    total_seqlen_k: int,
    shard_seqlen_q: int,
    shard_seqlen_k: int,
    max_valid_ids_q: int,
    max_valid_ids_k: int,
    num_chunks_q: int,
    num_chunks_k: int,
    chunk_size: int,
    cp_size: int,
    cp_rank: int,
    dispatch_config: DispatchConfig,
    uneven_shard: bool = False,
) -> tuple[DispatchMeta, DispatchMeta]:
    """Make dispatch meta from query and key ranges for self-attn settings

    Args:
        q_ranges (AttnRanges): the global query ranges
        k_ranges (AttnRanges): the global key ranges
        attn_mask_type (list[AttnMaskType]): the global attn mask type list

        total_seqlen_q (int): total sequence length of query
        total_seqlen_k (int): total sequence length of key
        shard_seqlen_q (int): sequence length of query per cp rank
        shard_seqlen_k (int): sequence length of key per cp rank
        max_valid_ids_q (int): max valid ids for query, used to clamp position ids
        max_valid_ids_k (int): max valid ids for key, used to clamp position ids

        num_chunks_q (int): number of chunks for query
        num_chunks_k (int): number of chunks for key
        chunk_size (int): chunk size to chunk the permutable tensor

        cp_size (int): context-parallel world size
        cp_rank (int): context-parallel local rank, ranging in [0,  cp_size)

        dispatch_config (DispatchConfig): dispatch config

    Returns:
        tuple[DispatchMeta, DispatchMeta]: dispatch_meta_q and dispatch_meta_k

        NOTE: for self-attn, dispatch_meta_k should contain attributes
            that are mostly the same as those in dispatch_meta_q.
    """

    # --------------      pre-check args       -------------- #

    assert total_seqlen_q == total_seqlen_k and num_chunks_q == num_chunks_k, (
        f"For self-attn, {total_seqlen_q=} should be the same as {total_seqlen_k=}, "
        f"as well as {num_chunks_q=} and {num_chunks_k=}"
    )

    # --------------    extract some trivial meta info   -------------- #

    total_seqlen = total_seqlen_q
    num_chunks = num_chunks_q
    shard_seqlen = shard_seqlen_q
    max_valid_ids = max_valid_ids_q

    # -------    cp1 shortcut   ------- #

    if cp_size == 1:
        return _make_self_attn_dispatch_meta_from_qk_ranges_cp1(
            total_seqlen=total_seqlen,
            max_valid_ids=max_valid_ids,
        )

    # -------    compute chunk_actual_sizes early (needed by global bucket)   ------- #

    chunk_actual_sizes: list[int] | None = None
    if uneven_shard:
        chunk_actual_sizes = _compute_chunk_actual_sizes(
            total_seqlen, num_chunks, chunk_size
        )

    # -------    make global bucket   ------- #

    q_ranges, k_ranges, attn_mask_type = _sort_qk_ranges_and_mask_type(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=attn_mask_type,
    )

    global_bucket: AttnBucket = make_global_bucket_from_qk_ranges(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        chunk_actual_sizes=chunk_actual_sizes,
        attn_mask_type=attn_mask_type,
        sort=False,  # already sorted
    )
    attn_areas = global_bucket.areas  # get the attn areas list for each chunk

    # -------    solve dispatch load balancing and get chunk partitions   ------- #

    dispatch_solver = DispatchSolver(alg=dispatch_config.alg)
    affinities = None
    sample_areas = None
    if isinstance(dispatch_config.alg, (ToppHeapDispatchAlg, BatchToppHeapDispatchAlg)):
        affinities = [
            IOUAffinity.from_ranges(chunk.k_ranges) for chunk in global_bucket.q_chunks
        ]
    elif isinstance(
        dispatch_config.alg, (SortedSequentialSelectAlg, HierarchicalDispatchAlg)
    ):
        affinities = [
            SampleIDAffinity.from_list(chunk.sample_ids)  # type: ignore
            for chunk in global_bucket.q_chunks
        ]

        sample_slices = [
            AttnSlice(q_range=q_range, k_range=k_range, mask_type=mask_type)
            for q_range, k_range, mask_type in zip(q_ranges, k_ranges, attn_mask_type)
        ]
        sample_areas = [sample_slice.area for sample_slice in sample_slices]
    dispatch_jobs = DispatchJob.from_job_list(
        workloads=attn_areas,  # type: ignore[arg-type]
        affinities=affinities,  # type: ignore[arg-type]
    )
    dispatch_data: DispatchData = DispatchData(
        jobs=dispatch_jobs,
        num_buckets=cp_size,
        sample_areas=sample_areas,  # type: ignore[arg-type]
    )
    if isinstance(dispatch_config.alg, HierarchicalDispatchAlg):
        from magi_attention.meta.solver.hierarchical import with_attention_geometry

        dispatch_data = with_attention_geometry(
            dispatch_data, global_bucket, chunk_size, chunk_actual_sizes
        )
    dispatch_solution: DispatchSolution = dispatch_solver.solve(
        dispatch_data=dispatch_data,
    )
    partitions = dispatch_solution.bucket_partitions

    # since the order for any partition of chunk ids doesn't matter,
    # here we just keep it sorted ascendingly, like (0,5,4) -> (0,4,5)
    partitions = [sorted(p) for p in partitions]

    empty_ranks = [rank for rank, p in enumerate(partitions) if len(p) == 0]
    if empty_ranks:
        raise RuntimeError(
            f"Rank(s) {empty_ranks} received no chunks during dispatch. "
            f"This typically happens when total_seqlen ({total_seqlen}) is too small "
            f"for the given cp_size ({cp_size}), resulting in num_chunks ({num_chunks}) < cp_size. "
            f"Partitions: {partitions}"
        )

    partitions_perm_idxs = flatten_nested_list(partitions)
    partitions_unperm_idxs = perm_idxs2unperm_idxs(partitions_perm_idxs)

    # --------------      uneven shard: per-rank split sizes   -------------- #

    split_sizes: list[int] | None = None

    if uneven_shard and chunk_actual_sizes is not None:
        split_sizes = [
            sum(chunk_actual_sizes[c] for c in partition) for partition in partitions
        ]
        shard_seqlen = split_sizes[cp_rank]

    # --------------      construct meta q and meta k       -------------- #

    common_meta_kwargs = dict(
        attn_type=AttnType.SELF_ATTN,
        total_seqlen=total_seqlen,
        shard_seqlen=shard_seqlen,
        max_valid_ids=max_valid_ids,
        cp_rank=cp_rank,
        cp_size=cp_size,
        chunk_size=chunk_size,
        num_chunks=num_chunks,
        partitions=partitions,
        partitions_perm_idxs=partitions_perm_idxs,
        partitions_unperm_idxs=partitions_unperm_idxs,
        chunk_actual_sizes=chunk_actual_sizes,
        split_sizes=split_sizes,
    )

    dispatch_meta_q = DispatchMeta(
        attn_role=AttnRole.QUERY,
        **common_meta_kwargs,  # type: ignore
    )
    dispatch_meta_k = DispatchMeta(
        attn_role=AttnRole.KEY,
        **common_meta_kwargs,  # type: ignore
    )

    return dispatch_meta_q, dispatch_meta_k


def _make_self_attn_dispatch_meta_from_qk_ranges_cp1(
    total_seqlen: int,
    max_valid_ids: int,
) -> tuple[DispatchMeta, DispatchMeta]:
    """Make dispatch meta from query and key ranges for self-attn settings
    specific for cp_size=1 as a shortcut to reduce CPU overhead

    NOTE: since cp_size=1, it is no use to do load balancing and chunk partitioning
    thus we just hard-code the dispatch meta here, with chunk_size=total_seqlen,
    then only a trivial partition returns including a single chunk
    """

    partitions: list[list[int]] = [[0]]
    partitions_perm_idxs: list[int] = [0]
    partitions_unperm_idxs: list[int] = [0]

    common_meta_kwargs = dict(
        attn_type=AttnType.SELF_ATTN,
        total_seqlen=total_seqlen,
        shard_seqlen=total_seqlen,
        max_valid_ids=max_valid_ids,
        cp_rank=0,
        cp_size=1,
        chunk_size=total_seqlen,
        num_chunks=1,
        partitions=partitions,
        partitions_perm_idxs=partitions_perm_idxs,
        partitions_unperm_idxs=partitions_unperm_idxs,
    )

    dispatch_meta_q = DispatchMeta(
        attn_role=AttnRole.QUERY,
        **common_meta_kwargs,  # type: ignore
    )
    dispatch_meta_k = DispatchMeta(
        attn_role=AttnRole.KEY,
        **common_meta_kwargs,  # type: ignore
    )

    return dispatch_meta_q, dispatch_meta_k


def make_global_bucket_from_qk_ranges(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: list[AttnMaskType],
    num_chunks: int,
    chunk_size: int,
    chunk_actual_sizes: list[int] | None = None,
    sort: bool = True,
) -> AttnBucket:
    """Make the global bucket,
    consisting all the chunks in seqlen ascending order, with a length of `cp_size`

    Args:
        q_ranges (AttnRanges): the query ranges
        k_ranges (AttnRanges): the key ranges
        attn_mask_type (list[AttnMaskType]): the attn mask type list
        num_chunks (int): the number of chunks
        chunk_size (int): the (maximum) chunk size
        chunk_actual_sizes (list[int] | None): per-chunk actual token count.
            When not None, ``chunk_actual_sizes[chunk_id]`` is used to compute
            the true end boundary of each chunk (the last chunk may be smaller).
        sort (bool): whether to sort (q_range, k_range, masktype) with (q_range.start, q_range.end) manually
            Default: True, since we require the mask is sorted by q seqlen order

    Returns:
        global_bucket(AttnBucket): the global bucket
    """

    if sort:
        q_ranges, k_ranges, attn_mask_type = _sort_qk_ranges_and_mask_type(
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_mask_type=attn_mask_type,
        )

    # -----------    init meta info and global bucket    ----------- #

    global_bucket = AttnBucket()
    range_idx = 0
    n = len(q_ranges)

    # -----------    compute attn areas for self-attn settings    ----------- #

    for chunk_id in range(num_chunks):  # for each chunk
        chunk: AttnChunk = AttnChunk(chunk_id=chunk_id)

        # calculate begin and end of current chunk
        chunk_begin = chunk_id * chunk_size
        if chunk_actual_sizes is not None:
            chunk_end = chunk_begin + chunk_actual_sizes[chunk_id]
        else:
            chunk_end = (chunk_id + 1) * chunk_size

        # find the first range that intersect with current chunk
        while (
            range_idx < n
            and q_ranges[range_idx].start < chunk_begin
            and q_ranges[range_idx].end <= chunk_begin
        ):
            range_idx += 1

        slice_id = 0
        cur_range_idx = range_idx
        # Iterate from the current range until the start of the range exceeds the current chunk.
        while cur_range_idx < n and q_ranges[cur_range_idx].start < chunk_end:
            mask_type = attn_mask_type[cur_range_idx]
            slice: AttnSlice = AttnSlice(slice_id=slice_id, mask_type=mask_type)

            attn_len = k_ranges[cur_range_idx].seqlen
            attn_q_start, attn_q_end = (
                q_ranges[cur_range_idx].start,
                q_ranges[cur_range_idx].end,
            )
            attn_k_start, attn_k_end = (
                k_ranges[cur_range_idx].start,
                k_ranges[cur_range_idx].end,
            )

            # If the current range has no intersection with the chunk,
            # and the range's start is beyond the end of the chunk, skip it directly.
            if attn_q_start < chunk_begin and attn_q_end <= chunk_begin:
                cur_range_idx += 1
                continue

            q_range_start, q_range_end, k_range_start, k_range_end = (
                None,
                None,
                None,
                None,
            )

            if mask_type == AttnMaskType.CAUSAL:
                q_range_start = max(attn_q_start, chunk_begin, attn_q_end - attn_len)
                q_range_end = min(attn_q_end, chunk_end)
                if q_range_start < q_range_end:
                    # the area of a triangle or a trapezoid
                    diff_slice_end_and_q_end = attn_q_end - q_range_end
                    (k_range_start, k_range_end) = (
                        attn_k_start,
                        attn_k_end - diff_slice_end_and_q_end,
                    )

                    # calculate the base and height of the trapezoid
                    base_of_causal = k_range_end - k_range_start
                    height_of_causal = q_range_end - q_range_start
                    slice.area = (
                        (2 * base_of_causal - height_of_causal + 1)
                        * height_of_causal
                        // 2
                    )
                else:
                    # empty slice
                    (q_range_start, q_range_end) = (q_range_start, q_range_start)
                    (k_range_start, k_range_end) = (attn_k_start, attn_k_start)
                    slice.area = 0
            elif mask_type == AttnMaskType.INVCAUSAL:
                q_range_start = max(attn_q_start, chunk_begin)
                q_range_end = min(attn_q_end, chunk_end, attn_q_start + attn_len)
                if q_range_start < q_range_end:
                    # the area of a triangle or a trapezoid
                    diff_slice_start_and_q_start = q_range_start - attn_q_start
                    (k_range_start, k_range_end) = (
                        attn_k_start + diff_slice_start_and_q_start,
                        attn_k_end,
                    )

                    # calculate the base and height of the trapezoid
                    base_of_causal = k_range_end - k_range_start
                    height_of_causal = q_range_end - q_range_start
                    slice.area = (
                        (2 * base_of_causal - height_of_causal + 1)
                        * height_of_causal
                        // 2
                    )
                else:
                    # empty slice
                    (q_range_start, q_range_end) = (q_range_start, q_range_start)
                    (k_range_start, k_range_end) = (attn_k_start, attn_k_start)
                    slice.area = 0
            elif mask_type == AttnMaskType.BICAUSAL:
                q_range_start = max(attn_q_start, chunk_begin)
                q_range_end = min(attn_q_end, chunk_end)

                diff_slice_start_and_q_start = q_range_start - attn_q_start
                diff_slice_end_and_q_end = attn_q_end - q_range_end

                base_of_parallelogram = attn_len - q_ranges[cur_range_idx].seqlen + 1
                height_of_parallelogram = q_range_end - q_range_start

                if base_of_parallelogram > 0:
                    # the area of a parallelogram
                    slice.area = base_of_parallelogram * height_of_parallelogram
                    k_range_start = attn_k_start + diff_slice_start_and_q_start
                    k_range_end = attn_k_end - diff_slice_end_and_q_end
                else:
                    # empty slice
                    (q_range_start, q_range_end) = (q_range_start, q_range_start)
                    (k_range_start, k_range_end) = (attn_k_start, attn_k_start)
                    slice.area = 0
            elif mask_type == AttnMaskType.FULL:
                # the area of a rectangle
                q_range_start = max(attn_q_start, chunk_begin)
                q_range_end = min(attn_q_end, chunk_end)
                (k_range_start, k_range_end) = (attn_k_start, attn_k_end)
                slice.area = (q_range_end - q_range_start) * attn_len
            else:
                raise ValueError(
                    f"Only support 'FULL', 'CAUSAL', 'BICAUSAL', 'INVCAUSAL', "
                    f"but got {mask_type=}"
                )
            cur_range_idx += 1

            # set q_range, k_range for this slice
            slice.q_range = AttnRange(start=q_range_start, end=q_range_end)
            slice.k_range = AttnRange(start=k_range_start, end=k_range_end)

            if (
                slice.k_range is not None
                and slice.k_range.seqlen > 0
                and slice.area > 0
            ):
                # append this q slice to the current chunk except invalid slice
                chunk.q_slices.append(slice)
                chunk.sample_ids.append(cur_range_idx - 1)
                slice_id += 1

        global_bucket.q_chunks.append(chunk)

    return global_bucket


def _can_merge_adjacent_q_slices(
    left: AttnSlice,
    right: AttnSlice,
    left_sample_id: int,
    right_sample_id: int,
) -> bool:
    """Whether two dispatch slices have one equivalent combined mask."""

    if (
        left_sample_id != right_sample_id
        or left.mask_type != right.mask_type
        or left.q_range is None
        or right.q_range is None
        or left.k_range is None
        or right.k_range is None
        or left.q_range.end != right.q_range.start
    ):
        return False

    match left.mask_type:
        case AttnMaskType.FULL:
            return left.k_range == right.k_range
        case AttnMaskType.CAUSAL:
            return (
                left.k_range.start == right.k_range.start
                and left.k_range.end - left.q_range.end
                == right.k_range.end - right.q_range.end
            )
        case AttnMaskType.INVCAUSAL:
            return (
                left.k_range.end == right.k_range.end
                and left.k_range.start - left.q_range.start
                == right.k_range.start - right.q_range.start
            )
        case AttnMaskType.BICAUSAL:
            return (
                left.k_range.start - left.q_range.start
                == right.k_range.start - right.q_range.start
                and left.k_range.end - left.q_range.end
                == right.k_range.end - right.q_range.end
            )
        case _:
            return False


def _merge_adjacent_q_chunks(bucket: AttnBucket) -> AttnBucket:
    """Flatten a rank bucket and coalesce equivalent adjacent Q slices."""

    slices_with_sample_ids: list[tuple[AttnSlice, int]] = []
    for chunk in bucket.q_chunks:
        if len(chunk.q_slices) != len(chunk.sample_ids):
            raise ValueError("attention chunk has inconsistent sample metadata")
        slices_with_sample_ids.extend(zip(chunk.q_slices, chunk.sample_ids))
    slices_with_sample_ids.sort(
        key=lambda item: (
            item[0].q_range.start,  # type: ignore[union-attr]
            item[0].q_range.end,  # type: ignore[union-attr]
        )
    )

    merged_slices: list[AttnSlice] = []
    merged_sample_ids: list[int] = []
    for attn_slice, sample_id in slices_with_sample_ids:
        if merged_slices and _can_merge_adjacent_q_slices(
            merged_slices[-1],
            attn_slice,
            merged_sample_ids[-1],
            sample_id,
        ):
            previous = merged_slices[-1]
            assert (
                previous.q_range is not None
                and previous.k_range is not None
                and attn_slice.q_range is not None
                and attn_slice.k_range is not None
            )
            merged_slices[-1] = AttnSlice(
                mask_type=previous.mask_type,
                q_range=AttnRange(
                    previous.q_range.start,
                    attn_slice.q_range.end,
                ),
                k_range=AttnRange(
                    previous.k_range.start,
                    attn_slice.k_range.end,
                ),
            )
        else:
            assert attn_slice.q_range is not None and attn_slice.k_range is not None
            merged_slices.append(
                AttnSlice(
                    mask_type=attn_slice.mask_type,
                    q_range=attn_slice.q_range.clone(),
                    k_range=attn_slice.k_range.clone(),
                )
            )
            merged_sample_ids.append(sample_id)

    for slice_id, attn_slice in enumerate(merged_slices):
        attn_slice.slice_id = slice_id

    return AttnBucket(
        cp_rank=bucket.cp_rank,
        q_chunks=(
            [
                AttnChunk(
                    chunk_id=None,
                    q_slices=merged_slices,
                    sample_ids=merged_sample_ids,
                )
            ]
            if merged_slices
            else []
        ),
    )


def make_bucket_per_rank_from_qk_ranges(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: list[AttnMaskType],
    dispatch_meta: DispatchMeta,
    sort: bool = True,
    merge_adjacent_q_chunk: bool = False,
) -> list[AttnBucket]:
    """Make buckets per rank list

    Args:
        q_ranges (AttnRanges): the query ranges
        k_ranges (AttnRanges): the key ranges
        attn_mask_type (list[AttnMaskType]): the attn mask type list
        dispatch_meta (DispatchMeta): dispatch meta
        sort (bool): whether to sort (q_range, k_range, masktype) with (q_range.start, q_range.end) manually
            Default: True, since we require the mask is sorted by q seqlen order
        merge_adjacent_q_chunk (bool): whether to coalesce adjacent Q chunks
            from the same sample when their masks have one equivalent
            ``AttnSlice`` representation. Defaults to False.

    Returns:
        list[AttnBucket]: buckets per rank list
    """

    # -------    make global bucket   ------- #

    global_bucket = make_global_bucket_from_qk_ranges(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_mask_type=attn_mask_type,
        num_chunks=dispatch_meta.num_chunks,
        chunk_size=dispatch_meta.chunk_size,
        chunk_actual_sizes=dispatch_meta.chunk_actual_sizes,
        sort=sort,
    )

    # --------------      make buckets per rank       -------------- #

    bucket_per_rank: list[AttnBucket] = [
        AttnBucket(
            cp_rank=rank,
            q_chunks=[global_bucket.q_chunks[chunk_id] for chunk_id in partition],
        )
        for rank, partition in enumerate(dispatch_meta.partitions)
    ]
    if merge_adjacent_q_chunk:
        bucket_per_rank = [
            _merge_adjacent_q_chunks(bucket) for bucket in bucket_per_rank
        ]

    return bucket_per_rank


def _sort_qk_ranges_and_mask_type(
    q_ranges: AttnRanges,
    k_ranges: AttnRanges,
    attn_mask_type: list[AttnMaskType],
) -> tuple[AttnRanges, AttnRanges, list[AttnMaskType]]:
    """
    Sort (q_range, k_range, masktype) with (q_range.start, q_range.end)
    """
    sorted_indices = argsort(q_ranges, key=lambda x: (x.start, x.end))
    q_ranges = AttnRanges.from_ranges([q_ranges[i] for i in sorted_indices])
    k_ranges = AttnRanges.from_ranges([k_ranges[i] for i in sorted_indices])
    attn_mask_type = [attn_mask_type[i] for i in sorted_indices]

    return q_ranges, k_ranges, attn_mask_type
