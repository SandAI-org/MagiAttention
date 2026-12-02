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

"""Plan separate sparse attention calls for keys inside and outside the source interval."""
from dataclasses import dataclass
from typing import Optional

import torch

from magi_attention.kernel.triton.packed_indices import (
    append_window_indices,
    merge_window_indices,
    write_sample_index_rows,
)

_FFA_TILE = 128

# width of the second call's lists (a multiple of the FFA IndexSparse tile)
Y_WIDTH = _FFA_TILE
# rows wider than Y_WIDTH go to the third call only while they are at most this
# fraction of the rows (else one second call as wide as the widest row)
Z_MAX_FRACTION = 0.5


def plan_partition_calls(
    first: torch.Tensor,
    second: torch.Tensor,
    cnt: torch.Tensor,
    *,
    y_width: Optional[int] = None,
    pad_to: int = _FFA_TILE,
):
    """The IndexSparse calls of a swap-mode split (one host sync):

    X  every row's larger part, lists as wide as the widest row;
    Y  every row's smaller part, lists at most ``y_width`` wide (the -1 tail of
       a mostly empty second part is what FFA's serial tail scan pays for);
    Z  the rows whose smaller part is wider than that (their Y list is
       emptied): their q rows gathered, lists as wide as the widest of them.

    -> (x [R, KX], y [R, KY] | None, z [nz, KZ] | None, zrows [nz] int64 | None,
        zslot [R] int32 | None (Z row of each row, -1 = Y)).  Every row's
    smaller part is one list of one call, in the split's order."""
    R = cnt.shape[0]
    y_width = Y_WIDTH if y_width is None else int(y_width)
    if R == 0:
        return first[:, :0], None, None, None, None
    st = torch.stack(
        [cnt[:, 0].amax(), cnt[:, 1].amax(), (cnt[:, 1] > y_width).sum()]
    ).tolist()
    rnd = lambda m: -(-int(m) // pad_to) * pad_to  # noqa: E731
    KX, m2, nz = rnd(st[0]), int(st[1]), int(st[2])
    x = first if KX == first.shape[1] else first[:, :KX].contiguous()
    if m2 == 0:
        return x, None, None, None, None
    if (
        nz == 0 or nz > Z_MAX_FRACTION * R
    ):  # no outlier rows, or most rows wide: one call as wide as the widest
        KY = rnd(m2)
        return (
            x,
            (second if KY == second.shape[1] else second[:, :KY].contiguous()),
            None,
            None,
            None,
        )
    wide = cnt[:, 1] > y_width
    y = torch.where(wide[:, None], -1, second[:, :y_width])
    zrows = wide.nonzero().flatten()
    z = second.index_select(0, zrows)[:, : rnd(m2)].contiguous()
    zslot = torch.full((R,), -1, dtype=torch.int32, device=cnt.device)
    zslot[zrows] = torch.arange(zrows.numel(), dtype=torch.int32, device=cnt.device)
    return x, y, z, zrows, zslot


@dataclass(frozen=True)
class WindowUnionSample:
    runs: torch.Tensor
    max_run_length: int
    # The selected pools' key ranges ascend and are disjoint in list order.
    pools_ascending: bool = False


def write_pack_sample_indices(
    pools: list[torch.Tensor],
    out: torch.Tensor,
    kv_start: int,
    seqlen_k: int,
) -> None:
    """Write pool lists into their sample's reserved rows of the index map."""
    column = 0
    for pool in pools[:-1]:
        end = column + pool.shape[-1]
        write_sample_index_rows(pool, out[:, column:end], kv_start, seqlen_k)
        column = end
    write_sample_index_rows(pools[-1], out[:, column:], kv_start, seqlen_k)


def finish_window_union_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    union: WindowUnionSample,
    pools: list[torch.Tensor],
    seqlen_k: int,
    sort_indices: bool,
) -> None:
    args = (
        indices,
        lengths,
        union.runs,
        pools[0].shape[1],
        seqlen_k,
        sum(pool.shape[-1] for pool in pools),
        union.max_run_length,
    )
    if not sort_indices:
        append_window_indices(*args)
        return
    pool_widths = (
        tuple(pool.shape[-1] for pool in pools) if union.pools_ascending else None
    )
    merge_window_indices(*args, pool_widths=pool_widths)
