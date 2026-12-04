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

"""Python entry points exposed by the hierarchical C extension."""

from collections import defaultdict
from collections.abc import Sequence

from .dispatch_solver import DispatchJob, SampleIDAffinity
from .hierarchical import JobAttentionSpec

def prepare_workloads(jobs: Sequence[DispatchJob]) -> list[float] | None: ...
def prepare_groups(
    jobs: Sequence[DispatchJob],
    weights: Sequence[float],
    affinity_type: type[SampleIDAffinity],
    defaultdict_type: type[defaultdict],
) -> tuple[tuple[bytes, bytes], bytes] | None: ...
def prepare_dependencies(
    jobs: int,
    specs: Sequence[JobAttentionSpec],
    equal_tokens: bool = False,
) -> int: ...
def solve_causal_from_boundaries(
    cu_seqlens: Sequence[int],
    chunk_size: int,
    num_buckets: int,
    domain_size: int,
    max_refinement_steps: int,
    repair_threshold: float,
    intra_cost: float,
    cross_cost: float,
    total_tokens: int = ...,
) -> tuple[int, list[list[int]], list[int]]: ...
def solve_self_attn_from_qk_ranges(
    q_ranges: Sequence[tuple[int, int]],
    k_ranges: Sequence[tuple[int, int]],
    chunk_size: int,
    num_buckets: int,
    domain_size: int,
    max_refinement_steps: int,
    repair_threshold: float,
    intra_cost: float,
    cross_cost: float,
    mask_types: Sequence[int] | None = None,
    total_tokens: int = ...,
) -> tuple[int, list[list[int]], list[int]]: ...
