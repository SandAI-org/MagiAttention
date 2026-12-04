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


from magi_attention.kernel.triton.attn_correction import PackedAttnLayout

from .dispatch import dispatch_func, undispatch_func
from .dist_attn import dist_attn_func
from .fa4 import ffa_fa4_func
from .flex_flash_attn import flex_flash_attn_func, flex_flash_attn_range_bwd
from .roll import roll_p2p as roll_func
from .roll import roll_simple_p2p as roll_simple_func
from .utils import (
    correct_attn_lse,
    correct_attn_lse_with_sink,
    correct_attn_out,
    correct_attn_out_lse,
    correct_attn_out_lse_with_sink,
    correct_attn_out_with_sink,
)

__all__ = [
    "PackedAttnLayout",
    "flex_flash_attn_func",
    "flex_flash_attn_range_bwd",
    "ffa_fa4_func",
    "dist_attn_func",
    "dispatch_func",
    "undispatch_func",
    "roll_func",
    "roll_simple_func",
    "correct_attn_out_lse",
    "correct_attn_out",
    "correct_attn_lse",
    "correct_attn_lse_with_sink",
    "correct_attn_out_with_sink",
    "correct_attn_out_lse_with_sink",
]
