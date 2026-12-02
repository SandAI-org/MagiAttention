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

"""Register operations for score-filter epilogues."""
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def _cttz(value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.intr_cttz(
            T.i32(), Int32(value).ir_value(loc=loc, ip=ip), False, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _or_lt(w: Int32, a: Float32, t: Float32, imm: int, *, loc=None, ip=None) -> Int32:
    """w | imm if a < t else w, as setp + a predicated or (two instructions)."""

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(w).ir_value(loc=loc, ip=ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(t).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tmov.b32 $0, $1;\n\tsetp.lt.f32 p, $2, $3;\n\t@p or.b32 $0, $0, %d;\n\t}"
            % imm,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )
