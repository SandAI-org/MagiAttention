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

"""Low-level register and memory operations for CuTe DSL kernels."""

from cutlass import Boolean, Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# ---------------------------------------------------------------------------
# Bit operations
# ---------------------------------------------------------------------------


@dsl_user_op
def count_trailing_zeros(
    value: Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    """Count trailing zeros, returning 32 for a zero input."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 reversed; brev.b32 reversed, $1; clz.b32 $0, reversed; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def or_if_less(
    w: Int32,
    a: Float32,
    t: Float32,
    imm: int,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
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


# ---------------------------------------------------------------------------
# Asynchronous copies
# ---------------------------------------------------------------------------


@dsl_user_op
def cp_async_16_pred(
    dst_smem: Int32,
    src_gmem: Int64,
    valid: Boolean,
    imm_off: int = 0,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """16-byte cp.async; zero-fills the destination when ``valid`` is false."""
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.eq.b32 p, $2, 0;\n\t"
        f"cp.async.cg.shared.global [$0 + {imm_off}], [$1], 16, p;\n\t"
        "}",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_16_unpred(
    dst_smem: Int32,
    src_gmem: Int64,
    imm_off: int = 0,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global [$0 + {imm_off}], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
