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

import math
import unittest
from collections.abc import Callable, Sequence
from unittest import TestCase

import torch
from torch.testing._internal.common_utils import run_tests

from magi_attention.kernel.cutedsl import flex_flash_attn_func
from magi_attention.kernel.cutedsl.ffa_utils import MT_MAP
from magi_attention.kernel.cutedsl.flex_flash_attn import (
    _flex_flash_attn_bwd,
    _flex_flash_attn_fwd,
)
from magi_attention.kernel.cutedsl.range_merge import (
    RangeMergePlan,
    plan_range_merge_bwd,
)
from magi_attention.testing import parameterize, ref_attn_func
from magi_attention.testing.cutedsl_utils import (
    SM100_FAMILY_REQUIRED,
    CuteDSLDistTestBase,
    HeadConfig,
    Relations,
    assert_cuda_graph_matches_eager,
    assert_sequence_close,
    assert_sequence_equal,
    is_sm100_family,
    make_qkv,
    overlapping_relations,
    record_bwd_kernels,
    record_fwd_kernels,
    seed_test_case,
    sync_debug_error,
    to_ranges_tensor,
)
from magi_attention.testing.dist_common import with_run_in_mp
from magi_attention.testing.precision import assert_close, assert_equal
from magi_attention.testing.utils import switch_env
from magi_attention.utils.general import make_slice_mask_from_ffa_attn_type

_DTYPE = torch.bfloat16
_HEAD_DIM = 128
_NUM_HEAD_KV = 2
_OUT_TOL = {torch.float32: 1e-2, torch.bfloat16: 2e-2}
_LSE_TOL = 1e-3
_GRAD_TOL = 3e-2
_ALL_MASKS = (MT_MAP.full, MT_MAP.causal, MT_MAP.inv_causal, MT_MAP.bi_causal)
_OUT_LSE_NAMES = ("out", "lse")
_GRAD_NAMES = ("dq", "dk", "dv")
_PUBLIC_API_NAMES = ("out", "lse", "dq", "dk", "dv", "dsink")

_BwdTensors = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _with_2cta(enabled: bool) -> switch_env:
    return switch_env("MAGI_ATTENTION_FFA_CUTEDSL_DISABLE_2CTA", not enabled)


def _assert_fwd_close(
    out: torch.Tensor,
    lse: torch.Tensor,
    out_ref: torch.Tensor,
    lse_ref: torch.Tensor,
    test_case: str,
) -> None:
    tol = _OUT_TOL[out.dtype]
    assert_close(
        out.float(),
        out_ref.float(),
        atol=tol,
        rtol=tol,
        test_case=f"{test_case} => out",
        print_rank=-1,
        print_no_mismatch=False,
    )
    finite = torch.isfinite(lse_ref)
    assert_equal(
        torch.isfinite(lse),
        finite,
        test_case=f"{test_case} => lse_finite",
        print_rank=-1,
        print_no_mismatch=False,
    )
    assert_close(
        lse[finite],
        lse_ref[finite],
        atol=_LSE_TOL,
        rtol=_LSE_TOL,
        test_case=f"{test_case} => lse",
        print_rank=-1,
        print_no_mismatch=False,
    )


def _assert_bitwise_across_sm_margins(
    run: Callable[[int], Sequence[torch.Tensor]],
    sm_margins: tuple[int, int, int],
    names: Sequence[str],
    test_case: str,
) -> Sequence[torch.Tensor]:
    base = run(sm_margins[0])
    assert_sequence_equal(run(sm_margins[0]), base, names, f"{test_case}[rerun]")
    for margin in sm_margins[1:]:
        assert_sequence_equal(
            run(margin), base, names, f"{test_case}[sm_margin={margin}]"
        )
    return base


def _make_relations_mask(
    total_q: int, total_k: int, relations: Relations, device: int | str
) -> torch.Tensor:
    mask = torch.zeros((total_q, total_k), dtype=torch.bool, device=device)
    for (qs, qe), (ks, ke), mask_type in relations:
        if qe <= qs or ke <= ks:
            continue
        rel = make_slice_mask_from_ffa_attn_type(
            seqlen_q=qe - qs,
            seqlen_k=ke - ks,
            attn_type_idx=mask_type,
            device=device,
        )
        assert not (mask[qs:qe, ks:ke] & rel).any(), "relations share a pair"
        mask[qs:qe, ks:ke] |= rel
    return mask


def _ref_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    relations: Relations,
    sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = _make_relations_mask(q.shape[0], k.shape[0], relations, q.device)
    out, meta = ref_attn_func(
        q=q.detach().float(),
        k=k.detach().float(),
        v=v.detach().float(),
        mask=mask,
        sink=sink,
        layout="thd",
        backend="torch",
        high_precision=True,
        return_lse=True,
    )
    assert meta.lse is not None
    return out, meta.lse


def _ref_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    relations: Relations,
) -> tuple[torch.Tensor, ...]:
    mask = _make_relations_mask(q.shape[0], k.shape[0], relations, q.device)
    q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
    out, _ = ref_attn_func(
        q=q_ref,
        k=k_ref,
        v=v_ref,
        mask=mask,
        layout="thd",
        backend="torch",
        high_precision=True,
    )
    return torch.autograd.grad(out, (q_ref, k_ref, v_ref), do.float())


def _make_overlapping_qk_relations() -> tuple[Relations, int, int]:
    return (
        [
            ([5, 265], [7, 407], MT_MAP.full),
            ([105, 355], [600, 900], MT_MAP.full),
            ([305, 565], [37, 437], MT_MAP.full),
            ([405, 655], [613, 913], MT_MAP.causal),
            ([605, 865], [67, 467], MT_MAP.full),
            ([705, 955], [626, 926], MT_MAP.full),
            ([905, 1165], [97, 497], MT_MAP.full),
            ([1005, 1255], [639, 939], MT_MAP.causal),
        ],
        1260,
        944,
    )


def _make_disjoint_q_relations() -> tuple[Relations, int, int]:
    return (
        [
            ([3, 132], [0, 290], MT_MAP.full),
            ([140, 410], [290, 560], MT_MAP.causal),
            ([420, 420], [560, 620], MT_MAP.full),
            ([430, 690], [620, 620], MT_MAP.full),
            ([700, 965], [620, 900], MT_MAP.inv_causal),
            ([970, 1240], [900, 1170], MT_MAP.bi_causal),
        ],
        1260,
        1180,
    )


def _make_zero_length_relations() -> tuple[Relations, int, int]:
    return (
        [
            ([1, 130], [0, 200], MT_MAP.full),
            ([50, 50], [200, 260], MT_MAP.full),
            ([100, 300], [260, 260], MT_MAP.full),
            ([127, 400], [260, 500], MT_MAP.causal),
            ([129, 130], [500, 520], MT_MAP.full),
            ([0, 257], [520, 900], MT_MAP.full),
        ],
        420,
        900,
    )


def _make_relations_exceeding_warp_size(
    num_bands: int = 16,
) -> tuple[Relations, int, int]:
    """``num_bands**2`` (256 > WARP_SIZE) unaligned relations sharing Q and K blocks."""
    relations: Relations = [
        (
            [(g % num_bands) * 48 + 3, (g % num_bands) * 48 + 47],
            [
                ((g // num_bands + g) % num_bands) * 48 + 5,
                ((g // num_bands + g) % num_bands) * 48 + 49,
            ],
            _ALL_MASKS[g % len(_ALL_MASKS)],
        )
        for g in range(num_bands * num_bands)
    ]
    return relations, num_bands * 48 + 16, num_bands * 48 + 16


class _RangeDetTestBase:
    @property
    def device(self) -> int:
        return torch.cuda.current_device()

    @property
    def num_sm(self) -> int:
        return torch.cuda.get_device_properties(self.device).multi_processor_count

    def _sm_margins(self) -> tuple[int, int, int]:
        return (0, self.num_sm - 8, self.num_sm - 2)

    def _make_qkv(
        self,
        total_q: int,
        total_k: int,
        group: int,
        *,
        head_dim: int = _HEAD_DIM,
        num_head_kv: int = _NUM_HEAD_KV,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        heads = HeadConfig("det", num_head_kv * group, num_head_kv, head_dim)
        q, k, v = make_qkv((total_q,), (total_k,), heads, _DTYPE, self.device)
        return q.detach(), k.detach(), v.detach()

    def _range_args(self, relations: Relations) -> dict:
        q_ranges = [r[0] for r in relations]
        k_ranges = [r[1] for r in relations]
        return dict(
            q_ranges=to_ranges_tensor(q_ranges, self.device),
            k_ranges=to_ranges_tensor(k_ranges, self.device),
            mask_types=torch.tensor(
                [r[2] for r in relations], dtype=torch.int32, device=self.device
            ),
            max_seqlen_q=max(max(e - s for s, e in q_ranges), 1),
            max_seqlen_k=max(max(e - s for s, e in k_ranges), 1),
        )

    def _det_fwd(self, q, k, v, relations: Relations, **kwargs):
        return _flex_flash_attn_fwd(
            q,
            k,
            v,
            **self._range_args(relations),
            disable_fwd_atomic_reduction=False,
            deterministic=True,
            **kwargs,
        )

    def _det_bwd(self, tensors, args, **kwargs):
        return _flex_flash_attn_bwd(*tensors, **args, deterministic=True, **kwargs)[:3]

    def _make_bwd_inputs(
        self,
        relations: Relations,
        total_q: int,
        total_k: int,
        group: int,
        *,
        head_dim: int = _HEAD_DIM,
        num_head_kv: int = _NUM_HEAD_KV,
        disable_fwd_atomic: bool = False,
    ) -> tuple[_BwdTensors, dict]:
        q, k, v = self._make_qkv(
            total_q, total_k, group, head_dim=head_dim, num_head_kv=num_head_kv
        )
        args = self._range_args(relations)
        out, lse = _flex_flash_attn_fwd(
            q,
            k,
            v,
            **args,
            disable_fwd_atomic_reduction=disable_fwd_atomic,
            deterministic=True,
        )
        return (q, k, v, out.to(q.dtype), lse, torch.randn_like(q)), args

    def _check_bwd_across_sm_margins(
        self,
        relations: Relations,
        total_q: int,
        total_k: int,
        test_case: str,
        *,
        group: int = 1,
        num_head_kv: int = _NUM_HEAD_KV,
        head_dim: int = _HEAD_DIM,
        two_cta: bool = False,
        cat_gqa: bool = False,
        direct_dkv: bool = True,
        disable_fwd_atomic: bool = False,
        range_merge: bool | RangeMergePlan = False,
    ) -> None:
        tensors, args = self._make_bwd_inputs(
            relations,
            total_q,
            total_k,
            group,
            head_dim=head_dim,
            num_head_kv=num_head_kv,
            disable_fwd_atomic=disable_fwd_atomic,
        )
        kwargs = dict(
            disable_fwd_atomic_reduction=disable_fwd_atomic,
            disable_bwd_dkv_atomic_reduction=direct_dkv,
            cat_gqa=cat_gqa,
            range_merge=range_merge,
        )
        with _with_2cta(two_cta):
            grads = _assert_bitwise_across_sm_margins(
                lambda m: self._det_bwd(tensors, args, sm_margin=m, **kwargs),
                self._sm_margins(),
                _GRAD_NAMES,
                test_case,
            )
        assert_sequence_close(
            grads,
            _ref_bwd(tensors[0], tensors[1], tensors[2], tensors[5], relations),
            _GRAD_NAMES,
            _GRAD_TOL,
            test_case,
        )


@unittest.skipUnless(is_sm100_family(), SM100_FAMILY_REQUIRED)
class TestFFARangeDeterministicValidation(_RangeDetTestBase, TestCase):
    def test_writer_id_overflow_rejected(self):
        seed_test_case("test_writer_id_overflow_rejected")
        num_ranges, rows = 2**24, 4096
        ranges = (
            torch.tensor([0, rows], dtype=torch.int32, device=self.device)
            .expand(num_ranges, 2)
            .contiguous()
        )
        args = dict(
            q_ranges=ranges,
            k_ranges=ranges,
            mask_types=0,
            max_seqlen_q=rows,
            max_seqlen_k=rows,
        )
        q, k, v = self._make_qkv(rows, rows, group=1, num_head_kv=16)
        with self.assertRaises(ValueError):
            _flex_flash_attn_fwd(
                q, k, v, **args, disable_fwd_atomic_reduction=False, deterministic=True
            )
        q, k, v = self._make_qkv(rows, rows, group=1, num_head_kv=32)
        lse = torch.zeros(rows, q.shape[1], device=self.device)
        with _with_2cta(True), self.assertRaises(ValueError):
            self._det_bwd(
                (q, k, v, q, lse, q), args, disable_bwd_dkv_atomic_reduction=False
            )

    def test_debug_max_seqlen_k_rejected(self):
        seed_test_case("test_debug_max_seqlen_k_rejected")
        relations: Relations = [
            ([0, 100], [0, 300], MT_MAP.full),
            ([50, 200], [300, 400], MT_MAP.causal),
        ]
        q, k, v = self._make_qkv(200, 400, group=1)
        lse = torch.zeros(200, q.shape[1], device=self.device)
        args = {**self._range_args(relations), "max_seqlen_k": 299}
        with switch_env("MAGI_ATTENTION_FFA_CUTEDSL_DEBUG_MODE", True):
            with self.assertRaises(ValueError):
                self._det_bwd(
                    (q, k, v, q, lse, q),
                    args,
                    disable_bwd_dkv_atomic_reduction=False,
                )

    def test_insufficient_sm_budget_rejected(self):
        seed_test_case("test_insufficient_sm_budget_rejected")
        relations, total_q, total_k = _make_overlapping_qk_relations()
        tensors, args = self._make_bwd_inputs(relations, total_q, total_k, group=2)
        q, k, v = tensors[:3]
        with record_fwd_kernels() as built_fwd:
            self._det_fwd(q, k, v, relations)
        self.assertTrue(built_fwd[0].deterministic)
        with record_bwd_kernels() as built_bwd:
            self._det_bwd(tensors, args, disable_bwd_dkv_atomic_reduction=False)
        self.assertTrue(built_bwd[0].deterministic)

        with _with_2cta(True), self.assertRaises(ValueError):
            self._det_bwd(
                tensors,
                args,
                disable_bwd_dkv_atomic_reduction=False,
                sm_margin=self.num_sm - 1,
            )
        with self.assertRaises(ValueError):
            self._det_fwd(q, k, v, relations, sm_margin=self.num_sm)
        with _with_2cta(True):
            grads = self._det_bwd(
                tensors,
                args,
                disable_bwd_dkv_atomic_reduction=False,
                sm_margin=self.num_sm - 2,
            )
        assert_sequence_close(
            grads, _ref_bwd(q, k, v, tensors[5], relations), _GRAD_NAMES, _GRAD_TOL
        )


@unittest.skipUnless(is_sm100_family(), SM100_FAMILY_REQUIRED)
class TestFFARangeDeterministicFwdBwd(_RangeDetTestBase, CuteDSLDistTestBase):
    @with_run_in_mp
    @parameterize("pack_gqa", [False, True])
    @parameterize("out_dtype", [torch.float32, torch.bfloat16])
    def test_fwd_overlapping_q(self, out_dtype: torch.dtype, pack_gqa: bool):
        if pack_gqa and out_dtype == torch.bfloat16:
            return
        test_case = f"[test_fwd_overlapping_q][{out_dtype=}][{pack_gqa=}]"
        seed_test_case(test_case)
        relations, total_q, total_k = overlapping_relations(
            [129, 300, 1000, 77], coverage=4, mask_types=[MT_MAP.full, MT_MAP.causal]
        )
        group = 4 if pack_gqa else 2
        q, k, v = self._make_qkv(total_q, total_k, group)
        out, lse = _assert_bitwise_across_sm_margins(
            lambda m: self._det_fwd(
                q, k, v, relations, sm_margin=m, out_dtype=out_dtype, pack_gqa=pack_gqa
            ),
            self._sm_margins(),
            _OUT_LSE_NAMES,
            test_case,
        )
        self.assertEqual(out.dtype, out_dtype)
        out_ref, lse_ref = _ref_fwd(q, k, v, relations)
        _assert_fwd_close(out, lse, out_ref, lse_ref, test_case)

    @with_run_in_mp
    @parameterize("direct_dkv", [True, False])
    @parameterize("two_cta", [False, True])
    @parameterize("group", [1, 2])
    def test_bwd_write_order(self, group: int, two_cta: bool, direct_dkv: bool):
        if (two_cta and group == 1) or (direct_dkv and group > 1 and not two_cta):
            return
        test_case = f"[test_bwd_write_order][{group=}][{two_cta=}][{direct_dkv=}]"
        seed_test_case(test_case)
        if direct_dkv:
            relations, total_q, total_k = overlapping_relations(
                [129, 300, 1000, 77],
                coverage=3,
                mask_types=[MT_MAP.full, MT_MAP.causal],
            )
        else:
            relations, total_q, total_k = _make_overlapping_qk_relations()
        self._check_bwd_across_sm_margins(
            relations,
            total_q,
            total_k,
            test_case,
            group=group,
            two_cta=two_cta,
            cat_gqa=two_cta,
            direct_dkv=direct_dkv,
        )

    @with_run_in_mp
    @parameterize("two_cta", [False, True])
    def test_bwd_disjoint_q_semaphore(self, two_cta: bool):
        test_case = f"[test_bwd_disjoint_q_semaphore][{two_cta=}]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_disjoint_q_relations()
        self._check_bwd_across_sm_margins(
            relations,
            total_q,
            total_k,
            test_case,
            group=2 if two_cta else 1,
            two_cta=two_cta,
            cat_gqa=two_cta,
            direct_dkv=False,
            disable_fwd_atomic=True,
        )

    @with_run_in_mp
    @parameterize("two_cta", [False, True])
    @parameterize("head_dim", [64, 128])
    def test_bwd_range_merge(self, head_dim: int, two_cta: bool):
        if head_dim == 64 and two_cta:
            return
        test_case = f"[test_bwd_range_merge][{head_dim=}][{two_cta=}]"
        seed_test_case(test_case)
        relations: Relations = [
            ([600, 700], [300, 557], MT_MAP.causal),
            ([5, 305], [0, 300], MT_MAP.causal),
            ([0, 143], [557, 700], MT_MAP.full),
            ([1, 301], [700, 1000], MT_MAP.causal),
            ([4, 304], [0, 300], MT_MAP.inv_causal),
            ([0, 200], [1000, 1000], MT_MAP.full),
            ([100, 357], [300, 557], MT_MAP.full),
            ([50, 50], [557, 700], MT_MAP.full),
            ([0, 300], [700, 1000], MT_MAP.inv_causal),
            ([400, 450], [0, 300], MT_MAP.full),
            ([250, 600], [557, 700], MT_MAP.inv_causal),
        ]
        args = self._range_args(relations)
        plan = plan_range_merge_bwd(
            args["q_ranges"], args["k_ranges"], args["mask_types"]
        )
        self._check_bwd_across_sm_margins(
            relations,
            700,
            1000,
            test_case,
            group=2,
            head_dim=head_dim,
            two_cta=two_cta,
            cat_gqa=True,
            direct_dkv=True,
            range_merge=plan,
        )


@unittest.skipUnless(is_sm100_family(), SM100_FAMILY_REQUIRED)
class TestFFARangeDeterministicEdgeCases(_RangeDetTestBase, TestCase):
    @parameterize("pack_gqa", [False, True])
    def test_fwd_with_zero_length_ranges(self, pack_gqa: bool):
        test_case = f"[test_fwd_with_zero_length_ranges][{pack_gqa=}]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_zero_length_relations()
        q, k, v = self._make_qkv(total_q, total_k, group=2)
        out, lse = _assert_bitwise_across_sm_margins(
            lambda m: self._det_fwd(q, k, v, relations, sm_margin=m, pack_gqa=pack_gqa),
            self._sm_margins(),
            _OUT_LSE_NAMES,
            test_case,
        )
        out_ref, lse_ref = _ref_fwd(q, k, v, relations)
        _assert_fwd_close(out, lse, out_ref, lse_ref, test_case)

    def test_bwd_with_zero_length_ranges(self):
        test_case = "[test_bwd_with_zero_length_ranges]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_zero_length_relations()
        self._check_bwd_across_sm_margins(relations, total_q, total_k, test_case)

    def test_fwd_num_ranges_exceeding_warp_size(self):
        """256 (> WARP_SIZE) ranges exercise the thread-per-range ``_fold_schedule`` path."""
        test_case = "[test_fwd_num_ranges_exceeding_warp_size]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_relations_exceeding_warp_size()
        q, k, v = self._make_qkv(total_q, total_k, group=1, num_head_kv=1)
        out, lse = _assert_bitwise_across_sm_margins(
            lambda m: self._det_fwd(q, k, v, relations, sm_margin=m),
            self._sm_margins(),
            _OUT_LSE_NAMES,
            test_case,
        )
        out_ref, lse_ref = _ref_fwd(q, k, v, relations)
        _assert_fwd_close(out, lse, out_ref, lse_ref, test_case)

    def test_bwd_num_ranges_exceeding_warp_size(self):
        """256 (> WARP_SIZE) ranges exercise thread-parallel ``fold_dq_last`` and multi-step ``fold_dkv_last``."""
        test_case = "[test_bwd_num_ranges_exceeding_warp_size]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_relations_exceeding_warp_size()
        self._check_bwd_across_sm_margins(
            relations,
            total_q,
            total_k,
            test_case,
            group=1,
            num_head_kv=1,
            two_cta=True,
            direct_dkv=False,
        )

    @parameterize("range_merge", [False, True])
    def test_bwd_unaligned_causal_and_bicausal_masks(self, range_merge: bool):
        """Unaligned causal / bi_causal ranges with ``seqlen_q > seqlen_k`` leave inactive K and Q tiles."""
        test_case = f"[test_bwd_unaligned_causal_and_bicausal_masks][{range_merge=}]"
        seed_test_case(test_case)
        relations: Relations = [
            ([0, 390], [10, 270], MT_MAP.bi_causal),
            ([0, 390], [270, 530], MT_MAP.bi_causal),
            ([400, 790], [270, 530], MT_MAP.bi_causal),
            ([400, 520], [530, 600], MT_MAP.bi_causal),
            ([7, 267], [600, 860], MT_MAP.causal),
            ([6, 266], [600, 860], MT_MAP.inv_causal),
            ([19, 535], [860, 1140], MT_MAP.full),
        ]
        self._check_bwd_across_sm_margins(
            relations,
            800,
            1150,
            test_case,
            group=2,
            two_cta=range_merge,
            cat_gqa=True,
            direct_dkv=range_merge,
            range_merge=range_merge,
        )

    def test_bwd_range_merge_overlapping_q_within_k_group(self):
        """Adjacent 128-row Q pairs shifted by 64 rows share physical Q blocks inside one merged K group."""
        test_case = "[test_bwd_range_merge_overlapping_q_within_k_group]"
        seed_test_case(test_case)
        masks = (MT_MAP.inv_causal, MT_MAP.bi_causal, MT_MAP.bi_causal, MT_MAP.causal)
        relations: Relations = [([0, 3072], [0, 256], MT_MAP.full)]
        for g in range(8):
            q0, k0 = g * 384, 256 + g * 160
            for p, mask in enumerate(masks):
                relations.append(
                    ([q0 + p * 64, q0 + p * 64 + 128], [k0, k0 + 160], mask)
                )
        self._check_bwd_across_sm_margins(
            relations,
            3072,
            1536,
            test_case,
            group=2,
            two_cta=True,
            cat_gqa=True,
            direct_dkv=True,
            range_merge=True,
        )

    def test_bwd_range_merge_num_groups_exceeding_warp_size(self):
        """212 merged K groups exceed the 31-batch scheduler prefix-sum step and 32-group ``fold_dq_last``."""
        test_case = "[test_bwd_range_merge_num_groups_exceeding_warp_size]"
        seed_test_case(test_case)
        num_groups, k_step, total_q = 212, 32, 256
        relations: Relations = []
        for g in range(num_groups):
            k_range = [g * k_step, (g + 1) * k_step]
            q0 = (g * 17) % 128
            relations.append(([q0, q0 + 40], k_range, _ALL_MASKS[g % len(_ALL_MASKS)]))
            relations.append(([q0 + 64, q0 + 112], k_range, MT_MAP.causal))
        args = self._range_args(relations)
        plan = plan_range_merge_bwd(
            args["q_ranges"], args["k_ranges"], args["mask_types"]
        )
        self._check_bwd_across_sm_margins(
            relations,
            total_q,
            num_groups * k_step + 32,
            test_case,
            group=1,
            num_head_kv=1,
            direct_dkv=True,
            range_merge=plan,
        )

    def test_bwd_single_cluster_across_empty_ranges(self):
        seed_test_case("[test_bwd_single_cluster_across_empty_ranges]")
        relations: Relations = (
            [([0, 128], [0, 200], MT_MAP.full)]
            + [([150, 150], [200, 200], MT_MAP.full)] * 61
            + [([160, 288], [220, 420], MT_MAP.causal)]
        )
        tensors, args = self._make_bwd_inputs(
            relations, 300, 440, group=1, num_head_kv=1
        )
        with _with_2cta(False):
            grads = self._det_bwd(
                tensors,
                args,
                disable_bwd_dkv_atomic_reduction=False,
                sm_margin=self.num_sm - 1,
            )
        assert_sequence_close(
            grads,
            _ref_bwd(tensors[0], tensors[1], tensors[2], tensors[5], relations),
            _GRAD_NAMES,
            _GRAD_TOL,
        )

    def test_fwd_preallocated_out_accumulation(self):
        test_case = "[test_fwd_preallocated_out_accumulation]"
        seed_test_case(test_case)
        first_call: Relations = [
            ([0, 140], [0, 300], MT_MAP.full),
            ([70, 260], [300, 500], MT_MAP.causal),
        ]
        second_call: Relations = [
            ([3, 250], [500, 800], MT_MAP.full),
            ([128, 129], [800, 820], MT_MAP.full),
        ]
        q, k, v = self._make_qkv(260, 820, group=2)
        sink = torch.randn(2, q.shape[1], device=self.device, dtype=torch.float32)

        def run(sm_margin: int):
            out = torch.zeros(260, q.shape[1], _HEAD_DIM, device=self.device)
            lse = torch.full((260, q.shape[1]), -math.inf, device=self.device)
            self._det_fwd(q, k, v, first_call, out=out, lse=lse, sm_margin=sm_margin)
            self._det_fwd(
                q, k, v, second_call, out=out, lse=lse, sink=sink, sm_margin=sm_margin
            )
            return out, lse

        out, lse = _assert_bitwise_across_sm_margins(
            run, self._sm_margins(), _OUT_LSE_NAMES, test_case
        )
        out_ref, lse_ref = _ref_fwd(q, k, v, first_call + second_call, sink)
        _assert_fwd_close(out, lse, out_ref, lse_ref, test_case)

    def test_bwd_preallocated_dq_accumulation(self):
        test_case = "[test_bwd_preallocated_dq_accumulation]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_disjoint_q_relations()
        tensors, args = self._make_bwd_inputs(
            relations, total_q, total_k, group=2, disable_fwd_atomic=True
        )
        dq_init = torch.randn(tensors[0].shape, device=self.device, dtype=torch.float32)
        bwd_kw = dict(disable_fwd_atomic_reduction=True, cat_gqa=True)
        with _with_2cta(True):
            base_dq = self._det_bwd(tensors, args, sm_margin=0, **bwd_kw)[0]
            acc_0 = self._det_bwd(
                tensors, args, sm_margin=0, dq=dq_init.clone(), **bwd_kw
            )[0]
            acc_1 = self._det_bwd(
                tensors,
                args,
                sm_margin=self.num_sm - 2,
                dq=dq_init.clone(),
                **bwd_kw,
            )[0]
        assert_equal(acc_0, acc_1, test_case=test_case, print_no_mismatch=False)
        assert_close(
            acc_0,
            dq_init + base_dq,
            atol=1e-4,
            rtol=1e-4,
            test_case=f"{test_case}[sum]",
            print_rank=-1,
            print_no_mismatch=False,
        )

    def test_bwd_no_host_sync(self):
        seed_test_case("[test_bwd_no_host_sync]")
        ov_rels, ov_q, ov_k = overlapping_relations(
            [129, 300], coverage=3, mask_types=[MT_MAP.full, MT_MAP.causal]
        )
        ord_t, ord_args = self._make_bwd_inputs(ov_rels, ov_q, ov_k, group=1)
        dis_rels, dis_q, dis_k = _make_disjoint_q_relations()
        dis_t, dis_args = self._make_bwd_inputs(
            dis_rels, dis_q, dis_k, group=2, disable_fwd_atomic=True
        )

        def run() -> None:
            self._det_bwd(ord_t, ord_args, disable_bwd_dkv_atomic_reduction=False)
            self._det_bwd(
                dis_t,
                dis_args,
                disable_bwd_dkv_atomic_reduction=True,
                disable_fwd_atomic_reduction=True,
                cat_gqa=True,
            )

        with switch_env("MAGI_ATTENTION_FFA_CUTEDSL_DEBUG_MODE", False):
            run()
            torch.cuda.synchronize()
            with sync_debug_error():
                run()

    def test_autograd_func_with_sink(self):
        test_case = "[test_autograd_func_with_sink]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_overlapping_qk_relations()
        q, k, v = self._make_qkv(total_q, total_k, group=2)
        sink = torch.randn(2, q.shape[1], device=self.device, dtype=torch.float32)
        do = torch.randn_like(q)

        def run(sm_margin: int):
            q_i, k_i, v_i, s_i = (
                t.detach().clone().requires_grad_() for t in (q, k, v, sink)
            )
            out, meta = flex_flash_attn_func(
                q_i,
                k_i,
                v_i,
                **self._range_args(relations),
                sink=s_i,
                deterministic=True,
                sm_margin=sm_margin,
            )
            out.backward(do)
            return out.detach(), meta.lse, q_i.grad, k_i.grad, v_i.grad, s_i.grad

        with _with_2cta(True):
            _assert_bitwise_across_sm_margins(
                run, self._sm_margins(), _PUBLIC_API_NAMES, test_case
            )

    def test_fwd_cuda_graph_replay(self):
        test_case = "[test_fwd_cuda_graph_replay]"
        seed_test_case(test_case)
        relations, total_q, total_k = overlapping_relations(
            [129, 300], coverage=3, mask_types=[MT_MAP.full, MT_MAP.causal]
        )
        args = self._range_args(relations)
        f0 = self._make_qkv(total_q, total_k, group=4)
        f1 = self._make_qkv(total_q, total_k, group=4)
        assert_cuda_graph_matches_eager(
            lambda qi, ki, vi: _flex_flash_attn_fwd(
                qi,
                ki,
                vi,
                **args,
                disable_fwd_atomic_reduction=False,
                deterministic=True,
                pack_gqa=True,
            ),
            f0,
            [f1, f0, f1],
            test_case=test_case,
        )

    def test_bwd_cuda_graph_replay(self):
        test_case = "[test_bwd_cuda_graph_replay]"
        seed_test_case(test_case)
        relations, total_q, total_k = _make_disjoint_q_relations()
        t0, args = self._make_bwd_inputs(
            relations, total_q, total_k, group=2, disable_fwd_atomic=True
        )
        t1, _ = self._make_bwd_inputs(
            relations, total_q, total_k, group=2, disable_fwd_atomic=True
        )
        with _with_2cta(True):
            assert_cuda_graph_matches_eager(
                lambda *ts: self._det_bwd(
                    ts,
                    args,
                    disable_bwd_dkv_atomic_reduction=False,
                    disable_fwd_atomic_reduction=True,
                    cat_gqa=True,
                ),
                t0,
                [t1, t0, t1],
                test_case=test_case,
            )


if __name__ == "__main__":
    run_tests()
