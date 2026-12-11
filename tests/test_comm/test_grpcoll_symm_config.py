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

import importlib
import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase

import magi_attention
from magi_attention import env
from magi_attention.comm.primitive.grpcoll._config import GrpCollConfig
from magi_attention.comm.primitive.grpcoll._mgr import (
    _SYMM_BUFFER_SPECS,
    _ensure_symm_comm_extension_loaded,
)
from magi_attention.common import NativeGrpCollImpl
from magi_attention.common.enum import NativeGrpCollImpl as EnumNativeGrpCollImpl
from magi_attention.testing import parameterize
from magi_attention.testing.utils import switch_env

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_GRPCOLL_ENV = "MAGI_ATTENTION_NATIVE_GRPCOLL"
CUDA_MAX_CONNECTIONS_ENV = "CUDA_DEVICE_MAX_CONNECTIONS"
DEBUG_WAIT_TIMEOUT_ENV = "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS"


@contextmanager
def _unset_env(name: str) -> Iterator[None]:
    prev = os.environ.pop(name, None)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


class TestGrpCollSymmOptionalExtension(TestCase):
    @parameterize("block_mode", ["sys_modules_none", "missing_spec"])
    def test_grpcoll_mgr_imports_without_symm_extension_and_rejects_symm(
        self,
        block_mode: str,
    ) -> None:
        script = textwrap.dedent(
            f"""
            import importlib.machinery
            import os
            import sys

            if {block_mode!r} == "sys_modules_none":
                sys.modules["magi_attention.magi_attn_comm_symm"] = None
            else:
                _orig_find_spec = importlib.machinery.PathFinder.find_spec

                def _filtered_find_spec(fullname, path=None, target=None):
                    if fullname == "magi_attention.magi_attn_comm_symm":
                        return None
                    return _orig_find_spec(fullname, path, target)

                importlib.machinery.PathFinder.find_spec = _filtered_find_spec

            import magi_attention
            from magi_attention.comm.primitive.grpcoll._mgr import grpcoll_buffer_mgr

            if {block_mode!r} == "missing_spec":
                import tests.test_comm.test_grpcoll_symm_config
                import tests.test_comm.test_grpcoll_symm_unit
                import tests.test_distributed.test_comm.test_group_collective
                import tests.test_distributed.test_comm.test_grpcoll_symm_context
                import tests.test_distributed.test_comm.test_grpcoll_symm_sequence
                import tests.test_distributed.test_comm.test_grpcoll_symm_signal_visibility

            os.environ["MAGI_ATTENTION_NATIVE_GRPCOLL"] = "0"
            grpcoll_buffer_mgr.initialize(None)

            os.environ["MAGI_ATTENTION_NATIVE_GRPCOLL"] = "symm"
            try:
                grpcoll_buffer_mgr.initialize(None)
            except RuntimeError as e:
                assert "magi_attn_comm_symm" in str(e), e
                assert isinstance(e.__cause__, ImportError), repr(e.__cause__)
            else:
                raise AssertionError("initialize accepted symm without its extension")
            """
        )
        child_env = dict(os.environ)
        child_env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO_ROOT), *filter(None, [child_env.get("PYTHONPATH")])]
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=child_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TestGrpCollSymmConfig(TestCase):
    """Tests for magi_attn_comm_symm import, constants, NativeGrpCollImpl, and env parsers."""

    def test_extension_import_and_constants(self) -> None:
        if importlib.util.find_spec("magi_attention.magi_attn_comm_symm") is None:
            self.skipTest("magi_attn_comm_symm extension is not built")
        magi_attn_comm_symm = importlib.import_module(
            "magi_attention.magi_attn_comm_symm"
        )
        assert magi_attention.__file__ is not None
        assert magi_attn_comm_symm.__file__ is not None
        self.assertEqual(
            Path(magi_attn_comm_symm.__file__).resolve().parent,
            Path(magi_attention.__file__).resolve().parent,
        )
        self.assertEqual(magi_attn_comm_symm.kNumBuffers, 4)
        self.assertEqual(magi_attn_comm_symm.kMaxSlots, 8)
        self.assertEqual(magi_attn_comm_symm.kDataUnitBytes, 16)
        self.assertEqual(magi_attn_comm_symm.kMaxDebugWaitTimeoutMs, 18446744073709)
        self.assertEqual(
            magi_attn_comm_symm.kMaxDebugWaitTimeoutMs,
            env.comm._MAX_DEBUG_WAIT_TIMEOUT_MS,
        )
        for spec_key, (_, buf_idx) in _SYMM_BUFFER_SPECS.items():
            self.assertGreaterEqual(buf_idx, 0, msg=spec_key)
            self.assertLess(buf_idx, magi_attn_comm_symm.kNumBuffers, msg=spec_key)
        _ensure_symm_comm_extension_loaded()

    def test_grpcoll_config_symm_num_slots_default_and_positional(self) -> None:
        self.assertEqual(GrpCollConfig().symm_num_slots, 4)
        self.assertEqual(GrpCollConfig(24, 6, 256, 6, 128).symm_num_slots, 4)
        self.assertEqual(
            GrpCollConfig.get_default_group_cast_config(8).symm_num_slots, 4
        )
        self.assertEqual(
            GrpCollConfig.get_default_group_reduce_config(8).symm_num_slots, 4
        )

    @parameterize("valid_slots", [2, 4, 8])
    def test_grpcoll_config_symm_num_slots_valid(self, valid_slots: int) -> None:
        cfg = GrpCollConfig(symm_num_slots=valid_slots)
        self.assertEqual(cfg.symm_num_slots, valid_slots)

    @parameterize("invalid_slots", [0, 1, -1, 9, 16, True, False, 1.5, "4", None])
    def test_grpcoll_config_symm_num_slots_invalid_raises(
        self, invalid_slots: object
    ) -> None:
        with self.assertRaisesRegex(ValueError, "symm_num_slots"):
            GrpCollConfig(symm_num_slots=invalid_slots)  # type: ignore[arg-type]

    def test_native_grpcoll_impl_enum_reexport(self) -> None:
        self.assertIs(NativeGrpCollImpl, EnumNativeGrpCollImpl)
        self.assertEqual(NativeGrpCollImpl.V1.value, "1")
        self.assertEqual(NativeGrpCollImpl.SYMM.value, "symm")
        self.assertEqual(
            list(NativeGrpCollImpl),
            [NativeGrpCollImpl.V1, NativeGrpCollImpl.SYMM],
        )

    def test_native_grpcoll_impl_default_when_unset(self) -> None:
        with _unset_env(NATIVE_GRPCOLL_ENV):
            self.assertIsNone(env.comm.native_grpcoll_impl())
            self.assertFalse(env.comm.is_native_grpcoll_enable())

    @parameterize(
        "case",
        [
            ("", None, False),
            ("0", None, False),
            ("1", NativeGrpCollImpl.V1, True),
            ("symm", NativeGrpCollImpl.SYMM, True),
        ],
    )
    def test_native_grpcoll_impl_valid_inputs(
        self, case: tuple[str, NativeGrpCollImpl | None, bool]
    ) -> None:
        raw_val, expected_impl, expected_enable = case
        with switch_env(NATIVE_GRPCOLL_ENV, raw_val):
            self.assertEqual(env.comm.native_grpcoll_impl(), expected_impl)
            self.assertEqual(env.comm.is_native_grpcoll_enable(), expected_enable)

    @parameterize(
        "invalid_raw",
        ["2", "-1", "true", "false", "SYMM", "v1", " symm "],
    )
    def test_native_grpcoll_impl_invalid_input_raises(self, invalid_raw: str) -> None:
        with switch_env(NATIVE_GRPCOLL_ENV, invalid_raw):
            with self.assertRaisesRegex(ValueError, "MAGI_ATTENTION_NATIVE_GRPCOLL"):
                env.comm.native_grpcoll_impl()
            with self.assertRaisesRegex(ValueError, "MAGI_ATTENTION_NATIVE_GRPCOLL"):
                env.comm.is_native_grpcoll_enable()

    def test_cuda_device_max_connections_default_when_unset(self) -> None:
        with _unset_env(CUDA_MAX_CONNECTIONS_ENV):
            self.assertEqual(env.general.cuda_device_max_connections(), 8)
            self.assertFalse(env.general.is_cuda_device_max_connections_one())

    @parameterize("raw_val", ["1", "4", "8", "32"])
    def test_cuda_device_max_connections_positive_values(self, raw_val: str) -> None:
        with switch_env(CUDA_MAX_CONNECTIONS_ENV, raw_val):
            expected = int(raw_val)
            self.assertEqual(env.general.cuda_device_max_connections(), expected)
            self.assertEqual(
                env.general.is_cuda_device_max_connections_one(), expected == 1
            )

    @parameterize("invalid_raw", ["0", "-1", "-8", "", "eight", "1.5"])
    def test_cuda_device_max_connections_invalid_input_raises(
        self, invalid_raw: str
    ) -> None:
        with switch_env(CUDA_MAX_CONNECTIONS_ENV, invalid_raw):
            with self.assertRaises(ValueError):
                env.general.cuda_device_max_connections()
            with self.assertRaises(ValueError):
                env.general.is_cuda_device_max_connections_one()

    def test_debug_wait_timeout_ms_default_when_unset(self) -> None:
        with _unset_env(DEBUG_WAIT_TIMEOUT_ENV):
            self.assertEqual(env.comm.grpcoll_symm_debug_wait_timeout_ms(), 0)

    @parameterize("raw_val", ["0", "1", "250", "5000", "18446744073709"])
    def test_debug_wait_timeout_ms_valid_inputs(self, raw_val: str) -> None:
        with switch_env(DEBUG_WAIT_TIMEOUT_ENV, raw_val):
            self.assertEqual(
                env.comm.grpcoll_symm_debug_wait_timeout_ms(), int(raw_val)
            )

    @parameterize(
        "invalid_raw",
        [
            "-1",
            "-500",
            "",
            "abc",
            "1.5",
            " 10",
            "10 ",
            "18446744073710",
            str(1 << 58),
        ],
    )
    def test_debug_wait_timeout_ms_invalid_inputs_raise(self, invalid_raw: str) -> None:
        with switch_env(DEBUG_WAIT_TIMEOUT_ENV, invalid_raw):
            with self.assertRaisesRegex(
                ValueError, "MAGI_ATTENTION_GRPCOLL_SYMM_DEBUG_WAIT_TIMEOUT_MS"
            ):
                env.comm.grpcoll_symm_debug_wait_timeout_ms()


if __name__ == "__main__":
    unittest.main()
