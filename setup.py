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

import ctypes
import importlib
import importlib.resources
import itertools
import os
import shutil
import subprocess
import sys
import sysconfig
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
from packaging.version import Version, parse
from setuptools import Extension, find_namespace_packages, setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

with open("./README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Note: ninja build requires include_dirs to be absolute paths
project_root = os.path.dirname(os.path.abspath(__file__))
PACKAGE_NAME = "magi_attention"
exe_extension = sysconfig.get_config_var("EXE")
USER_HOME = os.getenv("MAGI_ATTENTION_HOME")

# For CUDA13+: the cccl header path needs to be explicitly included
CUDA13_CCCL_PATH = os.path.join(
    os.getenv("CUDA_HOME", "/usr/local/cuda"), "include", "cccl"
)

# For CI: allow forcing C++11 ABI to match NVCR images that use C++11 ABI
FORCE_CXX11_ABI = os.getenv("MAGI_ATTENTION_FORCE_CXX11_ABI", "0") == "1"

# Skip building CUDA extension modules
SKIP_CUDA_BUILD = os.getenv("MAGI_ATTENTION_SKIP_CUDA_BUILD", "0") == "1"

# Since CUDA-12 might cause significant performance degradation compared to CUDA-13+,
# we set it to be disallowed by default. You can set the env variable `MAGI_ATTENTION_ALLOW_BUILD_WITH_CUDA12=1`
# to allow building with CUDA-12, but please be aware of the potential issues.
ALLOW_CUDA12 = os.getenv("MAGI_ATTENTION_ALLOW_BUILD_WITH_CUDA12", "0") == "1"

# NOTE: this flag now only works for `magi_attn_comm` to disable sm90 features
# to be compatible with other architectures such as sm80
# thus we won't put it into docs until all other extensions such as FFA supports architectures other than sm90
DISABLE_SM90_FEATURES = os.getenv("MAGI_ATTENTION_DISABLE_SM90_FEATURES", "0") == "1"

# NOTE: this flag now only works for `magi_attn_comm` to disable aggressive PTX instructions
# such as LD/ST tricks, as some CUDA version does not support `.L1::no_allocate`
# however, it is set default to `1` as `.L1::no_allocate` might not be safe to to load volatile data
# according to this issue: https://github.com/deepseek-ai/DeepEP/issues/136
# REVIEW: however, we well test it and find no correctness issue but a notable performance gain
# so in the future we might need to dig deeper into this
DISABLE_AGGRESSIVE_PTX_INSTRS = os.getenv("DISABLE_AGGRESSIVE_PTX_INSTRS", "1") == "1"

# We no longer build the flexible_flash_attention_cuda module
# instead, we only pre-build some common options with ref_block_size=None if PREBUILD_FFA is True
# and leave others built in jit mode
PREBUILD_FFA = os.getenv("MAGI_ATTENTION_PREBUILD_FFA", "1") == "1"

default_jobs = os.cpu_count()
PREBUILD_FFA_JOBS = int(
    os.getenv("MAGI_ATTENTION_PREBUILD_FFA_JOBS", str(default_jobs))
)
os.environ["MAX_JOBS"] = os.getenv("MAX_JOBS", str(default_jobs))

# You can also set the flags below to skip building other ext modules
SKIP_MAGI_ATTN_EXT_BUILD = (
    os.getenv("MAGI_ATTENTION_SKIP_MAGI_ATTN_EXT_BUILD", "0") == "1"
)
SKIP_MAGI_ATTN_COMM_BUILD = (
    os.getenv("MAGI_ATTENTION_SKIP_MAGI_ATTN_COMM_BUILD", "0") == "1"
)

BUILD_COMPUTE_CAPABILITY = os.getenv("MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY", "")

# Defaults to enable verbose building magi_attention
os.environ["MAGI_ATTENTION_BUILD_VERBOSE"] = "1"


title_left_str = "\n\n# -------------------     "
title_right_str = "     ------------------- #\n\n"


def is_in_info_stage() -> bool:
    return "info" in sys.argv[1]


def is_in_wheel_stage() -> bool:
    return "wheel" in sys.argv[1]


def is_in_bdist_wheel_stage() -> bool:
    return "bdist_wheel" == sys.argv[1]


def maybe_make_magi_cuda_extension(name, sources, *args, **kwargs) -> Extension | None:
    name = f"{PACKAGE_NAME}.{name}"

    is_skipped = kwargs.pop("is_skipped", False)

    if is_in_wheel_stage():
        build_repr_str = kwargs.pop(
            "build_repr_str", f"{title_left_str}Building {name}{title_right_str}"
        )
        skip_build_repr_str = kwargs.pop(
            "skip_build_repr_str",
            f"{title_left_str}Skipping Building {name}{title_right_str}",
        )
        if is_skipped:
            print(skip_build_repr_str)
        else:
            print(build_repr_str)

    if is_skipped:
        return None

    return CUDAExtension(name, sources, *args, **kwargs)


def get_cuda_bare_metal_version(cuda_dir) -> tuple[str, Version]:
    raw_output = subprocess.check_output(
        [cuda_dir + "/bin/nvcc", "-V"], universal_newlines=True
    )
    output = raw_output.split()
    release_idx = output.index("release") + 1
    bare_metal_version = parse(output[release_idx].split(",")[0])

    return raw_output, bare_metal_version


def get_device_compute_capability(
    with_minor: bool = True, with_a: bool = False, default_cap: str | None = None
) -> str:
    """Get the compute capability of the current CUDA device.
    Example: '80', '90', '100', etc.

    Args:
        with_minor (bool): Whether to include the minor version in the output.
            Defaults to ``True``.
        with_a (bool): Whether to append 'a' suffix to the capability.
            Defaults to ``False``.
        default_cap (str | None): The default capability to return if CUDA is not available.
            Defaults to ``None`` to raise an error if CUDA is not available.

    Returns:
        str: The compute capability of the current CUDA device.
    """
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if with_minor:  # include minor version, like 90, 100, 103
            capability = f"{major}{minor}"
        else:  # only major version with minor as 0, like 90, 100
            capability = f"{major}0"

        if with_a:  # include suffix 'a' like 90a, 100a
            capability += "a"
    else:
        if default_cap is not None:
            capability = default_cap
        else:
            raise RuntimeError("CUDA device is not available to get compute capability")

    return capability


def parse_compute_capabilities(capability_str: str) -> list[str]:
    """Parse a comma-separated string of compute capabilities.

    Args:
        capability_str: A comma-separated string like "90,100" or a single value like "90".

    Returns:
        A list of compute capability strings, e.g. ["90", "100"].
    """
    return [cap.strip() for cap in capability_str.split(",") if cap.strip()]


def get_gencode_flags(capabilities: list[str]) -> list[str]:
    """Generate nvcc -gencode flags for multiple compute capabilities.

    For each capability, a SASS code target is generated.
    Additionally, PTX is embedded for the highest capability to enable
    forward compatibility with future GPU architectures via JIT compilation.

    Args:
        capabilities: A list of compute capability strings, e.g. ["90", "100"].

    Returns:
        A list of nvcc flags, e.g. ["-gencode", "arch=compute_90,code=sm_90",
                                     "-gencode", "arch=compute_100,code=sm_100",
                                     "-gencode", "arch=compute_100,code=compute_100"].
    """
    flags = []
    for cap in capabilities:
        flags.extend(
            [
                "-gencode",
                f"arch=compute_{cap},code=sm_{cap}",
            ]
        )
    # Embed PTX for the highest capability for forward compatibility
    highest_cap = max(capabilities, key=lambda x: int(x))
    flags.extend(
        [
            "-gencode",
            f"arch=compute_{highest_cap},code=compute_{highest_cap}",
        ]
    )
    return flags


def resolve_build_capabilities() -> list[str]:
    """Resolve the target compute capabilities for the build.

    Reads from the MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY environment variable.
    Falls back to auto-detecting the current device capability if not set.
    Supports comma-separated values for multi-arch builds (e.g. "90,100").

    Returns:
        A list of compute capability strings, e.g. ["90", "100"].

    Raises:
        RuntimeError: If no valid capabilities are found or detection fails.
    """
    capability_str = BUILD_COMPUTE_CAPABILITY
    if capability_str == "":
        try:
            # NOTE: we've found the compilation fails with `sm103`
            # thus we only use the major version with minor as `0`,
            # i.e. only `sm80`, `sm90`, `sm100`, etc.
            capability_str = get_device_compute_capability(
                with_minor=False, with_a=False, default_cap=None
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to detect device compute capability. "
                "Please set the env variable `MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY` manually. "
                "e.g. `MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY=90,100`  "
                "Original error: " + str(e)
            ) from e

    capabilities = parse_compute_capabilities(capability_str)
    if not capabilities:
        raise RuntimeError(
            "No valid compute capabilities found. "
            "Please set `MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY` to a comma-separated list, "
            "e.g. `MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY=90,100`"
        )

    return capabilities


# Copied from https://github.com/deepseek-ai/DeepEP/blob/main/setup.py
# Wheel specific: The wheels only include the soname of the host library (libnvshmem_host.so.X)
def get_nvshmem_host_lib_name():
    for path in importlib.resources.files("nvidia.nvshmem").iterdir():
        for file in path.rglob("libnvshmem_host.so.*"):
            return file.name
    raise ModuleNotFoundError("libnvshmem_host.so not found")


def check_if_cuda_home_none(global_option: str) -> None:
    if CUDA_HOME is not None:
        return
    # Warn instead of error: users may be downloading prebuilt wheels; nvcc not required in that case.
    warnings.warn(
        f"{global_option} was requested, but nvcc was not found.  Are you sure your environment has nvcc available?  "
        "If you're installing within a container from https://hub.docker.com/r/pytorch/pytorch, "
        "only images whose names contain 'devel' will provide nvcc."
    )


def nvcc_threads_args() -> list[str]:
    nvcc_threads = os.getenv("NVCC_THREADS") or "2"
    return ["--threads", nvcc_threads]


def init_ext_modules() -> None:
    if is_in_info_stage():
        print(f"\n{torch.__version__=}\n")

    check_if_cuda_home_none(PACKAGE_NAME)

    # HACK: The compiler flag -D_GLIBCXX_USE_CXX11_ABI is set to be the same as
    # torch._C._GLIBCXX_USE_CXX11_ABI
    # https://github.com/pytorch/pytorch/blob/8472c24e3b5b60150096486616d98b7bea01500b/torch/utils/cpp_extension.py#L920
    if FORCE_CXX11_ABI:
        torch._C._GLIBCXX_USE_CXX11_ABI = True


def build_magi_attn_ext_module(
    csrc_dir: Path,
) -> None:
    """
    Manually triggers the CMake build process for the 'magi_attn_ext' shared library.

    Unlike standard setuptools extensions, this module uses CMake to manage complex
    C++ dependencies and build configurations

    Returns:
        None: This function returns None because it compiles the library manually
              via subprocess calls, rather than returning a setuptools.Extension
              object for setuptools to handle.
    """
    if not is_in_wheel_stage():
        return

    # Check Environment Skip Flag
    # Allows users to bypass this specific build step via environment variable,
    # useful for CI/CD or partial rebuilds.
    if SKIP_MAGI_ATTN_EXT_BUILD:
        return None

    # Path Configuration
    # Define the absolute path to the extension source and the build directory.
    # We use an "out-of-source" build strategy (creating a separate 'build' folder)
    # to keep the source tree clean.
    magi_attn_ext_dir_abs = csrc_dir / "extensions"
    build_dir = magi_attn_ext_dir_abs / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    print(f"{title_left_str}Building magi_attn_ext with CMake{title_right_str}")

    # Resolve target compute capabilities and format for CMake
    # CMake CUDA_ARCHITECTURES expects a semicolon-separated list, e.g. "90;100"
    capabilities = resolve_build_capabilities()
    cmake_cuda_archs = ";".join(capabilities)

    if is_in_info_stage() or is_in_wheel_stage():
        print(f"Building magi_attn_ext for CUDA architectures: {cmake_cuda_archs}")

    # CMake Configuration Step
    # We invoke 'cmake' to generate the build system (Makefiles).
    # Critical Flag: -DCMAKE_PREFIX_PATH
    # This tells CMake where to find the PyTorch C++ installation (LibTorch),
    # ensuring we link against the correct Torch libraries matching the Python environment.
    # -DMAGI_CUDA_ARCHITECTURES passes the target GPU architectures for multi-arch builds.
    # We use a custom variable name because PyTorch's find_package(Torch) overrides
    # CMAKE_CUDA_ARCHITECTURES to OFF and injects its own -gencode flags.
    subprocess.check_call(
        [
            "cmake",
            str(magi_attn_ext_dir_abs),  # Explicitly point to the source directory
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
            f"-DMAGI_CUDA_ARCHITECTURES={cmake_cuda_archs}",
        ],
        cwd=build_dir,
    )

    # Compilation Step
    # We invoke 'make' to actually compile the C++ code using the generated Makefiles.
    subprocess.check_call(
        ["make", f"-j{os.environ.get('MAX_JOBS', '8')}"],
        cwd=build_dir,
    )

    # Return None to indicate to setuptools that it does not need to manage
    # this extension, as we have successfully built it manually above.
    return None


def build_magi_attn_comm_module(
    repo_dir: Path,
    csrc_dir: Path,
    common_dir: Path,
    extensions_dir: Path,
    cutlass_dir: Path,
) -> Extension | None:
    """
    Constructs the CUDA extension configuration for the 'magi_attn_comm' module.
    This module handles communication primitives (likely for distributed attention),
    leveraging NVSHMEM for efficient GPU-to-GPU data movement.
    """
    # Check Environment Skip Flag
    # Allows users to bypass this specific build step via environment variable,
    # useful for CI/CD or partial rebuilds.
    if SKIP_MAGI_ATTN_COMM_BUILD:
        return None

    # Resolve target compute capabilities for multi-arch builds
    capabilities = resolve_build_capabilities()

    if is_in_info_stage() or is_in_wheel_stage():
        print(f"Building magi_attn_comm for compute capabilities: {capabilities}")

    # ---   for grpcoll submodule   --- #

    # NVSHMEM Detection Logic
    # NVSHMEM is a library that allows GPUs to communicate directly.
    # We attempt to locate it via environment variables or installed Python packages.
    disable_nvshmem = False
    nvshmem_dir = os.getenv("NVSHMEM_DIR", None)
    nvshmem_host_lib = "libnvshmem_host.so"

    if nvshmem_dir is None:
        try:
            # Attempt to find NVSHMEM within the installed 'nvidia.nvshmem' python package
            nvshmem_dir = importlib.util.find_spec(  # type: ignore[union-attr,index]
                "nvidia.nvshmem"
            ).submodule_search_locations[0]
            nvshmem_host_lib = get_nvshmem_host_lib_name()
            import nvidia.nvshmem as nvshmem  # noqa: F401

            if is_in_info_stage():
                print(
                    f"`NVSHMEM_DIR` is not specified, thus found from system module: {nvshmem_dir}"
                )
        except (ModuleNotFoundError, AttributeError, IndexError):
            # If neither env var nor python package is found, disable NVSHMEM features
            if is_in_info_stage():
                warnings.warn(
                    "Since `NVSHMEM_DIR` is not specified, and the system nvshmem module is not installed, "
                    "then all relative features used in native group collective comm kernels are disabled\n"
                )
            disable_nvshmem = True
    else:
        if is_in_info_stage():
            print(f"Found specified `NVSHMEM_DIR`: {nvshmem_dir}")
        disable_nvshmem = False

    # Validation: Ensure the directory actually exists if we aren't disabling it
    if not disable_nvshmem:
        assert os.path.exists(
            nvshmem_dir  # type: ignore[arg-type]
        ), f"The specified NVSHMEM directory does not exist: {nvshmem_dir}"

    # Path Setup
    # Define absolute and relative paths for the communication source code (grpcoll)
    magi_attn_comm_dir_abs = csrc_dir / "comm"
    grpcoll_dir_abs = magi_attn_comm_dir_abs / "grpcoll"
    grpcoll_dir_rel = grpcoll_dir_abs.relative_to(repo_dir)

    # Generate instantiations
    inst_dir_abs = grpcoll_dir_abs / "instantiations"
    inst_dir_abs.mkdir(parents=True, exist_ok=True)

    gen_script = grpcoll_dir_abs / "generate_inst.py"
    if gen_script.exists() and not is_in_info_stage():
        print(f"Running {gen_script} to generate instantiation files...")
        subprocess.check_call([sys.executable, str(gen_script)], cwd=repo_dir)

    # Source File Collection
    # Initialize list of source files required for compilation
    sources = [
        f"{grpcoll_dir_rel}/buffer.cpp",  # Host-side buffer management
        f"{grpcoll_dir_rel}/kernels/runtime.cu",  # CUDA runtime helpers
        f"{grpcoll_dir_rel}/kernels/layout.cu",  # Memory layout management
    ]

    # Add instantiation files automatically.
    # Large CUDA projects often split template instantiations into separate files
    # to parallelize compilation and reduce build time.
    inst_dir_rel = f"{grpcoll_dir_rel}/instantiations"
    inst_dir_abs = grpcoll_dir_abs / "instantiations"
    if inst_dir_abs.exists():
        # Intranode: Communication within the same node (e.g., NVLink)
        for file in inst_dir_abs.glob("intranode_*.cu"):
            sources.append(f"{inst_dir_rel}/{file.name}")
        # Internode: Communication across nodes (e.g., IB/RoCE via NVSHMEM)
        for file in inst_dir_abs.glob("internode_*.cu"):
            sources.append(f"{inst_dir_rel}/{file.name}")

    # Add specific kernel implementations
    sources.append(f"{grpcoll_dir_rel}/kernels/intranode_notify_kernel.cu")
    sources.append(f"{grpcoll_dir_rel}/kernels/internode_ll.cu")  # Low-latency kernels
    sources.append(f"{grpcoll_dir_rel}/kernels/internode_notify_kernel.cu")
    sources.append(f"{grpcoll_dir_rel}/kernels/internode_utils.cu")

    # Include Directories
    # Specify where the compiler looks for header files (.h/.cuh)
    # CUDA13_CCCL_PATH: C++ Core Compute Libraries (modern CUDA standard libs)
    include_dirs = [
        CUDA13_CCCL_PATH,
        common_dir,
        extensions_dir,
        cutlass_dir,
        grpcoll_dir_abs,
        grpcoll_dir_abs / "kernels",
    ]

    # Compiler Flags
    # Flags for the standard C++ compiler (gcc/g++)
    cxx_flags = [
        "-O3",  # Maximize optimization
        "-std=c++20",  # Match the standard required by recent PyTorch headers
        "-Wno-deprecated-declarations",  # Suppress warnings about deprecated code
        "-Wno-unused-variable",  # Suppress warnings about unused variables
        "-Wno-sign-compare",  # Suppress signed/unsigned comparison warnings
        "-Wno-reorder",  # Suppress member initialization order warnings
        "-Wno-attributes",
        # "-ftime-report",  # Uncomment for profiling compilation time
    ]

    # Flags for the NVIDIA CUDA Compiler (nvcc)
    nvcc_flags = [
        "-O3",
        "-Xptxas",  # Pass arguments to ptxas (PTX assembler)
        "-v",  # Verbose output
        "-std=c++20",  # Set the standard for both CUDA and host compilation
        "-lineinfo",  # Generate line-number information for profiling
        # "-Xcompiler",  # Uncomment for profiling compilation time
        # "-ftime-report",  # Uncomment for profiling compilation time
    ]

    # Generate -gencode flags for all target compute capabilities
    nvcc_flags.extend(get_gencode_flags(capabilities))

    # Initialize lists for linking configuration
    library_dirs = []
    nvcc_dlink = []  # Device link flags (critical for RDC - Relocatable Device Code)
    extra_link_args = []

    # Linking against sibling extension
    # If the base 'magi_attn_ext' library exists, link against it.
    # otherwise, raise an error to inform the user to build it first.
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    magi_attn_ext_lib = repo_dir / PACKAGE_NAME / f"magi_attn_ext{ext_suffix}"

    if magi_attn_ext_lib.exists():
        # 1. Add the directory containing the library to the linker search path
        lib_dir = str(magi_attn_ext_lib.parent)
        extra_link_args.append(f"-L{lib_dir}")

        # 2. Link against the specific filename instead of the absolute path.
        # Using '-l::filename' (or '-l:filename') ensures the linker records
        # only the filename in the 'DT_NEEDED' section of the ELF header,
        # avoiding hardcoded absolute paths from the build environment.
        extra_link_args.append(f"-l:{magi_attn_ext_lib.name}")

        # 3. Set RPATH to $ORIGIN so the loader looks for dependencies in
        # the same directory as the extension at runtime.
        # Use '\$ORIGIN' to prevent the shell or compiler from expanding it as a variable.
        extra_link_args.append("-Wl,-rpath,$ORIGIN")
    elif not is_in_info_stage():
        raise RuntimeError(
            f"Sibling extension library not found: {magi_attn_ext_lib}. "
            "Make sure to build `magi_attn_ext` first since `magi_attn_comm` depends on it. "
            "You might need to check whether `MAGI_ATTENTION_SKIP_MAGI_ATTN_EXT_BUILD` "
            "is accidentally set to `1`."
        )

    # NVSHMEM Configuration (Conditional)
    if disable_nvshmem:
        # Define macro to disable code paths relying on NVSHMEM
        cxx_flags.append("-DDISABLE_NVSHMEM")
        nvcc_flags.append("-DDISABLE_NVSHMEM")
    else:
        # Enable NVSHMEM: Add includes, library paths, and link flags
        include_dirs.extend([f"{nvshmem_dir}/include"])  # type: ignore[list-item]
        library_dirs.extend([f"{nvshmem_dir}/lib"])

        # -dlink and -lnvshmem_device are required for device-side linking
        nvcc_dlink.extend(["-dlink", f"-L{nvshmem_dir}/lib", "-lnvshmem_device"])
        # Also add gencode flags to nvcc_dlink so PyTorch's _get_cuda_arch_flags()
        # does not try to auto-detect GPU architectures (which crashes in GPU-less
        # build environments with IndexError: list index out of range).
        nvcc_dlink.extend(get_gencode_flags(capabilities))

        # Host-side linking
        extra_link_args.extend(
            [
                f"-l:{nvshmem_host_lib}",  # Link host library
                "-l:libnvshmem_device.a",  # Link static device library
                f"-Wl,-rpath,{nvshmem_dir}/lib",  # Add runtime search path
            ]
        )

    # SM90 (Hopper) Feature Configuration
    if DISABLE_SM90_FEATURES:
        # If SM90 features (FP8, TMA, etc.) are disabled globally:
        cxx_flags.append("-DDISABLE_SM90_FEATURES")
        nvcc_flags.append("-DDISABLE_SM90_FEATURES")
        cxx_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")
        nvcc_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")

        # Logic enforcement: If we can't use SM90 features, we likely can't use
        # the advanced internode kernels that depend on them, so NVSHMEM must be disabled.
        assert disable_nvshmem
    else:
        # CUDA 12 / SM90 Enabled settings
        # -rdc=true: Enable Relocatable Device Code. This is usually required for
        #            NVSHMEM or when calling device functions across translation units.
        nvcc_flags.extend(["-rdc=true", "--ptxas-options=--register-usage-level=10"])

        # Aggressive PTX instructions optimization
        # Some custom PTX assembly tricks (like specific LD/ST cache hints) might
        # not be supported or safe in all environments.
        if DISABLE_AGGRESSIVE_PTX_INSTRS:
            cxx_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")
            nvcc_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")

    # Final Argument Assembly
    extra_compile_args = {
        "cxx": cxx_flags,
        "nvcc": nvcc_flags,
    }
    # Only add 'nvcc_dlink' if we actually have device link flags (i.e., NVSHMEM is on)
    if len(nvcc_dlink) > 0:
        extra_compile_args["nvcc_dlink"] = nvcc_dlink

    # Extension Creation
    # Calls a wrapper function to instantiate the actual setuptools Extension object.
    return maybe_make_magi_cuda_extension(
        name="magi_attn_comm",
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        sources=sources,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _nccl_version_tuple_to_code(major: int, minor: int, patch: int) -> int:
    if major <= 2 and minor <= 8:
        return major * 1000 + minor * 100 + patch
    return major * 10000 + minor * 100 + patch


MAGI_ATTN_COMM_SYMM_MIN_NCCL_VERSION_CODE = 23004


def get_torch_nccl_version() -> tuple[object, int]:
    raw_torch_ver = torch.cuda.nccl.version()
    if isinstance(raw_torch_ver, tuple):
        major, minor, patch = (int(x) for x in raw_torch_ver)
        return raw_torch_ver, _nccl_version_tuple_to_code(major, minor, patch)
    return raw_torch_ver, int(raw_torch_ver)


def find_nccl_for_symm() -> tuple[Path | None, Path | None, int]:
    """Locate the NCCL shared library loaded in the current process and verify headers.

    Uses ``dladdr`` on ``ncclGetVersion`` from ``libnccl.so.2`` (loaded by ``torch``),
    resolves the matching ``include`` directory, verifies that both ``<nccl.h>`` and
    ``<nccl_device/core.h>`` exist, and returns ``(extra_include_dir, extra_lib_dir,
    torch_nccl_version_code)``.
    """
    _, torch_nccl_version_code = get_torch_nccl_version()

    try:
        nccl_lib = ctypes.CDLL("libnccl.so.2")
    except OSError as e:
        raise RuntimeError(
            "Failed to load libnccl.so.2 via ctypes while configuring magi_attn_comm_symm."
        ) from e

    nccl_get_version = nccl_lib.ncclGetVersion
    nccl_get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    nccl_get_version.restype = ctypes.c_int
    loaded_version = ctypes.c_int(0)
    rc = nccl_get_version(ctypes.byref(loaded_version))
    if rc != 0 or loaded_version.value != torch_nccl_version_code:
        raise RuntimeError(
            f"Loaded libnccl.so.2 version ({loaded_version.value}, rc={rc}) does not match "
            f"torch.cuda.nccl.version() ({torch_nccl_version_code})."
        )

    sym_addr = ctypes.cast(nccl_lib.ncclGetVersion, ctypes.c_void_p).value
    if not sym_addr:
        raise RuntimeError(
            "Failed to obtain symbol address for ncclGetVersion from libnccl.so.2."
        )

    libc = ctypes.CDLL(None)
    dladdr = libc.dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    dl_info = _DlInfo()
    if (
        dladdr(ctypes.c_void_p(sym_addr), ctypes.byref(dl_info)) == 0
        or not dl_info.dli_fname
    ):
        raise RuntimeError(
            "dladdr failed to resolve the shared object path for ncclGetVersion."
        )

    nccl_so_path = Path(os.fsdecode(dl_info.dli_fname)).resolve()
    lib_dir = nccl_so_path.parent

    system_lib_dirs = {
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/lib/aarch64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/lib64"),
        Path("/usr/lib"),
        Path("/lib"),
    }
    if lib_dir in system_lib_dirs:
        include_dir = Path("/usr/include")
        extra_include_dir: Path | None = None
        extra_lib_dir: Path | None = None
    elif lib_dir.name in ("lib", "lib64"):
        include_dir = lib_dir.parent / "include"
        extra_include_dir = include_dir
        extra_lib_dir = lib_dir
    else:
        raise RuntimeError(
            f"Cannot map NCCL library directory {lib_dir} (from {nccl_so_path}) to an include directory."
        )

    nccl_header = include_dir / "nccl.h"
    nccl_dev_core_header = include_dir / "nccl_device" / "core.h"
    if not nccl_header.is_file() or not nccl_dev_core_header.is_file():
        raise RuntimeError(
            f"Required NCCL symmetric-memory headers missing for {nccl_so_path}: "
            f"expected {nccl_header} (exists={nccl_header.is_file()}) and "
            f"{nccl_dev_core_header} (exists={nccl_dev_core_header.is_file()})."
        )

    return extra_include_dir, extra_lib_dir, torch_nccl_version_code


def build_magi_attn_comm_symm_module(
    repo_dir: Path,
    csrc_dir: Path,
    common_dir: Path,
    extensions_dir: Path,
) -> Extension | None:
    """Construct the non-RDC AOT CUDA extension for ``magi_attn_comm_symm``."""
    raw_torch_nccl_ver, torch_nccl_version_code = get_torch_nccl_version()
    if torch_nccl_version_code < MAGI_ATTN_COMM_SYMM_MIN_NCCL_VERSION_CODE:
        print(
            f"{title_left_str}Skipping Building {PACKAGE_NAME}.magi_attn_comm_symm: "
            f"requires NCCL >= 2.30.4 ({MAGI_ATTN_COMM_SYMM_MIN_NCCL_VERSION_CODE}), "
            f"got torch.cuda.nccl.version()={raw_torch_nccl_ver!r} "
            f"({torch_nccl_version_code}){title_right_str}",
            flush=True,
        )
        return None

    capabilities = resolve_build_capabilities()
    (
        extra_nccl_include_dir,
        extra_nccl_lib_dir,
        torch_nccl_version_code,
    ) = find_nccl_for_symm()

    if is_in_info_stage() or is_in_wheel_stage():
        print(
            f"Building magi_attn_comm_symm for compute capabilities: {capabilities}, "
            f"NCCL version code: {torch_nccl_version_code}"
        )

    grpcoll_symm_dir_abs = csrc_dir / "comm" / "grpcoll_symm"
    sources = sorted(
        str(path.relative_to(repo_dir))
        for pattern in ("*.cpp", "*.cu")
        for path in grpcoll_symm_dir_abs.rglob(pattern)
    )
    if not sources:
        raise RuntimeError(
            f"No C++/CUDA source files found under {grpcoll_symm_dir_abs}."
        )

    include_dirs: list[str | Path] = []
    if extra_nccl_include_dir is not None:
        include_dirs.append(extra_nccl_include_dir)
    include_dirs.extend(
        [
            CUDA13_CCCL_PATH,
            common_dir,
            extensions_dir,
            grpcoll_symm_dir_abs / "include",
            grpcoll_symm_dir_abs,
        ]
    )

    common_defines = [
        f"-DMAGI_SYMM_TORCH_NCCL_VERSION_CODE={torch_nccl_version_code}",
        "-DDISABLE_NVSHMEM",
    ]

    cxx_flags = [
        "-O3",
        "-std=c++20",
        "-Wno-deprecated-declarations",
        "-Wno-unused-variable",
        "-Wno-sign-compare",
        "-Wno-reorder",
        "-Wno-attributes",
        *common_defines,
    ]

    # Non-RDC and IEEE-754 compliant (no -rdc=true and no -use_fast_math).
    nvcc_flags = [
        "-O3",
        "-Xptxas",
        "-v",
        "-std=c++20",
        "-lineinfo",
        *common_defines,
        *get_gencode_flags(capabilities),
    ]

    library_dirs: list[str] = []
    if extra_nccl_lib_dir is not None:
        library_dirs.append(str(extra_nccl_lib_dir))

    extra_link_args: list[str] = []
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    magi_attn_ext_lib = repo_dir / PACKAGE_NAME / f"magi_attn_ext{ext_suffix}"

    if magi_attn_ext_lib.exists():
        lib_dir = str(magi_attn_ext_lib.parent)
        extra_link_args.append(f"-L{lib_dir}")
        extra_link_args.append(f"-l:{magi_attn_ext_lib.name}")
        extra_link_args.append("-Wl,-rpath,$ORIGIN")
    elif not is_in_info_stage():
        raise RuntimeError(
            f"Sibling extension library not found: {magi_attn_ext_lib}. "
            "Make sure to build `magi_attn_ext` first since `magi_attn_comm_symm` depends on it. "
            "You might need to check whether `MAGI_ATTENTION_SKIP_MAGI_ATTN_EXT_BUILD` "
            "is accidentally set to `1`."
        )

    # Link NCCL by SONAME without a hardcoded NCCL RPATH so the dynamic loader reuses PyTorch's instance.
    extra_link_args.append("-l:libnccl.so.2")

    return maybe_make_magi_cuda_extension(
        name="magi_attn_comm_symm",
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        sources=sources,
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
        extra_link_args=extra_link_args,
    )


def prebuild_ffa_kernels() -> None:
    if not is_in_wheel_stage():
        return

    if not PREBUILD_FFA:
        print(f"{title_left_str}Skipping Prebuilding FFA JIT kernels{title_right_str}")
        return

    _, bare_metal_version = get_cuda_bare_metal_version(CUDA_HOME)
    if bare_metal_version < Version("13.0"):
        if not ALLOW_CUDA12:
            raise RuntimeError(
                "We recommend installing Flex-Flash-Attention on well-tested CUDA 13.0 and above. "
                "Otherwise, there may be significant performance degradation; "
                "for example, some WGMMA instructions on Hopper may become synchronous."
                "If you still want to proceed with CUDA 12, please set the environment variable "
                "`MAGI_ATTENTION_ALLOW_BUILD_WITH_CUDA12=1` and be aware of the potential performance issues."
            )
        else:
            warnings.warn(
                f"CUDA version {bare_metal_version} detected and you have allowed building with CUDA 12, "
                f"but please be aware that building Flex-Flash-Attention with CUDA 12 may lead to "
                f"significant performance degradation; "
                f"for example, some WGMMA instructions on Hopper may become synchronous. "
                f"Thus, we recommend using CUDA 13.0 or above."
            )

    # Check if sibling extension exists
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    magi_attn_ext_lib = repo_dir / PACKAGE_NAME / f"magi_attn_ext{ext_suffix}"
    if not magi_attn_ext_lib.exists():
        raise RuntimeError(
            f"Sibling extension library not found: {magi_attn_ext_lib}. "
            "Make sure to build `magi_attn_ext` first since `ffa` depends on it. "
            "You might need to check whether `MAGI_ATTENTION_SKIP_MAGI_ATTN_EXT_BUILD` "
            "is accidentally set to `1`."
        )

    print(
        f"{title_left_str}Prebuilding FFA JIT kernels (ref_block_size=None){title_right_str}"
        "NOTE: this progress may take around 10~20 minutes for the first time.\n"
    )

    # During build time, the package isn't installed yet. Fall back to source tree import.
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        from magi_attention.common.jit import env as jit_env
        from magi_attention.functional._flex_flash_attn_jit import get_ffa_jit_spec
    except ModuleNotFoundError as e:
        raise RuntimeError(
            f"Prebuild failed: cannot import {PACKAGE_NAME} during build. "
            "Ensure source tree is available. Error: "
        ) from e

    # Prebuild level: set MAGI_ATTENTION_PREBUILD_LEVEL=ci in CI yaml,
    # defaults to "lite" for local builds.
    prebuild_level = os.environ.get("MAGI_ATTENTION_PREBUILD_LEVEL", "lite").lower()
    print(f"[prebuild] level={prebuild_level!r}", flush=True)
    directions = ["fwd", "bwd"]
    head_dims = [64, 128]
    compute_output_dtype_tuples = [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
    ]
    disable_dkv_atomic_reductions = [False, True]
    deterministics = [False]
    range_merges = [False]
    cat_gqas = [False]

    combos = itertools.product(
        directions,
        head_dims,
        compute_output_dtype_tuples,
        disable_dkv_atomic_reductions,
        deterministics,
        range_merges,
        cat_gqas,
    )
    # Each combo is a tuple of scalars; extend with sparse/gqa fields below.
    base_combos = [
        (
            *c,
            False,
            False,
            False,
            1,
            1,
            False,
        )  # block_sparse, index_sparse, bwd_inner_loop_k, pack_gqa_factor, sparse_k_block_size, return_max_logits
        for c in combos
    ]

    # CI mode: collect the exact kernel specs declared by test classes via
    # the standard precompile_kernel_specs() interface. This replaces the old
    # hand-maintained lists (precompile_sparse_tests.py + ci_dense_features)
    # and stays in sync with test @parameterize sweeps automatically.
    ci_test_specs: dict[str, Any] = {}
    if prebuild_level == "ci":
        try:
            from magi_attention.testing.precompile import collect_test_kernel_specs

            ci_test_specs = collect_test_kernel_specs(repo_root=project_root)
            print(
                f"[prebuild] CI mode: collected {len(ci_test_specs)} test kernel specs "
                f"via collect_test_kernel_specs()",
                flush=True,
            )
        except Exception as e:
            # Do not publish a CI wheel with missing test kernels.
            raise RuntimeError(
                f"[prebuild] CI mode: failed to collect test kernel specs: {e}"
            ) from e

    # URIs already covered by the test specs — skip duplicates to avoid
    # two concurrent ninja builds racing in the same kernel directory.
    _ci_test_uri_set = set(ci_test_specs.keys())

    # prebuild the kernels in parallel for the determined options
    def _build_one(args):
        (
            direction,
            head_dim,
            compute_output_dtype_tuple,
            disable_dkv_atomic_reduction,
            deterministic,
            range_merge,
            cat_gqa,
            block_sparse,
            index_sparse,
            bwd_inner_loop_k,
            pack_gqa_factor,
            sparse_k_block_size,
            return_max_logits,
        ) = args

        compute_dtype, output_dtype = compute_output_dtype_tuple
        pack_gqa = pack_gqa_factor > 1
        _is_sparse = block_sparse or index_sparse

        # Sparse FWD: output_dtype=compute_dtype (no fp32 accum needed since no atomic),
        # disable_dkv_atomic_reduction=True (each Q only processed by one CTA),
        # ref_block_size=(128,128) forced (sparse paths fix tile size).
        ref_block_size = None
        if direction == "fwd" and _is_sparse:
            output_dtype = compute_dtype
            disable_dkv_atomic_reduction = True
            ref_block_size = (128, 128)

        # Sparse BWD dtype derivation:
        #   dq_dtype: fp32 (inner, needs atomic) or native (outer, direct store)
        #   dkv_dtype: fp32 (inner for InnerLoopK) — prebuild doesn't generate InnerLoopQ+no_atomic combo
        disable_dq_atomic_reduction = False
        if direction == "bwd":
            if _is_sparse and bwd_inner_loop_k:
                disable_dq_atomic_reduction = True
            dq_dtype = compute_dtype if disable_dq_atomic_reduction else torch.float32
            dkv_dtype = torch.float32
        else:
            dq_dtype = None
            dkv_dtype = None

        spec, uri = get_ffa_jit_spec(
            arch=(9, 0),
            direction=direction,
            head_dim=head_dim,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype if direction == "fwd" else None,
            softcap=False,
            disable_atomic_reduction=disable_dkv_atomic_reduction,
            disable_dq_atomic_reduction=disable_dq_atomic_reduction,
            deterministic=deterministic,
            ref_block_size=ref_block_size,
            range_merge=range_merge,
            swap_ab=False,
            pack_gqa=pack_gqa,
            cat_gqa=cat_gqa,
            pack_gqa_factor=pack_gqa_factor,
            block_sparse=block_sparse,
            index_sparse=index_sparse,
            bwd_inner_loop_k=bwd_inner_loop_k,
            profile_mode=False,
            return_max_logits=return_max_logits,
            dq_dtype=dq_dtype,
            dkv_dtype=dkv_dtype,
            sparse_k_block_size=sparse_k_block_size,
        )
        if uri in _ci_test_uri_set:
            return f"{uri} (deduped with test spec)"
        return _build_and_install(uri, spec)

    def _build_and_install(uri, spec):
        """Build a kernel spec and copy artifacts from JIT to AOT directory."""
        spec.build()
        src_dir = (jit_env.MAGI_ATTENTION_JIT_DIR / uri).resolve()
        dst_dir = (jit_env.MAGI_ATTENTION_AOT_DIR / uri).resolve()
        if src_dir.exists():
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        return uri

    all_combos = base_combos
    n_total = len(all_combos) + len(ci_test_specs)
    n_done = 0
    n_failed = 0
    t_start = time.time()
    print(
        f"[prebuild] building {n_total} kernels "
        f"({len(base_combos)} base + {len(ci_test_specs)} ci-test) "
        f"with {PREBUILD_FFA_JOBS} parallel jobs",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=PREBUILD_FFA_JOBS) as ex:
        futs: dict = {ex.submit(_build_one, c): c for c in all_combos}
        futs.update(
            {
                ex.submit(_build_and_install, uri, spec): uri
                for uri, spec in ci_test_specs.items()
            }
        )
        for fut in as_completed(futs):
            c = futs[fut]
            n_done += 1
            elapsed = time.time() - t_start
            try:
                uri = fut.result()
                print(
                    f"[prebuild {n_done}/{n_total}] ({elapsed:.0f}s) OK: {uri}",
                    flush=True,
                )
            except Exception as e:
                n_failed += 1
                if prebuild_level == "ci":
                    print(
                        f"[prebuild {n_done}/{n_total}] ({elapsed:.0f}s) "
                        f"WARNING: skipping invalid combo {c}: {e}",
                        flush=True,
                    )
                else:
                    raise RuntimeError(f"Prebuild failed for {c}: {e}") from e
    print(
        f"[prebuild] finished: {n_done - n_failed}/{n_total} ok, "
        f"{n_failed} failed/skipped, total {time.time() - t_start:.0f}s",
        flush=True,
    )
    if n_failed and prebuild_level == "ci":
        print(
            "[prebuild WARNING] some kernels failed to prebuild — the "
            "corresponding tests will JIT-compile at runtime and may be slow "
            "or time out.",
            flush=True,
        )


# build ext modules
ext_modules = []
if not SKIP_CUDA_BUILD:
    # define some paths for the ext modules below
    repo_dir = Path(project_root)
    csrc_dir = repo_dir / PACKAGE_NAME / "csrc"
    common_dir = csrc_dir / "common"
    extensions_dir = csrc_dir / "extensions"
    cutlass_dir = csrc_dir / "cutlass" / "include"

    # build magi attn ext module
    build_magi_attn_ext_module(
        csrc_dir=csrc_dir,
    )

    # optionally prebuild FFA JIT kernels (ref_block_size=None)
    prebuild_ffa_kernels()

    # init before building any ext module
    init_ext_modules()

    # build magi attn comm module
    magi_attn_comm_module = build_magi_attn_comm_module(
        repo_dir=repo_dir,
        csrc_dir=csrc_dir,
        common_dir=common_dir,
        extensions_dir=extensions_dir,
        cutlass_dir=cutlass_dir,
    )
    if magi_attn_comm_module is not None:
        ext_modules.append(magi_attn_comm_module)

    # build magi attn comm symm module
    magi_attn_comm_symm_module = build_magi_attn_comm_symm_module(
        repo_dir=repo_dir,
        csrc_dir=csrc_dir,
        common_dir=common_dir,
        extensions_dir=extensions_dir,
    )
    if magi_attn_comm_symm_module is not None:
        ext_modules.append(magi_attn_comm_symm_module)
else:
    print(f"{title_left_str}Skipping CUDA build{title_right_str}")


# customize build extension
class MagiAttnBuildExtension(BuildExtension):
    """
    A BuildExtension that switches its behavior based on the command.

    - For development installs (`pip install -e .`), it caches build artifacts
      in the local `./build` directory for faster re-compilation.

    - For building a distributable wheel (`python -m build --wheel`), it uses
      the default temporary directory behavior of PyTorch's BuildExtension to
      ensure robust and correct packaging.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def initialize_options(self) -> None:
        super().initialize_options()

        # Core logic: check if wheel build is running. 'bdist_wheel' is triggered by `python -m build`.
        if not is_in_bdist_wheel_stage():
            # If not building a wheel (i.e., dev install like `pip install -e .`), enable local caching
            print("Development mode detected: Caching build artifacts in build/")
            self.build_temp = os.path.join(project_root, "build", "temp")
            self.build_lib = os.path.join(project_root, "build", "lib")

            # Ensure directories exist
            os.makedirs(self.build_temp, exist_ok=True)
            os.makedirs(self.build_lib, exist_ok=True)
        else:
            # If building a wheel, rely on the default PyTorch behavior so .so files are correctly packaged
            print(
                "Wheel build mode detected: Using default temporary directories in /tmp/ for robust packaging."
            )


# init cmdclass
cmdclass = {"bdist_wheel": _bdist_wheel, "build_ext": MagiAttnBuildExtension}


# setup
setup(
    name=PACKAGE_NAME,
    packages=find_namespace_packages(
        exclude=(
            "build",
            "tests",
            "dist",
            "docs",
            "tools",
            "assets",
            "scripts",
            "extensions",
            "examples",
        )
    ),
    # package data is defined in pyproject.toml
    long_description=long_description,
    long_description_content_type="text/markdown",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
