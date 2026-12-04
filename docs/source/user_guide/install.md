# Installation

:::{warning}
MagiAttention currently supports only <u>Hopper</u> and <u>Blackwell</u>.
We are actively working to support more GPU architectures in upcoming releases.
:::

```{contents}
:local: true
```

## Setup Environment

### Activate an NGC-PyTorch Container

:::{tip}
We recommend you to use the standard [NGC-PyTorch Docker Releases](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/) for consistency of basic dependencies such as `Python`, `CUDA`, `PyTorch`, etc.
:::

:::{warning}
Due to performance issue caused by `CUDA-12`, we recommend you to use `CUDA-13+` based NGC-PyTorch containers for optimal performance.

And we add an assertion in the `setup.py` script to check the CUDA version and abort the installation if the CUDA version is lower than `13.0`.

If you insist on using `CUDA-12` based containers, you can set the environment variable `MAGI_ATTENTION_ALLOW_BUILD_WITH_CUDA12=1`, but please be aware that it may lead to significant performance degradation compared to `CUDA-13+`.
:::

* docker run command:

    ```bash
    # choose one compatible version, e.g. 25.10, 25.12, etc.
    MAJOR_VERSION=25
    MINOR_VERSION=10

    # specify your own names and paths
    CONTAINER_NAME=...
    HOST_MNT_ROOT=...
    CONTAINER_MNT_ROOT=...

    docker run --name ${CONTAINER_NAME} -v ${HOST_MNT_ROOT}:${CONTAINER_MNT_ROOT} -it -d --privileged --gpus all --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 nvcr.io/nvidia/pytorch:${MAJOR_VERSION}.${MINOR_VERSION}-py3 /bin/bash
    ```

* docker exec command:

    ```bash
    docker exec -it ${CONTAINER_NAME} /bin/bash
    ```

### Pull Source Code

* git commands:

    ```bash
    git clone --branch magi-sparse https://github.com/SandAI-org/MagiAttention.git

    cd MagiAttention

    git submodule update --init --recursive
    ```

### Enable IBGDA (optional)

:::{note}
If you would like to try using our [native group-collective kernels](https://SandAI-org.github.io/MagiAttention/docs/main/blog/native_grpcoll.html) when `cp_size > 8` as the communication backend, i.e. a process group involving both intranode (*connected through `NVLink`*) and internode (*visible through `RDMA`*) peers, you're required to enable `IBGDA` on your bare-metal host machine.
:::

:::{warning}
This step needs to be performed on the **BARE-METAL HOST OPERATING SYSTEM**, **NOT** inside a Docker or other containerized environment, as containers do not manage the host kernel.
:::

* bash script:

    ```bash
    bash scripts/enable_ibgda_on_host.sh
    ```


## Setup Dependencies

### Install Required Packages

* pip install command:

    ```bash
    pip install -r requirements.txt
    ```

### Install flash_attn_cute (optional)

The CuTe DSL backends require `nvidia-cutlass-dsl>=4.8.1` and `quack-kernels==0.6.5`. For CUDA 13, install `nvidia-cutlass-dsl[cu13]>=4.8.1` and keep the DSL runtime wheels at the same version. Update the FlashAttention submodule with `git submodule update --init --recursive` before installing `flash_attn_cute`.

:::{note}
Install `flash_attn_cute` to use the [FFA_FA4 backend](https://SandAI-org.github.io/MagiAttention/docs/main/blog/blackwell_ffa_fa4.html).
:::

* bash script:

    ```bash
    ARCHS="sm80,sm100" # if you only want to use in Blackwell, you can set it to "sm100" to speed up the installation; and if you only want to use in Ampere, you can set it to "sm80" accordingly

    bash scripts/install_flash_attn_cute.sh $ARCHS
    ```


## Install MagiAttention

### Install MagiAttention From Source

:::{warning}
This progress may take around 10~20 minutes and occupies `90%` of CPU resources for the first time.
:::

:::{note}
We have several [environment variables](https://SandAI-org.github.io/MagiAttention/docs/main/user_guide/env_variables.html#for-build) to fine-grained control the installation progress, especially for CUDA extension modules building.
:::

* pip install command for Hopper:

    ```bash
    pip install --no-build-isolation .
    ```

* NVIDIA Flex Attention backend:

    ```bash
    bash scripts/install_cudnn_flex_attn.sh
    unset MAGI_ATTENTION_FA4_BACKEND MAGI_ATTENTION_SDPA_BACKEND
    export MAGI_ATTENTION_KERNEL_BACKEND=cudnn
    ```

* pip install command for Blackwell:

    ```bash
    export MAGI_ATTENTION_PREBUILD_FFA=0 # for now, native ffa does not support Blackwell
    pip install --no-build-isolation .

    export MAGI_ATTENTION_FA4_BACKEND=1 # always set it when using MagiAttention on Blackwell
    ```

* pip install command for Ampere:

    ```bash
    export MAGI_ATTENTION_PREBUILD_FFA=0 # for now, native ffa does not support Blackwell
    export MAGI_ATTENTION_SKIP_MAGI_ATTN_COMM_BUILD=1 # for now, magi_attn_comm does not support Ampere
    pip install --no-build-isolation .

    export MAGI_ATTENTION_FA4_BACKEND=1 # always set it when using MagiAttention on Ampere
    ```

### PreCompile FFA_FA4 kernels (optional)

:::{note}
If you would like to try MagiAttention on Blackwell and you've already installed both `magi_attention` and `flash_attn_cute` to enable [FFA_FA backend](https://SandAI-org.github.io/MagiAttention/docs/main/blog/blackwell_ffa_fa4.html), we further recommend you to pre-compile the common cases for `FFA_FA4` kernels before production usage to avoid runtime JIT re-compilation overhead, since it is built upon [Cute PythonDSL](https://docs.nvidia.com/cutlass/4.3.5/media/docs/pythonDSL/cute_dsl.html).

And the cache directory for pre-compiled kernels is `/path/to/magi_attention/lib/ffa_fa4_cache/` by default, which can be overridden by setting the environment variable `MAGI_ATTENTION_FFA_FA4_CACHE_DIR` to specify a custom cache directory if needed.
:::

* python script:

    ```bash
    # You can change the cases to pre-compile in the script according to your needs,
    # and the whole pre-compilation progress will be richly logged
    # in the terminal by tqdm, for you to track the progress and results.
    python tools/precompile_ffa_fa4.py
    ```
