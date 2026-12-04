# MagiAttention Extensions

Extensions to provide supplementary utilities based on MagiAttention.


## Installation ⚙️

### Step1: Activate an NGC pytorch docker container

* NGC pytorch docker release note: [here](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/)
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

### Step2: Install required packages

* command:

    ```bash
    # NOTE: some required packages might need more tailored installation
    # such as flash_attn_3 and magi_attention
    pip install -r requirements.txt
    ```


#### Step3: Install MagiAttention Extensions from source

* command:

  ```bash
  # From the root of the magi-sparse checkout, after installing MagiAttention:
  python -m pip install --no-build-isolation ./extensions
  ```


## DSA Interface 🧪

### Unitest

```bash
cd MagiAttention/extensions

pytest tests/test_dsa_interface.py
```

## MSA CP Interface

The MSA extension keeps runtime managers internal and follows MagiAttention's
key/dispatch/calc style:

See [MSA_MAGI_zh.md](magi_attn_extensions/MSA/MSA_MAGI_zh.md) for the current
native-dispatch reuse, required-K communication, shared-fragment metadata, and
autograd implementation.

```python
from magi_attn_extensions.MSA import (
    MsaConfig,
    MsaKernelBackend,
    MsaV2Inputs,
    calc_msa,
    dispatch,
    get_position_ids,
    make_magi_msa_key,
)

# cu_seqlens is CPU int32 metadata produced by get_batch.
key = make_magi_msa_key(
    cu_seqlens,
    cp_group,
    config=MsaConfig(
        kernel_backend=MsaKernelBackend.MSAV2,
        softmax_scale=head_dim**-0.5,
        indexer_softmax_scale=index_head_dim**-0.5,
        init_blocks=0,
        local_blocks=9,
        kl_loss_coeff=kl_coeff,
    ),
)
local_tokens = dispatch(global_tokens, key)
position_ids = get_position_ids(key)

# The model projects only local_tokens.
output = calc_msa(MsaV2Inputs(q, shared_kv, index_q, index_k), key).output
```

For CP > 1, MSA uses NCCL zero-CTA communication by default
(`MAGI_ATTENTION_ZERO_CTA_COMM=1`). Use NCCL 2.30 or newer with RMA support
and matching development headers. On PyTorch builds that default to
`ProcessGroupNCCL2`, set `TORCH_DIST_USE_NCCL2=0` before starting the workers.
Create the CP group with the ZERO policy before passing it to `make_magi_msa_key`:

```python
import torch.distributed as dist

options = dist.ProcessGroupNCCL.Options()
options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
cp_group = dist.new_group(ranks=cp_ranks, backend="nccl", pg_options=options)
```

To use A2AV with an ordinary NCCL group, set `MAGI_ATTENTION_ZERO_CTA_COMM=0`
on all ranks before creating MSA keys. Leave both `MAGI_ATTENTION_NATIVE_GRPCOLL`
and `MAGI_ATTENTION_HIERARCHICAL_COMM` disabled for MSA. Give MSA v1 and v2 separate zero-CTA CP
groups when running both models in one process. Workspace capacity is fixed
per group. Call `clear_cache(cp_group)` after outstanding work completes and
before destroying that group. To start again after clearing it, create a new
group for the symmetric-memory registration.

CP1 also passes a real world-size-one process group. `MSAV1` and `MSAV2` are
the public backend selections; the current CuTe indexer + SM100 Pro
sparse attention + CuTe KL bundle is registered as `MSAV2`.

`init_blocks` and `local_blocks` control indexer selection counts in the
selected backend's sparse-K block units. They are independent of native
`DispatchConfig.chunk_size`, which only controls CP token dispatch.

With `dispatch_config` omitted, MagiSparse partitions tokens with the hierarchical
CP solver for CP > 1. The default uses 2,048-token chunks and even shards. Set
`NVL_DOMAIN_SIZE` to the number of consecutive CP ranks per NVLink domain
(default 8). A CP group within one domain is solved as a single domain. For
larger groups, the solver uses the greatest common divisor of the CP size and
the NVLink domain size so its partitions respect domain boundaries. Cross-domain
zero-CTA communication requires a CP size divisible by the NVLink domain size. CP1 uses
identity dispatch. To select MinHeap explicitly, pass the following configuration
to `make_magi_msa_key`:

```python
from magi_attention.config import DispatchConfig, MinHeapDispatchAlg

dispatch_config = DispatchConfig(chunk_size=2048, alg=MinHeapDispatchAlg())
```

To change only the chunk size while keeping the MagiSparse solver, pass
`dataclasses.replace(DEFAULT_MSA_DISPATCH_CONFIG, chunk_size=256)` using
`DEFAULT_MSA_DISPATCH_CONFIG` from `magi_attn_extensions.MSA`.
The hierarchical solver is a C11 extension built with MagiAttention. Choosing
MinHeap changes token placement independently of the zero-CTA communication setting.

Install MagiAttention from this checkout using the [source installation guide](../docs/source/user_guide/install.md), then run `python -m pip install --no-build-isolation ./extensions` from the repository root. This installs `minimax-msa[msa-v2]` from the [pinned public MSA revision](https://github.com/MiniMax-AI/MSA/tree/ebe84f7b6035aba35afd52c1be788c4271bbcd6b). The `msa_v1` and `msa_v2` packages provide the indexer, attention and KL kernels for SM100/SM103. The training backends require CUDA Toolkit 13.4 or newer and CuTe DSL 4.8.1 or newer.

On the first run with an empty kernel cache, enable MSA JIT compilation in the training shell:

```bash
export FMHA_SM100_ALLOW_JIT=1
```

For tree masks, also install the CUDA interval-mask converter from the pinned FlashAttention submodule. Run from the same checkout:

```bash
git submodule update --init magi_attention/functional/flash-attention
python -m pip install --no-build-isolation ./magi_attention/functional/flash-attention/csrc/utils/magi_to_hstu
```

Both `MSAV1` and `MSAV2` support `MsaConfig(deterministic=True)` for CP1 and
shared-K CP training, including scheduled execution, prefetch, and recompute.
MSAV1 requires a kernel revision exposing `deterministic` on both indexers,
attention prepare/forward/backward, and KL backward. Magi-MSA passes the same
configuration to `attention.prepare` and KL backward. With `deterministic=True`,
the operator assigns shared-K fragment offsets in Q order using existing scratch;
the default `False` preserves its original atomic path without the additional
ordered-offset kernel. Magi-MSA does not sort or rewrite operator metadata.
`high_precision_reduce` independently selects BF16 or FP32 CP payloads.
Repeatability is for identical inputs, configuration, CP layout, and device/software
environment; different CP sizes or precision policies need not be bitwise equal.
Model projection callbacks and other training operators must separately be
deterministic (including their RNG and GEMM settings).

Tests that exercise a Megatron QAT adapter, index-K compression operator or KL reference require the corresponding Megatron module. Pytest skips those cases when the module is unavailable.

Run the real-kernel MSAV1 repeatability regression with:

```bash
python -m pytest -q extensions/tests/test_msa_distributed.py \
  -k test_msav1_deterministic_training_repeatable
RUN_MSA_DISTRIBUTED_TESTS=1 torchrun --standalone --nproc_per_node=2 \
  -m pytest -q extensions/tests/test_msa_distributed.py \
  -k test_msav1_deterministic_training_repeatable
```

The two-GPU zero-CTA stress test uses synthetic routes and requires NCCL 2.30 or newer with RMA support and matching development headers. Set `MAGI_NCCL_HOME` if the NCCL headers and library are outside the detected installation. On PyTorch builds that default to `ProcessGroupNCCL2`, select `ProcessGroupNCCL` before launching the workers:

```bash
TORCH_DIST_USE_NCCL2=0 torchrun --standalone --nproc-per-node=2 \
  extensions/tests/test_msa_zero_cta_route_stress.py
```

### Scheduled execution and backward overlap

`MsaV1ScheduleOps` and `MsaV2ScheduleOps` accept a
`backward_handle_callback(handle)`. The handle belongs to one forward invocation:

1. Restore caller-owned checkpoint inputs, then call `handle.prefetch_stage_recompute()` on the
   forward CUDA stream. It recomputes projections when configured and launches
   KV followed by Index-K communication (Index-K is skipped when KL is disabled).
   It does not join communication or compute KL gradients.
2. Enqueue independent work, such as the paired MLP forward.
3. Call `handle.prefetch_stage_kl_backward()` on the same stream. It waits for the required operands,
   recomputes sparse attention if configured, and computes KL gradients. Index-K
   compression, when enabled, is replayed here so the published gradient is for the raw index K.
4. Run ordinary backward with the output gradient. It reduces Index-K gradients
   while output/sparse backward runs, then reduces KV gradients while index
   projection backward runs. Parameter gradients accumulate only here.

Registering `backward_handle_callback` selects prefetch mode: both methods must
be called exactly once, in the listed order, on the forward CUDA stream before
backward. The scheduler owns these constraints; the handle only exposes callbacks.
Backward never performs missing phases lazily. Omitting the callback selects ordinary
scheduled backward. All CP ranks must use the same collective order. Backward clears
the callbacks to release captured state and reject calls on a consumed handle.

Internally, `_ScheduledState.core` keeps the original `_ForwardState`.
`_ScheduledState.ticket` is present only for prefetch invocations.
Its `recompute_result` holds projection outputs and communication work;
`kl_result` holds ready operands, `SparseForwardResult`, and KL gradients.
Each result is assigned once its stage completes, without a separate phase flag.
Ordinary backward keeps its original schedule and does not use a ticket. Prefetched
backward joins Index-K reduction before launching KV reduction, then overlaps that
KV reduction with Index projection backward.

Both input variants execute the same `_scheduled_forward` loop using the runtime
class's `_FORWARD_STEPS`. `_ForwardSchedule` binds V1/V2 operations once and keeps
invocation-local projection nodes, operands, and communication work. The forward
order remains Index-Q/K projection, Index-K cast, sparse projection, Index-K join,
KV cast, indexer (including V1 attention metadata), KV join, sparse attention,
then output projection. When `index_k_compress` is set, compression and the
deferred index-K QAT payload run after the Index-K join and before the KV cast.
Recompute and precision adapters retain their original behavior.

The shared `_scheduled_backward` loop selects
the runtime class's `_NORMAL_BACKWARD_STEPS` or `_PREFETCHED_BACKWARD_STEPS` once;
each tuple contains direct operation references. `_BackwardSchedule` keeps
invocation-local operands and work handles, with V1/V2 communication functions
bound at construction. The prefetch callbacks reuse its projection,
sparse-recompute, and KL operations.
The normal order remains KV-reduce then Index-K-reduce; the prefetched order is
Index-K-reduce then KV-reduce. Sparse output storage is restored at the original
dependency points, and stream ownership and release synchronization are unchanged.

The output projection node uses Magi-MSA's upstream `ScheduleNode` output-release
implementation. When Torch supports GradientEdge ownership, it retains backward
edges instead of the output tensor. Older Torch versions retain the output for
compatibility. No shell autograd function is needed. Q/K/V and Index Q/K nodes
still retain the tensors required by attention and communication.

Megatron passes a registration callback explicitly through attention forward and
binds the returned handle to that invocation's attention node. The recompute
callback captures its input LayerNorm checkpoint. The scheduler invokes the node's
two callbacks directly and clears them after backward; there is no ambient capture
context or intermediate Megatron ticket.

The callback uses the scheduler's current compute stream; it does not accept a
separate cast stream. Projection recompute stays on that stream. The zero-CTA
backend records input readiness there, then runs pack, RMA, and unpack/reduce on
the CP ProcessGroupNCCL stream. The returned work makes the eventual consumer
stream wait for output.

The ticket retains projection outputs and cast works until backward releases it.
The C++ work retains the input and route metadata, and its completion event orders
the consumer before output use. These dependencies protect allocator reuse without
adding `record_stream`, CPU synchronization, or a second communication workspace.

### Basic Usage for DSA Interface

#### Basic Usage for dsa_attn_func

```python
import torch
from magi_attn_extensions import dsa_attn_func

sq, skv = 256, 512
nhq, nhkv, hd = 16, 4, 128
topk = 32
dtype = torch.bfloat16
device = torch.cuda.current_device()
backend = "flex"  # options: {"flex", "ffa_block_sparse", "ffa_index_sparse", "sdpa"}

q = torch.randn((sq, nhq, hd), dtype=dtype, device=device)
k = torch.randn((skv, nhkv, hd), dtype=dtype, device=device)
v = torch.randn((skv, nhkv, hd), dtype=dtype, device=device)

# construct random index_map: (nhkv, sq, topk)
# each Q token corresponds to topk K tokens for each KV head
index_map = torch.stack(
    [
        torch.stack(
            [torch.randperm(skv, device=device)[:topk] for _ in range(sq)]
        )
        for _ in range(nhkv)
    ]
).to(torch.int32)

softmax_scale = hd**-0.5

out, lse = dsa_attn_func(
    q=q,
    k=k,
    v=v,
    index_map=index_map,
    softmax_scale=softmax_scale,
    backend=backend,
)
# out: (sq, nhq, hd)
# lse: (sq, nhq)
```


## FlashAttention with Attention Sink 🚀

### Unitest

```bash
cd MagiAttention/extensions

pytest tests/test_fa_interface_with_sink.py
```

### Basic Usage for FlashAttention 4

#### Basic Usage for fa4_func_with_sink

```python
import torch
from magi_attn_extensions import fa4_func_with_sink

b = 2
sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh"  # options: {"sh", "ssh"}

q = torch.randn((b, sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out, lse = fa4_func_with_sink(
    q=q,
    k=k,
    v=v,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=True,
)
out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

#### Basic Usage for fa4_varlen_func_with_sink

```python
import torch
from magi_attn_extensions import fa4_varlen_func_with_sink

sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh"  # options: {"sh", "ssh"}

q = torch.randn((sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

cu_seqlens_q = torch.tensor([0, sq // 2, sq], dtype=torch.int32, device=device)
cu_seqlens_k = torch.tensor([0, sk // 2, sk], dtype=torch.int32, device=device)
max_seqlen_q = sq // 2
max_seqlen_k = sk // 2

out, lse = fa4_varlen_func_with_sink(
    q=q,
    k=k,
    v=v,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=cu_seqlens_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=True,
)

out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

### Basic Usage for FlashAttention 3

#### Basic Usage for fa3_func_with_sink

```python
import torch
from magi_attn_extensions import fa3_func_with_sink

b = 2
sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((b, sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out, lse = fa3_func_with_sink(
    q=q,
    k=k,
    v=v,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=True,
)
out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

#### Basic Usage for fa3_varlen_func_with_sink

```python
import torch
from magi_attn_extensions import fa3_varlen_func_with_sink

sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

cu_seqlens_q = torch.tensor([0, sq // 2, sq], dtype=torch.int32, device=device)
cu_seqlens_k = torch.tensor([0, sk // 2, sk], dtype=torch.int32, device=device)
max_seqlen_q = sq // 2
max_seqlen_k = sk // 2

out, lse = fa3_varlen_func_with_sink(
    q=q,
    k=k,
    v=v,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=cu_seqlens_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=True,
)

out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

#### Basic Usage for fa3_qkvpacked_func_with_sink

```python
import torch
from magi_attn_extensions import fa3_qkvpacked_func_with_sink

b = 2
s, s_sink = 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

qkv = torch.randn((b, s, (nhq + nhk*2), hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn((b, s, nhq, hd), dtype=dtype, device=device, requires_grad=True)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, s, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out, lse = fa3_qkvpacked_func_with_sink(
    qkv=qkv,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    num_heads_q=nhq,
    return_attn_probs=True,
)
out.backward(do)

dqkv, dsink = qkv.grad, sink.grad
```


### Basic Usage for FlashAttention 2

#### Basic Usage for fa2_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_func_with_sink

b = 2
sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((b, sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((b, sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out = fa2_func_with_sink(
    q=q,
    k=k,
    v=v,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)
out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

#### Basic Usage for fa2_varlen_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_varlen_func_with_sink

sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
k = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
v = torch.randn((sk, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

cu_seqlens_q = torch.tensor([0, sq // 2, sq], dtype=torch.int32, device=device)
cu_seqlens_k = torch.tensor([0, sk // 2, sk], dtype=torch.int32, device=device)
max_seqlen_q = sq // 2
max_seqlen_k = sk // 2

out = fa2_varlen_func_with_sink(
    q=q,
    k=k,
    v=v,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=cu_seqlens_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)

out.backward(do)

dq, dk, dv, dsink = q.grad, k.grad, v.grad, sink.grad
```

#### Basic Usage for fa2_qkvpacked_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_qkvpacked_func_with_sink

b = 2
s, s_sink = 2048, 2
nh, hd = 8, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

qkv = torch.randn((b, s, 3, nh, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn((b, s, nh, hd), dtype=dtype, device=device, requires_grad=True)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, s, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out = fa2_qkvpacked_func_with_sink(
    qkv=qkv,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)
out.backward(do)

dqkv, dsink = qkv.grad, sink.grad
```

#### Basic Usage for fa2_kvpacked_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_kvpacked_func_with_sink

b = 2
sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((b, sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
kv = torch.randn((b, sk, 2, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((b, sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

out = fa2_kvpacked_func_with_sink(
    q=q,
    kv=kv,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)
out.backward(do)

dq, dkv, dsink = q.grad, kv.grad, sink.grad
```

#### Basic Usage for fa2_varlen_qkvpacked_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_varlen_qkvpacked_func_with_sink

s, s_sink = 2048, 2
nh, hd = 8, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

qkv = torch.randn((s, 3, nh, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn((s, nh, hd), dtype=dtype, device=device, requires_grad=True)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((s, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

cu_seqlens = torch.tensor([0, s // 2, s], dtype=torch.int32, device=device)
max_seqlen = s // 2

out = fa2_varlen_qkvpacked_func_with_sink(
    qkv=qkv,
    cu_seqlens=cu_seqlens,
    max_seqlen=max_seqlen,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)

out.backward(do)

dqkv, dsink = qkv.grad, sink.grad
```

#### Basic Usage for fa2_varlen_kvpacked_func_with_sink

```python
import torch
from magi_attn_extensions import fa2_varlen_kvpacked_func_with_sink

sq, sk, s_sink = 2048, 2048, 2
nhq, nhk, hd = 8, 4, 128
dtype = torch.bfloat16
device = torch.cuda.current_device()
causal = True
sink_layout = "sh" # options: {"sh", "ssh"}

q = torch.randn((sq, nhq, hd), dtype=dtype, device=device, requires_grad=True)
kv = torch.randn((sk, 2, nhk, hd), dtype=dtype, device=device, requires_grad=True)
do = torch.randn_like(q)
match sink_layout:
    case "sh":
        sink = torch.randn((s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case "ssh":
        sink = torch.randn((sq, s_sink, nhq), dtype=torch.float32, device=device, requires_grad=True)
    case _:
        raise ValueError(f"Invalid sink layout: {sink_layout}")

cu_seqlens_q = torch.tensor([0, sq // 2, sq], dtype=torch.int32, device=device)
cu_seqlens_k = torch.tensor([0, sk // 2, sk], dtype=torch.int32, device=device)
max_seqlen_q = sq // 2
max_seqlen_k = sk // 2


out = fa2_varlen_kvpacked_func_with_sink(
    q=q,
    kv=kv,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=cu_seqlens_k,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
    sink=sink,
    sink_layout=sink_layout,
    causal=causal,
    return_attn_probs=False,
)

out.backward(do)

dq, dkv, dsink = q.grad, kv.grad, sink.grad
```
