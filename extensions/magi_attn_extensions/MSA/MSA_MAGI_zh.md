# MagiAttention MSA 实现说明

本文描述 `extensions/magi_attn_extensions/MSA` 当前已经落地的实现，而不是后续
设计计划。实现目标是支持 packed-varlen causal self-attention 下的
load-balanced context parallel（CP），并复用 MagiAttention native 的
dispatch、range、bucket 和 group-collective 基础设施。

MSA extension 自己只补充三类 sparse 特有能力：

1. 从 native `AttnBucket` 推导每个 rank 的 Q fragments；
2. 为这些 fragments 规划去重后的 required-K 前缀通信；
3. 调用 MiniMax Sparse Attention 中的 indexer、sparse attention，以及对应版本的 CuTe KL kernel。

## 1. 当前支持范围

- packed-varlen；
- causal self-attention；
- CP1 和 CP>1；
- get-batch 阶段做 token dispatch，model forward 只投影本 rank 的 token；
- 同一 rank 可以获得同一 doc 的多个不连续 Q fragments；
- 同一 doc 的多个 fragments 共享一份 required-K prefix，不为每个 fragment
  复制 KV；
- `calc_msa` 保持串行通信；`calc_msa_scheduled` 支持 projections、
  MSA core 与 output linear 的多流通信/计算 overlap；
- one-rank-one-device，创建 key 时绑定 `torch.cuda.current_device()`。

当前内置 `MsaKernelBackend.MSAV1`（D=128、独立 K/V）和
`MsaKernelBackend.MSAV2`（shared-KV）两个生产 backend。

## 2. 用户接口

顶层 extension 导出的典型调用方式如下：

```python
from magi_attn_extensions import (
    MsaConfig,
    MsaKernelBackend,
    MsaV1Inputs,
    MsaV1ScheduleOps,
    MsaV2Inputs,
    MsaV2ScheduleOps,
    calc_msa,
    calc_msa_scheduled,
    get_msa_position_ids,
    make_magi_msa_key,
    msa_dispatch,
    msa_undispatch,
)
from magi_attention.meta.solver.dispatch_solver import DispatchConfig

key = make_magi_msa_key(
    cu_seqlens,  # CPU int32 tensor，或 host sequence
    cp_group_or_mesh,
    config=MsaConfig(
        kernel_backend=MsaKernelBackend.MSAV2,
        softmax_scale=head_dim**-0.5,
        indexer_softmax_scale=index_head_dim**-0.5,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        kl_loss_coeff=kl_loss_coeff,
        deterministic=False,
        high_precision_reduce=False,
    ),
    dispatch_config=DispatchConfig(...),
)

# dispatch 发生在 get-batch 阶段。
local_x = msa_dispatch(global_x, key)
position_ids = get_msa_position_ids(key)

# linear projections 由 Megatron/model 负责；传给 calc_msa 的四个输入都只有
# 本 rank 的 local token。
q, shared_kv, index_q, index_k = project_in_model(local_x)

result = calc_msa(
    MsaV2Inputs(
        q=q,
        shared_kv=shared_kv,
        index_q=index_q,
        index_k=index_k,
    ),
    key,
)
global_output = msa_undispatch(result.output, key)
```

从 `magi_attn_extensions.MSA` 子包导入时，对应函数名是
`dispatch/undispatch/get_position_ids`。

### 2.1 `MsaConfig`

前六个数值字段必须由用户显式传入；`kernel_backend`、`deterministic` 和
`high_precision_reduce` 有默认值：

| 字段 | 语义 |
| --- | --- |
| `softmax_scale` | sparse attention QK score scale |
| `indexer_softmax_scale` | indexer QK score scale |
| `init_blocks` | 始终保留的起始 K block 数 |
| `local_blocks` | causal local-window K block 数，必须大于 0 |
| `kl_loss_coeff` | sparse KL backward 系数 |
| `kernel_backend` | 默认 `MSAV2` |
| `deterministic` | MSAV1/MSAV2 均统一传给 indexer、sparse attention、CuTe KL 和通信；支持 CP=1 与 shared-K CP>1，以及 scheduled、prefetch 和 recompute。默认 `False` |
| `high_precision_reduce` | 默认读取 `MAGI_ATTENTION_BACKWARD_HIGH_PRECISION_REDUCE`（环境变量默认 `0`）；为 `True` 时 backward required-dK 以 FP32 做 CP 通信和跨 rank 累加；显式传值可覆盖环境变量 |
| `topk_blocks` | MSAV1 固定为 16；MSAV2 保持 `None` |
| `kl_temperature` | MSAV1 KL 的 temperature，默认 1.0 |
| `use_fp16_score` | 是否启用 FP16 indexer block score/TopK，默认 `False`；MSAV1 和 MSAV2 均支持 |

`DispatchConfig.chunk_size` 是 CP token dispatch 粒度，不是 sparse block size。
MSAV2 的 sparse K block size 固定为 16。例如与 Megatron
`sparse_local_tokens=128` 对齐时：

```text
local_blocks = sparse_local_tokens // 16 + 1 = 9
```

### 2.2 `calc_msa` 的返回值

`MsaResult.output` 是 local sparse-attention output。

### 2.3 `calc_msa_scheduled`

多流入口把 model-side projections 作为 callbacks 交给 Magi 统一调度：

```python
schedule_ops = MsaV2ScheduleOps(
    index_qk=lambda hidden, position_ids: index_linear_norm_rope(
        hidden, position_ids
    ),
    sparse_qk=lambda hidden, position_ids: sparse_linear_norm_rope(
        hidden, position_ids
    ),
    output=lambda attention_output: output_linear(attention_output),
    qkv_context_fn=model_recompute_contexts,
)

result = calc_msa_scheduled(
    local_x,
    key,
    schedule_ops=schedule_ops,
)
local_output = result.output
```

MSA v1 使用独立 K/V callback：

```python
result = calc_msa_scheduled(
    local_x,
    key,
    schedule_ops=MsaV1ScheduleOps(
        index_qk=index_linear_norm_rope,
        sparse_qkv=sparse_qkv_linear_norm_rope,
        output=output_linear,
        qkv_context_fn=model_recompute_contexts,
    ),
)
local_output = result.output
```

- v2 的 `index_qk` / `sparse_qk` 返回 `(q, k)`；v1 的 `index_qk` 返回
  `(index_q, index_k)`，`sparse_qkv` 返回独立的 `(q, k, v)`；
- 两个 callback 包含各自的 linear 和 joint RMSNorm+RoPE；
- `output` 只接收 attention output，直接返回一个 Tensor，bias 固定为 `None`；
- 训练路径在 custom Function `forward` 内显式启用 grad 来建立 callback 子图；
  caller 使用 `torch.no_grad()` 时走不建图的直接 forward 路径；
- index callback 接收 `requires_grad=False` 的 detached hidden leaf，因此 index
  参数仍获得梯度，但不会计算、也不会向原始 hidden 贡献 index hidden dgrad；
- callback 参数由 retained inner graph 直接累积，不是外层 custom Function 的
  Tensor inputs。训练支持从返回的 `output` 发起完整反向遍历，包括
  `Tensor.backward()`、`torch.autograd.backward()` 和 Megatron 的
  `Variable._execution_engine.run_backward(..., inputs=tuple(),
  accumulate_grad=True)`；不支持直接对 callback 参数调用
  `torch.autograd.grad()`，也不支持通过 `backward(inputs=...)` 只请求这些参数。
  grad mode 下所有 bridge 输入都不需要梯度时仍允许 forward-only 调用；此时返回
  的 output 没有外层 autograd 边，不能再从它发起训练反向；
- `recompute_qkv_rope=True` 在 backward 重算两个 Q/K callback（linear + joint
  RMSNorm+RoPE）；`recompute_sparse_attn=True` 独立控制 sparse-attention forward
  重算。indexer 不重算，其 top-k/LSE 小状态继续常驻。output callback 必须是真正
  的 output linear，不能原样 alias attention output。

## 3. 模块边界

| 文件 | 作用 |
| --- | --- |
| `api.py` | 两个公开计算入口、key、dispatch/undispatch、cache API |
| `types.py` | 配置、runtime key、comm/calc metadata 和 backend-neutral result |
| `utils.py` | native dispatch meta 构造、host `cu_seqlens`、pinned H2D |
| `solver.py` | bucket、required-K ranges、comm meta 和 calc meta |
| `comm.py` | required-K/dK collective 的 async launch/wait 与同步包装 |
| `backends/` | backend protocols、registry，以及 MSAV1/MSAV2 adapter |
| `runtime.py` | runtime 初始化/cache、autograd、串行与多流 forward/backward 调度 |

核心对象关系为：

```text
MsaRuntimeKey
└── _MsaRuntimeMgr
    ├── dispatch_meta_q: DispatchMeta
    ├── dispatch_meta_k: DispatchMeta
    ├── attn_solver: MsaAttnSolver
    │   ├── bucket_per_rank
    │   └── required_k_ranges_per_rank
    └── msa_attn_runtime: MsaAttnRuntime
        ├── comm_meta: MsaCommMeta
        ├── calc_meta: MsaCalcMeta
        ├── collective_arg: MsaGroupCollectiveArg | None
        ├── backend: MsaBackend（无状态、可共享）
        └── backend_state: MsaBackendState（当前 runtime 独占）
```

## 4. Runtime 初始化

`make_magi_msa_key()` 会立即创建并缓存完整 runtime：

```text
make_magi_msa_key
├── init_msa_runtime_key
│   ├── normalize CPU cu_seqlens
│   ├── normalize ProcessGroup/DeviceMesh
│   ├── resolve DispatchConfig.chunk_size
│   └── verify selected backend is registered
└── init_msa_runtime_mgr
    ├── make_msa_dispatch_meta
    ├── MsaAttnSolver.solve
    ├── MsaAttnSolver.make_comm_meta
    ├── MsaAttnSolver.make_calc_meta
    ├── backend.create_state → MsaV1BackendState / MsaV2BackendState
    ├── MsaAttnRuntime(comm_meta, calc_meta, cp_group, config, backend_state)
    └── insert into per-CP-group LRU cache
```

`make_calc_meta()`、collective device state 和 tree indexer plan 都在创建 runtime
时物化。MSAV2 普通 indexer 的长度调度表在该布局首次调用时准备，之后复用。

CP1 也必须传入真实的 world-size-one `ProcessGroup`，但 dispatch、required-K
fetch 和 dK reduce 都走 identity shortcut。

## 5. Native dispatch 复用

### 5.1 从 doc 构造 native ranges

对每个 packed doc：

```text
q_range   = [doc_global_begin, doc_global_end)
k_range   = [doc_global_begin, doc_global_end)
mask_type = CAUSAL
```

`make_msa_dispatch_meta()` 调用 native
`make_dispatch_meta_from_qk_ranges()`，得到独立保存的
`dispatch_meta_q/dispatch_meta_k`。self-attention 下二者 ownership 相同，但
仍保持 native Q/K 两套字段。

省略 `dispatch_config` 时，MagiSparse 在 CP > 1 时使用 hierarchical CP solver，
默认 chunk 为 2,048 个 token，采用 even shard。每个 NVLink 域内连续的 CP rank 数由
`NVL_DOMAIN_SIZE` 指定，默认值为 8。CP 组位于一个域内时按单域求解；更大的组按
CP 大小与 NVLink 域大小的最大公约数划分等宽求解域。跨域 zero-CTA 通信要求
CP 大小是 NVLink 域大小的整倍数。CP1 直接返回原始布局。
该 solver 的 C11 扩展随 MagiAttention 构建。

如需显式使用 MinHeap，将以下配置传给 `make_magi_msa_key`。选择 MinHeap 只改变
token 分配，zero-CTA 通信仍由原有开关控制。

```python
from magi_attention.config import DispatchConfig, MinHeapDispatchAlg

dispatch_config = DispatchConfig(chunk_size=2048, alg=MinHeapDispatchAlg())
```

如仅需修改 chunk 大小并保留 MagiSparse 的默认 solver，可从
`magi_attn_extensions.MSA` 导入 `DEFAULT_MSA_DISPATCH_CONFIG`，并传入
`dataclasses.replace(DEFAULT_MSA_DISPATCH_CONFIG, chunk_size=256)`。

`resolve_chunk_size()` 不会修改显式传入的正整数 `chunk_size`；传入多少，
实际 dispatch chunk size 就是多少。传入 `None` 时使用 MSA 默认值 2048，
非正数或无法为每个 CP rank 提供至少一个 chunk 的值会直接报错。
如需顺序切分，直接使用 native `SequentialDispatchAlg`。

`dispatch()` 和 `undispatch()` 分别直接调用 native
`dispatch_func/undispatch_func`；MSA 不维护第二套 token copy-map。每个输入
tensor 仍需要实际复制本 rank 拥有的 token，但 dispatch 只为本 rank
的 chunk 创建 view，不会每次重建全部 `num_chunks` 的 view 列表。

### 5.2 `AttnBucket` 与 fragment

`MsaAttnSolver.solve()` 调用：

```python
make_bucket_per_rank_from_qk_ranges(
    ...,
    merge_adjacent_q_chunk=True,
)
```

`bucket_per_rank[r]` 表示 rank `r` 要计算的全部 attention slices；
`bucket_this_rank.attn_slices` 就是本 rank 的 Q fragments。MSA 没有
`MsaFragment` 或 `MsaFragmentSpec`。

一个 causal fragment 直接用 native `AttnSlice` 表示：

```text
doc_begin = slice.k_range.start
q_begin   = slice.q_range.start - doc_begin
q_end     = slice.k_range.end - doc_begin

Q = [doc_begin + q_begin, doc_begin + q_end)
K = [doc_begin,           doc_begin + q_end)
```

因此：

```text
k_length - q_length == q_begin
```

同 doc 且 Q/K 相邻的 slice 会在 native bucket helper 中合并，减少 kernel
batch 数；不连续 fragments 仍被保留。

## 6. 去重的 required-K 通信

### 6.1 每个 consumer/doc 只保留最长前缀

对一个 rank 上同一 doc 的全部 fragments：

```text
required K = [doc_begin, max(fragment.k_range.end))
```

例如某个 doc 是 `[0, 8192)`，rank 1 得到：

```text
fragment 0: Q=[1024,1536), K=[0,1536)
fragment 1: Q=[4096,4608), K=[0,4608)
```

rank 1 不会保存两份 K，而是只接收：

```text
required K physical layout = [0,4608)
```

这里的“去重”是 consumer 内去重；如果多个 rank 都需要同一个 K token，它仍会
按 group-cast 语义发送给多个 consumers。

### 6.2 复用 DynamicAttnSolver 的 range planner

K token owner 来自：

```text
dispatch_meta_k.host_ranges_per_rank
```

consumer 的计算 ranges 来自：

```text
required_k_ranges_per_rank
```

`MsaAttnSolver.make_comm_meta()` 复用
`DynamicAttnSolver._calc_group_collective_arg_from_ranges()`，得到一个
host-side `GroupCollectiveArg`。其中包含：

- owner 输入如何分段；
- 每个输入段要 cast 到哪些 consumer ranks；
- consumer 从哪些 owner 接收哪些稳定 output splits；
- backward 对称 group-reduce 所需的反向关系。

MSA 不包含 `MsaCopySegment`、local/remote assembly map 或手写
`all_to_all_single`。

### 6.3 实际 group-cast

CP > 1 时默认启用 `MAGI_ATTENTION_ZERO_CTA_COMM=1`。该后端需要支持 RMA 的
NCCL 2.30 或更高版本以及匹配的开发头文件。调用方创建 CP 进程组时，将
`ProcessGroupNCCL.Options().config.cta_policy` 配置为
`ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO`，并将该 options 作为 `pg_options`
传给 `dist.new_group`。默认使用 `ProcessGroupNCCL2` 的 PyTorch 版本需要在
启动进程前设置 `TORCH_DIST_USE_NCCL2=0`。要使用普通 NCCL 进程组和 A2AV，
请在所有 rank 创建 MSA key 前设置 `MAGI_ATTENTION_ZERO_CTA_COMM=0`。
两种后端均要求关闭 `MAGI_ATTENTION_NATIVE_GRPCOLL` 和
`MAGI_ATTENTION_HIERARCHICAL_COMM`。传入 `DeviceMesh` 时，MSA 使用其展平后的 CP group。
zero-CTA 工作区容量按进程组固定。在同一进程中运行 MSA v1 和 v2 时，请为两个模型
分别创建 CP 组。等待在途操作完成后，在销毁组前调用 `clear_cache(cp_group)`。
清理后如需重新启动，请创建新组以重新注册对称内存。

一次 A2AV group-cast 的数据路径是：

```text
dispatched local K
-> range_gather: 按 destination rank 打包/复制
-> NCCL all2all_v
-> range_gather: 将 source-major 接收顺序恢复为 doc/global-token 顺序
-> unique required-K layout
```

因此 kernel 前不需要再单独 assemble local K 和 remote K。

MSA v2 的 A2AV 路径中，forward 的 `index_k` 和 `shared_kv` 使用相同 token route，并复用同一个
`collective_arg`；不同 head dim 和 dtype 在每次 collective 调用时从 tensor
layout 获取。

`comm.py` 同时提供：

```text
launch_group_cast_required_k -> MsaGroupCastWork
wait_group_cast_required_k   -> required-K tensor
```

串行 API 只是立即执行 `launch -> wait`。CP1 也返回相同 work 抽象，
其中底层 collective work 为 `None`，wait 是 identity。

### 6.4 backward group-reduce

sparse/KL kernel 输出的是 required-K physical layout 上的 partial dK。
`launch_group_reduce_required_dk()`：

1. 默认将 kernel dK 转成对应 K 输入 dtype（MSAV2 为 BF16）；
2. 用同一 route 做 `group_reduce` 并发回 dispatched owners；
3. 对来自多个 consumers 的 contribution 做 `range_reduce(sum)`；
4. 返回可延迟 wait 的 `MsaGroupReduceWork`。

`wait_group_reduce_required_dk()` 在当前 compute stream 建立对通信完成的依赖，
执行 post-process。同步 `group_reduce_required_dk()` 同样只是 `launch -> wait`
包装。

`high_precision_reduce=False` 时，跨 rank A2A payload、接收 buffer 和最终 owner
gradient 都是 BF16。native 非 deterministic `range_reduce` 因 Triton 不支持
BF16 atomic，会在 post-process 内部使用 FP32 atomic scratch，最后写回 BF16；它
不会把 CP 通信扩大成 FP32。

`high_precision_reduce=True` 时，runtime 在 collective launch 前将
`required_dshared_kv/required_dindex_k` 转成 FP32，因此 A2A payload、接收 buffer
和跨 consumer 累加均为 FP32；wait 完成后才转回 sparse/index QK callback 的 BF16
输出 dtype。forward required-K group-cast 不受该配置影响，始终保持输入 dtype。

CP1 不通信，直接返回本地梯度。

## 7. Shared-K kernel metadata

`MsaAttnSolver.make_calc_meta()` 从 `bucket_this_rank.attn_slices` 构造
`MsaCalcMeta`：

```text
kernel_backend
cu_seqlens_q
cu_seqlens_k
fragment_indices
position_ids
max_seqlen_q / max_seqlen_k
softmax_scale / indexer_softmax_scale
init_blocks / local_blocks
kl_loss_coeff
deterministic
```

host tuples 通过 pinned memory 和 `non_blocking=True` H2D，物化在
`torch.cuda.current_device()`。

### 7.1 `cu_seqlens_q/k + fragment_indices`

继续使用上面的两个 fragments：

```text
fragment 0: q_len=512, k_len=1536
fragment 1: q_len=512, k_len=4608

cu_seqlens_q   = [0, 512, 1024]
cu_seqlens_k   = [0, 1536, 4608]
fragment_indices = [0, 0]
```

kernel batch `b` 的 K 范围为：

```text
k_begin = cu_seqlens_k[fragment_indices[b]]
k_end   = cu_seqlens_k[b + 1]
```

所以：

```text
b=0 -> K=[0,1536)
b=1 -> K=[0,4608)
```

两个 batch 共享同一个 physical K 起点，没有复制前缀。若一个 doc 在本 rank
只有一个 fragment，则它的 first-fragment index 就是自己；当所有 doc 都只有
一个 fragment 时 `fragment_indices` 省略为 `None`。

多个 doc 的 required-K prefix 按 doc/global-token 顺序连续放置。
对某 doc 第一个 batch `g`，`cu_seqlens_k[g]` 就是该 doc 的 physical base。

### 7.2 逻辑 K 长度与压缩布局

`MsaIndexKLayout.cu_seqlens_k`（传给 kernel 的参数名为 `cu_seqlens_k`）描述
shared physical layout。每个 fragment 的逻辑 K 长度可由
`cu_seqlens_k[b + 1] - cu_seqlens_k[fragment_indices[b]]` 得到。solver 只在
host 上用这些长度计算 `max_seqlen_k` 和 MSAv1 所需的 `total_k_rows`，不额外
保存一份未被 kernel 使用的累计长度 tensor。

`MsaIndexKLayout.compression` 是可选的压缩上下文。其中
`required_k_doc_cu_seqlens` 将 required-K 按文档边界分段，供压缩 callback 使用；
`window/starts/sizes` 描述 pooling spans，`total_rows` 由 `starts.numel()` 直接得到，
无需读取设备 tensor 的值。`MsaIndexKLayout.cu_seqlens_ki` 则描述 fragment
在 compact 行中的访问边界；它表示 indexer 的 `K_i`（indexer K）的
cumulative sequence lengths，传给 kernel 的参数名为 `cu_seqlens_ki`，与文档
分段用途不同。三者位于不同坐标空间，不能互相替代。

未启用 index-K compression 时，`cu_seqlens_k` 仍然保留，
`cu_seqlens_ki` 为 `None`，`compression` 也为 `None`，因此不存在
`required_k_doc_cu_seqlens` 文档边界向量。

例如 token fragment 边界为 `[0, 4, 10, 15]`，前两个 fragment 属于同一个
10-token 文档，第二个文档从 token 10 开始，因此文档边界是
`required_k_doc_cu_seqlens = [0, 10, 15]`。若压缩窗口为 4 个 token，compact
行边界是 `cu_seqlens_ki = [0, 1, 3, 5]`：前一个文档产生 3 行，后一个文档
产生 2 行。文档边界用于重置压缩，compact 边界用于 kernel 寻址，不能混用。

MSAv2 的 indexer 状态只保留 attention 使用的 `topk_length` 和 KL 使用的
`topk_lse`。底层 indexer 返回的全量 `idx_lse` 不跨 forward 保留。MSAv1 的
KL 仍使用 `idx_lse`。

### 7.3 `position_ids` 与 loss coefficient

每个 fragment 的 position IDs 是 doc-local：

```text
range(q_range.start - doc_begin, q_range.end - doc_begin)
```

传入 `MsaConfig` 的 KL coefficient 是全局语义；每个 rank 的 calc meta
保存：

```text
local_coeff = config_coeff * local_q_tokens / global_tokens
```

这样 CP ranks 对 index Q/K 的局部贡献可以按全局 token 比例
组合。

## 8. Backend 与 MiniMax Sparse Attention

`MsaBackend` 是一个 bundle：

```text
MsaBackend
├── indexer: IndexerBackend
├── sparse_attention: SparseAttentionBackend
├── kl: KlBackend
├── validate_inputs
└── create_state → MsaBackendState
```

每个 runtime 持有独立的 `backend_state`。MSAV1 state 保存 tree indexer plan；
MSAV2 state 还保存 compact/non-compact 两份只读长度调度表。字段和初始化逻辑
属于对应 backend，runtime 只持有、传递 state，不解释其内容。相同完整 key 的
microbatch 可复用 runtime/state；不同 key 的 state 不共享，也不存入 backend 单例。
state 随 runtime 生命周期释放，仍受每 CP group 的 runtime LRU 容量限制。

每次调用产生的私有 tensors 统一叫 `backend_contexts`。依赖当次 TopK 的
attention metadata、激活、输出和可写 workspace 不放进 runtime state。`index_map` 只是
`IndexerResult.index_map` 字段，不定义单独的公共数据结构。

按[源码安装指南](../../../docs/source/user_guide/install.md)安装本分支的 MagiAttention 后，在仓库根目录运行 `python -m pip install --no-build-isolation ./extensions`。该命令会安装[固定公开版本的 MSA](https://github.com/MiniMax-AI/MSA/tree/ebe84f7b6035aba35afd52c1be788c4271bbcd6b)（`minimax-msa[msa-v2]`）。两个训练 backend 使用 CUDA Toolkit 13.4 或更高版本、CuTe DSL 4.8.1 或更高版本以及 SM100/SM103 GPU，入口如下：

| 功能 | Python symbol |
| --- | --- |
| MSAV1 indexer | `msa_v1.indexer.forward` |
| MSAV1 attention metadata | `msa_v1.attention.prepare` |
| MSAV1 sparse forward/backward | `msa_v1.attention.forward/backward` |
| MSAV1 CuTe KL backward | `msa_v1.kl.backward` |
| MSAV2 CuTe indexer/LSE | `msa_v2.indexer.interface` |
| MSAV2 sparse forward/backward | `msa_v2.attention.interface` |
| MSAV2 CuTe KL backward | `msa_v2.kl.interface.sparse_kl_bwd_cute` |

首次运行且 kernel 缓存为空时，在启动训练的 shell 中启用 MSA JIT 编译：

```bash
export FMHA_SM100_ALLOW_JIT=1
```

使用树形 mask 时，还需在仓库根目录安装固定版本 FlashAttention 子模块中的 CUDA 区间转换算子：

```bash
git submodule update --init magi_attention/functional/flash-attention
python -m pip install --no-build-isolation ./magi_attention/functional/flash-attention/csrc/utils/magi_to_hstu
```

MSAV1 的 indexer 直接消费 packed-varlen `cu_seqlens` 和可选 `fragment_indices`，不再构建 arbitrary indexer plan，也不需要 fragment row map。每个 layer forward 通过 `SparseAttentionBackend.prepare_attention` 根据 TopK 构建一次 `AttentionMetadata`，sparse forward/backward 和 KL backward 复用同一份 CSR 和 schedule；MSAV2 的 `prepare_attention` 返回 `None`。`total_k_rows` 是 solver 从 logical K fragments 计算出的精确 row 数，只用于分配这份 metadata

当前 MSAV1 固定约束：

```text
GPU:     SM100 family
dtype:   BF16
Q:       [local_tokens, 64, 128]
K/V:     [local_tokens,  4, 128]
index_q: [local_tokens,  4, 128]
index_k: [local_tokens,  1, 128]
TopK:    [4, local_tokens, 16]
K block: 128 tokens
```

MSAV1 的 CuTe KL backward 复用 forward 构建的 `AttentionMetadata`，不在 backward 重复构建 reverse index。`deterministic=True` 时，普通与 Tree indexer 均开启确定性选择，attention/KL backward 开启有序 writer 累加，Magi-MSA 同时将该配置传给 `attention.prepare`。shared-K fragment 的物理 KL CSR 顺序由算子内部按 Q fragment 顺序计算偏移保证，复用已有 scratch，不需要 Magi-MSA 排序；默认 `False` 保留原 atomic 偏移路径，不运行新增的有序偏移 kernel。

MSAV1 依赖 MiniMax Sparse Attention 中同时提供普通/Tree indexer、attention prepare/forward/backward 和 KL backward `deterministic` 参数，并包含 shared-K 物理 CSR 有序构造修复的版本。shared-K 的 deterministic KL 要求 metadata 由 `attention.prepare(..., deterministic=True)` 构建，漏配会抛出 `ValueError`，不能仅开启 writer semaphore。`high_precision_reduce` 与确定性独立，BF16/FP32 CP payload 均可使用。逐位重复保证针对相同输入、配置、CP layout 和软硬件环境，不保证不同 CP size 或精度策略逐位一致；模型 projection callback、随机数及其他训练算子也需独立配置为确定性。

MSAV2 也使用 CuTe KL，并把 indexer forward 保存的 `topk_length` 原样传入；`deterministic=True` 时，KL dKI 与 sparse attention dKV 都会按全局 Q 顺序协调 shared-K fragment 的写入。

当前 MSAV2 固定约束：

```text
GPU:       SM100 family
dtype:     BF16 或 E4M3 FP8（主 attention；indexer 仍为 BF16）
Q:         [local_tokens, 128, 256]
shared_kv: [local_tokens,   1, 256]
output:    [local_tokens, 128, 192]
index_q:   [local_tokens,  16, 128]
index_k:   [local_tokens,   1, 128]
K block:   16 tokens
```

自定义 backend 可以通过 `register_msa_backend()` 注册，但公共
`MsaKernelBackend` 当前只定义 `MSAV1/MSAV2` 两个枚举值。

## 9. Forward、backward 与 autograd

### 9.1 Serial `calc_msa`

`calc_msa` 接收与 backend 对应的 `MsaV1Inputs` 或 `MsaV2Inputs`。MSAV2 的串行
行为为：

```text
forward:
  group_cast(index_k) -> Indexer
  -> group_cast(shared_kv) -> Sparse Attention

backward:
  group_cast(shared_kv)
  -> optional group_cast(index_k) -> KL -> group_reduce(dindex_k)
  -> Sparse Attention backward -> group_reduce(dshared_kv)
```

forward 不保存 required-K tensors；backward 重新通信以节省 activation memory。
`kl_loss_coeff == 0` 时跳过 backward index-K group-cast/reduce，并返回零
`dindex_q/dindex_k`。

MSAV1 使用独立 K/V；K/V 合并成一次 packed group-cast 和一次 packed
group-reduce。forward 构建的 attention metadata 由 backward 直接复用。

### 9.2 Scheduled graph boundary

`_MsaScheduledAutogradFunction.forward()` 调用
`MsaAttnRuntime._scheduled_forward()` 执行三个 callbacks。每段 callback 都接收
detached leaf 并保留普通 autograd graph：

```text
original hidden
├── detached index leaf (requires_grad=False) -> index_qk graph
└── detached sparse leaf -> sparse_qk graph

Sparse Attention output
└── detached output leaf -> output-linear graph
```

custom Function 的 `forward` 默认关闭 autograd，所以训练路径只在构造这些普通
子图时使用 `torch.enable_grad()`；`torch.no_grad()` caller 则绕过 custom Function。
custom Function 只保存三个 invocation-specific `ScheduleNode`、kernel
`backend_contexts` 和输入 tensors；缓存的 `_MsaRuntimeMgr/MsaAttnRuntime` 不保存
单次调用状态。

backward 使用 `Variable._execution_engine.run_backward()` 显式驱动每段普通图，
参数梯度与参数 hooks 仍由 PyTorch engine 处理。custom Function 向外只返回
sparse 分支的 `dhidden`；index hidden leaf 不要求梯度，因此 index projection
不计算 hidden dgrad。
当前只支持一阶 backward。

### 9.3 Scheduled forward overlap

MSA v2：

```text
index_qk(hidden.detach(), position_ids)
-> launch async index-K group-cast
-> sparse_qk(hidden, position_ids)
-> wait index-K
-> launch async shared-K group-cast
-> CuTe Indexer
-> wait shared-K
-> SM100 Pro Sparse Attention
-> output linear
-> custom Function output
```

index-K 通信覆盖 sparse projection；shared-K 通信覆盖剩余 indexer 计算窗口。
两个 CP collective 在所有 ranks 上保持相同 launch 顺序。

MSA v1 保持同一时刻只有一个 collective，并将 K/V 打包通信：

```text
index_qk -> launch index-K cast -> sparse_qkv -> wait index-K
-> launch packed K/V cast -> Indexer -> prepare attention metadata
-> wait K/V -> Sparse Attention -> output linear
```

### 9.4 Scheduled backward overlap

```text
launch async shared-K group-cast
-> output linear backward
-> optional launch async index-K group-cast
-> wait shared-K
-> Sparse Attention backward
-> launch async shared-dKV group-reduce
-> wait index-K
-> CuTe KL backward
-> launch async dindex-K group-reduce
-> wait shared-dKV
-> sparse joint-QK graph backward
-> wait dindex-K
-> index joint-QK graph backward
```

backward 只 group-cast 一份 required shared K，先供 sparse backward 使用，再供
KL backward 使用。shared-dKV 必须在整个 sparse joint-QK graph backward 前
完成；dindex-K 只在 index graph backward 前等待，因此可覆盖
完整 sparse-QK backward。

`kl_loss_coeff == 0` 时不 launch backward index-K cast/reduce，但仍以零
`dindex_q/dindex_k` 联合驱动 index Q/K graph，使 index 参数得到显式零梯度。
CP1 走同一 launch/wait 时序，只是 work 为 identity。

MSA v1 backward 的无重算顺序为：packed K/V cast 由 output-linear backward
覆盖，index-K cast 由 sparse backward 覆盖，packed dK/dV reduce 由 KL backward
覆盖，最后 dindex-K reduce 覆盖 sparse-QKV callback backward。

### 9.5 Scheduled recompute backward

两个 recompute 开关都打开时使用以下依赖顺序：

```text
recompute sparse linear + RMSNorm/RoPE
-> launch async shared-K group-cast
-> recompute index linear + RMSNorm/RoPE
-> wait shared-K
-> optional launch async index-K group-cast
-> recompute Sparse Attention forward（不重算 Indexer）
-> output linear backward
-> Sparse Attention backward
-> launch async shared-dKV group-reduce
-> wait index-K
-> CuTe KL backward
-> launch async dindex-K group-reduce
-> wait shared-dKV
-> sparse Q/K callback backward
-> wait dindex-K
-> index Q/K callback backward
```

core output 在 forward 被 output linear 保存后释放 storage。backward sparse-forward
重算完成后，通过 StorageImpl data-pointer sharing 零拷贝回填所有 output-linear
保存的 view；重算 tensor 同时供 sparse backward 使用。该过程没有 D2D copy，也不
更新 Tensor version counter。

shared-K 是 sparse-forward 重算的直接依赖，因此优先通信，并用 index Q/K callback
重算覆盖；index-K 直到 KL 才消费，等 shared-K ready 后再启动，并由 sparse-forward
重算、output-linear backward 和 sparse backward 提供覆盖窗口。forward 的 indexer
结果直接复用，backward 不重复 index attention 或 TopK。

## 10. Cache 与无隐式同步约束

runtime cache 使用排序后的 global CP ranks 作为稳定 group identity，每个 group
有一个 LRU：

```text
MAGI_MSA_RUNTIME_CACHE_SIZE=16  # default
```

每个 entry 是完整 `_MsaRuntimeMgr`，没有 dispatch/backend 两级 cache，也没有
per-device lazy state。`clear_cache()` 可以清理全部 entries，或只清理指定 CP
group。

host planning 只使用 CPU metadata：

- 解析 `cu_seqlens`；
- native dispatch solver；
- `AttnSlice/AttnBucket`；
- required-K ranges；
- collective split sizes 和 rank routes。

禁止 CUDA `cu_seqlens`，避免 `.cpu()/.item()/.tolist()` 引入 GPU→CPU 同步。
device metadata 只从 host tuple 单向 H2D；当前实现没有显式
`torch.cuda.synchronize()`。

## 11. 当前限制

- 只支持 packed-varlen causal self-attention；
- model 必须先 dispatch token；可自行 projection 后调用 `calc_msa`，或将
  projection callbacks 交给 `calc_msa_scheduled`；
- CP>1 要求 NCCL group；
- CP1 仍要求真实 world-size-one process group；
- one-rank-one-device；创建 key 后不能换 device 使用；
- 当前拒绝 native grpcoll mode；
- `calc_msa` 通信串行；scheduled API 支持当前的多流 overlap，但不支持
  fine-grained kernel 内通信；
- scheduled recompute 可独立选择 Q/K callbacks 或 sparse core；仍不支持
  higher-order gradient 或 CUDA Graph capture；
- scheduled callback 参数不属于外层 autograd graph，只支持从返回 output 发起
  完整反向遍历，包括 Megatron 使用的直接 C++ autograd-engine 调用；
- scheduled callbacks 不得发起 CP collective；内部 TP 行为必须保证各 rank
  调用顺序一致；
- 不实现 distributed TopK merge；
- 不实现 KV page table；
- MSAV1/MSAV2 shape、dtype、block size 固定；
- 一个 key 对应一组静态 host `cu_seqlens` 和 dispatch config；变化后需要新 key；

## 12. 测试

从仓库根目录运行测试。依赖 Megatron QAT adapter、index-K 压缩算子或 KL 参考实现的用例在缺少相应模块时跳过。

接口和 host metadata 测试：

```bash
python -m pytest -q extensions/tests/test_msa_interface.py
```

CP4 集成测试：

```bash
RUN_MSA_DISTRIBUTED_TESTS=1 \
torchrun --standalone --nproc-per-node=4 \
  -m pytest -q extensions/tests/test_msa_distributed.py
```

双卡 zero-CTA 压测使用合成路由，需要支持 RMA 的 NCCL 2.30 或更高版本及匹配的开发头文件。如无法自动定位 NCCL，请设置 `MAGI_NCCL_HOME`。对于默认使用 `ProcessGroupNCCL2` 的 PyTorch 构建，在启动进程前选择 `ProcessGroupNCCL`：

```bash
TORCH_DIST_USE_NCCL2=0 torchrun --standalone --nproc-per-node=2 \
  extensions/tests/test_msa_zero_cta_route_stress.py
```

当前测试覆盖：

- native dispatch metadata 等价性和 token 完整覆盖；
- opt-in adjacent Q chunk merge；
- 同 doc 不连续 fragments 和 unique required-K prefix；
- group-cast 最终 physical layout；
- symmetric group-reduce；
- calc metadata 和 `fragment_indices`；
- CP1 API/autograd；
- scheduled callbacks 的 caller grad-mode 透传；
- 四种 recompute 组合的 Q/K callback/sparse-forward 调用次数、storage 回填、梯度
  和严格 launch/wait 顺序；
- detached graph split、hidden/linear 梯度与严格 launch/wait 顺序；
- MSA v1 独立 K/V scheduled callbacks、四种 recompute 组合、`no_grad` 和严格
  单 collective launch/wait 顺序；
- backward shared-K 只 group-cast 一次，`kl_loss_coeff=0` 仍产生零 index 参数梯度；
- `kl_loss_coeff=0` 通信 shortcut；
- CUDA `cu_seqlens` 拒绝；
- SM100 CP4 对 CP1 的 8192-token output、Q/K gradient 和
  index Q/K gradient 对齐；
- SM100 CP4、32768 tokens、5 docs 的 scheduled
  linear/RMSNorm/RoPE/core/output 全图对齐；测试中的纯 PyTorch RMSNorm+RoPE
  使用 `torch.compile(fullgraph=True)` 融合，并覆盖 output、hidden、五组 linear
  weights 和四组 RMSNorm weights。

## 13. Index-K 压缩

MSAV2 的 `MsaV2ScheduleOps.index_k_compress(keys, context)` 可在 required-K
通信完成后压缩 index K。`context` 是 solver 提供的
`MsaIndexKLayout.compression`，其类型为 `MsaIndexKCompressionContext`，包含 `required_k_doc_cu_seqlens`、`window`、`starts`、`sizes`
和 `total_rows`；callback 不需要自行重建 layout。返回值是**紧凑布局**：每个压缩窗口一行，即
`[total_index_k_rows, H, D]`，其中 `total_index_k_rows = sum(ceil(seqlen / window))`、
`window = SPARSE_BLOCK_SIZE // INDEX_K_ROWS_PER_BLOCK`，按 required-K 的文档切段累加。
行内 shape、dtype、device 必须与输入一致，且存储连续；行数必须等于
`context.total_rows`，否则调度器报错。callback 必须 deterministic、
out-of-place，支持 autograd；模型可在 callback 中捕获可学习参数。调度器在 backward
重建压缩节点，把 KL 梯度回传到原 K 和参数。

未提供 callback 时（含 serial `calc_msa`），index K 保持**每个 required-K token 一行**，
indexer 走 MSA 的非压缩 kernel（`cu_seqlens_ki=None`），KL 梯度直接落在 token 行上，
不需要任何 gather/scatter。契约是：**有 callback → 压缩 kernel；无 callback → 非压缩
kernel**；backend 缺少对应 kernel 时抛 `NotImplementedError`，不会静默降级。
compact KI 直接喂给 KL kernel，默认走 `method="1-k"` 的 fused compact kernel（单
kernel 直写 center 布局的 dKI），不再展开回 token 行。当前 backend 统一使用 fused `method="1-k"`。只有 tree indexer 仍按 token 寻址，由 backend 展开。

两种布局的 indexer schedule 不同，MSAV2 backend 在当前 runtime 的
`MsaV2BackendState.indexer_schedules` 中按布局各建一次并缓存；同一 runtime
同时服务压缩 decoder 层和未压缩 MTP 层时，两份 schedule 都保留。Magi 不传 workspace，使每次
普通 indexer 调用获得由 kernel 创建且只属于本次调用的 TopK/LSE 输出，供
attention/KL backward 使用，避免后续 layer/microbatch 覆盖。

启用 callback 时，该次调用的 top-k LSE、teacher LSE 和 backward KL 自动排除当前
block：压缩后的当前 block 汇总了 query 之后的 key，不能进入 KL。未启用 callback 的
调用（包括 serial `calc_msa`）不排除。主 attention 的 indices/lengths 保持不变；同一
runtime 可用于压缩 decoder 和未压缩 MTP，每次调用的开关独立保存。required-K 按原
文档拆分，起点必须对齐 backend block，尾部允许不完整 block。

排除由 MSA indexer、attention forward 和 KL backward 的 `ignore_local_block`
完成，KL 直接消费原 top-k indices/lengths，需搭配三者均支持该参数的 MSA 版本。
top-k LSE 沿用 MSA 的共享 index-head LSE 契约。MSAV2 主 attention 的 BF16 和
E4M3 FP8 路径都返回排除当前 block 的 teacher LSE，output 和完整 LSE 保持原路径结果。
默认 callback 为 None；压缩仅支持 MSAV2 scheduled 路径。

启用压缩时 index K 以原始 BF16 参与通信和压缩，QAT payload 在压缩之后生成，且 dtype
必须与 index Q 的 payload 一致；未启用压缩时 index Q/K payload dtype 仍须一致。
