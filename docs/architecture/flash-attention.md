# FlashAttention（attention backend：eager vs flash）

FlashAttention backend 只改变一个核心变量：**Attention 核心是否物化完整 Score / Probability 矩阵**。Q/K/V 投影、QK Norm、RoPE、权重、Dense / Paged KV Cache、Chunked Prefill、调度策略、输入 Token 与 greedy decoding 全部共用；正式实现不调用 PyTorch SDPA，也不依赖第三方 `flash-attn`。

| backend | 实现 | 中间显存 |
|---|---|---|
| `eager`（baseline） | 显式 `QK^T -> 加性 mask -> float32 softmax -> PV`，GQA 先 `repeat_interleave` 展开 K/V | `O(B · H · Q · K)` Score + Probability + 展开 K/V |
| `flash` | Triton 手写前向 Kernel：分块读 K/V、Online Softmax 累加，Score 只活在寄存器 / 共享内存 | `O(B · Q · H · D)`（只有输出） |

## 一、分层与职责

```mermaid
flowchart TD
    CFG["EngineConfig.attention_backend (eager / flash)"] --> RUN["④ Runner: PagedRunner -> get_attn_backend / SlotRunner & LockstepRunner -> get_dense_attn_backend"]
    RUN -->|"主干: builder.build(RawAttentionMetadata)"| BUILD_P["backend 专属 AttentionMetadata"]
    RUN -->|"Dense legacy: builder.build(RawDenseAttentionMetadata)"| BUILD_D["backend 专属 DenseAttentionMetadata"]
    BUILD_P -->|"model(..., attn_metadata=..., attn_backend=..., kv_pools=...)"| MODEL_P["⑤ Qwen3Model.forward -> Qwen3Attention -> AttentionBackend.forward"]
    BUILD_D -->|"dense_model(..., attn_metadata=..., attn_backend=..., past_key_values=...)"| MODEL_D["⑤ model/legacy DenseQwen3Model.forward -> DenseAttentionBackend.forward"]
```

| 层 | 模块 | 职责 |
|---|---|---|
| ⑤ Model | [`model/attention/backend.py`](../../src/mini_infra/model/attention/backend.py) / [`model/legacy/attention/backend.py`](../../src/mini_infra/model/legacy/attention/backend.py) | 同构的主干 `AttentionBackend` 与基线 `DenseAttentionBackend`（均仅 `get_builder_cls` / `forward`）、对应 `*MetadataBuilder`、`Raw*AttentionMetadata` 与 `*AttentionMetadata` 基类 |
| ⑤ Model | [`model/attention/eager.py`](../../src/mini_infra/model/attention/eager.py) / [`model/legacy/attention/dense_eager.py`](../../src/mini_infra/model/legacy/attention/dense_eager.py) | `EagerAttentionBackend`（扁平 varlen + physical block pool）与 `DenseEagerAttentionBackend`：纯 PyTorch 精确参考实现，共用无状态 `eager_gqa_attention`；配对 builder 在前向前一次性预计算加性 `attn_bias`（与变长行映射） |
| ⑤ Model | [`model/attention/flash.py`](../../src/mini_infra/model/attention/flash.py) / [`model/legacy/attention/dense_flash.py`](../../src/mini_infra/model/legacy/attention/dense_flash.py) | Triton Kernel `paged_flash_attention_forward`（`FlashAttentionBackend` + `FlashAttentionMetadataBuilder`）与 `flash_attention_forward`（`DenseFlashAttentionBackend` + `DenseFlashAttentionMetadataBuilder`，仅在选择 flash 时延迟导入 Triton） |
| ⑤ Model | [`model/qwen3.py`](../../src/mini_infra/model/qwen3.py) / [`model/legacy/dense_qwen3.py`](../../src/mini_infra/model/legacy/dense_qwen3.py) | 主干 `Qwen3ForCausalLM.forward`（纯扁平 `[num_tokens]`，层内就地写池）与历史对照 `DenseQwen3ForCausalLM.forward`（零拷贝共享主干权重，服务 Dense / Lockstep 基线），通用算子由 [`model/layers.py`](../../src/mini_infra/model/layers.py) 提供 |
| ④ Worker | [`worker/paged_runner.py`](../../src/mini_infra/worker/paged_runner.py) / [`worker/legacy/`](../../src/mini_infra/worker/legacy/) | 各专职 Runner（`PagedRunner`、`SlotRunner`、`LockstepRunner`）在构造期绑定对应 `AttentionBackend` 并实例化配对 builder，每步在计时区内先 `build` 专属 metadata 再前向 |
| 栈下 Config | [`config/`](../../src/mini_infra/config/__init__.py) | `AttentionBackendKind`（`config/execution.py`）与 `EngineConfig.attention_backend`（`config/engine.py`），与 KV Cache / batching / scheduler 维度正交；非默认时 `str(config)` 追加 `+flash-attention` |

模型仍是 Pure Tensor-In, Tensor-Out：backend 是无状态计算策略，模型不感知其选择来源。

## 二、元数据与可见性契约

Dense 与 Paged 因张量契约与更新语义不同，拆分为两条独立入口，且均采用同构的「`Raw*Metadata` → `*MetadataBuilder.build()` → backend 专属 `*Metadata`」模式（步级 metadata 与 KV 数据彻底分离）：

- **Dense 基线（`DenseQwen3ForCausalLM.forward`）**：`LockstepRunner` / `SlotRunner` 组装 `RawDenseAttentionMetadata(attention_mask, past_len)`，在模型外经配对 builder 构建 `DenseEagerAttentionMetadata`（预计算 `attn_bias`）或 `DenseFlashAttentionMetadata`（透传掩码与 `past_len`），连同配对 `attn_backend` 与只读历史 `past_key_values: Sequence[PastKeyValue]`（`[B, H_kv, past_len, D]`）传入零拷贝权重包装器 `DenseQwen3ForCausalLM.forward` 返回 `(logits, present_key_values)`。
- **现代主干（`Qwen3ForCausalLM`）**：`PagedRunner` 单次 H2D 组装 `RawAttentionMetadata`，由配对 builder 构建 `EagerAttentionMetadata` 或 `FlashAttentionMetadata`，连同配对 `attn_backend` 与常驻 physical block pool `kv_pools: Sequence[PagedKVPool]`（`[num_blocks, block_size, H_kv, D]`）透传进 `Qwen3ForCausalLM.forward`（包括 `slot_mapping` 就地写池在内全部元数据均由 `AttentionBackend.forward` 消费），骨干返回 `hidden_states` 后由 `compute_logits` 按 `logits_indices` 计算词表 `logits`。新增 backend 只需新增「backend + metadata + builder」，Runner 与模型不动。

```text
RawDenseAttentionMetadata:
  attention_mask:  [batch, past_len + query_len] bool  False = padding 位置；有效 Query 行即切片 [:, past_len:]
  past_len:        int = 0                             历史 K/V 序列长度（Prefill / No-Cache 为 0）

RawAttentionMetadata:
  slot_mapping:    [num_tokens]          long          每个有效输入 Token 的写入 physical slot
  query_start_loc: [num_seqs + 1]        long          各请求在 num_tokens 中的前缀和
  block_tables:    [num_seqs, max_blocks] long         logical block -> physical block，右侧 null block(0) 补齐
  context_lens:    [num_seqs]            long          含本步新 Token 的有效上下文长度
  max_query_len:   int                                 单请求最大 Query 长度（纯 Decode 为 1）
  num_decode_seqs: int                                 前导单 Token（q_i == 1）序列数（混批分流切点）
```

`build()` 在各 Runner 的 `StepTimer` 区间内执行，eager `attn_bias` 物化仍计入 `model_ms`（与重构前首层懒物化口径一致）。

Chunked Prefill 必须用**全局**因果偏移：历史长度为 `P` 时，本轮局部 Query `q` 只能读 `k <= P + q`，不能按局部位置用 `k <= q`。

## 三、Kernel 算法

每个 program 负责 `(batch, query head, BLOCK_M 行)`，逐 `BLOCK_N` 读 K/V，float32 维护 `m / l / acc`：

```text
m_new = max(m, rowmax(S_tile))          # S_tile 预乘 log2(e)，用 exp2 代替 exp
alpha = exp2(m - m_new)
P     = exp2(S_tile - m_new)
l     = alpha * l + rowsum(P)
acc   = alpha * acc + P @ V_tile
O     = acc / l
```

相对基础分块实现的关键工程特性：

- **原生 GQA**：Query head `h` 直接读 KV head `h // num_kv_groups`，不做 `repeat_interleave` 显存展开；
- **任意 stride**：K/V 只要求末维连续，Paged Decode 按 block table gather 出的 `transpose` 视图直接消费，零 `contiguous()`；
- **因果 Tile 跳过**：Query Tile 只遍历 `k <= causal_offset + Tile 末行` 的 Key 分块（Full Prefill 约省一半）；
- **全屏蔽行防 NaN**：整个 Key 分块都被左 padding 屏蔽时以 0 作指数基准，避免 `(-inf) - (-inf)`；
- **输出布局**：直接写 `[B, Q, H, D]`，o_proj 前无 `transpose + contiguous` 拷贝；
- **Paged-native 直接寻址与混批分流（`FlashAttentionBackend`）**：主干路径下不再先 gather 成稠密张量，并按 `num_decode_seqs` 将前导单 Token（Decode）前缀与后缀变长（Full / Chunked Prefill）零拷贝分流——Decode 前缀走 GQA 头折叠（同组 Query head 共享一次 KV 块读取）+ 自适应 Split-KV 二阶段 LSE 归约就地写入 `output[:num_decode_seqs]`，Varlen 后缀直接消费 `query_start_loc[num_decode_seqs:]` + `block_tables[num_decode_seqs:]` 流式读块就地写入 `output[num_decode_seqs:]`（`EagerAttentionBackend` 同步按 `num_decode_seqs` 分流，避免为混批 Decode 物化 `max_query_len` 矩形 Score 矩阵）；
- **float32 IEEE 精度**：float32 输入走 `input_precision="ieee"`（禁用 TF32），支撑 `atol <= 1e-4` 的 float32 Parity。

实现边界：CUDA；bfloat16 / float16 / float32；head_dim 为不小于 16 的 2 的幂；forward-only。不含 backward、dropout 与任意稠密 Mask。

## 四、使用

```bash
# 推理（启用 flash attention backend）
mini-infra run --attention-backend flash \
  --caching-method paged-kv-cache --batching-method continuous-batching \
  --batching-policy chunked-prefill --token-budget 64 --max-new-tokens 16

# eager vs flash 端到端对照（其余 EngineConfig 参数不变）
mini-infra run --compare-feature attention-backend eager flash \
  --caching-method paged-kv-cache --batching-method continuous-batching \
  --batching-policy chunked-prefill --token-budget 64 --max-new-tokens 16

# 正确性（Kernel 级与真实模型级数值对齐）
mini-infra verify flash-attention --output tmp/parity_flash_attention.json

# 真实模型 Chunked Prefill + Decode 端到端评测套件
mini-infra bench sweep --engine scheduler \
  --tag dev \
  --suite eager-vs-flash-chunked-prefill \
  --output tmp/benchmark_engine.local.json

# 独立进程长序列微基准
python scripts/benchmark/attention_kernel.py --lengths 256 1024 4096 8192 \
  --output tmp/attention_kernel_prefill.local.json
python scripts/benchmark/attention_kernel.py --mode decode --batch-size 8 \
  --lengths 1024 4096 16384 --output tmp/attention_kernel_decode.local.json
```

## 五、实测（NVIDIA L4 24GB，PyTorch 2.14.1+cu130，Triton 3.8.0）

### 正确性（`mini-infra verify flash-attention`，float32）

| 层级 | 用例 | 最大绝对误差 |
|---|---|---:|
| Kernel | Full Prefill 128 / 非整 Tile 257 / Chunked 64→320 / 左 Padding Chunk Batch（含中间空洞） / 左 Padding Prefill Batch / Dense Decode 1→1025 / Paged Decode 1→1024 | ≤ 8.4e-7 |
| 模型 | Lockstep dense-kv-cache + fixed-batching（全部步 Logits） | 3.7e-5，Token 100% 一致 |
| 模型 | Paged chunked-prefill（首 Token Logits） | 4.0e-5，Token 100% 一致 |

bfloat16 下 Kernel 最大误差约 1e-2（输出本身的 bf16 舍入量级）；模型级 `--dtype bfloat16` 校验全部捕获 Logits 有限且首 Token Logits 最大绝对误差 `<= 1.0`（实测约 `0.59`～`0.69`），后续自回归步因 28 层归约顺序差异在 greedy 临界点可能翻转个别 Token，严格逐字等价性结论以 float32 为准。

### Full Prefill 微基准（batch=1，16 Q 头 / 8 KV 头，head_dim=128，bfloat16，因果）

| 长度 | eager p50 | flash p50 | 加速比 | eager 增量峰值显存 | flash 增量峰值显存 |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.478 ms | 0.109 ms | 4.41x | 12.1 MiB | 1.0 MiB |
| 1024 | 2.353 ms | 0.131 ms | 17.95x | 170.0 MiB | 4.0 MiB |
| 4096 | 40.199 ms | 1.553 ms | 25.88x | 2624.0 MiB | 16.0 MiB |
| 8192 | 159.458 ms | 7.481 ms | 21.31x | 10432.0 MiB | 32.0 MiB |

### Decode 微基准（batch=8，Q=1）

| K 长度 | eager p50 | flash p50 | 加速比 | eager 增量峰值显存 | flash 增量峰值显存 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.680 ms | 0.221 ms | 3.07x | 65.3 MiB | 0.0 MiB |
| 4096 | 2.852 ms | 0.587 ms | 4.86x | 261.1 MiB | 0.0 MiB |
| 16384 | 11.299 ms | 2.326 ms | 4.86x | 1044.2 MiB | 0.0 MiB |

eager 的增量显存包含 GQA 展开的 K/V 副本与加性 `attn_bias`，二者都是真实 baseline 路径的开销。

### 真实模型端到端评测（`eager-vs-flash-chunked-prefill`，2048 Prompt / 256 硬预算 / 16 输出）

| 指标 | eager | flash | 对比 |
|---|---:|---:|---:|
| 模型前向时间（`e2e_model_ms`） | 1163.87 ms | 1027.12 ms | 1.13x |
| Makespan（`makespan_ms`） | 1186.32 ms | 1048.23 ms | 1.13x |
| Service TTFT（`prefill_ms_p50`） | 447.71 ms | 400.89 ms | 1.12x |
| 输出吞吐（`throughput_tok_s`） | 13.55 tok/s | 15.29 tok/s | +12.8% |
| 峰值显存（`peak_allocated_mb`） | 1896.2 MiB | 1871.8 MiB | -1.3% |

## 六、结论边界

- 可推广的机制性结论：Online Softmax 不保存完整 Attention 矩阵即可得到相同数学结果；eager 中间显存随 Full Prefill 长度平方增长，flash 只随输出线性增长；Kernel 级加速会被 Projection / MLP / KV Cache 管理 / 调度稀释，端到端收益远小于微基准（Chunked Prefill 把 Query 长度限制在 token budget 内时尤甚）。
- 不可推广的测量性结论：加速比只对本代码、版本、形状与 L4 负责；教学 Kernel 不代表 PyTorch SDPA、官方 flash-attn 或生产推理框架性能。
- 后续演进：Decode 步 CUDA Graph 已落地（见 [CUDA Graph](cuda-graph.md)，eager / flash backend 均可整图录制）；Prefill / MIXED 步按 `num_tokens` 分桶的分段捕获仍待演进。
