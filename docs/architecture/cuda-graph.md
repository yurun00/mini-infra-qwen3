# CUDA Graph（Full Decode 整图与 Piecewise 分段图）

`--cudagraph-mode`（`EngineConfig.cudagraph_mode: CudaGraphMode`）提供四种正交执行模式：引擎初始化时在设备专属非默认录制流（`cudagraph_capture_stream`）上按统一降序计划、共享单一 graph pool 录制不含 `lm_head` 的骨干 CUDA Graph，运行期由纯 CPU `CudaGraphDispatcher` 按单步形态 O(1) 分派至 Full Decode 整图、Piecewise 分段图或 eager，图外按真实 `logits_indices` 执行 `compute_logits` 与采样。仅支持 `paged-kv-cache` 且需 CUDA 设备；与 `batching_policy`、`attention_backend`、prefix caching 完全正交组合。

## 一、四模式策略与瓶颈对应

| 阶段 | 瓶颈特征 | 适用捕获方式 |
|---|---|---|
| Decode（每请求 1 Token） | Overhead-Bound：Qwen3-0.6B 每步 28 层 × 约 15 个 Kernel，CPU 侧 Kernel Launch 成为墙 | **Full Decode 整图**：Attention 一并入图，整步仅 **1 次** `cudaGraphLaunch` |
| MIXED / 中小 Prefill（`ragged-batch` / `chunked-prefill`） | 既有变长分页 Attention，又在 28 层非 Attention 算子（RMSNorm / QKV / RoPE / O-Proj / SwiGLU）上承受约 35–45 ms CPU 发射底噪 | **Piecewise 分段图**：以 `AttentionBackend` 为切分点录制 **`L + 1` 段**非 Attention 子图，层间仅对真实前缀 `[:num_actual_tokens]` 执行紧凑 Attention |
| 超大 Prefill（`num_tokens > 1024`） | Compute-Bound（大 GEMM 远大于发射开销） | 自动回落 **eager**，避免录制超大桶的耗时与显存开销 |

| `CudaGraphMode` | 纯单 Token 步（`max_query_len == 1` 且 `num_seqs <= max_batch`） | 其他步（Prefill / Chunked Prefill / MIXED，`num_tokens <= max_tokens`） | 超出最大桶 |
|---|---|---|---|
| `none` | eager | eager | eager |
| `full-decode` | Full Decode 整图（1 次 launch） | eager | eager |
| `piecewise` | Piecewise 分段图（`L + 1` 段图 + `L` 次紧凑 Attention） | Piecewise 分段图 | eager |
| `full-and-piecewise` | Full Decode 整图（1 次 launch） | Piecewise 分段图（共享同一 graph pool） | eager |

## 二、组件与数据流

```mermaid
flowchart TD
    A["EngineCore.__init__"] --> B["PagedRunner.initialize_input_batch<br/>InputBatch + CudaGraphDispatcher.from_mode(...)"]
    B --> C["PagedRunner.initialize_kv_cache"]
    C --> D["PagedRunner.capture_model<br/>cudagraph_capture_stream + 共享 graph_pool<br/>capture_plan() 统一降序: 预热 → 录制"]
    E["execute_model(seq_inputs)"] --> F["CudaGraphDispatcher.dispatch_seq_inputs<br/>+ InputBatch.prepare_step"]
    F -->|"FULL_DECODE<br/>(q_len == 1 且 num_seqs ≤ max_batch)"| G["padded decode<br/>CudaGraphWrapper.replay(padded_B)<br/>hidden_states [padded_B, H]"]
    F -->|"PIECEWISE<br/>(num_tokens ≤ max_tokens)"| H["Token-only 补齐 + 紧凑 Attention<br/>PiecewiseCudaGraphWrapper.replay<br/>(L+1 段图交替 L 次 Attention(out=))<br/>hidden_states [:num_actual_tokens, H]"]
    F -->|"NONE (eager)"| I["紧凑布局<br/>eager _run_backbone"]
    G --> J["图外 _compute_logits → greedy_sample"]
    H --> J
    I --> J
```

### Piecewise 分段计算流（单桶 `T_pad`，真实前缀 `T_real`）

```mermaid
flowchart LR
    In["InputBatch 静态缓冲<br/>input_ids[:T_pad], positions[:T_pad]"] --> S0["Segment 0<br/>embed + rope + layer[0].pre_attention<br/>→ 写 _PiecewiseWorkspace"]
    S0 --> A0["Eager Layer 0 Attention<br/>attn_backend.forward(q/k/v[:T_real],<br/>kv_pools[0], out=ws.attn_output[:T_real])"]
    A0 --> S1["Segment 1..L-1<br/>layer[i].post_attention +<br/>layer[i+1].pre_attention"]
    S1 --> AL["Eager Layer L-1 Attention<br/>out=ws.attn_output[:T_real]"]
    AL --> SL["Segment L<br/>layer[L-1].post_attention + norm<br/>→ ws.hidden_states[:T_real]"]
```

| 组件 | 职责 |
|---|---|
| `CudaGraphMode`（`config/execution.py`） / `CudaGraphDispatcher`（`worker/cudagraph_dispatcher.py`） | 纯 CPU 策略与查表模块（不依赖 `torch.cuda`）：统一管理 Full Decode `cudagraph batch size`（`[1, 2, 4]` + 8 步长 + `cap`，上限 512）与 Piecewise `cudagraph token size`（`[1, 2, 4]` + 8 步长 `8..64` + 16 步长 `80..256` + 64 步长 `320..512` + 128 步长 `640..1024` + `cap`，上限 1024 共 31 桶），同源产出统一降序 `capture_plan()`（同尺寸先 `PIECEWISE` 后 `FULL_DECODE`）与运行期 O(1) `dispatch_seq_inputs()` |
| `Qwen3Attention` / `Qwen3DecoderLayer`（`model/qwen3.py`）与 `AttentionBackend.forward(..., out=...)`（`model/attention/`） | ⑤ compute plane 保持纯无状态：`prepare_qkv` / `project_output` / `pre_attention` / `post_attention` 为分段图提供显式切分入口（`forward` 维持 `self.self_attn(...)` 调用以兼容 `profiling/hooks.py`）；`EagerAttentionBackend` 与 `FlashAttentionBackend` 支持 `out=` 零拷贝直写外部静态工作区（在 `write_kv_to_paged_pool` 前经 `validate_attention_out` 校验） |
| `InputBatch`（`worker/input_batch.py`） | 按 `CudaGraphDispatcher` 返回的 `(mode, padded_num_tokens)` 在同一次合并 H2D 内组装输入：`FULL_DECODE` 走 padded decode（满宽 `block_tables` + 伪序列写 null block）；`PIECEWISE` 仅将 `input_ids` / `position_ids` 尾部补 0，`raw_attn_metadata` 保持在真实 `[:num_actual_tokens]` 紧凑布局；提供 `prepare_dummy_full_decode`（`FullCaptureInputs`）与 `prepare_dummy_piecewise`（`PiecewiseCaptureInputs`）保证录制与重放同形同基址 |
| `cudagraph_capture_stream` / `CudaGraphWrapper` / `weak_ref_tensor`（`worker/cuda_graph.py`） | 按设备索引复用专属非默认录制流（使 warmup 与 capture 共享同一流与 cuBLAS workspace，避免 capture 期污染 graph pool）；`CudaGraphWrapper` 接受外部共享 `pool`，录制末尾经 `weak_ref_tensor` 脱钩输出 `StorageImpl` 引用计数跨桶复用显存，运行期以显式 `replay(padded_batch_size)` 重放 |
| `_PiecewiseWorkspace` / `PiecewiseCudaGraphWrapper`（`worker/cuda_graph.py`） | 在 graph pool 之外一次性全零预分配 7 个段间静态缓冲（`hidden_states` / `cosine` / `sine` / `query` / `key` / `value` / `attn_output`，Qwen3-0.6B `bf16` 在 256 / 1024 上限下分别占 `3.6 MiB` / `14.5 MiB`）；每桶在共享 `pool` 内录制 `L + 1` 段非 Attention 子图（段函数返回 `None`，图内临时激活即时归还 graph pool）；`replay(...)` 交替重放段图与零拷贝 `attn_backend.forward(..., out=ws.attn_output[:T_real])`；不持有 `model` / `PagedRunner` 引用，确保零引用环 |
| `PagedRunner.capture_model()`（`worker/paged_runner.py`） | 在 `cudagraph_capture_stream` 内创建单一 `graph_pool_handle()`，按 `dispatcher.capture_plan()` 统一降序完成全部预热、同步后再统一降序录制，返回 `CudaGraphCaptureProfile`（含 `cudagraph_mode`、可选嵌套 `PiecewiseCaptureProfile`、耗时与显存增量） |
| `EngineCore` / `ScheduleMetrics`（`engine/`） | `cudagraph_mode != NONE` 时于初始化末尾调用 `capture_model()` 并打 `01b_paged_cudagraph_captured` 快照；`StagedStepTimer` 正交拆解 `model_ms` 与 `host_submit_ms`，汇总为 `mean_decode_step_ms` / `mean_decode_host_submit_ms` 与 `mean_mixed_step_ms` / `mean_mixed_host_submit_ms` |

## 三、静态形状、地址契约与隔离保证

1. **Full Decode（`FULL_DECODE`）**：
   - `input_ids` / `positions` / `slot_mapping` / `query_start_loc` / `context_lens` 为固定基址 arena 的 `[:B]` 切片；`block_tables` 为满宽 `[B, max_blocks_per_req]`；伪序列 `[num_seqs, B)` 恒为 `(input_id=0, position=0, slot=0, context_len=1)`，只写 `null block` slot 0、只读各自首 slot 有限值，与真实序列完全隔离。
   - 骨干输出经 `weak_ref_tensor` 脱钩引用计数归还共享私有池，图外 `_compute_logits` 仅对真实待采样行执行 `lm_head`（满采样单 Token 步走 `hidden_states[:num_seqs]` 零拷贝快路径）。
2. **Piecewise（`PIECEWISE`）**：
   - 仅 `input_ids[:T_pad]` / `positions[:T_pad]` 补 0 进入段图；`raw_attn_metadata` 与 `block_tables` 维持真实紧凑形状 `[:T_real]` / `[:num_seqs, :max_blocks]`，**零 Padding Attention 计算、零 `null block` 写入**。
   - `_PiecewiseWorkspace` 全零初始化，确保右侧补齐位 `[T_real, T_pad)` 在 `post_attention` 中恒为有限值；因 Linear / RMSNorm / RoPE / SwiGLU 均严格逐行独立，右侧补齐位不会污染前 `T_real` 行（仅 GEMM M 维变化引起 `float32` 约 `2e-5` 量级累加微差）。
   - `FULL_AND_PIECEWISE` 下两类图共享同一个 `graph_pool_handle()`，实测 `capture_allocated_bytes == 0 MiB`，峰值显存与 `PIECEWISE` 完全一致。

## 四、正确性验证

- `mini-infra verify cuda-graph`：真实 Qwen3-0.6B 权重（`float32` + `flash`）全覆盖 `full-decode`、`piecewise` 与 `full-and-piecewise` 三种启用模式，包含 Runner 级逐步校验（`PairwisePagedRunner`，覆盖 3 → 4 padded decode 及退场复用 MIXED 步，最大 Logits 误差 `~2.2e-5`、最大相对 KV 误差 `~5.1e-5`、整池与非活跃 batch slot 隔离）及 `ragged-batch(token_budget=64)` 端到端 100% Greedy Token 一致（首 Token Logits 最大误差 `~2.8e-5`）。
- `pytest tests/gpu/parity/test_cuda_graph_parity.py`：tiny 模型覆盖 `eager` / `flash` × `full-decode` / `piecewise` / `full-and-piecewise`、Chunked Prefill 不采样、MIXED 部分采样、超最大桶回落 eager、共享 graph pool 复用、`gc.disable()` 引用计数严格零泄漏，以及 `profile_scope` 断言（Full Decode 恰 `1` 次 `cudaGraphLaunch`；Piecewise MIXED 步恰 `L + 1` 次 `cudaGraphLaunch`、`kernel_launch_calls` 降幅 >50%、`host_submit_ms` 显著下降）。
- `tests/unit/test_cuda_graph.py`（CPU）：`CudaGraphMode` / `CudaGraphDispatcher` 分桶与 O(1) 分派、`InputBatch` 三态布局与静态基址、CPU 真实段逻辑替身全模式端到端校验、历史 `CudaGraphCaptureRecord` / `ScheduleMetricsRecord` 向后兼容。
- `python scripts/profiling/cuda_graph_launches.py`：基于 `mini_infra.profiling` 剖析稳态 Decode 的 Host CUDA Runtime 提交事件次数（详见 [Profiling 指南](../guides/profiling.md)）。

## 五、实测（NVIDIA L4，Qwen3-0.6B，`bfloat16`，continuous-batching + paged-kv-cache(block_size=16)）

### 5.1 Full Decode 跨并发与上下文扩展性（`warmup=1, repeats=3` 中位数）

| backend | 负载（请求数 × Prompt / 输出，并发上限） | Decode ITL p50（ms） | Makespan（ms） | 输出吞吐（tok/s） | 峰值显存（MiB） |
|---|---|---:|---:|---:|---:|
| flash | 1 × 128 / 128，mrr=1 | 37.38 → 7.46（**5.01x**） | 4821 → 988（4.88x） | 26.5 → 129.5 | 1179 → 1187 |
| flash | 8 × 128 / 128，mrr=8 | 38.44 → 8.45（**4.55x**） | 4961 → 1115（4.45x） | 206.4 → 918.6 | 1403 → 1412 |
| flash | 32 × 256 / 128，mrr=32 | 38.02 → 13.30（**2.86x**） | 5220 → 2052（2.54x） | 784.6 → 1996.1 | 2752 → 2760 |
| flash | 同上 + ragged-batch(512) | 38.08 → 13.49（**2.82x**） | 5593 → 2396（2.33x） | 732.3 → 1709.8 | 2507 → 2515 |
| eager | 1 × 128 / 128，mrr=1 | 43.24 → 7.98（**5.42x**） | 5584 → 1066（5.24x） | 22.9 → 120.0 | 1181 → 1189 |
| eager | 8 × 128 / 128，mrr=8 | 44.81 → 12.33（**3.63x**） | 5818 → 1605（3.62x） | 176.0 → 637.9 | 1420 → 1428 |
| eager | 32 × 256 / 128，mrr=32 | 50.52 → 49.94（1.01x） | 6887 → 6887（1.00x） | 594.8 → 594.7 | 3043 → 3051 |
| eager | 同上 + ragged-batch(512) | 50.55 → 50.08（1.01x） | 7341 → 7094（1.03x） | 558.0 → 577.4 | 2637 → 2645 |

### 5.2 四模式 Serving 消融实测（`eager-vs-cuda-graph-serving`，`flash`，`mrr=8`，`warmup=1, repeats=3` 中位数）

| 场景 / 组批策略 | `cudagraph_mode` | Decode 步（Host 提交） | Mixed 步（Host 提交） | ITL p50 / p95（ms） | Makespan（ms） | 吞吐（tok/s） | 峰值显存（MiB） | 录制耗时（ms） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_padded_decode`<br/>`prefill-first` | `none` | 39.94（38.58） | — | 40.19 / 79.31 | 2978.3 | 128.9 | 1505.1 | — |
| | `full-decode` | 8.77（0.26） | — | 8.87 / 48.99 | 782.8 | 490.6 | 1513.2 | 161.8 |
| | `piecewise` | 9.15（5.68） | — | 9.22 / 19.61 | 728.0 | 527.5 | 1527.7 | 1288.1 |
| | `full-and-piecewise` | **8.79（0.26）** | — | **8.91 / 19.32** | **703.7** | **545.7** | 1527.7 | 1451.8 |
| `dynamic_padded_decode`<br/>`ragged-batch(256)` | `none` | 40.54（39.16） | 44.43（42.82） | 40.91 / 44.87 | 3044.1 | 126.1 | 1461.5 | — |
| | `full-decode` | 8.70（0.29） | 44.50（42.89） | 8.90 / 44.91 | 1070.4 | 358.8 | 1469.7 | 164.3 |
| | `piecewise` | 9.10（5.90） | 12.82（8.73） | 9.26 / 13.00 | 720.1 | 533.3 | 1473.3 | 968.6 |
| | `full-and-piecewise` | **8.75（0.28）** | **12.91（8.82）** | **8.97 / 13.16** | **700.0** | **548.6** | 1473.3 | 1124.3 |
| `long_prefill_dilution`<br/>`ragged-batch(256)` | `none` | 41.64（40.27） | 44.85（43.22） | 42.09 / 46.28 | 2900.2 | 110.3 | 1749.9 | — |
| | `full-decode` | 9.87（0.34） | 44.18（42.58） | 10.64 / 44.73 | 1390.1 | 230.2 | 1758.1 | 166.2 |
| | `piecewise` | 9.86（6.02） | 16.04（8.32） | 10.68 / 19.06 | 802.9 | 398.5 | 1761.7 | 977.4 |
| | `full-and-piecewise` | **9.97（0.34）** | **16.07（8.26）** | **10.71 / 19.08** | **807.7** | **396.2** | 1761.7 | 1141.8 |

解读：

- **Piecewise 彻底消除 `ragged-batch` 的 MIXED 步发射墙**：在 `long_prefill_dilution` 与 `dynamic_padded_decode` 下，`full-decode` 的 MIXED 步仍停留在 `44 ms`（`ITL p95 ≈ 45 ms`，几乎无加速）；叠加 Piecewise 后 MIXED 步降至 **`12.9–16.1 ms`（2.79x–3.44x）**、MIXED Host 提交耗时下降 **~80%**，`ITL p95` 加速 **2.43x–3.41x**，`Makespan` 相对 `full-decode` 再提速 **1.53x–1.72x**（相对 eager 达 **3.59x–4.35x**）。
- **`full-and-piecewise` 兼得最优 Decode 与 MIXED 表现**：相比纯 `piecewise`（纯 Decode 步仍需 29 次 graph launch + 28 次 Attention，Host 提交 `~5.7–6.0 ms`），`full-and-piecewise` 将纯 Decode 步 Host 提交进一步压至 **`~0.26–0.34 ms`（-99.2% ~ -99.4%）**，同时在共享 graph pool 下峰值显存与 `piecewise` 持平（精确到 `0.0 MiB`）。
- **极低显存开销**：得益于 `cudagraph_capture_stream`、`weak_ref_tensor` 与段图返回 `None`，全模式 `capture_allocated_bytes == 0.0 MiB`；总显存增量仅为捕获流 cuBLAS workspace（`~8.1 MiB`）与 `_PiecewiseWorkspace`（`token_budget=256` 下 `3.6 MiB`，上限 `1024` 下 `14.5 MiB`），占模型权重与物理池显存不足 `1.2%`。

## 六、边界与后续

- `full-and-piecewise` 的一次性录制耗时在 `max_tokens=256` 下约 `1.1 s`、`max_tokens=1024` 下约 `1.5 s`；当前每次 `run_scheduler` 均新建 `EngineCore` 重新录制（离线评测语义），在线 Serving 常驻引擎下只需启动时录制一次即可长期摊销。
- Full Decode 满宽 block table 使 flash Split-KV 按 `max_blocks_per_req` 而非本步真实最大上下文切分；小并发下若实际上下文远短于最长请求，Split-KV 并行度低于 eager / piecewise 步。
- `host_submit_ms` 仅衡量 `StagedStepTimer` 区间内（前向/图重放 + 采样）末尾 `synchronize` 之前的 Host 提交耗时，不含 `InputBatch.prepare_step`（已单列为 `cache_management_ms`）与 `.tolist()` D2H 回传；在冷启动、开启 Profiler 或 GPU-bound 步（发射数超过驱动异步队列深度触发反压）下会混入等待时间。
- 后续演进方向：异步调度流水线（GPU 侧采样与多步重叠以消除每步 `.tolist()` D2H 同步）、Speculative Decoding（结合 Multi-Query Decode Attention 与均匀验证步 Full Graph）。
