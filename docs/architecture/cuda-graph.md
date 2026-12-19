# CUDA Graph（整步 Decode 图捕获）

`--cuda-graph enabled`（`EngineConfig.is_cudagraph_enabled`）启用整步 Decode 骨干 CUDA Graph：引擎初始化时按 cudagraph batch size 录制骨干前向（不含 `lm_head`）的 CUDA Graph，运行期纯单 Token 步补齐（padded decode）后重放骨干图，图外按真实 `logits_indices` 执行 `compute_logits` 与采样，Prefill / MIXED 步保持 eager。仅支持 `paged-kv-cache` 且需 CUDA 设备；与 `batching_policy`、`attention_backend`、prefix caching 正交组合。

## 一、为什么只捕获 Decode

| 阶段 | 瓶颈 | CUDA Graph 收益 |
|---|---|---|
| Prefill / Chunked Prefill | Compute-Bound（大 GEMM） | 可忽略：Kernel 执行时间远大于发射开销，且 `num_tokens` 变化大、分桶成本高 |
| Decode（每请求 1 Token） | Overhead-Bound：Qwen3-0.6B 每步 28 层 × 约 15 个 Kernel，单 Kernel 只跑数微秒，CPU 侧 Python 调度 + Kernel Launch 成为墙 | 一次 `graph.replay()` 替代数百次发射，GPU 连续执行 |

## 二、组件与数据流

```mermaid
flowchart TD
    A["EngineCore.__init__"] --> B["PagedRunner.initialize_input_batch<br/>InputBatch(cudagraph_batch_sizes)"]
    B --> C["PagedRunner.initialize_kv_cache"]
    C --> D["PagedRunner.capture_model<br/>降序: prepare_dummy_full_decode(B) → 预热 → 录制"]
    E["execute_model(seq_inputs)"] --> F["InputBatch.prepare_step"]
    F -->|"q_len == 1 且 num_seqs ≤ max size"| G["padded decode<br/>is_cudagraph_batch=True"]
    F -->|"其他（Prefill / MIXED / 超上限）"| H["紧凑布局<br/>eager _run_backbone"]
    G --> I["CudaGraphWrapper(inputs).replay()<br/>hidden_states [B, H]"]
    I --> J["图外 _compute_logits → greedy_sample"]
    H --> J
```

| 组件 | 职责 |
|---|---|
| `compute_cudagraph_batch_sizes(max_num_reqs)`（`worker/cuda_graph.py`） | cudagraph batch size = `[1, 2, 4]` + 8 的倍数 + `max_num_reqs`，上限 512（更大的批次回落 eager） |
| `InputBatch`（`worker/input_batch.py`） | `prepare_step` 判定纯单 Token 步（`max_query_len == 1` 且 `num_seqs ≤ max size`）后，在同一次合并 H2D 内补齐伪序列（`logits_indices` 仅保留真实待采样行，与 `num_sampled` 解耦）；`prepare_dummy_full_decode(B)` 为录制构造同布局输入；二者共用 `_build_cudagraph_decode_inputs`，保证录制与重放同形、同 stride、同基址 |
| `CudaGraphWrapper` / `weak_ref_tensor`（`worker/cuda_graph.py`） | 每个 batch size 一张 `torch.cuda.CUDAGraph`，共享 `graph_pool_handle()`；录制前 eager 预热 1 次（Triton JIT、cuBLAS workspace）；录制末尾通过 `weak_ref_tensor`（基于 `__cuda_array_interface__` 构造不持有 `StorageImpl` 引用计数的裸地址视图）让各桶骨干输出 `hidden_states` 立即归还 `self._pool` 空闲表跨桶重叠复用；不持有 runnable（仅 `capture(runnable, inputs)` 时传入），避免 Runner ↔ wrapper 引用环推迟显存释放 |
| `PagedRunner.capture_model()` | 按 batch size **降序**先全部 eager 预热、再在同步后统一起止录制（最大图先占池，小图复用其中间激活显存），返回 `CudaGraphCaptureProfile`（`captured_batch_sizes` / `capture_ms` / `capture_allocated_bytes` / `capture_reserved_bytes` / `static_buffer_bytes`）；`execute_model` 按 `ModelInputs.is_cudagraph_batch` 分派重放或 eager |
| `EngineCore` / `run_scheduler` | `config.is_cudagraph_enabled` 为真时于初始化末尾调用 `capture_model()`、打 `01b_paged_cudagraph_captured` 显存阶段快照，并将 `CudaGraphCaptureProfile` 透传至 `ScheduleResult.cudagraph_capture_profile`（录制耗时计入启动成本，不计入 `run()` 墙钟）；每步由 `StepTimer` 正交拆分设备执行耗时（`model_ms`）与纯 CPU 提交耗时（`host_submit_ms`，在末尾 `synchronize` 之前结算）并汇总为 `ScheduleMetrics.host_submit_ms` / `mean_decode_host_submit_ms`；对照入口可通过 `estimate_capture_break_even_decode_steps()` 与 `compute_host_submit_reduction()` 分别量化摊销 Decode 步数与 Host 提交耗时下降比例 |

## 三、静态形状与地址契约

图内固化的是**地址与形状**，读取的是**设备端内容**，因此：

1. **输入**：`input_ids` / `positions` / `slot_mapping` / `query_start_loc` / `context_lens` 均为 `InputBatch` 固定基址 arena 的 `[:B]` 前缀切片；`block_tables` 为 `block_tables_gpu[:B]` **满宽**视图 `[B, max_blocks_per_req]`（eager 步仍按本步真实最大块数切片）；`logits_indices` 仅包含真实待采样位（供图外 `compute_logits` 消费，不进入骨干图）。
2. **Host 侧决策冻结**：attention metadata builder 与 backend 中只依赖形状的 Python 分支（flash 的 Split-KV 切分数、eager 的 `attn_bias` 形状）在录制时按 `(B, max_blocks_per_req)` 固化；真正随步变化的上下文长度与块寻址全部经 `context_lens` / `block_tables` 由设备端读取，零 Host-Device 同步。因此 `eager` 与 `flash` 两种 backend 均可整图录制，无需额外能力声明。
3. **`max_blocks_per_req` 收紧**：静态 block table 宽度决定图内 Attention 的访存上界。`run_scheduler` 按负载最长请求 `ceil((prompt_len + max_new_tokens - 1) / block_size)` 下发（此前为 `num_blocks - 1`，在 `max_running_requests` 较大时会放大数十倍）；单步 Token 上限仍为 token budget 或物理池容量，eager 路径语义不变。
4. **输出（`weak_ref_tensor` 跨桶共享池区间 + 图外 `lm_head`）**：图内骨干输出 `hidden_states` `[B, hidden_size]` 从共享私有池分配；录制末尾经 `weak_ref_tensor` 转为无分配器所有权的弱引用视图存入 `_outputs[B]`，原张量引用计数随即归零并将显存块归还至私有池空闲链表。重放时各桶的 `graph[B]` 与 `_outputs[B]` 仍成对指向该桶录制时固化的地址，图外由 `PagedRunner._compute_logits` 仅对真实待采样行执行 `lm_head`（满采样单 Token 步直接走 `hidden_states[:num_seqs]` 零拷贝快路径，省去伪序列词表 GEMM 与额外 `index_select`）。

## 四、padded decode 与请求隔离

伪序列 `[num_seqs, B)` 恒为 `(input_id=0, position=0, slot=0, context_len=1)`：

- **只写 null block**：`slot_mapping = 0` 指向 null block（block 0，永不分配）的首个 slot；任何真实请求对 null block 的读取都被 `context_lens` 屏蔽（flash 掩码加载 `other=0`，eager 加性 `attn_bias` 置 `finfo.min`）。
- **只读有限值**：`context_len = 1` 使伪序列仅读取其 block table 行的首个 slot（行内容可能是旧请求的残留块号，但 physical block pool 零初始化且只写入有限 K/V），避免 `context_len = 0` 时 Online Softmax 出现 `0 / 0`。
- **行间无交互**：除 Attention 外的算子（Linear、RMSNorm、RoPE、MLP）均逐行独立，伪序列对真实行的唯一影响是 GEMM 的 M 维变化可能改变 cuBLAS 分块选择，`float32` 下误差 `<= 1e-5`。

## 五、正确性验证

- `mini-infra verify cuda-graph` / `pytest tests/gpu/parity/test_cuda_graph_parity.py`：共享 `PairwisePagedRunner` 驱动 Runner 级（tiny 模型覆盖 `eager` / `flash` 及 3 → 4、5 → 6 补齐、恰好命中、退场复用、跨块追加、混批回落，校验逐步 Logits / 逐层落盘 K/V `<= 1e-5`、physical block pool 隔离与重放序列）与真实权重 `flash` 级（padded decode 逐步 Logits、落盘 K/V 与非活跃 batch slot 隔离），辅以 Host launch 事件剖析断言及 `flash` + `ragged-batch` 调度端到端 `float32` Greedy Token 100% 一致校验。
- `tests/unit/test_cuda_graph.py`（CPU）：分桶策略、padded decode 布局与地址、非 uniform decode 回落、参数守卫。
- `python scripts/profiling/cuda_graph_launches.py`：基于 `mini_infra.profiling` 对比单步稳态 Decode 在 eager 与 cuda-graph 下的 `cudaLaunchKernel` / `cuLaunchKernel` / `cudaGraphLaunch` / `cudaMemcpyAsync` 提交事件次数（详见 [Profiling 指南](../guides/profiling.md)）。

## 六、实测（NVIDIA L4，Qwen3-0.6B，`bfloat16`，continuous-batching + paged-kv-cache(block_size=16)）

warmup 1 + repeats 3 取中位数；`bfloat16` 下两侧全部请求 Greedy Token 一致。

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

解读：

- eager 模式下无论 batch 大小 ITL 都约 38–50 ms，说明 Decode 步被 CPU 侧发射开销主导；图重放后 ITL 随 batch 增长才开始反映真实 GPU 计算量（flash：7.5 → 8.5 → 13.3 ms）。
- eager attention backend 在 32 并发时已转为 GPU-Bound（每层 gather + GQA 展开 + 显式物化 Score），无发射开销可省，收益趋零；这正是 flash 与 cuda-graph 叠加的意义。
- 峰值已分配显存恒定仅增加约 `8 MiB`（捕获流 cuBLAS workspace），不随分桶数量增长（降序录制 + 共享池 + `weak_ref_tensor`，最大图的中间激活与输出块被所有小图重叠复用）。
- ragged-batch 的 Makespan 收益低于 prefill-first：其 MIXED 步保持 eager。

## 七、边界与后续

- 仅 uniform decode 步走图；Prefill / MIXED 步的 Kernel 发射开销仍在，`ragged-batch` 下大量 MIXED 步时收益随之缩小。后续可演进为分段图捕获（piecewise）：按 `num_tokens` 分桶、以 Attention 为切分点分段捕获非 Attention 算子。
- 满宽 block table 使 flash Split-KV 按 `max_blocks_per_req` 而非本步真实最大上下文切分；小并发下若实际上下文远短于最长请求，Split-KV 并行度低于 eager 步。
- `host_submit_ms` / `mean_decode_host_submit_ms` 仅衡量 `StepTimer` 区间内（前向/图重放 + 采样）末尾 `synchronize` 之前的 Host 提交耗时，不含 `InputBatch.prepare_step`（已单列为 `cache_management_ms`）与 `.tolist()` D2H 回传；在稳态 overhead-bound Decode 与 CUDA Graph 步中准确反映发射开销，但在冷启动（Triton JIT / `cudaMalloc`）、开启 Profiler 或 GPU-bound 步（单步 eager 发射数超过驱动异步命令队列深度触发反压）下会混入阻塞等待时间，不应将 GPU-bound 步的 `host_submit_ms` 直接等同于纯 CPU 发射开销。
- 每次 `run_scheduler` 都会新建 `EngineCore` 并重新录制（离线评测语义）；在线 Serving 常驻引擎时只需录制一次。
