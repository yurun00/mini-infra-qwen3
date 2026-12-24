# AI Inference Infra Engineering Rules (Core & Always-On)

`mini-infra-qwen3` 推理与调度引擎核心规则。子域细则由 `.agents/rules/` 按需挂载；新增或修改规则须简短准确——直写可判定的红线与代码锚点，省去背景铺垫与泛化套话，优先合并至现存条目而非单列新条。

---

## 一、Agent 工程行为准则

1. **契约与不变量**
   - **张量契约**：明确接口输入/输出的维度语义（如 `[B, H_kv, S, D]`）、`dtype`、设备位置与内存连续性。
   - **状态不变量**：保持调度队列、batch slot / block table 索引、序列长度与 Attention Mask 之间的守恒关系。
   - **瓶颈意识**：明确改动落在 Compute-Bound（Prefill）还是 Memory-Bandwidth / Overhead-Bound（Decode 与调度准备）。

2. **正交演进与最小爆炸半径**
   - 单次改动保持正交，不得混杂架构重构、新特性与评测基准变更。
   - **基线可对照性**：新增优化必须经模式或策略抽象接入，**不得破坏既有 Baseline 路径的可运行性与可对比性**。
   - **零黑盒依赖**：核心运行时（`model/`、`worker/`、`core/`、`engine/`、`entrypoints/`）只用原生 Python 与 PyTorch，**严禁引入 `transformers`、`tokenizers` 等外部封装库**（`transformers` 仅限 `verification/parity/` 与 `tests/gpu/parity/` 作 Golden Reference）。

3. **YAGNI：禁废弃代码与 dead code**
   - **严禁保留兼容旧逻辑的废弃代码**：废弃 member field、过时 method name、兼容性 property、无用参数默认值、forwarding wrapper。
   - **严禁新增 dead code**：无调用点的函数/方法、无读取点的字段。
   - **测试专有代码归位与标注**：仅供 `tests/` 调用的代码优先迁入测试文件；确需留在生产代码中的，必须在注释或 docstring 显式标注 `Test-only`，严禁伪装为通用业务接口。

4. **结果指标变更的端到端联动守恒**
   - 增删改任何结果指标（延迟、吞吐、显存统计、调度事件字段等）必须同步更新：① Pydantic Schema（`bench/result/schema.py`）与受控基准数据（`benchmarks/results/history/`、`benchmarks/golden/`）；② 绘图脚本（`src/mini_infra/bench/plotting/`），严防 KeyError、字段取空或图表损坏。

5. **增量守门，存量债务显式标记**
   - **增量 100% 达标**：新建文件、新函数与本次 Diff 区域必须遵守全部规则；**无用户明确指令不得发起超范围大面积重构**，仅在直接触碰或任务明确要求时推进收敛（且须守住基线可对照性）。
   - **债务标记契约**：存量历史债务以注释显式声明，遇到即跳过告警且不擅自修改——单行/局部用 `# infra-legacy: <reason>`（或 `# infra-legacy(<rule>): <reason>`），文件顶部用 `# infra-legacy-file: <reason>`。

6. **边界校验，内部信任**
   - 只在 `entrypoints/` 与外部 API 边界做入参校验；内部模块信任自身契约，**严禁加 `None` 兜底、`try/except` 吞异常或冗余校验**。
   - **CLI 参数直接访问**：`cli/` 子命令 handler 与 `from_args` 对当前 parser 已注册的参数一律直接写 `args.xxx`，**严禁**用 `getattr(args, "xxx", default)` 兜底（跨子命令共享函数优先拆显式具名参数；单测替身须补全字段，不得在生产代码加 `getattr` 迁就 mock）。

---

## 二、系统架构与不变量

单向依赖栈，对齐现代推理引擎（如 vLLM V1）的前后端解耦、控制流（CPU）与数据流（GPU）分离：

- **分层由依赖决定，不由目录名决定**：模块只要 `import torch` 并持有张量即属 data plane；**只能依赖下游层，严禁反向依赖**，新增模块先声明归属层。
- **输入协议共享层（`inputs/`）**：`PromptInput` 等纯 Python 输入协议类型，**不 `import torch`、不持有张量、不含 tokenize**，供 `entrypoints/`（①）与 `engine/`（②）共同依赖。
- **栈下公共设施（`device.py`、`profiling/`、`utils.py`）**：位于五层栈之下的横切基础设施，栈内任意层可依赖，但**严禁反向依赖栈内任何模块**。

```text
① Entrypoints  (接入层)         用户级入口（generate / GenerationOptions）：参数校验、按 EngineConfig 分发、结果聚合
      ↓
② Engine       (协调层)         驱动 Schedule -> Execute -> Process Outputs 主循环；维护生命周期与时钟；承载 Tokenizer 与输入规约
      ↓
③ Core         (control plane)  Request State Machine、Queue Scheduler、Batch Slot / Logical Block Allocator
      ↓
④ Worker       (data plane)     Input Tensor 组装、Physical KV Cache Pool 读写、Forward 触发与 Device Sampler
      ↓
⑤ Model        (compute plane)  Pure Tensor-In, Tensor-Out：无状态神经网络，仅消费与产出裸 Tensor
```

**各层职责与硬性不变量**

- **① `entrypoints/`**：用户级协议解析与入参校验、调用输入规约、按 `EngineConfig` 分发引擎并聚合跨请求结果。**严禁执行算子计算、分配物理显存、或参与调度排队与 Cache 寻址**。
- **② `engine/`**：承担 `EngineCore` 编排职责，串联 Core（获取调度计划）与 Worker（触发执行），推进请求状态流转、EOS 判定与打点计时（兼含纯 CPU 的 `tokenizer.py` 与 `preprocessing.py`）。**严禁分配物理 KV 显存、拼装模型输入 Tensor 或直接调用底层算子；严禁被 `core/`、`worker/`、`model/` 反向依赖**。
- **③ `core/`**：**100% 纯 Python / CPU 实现，零 `torch` 依赖**。维护请求状态机（`WAITING -> RUNNING -> FINISHED`）、三级调度队列（`ArrivalQueue -> WaitingQueue -> RunningQueue`）与 KV Cache 逻辑映射（batch slot 分配与 `KVCacheManager` block table）。只操作原生整数索引与元数据，**严禁持有 Tensor、分配物理显存、触发 CUDA 同步或调用模型前向**。
- **④ `worker/`**：GPU 算力与物理显存池专职执行者。Runner 在 Host 侧将调度计划批量组装为 GPU 输入 Tensor、驱动 Model Forward 并在设备端采样（Sampler 属本层，不属 `model/`）；Cache Pool 按物理索引（`batch_slot_idx` / `physical_block_id`）原地读写 KV Cache。**只认物理索引与 Tensor，不感知 `request_id` 或业务请求对象；严禁掺杂排队策略或请求状态机；物理池严禁承担输入组装**。
- **⑤ `model/`**：无状态张量计算图（Pure Tensor-In, Tensor-Out），实现 Transformer、Norm、RoPE、Attention 与 MLP 算子。对调度、请求状态与外部 Cache 容器**完全无感知**，**严禁 `import` 或 `isinstance` 任何外部 Cache 容器**，KV 历史仅以裸 Tensor 进出；分词等 CPU 文本处理严格隔离在外。

**严格请求隔离**：无论单独运行、与任意长短请求拼 Batch、处于任意 batch slot / physical block、经历动态抢占/扩缩容或不同长度 Padding，有效 Token 的 `position_ids` 与因果可见范围（Attention Mask / block table 寻址）必须与独立运行时**严格等价**，绝不允许跨请求数值污染。

### 概念统一命名（Concept Naming Registry）

全仓每个架构概念只有一个英文规范名（与代码标识符对齐）；文档与注释**严禁使用中文别名或近义混写**，**不同概念严禁共用一名**。新增概念先登记再写代码。

| 规范名 | 代码锚点 | 定义 |
|---|---|---|
| batch slot | `RequestState.batch_slot_idx`、`RunningQueue.free_batch_slots`、`InputBatch` 槽位维、`DenseSlotCache` 首维、`LockstepState` | 请求级常驻并发位：并发容量空间 `[0, max_running_requests)` 里的一个常驻槽位，一个活跃请求自入场至退场独占一个 |
| input batch | `InputBatch`（`worker/input_batch.py`）、`PagedRunner.input_batch` | Paged 路径在 `PagedRunner` 内持久化的有状态输入批次容器：持有按 `batch_slot_idx` 永久定址的常驻槽位块表（退场与 P/D 切换零块表 H2D 拷贝）及预分配 CPU pinned memory + 固定基址 GPU 静态 buffer，仅消费 `SchedulerOutput` 增量 diff 原地更新并按需在设备端 `index_select` 汇聚至静态 `block_tables_gpu`，为 CUDA Graph 提供恒定显存地址 |
| slot（physical slot） | `RawAttentionMetadata.slot_mapping` / `AttentionMetadata.slot_mapping`、`physical_block_id * block_size + offset` | Paged 路径的 token 级物理存储位：展平 physical block pool 的行号，本步新 token K/V 的写入地址 |
| physical block pool | `PagedBlockCache`、`PagedKVPool` | 逐层 `(key_pool, value_pool)` 物理块张量池，布局 `[num_blocks, block_size, H_kv, D]` |
| free block queue | `FreeKVCacheBlockQueue` | 物理块 ID 的 FIFO 空闲队列；只存整数 ID，不持有显存张量 |
| block table | `block_tables` 张量 / `BaseKVCacheManager` / `KVCacheManager` / `NullKVCacheManager` | 请求级「logical block → physical block」映射，右侧以 null block（`0`）补齐；Dense 路径注入空对象 `NULL_KV_CACHE_MANAGER` 以消除调度侧判空 |
| physical block / logical block / null block | `physical_block_id` / 逻辑块号 / `NULL_BLOCK_ID = 0` | 物理块 = 池内实际显存块；逻辑块 = 某请求的第 k 个块；null block = 永不分配、仅用于补齐寻址 |
| row | `row_idx`（如 `InputBatch` 紧凑物理行） | 单步前向紧凑 batch 张量的物理行号；与 batch slot（常驻并发位）不可混用 |
| attention metadata | `Qwen3Model.forward` / `DenseQwen3Model.forward` 的 `attn_metadata` / `AttentionMetadata`（`EagerAttentionMetadata` / `FlashAttentionMetadata`） / `DenseAttentionMetadata`（`DenseEagerAttentionMetadata` / `DenseFlashAttentionMetadata`） | 模型前向入口透传的纯步级 backend 专属注意力元数据（不含 KV 张量数据），均在模型外由配对 builder 构建：现代主干由 `Qwen3Model.forward(attn_metadata=..., attn_backend=..., kv_pools=...)` 透传（定义于 `model/attention/`），包括 `slot_mapping` 就地写池在内全部字段均由配对 backend 的 `forward` 消费；Dense 历史基线由 `model/legacy` 的 `DenseQwen3Model.forward(attn_metadata=..., attn_backend=..., past_key_values=...)` 承接 |
| raw attention metadata | `RawAttentionMetadata` / `RawDenseAttentionMetadata`、`ModelInputs.raw_attn_metadata` | Runner 组装的 backend 无关寻址/掩码原料（现代主干含 `slot_mapping` / `query_start_loc` / `block_tables` / `context_lens` / `max_query_len` / `num_decode_seqs`；Dense 基线含 `attention_mask` / `past_len`），是 attention metadata builder 的唯一输入 |
| attention metadata builder | `AttentionMetadataBuilder` / `DenseAttentionMetadataBuilder` / `get_builder_cls()` / Runner `attn_metadata_builder` | 各专职 Runner（`PagedRunner`、`SlotRunner`、`LockstepRunner`）构造时实例化配对 builder，每步在计时区内 `build(raw_attn_metadata)` 产出 backend 专属 `AttentionMetadata` / `DenseAttentionMetadata` |
| sampler | `worker/sampler.py` 的 `greedy_sample` | data plane 设备端贪心采样算子：只吃 logits 张量、吐 token 张量，不感知请求状态与计时 |
| history mask | `DenseSlotCache.history_mask` | 标记各 batch slot 内历史 token 有效位置（右对齐）的布尔掩码 |
| scheduler | `ArrivalQueue` / `WaitingQueue` / `RunningQueue` / `BaseIterationScheduler` / `IterationScheduler` / `PhaseExclusiveIterationScheduler` / `run_scheduler` | 调度器概念词统一小写；`Lockstep` 因对应 `LockstepState` / `LockstepRunner` 类保留大写；现代主干 `IterationScheduler` 仅实现 `ragged-batch`，历史 P/D 相位互斥策略隔离于 `core/legacy/phase_exclusive_scheduler.py`（由 `engine/dispatch.py` 经 `scheduler_factory` 注入） |
| scheduler output | `SchedulerOutput` | 单步迭代调度的决策产出：承载本步阶段（`phase`）、被选中请求快照（`scheduled_requests`）、本步计费 Token 数（`num_scheduled_tokens`）、prefill chunk 列表（`prefill_chunks`）、oversize prefill 标记（`is_oversize_prefill`）及面向持久化 `InputBatch` 的稀疏块表增量（`new_blocks_by_batch_slot` / `retired_batch_slots`） |
| batching policy | `BatchingPolicy` / `BatchingPolicyKind`（`prefill-first` / `token-budget` / `chunked-prefill` / `ragged-batch`） | `SchedulerConfig.batching_policy` 单步组批策略 |
| token budget | `TokenBudgetConfig.token_budget` / `ChunkedPrefillConfig.token_budget` / `RaggedBatchConfig.token_budget` | 单步允许的 Token 上限，须不小于 `max_running_requests`；`token-budget` 为 padded 软预算（oversize prefill），`chunked-prefill` 为 padded 硬预算，`ragged-batch` 为零 Padding 真实 Token 硬预算（先保障在途 Decode，剩余预算贪心混批 prefill chunk） |
| ragged batch | `RaggedBatchConfig` / `SchedulePhase.MIXED` / `IterationScheduler._schedule_ragged` | 统一 Token-Budget 混批范式：解除 P/D 相位互斥，将全部在途 Decode（1 Token/请求）与 FCFS 贪心切分的 prefill chunk 拼入同一紧凑 `[num_tokens]` 前向步执行 |
| prefill chunk | `PrefillChunk(state, start, end)`、`RequestState.cache_length` | chunked-prefill 一次 Prefill 步为单个请求划定的 Prompt 区间 `[start, end)`；`cache_length < prompt_len` 的 RUNNING 请求处于 chunked prefill 中间态（不另设状态） |
| prefix caching | `PagedCacheConfig.is_prefix_caching_enabled`、`KVCacheManager.num_computed_tokens` / `allocate_computed_blocks` / `cache_blocks` | Paged 路径复用多请求公共前缀 K/V 的特性；与 `batching_policy` 等调度维度正交 |
| block hash | `BlockHash(hash_value, token_ids)`、`hash_block_tokens` | 满块的链式哈希（父块 `hash_value` + 本块 Token），覆盖从 Prompt 开头到本块的整段前缀 |
| cached block | `KVCacheBlock.block_hash`、`BlockPool` | 已登记 block hash、可被多请求按 `ref_cnt` 共享的 physical block；`ref_cnt == 0` 时留在 free block queue 中（可命中、可惰性淘汰） |
| computed blocks / prefix_cache_hit_tokens | `_get_computed_blocks` 返回值、`RequestState.prefix_cache_hit_tokens`、`SequenceOutput.prefix_cache_hit_tokens` | 新请求入场时命中的 cached block 前缀（至多 `(prompt_len - 1) // block_size` 块）及其 Token 数；Prefill 区间从 `prefix_cache_hit_tokens` 起算 |
| attention backend | `AttentionBackend`（`EagerAttentionBackend` / `FlashAttentionBackend`） / `DenseAttentionBackend` / `AttentionBackendKind`（`eager` / `flash`）/ `EngineConfig.attention_backend` / `get_attn_backend` / `get_dense_attn_backend` | Attention 核心计算（KV 写池 + QK^T -> mask -> softmax -> PV）的可替换无状态实现：现代主干 `AttentionBackend` 消费扁平 varlen Q/K/V 与 physical block pool，历史基线 `DenseAttentionBackend` 消费 4D 矩形 Q/K/V；两条协议同构，均由 `get_builder_cls()` 给出配对 attention metadata builder，`forward` 逐层直接消费其专属 metadata；与 KV Cache、batching、调度维度正交 |
| cuda graph | `EngineConfig.cudagraph_mode`（`--cudagraph-mode`）、`CudaGraphMode` / `CudaGraphDispatcher`（`worker/cudagraph_dispatcher.py`）、`CudaGraphWrapper` / `PiecewiseCudaGraphWrapper` / `CudaGraphCaptureProfile` / `PiecewiseCaptureProfile` / `cudagraph_capture_stream` / `weak_ref_tensor`（`worker/cuda_graph.py`）、`PagedRunner.capture_model` | 骨干 CUDA Graph 体系（支持 `none` / `full-decode` / `piecewise` / `full-and-piecewise` 四模式）：引擎初始化时在设备专属 `cudagraph_capture_stream` 上按 `CudaGraphDispatcher.capture_plan()` 降序、共享同一 graph pool 录制不含 `lm_head` 的骨干图，采集 `CudaGraphCaptureProfile`（含可选嵌套 `PiecewiseCaptureProfile`）并打 `01b_paged_cudagraph_captured` 快照；图外按真实 `logits_indices` 执行 `compute_logits` 与采样；仅支持 paged-kv-cache + CUDA，与 batching / attention backend 维度正交 |
| cudagraph mode / cudagraph dispatcher | `CudaGraphMode`（`NONE` / `FULL_DECODE` / `PIECEWISE` / `FULL_AND_PIECEWISE`）、`CudaGraphDispatcher`（`worker/cudagraph_dispatcher.py`）、`ModelInputs.cudagraph_mode` | `CudaGraphMode(str, Enum)` 统一表达引擎配置模式与单步执行路径（`NONE` / `FULL_DECODE` / `PIECEWISE`）；纯 CPU `CudaGraphDispatcher` 持有并校验两类桶表，同源产出统一降序 `capture_plan()` 与运行期 O(1) `dispatch_seq_inputs()`，与 `InputBatch` 缓冲管理解耦 |
| piecewise cuda graph | `PiecewiseCudaGraphWrapper`、`_PiecewiseWorkspace`、`PiecewiseCaptureProfile`（`worker/cuda_graph.py`）、`PiecewiseCaptureInputs` / `InputBatch.prepare_dummy_piecewise` | 按 cudagraph token size 分段捕获非 Attention 骨干算子：以 `AttentionBackend.forward(..., out=...)` 为切分点，每桶在共享 graph pool 内录制 `L + 1` 段子图（每段返回 `None` 使图内临时激活即时归还 graph pool），段间经独立静态工作区 `_PiecewiseWorkspace`（7 个零初始化缓冲，位于 graph pool 之外）传递状态，层间仅对真实前缀 `[:num_actual_tokens]` 执行紧凑 Attention（零 Padding Attention 计算、零 null block 写入） |
| cudagraph batch size / cudagraph token size / padded decode | `compute_cudagraph_batch_sizes`、`_compute_cudagraph_token_sizes`、`FullCaptureInputs` / `InputBatch.prepare_dummy_full_decode` | cudagraph batch size = `[1, 2, 4]` + 8 的倍数 + `max_num_reqs`（上限 512）；cudagraph token size = `[1, 2, 4]` + 8 步长（8..64）+ 16 步长（80..256）+ 64 步长（320..512）+ 128 步长（640..1024）+ `max_num_tokens`（上限 1024，共 31 桶）；padded decode = 纯单 Token 步（`q_len == 1`）补齐至最近 cudagraph batch size，伪序列恒为 `(input_id=0, position=0, slot=0, context_len=1)` 只写 null block，block table 取满宽 `max_blocks_per_req`，`logits_indices` 仅保留真实待采样行 |
| speculative decoding / speculative config | `SpeculativeConfig`（`core/types.py`）、`EngineConfig.speculative_config`（`--num-speculative-tokens`）、`RequestState.spec_token_ids`、`ScheduledRequest.scheduled_spec_token_ids` | Greedy Speculative Decoding（Draft-Target 提出—验证—接受协议）：Draft Model 提出至多 `num_speculative_tokens`（γ）个候选 Token，Target Model 在统一 `ragged-batch` 步内一次验证 `1 + k` 个位置（`num_sampled_tokens = 1 + k`），按最长匹配前缀接受并补 Correction / Bonus Token，同步回滚 Target 与 Draft 的 Paged KV Cache；仅支持 `paged-kv-cache` + `continuous-batching` + `ragged-batch`，与 `prefix caching` / `attention backend` / `cuda graph` 正交 |
| rejection sampler | `worker/rejection_sampler.py` 的 `greedy_rejection_sample` / `RejectionSampleOutput` / `PLACEHOLDER_TOKEN_ID` / `longest_matching_prefix` | data plane 设备端贪心验证算子：向量化比对 Target 采样 Token 与 Draft 候选 Token，输出最长匹配前缀长度 `num_accepted_tokens` 及已接受 + Correction / Bonus Token（拒绝位以 `PLACEHOLDER_TOKEN_ID = -1` 占位），零逐 Token 同步 |
| draft model proposer | `DraftModelProposer`（`worker/draft_proposer.py`）、`PagedRunner.drafter`、`KVCacheManager.allocate_slots(..., num_lookahead_tokens=...)` | 驻留 data plane（`worker/`）并由 `PagedRunner` 托管的 Draft 提议执行器：复用独立 `PagedRunner` 与同源共享 `block_table`（由单一 `KVCacheManager` 经 `num_lookahead_tokens` 统一预分配与回滚），在 Target 验证后直接于 Worker 侧完成 1 次追平步 + `K - 1` 次纯 1-Token 续步提议，不感知 `RequestState` / `request_idx`，无需控制面维护第二套 `KVCacheManager` 或 `DraftStepItem` |
| model config | `ModelConfig`（`model/config.py`） | 已解析的静态模型配置（`model` / `arch_config: Qwen3Config` / `revision` / `dtype` / `resolved_dir` 及 `vocab_size` / `torch_dtype` 属性，经 `ModelConfig.from_pretrained` 在边界一次读盘解析，不含权重张量），由 `EngineCore` / `bench` 透传至 `PagedRunner` / `DraftModelProposer` 在 Worker 侧自行加载权重 |
| worker resource pool | `WorkerResourcePool`（`worker/resource_pool.py`） | 驻留 data plane（`worker/`）的不可变/无状态资源共享池：为同设备多个并存常驻 `EngineCore` 零拷贝复用只读模型权重（`acquire_model`）与单一 CUDA `graph_pool_handle`（`get_graph_pool`），各实例仍独占私有 `PagedBlockCache` 保证 prefix cache 与显存测量严格隔离 |
| speculative metrics | `SpeculativeMetrics` / `RequestVerifyEvent`（`engine/metrics.py`）、`ScheduleResult.speculative_metrics` | Speculative Decoding 聚合统计（`num_request_verify_events`、`num_proposed_tokens`、`num_accepted_tokens`、`acceptance_rate`、`mean_accepted_tokens_per_round`、`mean_acceptance_length`、`num_accepted_tokens_per_pos`、Draft 前向步数/耗时/KV 池占用及请求级验证事件明细 `request_verify_events`），未启用时为 `None` |
| control plane / data plane / compute plane | 分层图 ③④⑤ | 模块 `import torch` 且持有张量即 data plane；纯 CPU 决策即 control plane；纯张量算子计算即 compute plane |

**命名与反混用红线**

- **禁中文别名**：physical block pool 不写「物理块池 / 块池」，block table 不写「页表」，batch slot 不写「请求槽位 / 执行槽」，cached block 不写「缓存块」；文档与注释用规范名，首次出现可附代码标识符。
- **三个「行/位」语义严禁互混**：`slot_mapping` 的 token 级 slot（写入地址）≠ dense 的 batch slot（请求并发位）≠ 单步前向的 row（临时 batch 行）。
- **调度正交维度严禁互混**：`batching_method`（跨步机制：`none` / `fixed-batching` / `continuous-batching`）≠ `batching_policy`（单步组批：`prefill-first` / `token-budget` / `chunked-prefill` / `ragged-batch`）≠ `queue_policy`（排队序：`fcfs` / `priority` / `srtf`）≠ `preemption_mode`（抢占：`recompute` / `swap`）；`attention_backend`（`eager` / `flash`）只替换 Attention 核心计算，与上述调度维度及 `kv_cache_config` 均正交；`cudagraph_mode`（`none` / `full-decode` / `piecewise` / `full-and-piecewise`）只改变单步骨干的执行方式（整图 / 分段图重放 vs eager），不改变调度决策；`speculative_config`（`draft-model`）仅引入 Draft 提议与 Target 块验证，与 `prefix caching`、`attention_backend` 及 `cudagraph_mode` 均正交。

---

## 三、必跑验证门禁

改动完成后、宣告任务结束前，必须通过以下秒级 CPU 闭环（无需 GPU 或下载权重）：

```bash
ruff check . && ruff format --check .
mini-infra verify smoke && pytest -m "not gpu"
```

改动涉及算子、KV Cache、批处理或调度器逻辑且当前环境具备 GPU 时，追加遵循 `.agents/rules/parity-and-benchmarking.md` 执行 `float32` 数值等价性验证（`pytest -m gpu`）与零性能退化门禁（`mini-infra bench check-regression`）。
