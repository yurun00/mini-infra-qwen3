# mini-infra-qwen3

本项目采用 **特性驱动（Feature-Driven）** 的工程演进路线，以最精简、清晰的 Python 和 PyTorch 原生实现，从零解析现代大模型推理引擎的核心机制与优化演进。

---

## 特性全景 (Features)

### 已实现特性
- **手写 Qwen3-0.6B 模型架构**：基于纯原生 PyTorch 实现完整前向计算，不依赖 Transformers 模型代码，不引入黑盒优化，清晰展示每一层计算逻辑。
- **轻量原生 Tokenizer**：纯 Python + regex 实现的 Byte-level BPE Tokenizer，直接解析权重目录下的 `tokenizer.json`，内建 non-thinking Chat Template，不依赖 tokenizers / Transformers。
- **KV Cache 显存与计算优化**：以纯张量 `PastKeyValue` 契约与 `PagedBlockCache` 实现增量缓存，Prefill 阶段建立缓存，自回归 Decode 每步只计算增量 Token，消除历史重复前向计算；支持精确显存占用统计与逐步延迟分位数（P50/P95）分析。
- **单请求与固定批处理（Fixed Batching）自回归推理**：支持 greedy decoding 逐 Token 生成与左填充（Left Padding）对齐，支持 `--compare-feature ARG VALUE1 VALUE2` 对比任意一个 EngineConfig 参数（如 `caching-method`、`batching-method`、`batching-policy`、`token-budget`）的两个取值并自动计算加速比。
- **严格精度对照**：内建与 Hugging Face 参考实现的逐 Token 对齐程序，以及手写模型开启/关闭 KV Cache 的逐步 Logits 对齐工具。
- **轻量 CPU 快速自检**：使用随机生成的小尺寸配置模型，无需下载真实模型权重即可在数秒内验证因果掩码与网络计算。
- **Continuous Batching 调度与并发调度基准**：实现原生 `DenseSlotCache` batch slot 管理与迭代级动态组批调度，短请求即时退出、新到达请求即时抢占 free batch slot，消除队头阻塞；内建 `mini-infra bench scheduler` 受控评测套件，覆盖混合预算加速、到达抖动、首字延迟与 Prefill 打断分析。
- **Paged KV Cache（PagedAttention 内存管理）**：基于 `PagedBlockCache`（physical block pool）与 `KVCacheManager`（请求级 block table）的非连续显存分页分配，按需按块申请与即时归还，彻底消除最长序列预留造成的内部碎片与左侧扩容拷贝开销。
- **Token-Budget 迭代级组批调度**：在 `IterationScheduler` 中支持 `token-budget` 单步组批策略（batching policy），按 padded prompt tokens 预算控制单次 Prefill 规模并启用 decode protection，抑制突发到达请求对在途 Decode 尾延迟（ITL）的阻塞。
- **Chunked Prefill 迭代级组批调度**：`chunked-prefill` 组批策略把长 Prompt 按 token budget 硬预算切成 chunk 跨步推进（仅 `paged-kv-cache` + `continuous-batching`），历史 K/V 经 block table 从 physical block pool 读回，新增 `num_prefill_chunks` / `max_prefill_step_tokens` / `max_prefill_step_ms` 指标，消除 oversize prefill 对在途 Decode 的整段阻塞。
- **Prefix Caching（自动前缀缓存）**：`--prefix-caching enabled`（仅 `paged-kv-cache`）把写满的 physical block 按链式 block hash 登记为 cached block，新请求复用最长公共前缀的 K/V 并跳过其 Prefill；引用计数共享、惰性 LRU 淘汰（不额外占用显存），Decode 写满的块同样可被多轮对话命中。
- **FlashAttention（Triton 手写前向 Kernel）**：`--attention-backend flash` 以可替换的 attention backend 接入，分块读取 K/V、Online Softmax 累加，不物化完整 Score / Probability；原生 GQA、任意 stride K/V、因果 Tile 跳过，覆盖 Prefill / Chunked Prefill / Decode 与 Dense / Paged 全部路径，`eager` baseline 数值路径保持不变，详见 [FlashAttention](docs/architecture/flash-attention.md)。
- **Paged Varlen Attention & Split-KV FlashDecoding**：Paged 主干（`EngineCore` + `PagedRunner` + `Qwen3Model.forward`）将 Prefill、Chunked Prefill 与 Decode 统一收敛为紧凑无 Padding 一维变长 Token 流（`[num_tokens]`），层内按 `slot_mapping` 就地写池并仅对 `logits_indices` 计算 `lm_head`；`FlashAttentionBackend` 直接按 `query_start_loc` + `block_tables` 流式寻址 physical block pool（零 gather 拷贝），并在小并发长上下文 Decode 下启用 GQA 头折叠 + 自适应 Split-KV 二阶段 LSE 归约。
- **Ragged Batch（统一 Token-Budget 混批调度）**：`--batching-policy ragged-batch`（仅 `paged-kv-cache` + `continuous-batching`）解除 P/D 相位互斥，单步以真实 Token 总数为硬预算（零 Padding 计费），先保障全部在途 Decode 零停顿推进，再将剩余预算按 FCFS 贪心切分并混批在途与新入场 Prefill chunk（`SchedulePhase.MIXED`），与 `prefix-caching` 和 `flash` attention backend 完全正交组合。
- **CUDA Graph（整步 Decode 图捕获）**：`--cudagraph-mode full-decode`（仅 `paged-kv-cache`，需 CUDA）在引擎初始化时按 cudagraph batch size（`[1, 2, 4]` + 8 的倍数 + 并发上限）降序、共享 graph pool 录制不含 `lm_head` 的整步 Decode 骨干前向，运行期纯单 Token 步在 `InputBatch` 内补齐伪序列（只写 null block）后重放，图外按 `logits_indices` 计算 `lm_head` 与采样，`eager` / `flash` backend 均可录制，详见 [CUDA Graph](docs/architecture/cuda-graph.md)。
- **Recompute Preemption（抢占驱逐与重算恢复）**：统一 `RequestState.all_token_ids` 与 `SchedulerOutput.scheduled_items` 调度契约；在 `physical block pool` 耗尽时按尾序驱逐在途请求（优先驱逐在途 Prefill/重算，其次驱逐 Decode 尾部），释放 `physical block` 与 `batch slot` 并以 `PREEMPTED` 状态插回 `WaitingQueue` 队首优先重算恢复，无缝协同 `prefix caching`、`ragged-batch` 与 `cuda graph`，并全链路统计 `num_preemptions` 与 `num_recomputed_tokens`。
- **Piecewise & Full-and-Piecewise CUDA Graph（分段图捕获）**：`--cudagraph-mode {none,full-decode,piecewise,full-and-piecewise}`（`EngineConfig.cudagraph_mode: CudaGraphMode` + 纯 CPU `CudaGraphDispatcher`）以 `AttentionBackend` 为切分点，按 cudagraph token size（上限 1024，共 31 桶）为每桶录制 `L + 1` 段非 Attention 骨干图，段间经独立静态工作区 `_PiecewiseWorkspace` 传递状态、层间仅对真实前缀 `[:num_actual_tokens]` 执行紧凑 Attention（零 Padding Attention 计算、零 null block 写入）；`full-and-piecewise` 在共享同一 graph pool 下对纯单 Token 步走 Full Decode 整图、对 Prefill / Chunked Prefill / `MIXED` 步走分段图（超上限自动回落 eager），全链路新增 `mean_mixed_step_ms` 与 `mean_mixed_host_submit_ms` 指标。
- **Greedy Speculative Decoding（贪心推测解码）**：`--num-speculative-tokens K --draft-model <MODEL>`（仅 `paged-kv-cache` + `continuous-batching` + `ragged-batch`）以纯 CPU 控制面统一编排 `DraftModelProposer` 与 `RejectionSampler`（经 `Worker` 封装 Target `ModelRunner` 与草稿提议器，并由 `WorkerResourcePool` 在同目录同精度下零拷贝复用权重），单步完成 K 步 Draft 提议 → Target `1 + K` 联合验证 → 贪心逐位核对、接受与 KV block 回滚；全链路新增请求级 `decode_tpot_ms` 与泛型 `SpeculativeMetrics`（`acceptance_rate` / `mean_acceptance_length` / 逐位接受率 / `draft_model_ms`），配套单步开销微基准（`scripts/benchmark/speculative_step_cost.py`）、自然语言工作负载（`TextPrompts`）、`target-only-vs-speculative-draft-lengths` 对照套件及 v1 自然语言 Release 基准（`Qwen/Qwen3-4B` + Draft `Qwen/Qwen3-0.6B`）。

### 规划中特性 (Roadmap)
- [x] **Continuous Batching 调度**：支持多请求动态并发与动态组批（DenseSlotCache + `mini-infra bench scheduler`）
- [x] **Paged KV Cache（PagedAttention 内存管理）**：physical block pool + block table 的非连续显存分页分配与碎片消除
- [x] **Token-Budget 迭代级组批调度**：按 token budget 限制单次 Prefill 规模并启用 decode protection，平抑 Decode 尾延迟
- [x] **Chunked Prefill 迭代级组批调度**：按 token budget 硬预算将长 Prompt 切块跨步推进，消除 oversize prefill 对在途 Decode 的整段阻塞
- [x] **Prefix Caching**：block hash 链匹配公共前缀，cached block 引用计数共享与惰性 LRU 淘汰
- [x] **FlashAttention 算子融合**：Triton 手写 FlashAttention 前向 Kernel，消除 Score / Probability 物化的显存与访存瓶颈
- [x] **FlashAttention-Varlen**：针对可变长度输入的 Paged Varlen FlashAttention 与 Split-KV FlashDecoding
- [x] **Ragged Batch（P+D 统一混批调度）**：统一 Token-Budget 范式，零 Padding 计费与 Decode-first 混批 Prefill chunk
- [x] **CUDA Graph**：按 cudagraph batch size 录制整步 Decode 前向（含 Attention），padded decode 重放消除主机侧 Kernel Launch 墙
- [x] **Recompute Preemption**：统一控制面 Token 切片契约，显存受限时尾部驱逐并在 `WaitingQueue` 队首重算恢复（协同 `prefix caching` 与 `cuda graph`）
- [x] **Piecewise CUDA Graph**：以 `AttentionBackend` 为切分点按 cudagraph token size 分段捕获非 Attention 骨干图，`full-and-piecewise` 共享 graph pool 覆盖 Decode / Prefill / `MIXED` 全场景
- [x] **Greedy Speculative Decoding**：小模型多步草稿提议 + Target 单步块验证与贪心回滚，配套单步开销微基准与自然语言 Draft Length 扫描套件
- [ ] **多进程引擎与 ZeroMQ IPC（Multiprocess EngineCore）**：将前端（Tokenizer / API）、独立 `EngineCore` 调度进程与 GPU `Worker`（含后台 KV I/O 线程）拆分至独立进程，通过 ZeroMQ IPC 序列化传输 `BlockTableUpdate`、`KVConnectorMetadata` / `KVConnectorOutput` 等线协议，消除 Python GIL 争抢
- [ ] **Tensor Parallelism (TP)**：张量并行分布式推理

---

## 目录结构

```text
mini-infra-qwen3/
├── src/
│   └── mini_infra/
│       ├── __init__.py                # 统一导出核心 API：generate, GenerationResult, EngineConfig, load_model 等
│       ├── device.py                  # 通用硬件设备同步与显存统计工具
│       ├── utils.py                   # 通用基础数学与统计工具（percentile 分位数计算等）
│       ├── model/                     # 统一模型算子面（Pure Tensor-In, Tensor-Out）
│       │   ├── attention/             # 现代主干 attention backend 与 metadata builder
│       │   │   ├── backend.py         # AttentionBackend 及 AttentionMetadataBuilder 抽象
│       │   │   ├── selector.py        # get_attn_backend 选择器
│       │   │   ├── eager.py           # EagerAttentionBackend：消费扁平 varlen Query 与 physical block pool 的参考实现
│       │   │   └── flash.py           # FlashAttentionBackend：Triton Paged Varlen & Split-KV Decode Kernel
│       │   ├── config.py              # Qwen3Config 模型配置
│       │   ├── layers.py              # RMSNorm, RotaryEmbedding, Qwen3MLP 通用算子基础件
│       │   ├── loader.py              # 模型目录解析与 safetensors 权重加载（resolve_model_directory, load_model）
│       │   ├── qwen3.py               # 现代主干扁平变长 Qwen3Attention, Qwen3Model, Qwen3ForCausalLM
│       │   └── legacy/                # 历史对照模型子包（DenseAttentionBackend / DenseEager / DenseFlash / DenseQwen3ForCausalLM）
│       ├── worker/                    # GPU data plane：专职执行器与物理 KV Cache 池（纯物理索引与张量）
│       │   ├── worker.py              # Worker：统一托管 Target ModelRunner 与可选 DraftModelProposer
│       │   ├── model_runner.py        # ModelRunner：分页 KV 专职执行器（持有 InputBatch 与 physical block pool，消费增量 diff 执行）
│       │   ├── draft_proposer.py      # DraftModelProposer：Speculative Decoding 草稿模型 K 步提议执行器
│       │   ├── rejection_sampler.py   # RejectionSampler：贪心逐位核对、接受长度统计与奖励 Token 采样
│       │   ├── resource_pool.py       # WorkerResourcePool：只读权重与 CUDA graph pool 进程内共享缓存
│       │   ├── sampler.py             # greedy_sample 设备端贪心采样算子
│       │   ├── input_batch.py         # InputBatch：持久化 CPU pinned + 固定基址 GPU 静态缓冲、增量块表同步与 padded decode / piecewise 静态输入
│       │   ├── cudagraph_dispatcher.py # CudaGraphMode / CudaGraphDispatcher：纯 CPU 分桶表、降序录制计划与运行期 O(1) 路径分派
│       │   ├── cuda_graph.py          # CudaGraphWrapper / PiecewiseCudaGraphWrapper：Full Decode 整图与 Piecewise 分段图录制 / 重放
│       │   ├── paged_block_cache.py   # PagedBlockCache 逐层 physical block pool
│       │   └── legacy/                # 已被 Paged 主干取代的历史对照实现（BaseModelRunner / LockstepRunner / SlotRunner / DenseSlotCache）
│       ├── inputs/                    # 输入协议共享层（PromptInput：纯 Python，无 torch，不含 tokenize）
│       ├── core/                      # 调度与请求核心 control plane（纯 CPU 逻辑，无 GPU/模型依赖）
│       │   ├── block_manager.py       # FreeKVCacheBlockQueue（free block queue）、KVCacheManager（请求级 block table）与 PagedCacheConfig
│       │   ├── request.py             # Request, RequestState (append_token), RequestStatus 请求生命周期模型
│       │   ├── scheduler.py           # 三级队列（ArrivalQueue -> WaitingQueue -> RunningQueue）、BaseIterationScheduler 与主干 IterationScheduler（ragged-batch）
│       │   ├── types.py               # KVCacheConfig, SchedulerConfig, BatchingMethod, SequenceOutput, RequestMetrics 基础 control plane 类型
│       │   └── legacy/                # 历史对照控制面子包（NullKVCacheManager / PhaseExclusiveIterationScheduler）
│       ├── entrypoints/               # 用户级推理入口域
│       │   ├── offline.py             # 离线文本生成薄入口（Offline Entrypoint）：generate
│       │   └── types.py               # GenerationOptions 专用配置结构体
│       ├── engine/                    # 推理与调度执行引擎域
│       │   ├── tokenizer.py           # 纯原生 Python Qwen3Tokenizer
│       │   ├── engine_core.py         # 现代主干引擎核心（EngineCore：串联 IterationScheduler 与 Worker）
│       │   ├── dispatch.py            # 引擎薄路由入口（run_scheduler：分派主干 EngineCore 或 legacy Dense）
│       │   ├── config.py              # EngineConfig（含 SchedulerConfig）与 BatchingMethod 引擎配置定义
│       │   ├── preprocessing.py       # Prompt 规约、左填充（Left Padding）与 Batch 张量初始化
│       │   ├── results.py             # GenerationResult, ScheduleResult 引擎层结果容器与对齐
│       │   ├── metrics.py             # MemoryProfile, BatchScheduleInfo, ScheduleMetrics, GenerationTrace, ScheduleEvent 指标与统计画像
│       │   └── legacy/                # 已被取代的历史对照执行路径（lockstep_loop / dense_scheduler_loop / LockstepResult）
│       ├── profiling/                 # 算子耗时剖析域
│       │   ├── config.py              # ProfilerConfig：声明式 Profiler 配置（trace_dir / delay_steps / max_steps / scope hooks）
│       │   ├── profiler.py            # BaseProfiler / NullProfiler / TorchProfiler / create_profiler / profile_scope
│       │   ├── hooks.py               # MODULE_SCOPES 与可扩展的 install_scope_hooks 钩子
│       │   ├── snapshot.py            # MemorySnapshotTracker 分阶段 CUDA 显存快照追踪器
│       │   ├── analyzer.py            # 耗时归因、Launch 事件解析与跨 run 聚合
│       │   └── types.py               # OpLatencyBreakdown, KernelInfo, LaunchProfile, CudaRuntimeEvent, CpuEvent
│       ├── cli/                       # 统一命令行门面层（mini-infra 统一主入口）
│       │   ├── main.py                # 根命令 mini-infra 注册与分发
│       │   └── commands/              # run / bench / verify 分级子命令实现
│       │       ├── run.py             # mini-infra run：单请求/批处理推理与对照
│       │       ├── verify/            # mini-infra verify (smoke / transformers / cache / batch-lockstep / batch-scheduler / schedulers-token-budget / chunked-prefill / prefix-caching / paged-cache-logits / paged-cache-scheduler / flash-attention)
│       │       └── bench/             # mini-infra bench (lockstep / scheduler / suites / sweep / plot / check-regression / release)
│       ├── verification/              # 正确性验证与数值等价性核心库
│       │   ├── smoke.py               # 快速自检算法实现（CPU）
│       │   ├── numerics.py            # Logits 有限性、最大误差与动态容差对齐判定基础函数
│       │   └── parity/                # 精度与等价性对齐核心库
│       │       ├── _common.py         # 各比对模块共享的 CUDA 引导、环境元数据、logits 比对与 JSON 输出工具
│       │       ├── compare_cache.py   # KV Cache 前后逐步 Logits 对齐
│       │       ├── compare_paged_cache_logits.py # Dense 与 Paged KV Cache 逐 Token Logits 对齐
│       │       ├── compare_paged_cache_scheduler.py # Scheduler 调度环境下 Dense 与 Paged 输出一致性
│       │       ├── compare_transformers.py # 与 Transformers 对齐
│       │       ├── compare_batch_lockstep.py # Lockstep 齐步批处理不同变种的请求隔离与数值对齐
│       │       ├── compare_batch_scheduler.py # Scheduler 批处理（Fixed/Continuous）动态请求归属与输出一致性对齐
│       │       ├── compare_schedulers_token_budget.py # prefill-first 与 token-budget 迭代级调度策略输出与轨迹对齐
│       │       ├── compare_chunked_prefill.py         # token-budget 与 chunked-prefill 输出、首 Token Logits 与轨迹对齐
│       │       ├── compare_prefix_caching.py          # prefix caching 关闭与开启的输出、首 Token Logits 与块引用不变量对齐
│       │       ├── compare_flash_attention.py         # eager 与 flash attention backend 的 Kernel 级误差与模型级输出对齐
│       │       ├── compare_ragged_batch.py            # ragged-batch P+D 混批与基线输出及轨迹对齐
│       │       ├── compare_cuda_graph.py              # Full Decode / Piecewise / Full-and-Piecewise CUDA Graph 与 eager 对齐
│       │       └── compare_speculative_decoding.py    # Greedy Speculative Decoding 与 Target-only 逐 Token 等价性对齐
│       └── bench/                     # 性能基准测试与分析核心库
│           ├── paths.py               # 基准测试与报告标准目录常量
│           ├── env.py                 # 硬件 GPU、宿主机与 Git 环境元数据采集
│           ├── stats.py               # DistributionStats 多轮测量统计分布模型
│           ├── efficiency.py          # HardwarePeakSpecs, ModelCostProfile, EfficiencyMetrics (MBU/MFU)
│           ├── correctness.py         # Golden 输出 Token 正确性门禁检查
│           ├── context.py             # BenchmarkExecutionContext 评测执行现场上下文
│           ├── format.py              # 长度分布与公共终端文本格式化工具
│           ├── cases.py               # CaseKey / CaseDimension / WorkloadProfile / BenchmarkCase
│           ├── comparison.py          # Comparison / ComparisonResult 相对基准对比计算
│           ├── suite.py               # BenchmarkSuite 评测套件统一不可变容器实体
│           ├── sweep.py               # bench sweep 汇总层：顺序运行多个 suite 并汇总产物与对比
│           ├── check_regression.py    # 性能回归质量门禁核心逻辑
│           ├── synthetic.py           # 合成 Prompt 序列载荷生成工具
│           ├── result/                # 评测结果域：统一 Pydantic v2 Schema（schema.py）与结果构建读写（io.py）
│           ├── spec/                  # 声明式评测规范系统（YAML）：common / suite / release 三域架构
│           │   ├── common/            # 跨 spec 共享的基础模型、随机分布采样与底层 YAML 加载
│           │   ├── suite/             # Suite 声明式配置、检查守卫、笛卡尔积展开与套件加载发现
│           │   └── release/           # Release 标准负载（small/medium/large）：YAML 声明与展开为 ResolvedWorkloadSpec
│           ├── lockstep/              # 齐步（Lockstep：所有请求同时开始，无调度器）基准测试
│           │   ├── results.py         # LockstepCaseResult 领域模型与多轮聚合
│           │   ├── format.py          # 终端表格格式化与摘要输出
│           │   ├── run_case.py        # run_case_once / run_case 单用例基准测试执行引擎
│           │   └── run_suite.py       # 预设测试套件执行引擎
│           ├── scheduler/             # 队列调度器（Scheduler：Fixed vs Continuous Batching）基准测试
│           │   ├── results.py         # SchedulerCaseResult 等领域模型与多轮聚合
│           │   ├── format.py          # 终端表格格式化与摘要输出
│           │   ├── plan.py            # 特征多维展开与基于 Feature 的 Interleave 执行计划生成器
│           │   ├── run_case.py        # run_case_once / run_case 单用例评测执行引擎
│           │   └── run_suite.py       # Scheduler 套件计划执行引擎
│           └── plotting/              # 绘图与报告工具包
│               ├── tidy.py            # Pandas 宽表/长表转换与跨边界声明式绘图配置
│               ├── report.py          # 跨版本演进 Markdown 汇总表与瓶颈诊断报告生成
│               ├── release_summary.py # 版本自包含 SUMMARY.md 汇总渲染（聚合 evolution / profiling / serving）
│               ├── history.py         # 读取 results/release/*/evolution/ 生成跨版本演进图与深度剖析图
│               ├── compare.py         # 对比独立单用例 JSON 结果绘制多维对比图
│               └── serving/           # Serving 扫描可视化子包（concurrency / qps / compare-concurrency / compare-qps）
├── tests/
│   ├── unit/                          # CPU 单元测试（pytest）
│   └── gpu/
│       └── parity/                    # GPU 精度与等价性对齐测试（pytest tests/gpu/parity/）
├── benchmarks/
│   ├── golden/                        # golden_output_tokens.json、reference.json（需提交）
│   ├── specs/                         # 声明式 suite（YAML）：ablation/{lockstep,scheduler}/*.yaml、release/{evolution,serving}/*.yaml 与 {suite,release}.schema.json
│   ├── results/                       # 与 specs/ 镜像的评测产物（ablation/ 与 release/<ver>/）
│   │   ├── ablation/                  # 受控消融对照套件结果（{lockstep,scheduler}/<name>/，.gitignore）
│   │   └── release/                   # 发版级基准沉淀（<ver>/evolution/{lockstep,scheduler}.json 与 <ver>/serving/<suite>.json）
│   └── reports/                       # 与 specs/ 镜像的报告与图表（ablation/ 与 release/<ver>/{SUMMARY.md,evolution,profiling,serving}/）
├── docs/                              # 技术文档中心
│   ├── index.md                       # 文档导航主页
│   ├── architecture/                  # 系统架构原理（KV Cache、Fixed Batching、Continuous Batching、迭代级调度策略、Paged KV Cache、FlashAttention）
│   ├── guides/                        # 实践指南（数值对齐验证、算子 Profiling 与 Trace）
│   └── benchmarks/                    # 性能基准与评测全景指南
├── .github/workflows/
│   ├── cpu-ci.yml                     # CPU 上 ruff + pytest
│   ├── pr-perf-regression.yml         # PR 提测：GPU runner 上的性能回归守门
│   └── release-benchmark.yml          # Tag 发布：GPU runner 上的全量基准与趋势图
├── .pre-commit-config.yaml            # ruff（commit）+ 性能回归（pre-push）
├── pyproject.toml                     # 依赖、入口点、ruff/pytest 配置的唯一来源
├── requirements.txt                   # 基础推理最小依赖
├── requirements-compare.txt           # 对齐评测扩展依赖
├── requirements-lock.txt              # 完整依赖锁文件
├── CONTRIBUTING.md                    # 贡献指南与日常开发工作流（CPU/GPU 测试、质量守门）
├── RELEASE.md                         # 特性发布与 Minor Release 标准流程 (SOP)
├── LICENSE                            # 开源许可证
└── README.md                          # 项目文档与使用指南
```

---

## 验证环境

- **实例规格**：GCP `g2-standard-4`
- **GPU**：NVIDIA L4 24GB
- **CPU**：4 vCPU (Intel Xeon @ 2.20GHz)
- **内存**：16 GiB
- **操作系统**：Ubuntu 22.04 LTS
- **Python**：3.10
- **GPU 驱动**：580.178.04
- **CUDA Runtime**：12.6
- **PyTorch**：2.7.1+cu126
- **Transformers**：4.51.3
- **模型 revision**：`c1899de289a04d12100db370d81485cdf75e47ca` (`Qwen/Qwen3-0.6B`)

---

## 快速上手

### 环境准备与安装

从项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 安装完整锁版本依赖（推荐，用于精确复现）
python -m pip install -r requirements-lock.txt

# 或者只安装基础运行依赖
python -m pip install -r requirements.txt
```

安装项目（命令行入口依赖它）：
```bash
pip install -e .                    # 仅推理
pip install -e ".[compare,bench]"   # 加上 Transformers 对照与绘图
pip install -e ".[dev]"            # 开发：pytest、ruff、pre-commit
```

> **提示**：首次运行会从 Hugging Face 下载固定版本的 `Qwen/Qwen3-0.6B`。如果服务器访问 Hugging Face 受限，可设置镜像端点：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

---

### 快速自检

使用随机生成的小模型在 CPU 上快速验证模型结构与 Causal Mask 计算正确性（无需下载真实权重）：

```bash
mini-infra verify smoke
```

输出 `smoke test passed` 即表示自检通过。完整的 CPU 测试集（含 smoke test）可用 `pytest -m "not gpu"` 运行。

---

### 运行推理与计时

```bash
# 1. 比较 KV Cache 开启与关闭（caching-method: none vs dense-kv-cache）
mini-infra run \
  --compare-feature caching-method none dense-kv-cache \
  --prompts "请用一句话介绍 KV Cache。" \
  --max-new-tokens 32

# 2. 单模式或固定批处理（Fixed Batching）运行多条提示词
mini-infra run \
  --batching-method fixed-batching \
  --prompts "用一句话解释 Prefill。" "用一句话解释 Decode。" \
  --max-new-tokens 32

# 3. 对比两种批处理策略（如串行 none 与固定批处理 fixed-batching）
mini-infra run \
  --compare-feature batching-method none fixed-batching \
  --prompts "用一句话解释 Prefill。" "用一句话解释 Decode。" \
  --max-new-tokens 32

# 4. 对比 Fixed 与 Continuous Batching（逐请求输出预算 + 并发上限）
mini-infra run \
  --compare-feature batching-method fixed-batching continuous-batching \
  --prompts "用一句话解释 Prefill。" "用一句话解释 Decode。" "用一句话解释 KV Cache。" "用一句话解释固定批处理。" \
  --max-new-tokens 8 24 8 24 \
  --max-running-requests 2

# 5. 在 Continuous Batching 下对比 Dense batch slot 与 Paged KV Cache
mini-infra run \
  --batching-method continuous-batching \
  --compare-feature caching-method dense-kv-cache paged-kv-cache \
  --kv-block-size 16 \
  --prompts "用一句话解释 Prefill。" "用一句话解释 Decode。" "用一句话解释 KV Cache。" "用一句话解释固定批处理。" \
  --max-new-tokens 8 24 8 24 \
  --max-running-requests 2

# 6. 在 Continuous Batching 下对比 prefill-first 与 token-budget 迭代级组批策略
mini-infra run \
  --batching-method continuous-batching \
  --compare-feature batching-policy prefill-first token-budget \
  --token-budget 64 \
  --prompts "用一句话解释 Prefill。" "用一句话解释 Decode。" "用一句话解释 KV Cache。" "用一句话解释固定批处理。" \
  --max-new-tokens 8 24 8 24 \
  --max-running-requests 2

# 7. 在 Paged KV Cache 下对比 prefix caching 关闭 / 开启（共享前缀的请求复用 cached block）
mini-infra run \
  --caching-method paged-kv-cache \
  --batching-method continuous-batching \
  --batching-policy chunked-prefill --token-budget 64 \
  --compare-feature prefix-caching disabled enabled \
  --prompts "共同背景：KV Cache 缓存历史 Token 的 K/V，Decode 时无需重算。请用一句话解释 Prefill。" \
            "共同背景：KV Cache 缓存历史 Token 的 K/V，Decode 时无需重算。请用一句话解释 Decode。" \
  --max-new-tokens 16 \
  --max-running-requests 1

# 8. 对比 eager 与 Triton FlashAttention backend（其余 EngineConfig 参数不变）
mini-infra run \
  --caching-method paged-kv-cache \
  --batching-method continuous-batching \
  --batching-policy chunked-prefill --token-budget 64 \
  --compare-feature attention-backend eager flash \
  --max-new-tokens 16

# 9. 对比 Target-only 与 Greedy Speculative Decoding（Target 4B + Draft 0.6B）
mini-infra run \
  --model Qwen/Qwen3-4B --dtype float16 \
  --caching-method paged-kv-cache \
  --batching-method continuous-batching \
  --batching-policy ragged-batch --token-budget 256 \
  --attention-backend flash \
  --draft-model Qwen/Qwen3-0.6B \
  --compare-feature num-speculative-tokens none 4 \
  --prompts "请解释推测解码为什么需要验证候选 token，并给出一个简短例子。" \
  --max-new-tokens 64
```

`--compare-feature ARG VALUE1 VALUE2` 中 ARG 为任一 EngineConfig 参数名（去掉 `--`），两个取值分别与其余参数合成两个 EngineConfig 后对照；若两个取值在当前参数下合成相同配置（如 dense-kv-cache 下对比 `kv-block-size`）会直接报错。`--max-new-tokens` 可传 1 个值（所有请求共用）或与 prompts 数量一致的逐请求预算。只要 `--batching-method` 或 `--compare-feature` 中出现 continuous-batching，所有 fixed/continuous 结果统一由 `run_scheduler` 产出（受 `--max-running-requests` 约束），并额外输出 Makespan、排队/TTFT/ITL 分位数与 Cache 管理耗时占比（同样支持 `--profile` 与 `--tensorboard-dir`）。`--batching-policy token-budget --token-budget N` 以 padded prompt token 数限制单次 Prefill 规模并启用 decode protection（仅支持 continuous-batching，且 `N` 不小于并发上限），`--batching-policy chunked-prefill --token-budget N` 在此基础上把长 Prompt 切成 chunk（硬预算、无 oversize prefill，另需 paged-kv-cache），详见 [迭代级组批与调度策略](docs/architecture/iteration-scheduling.md)。

输出包含生成 Token IDs、生成文本、Prefill 延迟、平均 Decode 延迟、P50/P95 步延迟、Prefill 后已分配显存、峰值显存与最终 KV Cache 数据量；在 `--compare-feature` 模式下自动给出两组生成的逐 Token 一致性校验及加速比分析。

---

## 性能评估与基准演进 (Benchmarks)

本项目采用严格的数据驱动与时间线演进追踪，按 **齐步推理（Lockstep）**、**服务化队列调度（scheduler）** 与 **在线服务压力扫描（Serving Pareto & SLO）** 三层体系建立声明式标准工作负载（[`benchmarks/specs/release/{evolution,serving}/`](./benchmarks/specs/release/)）并维护版本自包含报告：

### 1. 服务化队列调度基准演进 (scheduler benchmarks: Fixed vs Continuous Batching)
完整的调度器多版本评测数据表、加速比对比、Serving 摘要与**白盒执行剖析图**（时间归因、7 段显存拆解、全宽 Step Trace 与 Feature Diagnostics）详见 [v0.15.0 Release SUMMARY.md](./benchmarks/reports/release/v0.15.0/SUMMARY.md)（Target-only 全栈对照见 [v0.14.0 Release SUMMARY.md](./benchmarks/reports/release/v0.14.0/SUMMARY.md)）。

![Scheduler Evolution & Scaling](./benchmarks/reports/release/v0.15.0/evolution/scheduler/evolution_and_scaling.png)

### 2. 在线服务压力扫描与跨版本对比 (Serving Pareto & SLO Goodput)
基于受控自然语言语料与统一请求级 SLO（TTFT ≤ 1000 ms、TPOT ≤ 50 ms/tok），在 NVIDIA L4 上分别执行并发扫描（`mrr=1..32`）与泊松 QPS 压力扫描，完整明细见：
- 单版本报告：`v0.15.0` [Concurrency Scaling & Pareto](./benchmarks/reports/release/v0.15.0/serving/concurrency-pareto-serving/REPORT.md) · [Online Serving Load Sweep & SLO](./benchmarks/reports/release/v0.15.0/serving/arrival-rate-slo-sweep/REPORT.md) | `v0.14.0` [Concurrency Scaling & Pareto](./benchmarks/reports/release/v0.14.0/serving/concurrency-pareto-serving/REPORT.md) · [Online Serving Load Sweep & SLO](./benchmarks/reports/release/v0.14.0/serving/arrival-rate-slo-sweep/REPORT.md)
- 跨版本对比（`v0.14.0` Target-only vs `v0.15.0` Speculative Decoding）：[Concurrency Pareto Comparison](./benchmarks/reports/release/comparisons/concurrency-pareto-serving_v0.14.0_vs_v0.15.0/REPORT.md) · [Online Serving Load Sweep & SLO Comparison](./benchmarks/reports/release/comparisons/arrival-rate-slo-sweep_v0.14.0_vs_v0.15.0/REPORT.md)

![Serving Concurrency Pareto Comparison](./benchmarks/reports/release/comparisons/concurrency-pareto-serving_v0.14.0_vs_v0.15.0/pareto_comparison.png)

![Serving QPS & SLO Comparison](./benchmarks/reports/release/comparisons/arrival-rate-slo-sweep_v0.14.0_vs_v0.15.0/qps_slo_comparison.png)

### 3. 齐步推理基准演进 (Lockstep Benchmarks: Baseline $\rightarrow$ KV Cache $\rightarrow$ Fixed Batching)
完整的齐步推理多版本评测数据表与**白盒算子剖析图**详见 [v0.3.0 Lockstep SUMMARY.md](./benchmarks/reports/release/v0.3.0/SUMMARY.md)。

![Lockstep Evolution & Scaling](./benchmarks/reports/release/v0.3.0/evolution/lockstep/evolution_and_scaling.png)

---

## 工程规范与工作流指引 (Workflows & Guides)

为了保持项目首页高信噪比，各阶段详细的工程实践与操作指南已整理归档至专属文档：

* 🛠️ **[贡献与日常开发指南 (CONTRIBUTING.md)](CONTRIBUTING.md)**
  * 本地开发环境配置与 Pre-commit 守护安装
  * 代码规范检查（Ruff）与 CPU 快速冒烟自检（`mini-infra verify smoke`、pytest）
  * GPU 端到端精度对齐（[数值对齐与等价性验证指南 (docs/guides/parity-verification.md)](docs/guides/parity-verification.md)）
  * 零性能倒退守护（Zero-Regression Guard：`mini-infra bench check-regression`）与独立全量基准对比测量
* 📊 **[基准测试与性能评测指南 (docs/benchmarks/overview.md)](docs/benchmarks/overview.md)**
  * Lockstep 齐步基准（单用例与批处理吞吐/Padding/batch slot 扩展套件）
  * scheduler 调度器基准（Continuous vs Fixed 动态准入与长短请求压测套件）
  * 跨版本演进时间线图（`bench plot history`）、独立对比（`bench plot compare`）与 Serving Pareto/QPS 报告（`bench plot serving`）
* 🔍 **[算子性能剖析与 Trace 指南 (docs/guides/profiling.md)](docs/guides/profiling.md)**
  * 使用 `mini-infra bench lockstep case` 采样生成详细性能诊断数据
  * 导出 Chrome / TensorBoard Trace（`*.pt.trace.json`）
  * 使用 **Perfetto Web UI** 秒级加载与 60fps 交互缩放查看 CUDA Stream 与 Kernel 耗时
  * 远程实例 TensorBoard 启动与 IDE / SSH 端口转发
  * 硬件带宽利用率（MBU）与显存碎片诊断思路
* 🚀 **[特性发布流程 SOP (RELEASE.md)](RELEASE.md)**
  * 核心特性发版 5 步走（质量自检 → 版本号升级 → 全量基准固化 → 代码提交 → Git Tag 打标）
  * 数据流约定与特性（Release Feature）命名规范
  * GitHub Actions 自动云端测试与评测产物归档机制

---

## 致谢与参考 (Acknowledgments)

- [SVDX-lab/miniinfra](https://github.com/SVDX-lab/miniinfra/)

