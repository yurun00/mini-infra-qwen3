# 基准测试与性能评测指南 (Benchmarking Guide)

本指南系统汇总了 [`src/mini_infra/bench/`](../../src/mini_infra/bench/) 模块提供的全部基准测试、套件压测、图表绘制与性能回归守门指令，供日常性能调优与版本发版参考。

---

## 一、Benchmark 命令全景速查

| 一级分类 | 子命令 | 核心执行函数 / 模块 | 核心用途 | 默认输出路径 |
| :--- | :--- | :--- | :--- | :--- |
| **Lockstep 齐步** | `mini-infra bench lockstep case` | `lockstep/run_case.py` | 运行单用例无调度器推理（单请求 Baseline/KV Cache 或固定批处理） | `benchmarks/case/` 或 `--output` |
| **scheduler 调度器** | `mini-infra bench scheduler case` | `scheduler/run_case.py` | 运行单用例动态调度服务化推理（Fixed vs Continuous、Dense vs Paged，支持并发与错峰到达） | `benchmarks/case/` 或 `--output` |
| **Suite 检视** | `mini-infra bench suites list \| show \| schema` | `spec/` | 浏览内置 suite、查看合并后的 YAML 与展开用例、导出 JSON Schema（无需 GPU） | 标准输出 |
| **Suite 运行 / 扫描** | `mini-infra bench sweep` | `sweep.py` | 运行单个或批量 suite（`--suite A [B...]` / `--spec P...` / `--all`），共享模型加载与正确性检查，支持 `--set` 覆盖并汇总产物与对比；单 suite 支持 `--output` | 按 `specs/` 镜像至 `results/{ablation,release}/` 或 `--output` |
| **Release 固化** | `mini-infra bench release` | `cli/commands/bench/release.py` | 按标准多规模负载与 Serving 套件一键生成版本基准、报告与回归基线（透传覆写完整 `EngineConfig`） | `benchmarks/results/release/<tag>/` 与 `benchmarks/reports/release/` |
| **Plot 绘图** | `mini-infra bench plot history` | `plotting/history.py` | 读取 `results/release/*/evolution/` 发版数据，生成截至目标版本的演进图、单版本深度 Profiling 图与聚合 `SUMMARY.md` | `benchmarks/reports/release/<tag>/` |
| | `mini-infra bench plot compare` | `plotting/compare.py` | 对比任意两个独立 JSON 实验结果，绘制柱状对比图与 Markdown 差异表 | `./benchmark_comparison.png` |
| | `mini-infra bench plot serving` | `plotting/serving/` | 按 `concurrency` / `qps` / `compare-concurrency` / `compare-qps` 从 `results/release/<ver>/serving/` 或显式路径绘制报告与 `REPORT.md` | 自动镜像至 `benchmarks/reports/` 或 `-o` |
| **Regression 守门** | `mini-infra bench check-regression` | `check_regression.py` | 1 分钟轻量级冒烟比对，拦截 TTFT/TPOT 劣化超过 5% 的代码变更 | `benchmarks/candidate.local.json` |

---

## 二、评测系统架构与四阶段生命周期 (Bench System Architecture)

评测系统采用分层解耦架构，数据流严格遵循「规格声明 $\to$ 评测执行 $\to$ 实测结果 $\to$ 落盘契约」单向流动：

```mermaid
flowchart TD
    subgraph S1["阶段一：规格声明 (Specification Plane) [*Spec]"]
        SS["SuiteSpec (YAML 根声明)"] --> CS["CaseSpec (单用例规格)"]
        WS["WorkloadSpec (分布语法规则)"] --> RWS["ResolvedWorkloadSpec (数值流量画像)"]
        CS -.-> RWS
        CompSpec["ComparisonSpec (对比配置)"]
    end

    subgraph S2["阶段二：评测执行 (Execution Plane) [*Suite, *Case, *Plan, Comparison]"]
        BS["BenchmarkSuite (套件运行时容器)"] --> SC["BenchmarkCase (统一用例实体)"]
        CompSpec -->|build| Comp["Comparison (运行时对比配置)"]
        RWS -->|to_profile| WP["WorkloadProfile (数值画像)"]
        WP -.-> SC
        PR["PlannedRun (执行排期步)"] -.-> SC
    end

    subgraph S3["阶段三：实测结果 (Measurement Plane) [*Result]"]
        SC -->|run_case_once / run_case| CR["SchedulerCaseResult / LockstepCaseResult"]
        CR --- CK["统一持有 key: CaseKey + DistributionStats (无兼容代理)"]
        CR & Comp -->|compute_comparisons| MC["ComparisonResult (指标对比结果)"]
    end

    subgraph S4["阶段四：落盘契约 (Persistence Plane) [*Record]"]
        CR -->|build_benchmark_record| BR["*CaseRecord / *BenchmarkRecord"]
    end

    S1 -->|加载与解析| S2
    S2 -->|执行与采样| S3
    S3 -->|序列化归档| S4
```

### 核心设计原则与架构不变量

1. **规格与执行严格解耦（Specification vs Execution）**
   - **规格声明层（Specification Plane）**：全部以 `*Spec` 命名（如 `SuiteSpec`、`CaseSpec`、`WorkloadSpec`、`ResolvedWorkloadSpec`、`ComparisonSpec`）。纯粹负责 YAML 反序列化、分布展开与参数合法性校验，零 Token 序列依赖，不触碰执行逻辑。
   - **评测执行层（Execution Plane）**：套件由统一容器 `BenchmarkSuite` 承载；通过 `ComparisonSpec.build()` 构建运行时对比对象 `Comparison`；用例实体统一为 `BenchmarkCase`，对齐持有 `key: CaseKey` 与轻量数值画像 `workload_profile: WorkloadProfile`；套件用例属性 `suite.cases` 彻底与词表大小和设备解耦，具体 Token 序列仅在底层执行函数中按需局部材质化（Materialize on Demand）。
2. **流量画像单一真相源（SSOT）**
   - 彻底废除重复冗余的 `Workload` 类，全仓统一以 `ResolvedWorkloadSpec` 展开为 `WorkloadProfile` 作为唯一权威数值流量画像。
   - 显式字段 `num_total_requests: int` 与请求级列表（`prompt_lens`、`output_budgets`、`arrival_ms`）严格校验守恒；运行时仅在 `run_case` 执行入口按需材质化为局部 `Request`，彻底杜绝纯数字画像与具体 Token 载荷的混淆与内存常驻。
3. **两套引擎绝对结构对称（Two-Engine Symmetry）**
   - `Lockstep` 与 `Scheduler` 在套件抽象（`BenchmarkSuite`）、用例实体（`BenchmarkCase`）、数值画像（`WorkloadProfile`）、执行分层（原子 `run_case_once` 与统计多轮 `run_case`）、以及结果身份凭证（`key: CaseKey`）上保持 100% 对齐。
   - 杜绝向后兼容包袱（严格遵循 YAGNI）：不保留兼容代理属性，所有调用点直接访问规范路径 `res.key.engine_config`。

### 核心类型与生命周期映射表

| 生命周期阶段 | 核心类型 / 函数 | 命名规范 | 职责边界 |
| :--- | :--- | :--- | :--- |
| **阶段一：规格声明** | `SuiteSpec` / `CaseSpec` / `ResolvedWorkloadSpec` / `ComparisonSpec` | `*Spec` | YAML 声明解析、场景展开与参数校验，无状态与纯数值元数据 |
| **阶段二：评测执行** | `BenchmarkSuite` / `BenchmarkCase` / `Comparison` / `WorkloadProfile.to_payload` | `*Suite`, `*Case`, `Comparison`, `to_payload` | 运行时套件容器、轻量用例定义、对比策略、单步执行排期与按需局部载荷装配 |
| **阶段三：实测结果** | `run_case_once` / `run_case` / `SchedulerCaseResult` / `LockstepCaseResult` / `ComparisonResult` | `run_case*`, `*Result` | 单次/多轮测量采样、时钟打点、指标聚合与统计中位数比对 |
| **阶段四：落盘契约** | `LockstepBenchmarkRecord` / `SchedulerBenchmarkRecord` / `save_benchmark_record` | `*Record` | Pydantic v2 Schema 校验、JSON 序列化与历史基准归档 |

---

## 三、Lockstep 齐步基准测试 (`bench lockstep`)

面向**无队列调度器**的推理底座（基于 `generate` / `lockstep_loop`），覆盖单请求与整批同步前向（Fixed Batching）。

### 1. 单用例测试 (`lockstep case`)
用于快速测量某个特定 Prompt 长度、批大小或预算配置下的精确延迟与显存。参数遵循 NumPy 式广播规则。

#### 常用命令样例
```bash
# 1. 基础单请求测试（batch=1, prompt=128, max_new_tokens=64，默认启用 KV Cache）
mini-infra bench lockstep case \
  --tag dev

# 2. 对比无 KV Cache（Baseline）模式
mini-infra bench lockstep case \
  --tag dev \
  --no-kv-cache

# 3. 固定批处理等长压测（batch=4, prompt=128, max_new_tokens=32）
mini-infra bench lockstep case \
  --tag dev \
  --batch-size 4 \
  --prompt-lens 128 \
  --max-new-tokens 32 \
  --batching-method fixed-batching

# 4. 变长输入测试（自动根据 4 个 Prompt 长度推断 batch_size=4）
mini-infra bench lockstep case \
  --tag dev \
  --prompt-lens 16 32 64 128 \
  --max-new-tokens 32 \
  --batching-method fixed-batching

# 5. 开启硬件级 Profiling（采集 MBU、MFU 及 CUDA 算子耗时归因）
mini-infra bench lockstep case \
  --tag profile \
  --profiling-mode dedicated-pass \
  --output tmp/profile.json
```

---

### 2. 预设实验套件 (`bench sweep --engine lockstep`)
通过系统扫描关键超参数，探索硬件与批处理策略的扩展边界。所有 suite 统一经 `mini-infra bench sweep` 执行。

#### 注册套件清单
1. **`serial-vs-fixed-batch-throughput`**：扫描 Batch Size 1, 2, 4, 8, 16，对比单请求串行与固定批处理的吞吐与显存增长曲线。
2. **`uniform-vs-variable-prompt-padding`**：固定 Batch Size 4，对比等长 Prompt 与阶梯变长 Prompt（16, 32, 64, 128），测量 Padding 有效率与 Prefill 算力浪费。
3. **`uniform-vs-variable-budget-slots`**：固定 Batch Size 4，对比等长生成预算与阶梯变长预算（8, 16, 32, 64），测量短请求提前退出导致的 batch slot 闲置浪费。

#### 常用命令样例
```bash
# 预览用例列表（无需 GPU，Dry-Run）
mini-infra bench sweep --engine lockstep \
  --tag dev \
  --suite serial-vs-fixed-batch-throughput \
  --dry-run

# 运行固定批处理吞吐扩展套件（单 suite 可用 --output 指定输出路径）
mini-infra bench sweep --engine lockstep \
  --tag dev \
  --suite serial-vs-fixed-batch-throughput

# 运行变长 Prompt 输入的 Padding 损耗套件
mini-infra bench sweep --engine lockstep \
  --tag dev \
  --suite uniform-vs-variable-prompt-padding

# 运行变长输出预算的 batch slot 利用率套件
mini-infra bench sweep --engine lockstep \
  --tag dev \
  --suite uniform-vs-variable-budget-slots
```

> [!NOTE]
> 套件的 `warmup` / `repeats` 取自 YAML 的 `execution`，命令行 `--warmup` / `--repeats` 仅在显式传入时覆盖。

---

## 四、scheduler 调度器基准测试 (`bench scheduler`)

面向**服务化与队列调度**架构（基于 `run_scheduler`），具备三级队列、动态准入、EOS 退出、`DenseSlotCache`（batch slot 管理）与 `PagedBlockCache`（physical block pool 管理）。

### 1. 单用例服务化测试 (`scheduler case`)
模拟带有并发上限（Concurrency Limit）、请求到达时序与不同 KV Cache 存储方案的服务端负载。

#### 常用命令样例
```bash
# 1. 连续批处理（Continuous Batching）标准单用例（并发上限 4，请求总数 8）
mini-infra bench scheduler case \
  --tag dev \
  --batching-method continuous-batching \
  --max-running-requests 4 \
  --request-count 8 \
  --prompt-length 128 \
  --output-budget 32

# 2. 相同负载下的固定批处理（Fixed Batching）波次对照组
mini-infra bench scheduler case \
  --tag dev \
  --batching-method fixed-batching \
  --max-running-requests 4 \
  --request-count 8 \
  --prompt-length 128 \
  --output-budget 32

# 3. 错峰到达测试（模拟每间隔 20ms 到达一个新请求）
mini-infra bench scheduler case \
  --tag dev \
  --batching-method continuous-batching \
  --arrival-interval-ms 20.0 \
  --max-running-requests 4 \
  --request-count 12

# 4. Paged KV Cache 单用例测试（指定 physical block 大小为 32，physical block pool 自动按负载推导）
mini-infra bench scheduler case \
  --tag dev \
  --caching-method paged-kv-cache \
  --batching-method continuous-batching \
  --block-size 32 \
  --max-running-requests 4 \
  --request-count 8 \
  --prompt-length 128 \
  --output-budget 32
```

---

### 2. 预设调度器套件 (`bench sweep --engine scheduler`)
评估连续批处理在复杂线上工况相对固定批处理的加速比，以及 Paged KV Cache 相对 Dense 路径在显存占用与 KV 访问上的优化收益。所有 suite 统一经 `mini-infra bench sweep` 执行。

#### 注册套件清单

**Fixed vs Continuous 对比套件（默认交替维度 `interleave=(batching_method,)`）**：
1. **`fixed-vs-continuous-variable-output-length`**：长短请求混跑（输出长度极不均衡）。连续批处理在短请求退出后立即释放 batch slot 并接纳新请求，展现最大吞吐优势。
2. **`fixed-vs-continuous-uniform-output-length`**：所有请求输出等长基准，作为无长尾效应时的底线对比。
3. **`fixed-vs-continuous-staggered-arrivals`**：请求按时间阶梯陆续到达，考察连续批处理的即到即调度能力 vs 固定批处理的攒批排队延迟。
4. **`fixed-vs-continuous-prefill-interference`**：运行中 Decode batch slot 受新入场请求 Prefill 插入时的 ITL 抖动与打断开销。

**Dense vs Paged 对比套件（默认交替维度 `interleave=(caching_method, block_size)`）**：
5. **`dense-vs-paged-long-short-stress`**：长短 Prompt 混杂受控压力测试（long=2048），对比 Dense batch slot 与 Paged physical block pool 的峰值显存、KV 读取数与调度延迟。
6. **`dense-vs-paged-length-ratio`**：长短 Prompt 长度比扫描（长 Prompt 取 128 / 512 / 2048 / 3072），评估非均匀 Prompt 长度分布下 Paged KV Cache 的显存与吞吐收益变化趋势。
7. **`dense-vs-paged-block-size`**：Paged 物理块大小扫描（8 / 16 / 32 / 64），对比不同 block size 下的显存开销与调度吞吐，共用同一 Dense 基线。

**prefill-first vs token-budget 对比套件（交替维度 `interleave=(batching_policy, token_budget)`）**：
8. **`prefill-first-vs-token-budget-prefill-burst`**：4 个 128-token 请求持续 Decode，200 ms 突发到达 12 个长短混合 Prompt；扫描 token budget（256 / 512 / 1024 / 2048 / 4096）× Dense / Paged，对比在途请求 Decode 尾延迟（`itl_ms_max` / `itl_ms_p95`）、TTFT P95、吞吐与 padding 效率，并记录 `max_consecutive_prefill_steps` / `num_oversize_prefill_steps` 等迭代调度步数类指标（见 [迭代级组批与调度策略](../architecture/iteration-scheduling.md)）。

**token-budget vs chunked-prefill 受控与负对照套件（交替维度 `interleave=(batching_policy,)`）**：
9. **`token-budget-vs-chunked-prefill-long-prompt`**：2 个 128-token 请求持续 Decode，200 ms 到达 1 个 2048-token 超预算长 Prompt；扫描 token budget（256 / 512 / 1024），对比软预算 `token-budget`（oversize prefill）与硬预算 `chunked-prefill` 对在途 Decode 尾延迟（`itl_ms_max` / `itl_ms_p95`）、TTFT P95、单步最大 Prefill 耗时（`max_prefill_step_ms`）、吞吐与峰值显存的权衡。
10. **`token-budget-vs-chunked-prefill-short-control`**（短 Prompt 负对照）：将 200 ms 到达的请求改为 128-token（不超过 `token_budget=256`），验证无可拆分长 Prompt 时无虚高 ITL max 削减收益。
11. **`token-budget-vs-chunked-prefill-no-decode-control`**（无并行 Decode 负对照）：移除初始在途 Decode 请求，单跑 1 个 2048-token 长 Prompt 并扫描 token budget（256 / 512 / 1024），验证无在途 Decode 保护对象时无长尾 ITL 毛刺削减，单独量化分块粒度对长请求 TTFT、吞吐与峰值显存的影响。

**prefix caching 受控对比套件（交替维度 `interleave=(prefix_caching,)`）**：
12. **`prefix-caching-disabled-vs-enabled-shared-prefix`**：8 个请求共享 2048-token 公共前缀（组级 `shared_prefix: {id: shared, length: 2048}`）+ 64-token 私有后缀，`max_running_requests=1` 按 FCFS 顺序执行（chunked-prefill，`token_budget=512`）；通过具名请求组 `cold`（第 1 条）与 `warm`（第 2~8 条）的 `group_metrics.{cold,warm}.prefill_ms_*` 对比剥离 FCFS 排队的 service TTFT，同时对比实际计算 Prompt Token 数（`num_computed_prompt_tokens`）、Prefill 步数、makespan、吞吐、峰值显存与 physical block 峰值。可用 `--set workload.vars.shared_prefix_len=1024 --set workload.vars.prompt_len=1088` 等覆盖负载参数。

**attention backend 与 Varlen Attention 受控对比套件**：
13. **`eager-vs-flash-chunked-prefill`**（`interleave=(attention_backend,)`）：单请求 2048-token 定长合成 Prompt、16-token 固定输出预算，`paged-kv-cache(block_size=16)` + `chunked-prefill(token_budget=256)`（8 次 Chunked Prefill + 15 次 Decode，prefix caching 关闭）；奇偶轮次交替对比 `eager` 与 `flash` attention backend 下的模型前向总耗时（`e2e_model_ms`）、makespan、service TTFT（`prefill_ms_p50`）、输出吞吐与峰值显存（见 [FlashAttention](../architecture/flash-attention.md)）。可用 `--set workload.vars.prompt_len=4096 --set system.scheduler_spec.batching_policy.token_budget=512` 等覆盖负载与预算参数。
14. **`paged-eager-vs-paged-flash-varlen`**（`interleave=(attention_backend,)`）：共用 `_bases/varlen_attention.yaml` 的三类高区分度场景（`varlen_prefill_skew` / `long_context_decode` / `mixed_continuous_serving`），在相同 Paged KV Cache（`block_size=16`）下交替对比 `paged+eager` 与 `paged+flash`（Varlen Prefill + GQA 头折叠 + Split-KV FlashDecoding）的模型耗时、makespan、Prefill/ITL 延迟、吞吐与峰值显存。
15. **`dense-flash-vs-paged-flash-varlen`**（`interleave=(caching_method, block_size)`）：共用 `_bases/varlen_attention.yaml` 同一三类负载，在相同 `flash` attention backend 下交替对比 `dense+flash` 与 `paged+flash`，量化 Varlen 无 Padding Prefill、按活跃请求真实 `context_lens` 执行 Split-KV Decode、零 `DenseSlotCache` 重排拷贝与显存池削减收益。

**Ragged Batch（P+D 统一混批）受控对比套件（交替维度 `interleave=(batching_policy,)`）**：
16. **`chunked-prefill-vs-ragged-batch`**：在相同 `paged-kv-cache(block_size=16)`、`flash` attention backend、`continuous-batching`、`max_running_requests=8` 与硬预算 `token_budget=256` 下，通过 `pd_co_scheduling`（4 条 256-token 持续 Decode + 错峰插入 4 条 2048-token 长 Prompt）与 `mixed_length_burst`（两波 5×64 短 Prompt + 1×2048/1536 超长 Prompt 突发到达）两类场景，奇偶交替对比 P/D 相位互斥的 `chunked-prefill` 与统一混批的 `ragged-batch` 在 `e2e_model_ms`、`makespan_ms`、`itl_ms_{p95,max}`、`ttft_ms_p95` 与吞吐上的收益。

**CUDA Graph（整步 Decode 图捕获）受控对比套件（交替维度 `interleave=(cuda_graph,)`）**：
17. **`eager-vs-cuda-graph-decode-scaling`**：在相同 `paged-kv-cache(block_size=16)`、`flash` attention backend、`continuous-batching` 与 `max_running_requests=8` 下，跨并发数（`1 / 2 / 4 / 8`，均精确命中 cudagraph batch size）× 上下文长度（`128 / 512 / 2048`，固定输出 33 Token = 1 Prefill + 32 Decode）扫描，奇偶交替对比 eager 与 `cuda-graph` 的 `mean_decode_step_ms`、`mean_decode_host_submit_ms`、`itl_ms_p50`、`prefill_ms_p50`（验证 Prefill 未入图）、`makespan_ms`（呈现 Prefill 稀释效应）、吞吐与峰值显存，并自动记录各档 `cudagraph_capture_profile`（见 [CUDA Graph](../architecture/cuda-graph.md)）。
18. **`eager-vs-cuda-graph-serving`**：面向动态连续批处理与 Ragged Batch 混批的真实服务化场景，同时覆盖 `prefill-first` 与 `ragged-batch(token_budget=256)` 两种组批策略，在 `dynamic_padded_decode`（错峰变长到达、活跃并发穿越非桶批大小以检验 padded decode 与 batch slot 复用）与 `long_prefill_dilution`（在途 Decode 插入长 Prompt，量化 Prefill / MIXED 步保持 eager 的稀释程度）下交替对比 eager 与 `cuda-graph`。

> [!NOTE]
> 与 lockstep 一致：套件的 `warmup` / `repeats` 取自 YAML 的 `execution`，命令行 `--warmup` / `--repeats` 仅在显式传入时覆盖。

#### 常用命令样例
```bash
# 1. 运行长短请求混跑对比套件（推荐：最能体现 Continuous Batching 优势的场景；单 suite 可用 --output 指定输出路径）
mini-infra bench sweep --engine scheduler \
  --tag v0.4.0 \
  --suite fixed-vs-continuous-variable-output-length

# 2. 运行长短 Prompt 受控压力测试套件（Dense vs Paged 对比）
mini-infra bench sweep --engine scheduler \
  --tag v0.5.0 \
  --suite dense-vs-paged-long-short-stress

# 3. 运行 block size 扫描套件
mini-infra bench sweep --engine scheduler \
  --tag v0.5.0 \
  --suite dense-vs-paged-block-size

# 4. 自定义交替轮换维度（可选: workload_id, caching_method, batching_method, max_running_requests, block_size,
#    num_blocks, prefix_caching, batching_policy, token_budget, attention_backend, cuda_graph）
mini-infra bench sweep --engine scheduler \
  --tag v0.5.0 \
  --suite dense-vs-paged-block-size \
  --interleave caching_method block_size

# 5. 预览执行计划（无需 GPU，Dry-Run 模式毫秒级验证调度计划）
mini-infra bench sweep --engine scheduler \
  --tag test \
  --suite dense-vs-paged-block-size \
  --dry-run
```

> [!TIP]
> **热漂移规避（Thermal Drift Mitigation）与声明式对比**：
> `bench sweep --engine scheduler` 内建了基于 `CaseDimension` 的交替执行机制（Run Alternation），在奇偶轮次反转对比维度的执行顺序，并在每次运行间强制调用 `gc.collect()` 与 `torch.cuda.empty_cache()`。套件运行结束后自动计算中位数相对指标（Makespan 加速比、吞吐增益、KV 读取削减、显存削减）并输出列对齐终端摘要。

---

## 五、性能图表绘制与对比分析 (`bench plot`)

### 1. 跨版本演化全景图 (`plot history`)
读取 `benchmarks/results/release/*/evolution/{lockstep,scheduler}.json` 下积累的历史版本数据，截取截至目标版本的演进序列，并在 `benchmarks/reports/release/<target>/` 下生成版本自包含报告与图表。

```bash
# 读取历史发版数据并生成目标版本的自包含汇总报表与演化/剖析图
mini-infra bench plot history

# 产出文件（按 specs/release/ 镜像布局输出）：
# 1. benchmarks/reports/release/<target>/SUMMARY.md (聚合汇总表、诊断、Serving 摘要与全部图片)
# 2. benchmarks/reports/release/<target>/evolution/{lockstep,scheduler}/evolution_and_scaling.png
# 3. benchmarks/reports/release/<target>/profiling/{lockstep,scheduler}/profiling_and_optimization.png
```

---

### 2. 任意两版本独立对比图 (`plot compare`)
日常调优时，直接对比任意两个独立的测试结果 JSON（无需沉淀到正式历史目录）。

```bash
# 对比当前实验结果与 Baseline
mini-infra bench plot compare \
  benchmarks/results/release/v0.1.0/evolution/lockstep.json \
  tmp/profile.json \
  --output-figure tmp/comparison.png \
  --output-markdown tmp/comparison.md \
  --title "KV Cache vs Baseline 性能对比"
```

### 3. Serving 压力扫描报告 (`plot serving`)
按单/多系列与 Concurrency/QPS 显式拆分为 4 条子命令，默认面向 `benchmarks/results/release/<version>/serving/` 读写，并自动将位于 `benchmarks/results/` 下的任意 JSON 镜像输出至对应 `benchmarks/reports/` 子目录（含 `Max Load @ >=90%/99% SLO` 摘要 KPI）：

```bash
# 1. 单配置并发扫描（按 --release 读取 results/release/v0.16.0/serving/ 并镜像写至 reports/release/v0.16.0/serving/）
mini-infra bench plot serving concurrency --release v0.16.0
# （省略 --release 与路径时，自动选取 results/release/ 下含对应 serving JSON 的最新版本）

# 2. 单配置 QPS 压力扫描（2x2 QPS 临界拐点与 Goodput + 1x2 Interactivity 与硬件效率）
mini-infra bench plot serving qps --release v0.16.0

# 3. 多策略单文件（ablation）自动镜像输出至 reports/ablation/scheduler/chunked-prefill-vs-ragged-batch-pareto/
mini-infra bench plot serving compare-concurrency \
  benchmarks/results/ablation/scheduler/chunked-prefill-vs-ragged-batch-pareto/<commit>_<tag>.json \
  --percentile p95

# 4. 跨 Release 版本 QPS 临界拐点对比（自动写至 reports/release/comparisons/）
mini-infra bench plot serving compare-qps \
  --release v0.15.0 v0.16.0 --percentile p95
```

---

## 六、轻量性能回归守门 (`bench check-regression`)

作为 CI 门禁与 Pre-push Hook 的核心守门工具，耗时约 1 分钟，现场运行轻量 Benchmark 并与 `benchmarks/golden/reference.json` 比对。

```bash
# 1. 日常快速守护检查（TTFT 或 TPOT 劣化超过 5% 时报错退出）
mini-infra bench check-regression

# 2. 严格硬件匹配（非同一型号 GPU 时直接报错拦截，用于云端 CI）
mini-infra bench check-regression --strict-hardware

# 3. 新特性发布时固化当前性能底线（更新 benchmarks/golden/reference.json）
mini-infra bench check-regression --update-reference
```

---

## 七、声明式 Suite（YAML）：新增、检视与批量运行

所有评测套件与发版标准负载均由 [`benchmarks/specs/`](../../benchmarks/specs/) 下的 YAML 声明；**新增 suite = 新增一个 YAML 文件，无需修改 Python 代码**。

> [!IMPORTANT]
> **完整形式化语法（EBNF）与字段手册**：关于 `SuiteSpec` / `ReleaseSpec` 的 **Extended Backus-Naur Form (EBNF) 语法定义**、长度与到达分布规约、确定性随机种子抽样协议以及跨字段语义约束，请查阅 **[声明式评测规范：Suite & Release YAML Schema (spec-schema.md)](./spec-schema.md)**。

```yaml
# benchmarks/specs/ablation/scheduler/fixed-vs-continuous-staggered-arrivals.yaml
# yaml-language-server: $schema=../../suite.schema.json
name: fixed-vs-continuous-staggered-arrivals
extends: _bases/fixed_vs_continuous.yaml  # 映射深合并，列表整体替换
workload:
  id: staggered_arrivals                     # → CaseKey.workload_id
  count: 8
  prompt_len: 128
  output_len: {alternating: [8, 32]}
  arrival_ms: {interval: 150}
```

### 1. 检视与临时实验 (`bench suites`)
```bash
mini-infra bench suites list                          # 列出全部内置 suite 与用例数
mini-infra bench suites show dense-vs-paged-block-size   # 合并后的 YAML + 展开后的用例列表
mini-infra bench suites schema --output benchmarks/specs/suite.schema.json   # 重新导出 JSON Schema（IDE 补全）

# 运行任意 YAML（临时实验；结果默认写入被 .gitignore 忽略的 tmp/results/，不污染 benchmarks/；单 suite 支持 --output）
mini-infra bench sweep --engine scheduler --tag dev --spec tmp/my-suite.yaml --dry-run

# 命令行覆盖声明字段（KEY 为点分路径，VALUE 按 YAML 解析；带覆盖的运行视为实验，结果同样写入 tmp/results/）
mini-infra bench sweep --engine scheduler --tag dev --suite dense-vs-paged-length-ratio \
  --set 'sweep.workload.long_prompt_len=[256, 1024]' --set execution.repeats=5
```

### 2. 批量运行 (`bench sweep`)
一次调用顺序运行多个 suite：共享同一次模型加载、正确性检查（按 `EngineConfig.strategy_key` 缓存）与环境信息，结尾汇总各 suite 的产物路径、耗时与对比结论。配置层面的扫描由 YAML 的 `sweep:` 声明，`bench sweep` 负责「跨 suite 批量运行」与 `--set` 覆盖：

```bash
# 运行指定的多个内置 suite，并统一把结果写入 tmp/sweep/
mini-infra bench sweep --engine scheduler --tag dev \
  --suite fixed-vs-continuous-variable-output-length fixed-vs-continuous-staggered-arrivals \
  --output-dir tmp/sweep

# 运行某引擎的全部内置 suite（先 dry-run 预览所有计划）
mini-infra bench sweep --engine lockstep --tag dev --all --dry-run

# 对多个 suite 统一覆盖字段（任何一个 suite 校验失败都会在运行前暴露）
mini-infra bench sweep --engine scheduler --tag dev --all --set execution.repeats=1 --set execution.warmup=0
```

`--suite`、`--spec`、`--all` 三选一；sweep 内 suite 名称必须唯一；任一 suite 出错即中止（已完成的结果已各自落盘）。

> [!NOTE]
> 结果 JSON 的 `suite` 块记录 `{name, engine, spec_sha256, spec}`：`spec` 是 `extends` 合并后的完整声明，`spec_sha256` 是其内容哈希，可据此复现与比对实验配置。

---

## 八、测试数据产物与输出目录约定

评测系统产物严格按功能与受控属性隔离，根目录布局如下：

```text
benchmarks/
├── golden/                        # 权威黄金数据（git 追踪：golden_output_tokens.json, reference.json）
├── specs/                         # 声明式评测规范 YAML 根目录（权威目录骨架）
│   ├── ablation/                  # 受控消融对照套件（lockstep/、scheduler/ 与 scheduler/_bases/）
│   └── release/                   # 发版级标准规范（evolution/{lockstep,scheduler}.yaml, serving/, corpora/）
├── results/                       # 与 specs/ 严格镜像的评测 JSON 输出目录
│   ├── ablation/                  # 消融套件执行产物（{lockstep,scheduler}/<name>/<commit>_<tag>.json，.gitignore）
│   └── release/                   # 发版级基准沉淀（<version>/evolution/{lockstep,scheduler}.json 与 <version>/serving/<suite>.json）
├── reports/                       # 与 specs/ 严格镜像的报告与图表目录
│   ├── ablation/                  # 消融套件绘图产物（{lockstep,scheduler}/<name>/，.gitignore）
│   └── release/                   # 发版级自包含报告（<version>/{SUMMARY.md,evolution,profiling,serving}/ 与 comparisons/）
└── tmp/results/                   # 临时/实验性套件运行产物（已被 .gitignore 忽略，防污染）
```

1. **`benchmarks/results/release/` 与 `benchmarks/reports/release/`（Git 追踪）**：
   - 存放发版固化的标准多规模演进结果（`<version>/evolution/{lockstep,scheduler}.json`）与 Serving 扫描结果（`<version>/serving/<suite>.json`），分别由 `bench plot history` 与 `bench plot serving --release <version>` 消费，并在 `<version>/SUMMARY.md` 自动聚合全部摘要与图片。
2. **`benchmarks/results/ablation/` 与 `benchmarks/reports/ablation/`（`.gitignore` 忽略）**：
   - 镜像 `specs/ablation/{lockstep,scheduler}/<name>.yaml` 的运行结果与报告输出目录；带 `--set` 覆盖或外部 `--spec` 的临时实验自动隔离至 `tmp/results/`。
3. **`tmp/`（推荐临时输出目录）**：
   - 日常单次测试、调优对比或 Profiling 产物建议输出到 `tmp/`（如 `--output tmp/test.json`）。该目录已纳入 `.gitignore`，不会污染版本控制。
