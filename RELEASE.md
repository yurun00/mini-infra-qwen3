# mini-infra-qwen3 特性发布流程指南 (Release SOP)

本项目采用 **特性驱动（Feature-Driven）** 的演进方式。每当完成一个核心特性演进（如 KV Cache、Fixed Batching、Continuous Batching 等，对应 `v0.2.0`、`v0.3.0`、`v0.4.0` 等 Minor Release）时，需按本标准发布流程（SOP）执行精度校验、全量基准测试、跨版本演进图生成与版本固化。

---

## 架构说明：两大 Benchmark 引擎分支

在运行基准测试前，需理解系统内部分流的两大 Benchmark 引擎：

1. **`mini-infra bench lockstep`（齐步推理基准，无队列调度器）**：
   * **涵盖范围**：包含单请求串行生成（`batch_size=1`，如 Baseline、KV Cache）以及固定批处理（Fixed Batching）。
   * **命名由来**：所有请求在同一逻辑时刻同步推进，不走三级队列与 batch slot 生命周期管理，统一由 `generate` / `lockstep_loop` 驱动。
2. **`mini-infra bench scheduler`（调度器推理基准，含队列与 batch slot 管理）**：
   * **涵盖范围**：涵盖 Continuous Batching 与 Fixed Batching 在服务化场景下的队列排队、动态准入、EOS 提前退场与 `DenseSlotCache` batch slot 管理。
   * **命名由来**：由调度循环（`run_scheduler`）统一驱动，用于测量请求在动态到达场景下的 TTFT、ITL、Makespan 与并发容量利用率。

---

## 发布标准流程

### 步骤 1：质量与精度对齐自检
在准备发版前，确认代码风格与模型精度完全达标：

```bash
# 1. 语法规范与排版检查
ruff check . && ruff format --check .

# 2. CPU 快速自检与判定规则单测
pytest -m "not gpu"

# 3. GPU 端到端精度对齐（在 float32 精度下验证逐 Token 绝对 0 误差，排除硬件 bfloat16 GEMM 舍入抖动）
pytest -m gpu

# 或依次运行 4 项独立的数值对齐与请求隔离验证（详见 docs/guides/parity-verification.md）
mini-infra verify transformers
mini-infra verify cache
mini-infra verify lockstep-batch
mini-infra verify scheduler-batch
```

---

### 步骤 2：更新版本号与文档
1. 修改 `pyproject.toml` 中的版本号：
   ```toml
   [project]
   version = "0.4.0"  # 升级至目标版本号（例如 Continuous Batching 对应 0.4.0）
   ```
2. 更新 `README.md` 中的 **特性全景 (Features)** 状态（勾选本次已完成的特性）。

---

### 步骤 3：全量基准测量与演进图表生成
在固定的 GPU 测试机（如 GCP L4 实例）上通过 [`src/mini_infra/cli/commands/bench/release.py`](src/mini_infra/cli/commands/bench/release.py)（即 `mini-infra bench release`）执行，该子命令读取 [`benchmarks/specs/release/evolution/`](benchmarks/specs/release/evolution/) 中声明的多规模标准负载（`lockstep.yaml` 为合成伪随机负载；`scheduler.yaml` 自 v1 基线代际起采用三档受控自然语言 JSONL 语料库 `benchmarks/specs/release/corpora/scheduler_{small,medium,large}.jsonl` 按 `default_seed: 42` 无放回抽样，并统一在 `Qwen/Qwen3-4B` `float16` + `mrr=8` 上评测；由 [`bench.spec.release`](src/mini_infra/bench/spec/release/) 加载与展开），一键完成多规模基准测量、演进报告生成与回归基线更新：

> 📦 **Scheduler 基线代际说明**：旧版基于合成随机 Token ID 与 `Qwen/Qwen3-0.6B`（`mrr=16`）的 v0 历史归档与报告完整保留在 `benchmarks/results/release/archive_v0_synthetic/` 与 `benchmarks/reports/release/archive_v0_synthetic/scheduler/`，不与 v1 自然语言 `Qwen/Qwen3-4B` 历史混图。

```bash
# 安装绘图与基准依赖
pip install -e ".[bench]"

# 方式 A：若为齐步推理特性（如 v0.2.0 KV Cache / v0.3.0 Fixed Batching）：
mini-infra bench release \
  --engine lockstep \
  --tag "v0.3.0" \
  --release-feature "fixed batching" \
  --batching-method fixed-batching

# 方式 B：Scheduler v1 自然语言基线（统一 --model Qwen/Qwen3-4B --dtype float16 --skip-regression）：
# 1) baseline（Fixed Batching + Dense KV Cache）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "baseline" --release-feature "fixed batching" \
  --batching-method fixed-batching --caching-method dense-kv-cache \
  --skip-regression

# 2) v0.4.0（Continuous Batching + Dense KV Cache）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.4.0" --release-feature "continuous batching" \
  --batching-method continuous-batching --caching-method dense-kv-cache \
  --skip-regression

# 3) v0.5.0（Paged KV Cache）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.5.0" --release-feature "paged kv cache" \
  --caching-method paged-kv-cache \
  --skip-regression

# 4) v0.6.0（Token Budget）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.6.0" --release-feature "token budget" \
  --caching-method paged-kv-cache \
  --batching-policy token-budget --token-budget 512 \
  --skip-regression

# 5) v0.7.0（Chunked Prefill）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.7.0" --release-feature "chunked prefill" \
  --caching-method paged-kv-cache \
  --batching-policy chunked-prefill --token-budget 512 \
  --skip-regression

# 6) v0.8.0（Prefix Caching）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.8.0" --release-feature "prefix caching" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy chunked-prefill --token-budget 512 \
  --skip-regression

# 7) v0.10.0（Flash + Varlen Attention）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.10.0" --release-feature "flash + varlen attention" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy chunked-prefill --token-budget 512 \
  --attention-backend flash \
  --skip-regression

# 8) v0.11.0（Ragged Batch）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.11.0" --release-feature "ragged batch" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy ragged-batch --token-budget 512 \
  --attention-backend flash \
  --skip-regression

# 9) v0.12.0（CUDA Graph: Full Decode）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.12.0" --release-feature "cuda graph" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy ragged-batch --token-budget 512 \
  --attention-backend flash --cudagraph-mode full-decode \
  --skip-regression

# 10) v0.14.0（Piecewise CUDA Graph）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.14.0" --release-feature "piecewise cuda graph" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy ragged-batch --token-budget 512 \
  --attention-backend flash --cudagraph-mode full-and-piecewise \
  --skip-regression

# 11) v0.15.0（Greedy Speculative Decoding: Target 4B + Draft 0.6B）
mini-infra bench release \
  --engine scheduler --model Qwen/Qwen3-4B --dtype float16 \
  --tag "v0.15.0" --release-feature "speculative decoding" \
  --caching-method paged-kv-cache --prefix-caching enabled \
  --batching-policy ragged-batch --token-budget 512 \
  --attention-backend flash --cudagraph-mode full-and-piecewise \
  --num-speculative-tokens 4 --draft-model Qwen/Qwen3-0.6B \
  --skip-regression
```

> 💡 **支持 `--dry-run` 预览**：在无 GPU 环境或执行前可附加 `--dry-run` 参数查看完整的子命令展开与预期生成的全部产物清单。

> ⚠️ **数据流与绘图约定（`specs / results / reports` 三树镜像）**：
> * **`benchmarks/results/release/<tag>/evolution/{lockstep,scheduler}.json` 按版本与 Scale 归档**：每个版本归档文件记录该版本在 `small`、`medium`、`large` 三档标准负载（`benchmarks/specs/release/evolution/{lockstep,scheduler}.yaml`）下的评测结果，由统一 Pydantic Schema 校验；消融套件结果镜像落盘至 `benchmarks/results/ablation/{lockstep,scheduler}/<suite>/`（`.gitignore` 忽略）。
> * **Scheduler 发版同步串联 Serving 套件**：`mini-infra bench release --engine scheduler` 默认将当前版本的完整 `EngineConfig` 参数透传并覆写 `benchmarks/specs/release/serving/*.yaml` 的 `system:` 配置，结果写入 `benchmarks/results/release/<tag>/serving/<suite>.json` 并自动调用 `mini-infra bench plot serving {concurrency|qps} --release <tag>` 输出报告与图表至 `benchmarks/reports/release/<tag>/serving/<suite>/` 并自动刷新 `benchmarks/reports/release/<tag>/SUMMARY.md`（可传 `--skip-serving` 跳过）。
> * **`mini-infra bench plot history` 生成版本自包含报告**：自动读取 `results/release/*/evolution/{lockstep,scheduler}.json`，截取截至目标版本的历史序列，在 `benchmarks/reports/release/<tag>/` 下输出 `evolution/<engine>/evolution_and_scaling.png`、`profiling/<engine>/profiling_and_optimization.png` 与聚合 `SUMMARY.md`（包含汇总表与全部图片）；
> * **`mini-infra bench check-regression` 仅用于 CI 拦截守门**：其生成的 `candidate.local.json` 为临时比对文件，不进入版本库亦不参与画图。

> 🏷️ **版本号与特性（Feature）标注约定**：
> * **Git Tag、pyproject.toml 与 `--tag`** 统一采用纯版本号（如 `v0.4.0`），严格遵循 SemVer 与 PEP 440 规范，保证 CI/CD 自动化构建一致性；
> * **`mini-infra bench lockstep case` 与 `mini-infra bench scheduler case` 均接收 `--release-feature` 参数**（如 `"continuous batching"` 或 `"KV cache"`），在生成的 JSON 结果中作为 `release_feature` 独立属性存储；`mini-infra bench plot history` 会自动在 Markdown 报表与演进趋势图中将其渲染为 `v0.4.0 (continuous batching)`。

---

### 步骤 4：提交评测产物与版本代码
将代码修改与自动生成的基准产物一同纳入 Git 提交：

```bash
git add pyproject.toml README.md benchmarks/
git commit -m "release: v0.4.0 - add Continuous Batching support and update benchmark history"
```

---

### 步骤 5：创建 Release Tag 并推送到远程
打上带注解的版本 Tag 并推送到远程仓库：

```bash
git tag -a v0.4.0 -m "Release v0.4.0: Continuous Batching support"
git push origin main --tags
```

#### CI 自动化机制
推送 `v*` 格式的 Tag 会在 GitHub Actions 上自动触发 [.github/workflows/release-benchmark.yml](.github/workflows/release-benchmark.yml)：
* **特性透传与解析**：工作流会自动提取并向 `--release-feature` 透传特性描述（按优先级自动获取：① 手动 `workflow_dispatch` 传参 $\rightarrow$ ② 匹配已有同 Tag 的历史 JSON 归档 $\rightarrow$ ③ 从 Git Annotated Tag 注释中解析，如 `Release v0.4.0: Continuous batching`）；
* **参数对齐与客观守门**：CI 同样启用 `--profiling-mode dedicated-pass` 获取完整的硬件剖析指标；但 CI **不带** `--update-golden`，而是严格以版本库中正式提交的 `golden_output_tokens.json` 为基准，独立校验云端推理正确性；
* **云端产物归档**：在云端具备 GPU Runner 时，会自动在 GitHub Actions 归档带有当前 Commit 签名的全矩阵评测数据、Markdown 诊断报告与时间线大图 Artifact。

---

## 发布产物清单与持久化说明

每次发布版本后，版本库中的以下文件将得到更新或沉淀：

* **`benchmarks/results/release/<tag>/evolution/{lockstep,scheduler}.json`**：该版本三档标准负载的评测记录（遵循 `require_single_case=True` 与统一 Pydantic Schema）。
* **`benchmarks/results/release/<tag>/serving/<suite>.json`**：Scheduler 发版同步产出的并发 Pareto 与 QPS 临界拐点 Serving 扫描结果（已覆写当前版本的完整 `EngineConfig`）。
* **`benchmarks/golden/reference.json`**：当前特性的轻量基准参考数据（作为日常 pre-push 零退化守门底线）。
* **`benchmarks/golden/golden_output_tokens.json`**：固定 Prompt 下的 Golden 输出 Token 序列（用于版本发布与日常的正确性 0/1 门禁校验）。
* **`benchmarks/reports/release/<tag>/SUMMARY.md`**：该版本的自包含汇总报告（含跨版本演化汇总表、Profiling 诊断、Serving KPI 摘要与全部图表链接）。
* **`benchmarks/reports/release/<tag>/evolution/{lockstep,scheduler}/evolution_and_scaling.png`**：截至该版本的跨版本演化趋势大图。
* **`benchmarks/reports/release/<tag>/profiling/{lockstep,scheduler}/profiling_and_optimization.png`**：该版本的单点深度剖析与优化指引大图。
* **`benchmarks/reports/release/<tag>/serving/<suite>/{REPORT.md, *.png}`**：该版本的 Serving Pareto / Interactivity 与 QPS 拐点 / SLO Goodput 详细报告与图表。
