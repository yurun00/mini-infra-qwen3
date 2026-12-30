---
trigger: glob
alwaysApply: false
globs: "src/mini_infra/config/**/*.py,src/mini_infra/entrypoints/**/*.py,src/mini_infra/engine/**/*.py,src/mini_infra/core/**/*.py,src/mini_infra/worker/**/*.py,src/mini_infra/model/config.py,src/mini_infra/cli/**/*.py,src/mini_infra/bench/spec/**/*.py"
description: "运行配置分层与传递规范：栈下纯 CPU 配置包、Hub-and-Leaf 传递矩阵、静态配置/运行期布局/请求选项分离及构造即合法三层校验"
---

# 运行配置分层与传递规范（Config Conventions）

设计、重构或传递 `EngineConfig` 及各子配置对象时，遵守以下四条规范（增量守门，存量债务按 `AGENTS.md` §一.5 渐进收敛）。

---

## 一、配置分层与纯 CPU 红线

1. **栈下零 `torch` 共享配置包**：跨层共享的聚合配置及纯配置枚举（`EngineConfig`、`KVCacheConfig`、`NoCacheConfig`、`DenseCacheConfig`、`PagedCacheConfig`、`BatchingMethod`、`SchedulerConfig`、`BatchingPolicy`、`SpeculativeConfig`、`KVOffloadingConfig`、`AttentionBackendKind`、`CudaGraphMode`）必须零 `torch` 导入；**严禁**通过顶层 `import` 间接拉入含 `torch` 的运行时模块（如 `model/attention/backend.py`）。若将 `ModelConfig` 并入跨层配置包，配置对象本身只持纯字符串 `dtype` 与 `Qwen3Config`，`torch.dtype` 映射留在 data plane / `model/` 边界。
2. **严禁反向依赖 `engine/`，重构须先抽包再下沉**：`core/`、`worker/`、`model/` 严禁导入 `mini_infra.engine.config`（见 `AGENTS.md` §二）。向 `core/`、`worker/` 下传整份聚合配置必须以“先将纯配置类型迁至栈下零 `torch` 共享包（如 `mini_infra/config/`，与 `inputs/`、`device.py` 同级）并通过分层依赖测试”为前提，不得为省参数破坏五层单向依赖栈，亦不得在旧路径保留废弃兼容转发（见 `AGENTS.md` §一.3）。

---

## 二、Hub-and-Leaf 传递边界

按组件职责严格区分“收整份 `EngineConfig`”与“收最小显式参数”：

| 类别 | 代码锚点 | 配置接收契约 |
|---|---|---|
| **枢纽编排组件（Hub）** | `entrypoints/offline.py`、`engine/dispatch.py`、`EngineCore`、`run_dense_scheduler`、`run_lockstep`、`Worker`、`DraftModelProposer`、`BaseIterationScheduler` / `IterationScheduler` / `PhaseExclusiveIterationScheduler` | 在分层允许范围内直接接收 `EngineConfig` 并在内部解包所需子配置；**严禁**沿装配链（如 `dispatch.py → EngineCore → Worker → DraftModelProposer`）将 `EngineConfig` 逐字段拆散透传，更**严禁**拆散后在下游重写跨字段组合校验（如 `Worker._validate_speculative_args` 类胶水）。 |
| **多角色复用执行器** | `ModelRunner`（被 `Worker` 的 Target 与 `DraftModelProposer` 的 Draft 共同复用） | 角色差异项（`model_config`）必须作为显式参数传入，**严禁**通过 `replace` / 篡改伪造局部 `EngineConfig` 绕过；其余共享策略可消费聚合配置或最小显式参数。 |
| **叶子组件与纯算法（Leaf）** | `KVCacheManager`、`BlockPool`、`FreeKVCacheBlockQueue`、`InputBatch`、`PagedBlockCache`、`CudaGraphDispatcher`、`worker/cuda_graph.py`、`greedy_sample`、`greedy_rejection_sample` | **严禁**接收 `EngineConfig`；仅接收其真正依赖的最小显式参数或单一专属结构，保持依赖透明与独立单测成本低。 |
| **计算面（`model/`）** | `Qwen3ForCausalLM`、`Qwen3Model`、`Qwen3Attention`、`AttentionBackend` 等 | 仅消费模型结构配置（`Qwen3Config`）与裸张量，**严禁**感知 `EngineConfig` 或调度/缓存策略。 |
| **控制变量实验函数** | `verification/parity/compare_*.py` | 保留被测控制变量的显式入参，仅在内部装配引擎时构造 `EngineConfig`。 |

---

## 三、静态配置、运行期推导布局与请求级选项三者分离

1. **静态引擎配置（`EngineConfig`，`frozen=True`）**：仅声明与具体请求批次无关的引擎能力与策略；派生新配置统一使用 `dataclasses.replace` 一次性原子替换，**严禁**提供分步 `.with_*()` 链式构造（避免非法中间态），**严禁**将单次工作负载推导结果回写污染原始配置实例。
2. **运行期推导布局（Resolved Layout）**：随请求长度或显存探测推导的物理/并发容量（`num_blocks`、`max_blocks_per_req`、`max_running_requests`）须独立于 `EngineConfig` 传递（推荐聚合为不可变 layout dataclass），不塞入 `EngineConfig` 字段；当静态配置中的 `num_blocks` 或 `max_running_requests` 为 `None` 时，推导结果只落在 layout 对象中。
3. **请求级 / 单次调用选项**：随单次生成或测量变化的控制项（`eos_token_id`、`stop_on_eos`、`logits_capture`、`profiler_config`、`tokenizer`、`should_reset_prefix_cache`、`should_profile`）归属 `GenerationOptions` 或 `run()` 入参，不进入 `EngineConfig`。

---

## 四、三层校验边界、触发时机与契约守恒

配置与约束校验按“信息何时可用”分为三层，各守边界、互不重复、互不误删：

1. **单配置内部不变量 → 各自 `__post_init__` 构造即校验**
   - 仅依赖单个子配置自身字段的合法性（如 `block_size >= 1`、`num_blocks >= 2`、`num_speculative_tokens >= 1`、`token_budget >= 1`、非空字符串与合法枚举值），在对应 dataclass 的 `__post_init__` 内即刻拒绝非法构造。
2. **跨字段静态组合约束 → 收口于 `EngineConfig.__post_init__`（构造即合法，下游信任）**
   - 凡仅凭 `EngineConfig` 静态字段即可判定的跨维度互斥与组合约束（如 `paged-kv-cache` 与 `batching_method`、`continuous-batching` 与 `NoCacheConfig`、`chunked-prefill` / `ragged-batch` 与 `PagedCacheConfig`、`cudagraph_mode` 与 `PagedCacheConfig`、`speculative_config` 与 `paged + continuous + ragged`、`kv_offloading_config` 与 `paged(prefix_caching) + continuous + ragged` 及与 `speculative_config` 互斥，以及显式指定 `max_running_requests` 时的 `token_budget >= max_running_requests`），**全部集中于 `EngineConfig.__post_init__` 构造即校验**，不再维护外置 `validate_engine_config` 并在各入口手工补调。
   - 所有下游 Hub（`EngineCore`、`Worker`、`DraftModelProposer`、`IterationScheduler`）无条件信任已构造的 `EngineConfig` 合法（见 `AGENTS.md` §一.6），**严禁**重复编写跨字段组合防呆校验；仅允许用于静态类型收窄的最小断言（如 `assert isinstance(kv_cache_config, PagedCacheConfig)`、`assert speculative_config is not None`）。
3. **运行期 / 硬件 / 权重 / 负载专属约束 → 保留在持有该上下文的组件内（不得误删）**
   - 纯静态 `EngineConfig` 阶段不存在、必须依赖设备、已加载权重或具体请求序列才能判定的约束，须由对应组件原地校验：
     - **设备与硬件能力**：如 `ModelRunner` 校验 `cudagraph_mode != NONE` 时 `device.type == "cuda"`、attention backend 校验设备与 dtype 支持。
     - **权重与模型一致性**：如 `DraftModelProposer` 加载权重后校验 `draft_vocab_size == target_vocab_size` 与 Target/Draft 同设备。
     - **负载容量与运行态守恒**：如 `create_engine_core` / Resolved Layout / `EngineCore.run` 校验 `requests` 非空、静态 `max_running_requests is None` 时推导并发上限满足 `token_budget >= resolved_max_running_requests`、单请求所需 physical block 数不超 `num_blocks - 1` 与 `max_blocks_per_req`、常驻引擎空闲重入态检查等。
4. **基准标识与落盘契约守恒**
   - 增删改 `EngineConfig` 字段或调整 `__str__` 格式时，必须同步检查并更新 `bench/spec/`、`bench/result/schema.py` 与受控历史记录的 `engine_config` 标识（见 `AGENTS.md` §一.4）；默认关闭的新特性在关闭态下不得改变既有配置的 `__str__` 输出。
