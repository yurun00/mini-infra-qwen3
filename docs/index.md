# mini-infra-qwen3 技术文档中心 (Documentation)

欢迎查阅 **mini-infra-qwen3** 核心技术文档。本项目聚焦于从零构建现代化大语言模型（LLM）推理系统，涵盖模型手写、显式 KV Cache 状态管理、动态连续批处理调度（Continuous Batching）以及系统级性能评测与剖析。

---

## 📚 文档目录架构

### 1. 核心架构与原理 (Architecture)
深入剖析推理引擎的设计理念、状态流转与核心调度算法。
* [KV Cache 架构与显式状态管理 (KV Cache)](architecture/kv-cache.md)：详解自回归解码时间复杂度危机、裸张量 `PastKeyValue` 契约设计、RoPE 位置偏置处理与显存带宽理论建模。
* [固定批处理与左填充机制 (Fixed Batching)](architecture/fixed-batching.md)：详解解码器左填充原理、因果掩码隔离保证、`LockstepState` 向量化状态机与利用率度量模型。
* [连续批处理架构与调度原理 (Continuous Batching)](architecture/continuous-batching.md)：详解 Iteration-level Scheduling、batch slot 动态管理、Prefill 插队与请求生命周期状态机。
* [迭代级组批与调度策略 (Iteration-level Batching & Scheduling Policy)](architecture/iteration-scheduling.md)：`IterationScheduler` / `SchedulerOutput` 决策与资源约束，`prefill-first`、`token-budget`（padded prompt tokens 成本模型、oversize prefill、decode protection）与 `chunked-prefill`（Prompt 分块、硬预算、逐 chunk 块分配与入场预留）。
* [Paged KV Cache](architecture/paged-kv-cache.md)：physical block pool、block table、`slot_mapping` 寻址、prefix caching（block hash、cached block 共享与惰性 LRU 淘汰）与已知限制。
* [FlashAttention](architecture/flash-attention.md)：attention backend 同构抽象（主干 `AttentionBackend` 与基线 `DenseAttentionBackend`，`eager` / `flash`）、`Raw*AttentionMetadata` → `*MetadataBuilder` → backend 专属 `*AttentionMetadata` 契约、Triton Online Softmax 与 Paged Kernel 及正确性 / 微基准实测。
* [CUDA Graph](architecture/cuda-graph.md)：整步 Decode 图捕获——cudagraph batch size 分桶、padded decode 与 null block 隔离、静态地址契约、共享 graph pool 降序录制与实测收益。

### 2. 实践与操作指南 (Guides)
面向日常开发、调试与正确性验证的操作指引。
* [数值对齐与等价性验证指南 (Parity Verification)](guides/parity-verification.md)：涵盖 Hugging Face Transformers、显式 KV Cache、Lockstep 批处理与动态 scheduler 批处理的四级严格精度验证方案。
* [算子性能剖析与 Trace 指南 (Profiling & Traces)](guides/profiling.md)：使用 PyTorch Profiler 采集算子细粒度耗时，导出 Chrome/Perfetto Trace，并利用 TensorBoard 进行 MBU/MFU 带宽利用率诊断。

### 3. 基准测试与性能评测 (Benchmarks)
面向服务化评测、吞吐/延迟测量与质量守门。
* [基准测试与性能评测全景指南 (Benchmarking Overview)](benchmarks/overview.md)：系统汇总 Lockstep 齐步测试、scheduler 动态调度评测、历史演进趋势图绘制与 CI 零性能回归守护。
* [声明式评测规范 (Suite & Release YAML Schema)](benchmarks/spec-schema.md)：完整定义 Suite 与 Release YAML 的 EBNF 形式化语法、长度/到达分布规约、确定性随机抽样与跨字段语义约束。

