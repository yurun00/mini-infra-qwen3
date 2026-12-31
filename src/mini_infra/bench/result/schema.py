"""Benchmark 评测结果统一 Pydantic v2 Schema 与多态信封（Lockstep & Scheduler 共享，纯 CPU
零 PyTorch 依赖）。

核心架构设计：**三层结构 + 判别式联合（Discriminated Union）**

```
pydantic.BaseModel
 └── _RecordModel                 # 基类：强类型属性访问 + 只读下标兼容 (rec["k"])
      ├── 第一层：叶子统计与画像组件 (与运行时领域 Dataclass 一一映射)
      │    ├── DistributionStatsRecord  <-> bench.stats.DistributionStats
      │    ├── MemoryProfileRecord      <-> engine.metrics.MemoryProfile
      │    ├── PackingInfoRecord        <-> engine.metrics.BatchScheduleInfo[DistStats]
      │    ├── EfficiencyMetricsRecord  <-> bench.efficiency.EfficiencyMetrics
      │    ├── LockstepMetricsRecord    <-> engine.legacy.LockstepMetrics[DistStats]
      │    └── ScheduleMetricsRecord    <-> engine.metrics.ScheduleMetrics[DistStats]
      │
      ├── 第二层：单用例记录层 (Case Level)
      │    └── BaseCaseRecord           # 共享 ResolvedWorkloadSpec + 公共指标 + 叶子画像
      │         ├── LockstepCaseRecord  <-> bench.lockstep.results.LockstepCaseResult
      │         │                           (扩展 lockstep, op_latency_breakdown)
      │         └── SchedulerCaseRecord <-> bench.scheduler.results.SchedulerCaseResult
      │                                     (扩展 workload_id, max_running_requests,
      │                                      arrival_times_ms, schedule 等)
      │
      └── 第三层：顶层文件信封层 (Envelope Level) + 判别式联合 (Discriminated Union)
           └── BenchmarkEnvelopeBase    # 顶层元数据 (schema_version, tag, git, env...)
                ├── LockstepBenchmarkRecord   # engine="lockstep", cases: LockstepCase
                └── SchedulerBenchmarkRecord  # engine="scheduler", cases: SchedulerCase
```

通过 `AnyBenchmarkRecord`（`Field(discriminator="engine")`），
反序列化任意评测 JSON 时可根据 `engine` 自动分发校验为对应的强类型子类。
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


# ============================================================================
# 基础能力基类
# ============================================================================


class _RecordModel(BaseModel):
    """Benchmark 记录 Pydantic 公共基类（支持序列化导出为字典）。"""

    model_config = ConfigDict(extra="allow")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


# ============================================================================
# 第一层：叶子统计与画像组件（与运行时领域 Dataclass 一一对应）
# ============================================================================


class DistributionStatsRecord(_RecordModel):
    """测量样本统计分布 Schema（对应 `bench.stats.DistributionStats`）。"""

    median: float
    mean: float = 0.0
    std: float = 0.0
    min: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    max: float = 0.0


class PagedCacheProfileRecord(_RecordModel):
    """Paged KV Cache 专属 physical block pool 画像 Schema（对应
    `engine.metrics.PagedCacheProfile.to_dict()`）。"""

    block_size: int = 0
    bytes_per_block: int = 0
    num_blocks: int = 0
    peak_used_blocks: int = 0
    block_cold_allocation_count: int = 0
    block_reuse_count: int = 0
    block_release_count: int = 0
    prefix_cache_block_eviction_count: int = 0
    prefix_cache_queried_tokens: int = 0
    initial_prefix_cache_hit_tokens: int = 0
    # 步级已分配 physical block 平均内部槽位利用率：早于阶段二的历史记录缺省为 None
    mean_block_utilization: float | None = None


class KVCacheProfileRecord(_RecordModel):
    """KV Cache 画像 Schema（对应 `engine.metrics.KVCacheProfile.to_dict()`）。"""

    peak_live_kv_cache_mb: float = 0.0
    peak_kv_cache_pool_mb: float = 0.0
    cache_realign_moved_bytes: int = 0
    accessed_kv_cache_tokens: int = 0
    paged_cache: PagedCacheProfileRecord | None = None


class MemoryProfileRecord(_RecordModel):
    """显存监控剖析 Schema，单位 MiB（对应 `engine.metrics.MemoryProfile.to_dict()`）。"""

    weights_mb: float | None = None
    baseline_allocated_mb: float = 0.0
    prefill_allocated_mb: float | None = None
    peak_allocated_mb: float = 0.0
    dynamic_peak_mb: float = 0.0
    peak_reserved_mb: float = 0.0
    fragmentation_mb: float = 0.0
    kv_cache: KVCacheProfileRecord = Field(default_factory=KVCacheProfileRecord)


class PackingInfoRecord(_RecordModel):
    """批处理打包（Padding 效率）与 slot_utilization Schema（对应
    `BatchScheduleInfo[DistributionStats]`）。"""

    padding_efficiency: DistributionStatsRecord
    slot_utilization: DistributionStatsRecord
    running_capacity_utilization: DistributionStatsRecord | None = None


class EfficiencyMetricsRecord(_RecordModel):
    """算力利用率 (MFU) 与显存带宽利用率 (MBU) Schema（对应
    `bench.efficiency.EfficiencyMetrics`）。"""

    prefill_mfu: float | None = None
    decode_mfu: float | None = None
    decode_mbu: float | None = None


class LockstepMetricsRecord(_RecordModel):
    """Lockstep 专属按步统计延迟 Schema（对应
    `engine.legacy.LockstepMetrics[DistributionStats]`）。"""

    ttft_ms: DistributionStatsRecord
    tpot_ms: DistributionStatsRecord
    # 单轮内 Decode 步分位数的跨轮分布：早于 lockstep 嵌套迁移的历史记录无此字段，缺省为
    # None（不伪造回填）
    p50_tpot_ms: DistributionStatsRecord | None = None
    p95_tpot_ms: DistributionStatsRecord | None = None


class RequestAggregatedMetricsRecord(_RecordModel):
    """请求级聚合指标 Schema（对应
    `engine.metrics.RequestAggregatedMetrics[DistributionStats]`，全量与具名组共用）。"""

    request_count: int
    queue_ms_p50: DistributionStatsRecord
    queue_ms_p95: DistributionStatsRecord
    queue_ms_p99: DistributionStatsRecord | None = None
    # 首次入场前在 WAITING_FOR_REMOTE_KVS 停留的逻辑时长（从 queue_ms 剥离）：
    # 早于 kv-offloading 拆分的历史记录无此字段，缺省为 None
    initial_remote_kv_wait_ms_p50: DistributionStatsRecord | None = None
    initial_remote_kv_wait_ms_p95: DistributionStatsRecord | None = None
    initial_remote_kv_wait_ms_p99: DistributionStatsRecord | None = None
    # 剥离排队的请求级 Prefill 阶段延迟（first_token_ms - admitted_ms）：早于
    # prefix-caching 的历史记录无此字段，缺省为 None
    prefill_ms_p50: DistributionStatsRecord | None = None
    prefill_ms_p95: DistributionStatsRecord | None = None
    prefill_ms_p99: DistributionStatsRecord | None = None
    ttft_ms_p50: DistributionStatsRecord
    ttft_ms_p95: DistributionStatsRecord
    ttft_ms_p99: DistributionStatsRecord | None = None
    end_to_end_ms_p50: DistributionStatsRecord
    end_to_end_ms_p95: DistributionStatsRecord
    end_to_end_ms_p99: DistributionStatsRecord | None = None
    # 请求级 Decode TPOT（(completion_ms - first_token_ms) / (output_tokens - 1)）：
    # 早于 speculative-decoding 的历史记录无此字段，缺省为 None
    decode_tpot_ms_p50: DistributionStatsRecord | None = None
    decode_tpot_ms_p95: DistributionStatsRecord | None = None
    decode_tpot_ms_p99: DistributionStatsRecord | None = None
    itl_ms_p50: DistributionStatsRecord
    itl_ms_p95: DistributionStatsRecord
    itl_ms_p99: DistributionStatsRecord | None = None
    itl_ms_max: DistributionStatsRecord
    # 扣除 initial_prefix_cache_hit_tokens 后实际送入前向的 Prompt Token 数：
    # 早于 prefix-caching 评测套件的历史记录缺省为 None
    num_computed_prompt_tokens: DistributionStatsRecord | None = None


class ScheduleMetricsRecord(RequestAggregatedMetricsRecord):
    """Scheduler 专属队列与步进调度统计 Schema（对应
    `engine.metrics.ScheduleMetrics[DistributionStats]`）。"""

    max_running_requests: int
    makespan_ms: DistributionStatsRecord
    busy_ms: DistributionStatsRecord
    cache_management_ms: DistributionStatsRecord
    cache_management_fraction: DistributionStatsRecord
    scheduler_ms: DistributionStatsRecord | None = None
    # 迭代调度步数类指标：早于 token-budget 的历史记录无此字段，缺省为 None（不回填）
    num_prefill_steps: DistributionStatsRecord | None = None
    num_decode_steps: DistributionStatsRecord | None = None
    # ragged-batch 引入的 P+D 混批步数：早于 ragged-batch 的历史记录无此字段，缺省为 None
    # （不回填）
    num_mixed_steps: DistributionStatsRecord | None = None
    max_consecutive_prefill_steps: DistributionStatsRecord | None = None
    num_oversize_prefill_steps: DistributionStatsRecord | None = None
    # chunked-prefill 引入的 Prefill 步规模类指标：早于 chunked-prefill 的历史记录无此字
    # 段，缺省为 None（不回填）
    num_prefill_chunks: DistributionStatsRecord | None = None
    max_prefill_step_tokens: DistributionStatsRecord | None = None
    mean_prefill_step_tokens: DistributionStatsRecord | None = None
    max_prefill_step_ms: DistributionStatsRecord | None = None
    # 纯 Decode / 混批 MIXED 步平均单步耗时：早于对应版本的历史记录无此字段，缺省为 None
    mean_decode_step_ms: DistributionStatsRecord | None = None
    mean_mixed_step_ms: DistributionStatsRecord | None = None
    # Host 侧前向/采样提交耗时（不含同步等待 GPU 完成）：早于对应版本的历史记录缺省为 None
    host_submit_ms: DistributionStatsRecord | None = None
    mean_decode_host_submit_ms: DistributionStatsRecord | None = None
    mean_mixed_host_submit_ms: DistributionStatsRecord | None = None
    # recompute 抢占与重算 Token 数：早于 recompute-preemption 的历史记录无此字段，缺省为
    # None（不回填）
    num_preemptions: DistributionStatsRecord | None = None
    num_recomputed_tokens: DistributionStatsRecord | None = None
    # Target 步级 CUDA Graph 实际执行路径计数与分桶有效率：早于对应版本的历史记录缺省
    # 为 None
    num_full_cudagraph_steps: DistributionStatsRecord | None = None
    num_piecewise_cudagraph_steps: DistributionStatsRecord | None = None
    num_eager_steps: DistributionStatsRecord | None = None
    cudagraph_padding_efficiency: DistributionStatsRecord | None = None
    # FlashAttention Decode Split-KV 触发统计：非 Flash 或历史记录缺省为 None
    num_split_kv_decode_steps: DistributionStatsRecord | None = None
    mean_decode_num_splits: DistributionStatsRecord | None = None


# ============================================================================
# 第二层：单用例记录层（共享 BaseCaseRecord + Lockstep / Scheduler 专属扩展）
# ============================================================================


class BaseCaseRecord(_RecordModel):
    """Lockstep 与 Scheduler 共享的单 Case 核心记录基类。

    聚合了：
    1. `bench.spec.common.ResolvedWorkloadSpec` 的通用负载描述
       （engine_config, num_total_requests, prompt_len, max_new_tokens, repeats, warmup）
    2. `engine.metrics.ExecutionMetrics[DistributionStats]` 的跨场景公共吞吐与耗时指标
    3. 叶子画像组件（memory, packing, efficiency）
    """

    engine_config: str
    num_total_requests: int
    prompt_len: int | list[int]
    max_new_tokens: int | list[int]
    repeats: int = 1
    warmup: int = 0
    scale: str | None = None
    seed: int | None = None
    e2e_wall_ms: DistributionStatsRecord
    e2e_model_ms: DistributionStatsRecord | None = None
    throughput_tok_s: DistributionStatsRecord
    throughput_req_s: DistributionStatsRecord
    gpu_time_ratio: DistributionStatsRecord | None = None
    effective_prompt_tok_s: DistributionStatsRecord | None = None
    padded_prompt_tok_s: DistributionStatsRecord | None = None
    total_throughput_tok_s: DistributionStatsRecord | None = None
    memory: MemoryProfileRecord
    packing: PackingInfoRecord | None = None
    efficiency: EfficiencyMetricsRecord | None = None


class LockstepCaseRecord(BaseCaseRecord):
    """Lockstep 单用例评测结果记录（对应
    `bench.lockstep.results.LockstepCaseResult.to_record_dict()`）。"""

    lockstep: LockstepMetricsRecord
    op_latency_breakdown: dict[str, Any] | None = None


class PagedCacheConfigRecord(_RecordModel):
    """Paged KV Cache 配置记录。"""

    block_size: int = 16
    num_blocks: int | None = None
    prefix_caching: bool = False


class SpeculativeConfigRecord(_RecordModel):
    """Speculative Decoding 用例级配置记录。"""

    num_speculative_tokens: int
    draft_model: str | None = None
    draft_revision: str | None = None


class KVOffloadingConfigRecord(_RecordModel):
    """KV Cache Offloading 用例级配置记录。"""

    num_cpu_blocks: int
    sync_load_max_blocks: int = 0
    eviction_policy: Literal["lru"] = "lru"


class PiecewiseCaptureRecord(_RecordModel):
    """Piecewise 分段 CUDA Graph 录制专属元数据 Schema（对应
    `worker.cuda_graph.PiecewiseCaptureProfile.to_dict()`）。"""

    captured_token_sizes: list[int] = Field(default_factory=list)
    num_segments: int = 0
    workspace_bytes: int = 0


class CudaGraphCaptureRecord(_RecordModel):
    """CUDA Graph 录制阶段耗时与显存画像 Schema（对应
    `engine.metrics.CudaGraphCaptureProfile.to_dict()`）。"""

    # 早于 piecewise-cudagraph 的历史记录无 cudagraph_mode / piecewise，缺省以兼容
    cudagraph_mode: Literal["none", "full-decode", "piecewise", "full-and-piecewise"] = (
        "full-decode"
    )
    captured_batch_sizes: list[int] = Field(default_factory=list)
    capture_ms: float = 0.0
    capture_allocated_bytes: int = 0
    capture_reserved_bytes: int = 0
    static_buffer_bytes: int = 0
    piecewise: PiecewiseCaptureRecord | None = None


class SpeculativeMetricsRecord(_RecordModel):
    """Speculative Decoding 多轮聚合统计 Schema（对应
    `engine.metrics.SpeculativeMetrics[DistributionStats].to_dict()`）。"""

    num_speculative_tokens: int
    num_request_verify_events: DistributionStatsRecord
    num_proposed_tokens: DistributionStatsRecord
    num_accepted_tokens: DistributionStatsRecord
    acceptance_rate: DistributionStatsRecord
    all_accepted_rate: DistributionStatsRecord | None = None
    mean_accepted_tokens_per_round: DistributionStatsRecord
    mean_acceptance_length: DistributionStatsRecord
    num_accepted_tokens_per_pos: list[DistributionStatsRecord] = Field(
        default_factory=list
    )
    num_proposed_tokens_per_pos: list[DistributionStatsRecord] = Field(
        default_factory=list
    )
    acceptance_rate_per_pos: list[DistributionStatsRecord] = Field(default_factory=list)
    num_draft_forward_steps: DistributionStatsRecord
    num_target_verify_steps: DistributionStatsRecord
    draft_model_ms: DistributionStatsRecord
    draft_prepare_ms: DistributionStatsRecord
    draft_kv_cache_pool_bytes: int = 0


class OffloadingMetricsRecord(_RecordModel):
    """KV Cache Offloading 多轮聚合统计 Schema（对应
    `engine.metrics.OffloadingMetrics[DistributionStats].to_dict()`）。"""

    num_cpu_blocks: int
    cpu_pool_bytes: int
    is_cpu_pinned: bool
    transfer_backend: Literal["cu_memcpy_batch", "triton_batch", "torch_copy"]
    peak_used_cpu_blocks: DistributionStatsRecord
    initial_offload_hit_tokens: DistributionStatsRecord
    offload_hit_rate: DistributionStatsRecord
    num_stored_blocks: DistributionStatsRecord
    num_loaded_blocks: DistributionStatsRecord
    num_sync_load_jobs: DistributionStatsRecord
    num_async_load_jobs: DistributionStatsRecord
    num_async_store_jobs: DistributionStatsRecord
    num_evicted_cpu_blocks: DistributionStatsRecord
    num_skipped_store_blocks: DistributionStatsRecord
    store_bytes: DistributionStatsRecord
    load_bytes: DistributionStatsRecord
    store_transfer_ms: DistributionStatsRecord
    load_transfer_ms: DistributionStatsRecord
    store_submit_ms: DistributionStatsRecord | None = None
    load_submit_ms: DistributionStatsRecord | None = None
    store_gb_per_s: DistributionStatsRecord
    load_gb_per_s: DistributionStatsRecord
    transfer_wait_ms: DistributionStatsRecord
    non_exposed_transfer_ms: DistributionStatsRecord | None = None
    hidden_transfer_ratio: DistributionStatsRecord | None = None
    num_overlapped_steps: DistributionStatsRecord


class SloTargetRecord(_RecordModel):
    """请求级服务延迟 SLO 目标阈值 Schema（对应 `bench.slo.SloTarget.to_dict()`）。"""

    ttft_ms: float | None = None
    tpot_ms: float | None = None
    end_to_end_ms: float | None = None


class SloMetricsRecord(_RecordModel):
    """SLO Attainment 与 Goodput 统计聚合 Schema（对应
    `bench.slo.SloMetrics.to_dict()`）。"""

    target: SloTargetRecord
    attainment_rate: DistributionStatsRecord
    goodput_req_s: DistributionStatsRecord
    goodput_tok_s: DistributionStatsRecord


class CaseKeyRecord(_RecordModel):
    """用例身份键记录（对应 `bench.cases.CaseKey.to_dict()`）。"""

    workload_id: str
    caching_method: str
    batching_method: str
    max_running_requests: int
    block_size: int | None = None
    num_blocks: int | None = None
    prefix_caching: bool = False
    batching_policy: str | None = None  # 缺省即默认 prefill-first
    token_budget: int | None = None
    attention_backend: str | None = None  # 缺省即默认 eager
    cudagraph_mode: str | None = None  # 缺省即默认 none
    num_speculative_tokens: int | None = None  # 缺省即关闭 speculative decoding
    draft_model: str | None = None
    draft_revision: str | None = None
    kv_offload_cpu_blocks: int | None = None  # 缺省即关闭 kv offloading
    kv_offload_sync_load_max_blocks: int | None = None
    canonical_id: str | None = None


class SchedulerCaseRecord(BaseCaseRecord):
    """Scheduler 单用例评测结果记录（对应
    `bench.scheduler.results.SchedulerCaseResult.to_record_dict()`）。"""

    workload_id: str
    max_running_requests: int
    arrival_times_ms: float | list[float] = 0.0
    prompts: list[str] | None = None
    schedule: ScheduleMetricsRecord
    repeat_samples: list[dict[str, Any]] = Field(default_factory=list)
    sample_event_trace: list[dict[str, Any]] = Field(default_factory=list)
    paged_cache_config: PagedCacheConfigRecord | None = None
    speculative_config: SpeculativeConfigRecord | None = None
    kv_offloading_config: KVOffloadingConfigRecord | None = None
    cudagraph_capture_profile: CudaGraphCaptureRecord | None = None
    speculative_metrics: SpeculativeMetricsRecord | None = None
    offloading_metrics: OffloadingMetricsRecord | None = None
    slo_metrics: SloMetricsRecord | None = None
    group_metrics: dict[str, RequestAggregatedMetricsRecord] | None = None


class ComparisonResultRecord(_RecordModel):
    """通用基准指标相对对比统计。"""

    baseline_key: CaseKeyRecord
    candidate_key: CaseKeyRecord
    metric_path: str
    metric_name: str
    kind: str
    baseline_value: float
    candidate_value: float
    ratio: float
    relative_delta: float
    speedup: float | None = None
    gain: float | None = None
    reduction: float | None = None
    formatted: str | None = None


# ============================================================================
# 第三层：顶层文件信封层 + 判别式联合（Discriminated Union）
# ============================================================================


class ModelMetadataRecord(_RecordModel):
    """Target 模型静态标识与架构元数据 Schema（对应 `model.ModelConfig`）。"""

    model: str
    revision: str | None = None
    dtype: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    tie_word_embeddings: bool = True


class BenchmarkEnvelopeBase(_RecordModel):
    """统一顶层 Benchmark 信封基类（Lockstep 与 Scheduler 共享全部顶层元数据）。"""

    schema_version: int = SCHEMA_VERSION
    tag: str
    release_feature: str | None = None
    engine_config: str
    timestamp: str
    git: dict[str, Any]
    env: dict[str, Any]
    peak_specs: dict[str, float | None]
    model: ModelMetadataRecord
    model_cost: dict[str, Any] | None = None
    config: dict[str, Any]
    correctness: dict[str, Any]
    suite: dict[str, Any] | None = None


class LockstepBenchmarkRecord(BenchmarkEnvelopeBase):
    """Lockstep 基准测试完整记录信封。"""

    engine: Literal["lockstep"] = "lockstep"
    cases: list[LockstepCaseRecord]


class SchedulerBenchmarkRecord(BenchmarkEnvelopeBase):
    """Scheduler 基准测试完整记录信封。"""

    engine: Literal["scheduler"] = "scheduler"
    cases: list[SchedulerCaseRecord]
    comparisons: list[ComparisonResultRecord] = Field(default_factory=list)


AnyBenchmarkRecord = Annotated[
    LockstepBenchmarkRecord | SchedulerBenchmarkRecord,
    Field(discriminator="engine"),
]

__all__ = [
    "AnyBenchmarkRecord",
    "BaseCaseRecord",
    "BenchmarkEnvelopeBase",
    "CudaGraphCaptureRecord",
    "CaseKeyRecord",
    "ComparisonResultRecord",
    "DistributionStatsRecord",
    "EfficiencyMetricsRecord",
    "KVCacheProfileRecord",
    "KVOffloadingConfigRecord",
    "LockstepBenchmarkRecord",
    "LockstepCaseRecord",
    "LockstepMetricsRecord",
    "MemoryProfileRecord",
    "ModelMetadataRecord",
    "OffloadingMetricsRecord",
    "PackingInfoRecord",
    "PagedCacheConfigRecord",
    "PagedCacheProfileRecord",
    "PiecewiseCaptureRecord",
    "RequestAggregatedMetricsRecord",
    "SCHEMA_VERSION",
    "ScheduleMetricsRecord",
    "SchedulerBenchmarkRecord",
    "SchedulerCaseRecord",
    "SloMetricsRecord",
    "SloTargetRecord",
    "SpeculativeConfigRecord",
    "SpeculativeMetricsRecord",
]
