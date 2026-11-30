"""推理与 Serving 执行引擎域：包含配置、分词、预处理、调度主循环、Paged 调度后端与结果度量。"""

from mini_infra.core import (
    BatchingPolicy,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    KVCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    SchedulerConfig,
    TokenBudgetConfig,
)
from mini_infra.engine.config import (
    BatchingMethod,
    EngineConfig,
    FeatureFlag,
    validate_engine_config,
)
from mini_infra.engine.dispatch import run_scheduler
from mini_infra.engine.metrics import (
    BatchScheduleInfo,
    ExecutionMetrics,
    GenerationTrace,
    KVCacheProfile,
    MemoryProfile,
    PagedCacheProfile,
    RequestAggregatedMetrics,
    ScheduleEvent,
    ScheduleMetrics,
    build_memory_profile,
    compute_execution_metrics,
    compute_request_aggregated_metrics,
    summarize_schedule,
)
from mini_infra.engine.preprocessing import (
    normalize_budgets,
    normalize_token_sequences,
)
from mini_infra.engine.results import (
    GenerationResult,
    ScheduleResult,
    pad_output_tokens,
)
from mini_infra.engine.scheduler_loop import run_schedule_loop
from mini_infra.engine.tokenizer import (
    PRE_TOKEN_PATTERN,
    Qwen3Tokenizer,
)

__all__ = [
    "BatchScheduleInfo",
    "BatchingMethod",
    "BatchingPolicy",
    "ChunkedPrefillConfig",
    "DenseCacheConfig",
    "EngineConfig",
    "ExecutionMetrics",
    "FeatureFlag",
    "GenerationResult",
    "GenerationTrace",
    "KVCacheConfig",
    "KVCacheProfile",
    "MemoryProfile",
    "NoCacheConfig",
    "PRE_TOKEN_PATTERN",
    "PagedCacheConfig",
    "PagedCacheProfile",
    "PrefillFirstConfig",
    "Qwen3Tokenizer",
    "RequestAggregatedMetrics",
    "ScheduleEvent",
    "ScheduleMetrics",
    "ScheduleResult",
    "SchedulerConfig",
    "TokenBudgetConfig",
    "build_memory_profile",
    "compute_execution_metrics",
    "compute_request_aggregated_metrics",
    "normalize_budgets",
    "normalize_token_sequences",
    "pad_output_tokens",
    "run_schedule_loop",
    "run_scheduler",
    "summarize_schedule",
    "validate_engine_config",
]
