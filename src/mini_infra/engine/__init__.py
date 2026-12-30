"""推理与 Serving 执行引擎域：包含分词、预处理、EngineCore 主循环与结果度量。"""

from mini_infra.engine.dispatch import (
    create_engine_core,
    run_scheduler,
)
from mini_infra.engine.engine_core import EngineCore, EngineLayout
from mini_infra.engine.metrics import (
    BatchScheduleInfo,
    CudaGraphCaptureProfile,
    ExecutionMetrics,
    GenerationTrace,
    KVCacheProfile,
    MemoryProfile,
    OffloadingMetrics,
    PagedCacheProfile,
    PiecewiseCaptureProfile,
    RequestAggregatedMetrics,
    RequestVerifyEvent,
    ScheduleEvent,
    ScheduleMetrics,
    SpeculativeMetrics,
    build_memory_profile,
    build_offloading_metrics,
    build_speculative_metrics,
    compute_execution_metrics,
    compute_host_submit_reduction,
    compute_request_aggregated_metrics,
    estimate_capture_break_even_decode_steps,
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
from mini_infra.engine.tokenizer import (
    PRE_TOKEN_PATTERN,
    Qwen3Tokenizer,
)

__all__ = [
    "PRE_TOKEN_PATTERN",
    "BatchScheduleInfo",
    "CudaGraphCaptureProfile",
    "EngineCore",
    "EngineLayout",
    "ExecutionMetrics",
    "GenerationResult",
    "GenerationTrace",
    "KVCacheProfile",
    "MemoryProfile",
    "OffloadingMetrics",
    "PagedCacheProfile",
    "PiecewiseCaptureProfile",
    "Qwen3Tokenizer",
    "RequestAggregatedMetrics",
    "RequestVerifyEvent",
    "ScheduleEvent",
    "ScheduleMetrics",
    "ScheduleResult",
    "SpeculativeMetrics",
    "build_memory_profile",
    "build_offloading_metrics",
    "build_speculative_metrics",
    "compute_execution_metrics",
    "compute_host_submit_reduction",
    "compute_request_aggregated_metrics",
    "create_engine_core",
    "estimate_capture_break_even_decode_steps",
    "normalize_budgets",
    "normalize_token_sequences",
    "pad_output_tokens",
    "run_scheduler",
    "summarize_schedule",
]
