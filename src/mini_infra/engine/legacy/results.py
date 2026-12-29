"""② engine 层历史对照结果与指标容器（归属 ② engine 协调层）：承载 Lockstep 指标、结果及串
行合并归约逻辑。"""

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from mini_infra.core.types import SequenceOutput
from mini_infra.engine.metrics import (
    ExecutionMetrics,
    GenerationTrace,
    KVCacheProfile,
    MemoryProfile,
    summarize_repeated_paged_cache_profiles,
)
from mini_infra.engine.results import GenerationResult
from mini_infra.profiling import merge_op_latency_breakdowns
from mini_infra.utils import percentile

_MetricT = TypeVar("_MetricT")

MergeFunc = Literal["sum", "mean", "max", "min"] | Callable[[Sequence[float]], float]


def _serialize_metric(val: object) -> object:
    to_dict = getattr(val, "to_dict", None)
    return to_dict() if callable(to_dict) else val


@dataclass(frozen=True)
class LockstepMetrics(Generic[_MetricT]):
    """齐步（Lockstep / 串行）专属的按步统计延迟指标（Step 0 Prefill TTFT 与 Decode
    TPOT）。"""

    ttft_ms: _MetricT
    mean_tpot_ms: _MetricT
    p50_tpot_ms: _MetricT
    p95_tpot_ms: _MetricT

    def to_dict(self) -> dict[str, object]:
        return {
            "ttft_ms": _serialize_metric(self.ttft_ms),
            "tpot_ms": _serialize_metric(self.mean_tpot_ms),
            "p50_tpot_ms": _serialize_metric(self.p50_tpot_ms),
            "p95_tpot_ms": _serialize_metric(self.p95_tpot_ms),
        }


def compute_lockstep_metrics(
    step_latencies_ms: Sequence[float],
) -> LockstepMetrics[float]:
    """由齐步迭代的逐步耗时序列计算单波次 TTFT 与 Decode TPOT 统计指标。"""
    decode_latencies = list(step_latencies_ms[1:]) if len(step_latencies_ms) > 1 else []
    ttft_ms = step_latencies_ms[0] if step_latencies_ms else 0.0
    mean_tpot_ms = (
        (sum(decode_latencies) / len(decode_latencies)) if decode_latencies else 0.0
    )
    return LockstepMetrics(
        ttft_ms=ttft_ms,
        mean_tpot_ms=mean_tpot_ms,
        p50_tpot_ms=percentile(decode_latencies, 50),
        p95_tpot_ms=percentile(decode_latencies, 95),
    )


@dataclass(frozen=True)
class LockstepResult(GenerationResult):
    """齐步（Lockstep）与串行基线运行的不可变结果容器，扩展单波次按步延迟指标。"""

    lockstep_metrics: LockstepMetrics[float] = field(kw_only=True)


def _resolve_merge_fn(func: MergeFunc) -> Callable[[Sequence[float]], float]:
    """将合并归约函数名称或可调用对象解析为标准 Callable。"""
    if callable(func):
        return func
    func_str = func.lower()
    if func_str == "sum":
        return sum
    if func_str == "mean":
        return lambda vals: statistics.fmean(vals) if vals else 0.0
    if func_str == "max":
        return lambda vals: max(vals) if vals else 0.0
    if func_str == "min":
        return lambda vals: min(vals) if vals else 0.0
    raise ValueError(
        f"Unsupported merge function: {func!r}. Expected 'sum', 'mean', 'max', 'min', or callable."
    )


@dataclass(frozen=True)
class SerialMergeOptions:
    """串行 LockstepResult 合并归约策略配置。自定义字段覆盖能力专供测试使用（Test-only）。

    支持双层配置：
    - 域级默认归约：metrics（ExecutionMetrics）、lockstep_metrics（LockstepMetrics）、
      memory（MemoryProfile）。
    - 细粒度字段覆盖：可针对特定字段覆盖所属域的默认归约函数。
    """

    # infra-legacy: v0.1~v0.2 受控历史基准以逐请求 mean 记录串行 e2e_wall_ms /
    # e2e_model_ms，保持基线可对照性
    metrics: MergeFunc = "mean"
    lockstep_metrics: MergeFunc = "mean"
    memory: MergeFunc = "max"

    e2e_wall_ms: MergeFunc | None = None
    e2e_model_ms: MergeFunc | None = None
    throughput_tok_s: MergeFunc | None = None
    throughput_req_s: MergeFunc | None = None
    effective_prompt_tok_s: MergeFunc | None = None
    padded_prompt_tok_s: MergeFunc | None = None
    total_throughput_tok_s: MergeFunc | None = None

    ttft_ms: MergeFunc | None = None
    mean_tpot_ms: MergeFunc | None = None
    p50_tpot_ms: MergeFunc | None = None
    p95_tpot_ms: MergeFunc | None = None

    baseline_mb: MergeFunc | None = None
    prefill_mb: MergeFunc | None = None
    peak_allocated_mb: MergeFunc | None = None
    peak_reserved_mb: MergeFunc | None = None
    peak_live_kv_cache_mb: MergeFunc | None = None

    def _get_merge_fn(
        self, domain: str, field_name: str | None = None
    ) -> Callable[[Sequence[float]], float]:
        """按优先级解析归约函数：特定字段覆盖 > 域级默认。"""
        if field_name and hasattr(self, field_name):
            override = getattr(self, field_name)
            if override is not None:
                return _resolve_merge_fn(override)
        domain_default = getattr(self, domain, "mean")
        return _resolve_merge_fn(domain_default)


def merge_serial_generation_results(
    results: Sequence[LockstepResult],
    options: SerialMergeOptions | None = None,
) -> LockstepResult:
    """将串行逐条执行的多个 LockstepResult 合并为单个多请求 LockstepResult。"""
    if not results:
        raise ValueError("results 不能为空")
    if options is None:
        options = SerialMergeOptions()

    sequences: list[SequenceOutput] = []
    next_request_idx = 0
    for res in results:
        for seq in res.sequences:
            sequences.append(
                SequenceOutput(
                    request_idx=next_request_idx,
                    token_ids=seq.token_ids,
                    prompt_len=seq.prompt_len,
                    output_len=seq.output_len,
                    finish_reason=seq.finish_reason,
                    completion_step=seq.completion_step,
                    initial_prefix_cache_hit_tokens=seq.initial_prefix_cache_hit_tokens,
                )
            )
            next_request_idx += 1

    total_requests = len(sequences)
    step_latencies = [x for res in results for x in res.trace.step_latencies_ms]
    num_active_tokens = [
        x for res in results for x in res.trace.num_active_tokens_per_step
    ]

    has_cuda = any(r.metrics.gpu_time_ratio is not None for r in results)
    total_model_ms = sum(r.metrics.e2e_model_ms for r in results)
    total_wall_ms = sum(r.metrics.e2e_wall_ms for r in results)
    gpu_time_ratio = (
        min(1.0, total_model_ms / total_wall_ms)
        if (has_cuda and total_wall_ms > 0)
        else None
    )

    metrics: ExecutionMetrics[float] = ExecutionMetrics(
        e2e_wall_ms=options._get_merge_fn("metrics", "e2e_wall_ms")(
            [r.metrics.e2e_wall_ms for r in results]
        ),
        e2e_model_ms=options._get_merge_fn("metrics", "e2e_model_ms")(
            [r.metrics.e2e_model_ms for r in results]
        ),
        throughput_tok_s=options._get_merge_fn("metrics", "throughput_tok_s")(
            [r.metrics.throughput_tok_s for r in results]
        ),
        throughput_req_s=options._get_merge_fn("metrics", "throughput_req_s")(
            [r.metrics.throughput_req_s for r in results]
        ),
        effective_prompt_tok_s=options._get_merge_fn("metrics", "effective_prompt_tok_s")(
            [r.metrics.effective_prompt_tok_s for r in results]
        ),
        padded_prompt_tok_s=options._get_merge_fn("metrics", "padded_prompt_tok_s")(
            [r.metrics.padded_prompt_tok_s for r in results]
        ),
        total_throughput_tok_s=options._get_merge_fn("metrics", "total_throughput_tok_s")(
            [r.metrics.total_throughput_tok_s for r in results]
        ),
        gpu_time_ratio=gpu_time_ratio,
    )
    lockstep_metrics: LockstepMetrics[float] = LockstepMetrics(
        ttft_ms=options._get_merge_fn("lockstep_metrics", "ttft_ms")(
            [r.lockstep_metrics.ttft_ms for r in results]
        ),
        mean_tpot_ms=options._get_merge_fn("lockstep_metrics", "mean_tpot_ms")(
            [r.lockstep_metrics.mean_tpot_ms for r in results]
        ),
        p50_tpot_ms=options._get_merge_fn("lockstep_metrics", "p50_tpot_ms")(
            [r.lockstep_metrics.p50_tpot_ms for r in results]
        ),
        p95_tpot_ms=options._get_merge_fn("lockstep_metrics", "p95_tpot_ms")(
            [r.lockstep_metrics.p95_tpot_ms for r in results]
        ),
    )

    baseline_mb_fn = options._get_merge_fn("memory", "baseline_mb")
    prefill_mb_fn = options._get_merge_fn("memory", "prefill_mb")
    peak_allocated_mb_fn = options._get_merge_fn("memory", "peak_allocated_mb")
    peak_reserved_mb_fn = options._get_merge_fn("memory", "peak_reserved_mb")
    peak_live_kv_cache_mb_fn = options._get_merge_fn("memory", "peak_live_kv_cache_mb")
    prefill_vals = [
        r.memory.prefill_mb for r in results if r.memory.prefill_mb is not None
    ]

    memory = MemoryProfile(
        baseline_mb=baseline_mb_fn([r.memory.baseline_mb for r in results]),
        prefill_mb=prefill_mb_fn(prefill_vals) if prefill_vals else None,
        peak_allocated_mb=peak_allocated_mb_fn(
            [r.memory.peak_allocated_mb for r in results]
        ),
        peak_reserved_mb=peak_reserved_mb_fn(
            [r.memory.peak_reserved_mb for r in results]
        ),
        kv_cache=KVCacheProfile(
            peak_live_kv_cache_mb=peak_live_kv_cache_mb_fn(
                [r.memory.kv_cache.peak_live_kv_cache_mb for r in results]
            ),
            peak_kv_cache_pool_mb=max(
                r.memory.kv_cache.peak_kv_cache_pool_mb for r in results
            ),
            cache_realign_moved_bytes=sum(
                r.memory.kv_cache.cache_realign_moved_bytes for r in results
            ),
            accessed_kv_cache_tokens=sum(
                r.memory.kv_cache.accessed_kv_cache_tokens for r in results
            ),
            paged_cache=summarize_repeated_paged_cache_profiles(
                [
                    r.memory.kv_cache.paged_cache
                    for r in results
                    if r.memory.kv_cache.paged_cache is not None
                ]
            ),
        ),
    )

    op_breakdowns = [r.op_breakdown for r in results if r.op_breakdown is not None]
    op_breakdown = merge_op_latency_breakdowns(op_breakdowns)

    trace = GenerationTrace(
        step_latencies_ms=step_latencies,
        num_active_tokens_per_step=num_active_tokens,
        logits_trace=None,
    )
    first_token_logits = (
        tuple(
            logits
            for r in results
            if r.first_token_logits is not None
            for logits in r.first_token_logits
        )
        if all(r.first_token_logits is not None for r in results)
        else None
    )

    return LockstepResult(
        sequences=sequences,
        metrics=metrics,
        lockstep_metrics=lockstep_metrics,
        memory=memory,
        trace=trace,
        batch_size=total_requests,
        op_breakdown=op_breakdown,
        batch_info=None,
        first_token_logits=first_token_logits,
    )


__all__ = [
    "LockstepMetrics",
    "LockstepResult",
    "MergeFunc",
    "SerialMergeOptions",
    "compute_lockstep_metrics",
    "merge_serial_generation_results",
]
