"""评测结果层内部共享指标聚合辅助（供 LockstepCaseResult 与 SchedulerCaseResult 复
用）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import fields
from typing import Any

from mini_infra.bench.stats import DistributionStats
from mini_infra.engine.metrics import BatchScheduleInfo, ExecutionMetrics


def aggregate_distribution_fields(
    metric_cls: type[Any],
    samples: Sequence[Any],
    *,
    overrides: Mapping[str, object] | None = None,
    optional_fields: Collection[str] = (),
    default_fields: Collection[str] = (),
) -> dict[str, Any]:
    """将多轮同构 dataclass 样本的标量字段批量聚合为 DistributionStats kwargs。

    - overrides：非分布字段或特殊聚合字段（静态元信息、逐位元组、取峰值）的显式映射；
    - optional_fields：可为 None 的标量字段，仅收集非 None 样本聚合（全空时为 None）；
    - default_fields：跳过并沿用 dataclass 默认值的字段（如 request_verify_events）。
    """
    resolved_overrides = dict(overrides) if overrides is not None else {}
    optional_set = frozenset(optional_fields)
    default_set = frozenset(default_fields)
    declared_names = {f.name for f in fields(metric_cls)}
    unknown = (set(resolved_overrides) | optional_set | default_set) - declared_names
    if unknown:
        raise ValueError(f"{metric_cls.__name__} 存在未声明字段: {sorted(unknown)}")

    kwargs: dict[str, Any] = dict(resolved_overrides)
    for f in fields(metric_cls):
        name = f.name
        if name in kwargs or name in default_set:
            continue
        if name in optional_set:
            values = [v for s in samples if (v := getattr(s, name)) is not None]
            kwargs[name] = DistributionStats.from_samples(values) if values else None
        else:
            kwargs[name] = DistributionStats.from_samples(
                [getattr(s, name) for s in samples]
            )
    return kwargs


def aggregate_execution_metrics(
    samples: Sequence[ExecutionMetrics[float]],
) -> ExecutionMetrics[DistributionStats]:
    """将多轮测量的 ExecutionMetrics[float] 样本汇总为 DistributionStats 分布。"""
    gpu_ratios = [m.gpu_time_ratio for m in samples]
    gpu_ratio_stat = (
        DistributionStats.from_samples([v for v in gpu_ratios if v is not None])
        if all(v is not None for v in gpu_ratios)
        else None
    )
    return ExecutionMetrics(
        **aggregate_distribution_fields(
            ExecutionMetrics,
            samples,
            overrides={"gpu_time_ratio": gpu_ratio_stat},
        )
    )


def aggregate_batch_schedule_info(
    batch_infos: Sequence[BatchScheduleInfo[float]],
) -> BatchScheduleInfo[DistributionStats] | None:
    """将多轮测量的 BatchScheduleInfo[float] 样本汇总为 DistributionStats 分布。"""
    if not batch_infos:
        return None
    return BatchScheduleInfo(
        **aggregate_distribution_fields(
            BatchScheduleInfo,
            batch_infos,
            optional_fields=("running_capacity_utilization",),
        )
    )


__all__ = [
    "aggregate_batch_schedule_info",
    "aggregate_distribution_fields",
    "aggregate_execution_metrics",
]
