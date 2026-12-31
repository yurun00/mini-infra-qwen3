"""Benchmark 结果规约层：单次边界校验、主 Case 提取、指标规格与 Pandas 宽/长表转换。"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, overload

import pandas as pd

from mini_infra.bench.format import format_lengths
from mini_infra.bench.result import (
    LockstepBenchmarkRecord,
    LockstepCaseRecord,
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
    validate_benchmark_record,
)

BenchmarkRecord = LockstepBenchmarkRecord | SchedulerBenchmarkRecord
CaseRecord = LockstepCaseRecord | SchedulerCaseRecord
RecordInput = BenchmarkRecord | dict[str, Any]

_STAT_SUFFIXES: tuple[str, ...] = (
    "median",
    "mean",
    "std",
    "min",
    "p90",
    "p95",
    "p99",
    "max",
)

_CROSS_BOUNDARY_ALIGNMENTS: tuple[tuple[str, str, str], ...] = (
    ("ttft_ms", "lockstep.ttft_ms", "schedule.ttft_ms_p50"),
    ("tpot_ms", "lockstep.tpot_ms", "schedule.decode_tpot_ms_p50"),
)

_SCHEDULER_PROMOTED_KEYS: tuple[str, ...] = (
    "makespan_ms",
    "busy_ms",
    "cache_management_ms",
    "cache_management_fraction",
    "scheduler_ms",
    "queue_ms_p50",
    "queue_ms_p95",
    "queue_ms_p99",
    "initial_remote_kv_wait_ms_p50",
    "initial_remote_kv_wait_ms_p95",
    "initial_remote_kv_wait_ms_p99",
    "prefill_ms_p50",
    "prefill_ms_p95",
    "prefill_ms_p99",
    "ttft_ms_p50",
    "ttft_ms_p95",
    "ttft_ms_p99",
    "end_to_end_ms_p50",
    "end_to_end_ms_p95",
    "end_to_end_ms_p99",
    "decode_tpot_ms_p50",
    "decode_tpot_ms_p95",
    "decode_tpot_ms_p99",
    "itl_ms_p50",
    "itl_ms_p95",
    "itl_ms_p99",
    "itl_ms_max",
    # 迭代调度步数与分块指标：旧记录缺失时列为 NaN，由 wide_to_tidy_df 自动过滤
    "num_prefill_steps",
    "num_decode_steps",
    "num_mixed_steps",
    "max_consecutive_prefill_steps",
    "num_oversize_prefill_steps",
    "num_prefill_chunks",
    "max_prefill_step_tokens",
    "mean_prefill_step_tokens",
    "max_prefill_step_ms",
    "mean_decode_step_ms",
    "mean_mixed_step_ms",
    "host_submit_ms",
    "mean_decode_host_submit_ms",
    "mean_mixed_host_submit_ms",
    "num_computed_prompt_tokens",
    "num_preemptions",
    "num_recomputed_tokens",
    "num_full_cudagraph_steps",
    "num_piecewise_cudagraph_steps",
    "num_eager_steps",
    "cudagraph_padding_efficiency",
    "num_split_kv_decode_steps",
    "mean_decode_num_splits",
)

_PACKING_PROMOTED_KEYS: tuple[str, ...] = (
    "padding_efficiency",
    "slot_utilization",
    "running_capacity_utilization",
)

_SLO_PROMOTED_KEYS: tuple[str, ...] = (
    "attainment_rate",
    "goodput_req_s",
    "goodput_tok_s",
)


@dataclass(frozen=True)
class MetricPlotSpec:
    """单个演化/对比子图的声明式指标规格。"""

    metric_key: str  # 宽表中的统一指标前缀，如 "ttft_ms", "tpot_ms", "itl_ms_p95"
    title: str
    ylabel: str
    scale: float = 1.0  # 数值缩放系数（如利用率 * 100 转为百分比）


# 1. 跨边界共享指标（Lockstep 与 Scheduler 严格同口径对齐：TTFT <-> TTFT P50，
#    TPOT <-> TPOT P50；绝不用 ITL 冒充 TPOT）
SHARED_PLOT_SPECS: tuple[MetricPlotSpec, ...] = (
    MetricPlotSpec("ttft_ms", "TTFT Latency (ms)", "TTFT (ms)"),
    MetricPlotSpec("tpot_ms", "TPOT Latency (ms/token)", "TPOT (ms/token)"),
    MetricPlotSpec(
        "throughput_tok_s",
        "Output Throughput (tokens/s)",
        "Throughput (tokens/s)",
    ),
    MetricPlotSpec(
        "total_throughput_tok_s",
        "Total Throughput (in+out tok/s)",
        "Total Throughput (tok/s)",
    ),
    MetricPlotSpec(
        "throughput_req_s", "Request Throughput (req/s)", "Throughput (req/s)"
    ),
    MetricPlotSpec("e2e_wall_ms", "End-to-End Wall Latency (ms)", "E2E Latency (ms)"),
    MetricPlotSpec(
        "peak_allocated_mb", "Peak Allocated Memory (MiB)", "Peak Memory (MiB)"
    ),
    MetricPlotSpec(
        "peak_live_kv_cache_mb",
        "Peak Live KV Cache Memory (MiB)",
        "KV Cache (MiB)",
    ),
    MetricPlotSpec(
        "slot_utilization",
        "Execution Slot Utilization (%)",
        "Slot Utilization (%)",
        scale=100.0,
    ),
)

# 2. Scheduler 专属指标（仅当待比较记录全部为 scheduler 时显示；ITL P50/P95/Max 独立成排，
#    与面板 #2 的请求级 TPOT P50 明确区分）
SCHEDULER_ONLY_PLOT_SPECS: tuple[MetricPlotSpec, ...] = (
    MetricPlotSpec("makespan_ms", "Schedule Makespan (ms)", "Makespan (ms)"),
    MetricPlotSpec("queue_ms_p95", "Queue Latency P95 (ms)", "Queue P95 (ms)"),
    MetricPlotSpec("ttft_ms_p95", "TTFT P95 Latency (ms)", "TTFT P95 (ms)"),
    MetricPlotSpec(
        "running_capacity_utilization",
        "Running Capacity Utilization (%)",
        "Capacity Utilization (%)",
        scale=100.0,
    ),
    MetricPlotSpec("itl_ms_p50", "ITL P50 Latency (ms/token)", "ITL P50 (ms/token)"),
    MetricPlotSpec("itl_ms_p95", "ITL P95 Latency (ms/token)", "ITL P95 (ms/token)"),
    MetricPlotSpec("itl_ms_max", "ITL Max Latency (ms/token)", "ITL Max (ms/token)"),
    MetricPlotSpec(
        "cache_management_fraction",
        "Cache Management Overhead (% of busy time)",
        "Cache Mgmt Fraction (%)",
        scale=100.0,
    ),
)


def resolve_record_label(rec: RecordInput, custom: str | None = None) -> str:
    """提取完整展示标签（如 `v0.4.0 (continuous batching)*`）。"""
    if custom:
        return custom
    validated = validate_benchmark_record(rec)
    tag = validated.tag or ""
    feat = validated.release_feature
    engine_config = validated.engine_config or ""
    dirty_mark = "*" if validated.git.get("dirty") else ""
    if feat:
        return f"{tag} ({feat}){dirty_mark}"
    if engine_config and tag and engine_config != tag:
        return f"{engine_config} ({tag}){dirty_mark}"
    return f"{engine_config or tag or 'unknown'}{dirty_mark}"


def extract_version_and_tag(rec: BenchmarkRecord) -> tuple[str, str]:
    """拆分简短版本号与对应的特性 Tag 说明（供演化图横轴与图例面板使用）。"""
    version = rec.tag or rec.engine_config or "unknown"
    dirty_mark = "*" if rec.git.get("dirty") else ""
    if rec.release_feature:
        return version, f"{rec.release_feature}{dirty_mark}"
    if rec.engine_config and rec.engine_config != version:
        return version, f"{rec.engine_config}{dirty_mark}"
    return version, f"—{dirty_mark}" if dirty_mark else "—"


@overload
def extract_primary_case(rec: SchedulerBenchmarkRecord) -> SchedulerCaseRecord: ...


@overload
def extract_primary_case(rec: LockstepBenchmarkRecord) -> LockstepCaseRecord: ...


def extract_primary_case(rec: BenchmarkRecord) -> CaseRecord:
    """选取代表性单点剖析 Case：优先含算子剖析数据的 Case，其次优先 medium 规模。"""
    if isinstance(rec, LockstepBenchmarkRecord):
        for case_obj in rec.cases:
            if case_obj.op_latency_breakdown is not None:
                return case_obj
    for case_obj in rec.cases:
        if case_obj.scale == "medium":
            return case_obj
    return rec.cases[len(rec.cases) // 2]


def resolve_plot_specs(records: Sequence[RecordInput]) -> list[MetricPlotSpec]:
    """根据记录集合的 engine 类型解析应绘制的指标面板：

    - 全为 scheduler：将共享 TTFT/TPOT 标明为 P50 分位数，并追加 SCHEDULER_ONLY_PLOT_SPECS
    - 全为 lockstep：SHARED_PLOT_SPECS
    - 跨 lockstep <-> scheduler 边界：SHARED_PLOT_SPECS（标明 TTFT (P50) / TPOT (P50)）
    """
    validated = [validate_benchmark_record(r, require_single_case=True) for r in records]
    engines = {r.engine for r in validated}
    if engines == {"scheduler"}:
        scheduler_shared = [
            MetricPlotSpec("ttft_ms", "TTFT P50 Latency (ms)", "TTFT P50 (ms)"),
            MetricPlotSpec(
                "tpot_ms", "TPOT P50 Latency (ms/token)", "TPOT P50 (ms/token)"
            ),
            *SHARED_PLOT_SPECS[2:],
        ]
        return [*scheduler_shared, *SCHEDULER_ONLY_PLOT_SPECS]
    if engines == {"lockstep"}:
        return list(SHARED_PLOT_SPECS)
    return [
        MetricPlotSpec("ttft_ms", "TTFT (P50) Latency (ms)", "TTFT (ms)"),
        MetricPlotSpec("tpot_ms", "TPOT (P50) Latency (ms/token)", "TPOT (ms/token)"),
        *SHARED_PLOT_SPECS[2:],
    ]


def records_to_wide_df(
    records: Sequence[RecordInput],
    labels: Sequence[str | None] | None = None,
) -> pd.DataFrame:
    """将多个单 Case BenchmarkRecord 转换为跨引擎对齐的 Pandas 宽表。"""
    validated = [validate_benchmark_record(r, require_single_case=True) for r in records]
    if not validated:
        return pd.DataFrame()

    resolved_labels = [
        resolve_record_label(
            rec, labels[rec_idx] if labels and rec_idx < len(labels) else None
        )
        for rec_idx, rec in enumerate(validated)
    ]

    case_rows: list[dict[str, Any]] = []
    order_idx = 0
    for release_idx, (rec, label) in enumerate(zip(validated, resolved_labels)):
        for case_obj in rec.cases:
            case_rows.append(
                _build_case_row_dict(
                    rec,
                    case_obj,
                    order_idx=order_idx,
                    release_idx=release_idx,
                    label=label,
                )
            )
            order_idx += 1

    wide_df = pd.json_normalize(case_rows)
    promoted_cols = _promote_metric_columns(wide_df)
    return pd.concat([wide_df, pd.DataFrame(promoted_cols, index=wide_df.index)], axis=1)


def wide_to_tidy_df(
    wide_df: pd.DataFrame,
    specs: Sequence[MetricPlotSpec],
) -> pd.DataFrame:
    """将宽表按指定的 MetricPlotSpec 列表转换为 Tidy 长表。"""
    if wide_df.empty or not specs:
        return pd.DataFrame()

    spec_by_key = {s.metric_key: s for s in specs}
    valid_keys = [
        s.metric_key for s in specs if f"{s.metric_key}.median" in wide_df.columns
    ]
    if not valid_keys:
        return pd.DataFrame()

    id_vars = [
        "order_idx",
        "release_idx",
        "label",
        "tag",
        "scale",
        "engine",
        "workload_desc",
    ]
    median_cols = {f"{k}.median": k for k in valid_keys}
    std_cols = {f"{k}.std": k for k in valid_keys if f"{k}.std" in wide_df.columns}

    melted_median = wide_df[id_vars + list(median_cols.keys())].melt(
        id_vars=id_vars,
        value_vars=list(median_cols.keys()),
        var_name="metric_col",
        value_name="median",
    )
    melted_median["metric_key"] = melted_median["metric_col"].map(median_cols)
    melted_median = melted_median.drop(columns=["metric_col"])

    if std_cols:
        melted_std = wide_df[["order_idx", *std_cols.keys()]].melt(
            id_vars=["order_idx"],
            value_vars=list(std_cols.keys()),
            var_name="metric_col",
            value_name="std",
        )
        melted_std["metric_key"] = melted_std["metric_col"].map(std_cols)
        melted_std = melted_std.drop(columns=["metric_col"])
        tidy = melted_median.merge(melted_std, on=["order_idx", "metric_key"], how="left")
        tidy["std"] = tidy["std"].fillna(0.0)
    else:
        tidy = melted_median
        tidy["std"] = 0.0

    tidy["unit_scale"] = tidy["metric_key"].map(lambda k: spec_by_key[k].scale)
    tidy["median"] *= tidy["unit_scale"]
    tidy["std"] *= tidy["unit_scale"]
    tidy["title"] = tidy["metric_key"].map(lambda k: spec_by_key[k].title)
    tidy["ylabel"] = tidy["metric_key"].map(lambda k: spec_by_key[k].ylabel)

    return tidy.dropna(subset=["median"]).reset_index(drop=True)


# ============================================================================
# 内部辅助函数：单行元数据扁平化与跨引擎指标列提升
# ============================================================================


def _extract_correctness_summary(
    corr: dict[str, Any],
) -> tuple[bool | None, float | None]:
    if "passed" in corr:
        return corr.get("passed"), corr.get("match_ratio")
    sub_passes = [v.get("passed") for v in corr.values() if isinstance(v, dict)]
    sub_ratios = [
        v.get("match_ratio")
        for v in corr.values()
        if isinstance(v, dict) and v.get("match_ratio") is not None
    ]
    is_passed = all(sub_passes) if sub_passes else None
    min_ratio = min(sub_ratios) if sub_ratios else None
    return is_passed, min_ratio


def _build_case_row_dict(
    rec: BenchmarkRecord,
    case_obj: CaseRecord,
    *,
    order_idx: int,
    release_idx: int,
    label: str,
) -> dict[str, Any]:
    row = case_obj.model_dump(
        exclude={"repeat_samples", "sample_event_trace"},
        exclude_none=True,
    )
    # "order_idx" / "release_idx" 是绘图端冻结的列名契约（规则 §七），下游模块直接读取。
    row["order_idx"] = order_idx
    row["release_idx"] = release_idx
    row["label"] = label
    row["tag"] = rec.tag
    row["scale"] = case_obj.scale or "medium"
    row["seed"] = case_obj.seed
    row["engine"] = rec.engine
    row["commit"] = rec.git.get("commit", "n/a")
    row["gpu"] = rec.env.get("gpu", "Unknown GPU")
    row["model"] = rec.model.model
    row["prompt_len_str"] = format_lengths(case_obj.prompt_len)
    row["max_new_tokens_str"] = format_lengths(case_obj.max_new_tokens)
    row["workload_desc"] = (
        f"scale={row['scale']}, reqs={case_obj.num_total_requests}, "
        f"prompt={row['prompt_len_str']}, out={row['max_new_tokens_str']}"
    )
    corr_passed, corr_ratio = _extract_correctness_summary(rec.correctness)
    row["correctness_passed"] = corr_passed
    row["correctness_match_ratio"] = corr_ratio
    return row


def _promote_metric_columns(wide_df: pd.DataFrame) -> dict[str, Any]:
    extra_cols: dict[str, Any] = {}

    # 1. 跨边界共享指标对齐（Lockstep <-> Scheduler）
    for target_prefix, lock_prefix, sched_prefix in _CROSS_BOUNDARY_ALIGNMENTS:
        for stat in _STAT_SUFFIXES:
            target_col = f"{target_prefix}.{stat}"
            lock_col = f"{lock_prefix}.{stat}"
            sched_col = f"{sched_prefix}.{stat}"
            has_lock = lock_col in wide_df.columns
            has_sched = sched_col in wide_df.columns
            if has_lock and has_sched:
                extra_cols[target_col] = wide_df[lock_col].combine_first(
                    wide_df[sched_col]
                )
            elif has_lock:
                extra_cols[target_col] = wide_df[lock_col]
            elif has_sched:
                extra_cols[target_col] = wide_df[sched_col]

    # 2. 将嵌套的 schedule.* / packing.* / slo_metrics.* 提升至顶层供 MetricPlotSpec 索引
    for section, keys in (
        ("schedule", _SCHEDULER_PROMOTED_KEYS),
        ("packing", _PACKING_PROMOTED_KEYS),
        ("slo_metrics", _SLO_PROMOTED_KEYS),
    ):
        for key in keys:
            for stat in _STAT_SUFFIXES:
                src_col = f"{section}.{key}.{stat}"
                if src_col in wide_df.columns:
                    extra_cols[f"{key}.{stat}"] = wide_df[src_col]

    # 3. 标量显存指标转分布列 & 单请求无 packing 时的 slot_utilization 默认回退
    for dst_prefix, src_col in (
        ("peak_allocated_mb", "memory.peak_allocated_mb"),
        ("peak_live_kv_cache_mb", "memory.kv_cache.peak_live_kv_cache_mb"),
    ):
        if src_col in wide_df.columns:
            extra_cols[f"{dst_prefix}.median"] = wide_df[src_col]
            extra_cols[f"{dst_prefix}.std"] = 0.0

    for stat, default_val in (("median", 1.0), ("std", 0.0)):
        col_name = f"slot_utilization.{stat}"
        if col_name in extra_cols:
            extra_cols[col_name] = extra_cols[col_name].fillna(default_val)
        else:
            extra_cols[col_name] = pd.Series(
                default_val, index=wide_df.index, dtype=float
            )

    return extra_cols


__all__ = [
    "BenchmarkRecord",
    "CaseRecord",
    "MetricPlotSpec",
    "RecordInput",
    "SCHEDULER_ONLY_PLOT_SPECS",
    "SHARED_PLOT_SPECS",
    "extract_primary_case",
    "extract_version_and_tag",
    "records_to_wide_df",
    "resolve_plot_specs",
    "resolve_record_label",
    "wide_to_tidy_df",
]
