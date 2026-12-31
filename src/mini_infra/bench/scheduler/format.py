"""队列调度器（Scheduler）基准测试终端展示与表格格式化（format.py）。"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mini_infra.bench.scheduler.results import SchedulerCaseResult


def _abbreviate_suite_name(name: str) -> str:
    """提取 suite name 各词前 3 个字符缩写，保留 '-' 分隔符（如 dense-vs-paged-throughput
    -> den-vs-pag-thr）。"""
    if not name:
        return ""
    parts = [p for p in name.replace("_", "-").split("-") if p]
    return "-".join(p if p.isdigit() else p[:3] for p in parts)


@dataclass(frozen=True)
class _ColumnSpec:
    """终端表格单列声明（表头、渲染函数与对齐方式统一收口）。"""

    header: str
    render: Callable[[SchedulerCaseResult, str], str]
    is_left_aligned: bool = False


def _short_draft_model(res: SchedulerCaseResult) -> str:
    if res.key.draft_model is None:
        return "-"
    return res.key.draft_model.rstrip("/").rsplit("/", 1)[-1]


_BASE_COLUMNS: tuple[_ColumnSpec, ...] = (
    _ColumnSpec("suite", lambda _r, s: _abbreviate_suite_name(s), is_left_aligned=True),
    _ColumnSpec(
        "workload_id", lambda r, _s: r.key.abbreviated_workload_id, is_left_aligned=True
    ),
    _ColumnSpec(
        "engine_config",
        lambda r, _s: r.key.abbreviated_engine_config,
        is_left_aligned=True,
    ),
    _ColumnSpec("max_running_requests", lambda r, _s: str(r.key.max_running_requests)),
    _ColumnSpec(
        "block_size",
        lambda r, _s: str(r.key.block_size) if r.key.block_size is not None else "",
    ),
    _ColumnSpec(
        "token_budget",
        lambda r, _s: str(r.key.token_budget) if r.key.token_budget is not None else "",
    ),
    _ColumnSpec(
        "makespan_ms_mean", lambda r, _s: f"{r.schedule_metrics.makespan_ms.mean:.3f}"
    ),
    _ColumnSpec(
        "throughput_req_s_mean", lambda r, _s: f"{r.metrics.throughput_req_s.mean:.3f}"
    ),
    _ColumnSpec(
        "throughput_tok_s_mean", lambda r, _s: f"{r.metrics.throughput_tok_s.mean:.3f}"
    ),
    _ColumnSpec(
        "slot_utilization_mean",
        lambda r, _s: (
            f"{(r.packing.slot_utilization.mean if r.packing is not None else 0.0) * 100:.2f}%"
        ),
    ),
    _ColumnSpec(
        "ttft_ms_p95_mean", lambda r, _s: f"{r.schedule_metrics.ttft_ms_p95.mean:.3f}"
    ),
    _ColumnSpec(
        "itl_ms_p95_mean", lambda r, _s: f"{r.schedule_metrics.itl_ms_p95.mean:.3f}"
    ),
    _ColumnSpec(
        "itl_ms_max_mean", lambda r, _s: f"{r.schedule_metrics.itl_ms_max.mean:.3f}"
    ),
    _ColumnSpec(
        "max_consecutive_prefill_steps",
        lambda r, _s: f"{r.schedule_metrics.max_consecutive_prefill_steps.median:.0f}",
    ),
    _ColumnSpec(
        "cache_management_fraction_mean",
        lambda r, _s: f"{r.schedule_metrics.cache_management_fraction.mean * 100:.2f}%",
    ),
    _ColumnSpec(
        "peak_kv_cache_pool_mb",
        lambda r, _s: f"{r.memory.kv_cache.peak_kv_cache_pool_mb:.2f}",
    ),
    _ColumnSpec(
        "accessed_kv_cache_tokens",
        lambda r, _s: str(r.memory.kv_cache.accessed_kv_cache_tokens),
    ),
)

_SPECULATIVE_COLUMNS: tuple[_ColumnSpec, ...] = (
    _ColumnSpec("draft_model", lambda r, _s: _short_draft_model(r)),
    _ColumnSpec(
        "spec_k",
        lambda r, _s: (
            str(r.key.num_speculative_tokens)
            if r.key.num_speculative_tokens is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "decode_tpot_ms_p50_mean",
        lambda r, _s: f"{r.schedule_metrics.decode_tpot_ms_p50.mean:.3f}",
    ),
    _ColumnSpec(
        "acceptance_rate",
        lambda r, _s: (
            f"{r.speculative_metrics.acceptance_rate.mean * 100:.1f}%"
            if r.speculative_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "mean_acc_len",
        lambda r, _s: (
            f"{r.speculative_metrics.mean_acceptance_length.mean:.2f}"
            if r.speculative_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "draft_model_ms_mean",
        lambda r, _s: (
            f"{r.speculative_metrics.draft_model_ms.mean:.3f}"
            if r.speculative_metrics is not None
            else "-"
        ),
    ),
)


_OFFLOADING_COLUMNS: tuple[_ColumnSpec, ...] = (
    _ColumnSpec(
        "cpu_blocks",
        lambda r, _s: (
            str(r.key.kv_offload_cpu_blocks)
            if r.key.kv_offload_cpu_blocks is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "l2_hit_rate",
        lambda r, _s: (
            f"{r.offloading_metrics.offload_hit_rate.mean * 100:.1f}%"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "loaded_blk",
        lambda r, _s: (
            f"{r.offloading_metrics.num_loaded_blocks.mean:.1f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "stored_blk",
        lambda r, _s: (
            f"{r.offloading_metrics.num_stored_blocks.mean:.1f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "load_gb_s",
        lambda r, _s: (
            f"{r.offloading_metrics.load_gb_per_s.mean:.2f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "store_gb_s",
        lambda r, _s: (
            f"{r.offloading_metrics.store_gb_per_s.mean:.2f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "wait_ms",
        lambda r, _s: (
            f"{r.offloading_metrics.transfer_wait_ms.mean:.2f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "hidden_pct",
        lambda r, _s: (
            f"{r.offloading_metrics.hidden_transfer_ratio.mean * 100:.1f}%"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "overlapped",
        lambda r, _s: (
            f"{r.offloading_metrics.num_overlapped_steps.mean:.1f}"
            if r.offloading_metrics is not None
            else "-"
        ),
    ),
)


_SLO_COLUMNS: tuple[_ColumnSpec, ...] = (
    _ColumnSpec(
        "slo_attainment",
        lambda r, _s: (
            f"{r.slo_metrics.attainment_rate.mean * 100:.1f}%"
            if r.slo_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "goodput_req_s",
        lambda r, _s: (
            f"{r.slo_metrics.goodput_req_s.mean:.2f}"
            if r.slo_metrics is not None
            else "-"
        ),
    ),
    _ColumnSpec(
        "goodput_tok_s",
        lambda r, _s: (
            f"{r.slo_metrics.goodput_tok_s.mean:.1f}"
            if r.slo_metrics is not None
            else "-"
        ),
    ),
)


def format_table(
    case_results: Sequence[SchedulerCaseResult], suite_name: str = "custom"
) -> str:
    """将 Scheduler 用例结果列表格式化为列对齐的终端展示表格。"""
    has_speculative = any(res.speculative_metrics is not None for res in case_results)
    has_offloading = any(res.offloading_metrics is not None for res in case_results)
    has_slo = any(res.slo_metrics is not None for res in case_results)
    columns: list[_ColumnSpec] = list(_BASE_COLUMNS)
    if has_speculative:
        columns.extend(_SPECULATIVE_COLUMNS)
    if has_offloading:
        columns.extend(_OFFLOADING_COLUMNS)
    if has_slo:
        columns.extend(_SLO_COLUMNS)
    header = [col.header for col in columns]
    rows = [[col.render(res, suite_name) for col in columns] for res in case_results]
    all_rows = [header, *rows]
    col_widths = [max(len(row[i]) for row in all_rows) for i in range(len(columns))]

    def align(cell: str, col_idx: int) -> str:
        return (
            cell.ljust(col_widths[col_idx])
            if columns[col_idx].is_left_aligned
            else cell.rjust(col_widths[col_idx])
        )

    header_line = " | ".join(align(h, i) for i, h in enumerate(header))
    sep_line = "-+-".join("-" * w for w in col_widths)
    data_lines = [" | ".join(align(val, i) for i, val in enumerate(r)) for r in rows]
    return "\n".join([header_line, sep_line, *data_lines])


__all__ = [
    "format_table",
]
