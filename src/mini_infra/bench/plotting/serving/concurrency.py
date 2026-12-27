"""Concurrency（max_running_requests / mrr）扫描与多系列前沿对比可视化。

提供两条显式分工的链路（零 axis="auto"、零 is_single 混杂）：
- 单系列（`bench plot serving concurrency`）：全分位 Pareto + 完整硬件/队列/ITL 诊断；
- 多系列对比（`bench plot serving compare-concurrency`）：多策略或多文件叠加前沿，
  并在每条 Pareto 曲线的各采样点上显式保留 `mrr=X` 标记。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mini_infra.bench.plotting._style import import_pyplot, save_figure, style_axis
from mini_infra.bench.plotting.serving._common import (
    PCT_STYLES,
    SERIES_MARKERS,
    SERIES_PALETTE,
    PercentileChoice,
    ServingPoint,
    ServingSeries,
    annotate_pareto_points_multi,
    annotate_pareto_points_single,
    build_serving_point,
    compute_offered_qps,
    extract_grouped_series,
    extract_suite_spec_sections,
    extract_total_vram_mb,
    format_serving_subtitle,
    plot_compare_efficiency_and_memory,
    plot_compare_goodput_and_slo,
    plot_compare_latency_panel,
    plot_compare_throughput_and_e2e,
    plot_single_efficiency_and_memory,
    plot_single_goodput_and_slo,
    plot_single_latency_panel,
    plot_single_throughput_and_e2e,
    render_serving_report_markdown,
    resolve_suite_title_prefix,
    shared_slo_target,
    strip_mrr_token,
    validate_compare_records_compatibility,
    validate_scheduler_record,
    validate_scheduler_records,
)
from mini_infra.bench.plotting.tidy import RecordInput
from mini_infra.bench.result.schema import (
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_CONCURRENCY_XLABEL = "Concurrency (max_running_requests / mrr)"


def _build_concurrency_point(case_obj: SchedulerCaseRecord) -> ServingPoint:
    mrr = case_obj.max_running_requests
    return build_serving_point(
        case_obj,
        load_value=float(mrr),
        load_label=f"mrr={mrr}",
        offered_qps=compute_offered_qps(case_obj),
    )


def _format_mrr_range(series_list: Sequence[ServingSeries]) -> str:
    mrrs = sorted({p.max_running_requests for s in series_list for p in s.points})
    if not mrrs:
        return "Concurrency Sweep"
    if len(mrrs) == 1:
        return f"Concurrency Sweep (mrr={mrrs[0]})"
    return f"Concurrency Sweep (mrr={mrrs[0]}..{mrrs[-1]})"


# ============================================================================
# 1. 数据提取（单系列 / 多系列严格分离）
# ============================================================================


def _has_multi_workload_sweep(sweep_workload: Any) -> bool:
    if sweep_workload is None:
        return False
    if isinstance(sweep_workload, dict):
        return any(
            isinstance(vals, list) and len(vals) > 1 for vals in sweep_workload.values()
        )
    if isinstance(sweep_workload, list):
        return len(sweep_workload) > 1
    return False


def _validate_concurrency_suite_spec(record: SchedulerBenchmarkRecord) -> None:
    """校验 suite.spec.sweep 声明了有效的 max_running_requests 并发扫描。"""
    spec, sweep, _workload = extract_suite_spec_sections(record)
    sweep_system = sweep.get("system")
    sched_items = (
        sweep_system.get("scheduler_spec") if isinstance(sweep_system, dict) else None
    )
    base_sys = spec.get("system")
    base_sched = base_sys.get("scheduler_spec") if isinstance(base_sys, dict) else None
    base_mrr = (
        base_sched.get("max_running_requests") if isinstance(base_sched, dict) else None
    )

    has_explicit_mrr = False
    distinct_mrrs: set[int] = set()
    if isinstance(sched_items, list):
        for item in sched_items:
            if not isinstance(item, dict):
                continue
            item_mrr = item.get("max_running_requests")
            if item_mrr is not None:
                has_explicit_mrr = True
            eff_mrr = item_mrr if item_mrr is not None else base_mrr
            if isinstance(eff_mrr, int) and not isinstance(eff_mrr, bool):
                distinct_mrrs.add(eff_mrr)

    if not has_explicit_mrr or len(distinct_mrrs) < 2:
        raise ValueError(
            "concurrency 命令要求 suite.spec.sweep.system.scheduler_spec 显式扫描至少 "
            "2 档不同的 max_running_requests（若为到达率压测请改用 qps / compare-qps）"
        )
    if _has_multi_workload_sweep(sweep.get("workload")):
        raise ValueError(
            "concurrency 命令不支持同时扫描多档 sweep.workload"
            "（避免混入多场景或 QPS 扫描）；请固定单负载扫描 max_running_requests"
        )


def extract_concurrency_series(record: RecordInput) -> ServingSeries:
    """提取单配置 Concurrency 扫描曲线（校验 suite.spec.sweep 与单系列约束）。"""
    validated = validate_scheduler_record(record)
    _validate_concurrency_suite_spec(validated)
    series_list = extract_grouped_series(
        [validated],
        labels=None,
        group_key_fn=lambda c: strip_mrr_token(c.engine_config),
        point_fn=_build_concurrency_point,
        axis_name="concurrency",
        load_key_fn=lambda p: p.max_running_requests,
    )
    if len(series_list) != 1:
        raise ValueError(
            f"输入记录包含 {len(series_list)} 组策略配置，单系列命令 concurrency 仅支持单配置；"
            "请改用 mini-infra bench plot serving compare-concurrency"
        )
    return series_list[0]


def extract_compare_concurrency_series(
    records: Sequence[RecordInput],
    *,
    labels: Sequence[str] | None = None,
) -> list[ServingSeries]:
    """提取多策略（单文件）或多文件 Concurrency 对比系列（至少 2 条曲线）。"""
    validated = validate_scheduler_records(records)
    for rec in validated:
        _validate_concurrency_suite_spec(rec)
    series_list = extract_grouped_series(
        validated,
        labels=labels,
        group_key_fn=lambda c: strip_mrr_token(c.engine_config),
        point_fn=_build_concurrency_point,
        axis_name="concurrency",
        load_key_fn=lambda p: p.max_running_requests,
    )
    if len(series_list) < 2:
        raise ValueError(
            f"compare-concurrency 至少需要 2 条对比系列（当前仅解析出 {len(series_list)} 条）；"
            "单配置扫描请改用 mini-infra bench plot serving concurrency"
        )
    validate_compare_records_compatibility(validated, series_list)
    return series_list


# ============================================================================
# 2. 单系列 Concurrency 绘图与报告
# ============================================================================


def _plot_single_interactivity_pareto(
    ax: Axes,
    series: ServingSeries,
    *,
    slo_tpot_ms: float | None,
) -> None:
    has_any = False
    for pct_key in ("p50", "p95", "p99"):
        ls, marker, pct_name, color = PCT_STYLES[pct_key]
        valid = [
            (getattr(p, f"interactivity_{pct_key}"), p.output_tok_s, p.load_label)
            for p in series.points
            if getattr(p, f"interactivity_{pct_key}") is not None
        ]
        if not valid:
            continue
        has_any = True
        vx = [t[0] for t in valid]
        vy = [t[1] for t in valid]
        ax.plot(
            vx,
            vy,
            linestyle=ls,
            marker=marker,
            markersize=5.6 if pct_key == "p50" else 4.6,
            linewidth=2.1 if pct_key == "p50" else 1.5,
            color=color,
            label=f"Interactivity ({pct_name})",
        )
        if pct_key == "p50":
            annotate_pareto_points_single(
                ax,
                vx,
                vy,
                [t[2] for t in valid],
                placement="above_right",
                color="#2c3e50",
            )

    if not has_any:
        ax.text(
            0.5,
            0.5,
            "No TPOT data available for Interactivity Pareto",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    ax.margins(x=0.20, y=0.20)
    ax.set_ylim(bottom=0.0)
    if slo_tpot_ms is not None and slo_tpot_ms > 0.0:
        slo_inter = 1000.0 / slo_tpot_ms
        ax.axvline(
            slo_inter,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=f"SLO >= {slo_inter:.1f} tok/s/user",
        )
        x_lo, x_hi = ax.get_xlim()
        if x_hi > slo_inter:
            ax.axvspan(slo_inter, x_hi, color="#2ecc71", alpha=0.05, zorder=0)
            ax.set_xlim(x_lo, x_hi)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.88)
    style_axis(
        ax,
        title="1. Interactivity vs. Throughput Pareto (↗ Better)",
        xlabel="Interactivity (tok/s/user = 1000 / TPOT)",
        ylabel="Output Throughput (tok/s/GPU)",
        title_size=10.5,
    )


def plot_concurrency_pareto(record: RecordInput, out_path: Path) -> None:
    """绘制单系列 Concurrency 主图一：Interactivity/TTFT/TPOT Pareto 与硬件效率。"""
    plt = import_pyplot()
    validated = validate_scheduler_record(record)
    series = extract_concurrency_series(validated)
    slo = shared_slo_target([series])

    fig = plt.figure(figsize=(15.5, 10.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, hspace=0.14, wspace=0.10)
    ax_inter = fig.add_subplot(grid[0, 0])
    ax_ttft = fig.add_subplot(grid[0, 1])
    ax_tpot = fig.add_subplot(grid[1, 0])
    ax_eff = fig.add_subplot(grid[1, 1])

    _plot_single_interactivity_pareto(
        ax_inter, series, slo_tpot_ms=slo.tpot_ms if slo is not None else None
    )
    plot_single_latency_panel(
        ax_ttft,
        series,
        x_getter="output_tok_s",
        metric_prefix="ttft",
        slo_threshold=slo.ttft_ms if slo is not None else None,
        slo_label=f"SLO TTFT <= {slo.ttft_ms:.0f} ms" if slo and slo.ttft_ms else "",
        annotate_load=True,
    )
    style_axis(
        ax_ttft,
        title="2. TTFT vs. Output Throughput Pareto (↘ Better)",
        xlabel="Output Throughput (tok/s/GPU)",
        ylabel="TTFT (ms)",
        title_size=10.5,
    )
    plot_single_latency_panel(
        ax_tpot,
        series,
        x_getter="output_tok_s",
        metric_prefix="tpot",
        slo_threshold=slo.tpot_ms if slo is not None else None,
        slo_label=f"SLO TPOT <= {slo.tpot_ms:.0f} ms" if slo and slo.tpot_ms else "",
        annotate_load=True,
    )
    style_axis(
        ax_tpot,
        title="3. TPOT vs. Output Throughput Pareto (↘ Better)",
        xlabel="Output Throughput (tok/s/GPU)",
        ylabel="TPOT (ms/tok)",
        title_size=10.5,
    )
    plot_single_efficiency_and_memory(
        ax_eff,
        series,
        xlabel=_CONCURRENCY_XLABEL,
        total_vram_mb=extract_total_vram_mb([validated]),
    )

    suptitle = f"{resolve_suite_title_prefix([validated])}: Concurrency Pareto & Interactivity Frontier"
    subtitle = format_serving_subtitle([validated], _format_mrr_range([series]))
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"Concurrency Pareto 与交互速度前沿图已保存：{out_path}")


def plot_concurrency_scaling_and_slo(record: RecordInput, out_path: Path) -> None:
    """绘制单系列 Concurrency 主图二：随并发扩展的 TTFT/TPOT/ITL、Goodput 与 E2E。"""
    plt = import_pyplot()
    validated = validate_scheduler_record(record)
    series = extract_concurrency_series(validated)
    slo = shared_slo_target([series])

    fig = plt.figure(figsize=(15.5, 10.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, hspace=0.14, wspace=0.10)
    ax_ttft = fig.add_subplot(grid[0, 0])
    ax_tpot = fig.add_subplot(grid[0, 1])
    ax_gp = fig.add_subplot(grid[1, 0])
    ax_e2e = fig.add_subplot(grid[1, 1])

    plot_single_latency_panel(
        ax_ttft,
        series,
        x_getter="load_value",
        metric_prefix="ttft",
        slo_threshold=slo.ttft_ms if slo is not None else None,
        slo_label=f"SLO TTFT <= {slo.ttft_ms:.0f} ms" if slo and slo.ttft_ms else "",
        queue_overlay=True,
    )
    style_axis(
        ax_ttft,
        title="1. TTFT Percentiles & Queueing vs. Concurrency",
        xlabel=_CONCURRENCY_XLABEL,
        ylabel="Latency (ms)",
        title_size=10.5,
    )
    plot_single_latency_panel(
        ax_tpot,
        series,
        x_getter="load_value",
        metric_prefix="tpot",
        slo_threshold=slo.tpot_ms if slo is not None else None,
        slo_label=f"SLO TPOT <= {slo.tpot_ms:.0f} ms" if slo and slo.tpot_ms else "",
        itl_overlay=True,
    )
    style_axis(
        ax_tpot,
        title="2. Token Streaming Latency (TPOT & ITL)",
        xlabel=_CONCURRENCY_XLABEL,
        ylabel="Latency (ms/tok)",
        title_size=10.5,
    )
    plot_single_goodput_and_slo(ax_gp, series, xlabel=_CONCURRENCY_XLABEL)
    plot_single_throughput_and_e2e(
        ax_e2e,
        series,
        xlabel=_CONCURRENCY_XLABEL,
        slo_e2e_ms=slo.end_to_end_ms if slo is not None else None,
    )

    suptitle = (
        f"{resolve_suite_title_prefix([validated])}: Concurrency Scaling & SLO Goodput"
    )
    subtitle = format_serving_subtitle([validated], _format_mrr_range([series]))
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"Concurrency 扩展与 SLO Goodput 图已保存：{out_path}")


def generate_concurrency_report(
    record: RecordInput,
    *,
    pareto_figure_name: str = "pareto_and_interactivity.png",
    scaling_figure_name: str = "concurrency_scaling_and_slo.png",
) -> str:
    """生成单系列 Concurrency 扫描正式 Markdown 报告。"""
    validated = validate_scheduler_record(record)
    series = extract_concurrency_series(validated)
    return render_serving_report_markdown(
        [validated],
        [series],
        report_subtitle=(
            "并发扩展与 Pareto 前沿报告 (Concurrency Scaling & Pareto Frontier)"
        ),
        sweep_desc=_format_mrr_range([series]),
        load_col_header="Concurrency (`mrr`)",
        figures=(
            (
                "吞吐–延迟与交互速度 Pareto 前沿 (Pareto & Interactivity)",
                "Pareto & Interactivity",
                pareto_figure_name,
            ),
            (
                "并发扩展与 SLO Goodput (Concurrency Scaling & SLO)",
                "Concurrency Scaling & SLO",
                scaling_figure_name,
            ),
        ),
    )


# ============================================================================
# 3. 多系列 Concurrency 对比绘图与报告（显式保留 mrr 散点标记）
# ============================================================================


def _plot_compare_interactivity_pareto(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    percentile: PercentileChoice,
    slo_tpot_ms: float | None,
) -> None:
    pct_name = percentile.upper()
    annotated_curves: list[
        tuple[Sequence[float], Sequence[float], Sequence[str], str]
    ] = []
    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        valid = [
            (getattr(p, f"interactivity_{percentile}"), p.output_tok_s, p.load_label)
            for p in series.points
            if getattr(p, f"interactivity_{percentile}") is not None
        ]
        if not valid:
            continue
        vx = [t[0] for t in valid]
        vy = [t[1] for t in valid]
        ax.plot(
            vx,
            vy,
            linestyle="-",
            marker=marker,
            markersize=5.6,
            linewidth=2.1,
            color=color,
            label=f"{series.label} ({pct_name})",
        )
        annotated_curves.append((vx, vy, [t[2] for t in valid], color))

    if not annotated_curves:
        ax.text(
            0.5,
            0.5,
            "No TPOT data available for Interactivity Pareto",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    annotate_pareto_points_multi(ax, annotated_curves, orientation="interactivity")
    ax.margins(x=0.22, y=0.22)
    ax.set_ylim(bottom=0.0)
    if slo_tpot_ms is not None and slo_tpot_ms > 0.0:
        slo_inter = 1000.0 / slo_tpot_ms
        ax.axvline(
            slo_inter,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=f"SLO >= {slo_inter:.1f} tok/s/user",
        )
        x_lo, x_hi = ax.get_xlim()
        if x_hi > slo_inter:
            ax.axvspan(slo_inter, x_hi, color="#2ecc71", alpha=0.05, zorder=0)
            ax.set_xlim(x_lo, x_hi)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.90)
    style_axis(
        ax,
        title=f"1. Interactivity ({pct_name}) vs. Throughput Pareto (↗ Better)",
        xlabel=f"Interactivity {pct_name} (tok/s/user = 1000 / TPOT)",
        ylabel="Output Throughput (tok/s/GPU)",
        title_size=10.5,
    )


def plot_compare_concurrency_pareto(
    records: Sequence[RecordInput],
    out_path: Path,
    *,
    labels: Sequence[str] | None = None,
    percentile: PercentileChoice = "p95",
) -> None:
    """绘制多系列 Concurrency Pareto 对比图（每条曲线散点均保留 mrr=X 标记）。"""
    plt = import_pyplot()
    validated = validate_scheduler_records(records)
    series_list = extract_compare_concurrency_series(validated, labels=labels)
    slo = shared_slo_target(series_list)
    pct_name = percentile.upper()

    fig = plt.figure(figsize=(15.5, 10.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, hspace=0.14, wspace=0.10)
    ax_inter = fig.add_subplot(grid[0, 0])
    ax_ttft = fig.add_subplot(grid[0, 1])
    ax_tpot = fig.add_subplot(grid[1, 0])
    ax_eff = fig.add_subplot(grid[1, 1])

    _plot_compare_interactivity_pareto(
        ax_inter,
        series_list,
        percentile=percentile,
        slo_tpot_ms=slo.tpot_ms if slo is not None else None,
    )
    plot_compare_latency_panel(
        ax_ttft,
        series_list,
        x_getter="output_tok_s",
        metric_prefix="ttft",
        percentile=percentile,
        slo_threshold=slo.ttft_ms if slo is not None else None,
        slo_label=f"SLO TTFT <= {slo.ttft_ms:.0f} ms" if slo and slo.ttft_ms else "",
        annotate_load=True,
    )
    style_axis(
        ax_ttft,
        title=f"2. TTFT ({pct_name}) vs. Throughput Pareto (↘ Better)",
        xlabel="Output Throughput (tok/s/GPU)",
        ylabel="TTFT (ms)",
        title_size=10.5,
    )
    plot_compare_latency_panel(
        ax_tpot,
        series_list,
        x_getter="output_tok_s",
        metric_prefix="tpot",
        percentile=percentile,
        slo_threshold=slo.tpot_ms if slo is not None else None,
        slo_label=f"SLO TPOT <= {slo.tpot_ms:.0f} ms" if slo and slo.tpot_ms else "",
        annotate_load=True,
    )
    style_axis(
        ax_tpot,
        title=f"3. TPOT ({pct_name}) vs. Throughput Pareto (↘ Better)",
        xlabel="Output Throughput (tok/s/GPU)",
        ylabel="TPOT (ms/tok)",
        title_size=10.5,
    )
    plot_compare_efficiency_and_memory(
        ax_eff,
        series_list,
        xlabel=_CONCURRENCY_XLABEL,
        total_vram_mb=extract_total_vram_mb(validated),
    )

    suptitle = (
        f"{resolve_suite_title_prefix(validated)}: Concurrency Pareto Frontier Comparison"
    )
    subtitle = format_serving_subtitle(
        validated,
        f"{_format_mrr_range(series_list)} · {pct_name} (shaded P50–P99)",
    )
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"多系列 Concurrency Pareto 对比图已保存：{out_path}")


def plot_compare_concurrency_scaling_and_slo(
    records: Sequence[RecordInput],
    out_path: Path,
    *,
    labels: Sequence[str] | None = None,
    percentile: PercentileChoice = "p95",
) -> None:
    """绘制多系列 Concurrency 扩展、Goodput 与 SLO Attainment 对比图。"""
    plt = import_pyplot()
    validated = validate_scheduler_records(records)
    series_list = extract_compare_concurrency_series(validated, labels=labels)
    slo = shared_slo_target(series_list)
    pct_name = percentile.upper()

    fig = plt.figure(figsize=(15.5, 10.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, hspace=0.14, wspace=0.10)
    ax_ttft = fig.add_subplot(grid[0, 0])
    ax_tpot = fig.add_subplot(grid[0, 1])
    ax_gp = fig.add_subplot(grid[1, 0])
    ax_e2e = fig.add_subplot(grid[1, 1])

    plot_compare_latency_panel(
        ax_ttft,
        series_list,
        x_getter="load_value",
        metric_prefix="ttft",
        percentile=percentile,
        slo_threshold=slo.ttft_ms if slo is not None else None,
        slo_label=f"SLO TTFT <= {slo.ttft_ms:.0f} ms" if slo and slo.ttft_ms else "",
    )
    style_axis(
        ax_ttft,
        title=f"1. TTFT ({pct_name}) vs. Concurrency",
        xlabel=_CONCURRENCY_XLABEL,
        ylabel="Latency (ms)",
        title_size=10.5,
    )
    plot_compare_latency_panel(
        ax_tpot,
        series_list,
        x_getter="load_value",
        metric_prefix="tpot",
        percentile=percentile,
        slo_threshold=slo.tpot_ms if slo is not None else None,
        slo_label=f"SLO TPOT <= {slo.tpot_ms:.0f} ms" if slo and slo.tpot_ms else "",
    )
    style_axis(
        ax_tpot,
        title=f"2. TPOT ({pct_name}) vs. Concurrency",
        xlabel=_CONCURRENCY_XLABEL,
        ylabel="Latency (ms/tok)",
        title_size=10.5,
    )
    plot_compare_goodput_and_slo(ax_gp, series_list, xlabel=_CONCURRENCY_XLABEL)
    plot_compare_throughput_and_e2e(
        ax_e2e,
        series_list,
        xlabel=_CONCURRENCY_XLABEL,
        percentile=percentile,
        slo_e2e_ms=slo.end_to_end_ms if slo is not None else None,
    )

    suptitle = (
        f"{resolve_suite_title_prefix(validated)}: Concurrency Scaling & SLO Comparison"
    )
    subtitle = format_serving_subtitle(
        validated,
        f"{_format_mrr_range(series_list)} · {pct_name} (shaded P50–P99)",
    )
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"多系列 Concurrency 扩展与 SLO 对比图已保存：{out_path}")


def generate_compare_concurrency_report(
    records: Sequence[RecordInput],
    *,
    labels: Sequence[str] | None = None,
    pareto_figure_name: str = "pareto_comparison.png",
    scaling_figure_name: str = "scaling_and_slo_comparison.png",
) -> str:
    """生成多系列 Concurrency 对比正式 Markdown 报告。"""
    validated = validate_scheduler_records(records)
    series_list = extract_compare_concurrency_series(validated, labels=labels)
    return render_serving_report_markdown(
        validated,
        series_list,
        report_subtitle=(
            "并发扩展与 Pareto 前沿多系列对比报告 (Concurrency Pareto Comparison)"
        ),
        sweep_desc=_format_mrr_range(series_list),
        load_col_header="Concurrency (`mrr`)",
        figures=(
            (
                "多系列吞吐–延迟与交互速度 Pareto 前沿对比 (Pareto Comparison)",
                "Pareto Comparison",
                pareto_figure_name,
            ),
            (
                "多系列并发扩展与 SLO Goodput 对比 (Scaling & SLO Comparison)",
                "Scaling & SLO Comparison",
                scaling_figure_name,
            ),
        ),
    )


__all__ = [
    "extract_compare_concurrency_series",
    "extract_concurrency_series",
    "generate_compare_concurrency_report",
    "generate_concurrency_report",
    "plot_compare_concurrency_pareto",
    "plot_compare_concurrency_scaling_and_slo",
    "plot_concurrency_pareto",
    "plot_concurrency_scaling_and_slo",
]
