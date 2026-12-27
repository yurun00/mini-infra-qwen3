"""Offered QPS（到达率）压力扫描与多系列临界拐点对比可视化。

提供两条显式分工的链路（保留 `mrr=X` 语义，不强绑失真的过载 Pareto 曲线）：
- 单系列（`bench plot serving qps`）：2x2 QPS 临界拐点与 Goodput 主图 + 1x2 Interactivity
  与硬件利用率副图；
- 多系列对比（`bench plot serving compare-qps`）：多配置或多文件 QPS 临界拐点、
  Goodput/SLO Attainment 与 Interactivity/MBU 叠加对比。
"""

from __future__ import annotations

import json
import re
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

_QPS_XLABEL = "Offered QPS (req/s)"
_PLACEHOLDER_RE = re.compile(r"\$\{(\w+)\}")


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _extract_swept_workload_vars(
    sweep_workload: Any,
    default_vars: dict[str, Any],
) -> set[str]:
    swept: set[str] = set()
    if isinstance(sweep_workload, dict):
        for name, vals in sweep_workload.items():
            if isinstance(vals, list) and len({_json_key(v) for v in vals}) >= 2:
                swept.add(str(name))
    elif isinstance(sweep_workload, list) and len(sweep_workload) >= 2:
        all_keys = {
            str(k) for item in sweep_workload if isinstance(item, dict) for k in item
        }
        for key in all_keys:
            vals = [
                item[key]
                if isinstance(item, dict) and key in item
                else default_vars.get(key)
                for item in sweep_workload
            ]
            if len({_json_key(v) for v in vals}) >= 2:
                swept.add(key)
    return swept


def _collect_placeholders(node: Any) -> set[str]:
    if isinstance(node, str):
        return set(_PLACEHOLDER_RE.findall(node))
    if isinstance(node, list):
        out: set[str] = set()
        for item in node:
            out.update(_collect_placeholders(item))
        return out
    if isinstance(node, dict):
        out = set()
        for val in node.values():
            out.update(_collect_placeholders(val))
        return out
    return set()


def _partition_workload_placeholders(
    workload: dict[str, Any],
) -> tuple[set[str], set[str]]:
    """分离 workload 中绑定到 arrival_ms 的变量与非到达率负载形态字段的变量。"""
    arrival_vars = _collect_placeholders(workload.get("arrival_ms"))
    shape_vars: set[str] = set()

    for key, val in workload.items():
        if key in ("id", "vars", "arrival_ms"):
            continue
        if key == "groups" and isinstance(val, list):
            for group in val:
                if isinstance(group, dict):
                    arrival_vars.update(_collect_placeholders(group.get("arrival_ms")))
                    for g_key, g_val in group.items():
                        if g_key not in ("name", "arrival_ms"):
                            shape_vars.update(_collect_placeholders(g_val))
                else:
                    shape_vars.update(_collect_placeholders(group))
        else:
            shape_vars.update(_collect_placeholders(val))

    return arrival_vars, shape_vars


def _validate_qps_suite_spec(record: SchedulerBenchmarkRecord) -> None:
    """校验 suite.spec.sweep.workload 仅扫描绑定到 arrival_ms 的到达率参数。"""
    _spec, sweep, workload = extract_suite_spec_sections(record)
    default_vars = workload.get("vars")
    swept_vars = _extract_swept_workload_vars(
        sweep.get("workload"),
        default_vars if isinstance(default_vars, dict) else {},
    )
    if not swept_vars:
        raise ValueError(
            "qps 命令要求 suite.spec.sweep.workload 扫描至少 2 档到达率相关参数"
            "（如 mean_interval_ms）；并发扫描请改用 concurrency / compare-concurrency"
        )
    arrival_vars, shape_vars = _partition_workload_placeholders(workload)
    if not (swept_vars & arrival_vars):
        raise ValueError(
            "qps 命令要求 suite.spec.sweep.workload 扫描绑定到 workload.arrival_ms "
            f"的到达率参数（当前扫描变量 {sorted(swept_vars)} 未绑定到 arrival_ms）"
        )
    bad_shape_vars = sorted(swept_vars & shape_vars)
    if bad_shape_vars:
        raise ValueError(
            "qps 命令仅支持纯到达率扫描，禁止 sweep.workload 同时改变负载形态字段"
            f"（检测到非到达率扫描变量: {bad_shape_vars}）"
        )


def _build_qps_point(case_obj: SchedulerCaseRecord) -> ServingPoint:
    offered_qps = compute_offered_qps(case_obj)
    if offered_qps is None:
        raise ValueError(
            f"case {case_obj.workload_id!r} 缺少有效的非同时 arrival_times_ms，"
            "无法计算 Offered QPS；并发扫描请改用 concurrency / compare-concurrency 命令"
        )
    load_label = (
        f"{offered_qps:.0f} QPS" if offered_qps >= 100.0 else f"{offered_qps:.1f} QPS"
    )
    return build_serving_point(
        case_obj,
        load_value=offered_qps,
        load_label=load_label,
        offered_qps=offered_qps,
    )


def _format_qps_sweep_desc(series_list: Sequence[ServingSeries]) -> str:
    mrrs = sorted({p.max_running_requests for s in series_list for p in s.points})
    if len(mrrs) == 1:
        return f"Offered QPS Sweep (mrr={mrrs[0]})"
    if len(mrrs) > 1:
        joined = "/".join(str(m) for m in mrrs)
        return f"Offered QPS Sweep (mrr={joined})"
    return "Offered QPS Sweep"


def _mrr_meta_bullet(series_list: Sequence[ServingSeries]) -> tuple[str, ...]:
    mrrs = sorted({p.max_running_requests for s in series_list for p in s.points})
    if not mrrs:
        return ()
    if len(mrrs) == 1:
        return (f"- **并发上限 (`max_running_requests`)**：`mrr={mrrs[0]}`",)
    joined = ", ".join(f"`mrr={m}`" for m in mrrs)
    return (f"- **涉及并发上限 (`max_running_requests`)**：{joined}",)


# ============================================================================
# 1. 数据提取（保留 mrr=X，绝不剥离）
# ============================================================================


def extract_qps_series(record: RecordInput) -> ServingSeries:
    """提取单配置 Offered QPS 压力扫描曲线（校验 suite.spec.sweep 与单系列约束）。"""
    validated = validate_scheduler_record(record)
    _validate_qps_suite_spec(validated)
    series_list = extract_grouped_series(
        [validated],
        labels=None,
        group_key_fn=lambda c: c.engine_config,
        point_fn=_build_qps_point,
        axis_name="qps",
        load_key_fn=lambda p: round(p.load_value, 6),
    )
    if len(series_list) != 1:
        raise ValueError(
            f"输入记录包含 {len(series_list)} 组配置，单系列命令 qps 仅支持单配置；"
            "请改用 mini-infra bench plot serving compare-qps"
        )
    return series_list[0]


def extract_compare_qps_series(
    records: Sequence[RecordInput],
    *,
    labels: Sequence[str] | None = None,
) -> list[ServingSeries]:
    """提取多配置（单文件）或多文件 Offered QPS 对比系列（保留 mrr=X 标识）。"""
    validated = validate_scheduler_records(records)
    for rec in validated:
        _validate_qps_suite_spec(rec)
    series_list = extract_grouped_series(
        validated,
        labels=labels,
        group_key_fn=lambda c: c.engine_config,
        point_fn=_build_qps_point,
        axis_name="qps",
        load_key_fn=lambda p: round(p.load_value, 6),
    )
    if len(series_list) < 2:
        raise ValueError(
            f"compare-qps 至少需要 2 条对比系列（当前仅解析出 {len(series_list)} 条）；"
            "单配置扫描请改用 mini-infra bench plot serving qps"
        )
    validate_compare_records_compatibility(validated, series_list)
    return series_list


# ============================================================================
# 2. 单系列 QPS 绘图与报告
# ============================================================================


def _plot_single_interactivity_vs_qps(
    ax: Axes,
    series: ServingSeries,
    *,
    slo_tpot_ms: float | None,
) -> None:
    has_any = False
    for pct_key in ("p50", "p95", "p99"):
        ls, marker, pct_name, color = PCT_STYLES[pct_key]
        valid = [
            (p.load_value, getattr(p, f"interactivity_{pct_key}"))
            for p in series.points
            if getattr(p, f"interactivity_{pct_key}") is not None
        ]
        if not valid:
            continue
        has_any = True
        ax.plot(
            [t[0] for t in valid],
            [t[1] for t in valid],
            linestyle=ls,
            marker=marker,
            markersize=5.4 if pct_key == "p50" else 4.6,
            linewidth=2.0 if pct_key == "p50" else 1.5,
            color=color,
            label=f"Interactivity ({pct_name})",
        )

    if not has_any:
        ax.text(
            0.5,
            0.5,
            "No TPOT data available for Interactivity vs. QPS",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    ax.margins(x=0.10, y=0.22)
    _, y_top = ax.get_ylim()
    ax.set_ylim(0.0, max(y_top, 1.0))
    if slo_tpot_ms is not None and slo_tpot_ms > 0.0:
        slo_inter = 1000.0 / slo_tpot_ms
        ax.axhline(
            slo_inter,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=f"SLO >= {slo_inter:.1f} tok/s/user",
        )
        if y_top > slo_inter:
            ax.axhspan(slo_inter, y_top, color="#2ecc71", alpha=0.05, zorder=0)
            ax.set_ylim(0.0, y_top)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.90)
    style_axis(
        ax,
        title="1. User Interactivity vs. Offered QPS (↑ Better)",
        xlabel=_QPS_XLABEL,
        ylabel="Interactivity (tok/s/user = 1000 / TPOT)",
        title_size=10.5,
    )


def plot_qps_load_sweep_and_slo(record: RecordInput, out_path: Path) -> None:
    """绘制单系列 QPS 主图一：TTFT/Queue 临界拐点、TPOT/ITL、Goodput/SLO 与 E2E。"""
    plt = import_pyplot()
    validated = validate_scheduler_record(record)
    series = extract_qps_series(validated)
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
        title="1. TTFT Percentiles & Queueing Knee",
        xlabel=_QPS_XLABEL,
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
        xlabel=_QPS_XLABEL,
        ylabel="Latency (ms/tok)",
        title_size=10.5,
    )
    plot_single_goodput_and_slo(ax_gp, series, xlabel=_QPS_XLABEL)
    plot_single_throughput_and_e2e(
        ax_e2e,
        series,
        xlabel=_QPS_XLABEL,
        slo_e2e_ms=slo.end_to_end_ms if slo is not None else None,
    )

    suptitle = (
        f"{resolve_suite_title_prefix([validated])}: "
        "Online Serving Load Sweep, Saturation Knee & SLO"
    )
    subtitle = format_serving_subtitle([validated], _format_qps_sweep_desc([series]))
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"QPS 负载扫描与 SLO Goodput 图已保存：{out_path}")


def plot_qps_interactivity_and_efficiency(record: RecordInput, out_path: Path) -> None:
    """绘制单系列 QPS 副图二（1x2）：Interactivity vs QPS 与硬件利用率/显存扩展。"""
    plt = import_pyplot()
    validated = validate_scheduler_record(record)
    series = extract_qps_series(validated)
    slo = shared_slo_target([series])

    fig = plt.figure(figsize=(15.5, 5.8), layout="constrained")
    grid = fig.add_gridspec(1, 2, wspace=0.10)
    ax_inter = fig.add_subplot(grid[0, 0])
    ax_eff = fig.add_subplot(grid[0, 1])

    _plot_single_interactivity_vs_qps(
        ax_inter, series, slo_tpot_ms=slo.tpot_ms if slo is not None else None
    )
    plot_single_efficiency_and_memory(
        ax_eff,
        series,
        xlabel=_QPS_XLABEL,
        total_vram_mb=extract_total_vram_mb([validated]),
        title="2. Hardware Efficiency & Memory vs. Offered QPS",
    )

    suptitle = f"{resolve_suite_title_prefix([validated])}: User Interactivity & Hardware Efficiency"
    subtitle = format_serving_subtitle([validated], _format_qps_sweep_desc([series]))
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"QPS 交互速度与硬件效率图已保存：{out_path}")


def generate_qps_report(
    record: RecordInput,
    *,
    load_sweep_figure_name: str = "qps_load_sweep_and_slo.png",
    efficiency_figure_name: str = "qps_interactivity_and_efficiency.png",
) -> str:
    """生成单系列 QPS 压力扫描正式 Markdown 报告。"""
    validated = validate_scheduler_record(record)
    series = extract_qps_series(validated)
    return render_serving_report_markdown(
        [validated],
        [series],
        report_subtitle="在线到达率压测与 SLO 报告 (Online Serving Load Sweep & SLO)",
        sweep_desc=_format_qps_sweep_desc([series]),
        load_col_header="Offered QPS",
        figures=(
            (
                "到达率饱和拐点与 SLO Goodput (Online Serving Load Sweep & SLO)",
                "Online Serving Load Sweep & SLO",
                load_sweep_figure_name,
            ),
            (
                "用户交互速度与硬件效率 (User Interactivity & Hardware Efficiency)",
                "User Interactivity & Hardware Efficiency",
                efficiency_figure_name,
            ),
        ),
        extra_meta_bullets=_mrr_meta_bullet([series]),
    )


# ============================================================================
# 3. 多系列 QPS 对比绘图与报告
# ============================================================================


def _plot_compare_interactivity_vs_qps(
    ax: Axes,
    series_list: Sequence[ServingSeries],
    *,
    percentile: PercentileChoice,
    slo_tpot_ms: float | None,
) -> None:
    pct_name = percentile.upper()
    has_any = False
    for s_idx, series in enumerate(series_list):
        color = SERIES_PALETTE[s_idx % len(SERIES_PALETTE)]
        marker = SERIES_MARKERS[s_idx % len(SERIES_MARKERS)]
        valid = [
            (p.load_value, getattr(p, f"interactivity_{percentile}"))
            for p in series.points
            if getattr(p, f"interactivity_{percentile}") is not None
        ]
        if not valid:
            continue
        has_any = True
        ax.plot(
            [t[0] for t in valid],
            [t[1] for t in valid],
            linestyle="-",
            marker=marker,
            markersize=5.4,
            linewidth=2.0,
            color=color,
            label=f"{series.label} ({pct_name})",
        )

    if not has_any:
        ax.text(
            0.5,
            0.5,
            "No TPOT data available for Interactivity vs. QPS",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    ax.margins(x=0.10, y=0.26)
    _, y_top = ax.get_ylim()
    ax.set_ylim(0.0, max(y_top, 1.0))
    if slo_tpot_ms is not None and slo_tpot_ms > 0.0:
        slo_inter = 1000.0 / slo_tpot_ms
        ax.axhline(
            slo_inter,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=f"SLO >= {slo_inter:.1f} tok/s/user",
        )
        if y_top > slo_inter:
            ax.axhspan(slo_inter, y_top, color="#2ecc71", alpha=0.05, zorder=0)
            ax.set_ylim(0.0, y_top)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.90)
    style_axis(
        ax,
        title=f"1. User Interactivity ({pct_name}) vs. Offered QPS (↑ Better)",
        xlabel=_QPS_XLABEL,
        ylabel=f"Interactivity {pct_name} (tok/s/user = 1000 / TPOT)",
        title_size=10.5,
    )


def plot_compare_qps_load_sweep_and_slo(
    records: Sequence[RecordInput],
    out_path: Path,
    *,
    labels: Sequence[str] | None = None,
    percentile: PercentileChoice = "p95",
) -> None:
    """绘制多系列 QPS 临界拐点、Goodput 与 SLO Attainment 对比图。"""
    plt = import_pyplot()
    validated = validate_scheduler_records(records)
    series_list = extract_compare_qps_series(validated, labels=labels)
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
        title=f"1. TTFT ({pct_name}) Queueing Knee vs. Offered QPS",
        xlabel=_QPS_XLABEL,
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
        title=f"2. TPOT ({pct_name}) Streaming Latency vs. Offered QPS",
        xlabel=_QPS_XLABEL,
        ylabel="Latency (ms/tok)",
        title_size=10.5,
    )
    plot_compare_goodput_and_slo(ax_gp, series_list, xlabel=_QPS_XLABEL)
    plot_compare_throughput_and_e2e(
        ax_e2e,
        series_list,
        xlabel=_QPS_XLABEL,
        percentile=percentile,
        slo_e2e_ms=slo.end_to_end_ms if slo is not None else None,
    )

    suptitle = (
        f"{resolve_suite_title_prefix(validated)}: "
        "Online Serving Load Sweep & SLO Comparison"
    )
    subtitle = format_serving_subtitle(
        validated,
        f"{_format_qps_sweep_desc(series_list)} · {pct_name} (shaded P50–P99)",
    )
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"多系列 QPS 负载扫描与 SLO 对比图已保存：{out_path}")


def plot_compare_qps_interactivity_and_efficiency(
    records: Sequence[RecordInput],
    out_path: Path,
    *,
    labels: Sequence[str] | None = None,
    percentile: PercentileChoice = "p95",
) -> None:
    """绘制多系列 QPS 副图二（1x2）：Interactivity 与硬件效率/显存对比。"""
    plt = import_pyplot()
    validated = validate_scheduler_records(records)
    series_list = extract_compare_qps_series(validated, labels=labels)
    slo = shared_slo_target(series_list)
    pct_name = percentile.upper()

    fig = plt.figure(figsize=(15.5, 5.8), layout="constrained")
    grid = fig.add_gridspec(1, 2, wspace=0.10)
    ax_inter = fig.add_subplot(grid[0, 0])
    ax_eff = fig.add_subplot(grid[0, 1])

    _plot_compare_interactivity_vs_qps(
        ax_inter,
        series_list,
        percentile=percentile,
        slo_tpot_ms=slo.tpot_ms if slo is not None else None,
    )
    plot_compare_efficiency_and_memory(
        ax_eff,
        series_list,
        xlabel=_QPS_XLABEL,
        total_vram_mb=extract_total_vram_mb(validated),
        title="2. Hardware Efficiency & Memory vs. Offered QPS",
    )

    suptitle = (
        f"{resolve_suite_title_prefix(validated)}: "
        "User Interactivity & Hardware Efficiency Comparison"
    )
    subtitle = format_serving_subtitle(
        validated, f"{_format_qps_sweep_desc(series_list)} · {pct_name}"
    )
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"多系列 QPS 交互速度与硬件效率对比图已保存：{out_path}")


def generate_compare_qps_report(
    records: Sequence[RecordInput],
    *,
    labels: Sequence[str] | None = None,
    load_sweep_figure_name: str = "qps_slo_comparison.png",
    efficiency_figure_name: str = "qps_interactivity_and_efficiency_comparison.png",
) -> str:
    """生成多系列 QPS 压力扫描对比正式 Markdown 报告。"""
    validated = validate_scheduler_records(records)
    series_list = extract_compare_qps_series(validated, labels=labels)
    return render_serving_report_markdown(
        validated,
        series_list,
        report_subtitle=(
            "在线到达率压测与 SLO 多系列对比报告 "
            "(Online Serving Load Sweep & SLO Comparison)"
        ),
        sweep_desc=_format_qps_sweep_desc(series_list),
        load_col_header="Offered QPS",
        figures=(
            (
                "多系列到达率饱和拐点与 SLO Goodput 对比 "
                "(Online Serving Load Sweep & SLO Comparison)",
                "Online Serving Load Sweep & SLO Comparison",
                load_sweep_figure_name,
            ),
            (
                "多系列交互速度与硬件效率对比 "
                "(User Interactivity & Hardware Efficiency Comparison)",
                "User Interactivity & Hardware Efficiency Comparison",
                efficiency_figure_name,
            ),
        ),
        extra_meta_bullets=_mrr_meta_bullet(series_list),
    )


__all__ = [
    "extract_compare_qps_series",
    "extract_qps_series",
    "generate_compare_qps_report",
    "generate_qps_report",
    "plot_compare_qps_interactivity_and_efficiency",
    "plot_compare_qps_load_sweep_and_slo",
    "plot_qps_interactivity_and_efficiency",
    "plot_qps_load_sweep_and_slo",
]
