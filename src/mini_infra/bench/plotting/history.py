"""历史版本演化与单点深度剖析可视化（自顶向下拆解：公开编排入口 -> 独立单面板渲染纯函
数）。"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes

from mini_infra.bench.paths import LOCKSTEP_RESULT_HISTORY_DIR
from mini_infra.bench.plotting._style import (
    PHASE_COLORS,
    SCALE_MARKERS,
    SCALE_ORDER,
    SCALE_PALETTE,
    SCALE_SHORT_NAMES,
    annotate_horizontal_bars,
    annotate_vertical_bars,
    apply_version_xticks,
    create_panel_grid,
    import_pyplot,
    save_figure,
    style_axis,
)
from mini_infra.bench.plotting.tidy import (
    BenchmarkRecord,
    MetricPlotSpec,
    RecordInput,
    extract_primary_case,
    extract_version_and_tag,
    records_to_wide_df,
    resolve_plot_specs,
    resolve_record_label,
    wide_to_tidy_df,
)
from mini_infra.bench.result import (
    LockstepCaseRecord,
    SchedulerBenchmarkRecord,
    SchedulerCaseRecord,
    load_benchmark_record,
    validate_benchmark_record,
)


def _resolve_model_title(records: Sequence[BenchmarkRecord]) -> str:
    """提取记录集合中的去重模型名列表，用于图表总标题。"""
    names = list(dict.fromkeys(r.model.model for r in records if r.model.model))
    return " / ".join(names) if names else "Model"


def load_results(history_dir: Path | None = None) -> list[BenchmarkRecord]:
    """加载指定历史目录中的 `*.json` 并强制校验每个文件只包含 1 个标杆 Case。"""
    target_dir = history_dir or LOCKSTEP_RESULT_HISTORY_DIR
    json_files = list(target_dir.glob("*.json")) if target_dir.exists() else []
    records = [load_benchmark_record(p, require_single_case=True) for p in json_files]
    records.sort(key=lambda r: r.timestamp)
    return records


def plot_evolution_and_scaling(
    records: Sequence[RecordInput],
    base: RecordInput,
    out_path: Path,
) -> None:
    """绘制跨版本多规模（small / medium / large）演化趋势图。"""
    if not records:
        return

    validated_records = [
        validate_benchmark_record(r, require_single_case=True) for r in records
    ]
    validated_base = validate_benchmark_record(base, require_single_case=True)

    wide_df = records_to_wide_df(validated_records)
    base_df = records_to_wide_df([validated_base])
    specs = resolve_plot_specs(validated_records)
    tidy_df = wide_to_tidy_df(wide_df, specs)
    present_keys = set(tidy_df["metric_key"].unique()) if not tidy_df.empty else set()
    specs = [s for s in specs if s.metric_key in present_keys]
    present_keys = set(tidy_df["metric_key"].unique()) if not tidy_df.empty else set()
    active_specs = [spec for spec in specs if spec.metric_key in present_keys]

    release_entries = [extract_version_and_tag(rec) for rec in validated_records]
    version_labels = [ver for ver, _ in release_entries]
    present_scales = _resolve_present_scales(wide_df)

    # 指标子图 + 吞吐加速比 + 正确性门禁 + 版本 Tag 对照面板
    fig, flat_axes = create_panel_grid(
        len(active_specs) + 3, ncols=3, panel_size=(6.2, 4.4)
    )

    for spec_idx, spec in enumerate(active_specs):
        _plot_metric_evolution_panel(
            flat_axes[spec_idx],
            tidy_df=tidy_df,
            spec=spec,
            panel_number=spec_idx + 1,
            present_scales=present_scales,
            version_labels=version_labels,
        )

    _plot_speedup_panel(
        flat_axes[len(active_specs)],
        wide_df=wide_df,
        base_df=base_df,
        panel_number=len(active_specs) + 1,
        present_scales=present_scales,
        version_labels=version_labels,
    )
    _plot_correctness_panel(
        flat_axes[len(active_specs) + 1],
        wide_df=wide_df,
        panel_number=len(active_specs) + 2,
        version_labels=version_labels,
    )
    _plot_release_tag_panel(flat_axes[len(active_specs) + 2], release_entries)

    model_label = _resolve_model_title(validated_records)
    suptitle = f"{model_label}: Release Evolution & Multi-Scale Analysis"
    save_figure(fig, out_path, suptitle)
    print(f"版本演进与多规模趋势图已保存：{out_path}")


def plot_profiling_and_optimization(
    records: Sequence[RecordInput],
    target_rec: RecordInput,
    out_path: Path,
) -> None:
    """绘制当前版本深度剖析与优化指引（2x2 面板，支持 Lockstep 与 Scheduler 双域）。"""
    plt = import_pyplot()
    validated_target = validate_benchmark_record(target_rec, require_single_case=True)
    validated_history = (
        [validate_benchmark_record(r, require_single_case=True) for r in records]
        if records
        else [validated_target]
    )
    wide_df = records_to_wide_df(validated_history)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    (ax_ceil, ax_mem), (ax_mod, ax_cat) = axes

    _plot_ceiling_panel(ax_ceil, validated_target)
    _plot_memory_footprint_panel(ax_mem, wide_df)

    if isinstance(validated_target, SchedulerBenchmarkRecord):
        sched_case = extract_primary_case(validated_target)
        _plot_scheduler_step_trace_panel(ax_mod, sched_case)
        _plot_scheduler_latency_percentiles_panel(ax_cat, sched_case)
    else:
        lockstep_case = extract_primary_case(validated_target)
        _plot_lockstep_op_breakdown_panels(ax_mod, ax_cat, lockstep_case)

    model_label = _resolve_model_title([validated_target])
    suptitle = (
        f"{model_label}: Profiling & Optimization Guidance "
        f"({resolve_record_label(validated_target)})"
    )
    save_figure(fig, out_path, suptitle)
    print(f"当前版本剖析与优化指引图已保存：{out_path}")


# ============================================================================
# 版本演进图单面板渲染函数
# ============================================================================


def _resolve_present_scales(wide_df: pd.DataFrame) -> list[str]:
    unique_scales = set(wide_df["scale"].unique())
    ordered = [s for s in SCALE_ORDER if s in unique_scales]
    return ordered or list(dict.fromkeys(wide_df["scale"]))


def _plot_metric_evolution_panel(
    ax: "Axes",
    *,
    tidy_df: pd.DataFrame,
    spec: MetricPlotSpec,
    panel_number: int,
    present_scales: Sequence[str],
    version_labels: Sequence[str],
) -> None:
    sub = tidy_df[tidy_df["metric_key"] == spec.metric_key].sort_values("order_idx")
    if sub.empty:
        ax.set_axis_off()
        return

    has_multi_scale = len(present_scales) > 1
    for scale_idx, scale_name in enumerate(present_scales):
        sub_sc = sub[sub["scale"] == scale_name].sort_values("release_idx")
        if sub_sc.empty:
            continue
        xs = sub_sc["release_idx"].tolist()
        ys = sub_sc["median"].tolist()
        stds = sub_sc["std"].tolist()
        color = SCALE_PALETTE.get(scale_name, "#2980b9") if has_multi_scale else "#2980b9"
        ax.plot(
            xs,
            ys,
            marker=SCALE_MARKERS.get(scale_name, "o"),
            markersize=6.5,
            linewidth=2.0,
            color=color,
            label=scale_name if has_multi_scale else None,
        )
        if any(s > 0 for s in stds):
            ax.errorbar(
                xs,
                ys,
                yerr=stds,
                fmt="none",
                ecolor=color,
                capsize=3,
                alpha=0.55,
            )
        y_offset = 5 + (scale_idx - 1) * 2 if has_multi_scale else 5
        text_color = color if has_multi_scale else "black"
        for x_pos, y_val in zip(xs, ys):
            ax.annotate(
                f"{y_val:.1f}",
                xy=(x_pos, y_val),
                xytext=(0, y_offset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=text_color,
            )

    ax.margins(x=0.15, y=0.15)
    if has_multi_scale:
        ax.legend(title="Scale", fontsize=7.5, title_fontsize=8)
    apply_version_xticks(ax, version_labels)
    style_axis(ax, title=f"{panel_number}. {spec.title}", ylabel=spec.ylabel)


def _plot_speedup_panel(
    ax: "Axes",
    *,
    wide_df: pd.DataFrame,
    base_df: pd.DataFrame,
    panel_number: int,
    present_scales: Sequence[str],
    version_labels: Sequence[str],
) -> None:
    default_base_thr = float(base_df.iloc[0]["throughput_tok_s.median"])
    base_thr_by_scale = {
        str(r["scale"]): float(r["throughput_tok_s.median"])
        for _, r in base_df.iterrows()
    }
    speedups = [
        float(r["throughput_tok_s.median"]) / denom
        if (denom := base_thr_by_scale.get(str(r["scale"]), default_base_thr)) > 0
        else 1.0
        for _, r in wide_df.iterrows()
    ]
    speedup_df = wide_df.assign(speedup_vs_base=speedups)

    has_multi_scale = len(present_scales) > 1
    num_scales = len(present_scales)
    group_width = 0.78
    bar_width = group_width / num_scales if has_multi_scale else 0.55

    for scale_idx, scale_name in enumerate(present_scales):
        sub_sc = speedup_df[speedup_df["scale"] == scale_name].sort_values("release_idx")
        if sub_sc.empty:
            continue
        offset = (
            (scale_idx - (num_scales - 1) / 2.0) * bar_width if has_multi_scale else 0.0
        )
        xs = [float(r_idx) + offset for r_idx in sub_sc["release_idx"]]
        ys = sub_sc["speedup_vs_base"].tolist()
        color = SCALE_PALETTE.get(scale_name, "#2980b9") if has_multi_scale else "#27ae60"
        bars = ax.bar(
            xs,
            ys,
            width=bar_width,
            color=color,
            alpha=0.85,
            label=scale_name if has_multi_scale else None,
        )
        annotate_vertical_bars(ax, bars, fmt="{:.2f}x", should_skip_non_positive=True)

    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.margins(y=0.14)
    if has_multi_scale:
        ax.legend(title="Scale", fontsize=7.5, title_fontsize=8)
    apply_version_xticks(ax, version_labels)
    style_axis(
        ax,
        title=f"{panel_number}. Throughput Speedup vs Baseline (x)",
        ylabel="Speedup Ratio (x)",
    )


def _plot_correctness_panel(
    ax: "Axes",
    *,
    wide_df: pd.DataFrame,
    panel_number: int,
    version_labels: Sequence[str],
) -> None:
    rel_df = wide_df.drop_duplicates(subset=["release_idx"]).sort_values("release_idx")
    ratios = [
        0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
        for v in rel_df["correctness_match_ratio"]
    ]
    colors = [
        "gray" if (p is None or pd.isna(p)) else ("#2ecc71" if bool(p) else "#e74c3c")
        for p in rel_df["correctness_passed"]
    ]
    bars = ax.bar(
        rel_df["release_idx"].tolist(), ratios, color=colors, alpha=0.85, width=0.55
    )
    for bar_idx, (bar, passed_flag) in enumerate(zip(bars, rel_df["correctness_passed"])):
        text = (
            "n/a"
            if (passed_flag is None or pd.isna(passed_flag))
            else f"{ratios[bar_idx]:.2f}"
        )
        ax.annotate(
            text,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 1.15)
    apply_version_xticks(ax, version_labels)
    style_axis(
        ax,
        title=f"{panel_number}. Correctness Gate",
        ylabel="Token Match Ratio",
    )


def _plot_release_tag_panel(
    ax: "Axes",
    release_entries: Sequence[tuple[str, str]],
) -> None:
    """在网格空白面板中渲染「版本号 -> 特性 Tag」对照表。"""
    ax.set_axis_off()
    ax.set_title("Version -> Release Tag", fontsize=10.5)
    if not release_entries:
        return

    is_two_column = len(release_entries) > 10
    if is_two_column:
        half_count = math.ceil(len(release_entries) / 2)
        left_entries = release_entries[:half_count]
        right_entries = release_entries[half_count:]
        col_labels = ["Version", "Release Tag", "Version", "Release Tag"]
        col_widths = [0.17, 0.31, 0.17, 0.31]
        cell_rows = [
            [
                left_entries[row_idx][0],
                left_entries[row_idx][1],
                *(right_entries[row_idx] if row_idx < len(right_entries) else ("", "")),
            ]
            for row_idx in range(half_count)
        ]
    else:
        col_labels = ["Version", "Release Tag"]
        col_widths = [0.30, 0.66]
        cell_rows = [[ver, tag_desc] for ver, tag_desc in release_entries]

    num_table_rows = len(cell_rows) + 1
    row_height = min(0.082, 0.84 / num_table_rows)
    table_height = row_height * num_table_rows
    y_bottom = 0.94 - table_height

    table = ax.table(
        cellText=cell_rows,
        colLabels=col_labels,
        colLoc="left",
        cellLoc="left",
        colWidths=col_widths,
        bbox=[0.02, y_bottom, 0.96, table_height],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.0 if is_two_column else 9.0)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dbe3")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#eaeff5")
            cell.set_text_props(weight="bold", color="#1f2d3d")
        else:
            cell.set_facecolor("#ffffff" if row_idx % 2 == 1 else "#f7f9fc")
            if col_idx % 2 == 0:
                cell.set_text_props(weight="bold", color="#2c3e50", family="monospace")
            else:
                cell.set_text_props(color="#34495e")

    has_dirty_tree = any(tag_desc.endswith("*") for _, tag_desc in release_entries)
    if has_dirty_tree:
        ax.text(
            0.02,
            max(0.0, y_bottom - 0.03),
            "* Measured on dirty git working tree",
            transform=ax.transAxes,
            fontsize=8.0,
            color="#666666",
            style="italic",
            va="top",
            ha="left",
        )


# ============================================================================
# 单点剖析图单面板渲染函数
# ============================================================================


def _plot_ceiling_panel(ax: "Axes", target_rec: BenchmarkRecord) -> None:
    case_obj = extract_primary_case(target_rec)
    gpu_busy = case_obj.gpu_time_ratio.median if case_obj.gpu_time_ratio else 0.0

    if isinstance(target_rec, SchedulerBenchmarkRecord):
        sched_case = extract_primary_case(target_rec)
        pack = sched_case.packing
        slot_u = pack.slot_utilization.median if pack else 0.0
        cap_u = (
            pack.running_capacity_utilization.median
            if pack and pack.running_capacity_utilization
            else 0.0
        )
        pad_e = pack.padding_efficiency.median if pack else 0.0
        cache_frac = sched_case.schedule.cache_management_fraction.median
        ceil_items = [
            ("Slot Util", 100.0 * slot_u, "#2980b9"),
            ("Capacity Util", 100.0 * cap_u, "#8e44ad"),
            ("Padding Eff", 100.0 * pad_e, "#e67e22"),
            ("GPU Busy", 100.0 * gpu_busy, "#27ae60"),
            ("Cache Mgmt", 100.0 * cache_frac, "#e74c3c"),
        ]
        title = (
            "1. Scheduler & GPU Utilization "
            "(Slot / Capacity / Padding / Busy / Cache Mgmt)"
        )
    else:
        eff = case_obj.efficiency
        ceil_items = [
            (
                "Prefill MFU",
                100.0 * ((eff.prefill_mfu if eff else None) or 0.0),
                "#e67e22",
            ),
            ("Decode MFU", 100.0 * ((eff.decode_mfu if eff else None) or 0.0), "#e74c3c"),
            ("Decode MBU", 100.0 * ((eff.decode_mbu if eff else None) or 0.0), "#2980b9"),
            ("GPU Busy", 100.0 * gpu_busy, "#27ae60"),
        ]
        title = "1. Hardware Ceiling Utilization (MFU / MBU / Busy)"

    names = [name for name, _, _ in ceil_items]
    vals = [val for _, val, _ in ceil_items]
    colors = [color for _, _, color in ceil_items]
    bars = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
    annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=8.5, y_offset=3.0)
    ax.set_ylim(0, 108)
    style_axis(ax, title=title, ylabel="Utilization (%)", title_size=None)


def _plot_memory_footprint_panel(ax: "Axes", wide_df: pd.DataFrame) -> None:
    has_multi_scale = len(set(wide_df["scale"].unique())) > 1
    intra_step = 0.24 if has_multi_scale else 0.5
    bar_width = 0.22 if has_multi_scale else 0.5

    xs: list[float] = []
    group_ticks: list[float] = []
    group_labels: list[str] = []
    bar_scale_tags: list[str] = []

    for group_idx, (_, group_df) in enumerate(wide_df.groupby("release_idx", sort=False)):
        num_in_group = len(group_df)
        group_ticks.append(float(group_idx))
        group_labels.append(str(group_df.iloc[0]["label"]))
        for within_group_idx, (_, row) in enumerate(group_df.iterrows()):
            offset = (within_group_idx - (num_in_group - 1) / 2.0) * intra_step
            xs.append(float(group_idx) + offset)
            sc_name = str(row.get("scale") or "medium")
            bar_scale_tags.append(SCALE_SHORT_NAMES.get(sc_name, sc_name[:1].upper()))

    mem_df = wide_df.copy()
    if "memory.weights_mb" in mem_df.columns:
        mem_df["memory.weights_mb"] = mem_df["memory.weights_mb"].fillna(
            mem_df["memory.baseline_allocated_mb"]
        )
    else:
        mem_df["memory.weights_mb"] = mem_df["memory.baseline_allocated_mb"]

    bottom = [0.0] * len(mem_df)
    components = (
        ("memory.weights_mb", "Resident Weights & Base", "tab:gray"),
        ("memory.dynamic_peak_mb", "Dynamic Peak (Act/KV)", "tab:blue"),
        ("memory.fragmentation_mb", "Allocator Fragmentation", "tab:orange"),
    )
    for col, label, color in components:
        vals = (
            mem_df[col].fillna(0.0).tolist()
            if col in mem_df.columns
            else [0.0] * len(mem_df)
        )
        ax.bar(
            xs,
            vals,
            bottom=bottom,
            label=label,
            color=color,
            alpha=0.85,
            width=bar_width,
        )
        bottom = [b + v for b, v in zip(bottom, vals)]

    if has_multi_scale:
        for x_pos, top_y, scale_tag in zip(xs, bottom, bar_scale_tags):
            if top_y > 0:
                ax.annotate(
                    scale_tag,
                    xy=(x_pos, top_y),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
        ax.margins(y=0.12)

    ax.set_xticks(group_ticks)
    ax.set_xticklabels(group_labels, rotation=15, ha="right", fontsize=8.5)
    ax.legend(fontsize=8)
    title = (
        "2. Memory Footprint Breakdown (S / M / L per Release)"
        if has_multi_scale
        else "2. Memory Footprint Breakdown"
    )
    style_axis(ax, title=title, ylabel="Memory (MiB)", title_size=None)


def _plot_scheduler_step_trace_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
) -> None:
    events = sched_case.sample_event_trace
    if not events:
        ax.text(
            0.5,
            0.5,
            "No sample event trace",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    step_numbers = list(range(1, len(events) + 1))
    step_latencies_ms = [float(e.get("step_ms", 0.0)) for e in events]
    active_reqs = [int(e.get("num_active_requests", 0)) for e in events]
    step_colors = [PHASE_COLORS.get(str(e.get("phase")), "#2980b9") for e in events]
    has_mixed_phase = any(e.get("phase") == "mixed" for e in events)

    ax.bar(
        step_numbers,
        step_latencies_ms,
        color=step_colors,
        alpha=0.8,
        width=0.8,
        label="Step Latency (ms)",
    )
    xlabel = (
        "Scheduler Iteration Step (Orange=Prefill, Purple=Mixed, Blue=Decode)"
        if has_mixed_phase
        else "Scheduler Iteration Step (Orange=Prefill, Blue=Decode)"
    )
    style_axis(
        ax,
        title=f"3. Iteration Step Latency & Active Slots ({len(events)} steps)",
        ylabel="Step Latency (ms)",
        xlabel=xlabel,
        title_size=None,
        grid_alpha=0.35,
    )
    ax.yaxis.label.set_color("#2980b9")

    ax_right = ax.twinx()
    ax_right.plot(
        step_numbers,
        active_reqs,
        color="#27ae60",
        linewidth=1.8,
        label="Active Slots",
    )
    ax_right.set_ylabel("Active Running Requests", color="#27ae60")
    max_cap = sched_case.schedule.max_running_requests
    ax_right.set_ylim(0, max(max_cap + 1, 5))


def _plot_scheduler_latency_percentiles_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
) -> None:
    sched = sched_case.schedule
    entries: list[tuple[str, float, float]] = [
        ("Queue Delay", sched.queue_ms_p50.median, sched.queue_ms_p95.median),
    ]
    if sched.prefill_ms_p50 is not None:
        pf_p95 = sched.prefill_ms_p95.median if sched.prefill_ms_p95 else 0.0
        entries.append(("Prefill", sched.prefill_ms_p50.median, pf_p95))
    entries.append(("TTFT", sched.ttft_ms_p50.median, sched.ttft_ms_p95.median))
    if sched.decode_tpot_ms_p50 is not None:
        tpot_p95 = sched.decode_tpot_ms_p95.median if sched.decode_tpot_ms_p95 else 0.0
        entries.append(("TPOT", sched.decode_tpot_ms_p50.median, tpot_p95))
    entries.extend(
        [
            ("ITL", sched.itl_ms_p50.median, sched.itl_ms_p95.median),
            (
                "End-to-End",
                sched.end_to_end_ms_p50.median,
                sched.end_to_end_ms_p95.median,
            ),
        ]
    )

    categories = [label for label, _, _ in entries]
    p50_vals = [p50 for _, p50, _ in entries]
    p95_vals = [p95 for _, _, p95 in entries]
    x_ticks = list(range(len(categories)))
    bar_width = 0.36

    bars_50 = ax.bar(
        [x - bar_width / 2 for x in x_ticks],
        p50_vals,
        width=bar_width,
        label="P50",
        color="#3498db",
    )
    bars_95 = ax.bar(
        [x + bar_width / 2 for x in x_ticks],
        p95_vals,
        width=bar_width,
        label="P95",
        color="#e74c3c",
    )
    annotate_vertical_bars(ax, (*bars_50, *bars_95))
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=8.5)
    style_axis(
        ax,
        title="4. Request Latency Percentiles (P50 vs P95)",
        ylabel="Latency (ms)",
        title_size=None,
    )


def _plot_lockstep_op_breakdown_panels(
    ax_mod: "Axes",
    ax_cat: "Axes",
    lockstep_case: LockstepCaseRecord,
) -> None:
    breakdown = lockstep_case.op_latency_breakdown
    if not (isinstance(breakdown, dict) and breakdown.get("time_share_by_module")):
        for ax in (ax_mod, ax_cat):
            ax.text(
                0.5,
                0.5,
                "No op latency breakdown profile\n"
                "(rerun with --profiling-mode dedicated-pass)",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        return

    for ax, share_dict, title_prefix, color in (
        (
            ax_mod,
            breakdown.get("time_share_by_module", {}),
            "3. Module Attribution",
            "tab:cyan",
        ),
        (
            ax_cat,
            breakdown.get("time_share_by_kernel_category", {}),
            "4. Kernel Category",
            "tab:olive",
        ),
    ):
        items = list(share_dict.items())[::-1]
        bars = ax.barh(
            [name for name, _ in items],
            [100.0 * share for _, share in items],
            color=color,
            alpha=0.85,
        )
        annotate_horizontal_bars(ax, bars)
        style_axis(
            ax,
            title=f"{title_prefix} (prompt={lockstep_case.prompt_len})",
            xlabel="Share of GPU Time (%)",
            title_size=None,
            grid_alpha=0.3,
            is_dashed_grid=False,
        )


__all__ = [
    "load_results",
    "plot_evolution_and_scaling",
    "plot_profiling_and_optimization",
]
