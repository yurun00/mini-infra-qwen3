"""历史版本演化与单点深度剖析可视化（自顶向下拆解：公开编排入口 -> 独立单面板渲染纯函
数）。"""

import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.gridspec import SubplotSpec

from mini_infra.bench.paths import RELEASE_RESULTS_DIR, EngineDomain
from mini_infra.bench.plotting._style import (
    PHASE_COLORS,
    SCALE_MARKERS,
    SCALE_ORDER,
    SCALE_PALETTE,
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
    CaseRecord,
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

_MIB = float(1024**2)
_BUDGETED_POLICY_RE = re.compile(
    r"(token-budget|chunked-prefill|ragged-batch)\((?:token_budget=)?(\d+)\)"
)


def _resolve_model_title(records: Sequence[BenchmarkRecord]) -> str:
    """提取记录集合中的去重模型名列表，用于图表总标题。"""
    names = list(dict.fromkeys(r.model.model for r in records if r.model.model))
    return " / ".join(names) if names else "Model"


def _format_figure_subtitle(rec: BenchmarkRecord) -> str:
    """组装图表顶部副标题：硬件/VRAM、模型与精度、运行时版本及统计口径。"""
    parts: list[str] = []
    gpu = rec.env.get("gpu")
    total_vram_mb = rec.env.get("total_memory_mb")
    if gpu:
        if isinstance(total_vram_mb, int | float) and total_vram_mb > 0:
            parts.append(f"{gpu} ({total_vram_mb / 1024.0:.1f} GiB)")
        else:
            parts.append(str(gpu))

    dtype_name = rec.model.dtype.removeprefix("torch.")
    parts.append(f"{rec.model.model} ({dtype_name})")

    torch_ver = rec.env.get("torch")
    if torch_ver:
        parts.append(f"PyTorch {torch_ver}")

    primary_case = extract_primary_case(rec)
    warmup = rec.config.get("warmup", primary_case.warmup)
    repeats = rec.config.get("repeats", primary_case.repeats)
    parts.append(f"median ± std (warmup={warmup}, repeats={repeats})")

    if rec.git.get("dirty"):
        parts.append("* dirty git tree")
    return "  |  ".join(parts)


def load_results(
    results_dir: Path | None = None,
    *,
    engine: EngineDomain | None = None,
) -> list[BenchmarkRecord]:
    """加载发版历史记录并强制校验每个文件只包含 1 个标杆 Case。

    - 指定 `engine` 时，扫描 `<results_dir>/<version>/evolution/{engine}.json`（自动隔离
      `archive_v0_synthetic/<version>/scheduler.json` 等冻结归档目录）；
    - 未指定 `engine` 且传入自定义目录时，按扁平 `*.json` 加载；
    - 均未指定时默认加载 `RELEASE_RESULTS_DIR/*/evolution/lockstep.json`。
    """
    target_dir = results_dir if results_dir is not None else RELEASE_RESULTS_DIR
    if not target_dir.exists():
        return []
    if engine is not None:
        json_files = sorted(target_dir.glob(f"*/evolution/{engine}.json"))
    elif results_dir is None:
        json_files = sorted(target_dir.glob("*/evolution/lockstep.json"))
    else:
        json_files = sorted(target_dir.glob("*.json"))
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
    subtitle = _format_figure_subtitle(validated_records[-1])
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"版本演进与多规模趋势图已保存：{out_path}")


def plot_profiling_and_optimization(
    target_rec: RecordInput,
    out_path: Path,
) -> None:
    """绘制当前版本白盒执行剖析与 Feature 诊断图（支持 Lockstep 与 Scheduler 双域）。

    Scheduler 路径聚焦与黑盒（Evolution / Serving）零重叠的白盒信息：
    Row 1（2 列）：墙钟时间归因 + 迭代阶段分布、当前版本 7 段显存拆解；
    Row 2（全宽）：Iteration Step Trace 微观时序轨迹；
    Row 3（条件式）：按激活 Feature 动态渲染（1~3 项用 1xN，>=4 项自动排 2 列网格）。
    """
    plt = import_pyplot()
    validated_target = validate_benchmark_record(target_rec, require_single_case=True)

    if isinstance(validated_target, SchedulerBenchmarkRecord):
        sched_case = extract_primary_case(validated_target)
        feature_renderers = _collect_scheduler_feature_panels(sched_case)
        n_feat = len(feature_renderers)

        if n_feat == 0:
            fig = plt.figure(figsize=(15.5, 9.8), layout="constrained")
            outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.08)
            row1 = outer[0].subgridspec(1, 2, wspace=0.08)
            trace_slot = outer[1]
            feat_slots: list[SubplotSpec] = []
        elif n_feat <= 3:
            fig = plt.figure(figsize=(15.5, 14.0), layout="constrained")
            outer = fig.add_gridspec(3, 1, height_ratios=[1.10, 0.94, 1.06], hspace=0.08)
            row1 = outer[0].subgridspec(1, 2, wspace=0.08)
            trace_slot = outer[1]
            if n_feat == 1:
                feat_grid = outer[2].subgridspec(
                    1, 3, width_ratios=[0.18, 0.64, 0.18], wspace=0.04
                )
                feat_slots = [feat_grid[0, 1]]
            else:
                feat_grid = outer[2].subgridspec(1, n_feat, wspace=0.08)
                feat_slots = [feat_grid[0, idx] for idx in range(n_feat)]
        else:
            feat_cols = 2 if n_feat == 4 else 3
            feat_rows = math.ceil(n_feat / feat_cols)
            fig = plt.figure(figsize=(15.5, 17.6), layout="constrained")
            outer = fig.add_gridspec(3, 1, height_ratios=[1.02, 0.88, 1.92], hspace=0.08)
            row1 = outer[0].subgridspec(1, 2, wspace=0.08)
            trace_slot = outer[1]
            feat_grid = outer[2].subgridspec(
                feat_rows, feat_cols, hspace=0.14, wspace=0.10
            )
            feat_slots = [
                feat_grid[idx // feat_cols, idx % feat_cols] for idx in range(n_feat)
            ]

        _plot_scheduler_walltime_and_phase_panel(fig, row1[0, 0], sched_case)
        ax_mem = fig.add_subplot(row1[0, 1])
        _plot_target_memory_breakdown_panel(ax_mem, validated_target)
        ax_trace = fig.add_subplot(trace_slot)
        _plot_scheduler_step_trace_panel(ax_trace, sched_case)

        for feat_idx, (render_fn, slot) in enumerate(zip(feature_renderers, feat_slots)):
            render_fn(fig, slot, 4 + feat_idx)
        title_kind = "White-Box Execution Anatomy"
    else:
        lockstep_case = extract_primary_case(validated_target)
        fig = plt.figure(figsize=(15.0, 9.8), layout="constrained")
        grid = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.08)
        ax_ceil = fig.add_subplot(grid[0, 0])
        ax_mem = fig.add_subplot(grid[0, 1])
        ax_mod = fig.add_subplot(grid[1, 0])
        ax_cat = fig.add_subplot(grid[1, 1])
        _plot_lockstep_ceiling_panel(ax_ceil, lockstep_case)
        _plot_target_memory_breakdown_panel(ax_mem, validated_target)
        _plot_lockstep_op_breakdown_panels(ax_mod, ax_cat, lockstep_case)
        title_kind = "White-Box Profiling & Op Breakdown"

    model_label = _resolve_model_title([validated_target])
    suptitle = f"{model_label}: {title_kind} ({resolve_record_label(validated_target)})"
    subtitle = _format_figure_subtitle(validated_target)
    save_figure(fig, out_path, suptitle, subtitle=subtitle)
    print(f"当前版本白盒剖析图已保存：{out_path}")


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
# 单点剖析图：通用健康面板（Panel 1 ~ 4）
# ============================================================================


def _plot_lockstep_ceiling_panel(ax: "Axes", lockstep_case: LockstepCaseRecord) -> None:
    gpu_busy = (
        lockstep_case.gpu_time_ratio.median
        if lockstep_case.gpu_time_ratio is not None
        else 0.0
    )
    eff = lockstep_case.efficiency
    ceil_items = [
        (
            "Prefill MFU",
            100.0 * ((eff.prefill_mfu if eff is not None else None) or 0.0),
            "#e67e22",
        ),
        (
            "Decode MFU",
            100.0 * ((eff.decode_mfu if eff is not None else None) or 0.0),
            "#e74c3c",
        ),
        (
            "Decode MBU",
            100.0 * ((eff.decode_mbu if eff is not None else None) or 0.0),
            "#2980b9",
        ),
        ("GPU Busy", 100.0 * gpu_busy, "#27ae60"),
    ]
    names = [name for name, _, _ in ceil_items]
    vals = [val for _, val, _ in ceil_items]
    colors = [color for _, _, color in ceil_items]
    bars = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
    annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=8.5, y_offset=3.0)
    ax.set_ylim(0, max(110.0, max(vals, default=0.0) * 1.18))
    style_axis(
        ax,
        title="1. Hardware Ceiling Utilization (MFU / MBU / Busy)",
        ylabel="Utilization (%)",
        title_size=10.5,
    )


def _extract_phase_step_stats(
    sched_case: SchedulerCaseRecord,
) -> list[tuple[str, float, float | None, str]]:
    """提取各调度阶段（Prefill / Mixed / Decode）的步数与均步耗时（ms）。"""
    sched = sched_case.schedule
    events = sched_case.sample_event_trace
    phase_latencies: dict[str, list[float]] = {"prefill": [], "mixed": [], "decode": []}
    for ev in events:
        ph = str(ev.get("phase", "")).lower()
        if ph in phase_latencies:
            phase_latencies[ph].append(float(ev.get("step_ms", 0.0)))

    def _mean_or_none(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    n_prefill = (
        sched.num_prefill_steps.median
        if sched.num_prefill_steps is not None
        else float(len(phase_latencies["prefill"]))
    )
    n_mixed = (
        sched.num_mixed_steps.median
        if sched.num_mixed_steps is not None
        else float(len(phase_latencies["mixed"]))
    )
    n_decode = (
        sched.num_decode_steps.median
        if sched.num_decode_steps is not None
        else float(len(phase_latencies["decode"]))
    )

    mean_pf = _mean_or_none(phase_latencies["prefill"])
    mean_mx = (
        sched.mean_mixed_step_ms.median
        if sched.mean_mixed_step_ms is not None and sched.mean_mixed_step_ms.median > 0.0
        else _mean_or_none(phase_latencies["mixed"])
    )
    mean_dc = (
        sched.mean_decode_step_ms.median
        if sched.mean_decode_step_ms is not None
        and sched.mean_decode_step_ms.median > 0.0
        else _mean_or_none(phase_latencies["decode"])
    )

    items: list[tuple[str, float, float | None, str]] = []
    for label, count, mean_ms, color_key in (
        ("Prefill", n_prefill, mean_pf, "prefill"),
        ("Mixed", n_mixed, mean_mx, "mixed"),
        ("Decode", n_decode, mean_dc, "decode"),
    ):
        if count > 0.0:
            items.append((label, count, mean_ms, PHASE_COLORS[color_key]))
    return items


def _plot_scheduler_walltime_and_phase_panel(
    fig: "Figure",
    slot: "SubplotSpec",
    sched_case: SchedulerCaseRecord,
) -> None:
    """Scheduler Panel 1（纯白盒）：上方迭代阶段步数与均时，下方墙钟时间归因。"""
    sub = slot.subgridspec(2, 1, height_ratios=[2.35, 0.78], hspace=0.22)
    ax_phase = fig.add_subplot(sub[0])
    ax_time = fig.add_subplot(sub[1])

    # 上方：各阶段步数与均步耗时拆解（早期未饱和版本附加 Slot / Padding 浪费提示）
    phase_items = _extract_phase_step_stats(sched_case)
    pack = sched_case.packing
    note_parts: list[str] = []
    if phase_items:
        total_steps = sum(cnt for _, cnt, _, _ in phase_items)
        names = [name for name, _, _, _ in phase_items]
        counts = [cnt for _, cnt, _, _ in phase_items]
        colors = [color for _, _, _, color in phase_items]
        bars = ax_phase.bar(names, counts, color=colors, alpha=0.88, width=0.46)
        for bar, (_, cnt, mean_ms, _) in zip(bars, phase_items):
            pct = 100.0 * cnt / total_steps if total_steps > 0 else 0.0
            label_text = (
                f"{cnt:.0f} ({pct:.0f}%)\n{mean_ms:.1f} ms"
                if mean_ms is not None and mean_ms > 0.0
                else f"{cnt:.0f} ({pct:.0f}%)"
            )
            ax_phase.annotate(
                label_text,
                xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#2c3e50",
            )
        ax_phase.set_ylim(0, max(counts) * 1.56)
        note_parts.append(f"Total: {total_steps:.0f} steps")
    else:
        ax_phase.text(
            0.5,
            0.5,
            "No step phase statistics",
            ha="center",
            va="center",
            transform=ax_phase.transAxes,
        )
        ax_phase.set_yticks([])

    if pack is not None:
        if pack.slot_utilization.median < 0.995:
            note_parts.append(f"Slot Util: {pack.slot_utilization.median * 100:.1f}%")
        if pack.padding_efficiency.median < 0.995:
            note_parts.append(f"Padding Eff: {pack.padding_efficiency.median * 100:.1f}%")

    style_axis(
        ax_phase,
        title="1. Step Phase Breakdown & Wall-Time Attribution",
        ylabel="Steps",
        xlabel="  |  ".join(note_parts),
        title_size=10.5,
    )
    if note_parts:
        ax_phase.xaxis.label.set_fontsize(7.8)
        ax_phase.xaxis.label.set_color("#55606e")

    # 下方：端到端墙钟时间构成（100% 横向堆叠条）
    sched = sched_case.schedule
    wall_ms = sched_case.e2e_wall_ms.median
    total_model_ms = (
        sched_case.e2e_model_ms.median
        if sched_case.e2e_model_ms is not None
        else sched.busy_ms.median
    )
    draft_ms = (
        sched_case.speculative_metrics.draft_model_ms.median
        if sched_case.speculative_metrics is not None
        else 0.0
    )
    target_model_ms = max(0.0, total_model_ms - draft_ms)
    cache_ms = sched.cache_management_ms.median
    sched_ms = sched.scheduler_ms.median if sched.scheduler_ms is not None else 0.0
    kv_wait_ms = (
        sched_case.offloading_metrics.transfer_wait_ms.median
        if sched_case.offloading_metrics is not None
        else 0.0
    )
    denom_ms = max(wall_ms, target_model_ms + draft_ms + cache_ms + sched_ms + kv_wait_ms)
    other_ms = max(
        0.0, denom_ms - (target_model_ms + draft_ms + cache_ms + sched_ms + kv_wait_ms)
    )

    segments: list[tuple[str, float, str]] = []
    if denom_ms > 0:
        model_label = "Target Model" if draft_ms > 0 else "GPU Model"
        segments.append((model_label, 100.0 * target_model_ms / denom_ms, "#2980b9"))
        if draft_ms > 0:
            segments.append(("Draft Model", 100.0 * draft_ms / denom_ms, "#9b59b6"))
        if cache_ms > 0:
            segments.append(("Cache/H2D", 100.0 * cache_ms / denom_ms, "#e67e22"))
        if kv_wait_ms > 0:
            segments.append(("KV Wait", 100.0 * kv_wait_ms / denom_ms, "#1abc9c"))
        if sched_ms > 0:
            segments.append(("CPU Sched", 100.0 * sched_ms / denom_ms, "#e74c3c"))
        other_pct = 100.0 * other_ms / denom_ms
        if other_pct >= 0.2:
            segments.append(("Other/Idle", other_pct, "#95a5a6"))

    left = 0.0
    for seg_label, seg_pct, seg_color in segments:
        ax_time.barh(
            [0],
            [seg_pct],
            left=left,
            height=0.52,
            color=seg_color,
            alpha=0.88,
            label=f"{seg_label} ({seg_pct:.1f}%)",
        )
        if seg_pct >= 10.0:
            ax_time.text(
                left + seg_pct / 2.0,
                0.0,
                f"{seg_pct:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=8.0,
                fontweight="bold",
            )
        left += seg_pct

    ax_time.set_xlim(0, 100)
    ax_time.set_ylim(-0.55, 0.55)
    ax_time.set_yticks([])
    ax_time.set_xlabel("")
    ax_time.grid(True, axis="x", linestyle="--", alpha=0.35)
    for spine in ("top", "right", "left"):
        ax_time.spines[spine].set_visible(False)

    busy_ms = sched.busy_ms.median
    if sched.host_submit_ms is not None and busy_ms > 0:
        hs_ms = sched.host_submit_ms.median
        hs_pct = 100.0 * hs_ms / busy_ms
        time_title = (
            f"Wall-Time Share (%)  |  Host Submit: {hs_pct:.1f}% of busy ({hs_ms:.0f} ms)"
        )
    else:
        time_title = "Wall-Time Share (%)"
    ax_time.set_title(time_title, fontsize=9.0, color="#2c3e50", pad=4)
    if segments:
        ax_time.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.34),
            ncol=min(len(segments), 3),
            fontsize=7.3,
            frameon=False,
            handlelength=1.1,
            columnspacing=0.9,
        )


def _order_record_cases(cases: Sequence[CaseRecord]) -> list[CaseRecord]:
    order_map = {name: idx for idx, name in enumerate(SCALE_ORDER)}
    return sorted(cases, key=lambda c: order_map.get(c.scale or "", 99))


def _cudagraph_memory_mb(case_obj: CaseRecord) -> float:
    if not isinstance(case_obj, SchedulerCaseRecord):
        return 0.0
    cg = case_obj.cudagraph_capture_profile
    if cg is None:
        return 0.0
    ws_bytes = cg.piecewise.workspace_bytes if cg.piecewise is not None else 0
    total_bytes = cg.static_buffer_bytes + cg.capture_allocated_bytes + ws_bytes
    return total_bytes / _MIB


def _plot_target_memory_breakdown_panel(
    ax: "Axes",
    target_rec: BenchmarkRecord,
) -> None:
    """Panel 2：当前版本各 Scale（S / M / L）精细显存构成堆叠图。"""
    ordered_cases = _order_record_cases(target_rec.cases)
    has_spec = any(
        isinstance(c, SchedulerCaseRecord) and c.speculative_metrics is not None
        for c in ordered_cases
    )
    weight_bytes_raw = (
        target_rec.model_cost.get("weight_bytes") if target_rec.model_cost else None
    )
    model_weight_mb = (
        float(weight_bytes_raw) / _MIB
        if isinstance(weight_bytes_raw, int | float) and weight_bytes_raw > 0
        else None
    )
    total_vram_raw = target_rec.env.get("total_memory_mb")
    total_vram_mb = (
        float(total_vram_raw)
        if isinstance(total_vram_raw, int | float) and total_vram_raw > 0
        else None
    )

    series: dict[str, list[float]] = {
        "target_weights": [],
        "draft_or_base": [],
        "live_kv": [],
        "free_kv_pool": [],
        "cudagraph": [],
        "activation": [],
        "fragmentation": [],
    }
    x_labels: list[str] = []

    for case_obj in ordered_cases:
        mem = case_obj.memory
        baseline = mem.baseline_allocated_mb
        if model_weight_mb is not None:
            target_weights = (
                min(model_weight_mb, baseline) if baseline > 0 else model_weight_mb
            )
        elif mem.weights_mb is not None:
            target_weights = mem.weights_mb
        else:
            target_weights = baseline
        draft_or_base = max(0.0, baseline - target_weights) if baseline > 0 else 0.0
        live_kv = mem.kv_cache.peak_live_kv_cache_mb
        pool_kv = mem.kv_cache.peak_kv_cache_pool_mb
        free_kv_pool = max(0.0, pool_kv - live_kv)
        cg_mb = _cudagraph_memory_mb(case_obj)
        kv_footprint = max(live_kv, pool_kv)
        activation = max(0.0, mem.dynamic_peak_mb - kv_footprint - cg_mb)
        frag = mem.fragmentation_mb

        series["target_weights"].append(target_weights)
        series["draft_or_base"].append(draft_or_base)
        series["live_kv"].append(live_kv)
        series["free_kv_pool"].append(free_kv_pool)
        series["cudagraph"].append(cg_mb)
        series["activation"].append(activation)
        series["fragmentation"].append(frag)

        scale_label = case_obj.scale or "single"
        x_labels.append(f"{scale_label}\n(reqs={case_obj.num_total_requests})")

    component_specs = (
        ("target_weights", "Target Weights" if has_spec else "Weights", "#7f8c8d", 0.0),
        (
            "draft_or_base",
            "Draft Weights & Base" if has_spec else "Base Overhead",
            "#95a5a6",
            1.0,
        ),
        ("live_kv", "Live KV Cache", "#2980b9", 0.5),
        ("free_kv_pool", "Free KV Pool", "#85c1e9", 0.5),
        ("cudagraph", "CUDA Graph & WS", "#9b59b6", 0.5),
        ("activation", "Dynamic Activation", "#16a085", 0.5),
        ("fragmentation", "Allocator Frag.", "#e67e22", 0.5),
    )

    xs = list(range(len(ordered_cases)))
    bar_width = 0.46 if len(xs) > 1 else 0.36
    bottom = [0.0] * len(xs)

    for key, label, color, min_threshold in component_specs:
        vals = series[key]
        if not any(v > min_threshold for v in vals):
            continue
        ax.bar(
            xs,
            vals,
            bottom=bottom,
            width=bar_width,
            color=color,
            alpha=0.88,
            label=label,
        )
        bottom = [b + v for b, v in zip(bottom, vals)]

    for x_pos, top_mb in zip(xs, bottom):
        if top_mb <= 0:
            continue
        if total_vram_mb is not None:
            vram_pct = 100.0 * top_mb / total_vram_mb
            note = f"{top_mb:.0f} MiB\n({vram_pct:.0f}% VRAM)"
        else:
            note = f"{top_mb:.0f} MiB"
        ax.annotate(
            note,
            xy=(x_pos, top_mb),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#2c3e50",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    max_top_mb = max(bottom, default=0.0)
    if max_top_mb > 0:
        ax.set_ylim(0, max_top_mb * 1.45)
    ax.legend(
        loc="upper center",
        fontsize=7.3,
        ncol=3,
        framealpha=0.90,
        columnspacing=0.9,
        handlelength=1.2,
    )
    primary_case = extract_primary_case(target_rec)
    moved_bytes = primary_case.memory.kv_cache.cache_realign_moved_bytes
    realign_note = (
        f"Dense cache realign moved ({primary_case.scale or 'primary'}): "
        f"{moved_bytes / _MIB:.1f} MiB"
        if moved_bytes > 0
        else ""
    )
    title = (
        f"2. Current Release Memory Breakdown ({total_vram_mb / 1024.0:.1f} GiB VRAM)"
        if total_vram_mb is not None
        else "2. Current Release Memory Breakdown"
    )
    style_axis(
        ax, title=title, ylabel="Memory (MiB)", xlabel=realign_note, title_size=10.5
    )
    if realign_note:
        ax.xaxis.label.set_fontsize(7.8)
        ax.xaxis.label.set_color("#55606e")


def _plot_scheduler_step_trace_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
) -> None:
    """Scheduler Panel 3：步级耗时轨迹，Speculative / 多 Token 步叠加每步有效产出
    Token。"""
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
    draft_latencies_ms = [float(e.get("draft_model_ms", 0.0)) for e in events]
    has_step_draft_split = any(d > 0.0 for d in draft_latencies_ms)
    active_reqs = [int(e.get("num_active_requests", 0)) for e in events]
    gen_tokens = [int(e.get("num_generated_tokens", 0)) for e in events]
    step_colors = [PHASE_COLORS.get(str(e.get("phase")), "#2980b9") for e in events]
    has_mixed_phase = any(e.get("phase") == "mixed" for e in events)
    avg_tokens_per_step = sum(gen_tokens) / len(events)
    is_multi_token_emit = sched_case.speculative_metrics is not None or any(
        gen > act for gen, act in zip(gen_tokens, active_reqs)
    )

    if has_step_draft_split:
        target_and_prep_ms = [
            total - draft for total, draft in zip(step_latencies_ms, draft_latencies_ms)
        ]
        ax.bar(
            step_numbers,
            target_and_prep_ms,
            color=step_colors,
            alpha=0.84,
            width=0.8,
        )
        ax.bar(
            step_numbers,
            draft_latencies_ms,
            bottom=target_and_prep_ms,
            color="#16a085",
            alpha=0.88,
            width=0.8,
            label="Draft Model (stacked)",
        )
        ax.margins(y=0.18)
        ax.legend(loc="upper left", fontsize=7.3, framealpha=0.85)
    else:
        ax.bar(
            step_numbers,
            step_latencies_ms,
            color=step_colors,
            alpha=0.82,
            width=0.8,
            label="Step Latency (ms)",
        )
    phase_parts = ["Orange=Prefill"]
    if has_mixed_phase:
        phase_parts.append("Purple=Mixed")
    phase_parts.append("Blue=Decode")
    if has_step_draft_split:
        phase_parts.append("Teal=Draft")
    xlabel = f"Iteration Step ({', '.join(phase_parts)})"
    style_axis(
        ax,
        title=(
            f"3. Iteration Step Trace "
            f"({len(events)} steps, avg {avg_tokens_per_step:.1f} tok/step)"
        ),
        ylabel="Step Latency (ms)",
        xlabel=xlabel,
        title_size=10.5,
        grid_alpha=0.35,
    )
    ax.yaxis.label.set_color("#2980b9")

    ax_right = ax.twinx()
    max_cap = sched_case.schedule.max_running_requests
    if is_multi_token_emit:
        ax_right.plot(
            step_numbers,
            active_reqs,
            color="#27ae60",
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            label="Active Reqs",
        )
        ax_right.plot(
            step_numbers,
            gen_tokens,
            color="#c0392b",
            linewidth=1.7,
            marker="o",
            markersize=2.4,
            alpha=0.9,
            label="Emitted Tokens / Step",
        )
        ax_right.set_ylabel("Active Reqs / Emitted Tokens", color="#2c3e50")
        peak_right = max(max(gen_tokens, default=0), max_cap, 4)
        ax_right.set_ylim(0, peak_right * 1.22 + 1)
        ax_right.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
    else:
        ax_right.plot(
            step_numbers,
            active_reqs,
            color="#27ae60",
            linewidth=1.8,
            label="Active Reqs",
        )
        ax_right.set_ylabel("Active Running Requests", color="#27ae60")
        ax_right.set_ylim(0, max(max_cap + 1, 5))


# ============================================================================
# 单点剖析图：条件渲染 Active Feature Diagnostics（Row 3）
# ============================================================================

_FeaturePanelRenderer = Callable[["Figure", "SubplotSpec", int], None]


def _parse_budgeted_policy(engine_config: str) -> tuple[str, int] | None:
    match = _BUDGETED_POLICY_RE.search(engine_config)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _collect_scheduler_feature_panels(
    sched_case: SchedulerCaseRecord,
) -> list[_FeaturePanelRenderer]:
    """按当前版本实际启用的 Feature 收集第 3 行条件诊断面板渲染器。"""
    renderers: list[_FeaturePanelRenderer] = []

    paged = sched_case.memory.kv_cache.paged_cache
    if paged is not None and paged.num_blocks > 0:
        renderers.append(
            lambda fig, slot, panel_number: _plot_paged_kv_feature_panel(
                fig.add_subplot(slot), sched_case, panel_number
            )
        )

    policy_info = _parse_budgeted_policy(sched_case.engine_config)
    if policy_info is not None:
        policy_name, token_budget = policy_info
        renderers.append(
            lambda fig, slot, panel_number, pn=policy_name, tb=token_budget: (
                _plot_batching_policy_feature_panel(
                    fig.add_subplot(slot), sched_case, panel_number, pn, tb
                )
            )
        )

    if sched_case.speculative_metrics is not None:
        renderers.append(
            lambda fig, slot, panel_number: _plot_speculative_feature_panel(
                fig.add_subplot(slot), sched_case, panel_number
            )
        )

    if sched_case.offloading_metrics is not None:
        renderers.append(
            lambda fig, slot, panel_number: _plot_offloading_feature_panel(
                fig.add_subplot(slot), sched_case, panel_number
            )
        )

    if sched_case.cudagraph_capture_profile is not None:
        renderers.append(
            lambda fig, slot, panel_number: _plot_cudagraph_feature_panel(
                fig, slot, sched_case, panel_number
            )
        )

    if (
        sched_case.schedule.num_preemptions is not None
        and sched_case.schedule.num_preemptions.median > 0
    ):
        renderers.append(
            lambda fig, slot, panel_number: _plot_preemption_feature_panel(
                fig.add_subplot(slot), sched_case, panel_number
            )
        )

    return renderers


def _plot_paged_kv_feature_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
) -> None:
    """Feature 面板：Paged KV Cache physical block pool 利用率与 Prefix Caching。"""
    paged = sched_case.memory.kv_cache.paged_cache
    assert paged is not None
    is_prefix_active = (
        sched_case.paged_cache_config is not None
        and sched_case.paged_cache_config.prefix_caching
        and paged.prefix_cache_queried_tokens > 0
    )
    total_allocs = paged.block_cold_allocation_count + paged.block_reuse_count
    reuse_pct = (
        100.0 * paged.block_reuse_count / total_allocs if total_allocs > 0 else 0.0
    )
    pool_peak_pct = (
        100.0 * paged.peak_used_blocks / paged.num_blocks if paged.num_blocks > 0 else 0.0
    )

    items: list[tuple[str, float, str]] = []
    if is_prefix_active:
        prompt_toks = paged.prefix_cache_queried_tokens
        hit_toks = paged.initial_prefix_cache_hit_tokens
        hit_rate_pct = 100.0 * hit_toks / prompt_toks if prompt_toks > 0 else 0.0
        items.append(
            ("Prefix\nHit", hit_rate_pct, "#27ae60" if hit_rate_pct > 0 else "#95a5a6")
        )
    if paged.mean_block_utilization is not None:
        items.append(("Block\nFill", 100.0 * paged.mean_block_utilization, "#3498db"))
    items.append(("Block\nReuse", reuse_pct, "#2980b9"))
    items.append(("KV Pool\nPeak", pool_peak_pct, "#8e44ad"))

    bars = ax.bar(
        [name for name, _, _ in items],
        [val for _, val, _ in items],
        color=[color for _, _, color in items],
        alpha=0.88,
        width=0.48,
    )
    annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=7.9, y_offset=2.5)
    ax.set_ylim(0, 118)
    ax.tick_params(axis="x", labelsize=8.2)

    if is_prefix_active:
        prompt_toks = paged.prefix_cache_queried_tokens
        hit_toks = paged.initial_prefix_cache_hit_tokens
        hit_rate_pct = 100.0 * hit_toks / prompt_toks if prompt_toks > 0 else 0.0
        hit_desc = (
            f"Hit: 0/{prompt_toks} tok (independent)"
            if hit_toks == 0
            else f"Hit: {hit_toks}/{prompt_toks} tok (saved {hit_rate_pct:.1f}%)"
        )
        note = (
            f"{hit_desc} | Evictions: {paged.prefix_cache_block_eviction_count}\n"
            f"block_size={paged.block_size} | Peak: {paged.peak_used_blocks}/{paged.num_blocks} blks"
        )
        title = f"{panel_number}. Feature: Paged KV & Prefix Caching"
    else:
        note = (
            f"block_size={paged.block_size} | "
            f"Peak: {paged.peak_used_blocks}/{paged.num_blocks} blks\n"
            f"Cold allocs: {paged.block_cold_allocation_count} | "
            f"Reuses: {paged.block_reuse_count}"
        )
        title = f"{panel_number}. Feature: Paged KV Cache"

    style_axis(
        ax,
        title=title,
        ylabel="Ratio (%)",
        xlabel=note,
        title_size=10.0,
    )
    ax.xaxis.label.set_fontsize(7.4)
    ax.xaxis.label.set_color("#55606e")


def _plot_batching_policy_feature_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
    policy_name: str,
    token_budget: int,
) -> None:
    """Feature 面板：Token Budget / Chunked Prefill / Ragged Batch 预算填充与切块统计。"""
    sched = sched_case.schedule
    pm_tokens = [
        int(e["num_scheduled_tokens"])
        for e in sched_case.sample_event_trace
        if str(e.get("phase", "")).lower() in ("prefill", "mixed")
        and e.get("num_scheduled_tokens") is not None
    ]
    peak_toks = (
        sched.max_prefill_step_tokens.median
        if sched.max_prefill_step_tokens is not None
        else (float(max(pm_tokens)) if pm_tokens else 0.0)
    )
    mean_toks = (
        sched.mean_prefill_step_tokens.median
        if sched.mean_prefill_step_tokens is not None
        else (sum(pm_tokens) / len(pm_tokens) if pm_tokens else None)
    )

    items: list[tuple[str, float, str]] = [("Peak P/M\nStep", peak_toks, "#2980b9")]
    if mean_toks is not None:
        items.append(("Mean P/M\nStep", mean_toks, "#16a085"))

    bars = ax.bar(
        [name for name, _, _ in items],
        [val for _, val, _ in items],
        color=[color for _, _, color in items],
        alpha=0.88,
        width=0.44,
    )
    for bar, (_, val, _) in zip(bars, items):
        pct = 100.0 * val / token_budget if token_budget > 0 else 0.0
        ax.annotate(
            f"{val:.0f} ({pct:.0f}%)",
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.9,
            color="#2c3e50",
        )
    ax.axhline(
        token_budget,
        color="#c0392b",
        linestyle="--",
        linewidth=1.4,
        label=f"Budget = {token_budget} tok",
    )
    y_top = max(float(token_budget), peak_toks, mean_toks or 0.0) * 1.32
    ax.set_ylim(0, max(y_top, 1.0))
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.88)

    line1_parts: list[str] = []
    if sched.num_prefill_chunks is not None:
        line1_parts.append(f"Chunks: {sched.num_prefill_chunks.median:.0f}")
    if sched.max_prefill_step_ms is not None:
        line1_parts.append(f"Max P/M step: {sched.max_prefill_step_ms.median:.1f} ms")
    line2_parts: list[str] = []
    if sched.num_oversize_prefill_steps is not None:
        line2_parts.append(f"Oversize: {sched.num_oversize_prefill_steps.median:.0f}")
    if sched.max_consecutive_prefill_steps is not None:
        line2_parts.append(
            f"Max streak: {sched.max_consecutive_prefill_steps.median:.0f}"
        )
    if sched.num_mixed_steps is not None and sched.num_mixed_steps.median > 0:
        line2_parts.append(f"Mixed: {sched.num_mixed_steps.median:.0f} steps")

    note_lines = [p for p in (" | ".join(line1_parts), " | ".join(line2_parts)) if p]
    style_axis(
        ax,
        title=f"{panel_number}. Feature: Batching Policy ({policy_name})",
        ylabel="Scheduled Tokens / Step",
        xlabel="\n".join(note_lines),
        title_size=10.0,
    )
    ax.xaxis.label.set_fontsize(7.4)
    ax.xaxis.label.set_color("#55606e")


def _plot_speculative_feature_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
) -> None:
    sm = sched_case.speculative_metrics
    assert sm is not None
    per_pos = sm.acceptance_rate_per_pos
    if per_pos:
        pos_labels = [f"pos {pos_number}" for pos_number in range(1, len(per_pos) + 1)]
        rates = [100.0 * stat.median for stat in per_pos]
        stds = [100.0 * stat.std for stat in per_pos]
        xs = list(range(len(per_pos)))
        bars = ax.bar(xs, rates, color="#16a085", alpha=0.85, width=0.52)
        if any(s > 0 for s in stds):
            ax.errorbar(
                xs,
                rates,
                yerr=stds,
                fmt="none",
                ecolor="#1f2d3d",
                capsize=3,
                alpha=0.65,
            )
        ax.plot(xs, rates, color="#0e6655", marker="o", markersize=4.5, linewidth=1.6)
        annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=7.8, y_offset=2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(pos_labels, fontsize=8.3)
        ax.set_ylim(0, 118)
        ylabel = "Per-Position Acceptance (%)"
    else:
        bars = ax.bar(
            ["Acceptance Rate"],
            [100.0 * sm.acceptance_rate.median],
            color="#16a085",
            alpha=0.85,
            width=0.4,
        )
        annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=8.0)
        ax.set_ylim(0, 118)
        ylabel = "Acceptance Rate (%)"

    total_model_ms = (
        sched_case.e2e_model_ms.median
        if sched_case.e2e_model_ms is not None
        else sched_case.schedule.busy_ms.median
    )
    target_model_ms = max(0.0, total_model_ms - sm.draft_model_ms.median)
    n_draft = sm.num_draft_forward_steps.median
    n_verify = sm.num_target_verify_steps.median
    c_suffix = ""
    if n_draft > 0.0 and n_verify > 0.0 and target_model_ms > 0.0:
        c_ratio = (sm.draft_model_ms.median / n_draft) / (target_model_ms / n_verify)
        c_suffix = f" | c={c_ratio:.2f}"
    draft_share_pct = (
        100.0 * sm.draft_model_ms.median / total_model_ms if total_model_ms > 0 else 0.0
    )
    draft_kv_mb = sm.draft_kv_cache_pool_bytes / _MIB
    prep_suffix = (
        f" (Prep {sm.draft_prepare_ms.median:.0f} ms)"
        if sm.draft_prepare_ms.median > 0.0
        else ""
    )
    all_acc_suffix = (
        f" | All-Acc: {sm.all_accepted_rate.median * 100:.1f}%"
        if sm.all_accepted_rate is not None
        else ""
    )
    note = (
        f"Acc: {sm.acceptance_rate.median * 100:.1f}%{all_acc_suffix} | "
        f"τ: {sm.mean_acceptance_length.median:.2f} tok/rd{c_suffix}\n"
        f"Draft: {draft_share_pct:.1f}% model{prep_suffix} | Draft KV: {draft_kv_mb:.0f} MiB"
    )
    style_axis(
        ax,
        title=f"{panel_number}. Feature: Speculative Decoding (k={sm.num_speculative_tokens})",
        ylabel=ylabel,
        xlabel=note,
        title_size=10.0,
    )
    ax.xaxis.label.set_fontsize(7.4)
    ax.xaxis.label.set_color("#55606e")


def _plot_offloading_feature_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
) -> None:
    """Feature 面板：KV Cache Offloading 的 L2 命中、cpu offload pool 峰值与隐藏占比。"""
    om = sched_case.offloading_metrics
    assert om is not None
    l2_hit_pct = 100.0 * om.offload_hit_rate.median
    cpu_peak_pct = (
        100.0 * om.peak_used_cpu_blocks.median / om.num_cpu_blocks
        if om.num_cpu_blocks > 0
        else 0.0
    )
    total_xfer_ms = om.store_transfer_ms.median + om.load_transfer_ms.median
    if om.hidden_transfer_ratio is not None:
        hidden_pct = 100.0 * om.hidden_transfer_ratio.median
    elif total_xfer_ms > 0.0:
        hidden_pct = (
            100.0 * max(0.0, total_xfer_ms - om.transfer_wait_ms.median) / total_xfer_ms
        )
    else:
        hidden_pct = 0.0

    items: list[tuple[str, float, str]] = [
        ("L2\nHit", l2_hit_pct, "#27ae60" if l2_hit_pct > 0 else "#95a5a6"),
        ("CPU Pool\nPeak", cpu_peak_pct, "#8e44ad"),
        ("Transfer\nHidden", hidden_pct, "#16a085"),
    ]
    n_loads = om.num_sync_load_jobs.median + om.num_async_load_jobs.median
    if n_loads > 0.0:
        async_load_pct = 100.0 * om.num_async_load_jobs.median / n_loads
        items.append(("Async\nLoad", async_load_pct, "#2980b9"))

    bars = ax.bar(
        [name for name, _, _ in items],
        [val for _, val, _ in items],
        color=[color for _, _, color in items],
        alpha=0.88,
        width=0.48,
    )
    annotate_vertical_bars(ax, bars, fmt="{:.1f}%", fontsize=7.9, y_offset=2.5)
    ax.set_ylim(0, 118)
    ax.tick_params(axis="x", labelsize=8.2)

    cpu_pool_mb = om.cpu_pool_bytes / _MIB
    note = (
        f"D2H: {om.store_gb_per_s.median:.1f} GB/s ({om.store_transfer_ms.median:.1f} ms) | "
        f"H2D: {om.load_gb_per_s.median:.1f} GB/s ({om.load_transfer_ms.median:.1f} ms) | "
        f"Wait: {om.transfer_wait_ms.median:.1f} ms\n"
        f"Pool: {om.peak_used_cpu_blocks.median:.0f}/{om.num_cpu_blocks} blks "
        f"({cpu_pool_mb:.0f} MiB) | Overlap: {om.num_overlapped_steps.median:.0f} steps | "
        f"Evict/Skip: {om.num_evicted_cpu_blocks.median:.0f}/"
        f"{om.num_skipped_store_blocks.median:.0f}"
    )
    style_axis(
        ax,
        title=f"{panel_number}. Feature: KV Offloading ({om.transfer_backend})",
        ylabel="Ratio (%)",
        xlabel=note,
        title_size=10.0,
    )
    ax.xaxis.label.set_fontsize(7.4)
    ax.xaxis.label.set_color("#55606e")


def _plot_cudagraph_feature_panel(
    fig: "Figure",
    slot: "SubplotSpec",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
) -> None:
    cg = sched_case.cudagraph_capture_profile
    assert cg is not None
    sched = sched_case.schedule

    dispatch_counts: tuple[float, float, float] | None = None
    if (
        sched.num_full_cudagraph_steps is not None
        and sched.num_piecewise_cudagraph_steps is not None
        and sched.num_eager_steps is not None
    ):
        counts = (
            sched.num_full_cudagraph_steps.median,
            sched.num_piecewise_cudagraph_steps.median,
            sched.num_eager_steps.median,
        )
        if sum(counts) > 0.0:
            dispatch_counts = counts

    if dispatch_counts is not None:
        sub = slot.subgridspec(2, 1, height_ratios=[2.15, 0.85], hspace=0.14)
        ax = fig.add_subplot(sub[0])
        ax_disp: Axes | None = fig.add_subplot(sub[1])
    else:
        ax = fig.add_subplot(slot)
        ax_disp = None

    step_groups: list[tuple[str, float, float]] = []
    if sched.mean_decode_step_ms is not None and sched.mean_decode_step_ms.median > 0:
        dec_hs = (
            sched.mean_decode_host_submit_ms.median
            if sched.mean_decode_host_submit_ms is not None
            else 0.0
        )
        step_groups.append(("Decode Step", sched.mean_decode_step_ms.median, dec_hs))
    if sched.mean_mixed_step_ms is not None and sched.mean_mixed_step_ms.median > 0:
        mix_hs = (
            sched.mean_mixed_host_submit_ms.median
            if sched.mean_mixed_host_submit_ms is not None
            else 0.0
        )
        step_groups.append(("Mixed Step", sched.mean_mixed_step_ms.median, mix_hs))

    if step_groups:
        xs = list(range(len(step_groups)))
        bar_width = 0.34
        bars_step = ax.bar(
            [x - bar_width / 2 for x in xs],
            [step_ms for _, step_ms, _ in step_groups],
            width=bar_width,
            color="#2980b9",
            alpha=0.88,
            label="Mean Step (ms)",
        )
        bars_hs = ax.bar(
            [x + bar_width / 2 for x in xs],
            [hs_ms for _, _, hs_ms in step_groups],
            width=bar_width,
            color="#f39c12",
            alpha=0.9,
            label="Host Submit (ms)",
        )
        annotate_vertical_bars(
            ax, (*bars_step, *bars_hs), fmt="{:.2f}", fontsize=7.8, y_offset=2.5
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([label for label, _, _ in step_groups], fontsize=8.5)
        max_bar_val = max(max(step_ms, hs_ms) for _, step_ms, hs_ms in step_groups)
        ax.set_ylim(0, max_bar_val * 1.68)
        ax.legend(fontsize=7.4, loc="upper center", ncol=2, frameon=True, framealpha=0.88)
        ylabel = "Latency (ms/step)"
    else:
        cg_mem_items = [
            ("Static Buf", cg.static_buffer_bytes / _MIB, "#2980b9"),
            ("Graph Alloc", cg.capture_allocated_bytes / _MIB, "#8e44ad"),
            (
                "PW Workspace",
                (cg.piecewise.workspace_bytes if cg.piecewise is not None else 0) / _MIB,
                "#16a085",
            ),
        ]
        bars = ax.bar(
            [name for name, _, _ in cg_mem_items],
            [val for _, val, _ in cg_mem_items],
            color=[color for _, _, color in cg_mem_items],
            alpha=0.88,
            width=0.48,
        )
        annotate_vertical_bars(ax, bars, fmt="{:.2f}", fontsize=7.8)
        ax.margins(y=0.22)
        ylabel = "Memory (MiB)"

    bucket_parts: list[str] = []
    if cg.captured_batch_sizes:
        bucket_parts.append(f"Full={len(cg.captured_batch_sizes)}")
    if cg.piecewise is not None:
        bucket_parts.append(
            f"PW={len(cg.piecewise.captured_token_sizes)}x{cg.piecewise.num_segments}seg"
        )
    cg_mem_mb = _cudagraph_memory_mb(sched_case)
    pad_eff_suffix = (
        f" | Pad Eff: {sched.cudagraph_padding_efficiency.median * 100:.1f}%"
        if sched.cudagraph_padding_efficiency is not None
        else ""
    )
    note = (
        f"Mode: {cg.cudagraph_mode} | Capture: {cg.capture_ms:.0f} ms{pad_eff_suffix}\n"
        f"{', '.join(bucket_parts) or 'no buckets'} | Mem: {cg_mem_mb:.1f} MiB"
    )
    style_axis(
        ax,
        title=f"{panel_number}. Feature: CUDA Graph",
        ylabel=ylabel,
        xlabel="" if ax_disp is not None else note,
        title_size=10.0,
    )
    if ax_disp is not None:
        assert dispatch_counts is not None
        n_full, n_pw, n_eager = dispatch_counts
        total_dispatch_steps = n_full + n_pw + n_eager
        disp_segments = [
            (label, count, color)
            for label, count, color in (
                ("Full", n_full, "#27ae60"),
                ("Piecewise", n_pw, "#9b59b6"),
                ("Eager", n_eager, "#95a5a6"),
            )
            if count > 0.0
        ]
        left = 0.0
        for seg_label, seg_count, seg_color in disp_segments:
            seg_pct = 100.0 * seg_count / total_dispatch_steps
            ax_disp.barh(
                [0],
                [seg_pct],
                left=left,
                height=0.52,
                color=seg_color,
                alpha=0.88,
                label=f"{seg_label} ({seg_count:.0f}, {seg_pct:.0f}%)",
            )
            if seg_pct >= 12.0:
                ax_disp.text(
                    left + seg_pct / 2.0,
                    0.0,
                    f"{seg_pct:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.6,
                    fontweight="bold",
                )
            left += seg_pct
        ax_disp.set_xlim(0, 100)
        ax_disp.set_ylim(-0.55, 0.55)
        ax_disp.set_yticks([])
        ax_disp.set_xticks([])
        for spine in ("top", "right", "left", "bottom"):
            ax_disp.spines[spine].set_visible(False)
        ax_disp.set_title(
            f"Step Dispatch Share ({total_dispatch_steps:.0f} steps)",
            fontsize=8.3,
            color="#2c3e50",
            pad=2,
        )
        ax_disp.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=min(len(disp_segments), 3),
            fontsize=7.1,
            frameon=False,
            handlelength=1.0,
            columnspacing=0.8,
        )
        ax_disp.set_xlabel(note, labelpad=24)
        ax_disp.xaxis.label.set_fontsize(7.3)
        ax_disp.xaxis.label.set_color("#55606e")
    else:
        ax.xaxis.label.set_fontsize(7.5)
        ax.xaxis.label.set_color("#55606e")


def _plot_preemption_feature_panel(
    ax: "Axes",
    sched_case: SchedulerCaseRecord,
    panel_number: int,
) -> None:
    sched = sched_case.schedule
    assert sched.num_preemptions is not None
    preemptions = sched.num_preemptions.median
    recomputed = (
        sched.num_recomputed_tokens.median
        if sched.num_recomputed_tokens is not None
        else 0.0
    )
    computed_prompt = (
        sched.num_computed_prompt_tokens.median
        if sched.num_computed_prompt_tokens is not None
        else 0.0
    )
    recomputed_pct = 100.0 * recomputed / computed_prompt if computed_prompt > 0 else 0.0

    items = [
        ("Preemptions", preemptions, "#e74c3c"),
        ("Recomputed\nTokens", recomputed, "#e67e22"),
    ]
    bars = ax.bar(
        [name for name, _, _ in items],
        [val for _, val, _ in items],
        color=[color for _, _, color in items],
        alpha=0.88,
        width=0.46,
    )
    annotate_vertical_bars(ax, bars, fmt="{:.0f}", fontsize=8.2, y_offset=2.5)
    ax.margins(y=0.22)
    note = (
        f"Recomputed share: {recomputed_pct:.1f}% of computed prompt tokens"
        if computed_prompt > 0
        else "Recompute preemption events observed"
    )
    style_axis(
        ax,
        title=f"{panel_number}. Feature: Preemption (Recompute)",
        ylabel="Count",
        xlabel=note,
        title_size=10.0,
    )
    ax.xaxis.label.set_fontsize(7.6)
    ax.xaxis.label.set_color("#55606e")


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
        ax.margins(x=0.18)
        style_axis(
            ax,
            title=f"{title_prefix} (prompt={lockstep_case.prompt_len})",
            xlabel="Share of GPU Time (%)",
            title_size=10.5,
            grid_alpha=0.3,
            is_dashed_grid=False,
        )


__all__ = [
    "load_results",
    "plot_evolution_and_scaling",
    "plot_profiling_and_optimization",
]
