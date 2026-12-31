"""对比两个单用例 Benchmark 记录，生成多维对比图与 Markdown 对比表。"""

from pathlib import Path

import pandas as pd

from mini_infra.bench.plotting._style import (
    create_panel_grid,
    save_figure,
    style_axis,
)
from mini_infra.bench.plotting.tidy import (
    MetricPlotSpec,
    RecordInput,
    records_to_wide_df,
    resolve_plot_specs,
    wide_to_tidy_df,
)

# 耗时类指标（越小越好，变化比计算为 base / target 加速比）
_LATENCY_KEYS = frozenset(
    {
        "ttft_ms",
        "tpot_ms",
        "decode_tpot_ms_p50",
        "decode_tpot_ms_p95",
        "decode_tpot_ms_p99",
        "e2e_wall_ms",
        "makespan_ms",
        "queue_ms_p95",
        "queue_ms_p99",
        "initial_remote_kv_wait_ms_p50",
        "initial_remote_kv_wait_ms_p95",
        "initial_remote_kv_wait_ms_p99",
        "prefill_ms_p50",
        "prefill_ms_p95",
        "prefill_ms_p99",
        "ttft_ms_p95",
        "ttft_ms_p99",
        "end_to_end_ms_p95",
        "end_to_end_ms_p99",
        "itl_ms_p50",
        "itl_ms_p95",
        "itl_ms_p99",
        "itl_ms_max",
    }
)
# 吞吐/利用率类指标（越大越好，变化比计算为 target / base 提升比）
_THROUGHPUT_KEYS = frozenset(
    {
        "throughput_tok_s",
        "total_throughput_tok_s",
        "throughput_req_s",
        "slot_utilization",
        "running_capacity_utilization",
        "attainment_rate",
        "goodput_req_s",
        "goodput_tok_s",
    }
)
# 显存容量类指标（以 MiB 绝对增量展示变化）
_MEMORY_MB_KEYS = frozenset(
    {
        "peak_allocated_mb",
        "peak_live_kv_cache_mb",
        "peak_kv_cache_pool_mb",
    }
)
# 占比类指标（tidy 阶段已 *100，以百分点绝对增量展示变化）
_FRACTION_KEYS = frozenset({"cache_management_fraction"})


def generate_comparison_table(
    rec1: RecordInput,
    rec2: RecordInput,
    label1: str,
    label2: str,
) -> str:
    """基于对齐宽表与边界感知规格生成双记录 Markdown 对比表。"""
    wide_df, specs, tidy_df = _prepare_comparison_data(rec1, rec2, label1, label2)
    row_a = wide_df.iloc[0]
    row_b = wide_df.iloc[1]

    gpu_info = (
        row_a["gpu"]
        if row_a["gpu"] == row_b["gpu"]
        else f"{row_a['gpu']} vs {row_b['gpu']}"
    )
    engines = {row_a["engine"], row_b["engine"]}
    boundary_note = (
        "跨边界对比 (`lockstep` vs `scheduler`，已仅保留跨边界共享指标)"
        if len(engines) > 1
        else f"同域对比 (`{next(iter(engines))}`)"
    )

    lines = [
        f"### 引擎性能对比：`{label1}` vs `{label2}`",
        f"- **对比类型**：{boundary_note}",
        f"- **测试设备**：{gpu_info}",
        f"- **基准 (A)**：`{label1}` (commit: `{row_a['commit']}`, {row_a['workload_desc']})",
        f"- **对比 (B)**：`{label2}` (commit: `{row_b['commit']}`, {row_b['workload_desc']})",
        "",
        f"| 评测指标 | 基准 A (`{label1}`) | 对比 B (`{label2}`) | 相对变化 (B vs A) |",
        "| :--- | :-: | :-: | :-: |",
    ]

    for spec in specs:
        sub = tidy_df[tidy_df["metric_key"] == spec.metric_key].sort_values("order_idx")
        if len(sub) < 2:
            continue
        val_a = float(sub.iloc[0]["median"])
        val_b = float(sub.iloc[1]["median"])
        delta_str = _format_delta(spec.metric_key, val_a, val_b)
        lines.append(f"| {spec.title} | {val_a:.2f} | {val_b:.2f} | {delta_str} |")

    return "\n".join(lines)


def plot_mode_comparison(
    rec1: RecordInput,
    rec2: RecordInput,
    label1: str,
    label2: str,
    out_path: Path,
    title: str | None = None,
) -> None:
    """绘制两份单 Case 结果的跨指标对比图。"""
    wide_df, specs, tidy_df = _prepare_comparison_data(rec1, rec2, label1, label2)
    fig, flat_axes = create_panel_grid(len(specs), ncols=3, panel_size=(5.5, 4.2))

    for spec_idx, spec in enumerate(specs):
        ax = flat_axes[spec_idx]
        sub = tidy_df[tidy_df["metric_key"] == spec.metric_key].sort_values("order_idx")
        if sub.empty:
            ax.set_axis_off()
            continue

        xs = list(range(len(sub)))
        ys = sub["median"].tolist()
        stds = sub["std"].tolist()
        ax.plot(xs, ys, marker="o", markersize=8, linewidth=2.2, color="#2980b9")
        if any(s > 0 for s in stds):
            ax.errorbar(
                xs,
                ys,
                yerr=stds,
                fmt="none",
                ecolor="#2980b9",
                capsize=4,
                alpha=0.7,
            )
        for x_pos, y_val in zip(xs, ys):
            ax.annotate(
                f"{y_val:.2f}",
                xy=(x_pos, y_val),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(sub["label"].tolist())
        ax.margins(x=0.25, y=0.15)
        style_axis(ax, title=f"{spec_idx + 1}. {spec.title}", ylabel=spec.ylabel)

    gpu_name = wide_df.iloc[0]["gpu"]
    default_title = f"Benchmark Comparison: {label1} vs {label2} [{gpu_name}]"
    save_figure(fig, out_path, title or default_title, suptitle_size=13.0)
    print(f"对比图已保存至: {out_path}")


def _prepare_comparison_data(
    rec1: RecordInput,
    rec2: RecordInput,
    label1: str,
    label2: str,
) -> tuple[pd.DataFrame, list[MetricPlotSpec], pd.DataFrame]:
    wide_df = records_to_wide_df([rec1, rec2], labels=[label1, label2])
    if len(wide_df) > 2 and "medium" in set(wide_df["scale"]):
        wide_df = wide_df[wide_df["scale"] == "medium"].reset_index(drop=True)
    specs = resolve_plot_specs([rec1, rec2])
    tidy_df = wide_to_tidy_df(wide_df, specs)
    present_keys = set(tidy_df["metric_key"].unique()) if not tidy_df.empty else set()
    specs = [s for s in specs if s.metric_key in present_keys]
    return wide_df, specs, tidy_df


def _format_delta(metric_key: str, val_a: float, val_b: float) -> str:
    if metric_key in _MEMORY_MB_KEYS:
        return f"{val_b - val_a:+.1f} MiB"
    if metric_key in _FRACTION_KEYS:
        return f"{val_b - val_a:+.2f} pp"
    if metric_key in _LATENCY_KEYS:
        ratio = val_a / val_b if val_b > 0 else 1.0
        return f"**{ratio:.2f}x**"
    if metric_key in _THROUGHPUT_KEYS:
        ratio = val_b / val_a if val_a > 0 else 1.0
        return f"**{ratio:.2f}x**"
    return f"{val_b - val_a:+.2f}"


__all__ = [
    "generate_comparison_table",
    "plot_mode_comparison",
]
