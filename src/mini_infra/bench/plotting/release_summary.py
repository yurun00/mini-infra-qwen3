"""发版自包含汇总报告（`benchmarks/reports/release/<version>/SUMMARY.md`）渲染模块。

按 `results/release/<version>/{evolution,serving}/` 与 `reports/release/<version>/` 中的
实际产物，确定性地拼装单版本全景 `SUMMARY.md`（包含环境头、截至该版本的跨版本演进表、
Evolution 图、Serving KPI 摘要与每套核心主图，以及白盒执行剖析图与诊断；次级副图与
全扫描点明细保留于各自 `serving/<suite>/REPORT.md`）。
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mini_infra.bench.paths import (
    RELEASE_REPORTS_DIR,
    RELEASE_RESULTS_DIR,
    EngineDomain,
    release_evolution_figure_path,
    release_evolution_result_path,
    release_profiling_figure_path,
    release_serving_report_dir,
    release_summary_path,
)
from mini_infra.bench.plotting.history import load_results
from mini_infra.bench.plotting.report import (
    format_environment_header,
    generate_optimization_guidance,
    markdown_table,
)
from mini_infra.bench.plotting.serving import (
    ServingHeadlineKpis,
    compute_serving_kpis,
    extract_concurrency_series,
    extract_qps_series,
)
from mini_infra.bench.plotting.serving._common import (
    ServingSweepKind,
    extract_suite_spec_sections,
    extract_total_vram_mb,
    format_serving_kpi_cells,
    format_slo_spec_text,
    resolve_serving_suite_display,
    shared_slo_target,
)
from mini_infra.bench.plotting.tidy import BenchmarkRecord
from mini_infra.bench.result import (
    SchedulerBenchmarkRecord,
    load_benchmark_record,
)

_ENGINE_TITLES: dict[EngineDomain, str] = {
    "scheduler": "Scheduler 队列调度基准演进与性能剖析",
    "lockstep": "Lockstep 齐步推理基准演进与性能剖析",
}

# SUMMARY.md 作为版本总览每套 Serving 套件仅内嵌 1 张代表主图；
# 副图（concurrency_scaling_and_slo / qps_interactivity_and_efficiency）留在各自 REPORT.md
_SERVING_FIGURES_BY_KIND: dict[ServingSweepKind, tuple[tuple[str, str], ...]] = {
    "concurrency": (
        ("Concurrency Pareto & Interactivity", "pareto_and_interactivity.png"),
    ),
    "qps": (("Online Serving Load Sweep & SLO", "qps_load_sweep_and_slo.png"),),
}


@dataclass(frozen=True)
class _EvolutionDomainContext:
    engine: EngineDomain
    records: tuple[BenchmarkRecord, ...]
    base: BenchmarkRecord
    target: BenchmarkRecord
    evolution_figure: Path
    profiling_figure: Path


@dataclass(frozen=True)
class _ServingSuiteContext:
    suite_name: str
    kind: ServingSweepKind
    record: SchedulerBenchmarkRecord
    kpi: ServingHeadlineKpis
    slo_text: str
    report_path: Path | None
    figures: tuple[tuple[str, Path], ...]


def relative_markdown_link(target_path: Path, base_dir: Path) -> str:
    """将目标文件路径转为相对 Markdown 目录的 POSIX 链接（同目录带 `./` 前缀）。"""
    rel = Path(os.path.relpath(target_path.resolve(), base_dir.resolve())).as_posix()
    return rel if rel.startswith(".") else f"./{rel}"


def slice_records_up_to_tag(
    records: Sequence[BenchmarkRecord],
    target_tag: str | None,
) -> list[BenchmarkRecord]:
    """按时间序截取截至 `target_tag`（含）的历史记录；`target_tag=None` 返回全部。"""
    if not records:
        return []
    if target_tag is None:
        return list(records)
    matching_indices = [idx for idx, rec in enumerate(records) if rec.tag == target_tag]
    if not matching_indices:
        available = [rec.tag for rec in records]
        raise ValueError(f"未找到 target tag={target_tag!r}，当前可用版本: {available}")
    return list(records[: matching_indices[-1] + 1])


def _select_baseline_record(
    records: Sequence[BenchmarkRecord],
    baseline_tag: str | None,
) -> BenchmarkRecord:
    if baseline_tag is None:
        return records[0]
    for rec in records:
        if rec.tag == baseline_tag:
            return rec
    available = [rec.tag for rec in records]
    raise ValueError(
        f"未找到 baseline tag={baseline_tag!r}，截至目标版本可用: {available}"
    )


def _detect_serving_sweep_kind(record: SchedulerBenchmarkRecord) -> ServingSweepKind:
    _, sweep_sec, _ = extract_suite_spec_sections(record)
    sys_sweep = sweep_sec.get("system")
    if isinstance(sys_sweep, dict) and sys_sweep.get("scheduler_spec") is not None:
        return "concurrency"
    if sweep_sec.get("workload"):
        return "qps"
    distinct_mrr = {c.max_running_requests for c in record.cases}
    return "concurrency" if len(distinct_mrr) > 1 else "qps"


def _collect_evolution_contexts(
    version: str,
    *,
    release_results_dir: Path,
    release_reports_dir: Path,
    baseline_tag: str | None,
    evolution_figure_overrides: Mapping[EngineDomain, Path] | None,
    profiling_figure_overrides: Mapping[EngineDomain, Path] | None,
) -> list[_EvolutionDomainContext]:
    contexts: list[_EvolutionDomainContext] = []
    for engine in ("scheduler", "lockstep"):
        result_path = release_evolution_result_path(
            version, engine, release_results_dir=release_results_dir
        )
        if not result_path.exists():
            continue
        all_records = load_results(release_results_dir, engine=engine)
        sliced = slice_records_up_to_tag(all_records, version)
        if not sliced:
            continue
        base = _select_baseline_record(sliced, baseline_tag)
        target = sliced[-1]
        evo_fig = (
            evolution_figure_overrides[engine]
            if evolution_figure_overrides is not None
            and engine in evolution_figure_overrides
            else release_evolution_figure_path(
                version, engine, release_reports_dir=release_reports_dir
            )
        )
        prof_fig = (
            profiling_figure_overrides[engine]
            if profiling_figure_overrides is not None
            and engine in profiling_figure_overrides
            else release_profiling_figure_path(
                version, engine, release_reports_dir=release_reports_dir
            )
        )
        contexts.append(
            _EvolutionDomainContext(
                engine=engine,
                records=tuple(sliced),
                base=base,
                target=target,
                evolution_figure=evo_fig,
                profiling_figure=prof_fig,
            )
        )
    return contexts


def _collect_serving_contexts(
    version: str,
    *,
    release_results_dir: Path,
    release_reports_dir: Path,
) -> list[_ServingSuiteContext]:
    serving_dir = release_results_dir / version / "serving"
    if not serving_dir.is_dir():
        return []
    contexts: list[_ServingSuiteContext] = []
    for json_path in sorted(serving_dir.glob("*.json")):
        rec = load_benchmark_record(json_path)
        if not isinstance(rec, SchedulerBenchmarkRecord):
            continue
        suite_name = json_path.stem
        kind = _detect_serving_sweep_kind(rec)
        series = (
            extract_concurrency_series(rec)
            if kind == "concurrency"
            else extract_qps_series(rec)
        )
        total_vram_mb = extract_total_vram_mb([rec])
        kpi = compute_serving_kpis(series, total_vram_mb=total_vram_mb)
        slo_text = format_slo_spec_text(shared_slo_target([series]))
        rep_dir = release_serving_report_dir(
            version, suite_name, release_reports_dir=release_reports_dir
        )
        detail_report = rep_dir / "REPORT.md"
        figures = tuple(
            (alt_text, rep_dir / filename)
            for alt_text, filename in _SERVING_FIGURES_BY_KIND[kind]
            if (rep_dir / filename).exists()
        )
        contexts.append(
            _ServingSuiteContext(
                suite_name=suite_name,
                kind=kind,
                record=rec,
                kpi=kpi,
                slo_text=slo_text,
                report_path=detail_report if detail_report.exists() else None,
                figures=figures,
            )
        )
    contexts.sort(key=lambda c: (0 if c.kind == "concurrency" else 1, c.suite_name))
    return contexts


def _render_serving_section(
    serving_contexts: Sequence[_ServingSuiteContext],
    *,
    summary_dir: Path,
    section_heading: str,
) -> list[str]:
    lines: list[str] = [
        section_heading,
        "",
        "| 评测场景 | 负载模型 | Peak Output (tok/s) | Peak Total (tok/s) | Best Interactivity (tok/s/user) | Peak Goodput (tok/s) | Max Load @ ≥90% SLO | Max Load @ ≥99% SLO | Peak Decode MBU | Peak VRAM |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for ctx in serving_contexts:
        display = resolve_serving_suite_display(ctx.suite_name, kind=ctx.kind)
        cells = " | ".join(format_serving_kpi_cells(ctx.kpi))
        lines.append(f"| {display.table_label} | {display.load_model_label} | {cells} |")

    for idx, ctx in enumerate(serving_contexts, start=1):
        display = resolve_serving_suite_display(ctx.suite_name, kind=ctx.kind)
        heading = (
            f"### {idx}. {display.section_heading}"
            if len(serving_contexts) > 1
            else f"### {display.section_heading}"
        )
        lines.extend(["", heading, ""])
        meta_parts = [
            f"套件规范：`{ctx.suite_name}`",
            f"SLO 约束口径：{ctx.slo_text}",
        ]
        if ctx.report_path is not None:
            rep_link = relative_markdown_link(ctx.report_path, summary_dir)
            meta_parts.append(f"[完整扫描点明细报告]({rep_link})")
        lines.append("- " + " · ".join(meta_parts))
        for alt_text, fig_path in ctx.figures:
            fig_link = relative_markdown_link(fig_path, summary_dir)
            lines.extend(["", f"![{alt_text}]({fig_link})"])
    return lines


def render_release_summary(
    version: str,
    *,
    release_results_dir: Path = RELEASE_RESULTS_DIR,
    release_reports_dir: Path = RELEASE_REPORTS_DIR,
    baseline_tag: str | None = None,
    summary_path: Path | None = None,
    evolution_figure_overrides: Mapping[EngineDomain, Path] | None = None,
    profiling_figure_overrides: Mapping[EngineDomain, Path] | None = None,
) -> Path:
    """渲染并写入版本自包含汇总报告 `reports/release/<version>/SUMMARY.md`。

    自动聚合该版本已存在的 Evolution 跨版本演进表与图、Serving KPI 摘要与每套核心主图，
    以及白盒执行剖析图与诊断。
    """
    out_path = (
        summary_path
        if summary_path is not None
        else release_summary_path(version, release_reports_dir=release_reports_dir)
    )
    summary_dir = out_path.parent

    evo_contexts = _collect_evolution_contexts(
        version,
        release_results_dir=release_results_dir,
        release_reports_dir=release_reports_dir,
        baseline_tag=baseline_tag,
        evolution_figure_overrides=evolution_figure_overrides,
        profiling_figure_overrides=profiling_figure_overrides,
    )
    serving_contexts = _collect_serving_contexts(
        version,
        release_results_dir=release_results_dir,
        release_reports_dir=release_reports_dir,
    )
    if not evo_contexts and not serving_contexts:
        raise FileNotFoundError(
            f"未在 {release_results_dir / version} 下找到可汇总的 evolution 或 serving 结果"
        )

    lines: list[str] = []
    if len(evo_contexts) == 1 and not serving_contexts:
        ctx = evo_contexts[0]
        title = f"# {version} — {_ENGINE_TITLES[ctx.engine]}报告"
        evo_ref = relative_markdown_link(ctx.evolution_figure, summary_dir)
        prof_ref = relative_markdown_link(ctx.profiling_figure, summary_dir)
        lines.extend(
            [
                title,
                "",
                format_environment_header(ctx.target, ctx.base),
                "",
                markdown_table(ctx.records, ctx.base),
                "",
                "## 一、跨版本演化与扩展趋势 (Evolution & Scaling Across Releases)",
                "",
                f"![Evolution & Scaling]({evo_ref})",
                "",
                generate_optimization_guidance(
                    ctx.target,
                    profiling_figure_ref=prof_ref,
                    section_heading="## 二、白盒执行剖析与优化指引 (White-Box Execution Anatomy & Next Steps)",
                ),
                "",
            ]
        )
    elif len(evo_contexts) == 1:
        ctx = evo_contexts[0]
        evo_ref = relative_markdown_link(ctx.evolution_figure, summary_dir)
        prof_ref = relative_markdown_link(ctx.profiling_figure, summary_dir)
        # 先黑盒（Evolution 宏观演进 + Serving 在线压力扫描），后白盒（微观执行剖析）
        lines.extend(
            [
                f"# Release {version} — 基准评测与演进汇总报告",
                "",
                format_environment_header(ctx.target, ctx.base),
                "",
                markdown_table(ctx.records, ctx.base),
                "",
                "## 一、跨版本演化与扩展趋势 (Evolution & Scaling Across Releases)",
                "",
                f"![Evolution & Scaling]({evo_ref})",
                "",
                *_render_serving_section(
                    serving_contexts,
                    summary_dir=summary_dir,
                    section_heading="## 二、在线服务压力扫描摘要 (Serving Load & SLO Benchmarks)",
                ),
                "",
                generate_optimization_guidance(
                    ctx.target,
                    profiling_figure_ref=prof_ref,
                    section_heading="## 三、白盒执行剖析与优化指引 (White-Box Execution Anatomy & Next Steps)",
                ),
                "",
            ]
        )
    elif len(evo_contexts) > 1:
        lines.append(f"# Release {version} — 多引擎基准评测与演进汇总报告")
        for ctx in evo_contexts:
            evo_ref = relative_markdown_link(ctx.evolution_figure, summary_dir)
            lines.extend(
                [
                    "",
                    f"## {_ENGINE_TITLES[ctx.engine]}",
                    "",
                    format_environment_header(ctx.target, ctx.base),
                    "",
                    markdown_table(ctx.records, ctx.base),
                    "",
                    "### 跨版本演化与扩展趋势 (Evolution & Scaling Across Releases)",
                    "",
                    f"![Evolution & Scaling ({ctx.engine})]({evo_ref})",
                ]
            )
        if serving_contexts:
            lines.extend(
                [
                    "",
                    *_render_serving_section(
                        serving_contexts,
                        summary_dir=summary_dir,
                        section_heading="## 在线服务压力扫描摘要 (Serving Load & SLO Benchmarks)",
                    ),
                ]
            )
        for ctx in evo_contexts:
            prof_ref = relative_markdown_link(ctx.profiling_figure, summary_dir)
            guidance = generate_optimization_guidance(
                ctx.target,
                profiling_figure_ref=prof_ref,
                section_heading=(
                    f"## 白盒执行剖析与优化指引（{ctx.engine} · White-Box Execution Anatomy）"
                ),
            )
            lines.extend(["", guidance])
        lines.append("")
    else:
        lines.extend(
            [
                f"# Release {version} — Serving 基准评测汇总报告",
                "",
                format_environment_header(serving_contexts[0].record),
                "",
                *_render_serving_section(
                    serving_contexts,
                    summary_dir=summary_dir,
                    section_heading="## 一、在线服务压力扫描摘要 (Serving Load & SLO Benchmarks)",
                ),
                "",
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


__all__ = [
    "relative_markdown_link",
    "render_release_summary",
    "slice_records_up_to_tag",
]
