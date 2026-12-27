"""CLI 子命令：mini-infra bench plot (history / compare / serving)

性能可视化与对比图表绘制入口。
支持按 lockstep / scheduler 子目录读取 benchmarks/results/history/{lockstep,scheduler}
并生成 benchmarks/reports/{lockstep,scheduler}/ 报告与演进剖析图表，以及消费多 Case
Serving 扫描结果生成 Pareto / Interactivity / Load Sweep / SLO Goodput 正式报告。
"""

import argparse
from pathlib import Path
from typing import Any

from mini_infra.bench.paths import (
    LOCKSTEP_REPORTS_DIR,
    LOCKSTEP_RESULT_HISTORY_DIR,
    RESULT_HISTORY_DIR,
    SCHEDULER_REPORTS_DIR,
    SCHEDULER_RESULT_HISTORY_DIR,
)
from mini_infra.bench.plotting.compare import (
    generate_comparison_table,
    plot_mode_comparison,
)
from mini_infra.bench.plotting.history import (
    load_results,
    plot_evolution_and_scaling,
    plot_profiling_and_optimization,
)
from mini_infra.bench.plotting.report import (
    format_environment_header,
    generate_optimization_guidance,
    markdown_table,
)
from mini_infra.bench.plotting.serving import (
    generate_compare_concurrency_report,
    generate_compare_qps_report,
    generate_concurrency_report,
    generate_qps_report,
    plot_compare_concurrency_pareto,
    plot_compare_concurrency_scaling_and_slo,
    plot_compare_qps_interactivity_and_efficiency,
    plot_compare_qps_load_sweep_and_slo,
    plot_concurrency_pareto,
    plot_concurrency_scaling_and_slo,
    plot_qps_interactivity_and_efficiency,
    plot_qps_load_sweep_and_slo,
)
from mini_infra.bench.plotting.tidy import resolve_record_label
from mini_infra.bench.result import load_benchmark_record


def _add_history_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument(
        "-e",
        "--engine",
        dest="engine",
        choices=["all", "lockstep", "scheduler"],
        default="all",
        help="要生成的历史演进报告引擎分支（默认: all，同时生成 lockstep 与 scheduler 报告）",
    )
    p.add_argument("--baseline", help="作为基准的 tag，默认最早的结果")
    p.add_argument("--target", help="作为当前深度剖析对象的 tag，默认最新的结果")
    p.add_argument(
        "--evolution-figure",
        type=Path,
        default=None,
        help="自定义演进趋势图输出路径",
    )
    p.add_argument(
        "--profiling-figure",
        type=Path,
        default=None,
        help="自定义剖析与优化图输出路径",
    )
    p.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="自定义汇总报告 SUMMARY.md 输出路径",
    )
    return p


def _add_compare_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument(
        "file_a",
        type=Path,
        help="待比较的第一个 benchmark JSON 文件路径 (通常为 baseline)",
    )
    p.add_argument(
        "file_b",
        type=Path,
        help="待比较的第二个 benchmark JSON 文件路径 (通常为实验组/优化版)",
    )
    p.add_argument(
        "-o",
        "--output-figure",
        type=Path,
        default=Path("benchmark_comparison.png"),
        help="对比图表输出路径 (PNG/PDF，默认: ./benchmark_comparison.png)",
    )
    p.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="可选：将生成的 Markdown 详细对比表格保存至独立文件",
    )
    p.add_argument(
        "--label-a",
        type=str,
        default=None,
        help="文件 A 的图例标签 (默认根据 JSON 中的 mode 与 tag 自动推断)",
    )
    p.add_argument(
        "--label-b",
        type=str,
        default=None,
        help="文件 B 的图例标签 (默认根据 JSON 中的 mode 与 tag 自动推断)",
    )
    p.add_argument(
        "--title",
        type=str,
        default=None,
        help="图表顶部主标题 (可选)",
    )
    return p


def _add_single_serving_args(
    p: argparse.ArgumentParser,
    *,
    file_help: str,
) -> argparse.ArgumentParser:
    p.add_argument("file", type=Path, help=file_help)
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认：输入 JSON 同目录）",
    )
    return p


def _add_compare_serving_args(
    p: argparse.ArgumentParser,
    *,
    files_help: str,
    default_dir_name: str,
) -> argparse.ArgumentParser:
    p.add_argument("files", type=Path, nargs="+", help=files_help)
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help=f"输出目录（默认：单文件时为输入 JSON 同目录，多文件时为 ./{default_dir_name}）",
    )
    p.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="各输入 JSON 的自定义图例标签（须与输入文件数一致）",
    )
    p.add_argument(
        "--percentile",
        choices=["p50", "p95", "p99"],
        default="p95",
        help="多系列对比主线分位数（默认: p95，附淡色 P50–P99 尾带）",
    )
    return p


def _register_serving_subparsers(serving_parser: argparse.ArgumentParser) -> None:
    serving_subs = serving_parser.add_subparsers(dest="serving_subcommand", required=True)

    conc_parser = serving_subs.add_parser(
        "concurrency",
        help="单配置并发扫描（mrr）报告：全分位 Pareto + 硬件效率 + 并发扩展",
    )
    _add_single_serving_args(
        conc_parser,
        file_help="单配置并发扫描 JSON（如 concurrency-pareto-serving 结果）",
    )
    conc_parser.set_defaults(func=_handle_serving_concurrency)

    qps_parser = serving_subs.add_parser(
        "qps",
        help="单配置 QPS 压测报告：QPS 临界拐点 / Goodput + Interactivity / 硬件效率",
    )
    _add_single_serving_args(
        qps_parser,
        file_help="单配置到达率扫描 JSON（如 arrival-rate-slo-sweep 结果）",
    )
    qps_parser.set_defaults(func=_handle_serving_qps)

    cmp_conc_parser = serving_subs.add_parser(
        "compare-concurrency",
        help="多策略/多文件并发前沿对比（Pareto 散点保留每条曲线的 mrr 标记）",
    )
    _add_compare_serving_args(
        cmp_conc_parser,
        files_help="单文件多策略 JSON（如 chunked-prefill-vs-ragged-batch-pareto）或多份并发 JSON",
        default_dir_name="serving_compare_concurrency",
    )
    cmp_conc_parser.set_defaults(func=_handle_serving_compare_concurrency)

    cmp_qps_parser = serving_subs.add_parser(
        "compare-qps",
        help="多配置/多文件 QPS 临界拐点与 SLO Goodput 叠加对比（保留 mrr 语义）",
    )
    _add_compare_serving_args(
        cmp_qps_parser,
        files_help="单文件多配置或多份 QPS 压力扫描 JSON（如不同版本的 arrival-rate-slo-sweep）",
        default_dir_name="serving_compare_qps",
    )
    cmp_qps_parser.set_defaults(func=_handle_serving_compare_qps)


def register_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """在 bench 下注册 plot 组及 history/compare/serving 子命令。"""
    plot_parser = subparsers.add_parser("plot", help="性能图表绘制与对比分析")
    plot_subs = plot_parser.add_subparsers(dest="plot_subcommand", required=True)

    history_parser = plot_subs.add_parser(
        "history", help="读取 results/history/ 生成跨版本演化与深度剖析图表"
    )
    _add_history_args(history_parser)
    history_parser.set_defaults(func=_handle_history)

    compare_parser = plot_subs.add_parser(
        "compare", help="对比两个独立 benchmark JSON 结果并绘制多维对比图"
    )
    _add_compare_args(compare_parser)
    compare_parser.set_defaults(func=_handle_compare)

    serving_parser = plot_subs.add_parser(
        "serving",
        help="绘制 Serving 压力扫描报告（concurrency / qps / compare-concurrency / compare-qps）",
    )
    _register_serving_subparsers(serving_parser)
    return plot_parser


def _render_single_history_report(
    records: list[Any],
    domain_title: str,
    summary_path: Path,
    evolution_figure: Path,
    profiling_figure: Path,
    baseline_tag: str | None = None,
    target_tag: str | None = None,
) -> None:
    base = (
        next((r for r in records if r.tag == baseline_tag), records[0])
        if baseline_tag
        else records[0]
    )
    target = (
        next((r for r in records if r.tag == target_tag), records[-1])
        if target_tag
        else records[-1]
    )

    env_header = format_environment_header(target, base)
    table = markdown_table(records, base)
    guidance = generate_optimization_guidance(target)

    content = [
        f"# {domain_title}",
        "",
        env_header,
        "",
        table,
        "",
        "## 一、跨版本演化与扩展趋势 (Evolution & Scaling Across Releases)",
        "",
        f"![Evolution & Scaling](./{evolution_figure.name})",
        "",
        guidance,
        "",
    ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(content) + "\n", encoding="utf-8")
    print(f"=== {domain_title} ===")
    print(table)
    print(f"\n汇总报告已保存：{summary_path}")

    try:
        plot_evolution_and_scaling(records, base, evolution_figure)
        plot_profiling_and_optimization(target, profiling_figure)
    except ImportError:
        print("未安装 matplotlib，跳过绘图（pip install -e '.[bench]'）")


def _handle_history(args: argparse.Namespace) -> int:
    engine = args.engine
    targets: list[tuple[str, str, Path, Path]] = []
    if engine in ("all", "lockstep"):
        targets.append(
            (
                "lockstep",
                "Lockstep 齐步推理基准演进与性能剖析报告",
                LOCKSTEP_RESULT_HISTORY_DIR,
                LOCKSTEP_REPORTS_DIR,
            )
        )
    if engine in ("all", "scheduler"):
        targets.append(
            (
                "scheduler",
                "Scheduler 队列调度基准演进与性能剖析报告",
                SCHEDULER_RESULT_HISTORY_DIR,
                SCHEDULER_REPORTS_DIR,
            )
        )

    rendered_any = False
    for domain_key, domain_title, hist_dir, rep_dir in targets:
        records = load_results(hist_dir)
        if not records:
            if engine != "all":
                print(
                    f"{hist_dir} 中没有结果，请先运行 mini-infra bench {domain_key} case"
                )
                return 1
            continue

        rendered_any = True
        summary_path = args.summary_path or (rep_dir / "SUMMARY.md")
        evolution_figure = args.evolution_figure or (
            rep_dir / "evolution_and_scaling.png"
        )
        profiling_figure = args.profiling_figure or (
            rep_dir / "profiling_and_optimization.png"
        )
        _render_single_history_report(
            records=records,
            domain_title=domain_title,
            summary_path=summary_path,
            evolution_figure=evolution_figure,
            profiling_figure=profiling_figure,
            baseline_tag=args.baseline,
            target_tag=args.target,
        )

    if not rendered_any:
        print(
            f"{RESULT_HISTORY_DIR} 中没有结果，请先运行 mini-infra bench lockstep case 或 scheduler case"
        )
        return 1

    return 0


def _handle_compare(args: argparse.Namespace) -> int:
    rec1 = load_benchmark_record(args.file_a, require_single_case=True)
    rec2 = load_benchmark_record(args.file_b, require_single_case=True)

    label1 = resolve_record_label(rec1, args.label_a)
    label2 = resolve_record_label(rec2, args.label_b)

    table_md = generate_comparison_table(rec1, rec2, label1, label2)
    print()
    print(table_md)
    print()

    if args.output_markdown:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(table_md + "\n", encoding="utf-8")
        print(f"Markdown 对比表格已保存至: {args.output_markdown}")

    try:
        plot_mode_comparison(rec1, rec2, label1, label2, args.output_figure, args.title)
    except ImportError:
        print("未安装 matplotlib，跳过生成对比图（请运行 pip install -e '.[bench]'）")
    return 0


def _resolve_compare_out_dir(
    files: list[Path],
    output_dir: Path | None,
    default_multi_dir: str,
) -> Path:
    if output_dir is not None:
        return output_dir
    return files[0].parent if len(files) == 1 else Path(default_multi_dir)


def _handle_serving_concurrency(args: argparse.Namespace) -> int:
    record = load_benchmark_record(args.file)
    out_dir: Path = args.output_dir if args.output_dir is not None else args.file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pareto_path = out_dir / "pareto_and_interactivity.png"
    scaling_path = out_dir / "concurrency_scaling_and_slo.png"
    report_path = out_dir / "REPORT.md"

    report_md = generate_concurrency_report(
        record,
        pareto_figure_name=pareto_path.name,
        scaling_figure_name=scaling_path.name,
    )
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Serving 并发扫描评测报告已保存：{report_path}")

    try:
        plot_concurrency_pareto(record, pareto_path)
        plot_concurrency_scaling_and_slo(record, scaling_path)
    except ImportError:
        print("未安装 matplotlib，跳过绘图（请运行 pip install -e '.[bench]'）")
    return 0


def _handle_serving_qps(args: argparse.Namespace) -> int:
    record = load_benchmark_record(args.file)
    out_dir: Path = args.output_dir if args.output_dir is not None else args.file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    load_path = out_dir / "qps_load_sweep_and_slo.png"
    eff_path = out_dir / "qps_interactivity_and_efficiency.png"
    report_path = out_dir / "REPORT.md"

    report_md = generate_qps_report(
        record,
        load_sweep_figure_name=load_path.name,
        efficiency_figure_name=eff_path.name,
    )
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Serving QPS 压测评测报告已保存：{report_path}")

    try:
        plot_qps_load_sweep_and_slo(record, load_path)
        plot_qps_interactivity_and_efficiency(record, eff_path)
    except ImportError:
        print("未安装 matplotlib，跳过绘图（请运行 pip install -e '.[bench]'）")
    return 0


def _handle_serving_compare_concurrency(args: argparse.Namespace) -> int:
    records = [load_benchmark_record(path) for path in args.files]
    labels: list[str] | None = args.labels
    if labels is not None and len(labels) != len(records):
        raise ValueError(
            f"--labels 数量 ({len(labels)}) 必须与输入 JSON 文件数 ({len(records)}) 一致"
        )

    out_dir = _resolve_compare_out_dir(
        args.files, args.output_dir, "serving_compare_concurrency"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pareto_path = out_dir / "pareto_comparison.png"
    scaling_path = out_dir / "scaling_and_slo_comparison.png"
    report_path = out_dir / "REPORT.md"

    report_md = generate_compare_concurrency_report(
        records,
        labels=labels,
        pareto_figure_name=pareto_path.name,
        scaling_figure_name=scaling_path.name,
    )
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Serving 多系列并发对比报告已保存：{report_path}")

    try:
        plot_compare_concurrency_pareto(
            records,
            pareto_path,
            labels=labels,
            percentile=args.percentile,
        )
        plot_compare_concurrency_scaling_and_slo(
            records,
            scaling_path,
            labels=labels,
            percentile=args.percentile,
        )
    except ImportError:
        print("未安装 matplotlib，跳过绘图（请运行 pip install -e '.[bench]'）")
    return 0


def _handle_serving_compare_qps(args: argparse.Namespace) -> int:
    records = [load_benchmark_record(path) for path in args.files]
    labels: list[str] | None = args.labels
    if labels is not None and len(labels) != len(records):
        raise ValueError(
            f"--labels 数量 ({len(labels)}) 必须与输入 JSON 文件数 ({len(records)}) 一致"
        )

    out_dir = _resolve_compare_out_dir(args.files, args.output_dir, "serving_compare_qps")
    out_dir.mkdir(parents=True, exist_ok=True)
    load_path = out_dir / "qps_slo_comparison.png"
    eff_path = out_dir / "qps_interactivity_and_efficiency_comparison.png"
    report_path = out_dir / "REPORT.md"

    report_md = generate_compare_qps_report(
        records,
        labels=labels,
        load_sweep_figure_name=load_path.name,
        efficiency_figure_name=eff_path.name,
    )
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Serving 多系列 QPS 对比报告已保存：{report_path}")

    try:
        plot_compare_qps_load_sweep_and_slo(
            records,
            load_path,
            labels=labels,
            percentile=args.percentile,
        )
        plot_compare_qps_interactivity_and_efficiency(
            records,
            eff_path,
            labels=labels,
            percentile=args.percentile,
        )
    except ImportError:
        print("未安装 matplotlib，跳过绘图（请运行 pip install -e '.[bench]'）")
    return 0


__all__ = [
    "register_parser",
]
