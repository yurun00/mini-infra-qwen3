"""CLI 子命令：mini-infra bench plot (history / compare / serving)

性能可视化与对比图表绘制入口：
- `history`：读取 `benchmarks/results/release/*/evolution/{lockstep,scheduler}.json`，
  在 `benchmarks/reports/release/<version>/` 下生成版本自包含产物：
  `evolution/<engine>/evolution_and_scaling.png`、`profiling/<engine>/profiling_and_optimization.png`
  与聚合 `SUMMARY.md`；
- `compare`：对比两份单用例基准 JSON；
- `serving`：以 `benchmarks/results/release/<version>/serving/` 为主路径（也支持显式传入
  `ablation` / 实验 JSON 并自动镜像至 `benchmarks/reports/`），绘制 Concurrency / QPS
  单系列与多系列对比报告，并在属于 Release 版本时自动刷新该版本的 `SUMMARY.md`。
"""

import argparse
from pathlib import Path
from typing import Any

from mini_infra.bench.paths import (
    RELEASE_REPORTS_DIR,
    RELEASE_RESULTS_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    EngineDomain,
    mirror_result_to_report_dir,
    release_evolution_figure_path,
    release_profiling_figure_path,
    release_serving_compare_report_dir,
    release_serving_report_dir,
    release_serving_result_path,
    release_summary_path,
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
from mini_infra.bench.plotting.release_summary import (
    render_release_summary,
    slice_records_up_to_tag,
)
from mini_infra.bench.plotting.report import markdown_table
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

_DEFAULT_CONCURRENCY_SUITE = "concurrency-pareto-serving"
_DEFAULT_QPS_SUITE = "arrival-rate-slo-sweep"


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
        help=(
            "自定义演进趋势图输出路径"
            "（默认写入 reports/release/<target>/evolution/<engine>/）"
        ),
    )
    p.add_argument(
        "--profiling-figure",
        type=Path,
        default=None,
        help=(
            "自定义剖析与优化图输出路径"
            "（默认写入 reports/release/<target>/profiling/<engine>/）"
        ),
    )
    p.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="自定义汇总报告 SUMMARY.md 输出路径（默认写入 reports/release/<target>/）",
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
    default_suite: str,
) -> argparse.ArgumentParser:
    p.add_argument("file", type=Path, nargs="?", default=None, help=file_help)
    p.add_argument(
        "--release",
        default=None,
        help=(
            f"从 benchmarks/results/release/<ver>/serving/{default_suite}.json 读取"
            "（未传 file 与 --release 时默认自动选取最新 release 版本）"
        ),
    )
    p.add_argument(
        "--suite",
        default=default_suite,
        help=f"配合 --release 使用的 Serving 套件名（默认: {default_suite}）",
    )
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "输出目录（默认：位于 benchmarks/results/ 下的 JSON 自动镜像至对应"
            " benchmarks/reports/ 子目录，外部/tmp JSON 写入输入同目录）"
        ),
    )
    return p


def _add_compare_serving_args(
    p: argparse.ArgumentParser,
    *,
    files_help: str,
    default_suite: str,
    default_dir_name: str,
) -> argparse.ArgumentParser:
    p.add_argument("files", type=Path, nargs="*", default=[], help=files_help)
    p.add_argument(
        "--release",
        nargs="+",
        default=None,
        metavar="VERSION",
        help=(
            f"跨版本对比 benchmarks/results/release/<ver>/serving/{default_suite}.json"
            "（至少指定 2 个版本号，与位置参数 files 互斥）"
        ),
    )
    p.add_argument(
        "--suite",
        default=default_suite,
        help=f"配合 --release 使用的 Serving 套件名（默认: {default_suite}）",
    )
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help=(
            f"输出目录（默认：--release 写入 reports/release/comparisons/；"
            f"单文件按 results/->reports/ 镜像；多文件写入 ./{default_dir_name}）"
        ),
    )
    p.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="各输入 JSON 的自定义图例标签（须与输入文件/版本数一致；--release 默认取版本号）",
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
        file_help="可选：显式指定并发扫描 JSON（省略时按 --release 或最新 release 读取）",
        default_suite=_DEFAULT_CONCURRENCY_SUITE,
    )
    conc_parser.set_defaults(func=_handle_serving_concurrency)

    qps_parser = serving_subs.add_parser(
        "qps",
        help="单配置 QPS 压测报告：QPS 临界拐点 / Goodput + Interactivity / 硬件效率",
    )
    _add_single_serving_args(
        qps_parser,
        file_help="可选：显式指定到达率扫描 JSON（省略时按 --release 或最新 release 读取）",
        default_suite=_DEFAULT_QPS_SUITE,
    )
    qps_parser.set_defaults(func=_handle_serving_qps)

    cmp_conc_parser = serving_subs.add_parser(
        "compare-concurrency",
        help="多策略/多版本并发前沿对比（Pareto 散点保留每条曲线的 mrr 标记）",
    )
    _add_compare_serving_args(
        cmp_conc_parser,
        files_help="单文件多策略 JSON（如 chunked-prefill-vs-ragged-batch-pareto）或多份并发 JSON",
        default_suite=_DEFAULT_CONCURRENCY_SUITE,
        default_dir_name="serving_compare_concurrency",
    )
    cmp_conc_parser.set_defaults(func=_handle_serving_compare_concurrency)

    cmp_qps_parser = serving_subs.add_parser(
        "compare-qps",
        help="多配置/多版本 QPS 临界拐点与 SLO Goodput 叠加对比（保留 mrr 语义）",
    )
    _add_compare_serving_args(
        cmp_qps_parser,
        files_help="单文件多配置或多份 QPS 压力扫描 JSON（或改用 --release v1 v2）",
        default_suite=_DEFAULT_QPS_SUITE,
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
        "history", help="读取 results/release/ 生成跨版本演化与版本深度剖析图表"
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
    domain_key: EngineDomain,
    domain_title: str,
    *,
    summary_path_override: Path | None = None,
    evolution_figure_override: Path | None = None,
    profiling_figure_override: Path | None = None,
    baseline_tag: str | None = None,
    target_tag: str | None = None,
) -> None:
    scoped_records = slice_records_up_to_tag(records, target_tag)
    target = scoped_records[-1]
    if baseline_tag is not None:
        base = next((r for r in scoped_records if r.tag == baseline_tag), None)
        if base is None:
            available = [r.tag for r in scoped_records]
            raise ValueError(
                f"未找到 baseline tag={baseline_tag!r}，截至 {target.tag} 可用: {available}"
            )
    else:
        base = scoped_records[0]

    evolution_figure = (
        evolution_figure_override
        if evolution_figure_override is not None
        else release_evolution_figure_path(
            target.tag, domain_key, release_reports_dir=RELEASE_REPORTS_DIR
        )
    )
    profiling_figure = (
        profiling_figure_override
        if profiling_figure_override is not None
        else release_profiling_figure_path(
            target.tag, domain_key, release_reports_dir=RELEASE_REPORTS_DIR
        )
    )
    summary_path = (
        summary_path_override
        if summary_path_override is not None
        else release_summary_path(target.tag, release_reports_dir=RELEASE_REPORTS_DIR)
    )

    try:
        evolution_figure.parent.mkdir(parents=True, exist_ok=True)
        profiling_figure.parent.mkdir(parents=True, exist_ok=True)
        plot_evolution_and_scaling(scoped_records, base, evolution_figure)
        plot_profiling_and_optimization(target, profiling_figure)
    except ImportError:
        print("未安装 matplotlib，跳过绘图（pip install -e '.[bench]'）")

    written_summary = render_release_summary(
        target.tag,
        release_results_dir=RELEASE_RESULTS_DIR,
        release_reports_dir=RELEASE_REPORTS_DIR,
        baseline_tag=baseline_tag,
        summary_path=summary_path,
        evolution_figure_overrides={domain_key: evolution_figure},
        profiling_figure_overrides={domain_key: profiling_figure},
    )
    table = markdown_table(scoped_records, base)
    print(f"=== {domain_title} ({target.tag}) ===")
    print(table)
    print(f"\n汇总报告已保存：{written_summary}")


def _handle_history(args: argparse.Namespace) -> int:
    engine = args.engine
    targets: list[tuple[EngineDomain, str]] = []
    if engine in ("all", "lockstep"):
        targets.append(("lockstep", "Lockstep 齐步推理基准演进与性能剖析报告"))
    if engine in ("all", "scheduler"):
        targets.append(("scheduler", "Scheduler 队列调度基准演进与性能剖析报告"))

    rendered_any = False
    for domain_key, domain_title in targets:
        records = load_results(RELEASE_RESULTS_DIR, engine=domain_key)
        if not records:
            if engine != "all":
                print(
                    f"{RELEASE_RESULTS_DIR} 中没有 {domain_key} 发版结果，"
                    f"请先运行 mini-infra bench release --engine {domain_key}"
                )
                return 1
            continue
        if (
            engine == "all"
            and args.target is not None
            and not any(r.tag == args.target for r in records)
        ):
            continue

        rendered_any = True
        _render_single_history_report(
            records=records,
            domain_key=domain_key,
            domain_title=domain_title,
            summary_path_override=args.summary_path,
            evolution_figure_override=args.evolution_figure,
            profiling_figure_override=args.profiling_figure,
            baseline_tag=args.baseline,
            target_tag=args.target,
        )

    if not rendered_any:
        if args.target is not None:
            print(f"{RELEASE_RESULTS_DIR} 中未找到 tag={args.target!r} 的发版结果")
        else:
            print(f"{RELEASE_RESULTS_DIR} 中没有结果，请先运行 mini-infra bench release")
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


def _find_latest_serving_release(suite_name: str) -> tuple[str, Path]:
    """在 `RELEASE_RESULTS_DIR` 中查找包含 `serving/<suite_name>.json` 的最新发版版本。"""
    candidates = sorted(RELEASE_RESULTS_DIR.glob(f"*/serving/{suite_name}.json"))
    if not candidates:
        raise ValueError(
            f"{RELEASE_RESULTS_DIR} 下未找到任何 serving/{suite_name}.json；"
            "请先运行 mini-infra bench release / bench sweep，或显式传入 --release 或 JSON 路径"
        )
    scored: list[tuple[str, str, Path]] = []
    for path in candidates:
        rec = load_benchmark_record(path)
        scored.append((rec.timestamp, path.parents[1].name, path))
    scored.sort(key=lambda item: (item[0], item[1]))
    _, latest_ver, latest_path = scored[-1]
    return latest_ver, latest_path


def _resolve_single_serving_io(
    file: Path | None,
    release: str | None,
    suite: str,
    output_dir: Path | None,
) -> tuple[Path, Path]:
    """解析单配置 Serving 绘图的输入 JSON 路径与镜像输出目录。"""
    if file is not None and release is not None:
        raise ValueError("不能同时指定位置参数 file 与 --release")
    if release is not None:
        in_path = release_serving_result_path(
            release, suite, release_results_dir=RELEASE_RESULTS_DIR
        )
        if not in_path.exists():
            raise FileNotFoundError(
                f"未找到 Release {release!r} 的 Serving 结果：{in_path}"
            )
        out_dir = (
            output_dir
            if output_dir is not None
            else release_serving_report_dir(
                release, suite, release_reports_dir=RELEASE_REPORTS_DIR
            )
        )
        return in_path, out_dir
    if file is not None:
        mirrored = mirror_result_to_report_dir(
            file, results_dir=RESULTS_DIR, reports_dir=REPORTS_DIR
        )
        out_dir = (
            output_dir
            if output_dir is not None
            else (mirrored if mirrored is not None else file.parent)
        )
        return file, out_dir
    latest_ver, in_path = _find_latest_serving_release(suite)
    out_dir = (
        output_dir
        if output_dir is not None
        else release_serving_report_dir(
            latest_ver, suite, release_reports_dir=RELEASE_REPORTS_DIR
        )
    )
    return in_path, out_dir


def _resolve_compare_serving_io(
    files: list[Path],
    releases: list[str] | None,
    suite: str,
    labels: list[str] | None,
    output_dir: Path | None,
    default_multi_dir: str,
) -> tuple[list[Path], list[str] | None, Path]:
    """解析多系列 Serving 对比绘图的输入 JSON 列表、图例标签与输出目录。"""
    if files and releases is not None:
        raise ValueError("不能同时指定位置参数 files 与 --release")
    if releases is not None:
        if len(releases) < 2:
            raise ValueError(
                "--release 对比至少需要指定 2 个版本号（例如 --release v0.15.0 v0.16.0）"
            )
        resolved_files: list[Path] = []
        for ver in releases:
            path = release_serving_result_path(
                ver, suite, release_results_dir=RELEASE_RESULTS_DIR
            )
            if not path.exists():
                raise FileNotFoundError(f"未找到 Release {ver!r} 的 Serving 结果：{path}")
            resolved_files.append(path)
        effective_labels = labels if labels is not None else list(releases)
        out_dir = (
            output_dir
            if output_dir is not None
            else release_serving_compare_report_dir(
                suite, releases, release_reports_dir=RELEASE_REPORTS_DIR
            )
        )
        return resolved_files, effective_labels, out_dir

    if not files:
        raise ValueError("请指定要对比的 JSON 文件路径，或传入 --release <v1> <v2> [...]")

    if output_dir is not None:
        out_dir = output_dir
    elif len(files) == 1:
        mirrored = mirror_result_to_report_dir(
            files[0], results_dir=RESULTS_DIR, reports_dir=REPORTS_DIR
        )
        out_dir = mirrored if mirrored is not None else files[0].parent
    else:
        out_dir = Path(default_multi_dir)
    return files, labels, out_dir


def _detect_release_version_for_serving(in_path: Path, release: str | None) -> str | None:
    """若输入 Serving JSON 归属于 `RELEASE_RESULTS_DIR/<ver>/serving/`，返回其版本号。"""
    if release is not None:
        return release
    resolved_in = in_path.resolve()
    resolved_rel = RELEASE_RESULTS_DIR.resolve()
    if resolved_in.is_relative_to(resolved_rel):
        rel = resolved_in.relative_to(resolved_rel)
        if len(rel.parts) == 3 and rel.parts[1] == "serving":
            return rel.parts[0]
    return None


def _refresh_release_summary_if_applicable(
    in_path: Path,
    release: str | None,
    output_dir: Path | None,
) -> None:
    if output_dir is not None:
        return
    version = _detect_release_version_for_serving(in_path, release)
    if version is None:
        return
    summary_path = render_release_summary(
        version,
        release_results_dir=RELEASE_RESULTS_DIR,
        release_reports_dir=RELEASE_REPORTS_DIR,
    )
    print(f"Release 汇总报告已刷新：{summary_path}")


def _handle_serving_concurrency(args: argparse.Namespace) -> int:
    in_path, out_dir = _resolve_single_serving_io(
        args.file, args.release, args.suite, args.output_dir
    )
    record = load_benchmark_record(in_path)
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
    _refresh_release_summary_if_applicable(in_path, args.release, args.output_dir)
    return 0


def _handle_serving_qps(args: argparse.Namespace) -> int:
    in_path, out_dir = _resolve_single_serving_io(
        args.file, args.release, args.suite, args.output_dir
    )
    record = load_benchmark_record(in_path)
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
    _refresh_release_summary_if_applicable(in_path, args.release, args.output_dir)
    return 0


def _handle_serving_compare_concurrency(args: argparse.Namespace) -> int:
    files, labels, out_dir = _resolve_compare_serving_io(
        args.files,
        args.release,
        args.suite,
        args.labels,
        args.output_dir,
        "serving_compare_concurrency",
    )
    records = [load_benchmark_record(path) for path in files]
    if labels is not None and len(labels) != len(records):
        raise ValueError(
            f"--labels 数量 ({len(labels)}) 必须与输入 JSON 文件数 ({len(records)}) 一致"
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
    files, labels, out_dir = _resolve_compare_serving_io(
        args.files,
        args.release,
        args.suite,
        args.labels,
        args.output_dir,
        "serving_compare_qps",
    )
    records = [load_benchmark_record(path) for path in files]
    if labels is not None and len(labels) != len(records):
        raise ValueError(
            f"--labels 数量 ({len(labels)}) 必须与输入 JSON 文件数 ({len(records)}) 一致"
        )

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
