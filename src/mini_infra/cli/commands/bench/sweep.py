"""CLI 子命令：mini-infra bench sweep

一次调用顺序运行多个 suite（内置、任意 YAML 或全部内置），共享同一份模型加载、正确性检查与
环境信息，
并在结尾汇总各 suite 的产物与对比结论。配置层面的 sweep 由 YAML 的 `sweep:` 块声明，
本命令负责「跨 suite 批量运行」与命令行 `--set` 覆盖。
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mini_infra.bench.context import BenchmarkExecutionContext
from mini_infra.bench.paths import (
    ABLATION_RESULTS_DIR,
    RELEASE_RESULTS_DIR,
    REPO_ROOT,
    release_serving_result_path,
)
from mini_infra.bench.spec import (
    SUITE_CATEGORIES,
    LoadedSuiteSpec,
    SuiteCategory,
    SuiteEngine,
    discover_suite_specs,
    load_suite_spec,
    parse_set_args,
)
from mini_infra.bench.suite import BenchmarkSuite
from mini_infra.bench.sweep import (
    SuiteRunSummary,
    format_sweep_summary,
    run_sweep,
)
from mini_infra.cli.commands.bench.args import add_common_args
from mini_infra.cli.commands.bench.suite_runner import (
    execute_lockstep_suite,
    execute_scheduler_suite,
    print_lockstep_dry_run,
    print_scheduler_dry_run,
)


@dataclass(frozen=True)
class _SuiteSource:
    """待加载的 suite YAML 来源定位（路径、是否内置及所属分类）。

    示例：
    - 内置 ablation：
      `_SuiteSource(path=.../ablation/scheduler/dense-vs-paged-block-size.yaml,
      is_builtin=True, category="ablation")`
    - 内置 serving：
      `_SuiteSource(path=.../release/serving/concurrency-pareto-serving.yaml,
      is_builtin=True, category="serving")`
    - 外部 `--spec`：
      `_SuiteSource(path=tmp/custom.yaml, is_builtin=False, category="ablation")`
    """

    path: Path
    is_builtin: bool
    category: SuiteCategory


def _use_suite_execution_defaults(parser: argparse.ArgumentParser) -> None:
    """suite 的 warmup / repeats 由 YAML 的 execution 声明；CLI 的 --warmup / --repeats 仅
    在显式传入时覆盖。"""
    for action in parser._actions:
        if action.dest in ("warmup", "repeats"):
            action.default = None
            action.help = f"覆盖 suite 声明的 {action.dest}（默认: 取 YAML execution.{action.dest}）"


def suite_output_path(
    args: argparse.Namespace,
    engine: SuiteEngine,
    suite_name: str,
    commit: str,
    *,
    experimental: bool,
    category: SuiteCategory = "ablation",
) -> Path:
    """`--output` 优先；内置套件按 specs/ 镜像目录落盘：

    - `specs/ablation/<engine>/<name>.yaml`
      -> `benchmarks/results/ablation/<engine>/<name>/<commit>_<tag>.json`
    - `specs/release/serving/<name>.yaml`
      -> `benchmarks/results/release/<tag>/serving/<name>.json`

    experimental（外部 `--spec` 或带 `--set` 覆盖）写入被 `.gitignore` 忽略的
    `tmp/results/` 对应镜像目录，以免污染受控的 `benchmarks/`。公开导出亦供单测直接验证
    落盘路径规则（Test-only 外部调用）。
    """
    if args.output is not None:
        return args.output
    if category == "serving":
        release_root = (
            REPO_ROOT / "tmp" / "results" / "release"
            if experimental
            else RELEASE_RESULTS_DIR
        )
        return release_serving_result_path(
            args.tag, suite_name, release_results_dir=release_root
        )
    ablation_root = (
        REPO_ROOT / "tmp" / "results" / "ablation"
        if experimental
        else ABLATION_RESULTS_DIR
    )
    return ablation_root / engine / suite_name / f"{commit}_{args.tag}.json"


def _add_sweep_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_common_args(parser)
    _use_suite_execution_defaults(parser)
    parser.add_argument(
        "-e",
        "--engine",
        choices=["lockstep", "scheduler"],
        required=True,
        help="suite 所属引擎",
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        metavar="NAME",
        default=[],
        help="要运行的内置 suite 名称（可多个）",
    )
    parser.add_argument(
        "--spec",
        nargs="+",
        metavar="PATH",
        type=Path,
        default=[],
        help="要运行的 suite YAML 路径",
    )
    parser.add_argument("--all", action="store_true", help="运行该引擎的全部内置 suite")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖 suite 声明中的字段，KEY 为点分路径、VALUE 按 YAML 解析（可重复），如 --set execution.repeats=5；"
        "带覆盖的运行视为实验，结果默认写入 tmp/results/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "结果根目录，写入 <dir>/<engine>/<suite>/<commit>_<tag>.json"
            "（默认沿用 suite 落盘约定；单个 suite 时可用 --output 指定精确路径）"
        ),
    )
    parser.add_argument(
        "--interleave",
        nargs="*",
        default=None,
        help="覆盖 scheduler suite 的交替维度（none 关闭；默认使用各 suite 的配置）；lockstep 忽略",
    )
    parser.add_argument(
        "--draft-model",
        default=None,
        help="Speculative Decoding 默认草稿模型 ID 或本地目录（绑定到 YAML 中未指定 draft_model 的用例；仅 scheduler 引擎支持）",
    )
    parser.add_argument(
        "--draft-revision",
        default=None,
        help="默认草稿模型版本（仅配合 --draft-model 使用；默认按 MODEL_REVISIONS 自动解析）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅展开并打印各 suite 的计划，不加载模型也不要求 CUDA",
    )
    return parser


def register_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    p = subparsers.add_parser(
        "sweep",
        help="一次调用顺序运行多个 suite 并汇总（共享模型加载与正确性检查）",
    )
    _add_sweep_args(p)
    p.set_defaults(func=_handle_sweep)
    return p


def _resolve_suite_sources(args: argparse.Namespace) -> list[_SuiteSource]:
    """把 --suite / --spec / --all 解析为有序 suite YAML 来源；非法组合直接退出。

    示例（`-e scheduler`）：
    - `--suite concurrency-pareto-serving` ->
      `_SuiteSource(path=.../release/serving/concurrency-pareto-serving.yaml,
      is_builtin=True, category="serving")`
    - `--spec tmp/custom.yaml` ->
      `_SuiteSource(path=tmp/custom.yaml, is_builtin=False, category="ablation")`
    - `--all` -> 按名称排序的全部内置 `_SuiteSource` 列表
    """
    chosen = [bool(args.suite), bool(args.spec), args.all]
    if sum(chosen) != 1:
        sys.exit("必须且只能指定 --suite、--spec、--all 之一")
    builtin_by_name: dict[str, tuple[Path, SuiteCategory]] = {}
    for category in SUITE_CATEGORIES:
        for name, path in discover_suite_specs(args.engine, category=category).items():
            builtin_by_name[name] = (path, category)
    if args.all:
        return [
            _SuiteSource(path, True, category)
            for _name, (path, category) in sorted(builtin_by_name.items())
        ]
    if args.suite:
        unknown = [name for name in args.suite if name not in builtin_by_name]
        if unknown:
            sys.exit(
                f"未知 {args.engine} suite: {unknown}，可选: {sorted(builtin_by_name)}"
            )
        return [
            _SuiteSource(builtin_by_name[name][0], True, builtin_by_name[name][1])
            for name in args.suite
        ]
    return [_SuiteSource(path, False, "ablation") for path in args.spec]


def _load_suite_specs(
    engine: SuiteEngine,
    sources: Sequence[_SuiteSource],
    overrides: dict[str, object],
) -> list[LoadedSuiteSpec]:
    """加载全部 suite 来源（任何一个非法都在运行前暴露）；suite 名称必须唯一，
    否则结果文件会互相覆盖。"""
    loaded_specs: list[LoadedSuiteSpec] = []
    for source in sources:
        loaded = load_suite_spec(source.path, overrides)
        if loaded.spec.engine != engine:
            raise ValueError(
                f"{source.path}: engine 必须是 {engine}，实际为 {loaded.spec.engine}"
            )
        loaded_specs.append(loaded)
    names = [loaded.spec.name for loaded in loaded_specs]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        sys.exit(f"sweep 中的 suite 名称必须唯一，重复: {duplicated}")
    return loaded_specs


def _handle_sweep(args: argparse.Namespace) -> int:
    if args.output is not None and args.output_dir is not None:
        sys.exit("不能同时指定 --output 与 --output-dir")
    if args.engine == "lockstep" and (
        args.draft_model is not None or args.draft_revision is not None
    ):
        sys.exit("lockstep 引擎不支持 --draft-model / --draft-revision")
    if args.draft_revision is not None and args.draft_model is None:
        sys.exit("指定 --draft-revision 时必须同时指定 --draft-model")
    overrides = parse_set_args(args.overrides)
    sources = _resolve_suite_sources(args)
    if args.output is not None and len(sources) > 1:
        sys.exit("--output 仅支持单个 suite，多个 suite 请使用 --output-dir")
    loaded_specs = _load_suite_specs(args.engine, sources, overrides)
    suites = [BenchmarkSuite.from_spec(loaded) for loaded in loaded_specs]
    if args.draft_model is not None:
        suites = [
            suite.bind_default_draft_model(args.draft_model, args.draft_revision)
            for suite in suites
        ]

    if args.dry_run:
        for suite in suites:
            if suite.engine == "scheduler":
                print_scheduler_dry_run(args, suite)
            else:
                print_lockstep_dry_run(args, suite)
        return 0

    unbound_suites = [
        suite.name
        for suite in suites
        if any(
            c.speculative_config is not None and c.speculative_config.model is None
            for c in suite.cases
        )
    ]
    if unbound_suites:
        sys.exit(
            f"以下 suite 包含未指定 draft_model 的 Speculative 用例: {unbound_suites}；"
            "请通过 --draft-model 指定草稿模型或在 YAML 中声明 speculative_spec.draft_model"
        )

    source_by_suite = {id(s): src for s, src in zip(suites, sources)}

    with BenchmarkExecutionContext.from_args(args) as ctx:
        commit = ctx.commit

        def run_one(suite: BenchmarkSuite, output: Path) -> SuiteRunSummary:
            if args.engine == "scheduler":
                assert suite.engine == "scheduler"
                return execute_scheduler_suite(ctx, args, suite, output)
            assert suite.engine == "lockstep"
            return execute_lockstep_suite(ctx, args, suite, output)

        def execute(suite: BenchmarkSuite) -> SuiteRunSummary:
            source = source_by_suite[id(suite)]
            if args.output is not None:
                output = args.output
            elif args.output_dir is not None:
                output = (
                    args.output_dir
                    / args.engine
                    / suite.name
                    / f"{commit}_{args.tag}.json"
                )
            else:
                output = suite_output_path(
                    args,
                    args.engine,
                    suite.name,
                    commit,
                    experimental=(not source.is_builtin or bool(overrides)),
                    category=source.category,
                )
            return run_one(suite, output)

        def on_start(index: int, total: int, suite: BenchmarkSuite) -> None:
            print(f"\n===== [sweep {index}/{total}] {suite.name} =====", flush=True)

        summaries = run_sweep(suites, execute, on_start=on_start)
    print()
    print(format_sweep_summary(summaries))
    return 0
