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
from mini_infra.bench.paths import REPO_ROOT, SUITES_DIR
from mini_infra.bench.spec import (
    LoadedSuiteSpec,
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
class _Target:
    path: Path
    builtin: bool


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
) -> Path:
    """`--output` 优先；内置套件写入 benchmarks/results/suites/<engine>/<name>/；

    experimental（`--spec` 或带 `--set` 覆盖的非标准配置）写入被 .gitignore 忽略的
    tmp/results/suites/<engine>/<name>/，
    以免污染受控的 benchmarks/。公开导出亦供单测直接验证落盘路径规则（Test-only 外部调
    用）。
    """
    if args.output is not None:
        return args.output
    root = REPO_ROOT / "tmp" / "results" / "suites" if experimental else SUITES_DIR
    return root / engine / suite_name / f"{commit}_{args.tag}.json"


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
        "带覆盖的运行视为实验，结果默认写入 tmp/results/suites/",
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


def _resolve_targets(args: argparse.Namespace) -> list[_Target]:
    """把 --suite / --spec / --all 解析为有序、去重后的运行目标；非法组合直接退出。"""
    chosen = [bool(args.suite), bool(args.spec), args.all]
    if sum(chosen) != 1:
        sys.exit("必须且只能指定 --suite、--spec、--all 之一")
    builtin = discover_suite_specs(args.engine)
    if args.all:
        return [_Target(path, True) for path in builtin.values()]
    if args.suite:
        unknown = [name for name in args.suite if name not in builtin]
        if unknown:
            sys.exit(f"未知 {args.engine} suite: {unknown}，可选: {sorted(builtin)}")
        return [_Target(builtin[name], True) for name in args.suite]
    return [_Target(path, False) for path in args.spec]


def _load_suite_specs(
    engine: SuiteEngine,
    targets: Sequence[_Target],
    overrides: dict[str, object],
) -> list[LoadedSuiteSpec]:
    """加载全部目标（任何一个非法都在运行前暴露）；suite 名称必须唯一，否则结果文件会互相
    覆盖。"""
    loaded_specs: list[LoadedSuiteSpec] = []
    for target in targets:
        loaded = load_suite_spec(target.path, overrides)
        if loaded.spec.engine != engine:
            raise ValueError(
                f"{target.path}: engine 必须是 {engine}，实际为 {loaded.spec.engine}"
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
    targets = _resolve_targets(args)
    loaded_specs = _load_suite_specs(args.engine, targets, overrides)
    if args.output is not None and len(loaded_specs) > 1:
        sys.exit("--output 仅支持单个 suite，多个 suite 请使用 --output-dir")
    if args.draft_model is not None:
        loaded_specs = [
            loaded.with_default_draft_model(args.draft_model, args.draft_revision)
            for loaded in loaded_specs
        ]

    if args.dry_run:
        for loaded in loaded_specs:
            suite = BenchmarkSuite.from_spec(
                loaded,
                default_draft_model=(
                    "<unbound>" if loaded.has_unbound_draft_model else None
                ),
            )
            if suite.engine == "scheduler":
                print_scheduler_dry_run(args, suite)
            else:
                print_lockstep_dry_run(args, suite)
        return 0

    unbound_suites = [
        loaded.spec.name for loaded in loaded_specs if loaded.has_unbound_draft_model
    ]
    if unbound_suites:
        sys.exit(
            f"以下 suite 包含未指定 draft_model 的 Speculative 用例: {unbound_suites}；"
            "请通过 --draft-model 指定草稿模型或在 YAML 中声明 speculative_spec.draft_model"
        )

    suites = [BenchmarkSuite.from_spec(loaded) for loaded in loaded_specs]

    experimental_by_suite = {
        id(s): (not t.builtin or bool(overrides)) for s, t in zip(suites, targets)
    }

    with BenchmarkExecutionContext.from_args(args) as ctx:
        commit = ctx.commit

        def run_one(suite: BenchmarkSuite, output: Path) -> SuiteRunSummary:
            if args.engine == "scheduler":
                assert suite.engine == "scheduler"
                return execute_scheduler_suite(ctx, args, suite, output)
            assert suite.engine == "lockstep"
            return execute_lockstep_suite(ctx, args, suite, output)

        def execute(suite: BenchmarkSuite) -> SuiteRunSummary:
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
                    experimental=experimental_by_suite[id(suite)],
                )
            return run_one(suite, output)

        def on_start(index: int, total: int, suite: BenchmarkSuite) -> None:
            print(f"\n===== [sweep {index}/{total}] {suite.name} =====", flush=True)

        summaries = run_sweep(suites, execute, on_start=on_start)
    print()
    print(format_sweep_summary(summaries))
    return 0
