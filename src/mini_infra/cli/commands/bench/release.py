"""CLI 子命令：mini-infra bench release

使用 `mini_infra.bench.spec.release` 加载的多规模演进标准工作负载
（声明于 `benchmarks/specs/release/evolution/{lockstep,scheduler}.yaml`，含 small /
medium / large 三档），以及 `benchmarks/specs/release/serving/*.yaml`（scheduler 引擎），
根据输入的 `--engine`、`--tag` 与 `--release-feature` 一键生成版本发布所需的全部基准产物：
1. 演进基准记录：`benchmarks/results/release/<tag>/evolution/{lockstep,scheduler}.json`
2. 自包含版本报告与剖析图（`benchmarks/reports/release/<tag>/`）：
   - `SUMMARY.md`（聚合演进表、剖析诊断与 Serving 摘要及全部图片）
   - `evolution/{lockstep,scheduler}/evolution_and_scaling.png`
   - `profiling/{lockstep,scheduler}/profiling_and_optimization.png`
3. Serving 压力扫描结果与报告（scheduler 引擎默认串联，透传并覆写完整 `EngineConfig`）：
   - `benchmarks/results/release/<tag>/serving/<suite>.json`
   - `benchmarks/reports/release/<tag>/serving/<suite>/{REPORT.md, *.png}`
4. 零退化回归参考基线：`benchmarks/golden/reference.json`
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mini_infra.bench.cases import (
    SyntheticPrompts,
    TextPrompts,
    WorkloadProfile,
)
from mini_infra.bench.paths import (
    REPO_ROOT,
    EngineDomain,
    release_evolution_figure_path,
    release_evolution_result_path,
    release_profiling_figure_path,
    release_serving_report_dir,
    release_serving_result_path,
    release_summary_path,
)
from mini_infra.bench.spec import (
    RELEASE_SCALES,
    LoadedSuiteSpec,
    ReleaseScale,
    discover_suite_specs,
    get_release_spec,
    load_suite_spec,
)
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    BATCHING_POLICY_KINDS,
    KV_CACHE_KINDS,
    BatchingMethod,
    BudgetedBatchingPolicy,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    SpeculativeConfig,
    kv_cache_config_from_str,
    parse_attention_backend_kind,
    scheduler_config_from_str,
)
from mini_infra.utils import assert_never

ServingPlotKind = Literal["concurrency", "qps"]


@dataclass(frozen=True)
class _ReleaseStep:
    """Release 基准流水线中的单个子步骤描述、执行命令与预期产物。"""

    description: str
    cmd: list[str]
    artifacts: tuple[Path, ...]


def _format_cli_path(path: Path) -> str:
    """将仓库内路径格式化为相对 REPO_ROOT 的紧凑路径以保持 CLI 命令简洁可读。"""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return str(resolved.relative_to(REPO_ROOT))
    return str(resolved)


def _compact_yaml_json(value: Any) -> str:
    """序列化为紧凑 JSON（同时是合法 YAML 1.1/1.2），用于 `--set key=value`。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def engine_config_to_suite_set_args(config: EngineConfig) -> list[str]:
    """将 `EngineConfig` 转换为 `bench sweep --set` 参数列表，全量覆写 Serving YAML 的
    `system.*` 配置（保留各 YAML 自身的 `sweep` 维度与固定 `max_running_requests`）。"""
    kv_cfg = config.kv_cache_config
    if isinstance(kv_cfg, NoCacheConfig):
        caching_spec: dict[str, Any] = {"kind": NoCacheConfig.kind}
    elif isinstance(kv_cfg, DenseCacheConfig):
        caching_spec = {"kind": DenseCacheConfig.kind}
    elif isinstance(kv_cfg, PagedCacheConfig):
        caching_spec = {
            "kind": PagedCacheConfig.kind,
            "block_size": kv_cfg.block_size,
            "prefix_caching": kv_cfg.is_prefix_caching_enabled,
        }
        if kv_cfg.num_blocks is not None:
            caching_spec["num_blocks"] = kv_cfg.num_blocks
    else:
        assert_never(kv_cfg)

    policy = config.scheduler_config.batching_policy
    if isinstance(policy, PrefillFirstConfig):
        policy_spec: dict[str, Any] = {"kind": PrefillFirstConfig.kind}
    elif isinstance(policy, BudgetedBatchingPolicy):
        policy_spec = {"kind": policy.kind, "token_budget": policy.token_budget}
    else:
        assert_never(policy)

    spec_cfg = config.speculative_config
    if spec_cfg is None:
        speculative_spec: dict[str, Any] | None = None
    else:
        speculative_spec = {
            "method": spec_cfg.method,
            "num_speculative_tokens": spec_cfg.num_speculative_tokens,
        }
        if spec_cfg.model is not None:
            speculative_spec["draft_model"] = spec_cfg.model
        if spec_cfg.revision is not None:
            speculative_spec["draft_revision"] = spec_cfg.revision

    offload_cfg = config.kv_offloading_config
    if offload_cfg is None:
        kv_offloading_spec: dict[str, Any] | None = None
    else:
        kv_offloading_spec = {
            "num_cpu_blocks": offload_cfg.num_cpu_blocks,
            "sync_load_max_blocks": offload_cfg.sync_load_max_blocks,
            "eviction_policy": offload_cfg.eviction_policy,
        }

    overrides: list[tuple[str, str]] = [
        ("system.batching_method", config.batching_method.value),
        ("system.caching_spec", _compact_yaml_json(caching_spec)),
        ("system.scheduler_spec.batching_policy", _compact_yaml_json(policy_spec)),
        ("system.attention_backend", config.attention_backend),
        ("system.cudagraph_mode", config.cudagraph_mode.value),
        ("system.speculative_spec", _compact_yaml_json(speculative_spec)),
        ("system.kv_offloading_spec", _compact_yaml_json(kv_offloading_spec)),
    ]
    args: list[str] = []
    for key, val in overrides:
        args.extend(["--set", f"{key}={val}"])
    return args


def _resolve_serving_plot_kind(loaded: LoadedSuiteSpec) -> ServingPlotKind:
    """按 Serving 套件声明的 `sweep` 轴推导对应的 `bench plot serving` 子命令。"""
    if loaded.spec.sweep.system.scheduler_spec is not None:
        return "concurrency"
    if loaded.spec.sweep.workload:
        return "qps"
    raise ValueError(
        f"Serving 套件 {loaded.spec.name!r} 未声明可识别的并发或到达率扫描维度"
    )


def _build_lockstep_case_cmd(
    workload: WorkloadProfile,
    tag: str,
    release_feature: str,
    config: EngineConfig,
    warmup: int = 2,
    repeats: int = 5,
    scale: str | None = None,
    seed: int | None = None,
    profiling_mode: str | None = "dedicated-pass",
    output: Path | str | None = None,
    model: str | None = None,
    revision: str | None = None,
    dtype: str | None = None,
) -> list[str]:
    """将 WorkloadProfile 转换为 `mini-infra bench lockstep case` CLI 命令参数列表。"""
    assert isinstance(workload.prompt_source, SyntheticPrompts)
    prompt_args = [str(x) for x in workload.prompt_source.prompt_lens]
    budget_args = [str(x) for x in workload.output_budgets]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "lockstep",
        "case",
        "--tag",
        tag,
        "--release-feature",
        release_feature,
        "--kv-cache" if config.has_kv_cache else "--no-kv-cache",
        "--batching-method",
        config.batching_method.value,
        "--attention-backend",
        config.attention_backend,
        "--batch-size",
        str(workload.num_total_requests),
        "--prompt-lens",
        *prompt_args,
        "--max-new-tokens",
        *budget_args,
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
    ]
    if model is not None:
        cmd.extend(["--model", model])
    if revision is not None:
        cmd.extend(["--revision", revision])
    if dtype is not None:
        cmd.extend(["--dtype", dtype])
    if scale is not None:
        cmd.extend(["--scale", str(scale)])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    if profiling_mode and profiling_mode != "none":
        cmd.extend(["--profiling-mode", profiling_mode])
    if output is not None:
        cmd.extend(["--output", _format_cli_path(Path(output))])
    return cmd


def _build_scheduler_case_cmd(
    workload: WorkloadProfile,
    tag: str,
    release_feature: str,
    config: EngineConfig,
    max_running_requests: int = 4,
    warmup: int = 2,
    repeats: int = 5,
    scale: str | None = None,
    seed: int | None = None,
    block_size: int | None = None,
    output: Path | str | None = None,
    model: str | None = None,
    revision: str | None = None,
    dtype: str | None = None,
) -> list[str]:
    """将 WorkloadProfile 转换为 `mini-infra bench scheduler case` CLI 命令参数列表。"""
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "scheduler",
        "case",
        "--tag",
        tag,
        "--release-feature",
        release_feature,
        "--caching-method",
        config.kv_cache_config.kind,
        "--batching-method",
        config.batching_method.value,
        "--attention-backend",
        config.attention_backend,
        "--request-count",
        str(workload.num_total_requests),
        "--max-running-requests",
        str(max_running_requests),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
    ]
    if model is not None:
        cmd.extend(["--model", model])
    if revision is not None:
        cmd.extend(["--revision", revision])
    if dtype is not None:
        cmd.extend(["--dtype", dtype])
    if isinstance(config.kv_cache_config, PagedCacheConfig):
        if block_size is not None:
            cmd.extend(["--block-size", str(block_size)])
        if config.kv_cache_config.is_prefix_caching_enabled:
            cmd.extend(["--prefix-caching", "enabled"])
    if config.cudagraph_mode is not CudaGraphMode.NONE:
        cmd.extend(["--cudagraph-mode", config.cudagraph_mode.value])
    if config.speculative_config is not None:
        cmd.extend(
            [
                "--num-speculative-tokens",
                str(config.speculative_config.num_speculative_tokens),
            ]
        )
        if config.speculative_config.model is not None:
            cmd.extend(["--draft-model", config.speculative_config.model])
        if config.speculative_config.revision is not None:
            cmd.extend(["--draft-revision", config.speculative_config.revision])
    if config.kv_offloading_config is not None:
        cmd.extend(
            [
                "--kv-offload-cpu-blocks",
                str(config.kv_offloading_config.num_cpu_blocks),
            ]
        )
        if config.kv_offloading_config.sync_load_max_blocks > 0:
            cmd.extend(
                [
                    "--kv-offload-sync-load-max-blocks",
                    str(config.kv_offloading_config.sync_load_max_blocks),
                ]
            )
    policy = config.scheduler_config.batching_policy
    if isinstance(policy, BudgetedBatchingPolicy):
        cmd.extend(
            [
                "--batching-policy",
                policy.kind,
                "--token-budget",
                str(policy.token_budget),
            ]
        )
    if scale is not None:
        cmd.extend(["--scale", str(scale)])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    match workload.prompt_source:
        case SyntheticPrompts(prompt_lens=prompt_lens):
            cmd.extend(["--prompt-lens", *[str(x) for x in prompt_lens]])
        case TextPrompts(
            prompts=prompts,
            source_file=source_file,
            source_indices=source_indices,
        ):
            if source_file is not None:
                cmd.extend(["--prompts-file", _format_cli_path(source_file)])
                if source_indices:
                    cmd.extend(
                        ["--prompt-indices", *[str(idx) for idx in source_indices]]
                    )
            else:
                cmd.extend(["--prompts", *prompts])
        case unreachable:
            assert_never(unreachable)
    cmd.extend(["--output-budgets", *[str(x) for x in workload.output_budgets]])
    cmd.extend(["--arrival-times-ms", *[str(x) for x in workload.arrival_ms]])

    if output is not None:
        cmd.extend(["--output", _format_cli_path(Path(output))])

    return cmd


def _build_serving_sweep_cmd(
    suite_name: str,
    tag: str,
    config: EngineConfig,
    output: Path,
    *,
    model: str | None = None,
    revision: str | None = None,
    dtype: str | None = None,
) -> list[str]:
    """构建运行单个 `specs/release/serving` 套件并全量覆写 `EngineConfig` 的命令。"""
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "sweep",
        "--engine",
        "scheduler",
        "--suite",
        suite_name,
        "--tag",
        tag,
        "--output",
        _format_cli_path(output),
    ]
    if model is not None:
        cmd.extend(["--model", model])
    if revision is not None:
        cmd.extend(["--revision", revision])
    if dtype is not None:
        cmd.extend(["--dtype", dtype])
    cmd.extend(engine_config_to_suite_set_args(config))
    return cmd


def _build_plot_history_cmd(engine: EngineDomain, *, target_tag: str) -> list[str]:
    """构建演进报告与目标版本剖析图生成命令。"""
    return [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "plot",
        "history",
        "--engine",
        engine,
        "--target",
        target_tag,
    ]


def _build_plot_serving_cmd(
    plot_kind: ServingPlotKind,
    *,
    release: str,
    suite_name: str,
) -> list[str]:
    """构建按 Release 版本生成 Serving 报告与图表的命令。"""
    return [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "plot",
        "serving",
        plot_kind,
        "--release",
        release,
        "--suite",
        suite_name,
    ]


def _serving_report_artifacts(
    release: str,
    suite_name: str,
    plot_kind: ServingPlotKind,
) -> tuple[Path, ...]:
    report_dir = release_serving_report_dir(release, suite_name)
    summary = release_summary_path(release)
    if plot_kind == "concurrency":
        return (
            report_dir / "REPORT.md",
            report_dir / "pareto_and_interactivity.png",
            report_dir / "concurrency_scaling_and_slo.png",
            summary,
        )
    return (
        report_dir / "REPORT.md",
        report_dir / "qps_load_sweep_and_slo.png",
        report_dir / "qps_interactivity_and_efficiency.png",
        summary,
    )


def _build_update_reference_cmd() -> list[str]:
    """构建更新零退化性能基线 reference.json 的命令。"""
    return [
        sys.executable,
        "-u",
        "-m",
        "mini_infra.cli",
        "bench",
        "check-regression",
        "--update-reference",
    ]


def _add_release_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """向 parser 添加 release 基准流水线参数。"""
    p.add_argument(
        "-e",
        "--engine",
        dest="engine",
        choices=["lockstep", "scheduler"],
        required=True,
        help="所属基准引擎分支：lockstep（齐步推理）或 scheduler（服务化队列调度）",
    )
    p.add_argument(
        "--tag", required=True, help="发布版本标签，如 baseline、v0.3.0、v0.16.0"
    )
    p.add_argument(
        "--release-feature",
        required=True,
        help="当前版本对应的核心特性描述，如 'fixed batching'、'continuous batching'",
    )
    p.add_argument(
        "--model",
        default=None,
        help="覆盖被测目标模型 ID 或本地目录（默认沿用 bench case 默认模型）",
    )
    p.add_argument(
        "--revision",
        default=None,
        help="目标模型版本 revision（默认按 MODEL_REVISIONS 自动解析）",
    )
    p.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help="覆盖模型加载精度（默认沿用模型 config.json 中的 torch_dtype）",
    )
    p.add_argument(
        "--scales",
        nargs="+",
        choices=list(RELEASE_SCALES),
        default=list(RELEASE_SCALES),
        help="要运行的负载规模档位（默认: small medium large）",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "覆盖伪随机种子"
            "（默认使用 benchmarks/specs/release/evolution/<engine>.yaml 的 default_seed）"
        ),
    )
    p.add_argument(
        "--batching-method",
        choices=[m.value for m in BatchingMethod],
        default=None,
        help="覆盖批处理策略（lockstep 默认 fixed-batching；scheduler 默认 continuous-batching）",
    )
    p.add_argument(
        "--kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用 KV Cache（默认: True）",
    )
    p.add_argument(
        "--caching-method",
        choices=list(KV_CACHE_KINDS),
        default=None,
        help="覆盖 KV Cache 策略（默认根据 --kv-cache 为 dense-kv-cache 或 none）",
    )
    p.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Paged KV Cache 的 physical block 大小（默认: 16，仅 paged-kv-cache 时生效）",
    )
    p.add_argument(
        "--prefix-caching",
        choices=["disabled", "enabled"],
        default="disabled",
        help="Paged KV Cache 的 prefix caching（默认: %(default)s，仅 paged-kv-cache 时生效）",
    )
    p.add_argument(
        "--batching-policy",
        choices=list(BATCHING_POLICY_KINDS),
        default=None,
        help="覆盖单步组批策略（默认: prefill-first，仅 scheduler 引擎支持 token-budget / chunked-prefill / ragged-batch）",
    )
    p.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="token-budget / chunked-prefill / ragged-batch 策略下的 token 预算上限（仅 scheduler 引擎生效）",
    )
    p.add_argument(
        "--attention-backend",
        choices=list(ATTENTION_BACKEND_KINDS),
        default=None,
        help="覆盖 Attention 核心计算后端（默认: eager）",
    )
    p.add_argument(
        "--cudagraph-mode",
        choices=[m.value for m in CudaGraphMode],
        default=None,
        help="覆盖 CUDA Graph 模式（默认: none，仅 scheduler + paged-kv-cache 生效）",
    )
    p.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=None,
        help="Speculative Decoding 每轮草稿最大 Token 数（仅 scheduler + paged-kv-cache + "
        "continuous-batching + ragged-batch 生效，需配合 --draft-model）",
    )
    p.add_argument(
        "--draft-model",
        default=None,
        help="Speculative Decoding 草稿模型 ID 或本地目录（需配合 --num-speculative-tokens）",
    )
    p.add_argument(
        "--draft-revision",
        default=None,
        help="草稿模型版本 revision（默认按 MODEL_REVISIONS 自动解析）",
    )
    p.add_argument(
        "--profiling-mode",
        choices=["dedicated-pass", "all-repeats", "none"],
        default=None,
        help="Profiler 模式（lockstep 默认仅在 small 规模启用 dedicated-pass，scheduler 默认 none）",
    )
    p.add_argument(
        "--skip-serving",
        action="store_true",
        help="跳过运行 benchmarks/specs/release/serving/ 压力扫描与报告生成（仅 scheduler 引擎生效）",
    )
    p.add_argument(
        "--skip-regression",
        action="store_true",
        help="跳过更新 benchmarks/golden/reference.json 回归基线",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的命令序列与预期产物路径，不实际运行 GPU 评测",
    )
    return p


def register_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """在 bench 下注册 release 子命令。"""
    p = subparsers.add_parser(
        "release",
        help="使用预定义多规模标准 Workload 与 Serving 套件一键生成版本发布基准、报告与回归基线",
    )
    _add_release_args(p)
    p.set_defaults(func=_handle_release)
    return p


def _plan_release_steps(args: argparse.Namespace) -> list[_ReleaseStep]:
    """根据解析后的参数生成有序的 `_ReleaseStep` 列表。"""
    steps: list[_ReleaseStep] = []
    is_prefix_caching_enabled = args.prefix_caching == "enabled"
    caching_kind = (
        args.caching_method
        if args.caching_method is not None
        else ("dense-kv-cache" if args.kv_cache else "none")
    )
    kv_cache_config = kv_cache_config_from_str(
        caching_kind,
        block_size=args.block_size,
        is_prefix_caching_enabled=is_prefix_caching_enabled,
    )
    scales: list[ReleaseScale] = list(args.scales)
    custom_seed: int | None = args.seed
    model_name: str | None = args.model
    model_revision: str | None = args.revision
    model_dtype: str | None = args.dtype
    num_spec_tokens: int | None = args.num_speculative_tokens
    draft_model_name: str | None = args.draft_model
    draft_revision: str | None = args.draft_revision

    if args.engine == "lockstep":
        if (
            num_spec_tokens is not None
            or draft_model_name is not None
            or draft_revision is not None
        ):
            raise ValueError(
                "lockstep 引擎不支持 --num-speculative-tokens / --draft-model"
            )
        loaded = get_release_spec("lockstep")
        default_bm = loaded.default_engine_config.batching_method
        bm = BatchingMethod(args.batching_method) if args.batching_method else default_bm
        attn_backend = (
            parse_attention_backend_kind(args.attention_backend)
            if args.attention_backend is not None
            else loaded.default_engine_config.attention_backend
        )
        if (
            args.cudagraph_mode is not None
            and CudaGraphMode.from_str(args.cudagraph_mode) is not CudaGraphMode.NONE
        ):
            raise ValueError(
                f"lockstep 引擎不支持 --cudagraph-mode {args.cudagraph_mode}"
            )
        config = EngineConfig(
            kv_cache_config, batching_method=bm, attention_backend=attn_backend
        )
        prof = (
            args.profiling_mode if args.profiling_mode is not None else "dedicated-pass"
        )
        rel_file = release_evolution_result_path(args.tag, "lockstep")

        scales_spec = loaded.resolve(custom_seed)
        for sc in scales:
            scale_prof = prof if sc == "small" else None
            res_scale = scales_spec[sc]
            steps.append(
                _ReleaseStep(
                    description=f"运行 Lockstep 基准 [{sc}] ({args.tag}: {args.release_feature})",
                    cmd=_build_lockstep_case_cmd(
                        res_scale.workload.to_profile(),
                        args.tag,
                        args.release_feature,
                        config=config,
                        warmup=loaded.spec.execution.warmup,
                        repeats=loaded.spec.execution.repeats,
                        scale=sc,
                        seed=res_scale.seed,
                        profiling_mode=scale_prof,
                        output=rel_file,
                        model=model_name,
                        revision=model_revision,
                        dtype=model_dtype,
                    ),
                    artifacts=(rel_file,),
                )
            )

        steps.append(
            _ReleaseStep(
                description="生成 Lockstep 演进报告与剖析图",
                cmd=_build_plot_history_cmd("lockstep", target_tag=args.tag),
                artifacts=(
                    release_summary_path(args.tag),
                    release_evolution_figure_path(args.tag, "lockstep"),
                    release_profiling_figure_path(args.tag, "lockstep"),
                ),
            )
        )
    else:
        if num_spec_tokens is not None and draft_model_name is None:
            raise ValueError("启用 --num-speculative-tokens 时必须同时指定 --draft-model")
        if num_spec_tokens is None and (
            draft_model_name is not None or draft_revision is not None
        ):
            raise ValueError(
                "指定 --draft-model / --draft-revision 时必须同时指定 --num-speculative-tokens"
            )
        loaded = get_release_spec("scheduler")
        default_bm = loaded.default_engine_config.batching_method
        bm = BatchingMethod(args.batching_method) if args.batching_method else default_bm
        max_running = (
            loaded.default_engine_config.scheduler_config.max_running_requests or 16
        )
        default_policy = (
            loaded.default_engine_config.scheduler_config.batching_policy.kind
        )
        policy_kind = args.batching_policy or default_policy
        scheduler_config = scheduler_config_from_str(
            policy_kind,
            max_running_requests=max_running,
            token_budget=args.token_budget,
        )
        attn_backend = (
            parse_attention_backend_kind(args.attention_backend)
            if args.attention_backend is not None
            else loaded.default_engine_config.attention_backend
        )
        cudagraph_mode = (
            CudaGraphMode.from_str(args.cudagraph_mode)
            if args.cudagraph_mode is not None
            else loaded.default_engine_config.cudagraph_mode
        )
        if num_spec_tokens is not None:
            assert draft_model_name is not None
            speculative_config: SpeculativeConfig | None = SpeculativeConfig(
                num_spec_tokens,
                model=draft_model_name,
                revision=draft_revision,
            )
        else:
            speculative_config = loaded.default_engine_config.speculative_config
        target_config = EngineConfig(
            kv_cache_config,
            batching_method=bm,
            scheduler_config=scheduler_config,
            attention_backend=attn_backend,
            cudagraph_mode=cudagraph_mode,
            speculative_config=speculative_config,
        )
        rel_file = release_evolution_result_path(args.tag, "scheduler")

        scales_spec = loaded.resolve(custom_seed)
        for sc in scales:
            res_scale = scales_spec[sc]
            steps.append(
                _ReleaseStep(
                    description=f"运行 Scheduler 基准 [{sc}] ({args.tag}: {args.release_feature})",
                    cmd=_build_scheduler_case_cmd(
                        res_scale.workload.to_profile(),
                        args.tag,
                        args.release_feature,
                        config=target_config,
                        max_running_requests=max_running,
                        warmup=loaded.spec.execution.warmup,
                        repeats=loaded.spec.execution.repeats,
                        scale=sc,
                        seed=res_scale.seed,
                        block_size=args.block_size,
                        output=rel_file,
                        model=model_name,
                        revision=model_revision,
                        dtype=model_dtype,
                    ),
                    artifacts=(rel_file,),
                )
            )

        steps.append(
            _ReleaseStep(
                description="生成 Scheduler 演进报告与剖析图",
                cmd=_build_plot_history_cmd("scheduler", target_tag=args.tag),
                artifacts=(
                    release_summary_path(args.tag),
                    release_evolution_figure_path(args.tag, "scheduler"),
                    release_profiling_figure_path(args.tag, "scheduler"),
                ),
            )
        )

        if not args.skip_serving:
            serving_specs = discover_suite_specs("scheduler", category="serving")
            for suite_name, spec_path in serving_specs.items():
                loaded_serving = load_suite_spec(spec_path)
                plot_kind = _resolve_serving_plot_kind(loaded_serving)
                serving_result = release_serving_result_path(args.tag, suite_name)
                steps.append(
                    _ReleaseStep(
                        description=f"运行 Release Serving 套件 [{suite_name}] ({args.tag})",
                        cmd=_build_serving_sweep_cmd(
                            suite_name,
                            args.tag,
                            target_config,
                            serving_result,
                            model=model_name,
                            revision=model_revision,
                            dtype=model_dtype,
                        ),
                        artifacts=(serving_result,),
                    )
                )
                steps.append(
                    _ReleaseStep(
                        description=f"生成 Release Serving 报告 [{suite_name}] ({args.tag})",
                        cmd=_build_plot_serving_cmd(
                            plot_kind,
                            release=args.tag,
                            suite_name=suite_name,
                        ),
                        artifacts=_serving_report_artifacts(
                            args.tag, suite_name, plot_kind
                        ),
                    )
                )

    if not args.skip_regression:
        steps.append(
            _ReleaseStep(
                description="更新日常零退化守门基线 (reference.json)",
                cmd=_build_update_reference_cmd(),
                artifacts=(REPO_ROOT / "benchmarks" / "golden" / "reference.json",),
            )
        )

    return steps


def _handle_release(args: argparse.Namespace) -> int:
    """执行 Release 基准流水线：在每一步开始时立即打印该步骤信息、命令与目标产物。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    steps = _plan_release_steps(args)
    total = len(steps)

    print(
        f"=== Release Benchmark Pipeline (engine={args.engine}, tag={args.tag}, steps={total}) ===",
        flush=True,
    )
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    for step_number, step in enumerate(steps, 1):
        print(
            f"\n[{step_number}/{total}] 开始执行: {step.description}",
            flush=True,
        )
        print("  $", " ".join(step.cmd), flush=True)
        for p in step.artifacts:
            rel = p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p
            print(f"  -> 目标产物: {rel}", flush=True)

        if not args.dry_run:
            rc = subprocess.run(step.cmd, cwd=REPO_ROOT, env=child_env).returncode
            if rc != 0:
                print(
                    f"\n[ERROR] [{step_number}/{total}] 执行失败 (exit code={rc}): {step.description}",
                    file=sys.stderr,
                    flush=True,
                )
                return rc
            print(f"[{step_number}/{total}] 完成: {step.description}", flush=True)

    print(
        f"\n=== Release Benchmark Pipeline 全部完成 (共 {total} 步) ===",
        flush=True,
    )
    return 0


__all__ = [
    "engine_config_to_suite_set_args",
    "register_parser",
]
