"""CLI 子命令：mini-infra bench scheduler case

队列调度器（Scheduler）单用例评测执行入口。套件执行请使用 `mini-infra bench sweep --engine
scheduler`。
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from mini_infra.bench.cases import (
    BenchmarkCase,
    PromptSource,
    SyntheticPrompts,
    TextPrompts,
    WorkloadProfile,
    load_prompts_jsonl,
)
from mini_infra.bench.correctness import check_correctness
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.env import (
    git_info,
    gpu_info,
    require_cuda,
)
from mini_infra.bench.paths import CASE_DIR
from mini_infra.bench.result import (
    build_benchmark_record,
    save_benchmark_record,
)
from mini_infra.bench.scheduler.format import format_table
from mini_infra.bench.scheduler.run_case import run_case
from mini_infra.bench.spec.common.lengths import make_arrival_times
from mini_infra.cli.commands.bench.args import add_common_args
from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    BATCHING_POLICY_KINDS,
    BatchingMethod,
    CudaGraphMode,
    DenseCacheConfig,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    SpeculativeConfig,
    kv_cache_config_from_str,
    parse_attention_backend_kind,
    scheduler_config_from_str,
)
from mini_infra.engine import Qwen3Tokenizer
from mini_infra.model import ModelConfig
from mini_infra.worker import open_resource_pool


def _add_scheduler_case_args(
    p: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """向 parser 添加 scheduler case 参数。"""
    add_common_args(p)
    p.add_argument(
        "--caching-method",
        choices=[DenseCacheConfig.kind, PagedCacheConfig.kind],
        default=DenseCacheConfig.kind,
        help=f"执行的 KV 缓存管理策略（默认: {DenseCacheConfig.kind}）",
    )
    p.add_argument(
        "--batching-method",
        choices=[BatchingMethod.CONTINUOUS.value, BatchingMethod.FIXED.value],
        default=BatchingMethod.CONTINUOUS.value,
        help=f"执行的批处理调度策略（默认: {BatchingMethod.CONTINUOUS.value}）",
    )
    p.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="Paged KV Cache 的 physical block 大小（默认: 16，仅 paged-kv-cache 时生效）",
    )
    p.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Paged KV Cache 的 physical block pool 总块数（可选，默认按负载自动推导，仅 paged-kv-cache 时生效）",
    )
    p.add_argument(
        "--prefix-caching",
        choices=["disabled", "enabled"],
        default="disabled",
        help="Paged KV Cache 的 prefix caching：复用多请求公共前缀的 K/V 并跳过其 Prefill 计算，"
        "仅支持 paged-kv-cache（默认: %(default)s）",
    )
    p.add_argument(
        "--max-running-requests",
        type=int,
        default=None,
        help="调度队列最大运行并发数（默认: 4）",
    )
    p.add_argument(
        "--batching-policy",
        choices=list(BATCHING_POLICY_KINDS),
        default=PrefillFirstConfig.kind,
        help="迭代级单步组批策略：token-budget / chunked-prefill / ragged-batch 仅支持 continuous-batching，"
        "chunked-prefill / ragged-batch 另需 paged-kv-cache（默认: %(default)s）",
    )
    p.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="token-budget / chunked-prefill / ragged-batch 策略的单步 token 上限，须不小于 --max-running-requests",
    )
    p.add_argument(
        "--attention-backend",
        choices=list(ATTENTION_BACKEND_KINDS),
        default="eager",
        help="Attention 核心计算后端（默认: %(default)s）",
    )
    p.add_argument(
        "--cudagraph-mode",
        choices=[m.value for m in CudaGraphMode],
        default=CudaGraphMode.NONE.value,
        help="CUDA Graph 录制与重放模式：none / full-decode / piecewise / full-and-piecewise，"
        "非 none 仅支持 paged-kv-cache（默认: %(default)s）",
    )
    p.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=None,
        help="Speculative Decoding 每轮草稿最大 Token 数（>= 1）；"
        "非空时仅支持 paged-kv-cache + continuous-batching + ragged-batch，"
        "并需配合 --draft-model（默认: %(default)s，关闭）",
    )
    p.add_argument(
        "--draft-model",
        default=None,
        help="Speculative Decoding 草稿模型 ID 或本地目录（需配合 --num-speculative-tokens）",
    )
    p.add_argument(
        "--draft-revision",
        default=None,
        help="草稿模型版本（默认按 MODEL_REVISIONS 自动解析）",
    )
    p.add_argument(
        "--kv-offload-cpu-blocks",
        type=int,
        default=None,
        help="L2 Host CPU KV Cache Offloading 的 cpu offload pool 容量（CPU 物理块数，>= 1）；"
        "非空时仅支持开启 prefix caching 的 paged-kv-cache + continuous-batching + "
        "ragged-batch（默认: %(default)s，关闭）",
    )
    p.add_argument(
        "--kv-offload-sync-load-max-blocks",
        type=int,
        default=0,
        help="触发 sync_load 快路径的最大 L2 命中块数阈值（>= 0；须配合 "
        "--kv-offload-cpu-blocks 使用，默认: %(default)s）",
    )
    p.add_argument(
        "--prompt-length",
        type=int,
        default=128,
        help="统一输入 Prompt 长度（默认: 128）",
    )
    p.add_argument(
        "--prompt-lens",
        type=int,
        nargs="+",
        default=None,
        help="逐请求输入 Prompt 长度列表（可选，与 --prompts 互斥）",
    )
    p.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="自然语言输入提示词列表（与 --prompts-file / --prompt-lens 互斥，经 Tokenizer 编码为真实请求）",
    )
    p.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="受控自然语言 Prompt JSONL 文件路径（每行含 'prompt' 字段；与 --prompts / --prompt-lens 互斥）",
    )
    p.add_argument(
        "--prompt-indices",
        type=int,
        nargs="+",
        default=None,
        help="从 --prompts-file 中选取的 0-based 行下标列表（缺省按序读取全部条目）",
    )
    p.add_argument("--request-count", type=int, default=8, help="请求总数（默认: 8）")
    p.add_argument(
        "--output-budget",
        type=int,
        default=20,
        help="统一输出 Token 预算（默认: 20）",
    )
    p.add_argument(
        "--output-budgets",
        type=int,
        nargs="+",
        default=None,
        help="逐请求输出 Token 预算列表（可选）",
    )
    p.add_argument(
        "--arrival-interval-ms",
        type=float,
        default=0.0,
        help="错峰到达时间间隔 ms（默认: 0.0）",
    )
    p.add_argument(
        "--arrival-times-ms",
        type=float,
        nargs="+",
        default=None,
        help="逐请求到达时间列表 ms（可选）",
    )
    p.add_argument(
        "--update-golden",
        action="store_true",
        help="用当前 (model, dtype) 的 eager 输出写入/更新 golden_output_tokens.json",
    )
    return p


def register_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """在 bench 下注册 scheduler 组及 case 子命令。"""
    scheduler_parser = subparsers.add_parser(
        "scheduler", help="队列调度器（Scheduler: Fixed vs Continuous）基准测试"
    )
    scheduler_subs = scheduler_parser.add_subparsers(
        dest="scheduler_subcommand", required=True
    )

    case_parser = scheduler_subs.add_parser("case", help="运行单用例 Scheduler 基准测试")
    _add_scheduler_case_args(case_parser)
    case_parser.set_defaults(func=handle_case)
    return scheduler_parser


def handle_case(args: argparse.Namespace) -> int:
    method = BatchingMethod(args.batching_method)
    max_running = args.max_running_requests or 4
    kv_cache_config = kv_cache_config_from_str(
        args.caching_method,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        is_prefix_caching_enabled=(args.prefix_caching == "enabled"),
    )
    scheduler_config = scheduler_config_from_str(
        args.batching_policy,
        max_running_requests=max_running,
        token_budget=args.token_budget,
    )
    attention_backend = parse_attention_backend_kind(args.attention_backend)
    cudagraph_mode = CudaGraphMode.from_str(args.cudagraph_mode)
    num_spec_tokens = args.num_speculative_tokens
    draft_model_id = args.draft_model
    draft_revision = args.draft_revision
    if num_spec_tokens is not None and draft_model_id is None:
        raise ValueError("启用 --num-speculative-tokens 时必须同时指定 --draft-model")
    if num_spec_tokens is None and (
        draft_model_id is not None or draft_revision is not None
    ):
        raise ValueError(
            "指定 --draft-model / --draft-revision 时必须同时指定 --num-speculative-tokens"
        )
    speculative_config: SpeculativeConfig | None = None
    if num_spec_tokens is not None:
        assert draft_model_id is not None
        speculative_config = SpeculativeConfig(
            num_spec_tokens,
            model=draft_model_id,
            revision=draft_revision,
        )
    kv_offload_cpu_blocks = args.kv_offload_cpu_blocks
    kv_offload_sync_load_max_blocks = args.kv_offload_sync_load_max_blocks
    if kv_offload_cpu_blocks is None and kv_offload_sync_load_max_blocks != 0:
        raise ValueError(
            "指定非零 --kv-offload-sync-load-max-blocks 时必须同时指定 "
            "--kv-offload-cpu-blocks"
        )
    kv_offloading_config: KVOffloadingConfig | None = (
        KVOffloadingConfig(
            kv_offload_cpu_blocks,
            sync_load_max_blocks=kv_offload_sync_load_max_blocks,
        )
        if kv_offload_cpu_blocks is not None
        else None
    )
    prompt_modes_specified = sum(
        x is not None for x in (args.prompts, args.prompts_file, args.prompt_lens)
    )
    if prompt_modes_specified > 1:
        raise ValueError("--prompts、--prompts-file 与 --prompt-lens 互斥，不能同时指定")
    if args.prompt_indices is not None and args.prompts_file is None:
        raise ValueError("指定 --prompt-indices 时必须同时提供 --prompts-file")
    if args.prompts is not None and any(not p.strip() for p in args.prompts):
        raise ValueError("--prompts 中每项都必须是非空字符串")

    target_config = EngineConfig(
        kv_cache_config,
        batching_method=method,
        scheduler_config=scheduler_config,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
        speculative_config=speculative_config,
        kv_offloading_config=kv_offloading_config,
    )

    device = require_cuda()
    model_config = ModelConfig.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
    )
    if speculative_config is not None:
        assert speculative_config.model is not None
        draft_model_config = ModelConfig.from_pretrained(
            speculative_config.model,
            revision=speculative_config.revision,
            dtype=model_config.dtype,
        )
        if draft_model_config.vocab_size != model_config.vocab_size:
            raise ValueError(
                f"draft_model vocab_size={draft_model_config.vocab_size} 必须与 "
                f"target model vocab_size={model_config.vocab_size} 一致"
            )
    assert model_config.resolved_dir is not None
    tokenizer = Qwen3Tokenizer(model_config.resolved_dir)

    if args.prompts is not None:
        prompt_source: PromptSource = TextPrompts(prompts=tuple(args.prompts))
    elif args.prompts_file is not None:
        resolved_prompts_file = args.prompts_file.resolve()
        pool = load_prompts_jsonl(resolved_prompts_file)
        if args.prompt_indices is not None:
            for idx in args.prompt_indices:
                if idx < 0 or idx >= len(pool):
                    raise ValueError(
                        f"--prompt-indices 含越界下标 {idx}，语料池大小 {len(pool)}"
                    )
            indices = tuple(args.prompt_indices)
            selected = tuple(pool[idx] for idx in indices)
        else:
            indices = tuple(range(len(pool)))
            selected = pool
        prompt_source = TextPrompts(
            prompts=selected,
            source_file=resolved_prompts_file,
            source_indices=indices,
        )
    elif args.prompt_lens is not None:
        prompt_source = SyntheticPrompts(prompt_lens=tuple(args.prompt_lens))
    else:
        prompt_source = SyntheticPrompts(
            prompt_lens=(args.prompt_length,) * args.request_count
        )
    req_count = prompt_source.num_requests
    max_new_tokens: int | tuple[int, ...] = (
        tuple(args.output_budgets)
        if args.output_budgets is not None
        else args.output_budget
    )
    arrival_ms = (
        tuple(args.arrival_times_ms)
        if args.arrival_times_ms is not None
        else tuple(make_arrival_times(req_count, args.arrival_interval_ms))
    )
    warmup = args.warmup if args.warmup is not None else 1
    repeats = args.repeats if args.repeats is not None else 3

    output_budgets = (
        (max_new_tokens,) * req_count
        if isinstance(max_new_tokens, int)
        else tuple(max_new_tokens)
    )
    workload_profile = WorkloadProfile(
        workload_id="custom",
        prompt_source=prompt_source,
        output_budgets=output_budgets,
        arrival_ms=arrival_ms,
    )
    case_name = "custom"

    case = BenchmarkCase(
        workload_profile=workload_profile,
        batching_method=method,
        kv_cache_config=kv_cache_config,
        scheduler_config=scheduler_config,
        attention_backend=attention_backend,
        cudagraph_mode=cudagraph_mode,
        speculative_config=speculative_config,
        kv_offloading_config=kv_offloading_config,
        suite_name=case_name,
        engine="scheduler",
    )

    block_info = (
        f" block_size={kv_cache_config.block_size}"
        if isinstance(kv_cache_config, PagedCacheConfig)
        else ""
    )

    def on_case_step(phase: str, step_number: int, total_steps: int) -> None:
        count = workload_profile.num_total_requests
        print(
            f"  [{phase} {step_number}/{total_steps}] mode={target_config} requests={count} ...",
            flush=True,
        )

    with open_resource_pool() as resource_pool:
        model = resource_pool.acquire_model(model_config, device)
        cost = ModelCostProfile.from_model(model)
        correctness = check_correctness(
            model_config,
            tokenizer,
            target_config,
            device,
            update_golden=args.update_golden,
        )
        if correctness.passed is False and not args.allow_mismatch:
            sys.exit("正确性检查失败，拒绝记录性能结果（--allow-mismatch 可忽略）")

        env = gpu_info(device)
        peaks = HardwarePeakSpecs.lookup(
            env["gpu"], args.peak_bandwidth_gbs, args.peak_tflops
        )
        if peaks.bandwidth_gbs is None or peaks.tflops is None:
            print(
                f"[warn] 未识别 GPU 峰值规格 {env['gpu']}，对应 MBU/MFU 将为空（可用 --peak-* 指定）"
            )

        print(
            f"[bench-scheduler-case] case={case_name} mode={target_config}{block_info} "
            f"requests={workload_profile.num_total_requests} "
            f"max_running={max_running} warmup={warmup} repeats={repeats} ...",
            flush=True,
        )
        result = run_case(
            model_config=model_config,
            device=device,
            case=case,
            warmup=warmup,
            repeats=repeats,
            on_step_progress=on_case_step,
            cost=cost,
            peaks=peaks,
            tokenizer=tokenizer,
        )
        if args.scale is not None or args.seed is not None:
            result = replace(
                result,
                scale=args.scale,
                seed=args.seed,
            )
        print(result.format_summary())

        git = git_info()
        record = build_benchmark_record(
            args=args,
            model_config=model_config,
            engine_config_label=str(target_config),
            cases=[result],
            correctness=correctness,
            env=env,
            peaks=peaks,
            cost=cost,
            git=git,
            warmup=warmup,
            repeats=repeats,
            engine="scheduler",
        )
    output = args.output or CASE_DIR / f"{git['commit']}_{args.tag}.json"
    save_benchmark_record(output, record, is_dirty=bool(git["dirty"]))

    print()
    print(format_table([result], suite_name=case_name))
    return 0
