"""CLI 子命令：mini-infra run

手写模型单请求/批处理推理与特性对照。
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from mini_infra.core import (
    BATCHING_POLICY_KINDS,
    KV_CACHE_KINDS,
    DenseCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    SpeculativeConfig,
    kv_cache_config_from_str,
    make_requests,
    scheduler_config_from_str,
)
from mini_infra.device import synchronize
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    GenerationResult,
    Qwen3Tokenizer,
    ScheduleResult,
    compute_host_submit_reduction,
    create_paged_engine_core,
    estimate_capture_break_even_decode_steps,
    run_scheduler,
    validate_engine_config,
)
from mini_infra.engine.legacy import LockstepResult
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import (
    ATTENTION_BACKEND_KINDS,
    DEFAULT_MODEL_ID,
    ModelConfig,
    load_model,
    parse_attention_backend_kind,
    resolve_model_directory,
)
from mini_infra.profiling import ProfilerConfig
from mini_infra.worker import CudaGraphMode

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

# 合成 EngineConfig 的全部 CLI 参数（flag -> argparse kwargs），也是 --compare-feature 可
# 选的对比维度。
# 新增 EngineConfig 字段时只需在此登记并在 build_engine_config 中消费，对比能力自动获得。
_ENGINE_CONFIG_ARGS: dict[str, dict[str, Any]] = {
    "--caching-method": {
        "default": DenseCacheConfig.kind,
        "choices": list(KV_CACHE_KINDS),
        "help": "指定基准 KV Cache 策略（默认: %(default)s）",
    },
    "--kv-block-size": {
        "type": int,
        "default": PagedCacheConfig.block_size,
        "help": "Paged KV Cache 每个物理块容纳的 Token 数，仅在 paged-kv-cache 策略下生效（默认: %(default)s）",
    },
    "--num-kv-blocks": {
        "type": int,
        "default": None,
        "help": "Paged KV Cache physical block pool 大小（含 null block），默认按工作负载自动推导为不会耗尽的最小值",
    },
    "--prefix-caching": {
        "default": "disabled",
        "choices": ["disabled", "enabled"],
        "help": "Paged KV Cache 的 prefix caching：复用多请求公共前缀的 K/V 并跳过其 Prefill 计算，"
        "仅支持 paged-kv-cache（默认: %(default)s）",
    },
    "--batching-method": {
        "default": BatchingMethod.NONE.value,
        "choices": [m.value for m in BatchingMethod],
        "help": "指定基准批处理策略（默认: %(default)s）",
    },
    "--max-running-requests": {
        "type": int,
        "default": None,
        "help": "调度器最大并发请求数，仅对 fixed/continuous 调度路径生效（默认: 不限，即 prompt 数量）",
    },
    "--batching-policy": {
        "default": PrefillFirstConfig.kind,
        "choices": list(BATCHING_POLICY_KINDS),
        "help": "迭代级单步组批策略：token-budget / chunked-prefill / ragged-batch 仅支持 continuous-batching，"
        "chunked-prefill / ragged-batch 另需 paged-kv-cache（默认: %(default)s）",
    },
    "--token-budget": {
        "type": int,
        "default": None,
        "help": "token-budget / chunked-prefill / ragged-batch 策略的单步 token 上限，须不小于并发上限",
    },
    "--attention-backend": {
        "default": "eager",
        "choices": list(ATTENTION_BACKEND_KINDS),
        "help": "Attention 核心计算后端：eager 显式物化 Score / Probability（baseline），"
        "flash 为 Triton 手写 FlashAttention 前向 Kernel（需 CUDA；默认: %(default)s）",
    },
    "--cudagraph-mode": {
        "default": CudaGraphMode.NONE.value,
        "choices": [m.value for m in CudaGraphMode],
        "help": "CUDA Graph 录制与重放模式：full-decode 仅整图捕获纯单 Token 步，"
        "piecewise 分段捕获全部步非 Attention 骨干，full-and-piecewise 两者结合；"
        "非 none 仅支持 paged-kv-cache 且需 CUDA（默认: %(default)s）",
    },
    "--num-speculative-tokens": {
        "type": int,
        "default": None,
        "help": "Speculative Decoding 每轮草稿最大 Token 数（>= 1）；"
        "非空时仅支持 paged-kv-cache + continuous-batching + ragged-batch，"
        "并需配合 --draft-model（默认: %(default)s，关闭）",
    },
    "--draft-model": {
        "default": None,
        "help": "Speculative Decoding 草稿模型 ID 或本地目录（需配合 --num-speculative-tokens）",
    },
    "--draft-revision": {
        "default": None,
        "help": "草稿模型版本（默认按 MODEL_REVISIONS 自动解析）",
    },
}


def add_run_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """向指定 parser 添加 run 命令的所有参数。"""
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="模型 ID 或本地目录")
    parser.add_argument(
        "--revision",
        default=None,
        help="模型版本（默认按 MODEL_REVISIONS 自动解析）",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=tuple(_DTYPE_BY_NAME),
        help="模型加载精度（默认按模型 config.json 决定）",
    )
    parser.add_argument(
        "--stop-on-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="命中 EOS Token 时是否提前停止生成（默认: True）",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["用一句话解释 Prefill。", "用一句话解释 Decode。"],
        help="输入提示词列表（默认包含 Prefill 与 Decode 两条提示词）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        nargs="+",
        default=[32],
        metavar="N",
        help="输出 Token 预算：提供 1 个值（所有请求共用）或与 prompts 数量一致的逐请求预算（默认: 32）",
    )
    parser.add_argument("--warmup", type=int, default=1)
    for flag, kwargs in _ENGINE_CONFIG_ARGS.items():
        parser.add_argument(flag, **kwargs)
    parser.add_argument(
        "--compare-feature",
        nargs=3,
        default=None,
        metavar=("ARG", "VALUE1", "VALUE2"),
        help=(
            "对比单个 EngineConfig 参数的两个取值：其余参数保持不变，分别合成两个 EngineConfig 后对照。"
            f"ARG 可选: {[flag.removeprefix('--') for flag in _ENGINE_CONFIG_ARGS]}；"
            "默认值为不限的整型参数可传 none（如 max-running-requests none 2）"
        ),
    )
    parser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否启用底层 PyTorch Profiler 采集算子与 Kernel 耗时明细（默认: False）",
    )
    parser.add_argument(
        "--top-kernels",
        type=int,
        default=10,
        help="展示耗时前 K 个的 CUDA Kernel（默认: 10）",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="导出 TensorBoard 格式性能剖析日志的目录（需配合 --profile 使用）",
    )
    return parser


def register_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """在根/上级 subparsers 中注册 run 子命令。"""
    parser = subparsers.add_parser("run", help="运行手写模型单请求/批处理推理与特性对照")
    add_run_args(parser)
    parser.set_defaults(func=_handle_run)
    return parser


def build_engine_config(args: argparse.Namespace) -> EngineConfig:
    """由扁平的 CLI 参数合成嵌套的 EngineConfig（CLI 参数到配置结构的唯一映射点）。"""
    speculative_config = (
        SpeculativeConfig(
            args.num_speculative_tokens,
            model=args.draft_model,
            revision=args.draft_revision,
        )
        if args.num_speculative_tokens is not None
        else None
    )
    return EngineConfig(
        kv_cache_config_from_str(
            args.caching_method,
            block_size=args.kv_block_size,
            num_blocks=args.num_kv_blocks,
            is_prefix_caching_enabled=args.prefix_caching == "enabled",
        ),
        batching_method=BatchingMethod.from_str(args.batching_method),
        scheduler_config=scheduler_config_from_str(
            args.batching_policy,
            max_running_requests=args.max_running_requests,
            token_budget=args.token_budget,
        ),
        attention_backend=parse_attention_backend_kind(args.attention_backend),
        cudagraph_mode=CudaGraphMode.from_str(args.cudagraph_mode),
        speculative_config=speculative_config,
    )


def _parse_engine_arg_value(flag: str, raw: str) -> Any:
    """按参数登记的 type / choices 解析对比取值；默认值为 None 的参数接受 none 表示不设
    置。"""
    kwargs = _ENGINE_CONFIG_ARGS[flag]
    if raw == "none" and kwargs["default"] is None:
        return None
    value = kwargs.get("type", str)(raw)
    choices = kwargs.get("choices")
    if choices is not None and value not in choices:
        raise ValueError(
            f"--compare-feature {flag.removeprefix('--')} 的取值 '{raw}' 非法，可选: {choices}"
        )
    return value


def resolve_compare_feature(
    args: argparse.Namespace,
) -> tuple[tuple[EngineConfig, EngineConfig], str]:
    """解析 --compare-feature ARG VALUE1 VALUE2：ARG 分别取两个值、其余参数不变，合成两个
    EngineConfig。

    返回 ((config1, config2), 对比描述)。若两个取值在当前其余参数下合成出相同配置（如
    dense-kv-cache 下
    对比 kv-block-size），说明该参数不生效，直接报错而非输出无意义的对照。
    """
    arg_name, raw1, raw2 = args.compare_feature
    flag = f"--{arg_name}"
    if flag not in _ENGINE_CONFIG_ARGS:
        valid = [f.removeprefix("--") for f in _ENGINE_CONFIG_ARGS]
        raise ValueError(
            f"--compare-feature 参数 '{arg_name}' 不是 EngineConfig 参数，可选: {valid}"
        )
    dest = arg_name.replace("-", "_")
    config1, config2 = (
        build_engine_config(
            argparse.Namespace(**{**vars(args), dest: _parse_engine_arg_value(flag, raw)})
        )
        for raw in (raw1, raw2)
    )
    if config1 == config2:
        raise ValueError(
            f"--compare-feature {arg_name} 的两个取值 '{raw1}' / '{raw2}' "
            f"在当前其余参数下合成了相同的 EngineConfig（{config1}），该参数不生效"
        )
    return (config1, config2), f"{arg_name}: {raw1} vs {raw2}"


def resolve_budgets(max_new_tokens: Sequence[int], num_prompts: int) -> int | list[int]:
    """将 --max-new-tokens 归一化：1 个值广播为 int，与 prompts 等长则逐请求预算，否则报
    错。"""
    budgets = list(max_new_tokens)
    if any(b < 1 for b in budgets):
        raise ValueError("--max-new-tokens 必须大于 0")
    if len(budgets) == 1:
        return budgets[0]
    if len(budgets) == num_prompts:
        return budgets
    raise ValueError(
        f"--max-new-tokens 应提供 1 个值或与 prompts 数量一致（{num_prompts}），当前传入 {len(budgets)} 个"
    )


def shrink_budgets(budgets: int | list[int], limit: int) -> int | list[int]:
    """将预算截断到不超过 limit（用于 warmup）。"""
    if isinstance(budgets, int):
        return min(budgets, limit)
    return [min(b, limit) for b in budgets]


def uses_scheduler(configs: Sequence[EngineConfig]) -> bool:
    """只要任一配置使用 continuous batching 或 paged-kv-cache，所有结果都统一由
    run_scheduler 产出（指标可比）。"""
    return any(
        c.batching_method is BatchingMethod.CONTINUOUS
        or isinstance(c.kv_cache_config, PagedCacheConfig)
        for c in configs
    )


def run_config(
    config: EngineConfig,
    model: torch.nn.Module,
    input_ids,
    sequences: Sequence[Sequence[int]],
    budgets: int | list[int],
    options: GenerationOptions,
    via_scheduler: bool,
) -> GenerationResult:
    """执行单个 EngineConfig：via_scheduler 为 True 时统一由 run_scheduler 产出；否则沿用
    generate。"""
    if via_scheduler:
        if isinstance(config.kv_cache_config, NoCacheConfig):
            raise ValueError(
                "调度路径依赖 KV Cache，请将 --caching-method 设为 dense-kv-cache 或 paged-kv-cache"
            )
        if options.logits_capture == "all-steps":
            raise ValueError('调度路径暂不支持 logits_capture="all-steps"')
        requests = make_requests(sequences, budgets)
        return run_scheduler(
            config,
            model,
            requests,
            options.eos_token_id,
            pad_token_id=options.pad_token_id,
            stop_on_eos=options.stop_on_eos,
            should_capture_first_token_logits=(options.logits_capture == "first-token"),
            profiler_config=options.profiler_config,
            draft_model=options.draft_model,
        )
    return generate(config, model, input_ids, budgets, options=options)


def _print_schedule_metrics(result: ScheduleResult) -> None:
    sm = result.schedule_metrics
    print("Makespan: %.2f ms" % sm.makespan_ms)
    print("排队延迟 p50/p95: %.2f / %.2f ms" % (sm.queue_ms_p50, sm.queue_ms_p95))
    print("Prefill 延迟 p50/p95: %.2f / %.2f ms" % (sm.prefill_ms_p50, sm.prefill_ms_p95))
    print("TTFT p50/p95: %.2f / %.2f ms" % (sm.ttft_ms_p50, sm.ttft_ms_p95))
    print(
        "ITL p50/p95/max: %.2f / %.2f / %.2f ms"
        % (sm.itl_ms_p50, sm.itl_ms_p95, sm.itl_ms_max)
    )
    mixed_info = f" / Mixed: {sm.num_mixed_steps}" if sm.num_mixed_steps else ""
    print(
        "调度步数 Prefill/Decode: %d / %d%s，最长连续 Prefill: %d 步，oversize prefill: %d 次"
        % (
            sm.num_prefill_steps,
            sm.num_decode_steps,
            mixed_info,
            sm.max_consecutive_prefill_steps,
            sm.num_oversize_prefill_steps,
        )
    )
    print(
        "Prefill chunk 数: %d，单步最大 padded token: %d，最长 Prefill 步: %.2f ms"
        % (
            sm.num_prefill_chunks,
            sm.max_prefill_step_tokens,
            sm.max_prefill_step_ms,
        )
    )
    if sm.num_decode_steps > 0:
        print(
            "平均 Decode 单步耗时: %.2f ms（Host 提交: %.3f ms）"
            % (sm.mean_decode_step_ms, sm.mean_decode_host_submit_ms)
        )
    if sm.num_mixed_steps > 0:
        print(
            "平均 Mixed 单步耗时: %.2f ms（Host 提交: %.3f ms）"
            % (sm.mean_mixed_step_ms, sm.mean_mixed_host_submit_ms)
        )
    if sm.num_preemptions > 0:
        print(
            "抢占驱逐（recompute）: %d 次，重算 Token 数: %d"
            % (sm.num_preemptions, sm.num_recomputed_tokens)
        )
    print("Cache 管理耗时占比: %.2f%%" % (sm.cache_management_fraction * 100))
    info = result.batch_info
    if info is not None and info.running_capacity_utilization is not None:
        print("并发容量利用率: %.2f%%" % (info.running_capacity_utilization * 100))


def _print_speculative_metrics(result: ScheduleResult) -> None:
    spec = result.speculative_metrics
    if spec is None:
        return
    mib = 1024**2
    print(
        "Speculative Decoding: k=%d, 验证事件=%d, 提出=%d, 接受=%d, 接受率=%.2f%%"
        % (
            spec.num_speculative_tokens,
            spec.num_request_verify_events,
            spec.num_proposed_tokens,
            spec.num_accepted_tokens,
            spec.acceptance_rate * 100.0,
        )
    )
    print(
        "Speculative 接受长度: 平均每轮接受=%.2f Token, 平均接受长度=%.2f Token/轮"
        % (spec.mean_accepted_tokens_per_round, spec.mean_acceptance_length)
    )
    pos_rates = ", ".join(f"{rate * 100.0:.1f}%" for rate in spec.acceptance_rate_per_pos)
    print("Speculative 逐位接受率: [%s]" % pos_rates)
    print(
        "Speculative Draft 统计: 前向步数=%d, Verify 步数=%d, 模型耗时=%.2f ms, "
        "准备耗时=%.2f ms, Draft KV Pool=%.2f MiB"
        % (
            spec.num_draft_forward_steps,
            spec.num_target_verify_steps,
            spec.draft_model_ms,
            spec.draft_prepare_ms,
            spec.draft_kv_cache_pool_bytes / mib,
        )
    )


def print_result(
    config: EngineConfig,
    result,
    tokenizer: Qwen3Tokenizer,
    tensorboard_dir: Path | None = None,
) -> None:
    print("\n[%s]" % config)
    is_prefix_caching_enabled = config.kv_cache_config.is_prefix_caching_enabled
    for seq in result.sequences:
        print("请求 %d Token IDs: %s" % (seq.request_idx, seq.token_ids))
        print(
            "请求 %d 输出: %s"
            % (
                seq.request_idx,
                tokenizer.decode(seq.token_ids, skip_special_tokens=True),
            )
        )
        if is_prefix_caching_enabled:
            print(
                "请求 %d prefix cache 命中 Token 数: %d / %d"
                % (seq.request_idx, seq.prefix_cache_hit_tokens, seq.prompt_len)
            )
    if isinstance(result, ScheduleResult):
        num_prompt_tokens = sum(seq.prompt_len for seq in result.sequences)
        num_computed_prompt_tokens = num_prompt_tokens - sum(
            seq.prefix_cache_hit_tokens for seq in result.sequences
        )
        print(
            "实际 Prefill 计算的 Prompt Token 数: %d / %d"
            % (num_computed_prompt_tokens, num_prompt_tokens)
        )

    print("端到端 Wall-clock 延迟: %.2f ms" % result.metrics.e2e_wall_ms)
    print("端到端模型计算延迟: %.2f ms" % result.metrics.e2e_model_ms)
    print("请求吞吐: %.3f requests/s" % result.metrics.throughput_req_s)
    print("输出吞吐: %.3f tokens/s" % result.metrics.throughput_tok_s)

    # 细粒度执行与显存指标（按 LockstepResult / ScheduleResult 对称分派）
    if isinstance(result, LockstepResult):
        lm = result.lockstep_metrics
        print("Prefill 延迟: %.2f ms" % lm.ttft_ms)
        print("平均 Decode 迭代延迟: %.2f ms" % lm.mean_tpot_ms)
        print("P50 Decode 延迟: %.2f ms" % lm.p50_tpot_ms)
        print("P95 Decode 延迟: %.2f ms" % lm.p95_tpot_ms)
    if config.is_batch and result.batch_info is not None:
        print("Padding 有效率: %.2f%%" % (result.batch_info.padding_efficiency * 100))
        print("batch slot 利用率: %.2f%%" % (result.batch_info.slot_utilization * 100))
    if isinstance(result, ScheduleResult):
        _print_schedule_metrics(result)
        _print_speculative_metrics(result)
    kv_profile = result.memory.kv_cache
    print("峰值显存: %.2f MiB" % result.memory.peak_allocated_mb)
    print("最终 KV Cache: %.2f MiB" % kv_profile.peak_live_kv_cache_mb)
    if kv_profile.peak_kv_cache_pool_mb > 0:
        print("峰值 KV Cache Pool: %.2f MiB" % kv_profile.peak_kv_cache_pool_mb)
    if kv_profile.paged_cache is not None:
        pc = kv_profile.paged_cache
        print(
            "Paged physical block pool: block_size=%d, 峰值使用块=%d/%d"
            % (pc.block_size, pc.peak_used_blocks, pc.num_blocks)
        )
        if is_prefix_caching_enabled:
            print(
                "Prefix cache: 命中 Token %d / Prompt Token %d（命中率 %.2f%%），淘汰块数=%d"
                % (
                    pc.prefix_cache_hit_tokens,
                    pc.prefix_cache_prompt_tokens,
                    pc.prefix_cache_hit_rate * 100,
                    pc.prefix_cache_block_eviction_count,
                )
            )
    if (
        isinstance(result, ScheduleResult)
        and result.cudagraph_capture_profile is not None
    ):
        cg = result.cudagraph_capture_profile
        mib = 1024**2
        parts = [f"mode={cg.cudagraph_mode}"]
        if cg.captured_batch_sizes:
            parts.append(f"batch_sizes={list(cg.captured_batch_sizes)}")
        if cg.piecewise is not None:
            pw = cg.piecewise
            parts.append(f"token_sizes={list(pw.captured_token_sizes)}")
            parts.append(f"segments={pw.num_segments}")
            parts.append(f"workspace={pw.workspace_bytes / mib:.2f} MiB")
        parts.extend(
            [
                f"capture_ms={cg.capture_ms:.2f} ms",
                f"allocated_delta={cg.capture_allocated_bytes / mib:.2f} MiB",
                f"reserved_delta={cg.capture_reserved_bytes / mib:.2f} MiB",
                f"static_buffer={cg.static_buffer_bytes / mib:.2f} MiB",
            ]
        )
        print("CUDA Graph 录制: " + ", ".join(parts))
    if isinstance(result, LockstepResult):
        decode_times = result.trace.step_latencies_ms[1:]
        if decode_times:
            print("逐步 Decode 延迟(ms):", [round(value, 2) for value in decode_times])

    if result.op_breakdown:
        breakdown = result.op_breakdown
        print("\n--- [%s] 算子与模块耗时分析 (Profiler) ---" % config)
        if breakdown.time_share_by_module:
            print("各模块耗时占比 (Module Scope):")
            for mod, share in breakdown.time_share_by_module.items():
                print("  %-20s: %6.2f%%" % (mod, share * 100))
        if breakdown.time_share_by_kernel_category:
            print("算子类型耗时占比 (Kernel Category):")
            for cat, share in breakdown.time_share_by_kernel_category.items():
                print("  %-20s: %6.2f%%" % (cat, share * 100))
        top_k = breakdown.top_kernels
        if top_k:
            print("Top-%d CUDA Kernels:" % len(top_k))
            for rank, k in enumerate(top_k, 1):
                print(
                    "  %2d. %-45s | %8.3f ms | %6.2f%% | %4d 次"
                    % (rank, k.name[:45], k.cuda_ms, k.share * 100, k.calls)
                )
    if tensorboard_dir is not None:
        print("TensorBoard Trace 目录: %s" % tensorboard_dir)


def _print_prompt_summary(sequences: Sequence[Sequence[int]]) -> None:
    if len(sequences) == 1:
        print(f"Prompt 数量: 1，Token 数: {len(sequences[0])}")
    else:
        prompt_lens = [len(s) for s in sequences]
        print(f"Prompt 数量: {len(sequences)}，各请求 Token 数: {prompt_lens}")


def _run_single_paged_config(
    args: argparse.Namespace,
    cfg: EngineConfig,
    device: torch.device,
    tokenizer: Qwen3Tokenizer,
    sequences: Sequence[Sequence[int]],
    budgets: int | list[int],
) -> int:
    """单配置 Paged 路径：由 Worker 内部按 ModelConfig 加载权重，单常驻 EngineCore 复用
    warmup 与实测。"""
    model_config = ModelConfig(args.model, revision=args.revision, dtype=args.dtype)
    requests = make_requests(sequences, budgets)
    warmup_requests = make_requests(sequences, shrink_budgets(budgets, 2))
    tb_dir = args.tensorboard_dir if args.profile else None
    profiler_config: ProfilerConfig | None = (
        ProfilerConfig.for_trace(tb_dir, report_top_kernels=args.top_kernels)
        if tb_dir is not None
        else (
            ProfilerConfig(report_top_kernels=args.top_kernels) if args.profile else None
        )
    )
    with create_paged_engine_core(
        cfg,
        model_config,
        device,
        requests,
        profiler_config=profiler_config,
    ) as engine:
        for _ in range(args.warmup):
            engine.run(
                warmup_requests,
                eos_token_id=tokenizer.eos_token_id,
                stop_on_eos=args.stop_on_eos,
                should_reset_prefix_cache=True,
                should_profile=False,
            )
        synchronize(device)
        _print_prompt_summary(sequences)
        if args.tensorboard_dir is not None and not args.profile:
            print(
                "[warn] 指定了 --tensorboard-dir 但未开启 --profile，将不会采集并导出 TensorBoard 日志。"
            )
        result = engine.run(
            requests,
            eos_token_id=tokenizer.eos_token_id,
            stop_on_eos=args.stop_on_eos,
            should_reset_prefix_cache=True,
            should_profile=True,
        )
    print_result(cfg, result, tokenizer, tensorboard_dir=tb_dir)
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    """执行 run 命令。"""
    if args.max_running_requests is not None and args.max_running_requests < 1:
        raise ValueError("--max-running-requests 必须大于 0")
    if args.warmup < 0:
        raise ValueError("--warmup 不能小于 0")
    # 先合成并校验配置再加载模型：非法参数组合在加载权重前即报错
    compare_feature_name = None
    if args.compare_feature:
        configs, compare_feature_name = resolve_compare_feature(args)
    else:
        configs = (build_engine_config(args),)
    for cfg in configs:
        validate_engine_config(cfg)
    speculative_configs = [
        cfg.speculative_config for cfg in configs if cfg.speculative_config is not None
    ]
    if any(spec.model is None for spec in speculative_configs):
        raise ValueError("启用 --num-speculative-tokens 时必须同时指定 --draft-model")
    if not speculative_configs and (
        args.draft_model is not None or args.draft_revision is not None
    ):
        raise ValueError(
            "指定 --draft-model / --draft-revision 时必须启用 --num-speculative-tokens"
            "（或通过 --compare-feature num-speculative-tokens 对比）"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("本实验需要可用的 NVIDIA GPU")

    device = torch.device("cuda")
    model_directory = resolve_model_directory(args.model, args.revision)
    tokenizer = Qwen3Tokenizer(model_directory)

    prompts = args.prompts
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts]
    budgets = resolve_budgets(args.max_new_tokens, len(sequences))

    if len(configs) == 1 and isinstance(configs[0].kv_cache_config, PagedCacheConfig):
        return _run_single_paged_config(
            args, configs[0], device, tokenizer, sequences, budgets
        )

    model_dtype = _DTYPE_BY_NAME[args.dtype] if args.dtype is not None else None
    if len(sequences) == 1:
        input_ids = torch.tensor(sequences, dtype=torch.long, device=device)
    else:
        input_ids = sequences

    model = load_model(model_directory, device, dtype=model_dtype)
    draft_models_by_key: dict[tuple[str, str | None], torch.nn.Module] = {}
    loaded_by_dir: dict[str, torch.nn.Module] = {model_directory: model}
    for spec in speculative_configs:
        assert spec.model is not None
        draft_key = (spec.model, spec.revision)
        if draft_key in draft_models_by_key:
            continue
        draft_directory = resolve_model_directory(spec.model, spec.revision)
        if draft_directory not in loaded_by_dir:
            loaded_by_dir[draft_directory] = load_model(
                draft_directory, device, dtype=model_dtype
            )
        draft_models_by_key[draft_key] = loaded_by_dir[draft_directory]

    def _draft_model_for(cfg: EngineConfig) -> torch.nn.Module | None:
        spec = cfg.speculative_config
        if spec is None:
            return None
        assert spec.model is not None
        return draft_models_by_key[(spec.model, spec.revision)]

    via_scheduler = uses_scheduler(configs)
    if args.max_running_requests is not None and not via_scheduler:
        print(
            "[warn] --max-running-requests 仅对调度路径（含 continuous-batching）生效，当前对比未启用，将被忽略。"
        )

    for cfg in configs:
        warmup_opts = GenerationOptions(
            eos_token_id=tokenizer.eos_token_id,
            stop_on_eos=args.stop_on_eos,
            draft_model=_draft_model_for(cfg),
        )
        for _ in range(args.warmup):
            run_config(
                cfg,
                model,
                input_ids,
                sequences,
                shrink_budgets(budgets, 2),
                warmup_opts,
                via_scheduler,
            )
        synchronize(device)

    _print_prompt_summary(sequences)

    if args.tensorboard_dir is not None and not args.profile:
        print(
            "[warn] 指定了 --tensorboard-dir 但未开启 --profile，将不会采集并导出 TensorBoard 日志。"
        )

    results = {}
    for cfg in configs:
        tb_dir = None
        if args.profile and args.tensorboard_dir is not None:
            tb_dir = (
                args.tensorboard_dir / str(cfg).replace("/", "_")
                if args.compare_feature
                else args.tensorboard_dir
            )
        profiler_config: ProfilerConfig | None = (
            ProfilerConfig.for_trace(tb_dir, report_top_kernels=args.top_kernels)
            if tb_dir is not None
            else (
                ProfilerConfig(report_top_kernels=args.top_kernels)
                if args.profile
                else None
            )
        )

        run_opts = GenerationOptions(
            eos_token_id=tokenizer.eos_token_id,
            stop_on_eos=args.stop_on_eos,
            profiler_config=profiler_config,
            draft_model=_draft_model_for(cfg),
        )
        results[cfg] = run_config(
            cfg, model, input_ids, sequences, budgets, run_opts, via_scheduler
        )
        print_result(cfg, results[cfg], tokenizer, tensorboard_dir=tb_dir)

    if len(configs) == 2:
        baseline = results[configs[0]]
        optimized = results[configs[1]]
        print(f"\n[特性 '{compare_feature_name}' 对照结论]")
        same_tokens = [s.token_ids for s in baseline.sequences] == [
            s.token_ids for s in optimized.sequences
        ]
        print("逐请求 Token 一致:", same_tokens)
        if isinstance(baseline, LockstepResult) and isinstance(optimized, LockstepResult):
            baseline_decode = baseline.lockstep_metrics.mean_tpot_ms
            optimized_decode = optimized.lockstep_metrics.mean_tpot_ms
            if optimized_decode > 0:
                print("平均 Decode 加速比: %.2fx" % (baseline_decode / optimized_decode))
        elif isinstance(baseline, ScheduleResult) and isinstance(
            optimized, ScheduleResult
        ):
            baseline_decode_ms = baseline.schedule_metrics.mean_decode_step_ms
            optimized_decode_ms = optimized.schedule_metrics.mean_decode_step_ms
            if (
                baseline.schedule_metrics.num_decode_steps > 0
                and optimized.schedule_metrics.num_decode_steps > 0
                and optimized_decode_ms > 0
            ):
                print(
                    "平均 Decode 单步耗时: %.2f ms -> %.2f ms (%.2fx)"
                    % (
                        baseline_decode_ms,
                        optimized_decode_ms,
                        baseline_decode_ms / optimized_decode_ms,
                    )
                )
                baseline_host_ms = baseline.schedule_metrics.mean_decode_host_submit_ms
                optimized_host_ms = optimized.schedule_metrics.mean_decode_host_submit_ms
                host_reduction = compute_host_submit_reduction(
                    baseline_host_ms, optimized_host_ms
                )
                if host_reduction is not None:
                    delta_label = (
                        f"下降 {host_reduction * 100.0:.1f}%"
                        if host_reduction >= 0.0
                        else f"增加 {-host_reduction * 100.0:.1f}%"
                    )
                    print(
                        "平均 Decode Host 提交耗时: %.3f ms -> %.3f ms (%s)"
                        % (baseline_host_ms, optimized_host_ms, delta_label)
                    )
                if (
                    optimized.cudagraph_capture_profile is not None
                    and baseline.cudagraph_capture_profile is None
                ):
                    break_even = estimate_capture_break_even_decode_steps(
                        optimized.cudagraph_capture_profile.capture_ms,
                        baseline_decode_ms,
                        optimized_decode_ms,
                    )
                    if break_even is not None:
                        print(
                            "CUDA Graph 录制摊销步数（估算）: %.2f Decode 步" % break_even
                        )
            baseline_mixed_ms = baseline.schedule_metrics.mean_mixed_step_ms
            optimized_mixed_ms = optimized.schedule_metrics.mean_mixed_step_ms
            if (
                baseline.schedule_metrics.num_mixed_steps > 0
                and optimized.schedule_metrics.num_mixed_steps > 0
                and optimized_mixed_ms > 0
            ):
                print(
                    "平均 Mixed 单步耗时: %.2f ms -> %.2f ms (%.2fx)"
                    % (
                        baseline_mixed_ms,
                        optimized_mixed_ms,
                        baseline_mixed_ms / optimized_mixed_ms,
                    )
                )
                baseline_mixed_host_ms = (
                    baseline.schedule_metrics.mean_mixed_host_submit_ms
                )
                optimized_mixed_host_ms = (
                    optimized.schedule_metrics.mean_mixed_host_submit_ms
                )
                mixed_host_reduction = compute_host_submit_reduction(
                    baseline_mixed_host_ms, optimized_mixed_host_ms
                )
                if mixed_host_reduction is not None:
                    delta_label = (
                        f"下降 {mixed_host_reduction * 100.0:.1f}%"
                        if mixed_host_reduction >= 0.0
                        else f"增加 {-mixed_host_reduction * 100.0:.1f}%"
                    )
                    print(
                        "平均 Mixed Host 提交耗时: %.3f ms -> %.3f ms (%s)"
                        % (
                            baseline_mixed_host_ms,
                            optimized_mixed_host_ms,
                            delta_label,
                        )
                    )
        if baseline.metrics.e2e_wall_ms > 0 and optimized.metrics.e2e_wall_ms > 0:
            print(
                "端到端 Wall-clock 耗时: %.2f ms -> %.2f ms (%.2fx)"
                % (
                    baseline.metrics.e2e_wall_ms,
                    optimized.metrics.e2e_wall_ms,
                    baseline.metrics.e2e_wall_ms / optimized.metrics.e2e_wall_ms,
                )
            )
        if (
            isinstance(optimized, ScheduleResult)
            and optimized.speculative_metrics is not None
        ):
            spec = optimized.speculative_metrics
            print(
                "Speculative 接受率: %.2f%%, 平均接受长度: %.2f Token/轮"
                % (spec.acceptance_rate * 100.0, spec.mean_acceptance_length)
            )
    return 0


__all__ = [
    "add_run_args",
    "build_engine_config",
    "print_result",
    "register_parser",
    "resolve_budgets",
    "resolve_compare_feature",
    "run_config",
    "shrink_budgets",
    "uses_scheduler",
]
