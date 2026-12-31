"""CLI 子命令：mini-infra run

手写模型单请求/批处理推理与特性对照。
"""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from mini_infra.config import (
    ATTENTION_BACKEND_KINDS,
    BATCHING_POLICY_KINDS,
    KV_CACHE_KINDS,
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
from mini_infra.core import make_requests
from mini_infra.device import synchronize
from mini_infra.engine import (
    EngineCore,
    GenerationResult,
    Qwen3Tokenizer,
    ScheduleResult,
    compute_host_submit_reduction,
    create_engine_core,
    estimate_capture_break_even_decode_steps,
    run_scheduler,
)
from mini_infra.engine.legacy import LockstepResult
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    ModelConfig,
)
from mini_infra.profiling import ProfilerConfig
from mini_infra.worker import open_resource_pool

_DTYPE_CHOICES: tuple[str, ...] = ("float32", "float16", "bfloat16")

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
    "--kv-offload-cpu-blocks": {
        "type": int,
        "default": None,
        "help": "L2 Host CPU KV Cache Offloading 的 cpu offload pool 容量（>= 1）；"
        "非空时仅支持开启 prefix caching 的 paged-kv-cache + continuous-batching + "
        "ragged-batch，暂不支持与 speculative decoding 同时启用（默认: %(default)s，关闭）",
    },
    "--kv-offload-sync-load-max-blocks": {
        "type": int,
        "default": 0,
        "help": "KV Cache Offloading 走 sync_load 快路径的最大命中块数阈值（>= 0，"
        "需配合 --kv-offload-cpu-blocks 使用；默认: %(default)s）",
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
        choices=_DTYPE_CHOICES,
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
    speculative_config: SpeculativeConfig | None = None
    if args.num_speculative_tokens is not None:
        if args.draft_model is None:
            raise ValueError("启用 --num-speculative-tokens 时必须同时指定 --draft-model")
        speculative_config = SpeculativeConfig(
            args.num_speculative_tokens,
            model=args.draft_model,
            revision=args.draft_revision,
        )
    kv_offloading_config: KVOffloadingConfig | None = None
    if args.kv_offload_cpu_blocks is not None:
        kv_offloading_config = KVOffloadingConfig(
            num_cpu_blocks=args.kv_offload_cpu_blocks,
            sync_load_max_blocks=args.kv_offload_sync_load_max_blocks,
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
        kv_offloading_config=kv_offloading_config,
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
    model_config: ModelConfig,
    device: torch.device | str,
    input_ids,
    sequences: Sequence[Sequence[int]],
    budgets: int | list[int],
    options: GenerationOptions,
    via_scheduler: bool,
) -> GenerationResult:
    """执行单个 EngineConfig：via_scheduler 为 True 时统一由 run_scheduler 产出；否则沿用
    generate。"""
    if via_scheduler:
        requests = make_requests(sequences, budgets)
        return run_scheduler(
            config,
            model_config,
            device,
            requests,
            options.eos_token_id,
            pad_token_id=options.pad_token_id,
            stop_on_eos=options.stop_on_eos,
            logits_capture=options.logits_capture,
            profiler_config=options.profiler_config,
        )
    return generate(
        config,
        model_config,
        device,
        input_ids,
        budgets,
        options=options,
    )


def _print_schedule_metrics(result: ScheduleResult) -> None:
    sm = result.schedule_metrics
    print("Makespan: %.2f ms" % sm.makespan_ms)
    print("排队延迟 p50/p95: %.2f / %.2f ms" % (sm.queue_ms_p50, sm.queue_ms_p95))
    if result.offloading_metrics is not None or sm.initial_remote_kv_wait_ms_p95 > 0.0:
        print(
            "远程 KV 等待 p50/p95: %.2f / %.2f ms"
            % (sm.initial_remote_kv_wait_ms_p50, sm.initial_remote_kv_wait_ms_p95)
        )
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


def _print_offloading_metrics(result: ScheduleResult) -> None:
    om = result.offloading_metrics
    if om is None:
        return
    mib = 1024**2
    print(
        "KV Offloading cpu offload pool: 峰值使用块=%d/%d (%.2f MiB, pinned=%s, "
        "backend=%s)"
        % (
            om.peak_used_cpu_blocks,
            om.num_cpu_blocks,
            om.cpu_pool_bytes / mib,
            om.is_cpu_pinned,
            om.transfer_backend,
        )
    )
    total_prompt_tokens = sum(seq.prompt_len for seq in result.sequences)
    print(
        "KV Offloading L2 命中: 命中 Token %d / 总 Prompt Token %d（命中率 %.2f%%），"
        "stored=%d 块 (%.2f MiB)，loaded=%d 块 (%.2f MiB)"
        % (
            om.initial_offload_hit_tokens,
            total_prompt_tokens,
            om.offload_hit_rate * 100.0,
            om.num_stored_blocks,
            om.store_bytes / mib,
            om.num_loaded_blocks,
            om.load_bytes / mib,
        )
    )
    print(
        "KV Offloading 作业与重叠: sync_load=%d, async_load=%d, async_store=%d, "
        "重叠步数=%d, LRU 淘汰=%d 块, 背压跳过=%d 块"
        % (
            om.num_sync_load_jobs,
            om.num_async_load_jobs,
            om.num_async_store_jobs,
            om.num_overlapped_steps,
            om.num_evicted_cpu_blocks,
            om.num_skipped_store_blocks,
        )
    )
    print(
        "KV Offloading 传输性能: store=%.2f ms (submit=%.3f ms, %.2f GB/s), "
        "load=%.2f ms (submit=%.3f ms, %.2f GB/s)"
        % (
            om.store_transfer_ms,
            om.store_submit_ms,
            om.store_gb_per_s,
            om.load_transfer_ms,
            om.load_submit_ms,
            om.load_gb_per_s,
        )
    )
    print(
        "KV Offloading 等待与隐藏: 前台等待=%.2f ms, "
        "非暴露传输=%.2f ms (隐藏占比 %.1f%%)"
        % (
            om.transfer_wait_ms,
            om.non_exposed_transfer_ms,
            om.hidden_transfer_ratio * 100.0,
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
                % (seq.request_idx, seq.initial_prefix_cache_hit_tokens, seq.prompt_len)
            )
            if config.kv_offloading_config is not None:
                print(
                    "请求 %d L2 offload 命中 Token 数: %d / %d"
                    % (
                        seq.request_idx,
                        seq.initial_external_cache_hit_tokens,
                        seq.prompt_len,
                    )
                )
    if isinstance(result, ScheduleResult):
        num_prompt_tokens = sum(seq.prompt_len for seq in result.sequences)
        num_computed_prompt_tokens = num_prompt_tokens - sum(
            seq.initial_prefix_cache_hit_tokens + seq.initial_external_cache_hit_tokens
            for seq in result.sequences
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
        _print_offloading_metrics(result)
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
                    pc.initial_prefix_cache_hit_tokens,
                    pc.prefix_cache_queried_tokens,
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


def _build_profiler_config(
    args: argparse.Namespace, cfg: EngineConfig
) -> tuple[ProfilerConfig | None, Path | None]:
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
            ProfilerConfig(report_top_kernels=args.top_kernels) if args.profile else None
        )
    )
    return profiler_config, tb_dir


def _handle_run(args: argparse.Namespace) -> int:
    """执行 run 命令（单配置与 --compare-feature 统一经 WorkerResourcePool 复用资源）。"""
    if args.warmup < 0:
        raise ValueError("--warmup 不能小于 0")
    # 先合成并校验配置再加载模型：非法参数组合在加载权重前即报错
    compare_feature_name = None
    if args.compare_feature:
        configs, compare_feature_name = resolve_compare_feature(args)
    else:
        configs = (build_engine_config(args),)
    speculative_configs = [
        cfg.speculative_config for cfg in configs if cfg.speculative_config is not None
    ]
    if not speculative_configs and (
        args.draft_model is not None or args.draft_revision is not None
    ):
        raise ValueError(
            "指定 --draft-model / --draft-revision 时必须启用 --num-speculative-tokens"
            "（或通过 --compare-feature num-speculative-tokens 对比）"
        )
    offloading_configs = [
        cfg.kv_offloading_config
        for cfg in configs
        if cfg.kv_offloading_config is not None
    ]
    if not offloading_configs and args.kv_offload_sync_load_max_blocks != 0:
        raise ValueError(
            "指定非零 --kv-offload-sync-load-max-blocks 时必须启用 --kv-offload-cpu-blocks"
            "（或通过 --compare-feature kv-offload-cpu-blocks 对比）"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("本实验需要可用的 NVIDIA GPU")

    device = torch.device("cuda")
    model_config = ModelConfig.from_pretrained(
        args.model, revision=args.revision, dtype=args.dtype
    )
    assert model_config.resolved_dir is not None
    tokenizer = Qwen3Tokenizer(model_config.resolved_dir)

    prompts = args.prompts
    sequences = [tokenizer.encode_chat_prompt(prompt) for prompt in prompts]
    budgets = resolve_budgets(args.max_new_tokens, len(sequences))
    via_scheduler = uses_scheduler(configs)
    if args.max_running_requests is not None and not via_scheduler:
        print(
            "[warn] --max-running-requests 仅对调度路径（含 continuous-batching）生效，当前对比未启用，将被忽略。"
        )

    requests = make_requests(sequences, budgets)
    warmup_budgets = shrink_budgets(budgets, 2)
    warmup_requests = make_requests(sequences, warmup_budgets)
    profiler_info_by_cfg = {cfg: _build_profiler_config(args, cfg) for cfg in configs}

    results: dict[EngineConfig, GenerationResult] = {}
    # 上下文管理目的与流程：
    # 1. 外层 open_resource_pool() 创建并绑定共享 WorkerResourcePool，供单配置与
    #    --compare-feature 多配置零拷贝复用只读权重与单一 CUDA graph pool；
    # 2. 内层 ExitStack 托管循环中动态构造的 0~N 个常驻 Paged EngineCore（静态 with
    #    无法表达变长数量，且任意第 k 个构造失败时自动按 LIFO 逆序关闭前 k-1 个）；
    # 3. 正常或异常退出时先释放全部 paged_engines 的私有 physical block pool，最后解除
    #    ContextVar 绑定并 close() 共享池。
    with open_resource_pool(), ExitStack() as stack:
        paged_engines: dict[EngineConfig, EngineCore] = {}
        for cfg in configs:
            if isinstance(cfg.kv_cache_config, PagedCacheConfig):
                profiler_config, _ = profiler_info_by_cfg[cfg]
                paged_engines[cfg] = stack.enter_context(
                    create_engine_core(
                        cfg,
                        model_config,
                        device,
                        requests,
                        profiler_config=profiler_config,
                    )
                )

        # 存在至少一个非 Paged 配置（DenseCacheConfig / NoCacheConfig）时准备输入：
        # run_config() 自动复用当前作用域内的 WorkerResourcePool，避免重复读盘。
        input_ids: Any = None
        if len(paged_engines) < len(configs):
            input_ids = (
                torch.tensor(sequences, dtype=torch.long, device=device)
                if len(sequences) == 1
                else sequences
            )

        for cfg in configs:
            engine = paged_engines.get(cfg)
            if engine is not None:
                for _ in range(args.warmup):
                    engine.run(
                        warmup_requests,
                        eos_token_id=tokenizer.eos_token_id,
                        stop_on_eos=args.stop_on_eos,
                        should_reset_prefix_cache=True,
                        should_profile=False,
                    )
            else:
                warmup_opts = GenerationOptions(
                    eos_token_id=tokenizer.eos_token_id,
                    stop_on_eos=args.stop_on_eos,
                )
                for _ in range(args.warmup):
                    run_config(
                        cfg,
                        model_config,
                        device,
                        input_ids,
                        sequences,
                        warmup_budgets,
                        warmup_opts,
                        via_scheduler,
                    )
            synchronize(device)

        _print_prompt_summary(sequences)
        if args.tensorboard_dir is not None and not args.profile:
            print(
                "[warn] 指定了 --tensorboard-dir 但未开启 --profile，将不会采集并导出 TensorBoard 日志。"
            )

        for cfg in configs:
            profiler_config, tb_dir = profiler_info_by_cfg[cfg]
            engine = paged_engines.get(cfg)
            if engine is not None:
                results[cfg] = engine.run(
                    requests,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_on_eos=args.stop_on_eos,
                    should_reset_prefix_cache=True,
                    should_profile=True,
                )
            else:
                run_opts = GenerationOptions(
                    eos_token_id=tokenizer.eos_token_id,
                    stop_on_eos=args.stop_on_eos,
                    profiler_config=profiler_config,
                )
                results[cfg] = run_config(
                    cfg,
                    model_config,
                    device,
                    input_ids,
                    sequences,
                    budgets,
                    run_opts,
                    via_scheduler,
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
        if (
            isinstance(optimized, ScheduleResult)
            and optimized.offloading_metrics is not None
        ):
            om = optimized.offloading_metrics
            print(
                "KV Offloading L2 命中率: %.2f%%, loaded=%d 块, stored=%d 块, 重叠步数=%d"
                % (
                    om.offload_hit_rate * 100.0,
                    om.num_loaded_blocks,
                    om.num_stored_blocks,
                    om.num_overlapped_steps,
                )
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
