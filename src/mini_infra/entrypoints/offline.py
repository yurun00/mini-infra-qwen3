"""文本生成用户级入口（Generation Entrypoint）。

仅负责：
- 解析与校验用户级配置（EngineConfig / GenerationOptions）与多样化 Prompt 输入；
- 按 EngineConfig 分发到底层引擎执行（run_lockstep / run_scheduler）；
- 包装 Profiler 上下文并组装返回 GenerationResult。
"""

from collections.abc import Sequence

import torch

from mini_infra.core import PagedCacheConfig, make_requests
from mini_infra.device import resolve_device
from mini_infra.engine.config import (
    BatchingMethod,
    EngineConfig,
    validate_engine_config,
)
from mini_infra.engine.dispatch import run_scheduler
from mini_infra.engine.legacy import (
    LockstepResult,
    merge_serial_generation_results,
    run_lockstep,
)
from mini_infra.engine.preprocessing import (
    normalize_budgets,
    normalize_token_sequences,
)
from mini_infra.engine.results import (
    GenerationResult,
    ScheduleResult,
)
from mini_infra.entrypoints.types import GenerationOptions, PromptInput
from mini_infra.model import ModelConfig
from mini_infra.worker import WorkerResourcePool


@torch.inference_mode()
def generate(
    config: EngineConfig,
    model_config: ModelConfig,
    device: torch.device | str,
    prompts: PromptInput | Sequence[PromptInput],
    max_new_tokens: int | Sequence[int],
    options: GenerationOptions | None = None,
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> GenerationResult:
    """统一生成入口；config 为 EngineConfig，model_config 为纯描述模型加载配置。

    请求级可选控制项（eos_token_id、stop_on_eos、logits_capture、profiler_config、
    tokenizer 等）通过 options（GenerationOptions）传入；跨调用权重共享池通过
    resource_pool 独立传入。
    """
    opts = options or GenerationOptions()
    validate_engine_config(config)

    # 1. 规约输入 Prompt 与输出预算
    token_sequences, has_uniform_prompt_len = normalize_token_sequences(
        prompts, tokenizer=opts.tokenizer
    )
    budgets = normalize_budgets(max_new_tokens, len(token_sequences))

    # 2. 调度路径分发（Continuous Batching 或启用了 Paged KV Cache 的 Fixed Batching）
    if config.batching_method == BatchingMethod.CONTINUOUS or isinstance(
        config.kv_cache_config, PagedCacheConfig
    ):
        return _dispatch_continuous(
            config,
            model_config,
            device,
            token_sequences,
            budgets,
            opts,
            resource_pool=resource_pool,
        )

    # 3/4. Legacy 串行 baseline / 齐步（Lockstep）执行
    resolved_device = resolve_device(device)
    if resource_pool is not None:
        model = resource_pool.acquire_model(model_config, resolved_device)
        return _run_lockstep_or_serial(
            config,
            model,
            token_sequences,
            has_uniform_prompt_len,
            budgets,
            opts,
        )
    with WorkerResourcePool() as owned_pool:
        model = owned_pool.acquire_model(model_config, resolved_device)
        return _run_lockstep_or_serial(
            config,
            model,
            token_sequences,
            has_uniform_prompt_len,
            budgets,
            opts,
        )


def _run_lockstep_or_serial(
    config: EngineConfig,
    model: torch.nn.Module,
    token_sequences: Sequence[Sequence[int]],
    has_uniform_prompt_len: bool,
    budgets: Sequence[int],
    opts: GenerationOptions,
) -> LockstepResult:
    """按 batching_method 选择串行 baseline 或齐步（Lockstep）执行。"""
    if config.batching_method == BatchingMethod.NONE and len(token_sequences) > 1:
        return _dispatch_serial_baseline(
            config,
            model,
            token_sequences,
            budgets,
            opts,
        )
    return _dispatch_lockstep(
        config,
        model,
        token_sequences,
        has_uniform_prompt_len,
        budgets,
        opts,
    )


def _dispatch_lockstep(
    config: EngineConfig,
    model: torch.nn.Module,
    token_sequences: Sequence[Sequence[int]],
    has_uniform_prompt_len: bool,
    budgets: Sequence[int],
    opts: GenerationOptions,
) -> LockstepResult:
    """以齐步（Lockstep）循环执行（支持有/无 KV Cache、Profile、Logits 捕获等）。"""
    return run_lockstep(
        config=config,
        model=model,
        token_sequences=token_sequences,
        has_uniform_prompt_len=has_uniform_prompt_len,
        budgets=budgets,
        pad_token_id=opts.pad_token_id,
        eos_token_id=opts.eos_token_id,
        stop_on_eos=opts.stop_on_eos,
        logits_capture=opts.logits_capture,
        profiler_config=opts.profiler_config,
    )


def _dispatch_serial_baseline(
    config: EngineConfig,
    model: torch.nn.Module,
    token_sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    opts: GenerationOptions,
) -> LockstepResult:
    """按顺序逐个执行请求（串行 baseline 模式）。"""
    results = [
        _dispatch_lockstep(
            config,
            model,
            (seq,),
            has_uniform_prompt_len=True,
            budgets=(budget,),
            opts=opts,
        )
        for seq, budget in zip(token_sequences, budgets)
    ]
    return merge_serial_generation_results(results)


def _dispatch_continuous(
    config: EngineConfig,
    model_config: ModelConfig,
    device: torch.device | str,
    token_sequences: Sequence[Sequence[int]],
    budgets: Sequence[int],
    opts: GenerationOptions,
    *,
    resource_pool: WorkerResourcePool | None = None,
) -> ScheduleResult:
    """以 Continuous Batching 执行（支持自定义并发上限），直接返回 ScheduleResult。"""
    if opts.logits_capture == "all-steps":
        raise ValueError('continuous-batching 暂不支持 logits_capture="all-steps"')
    requests = make_requests(token_sequences, budgets)
    return run_scheduler(
        config,
        model_config,
        device,
        requests,
        opts.eos_token_id,
        pad_token_id=opts.pad_token_id,
        stop_on_eos=opts.stop_on_eos,
        should_capture_first_token_logits=(opts.logits_capture == "first-token"),
        profiler_config=opts.profiler_config,
        resource_pool=resource_pool,
    )


__all__ = [
    "GenerationOptions",
    "PromptInput",
    "generate",
]
