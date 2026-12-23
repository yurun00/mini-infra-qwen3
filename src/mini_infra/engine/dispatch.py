"""调度执行引擎薄路由入口（归属 ② engine 协调层）。

作为 engine 层内唯一允许按 EngineConfig 分派至 engine.legacy 的薄路由模块：
将 PagedCacheConfig 路由至现代主干 EngineCore，将 DenseCacheConfig 路由至 legacy
run_dense_scheduler。
"""

from collections.abc import Callable, Sequence
from functools import partial

import torch

from mini_infra.core import (
    BaseIterationScheduler,
    BatchingMethod,
    KVCacheManager,
    NoCacheConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    Request,
    infer_num_blocks_in_pool,
    num_blocks_for_tokens,
)
from mini_infra.core.legacy import PhaseExclusiveIterationScheduler
from mini_infra.engine.config import EngineConfig, validate_engine_config
from mini_infra.engine.engine_core import EngineCore
from mini_infra.engine.legacy import run_dense_scheduler
from mini_infra.engine.results import ScheduleResult
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import ProfilerConfig
from mini_infra.worker import WorkerResourcePool

__all__ = [
    "create_paged_engine_core",
    "create_paged_engine_core_from_models",
    "run_scheduler",
]


def _resolve_paged_engine_layout(
    config: EngineConfig,
    requests: Sequence[Request],
) -> tuple[
    int,
    int,
    int,
    PagedCacheConfig,
    Callable[[KVCacheManager], BaseIterationScheduler] | None,
]:
    """校验 Paged EngineConfig 并按工作负载推导容量与可选 legacy 调度器工厂。"""
    if not requests:
        raise ValueError("requests 不能为空")
    kv_cache_config = config.kv_cache_config
    if not isinstance(kv_cache_config, PagedCacheConfig):
        raise ValueError(
            f"create_paged_engine_core 仅支持 paged-kv-cache，实际为 {kv_cache_config.kind}"
        )
    raw_mrr = config.scheduler_config.max_running_requests
    max_running_requests = raw_mrr if raw_mrr is not None else len(requests)
    batching_method = config.batching_method
    validate_engine_config(config.with_max_running_requests(max_running_requests))
    if batching_method not in (
        BatchingMethod.CONTINUOUS,
        BatchingMethod.FIXED,
    ):
        raise ValueError(
            f"Paged KV Cache 仅支持 {BatchingMethod.CONTINUOUS.value} 或 {BatchingMethod.FIXED.value}，"
            f"实际为 {batching_method.value}"
        )
    block_size = kv_cache_config.block_size
    num_blocks = kv_cache_config.num_blocks or infer_num_blocks_in_pool(
        requests, max_running_requests, block_size
    )
    largest_request_blocks = max(
        num_blocks_for_tokens(req.prompt_len + req.max_new_tokens - 1, block_size)
        for req in requests
    )
    if largest_request_blocks > num_blocks - 1:
        raise ValueError(
            f"num_blocks={num_blocks} 无法容纳单个请求所需的 {largest_request_blocks} "
            "个物理块（另需 1 个 null block）"
        )
    scheduler_factory: Callable[[KVCacheManager], BaseIterationScheduler] | None = (
        None
        if isinstance(config.scheduler_config.batching_policy, RaggedBatchConfig)
        else partial(
            PhaseExclusiveIterationScheduler,
            config.scheduler_config.with_max_running_requests(max_running_requests),
            batching_method,
        )
    )
    return (
        max_running_requests,
        num_blocks,
        largest_request_blocks,
        kv_cache_config,
        scheduler_factory,
    )


def create_paged_engine_core(
    config: EngineConfig,
    model_config: ModelConfig,
    device: torch.device | str,
    requests: Sequence[Request],
    *,
    pad_token_id: int = 0,
    profiler_config: ProfilerConfig | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> EngineCore:
    """按纯配置与工作负载构造可常驻复用的 EngineCore（由 Worker 负责加载 Target/Draft
    权重，可选经 WorkerResourcePool 跨常驻实例共享显存大头）。"""
    (
        max_running_requests,
        num_blocks,
        largest_request_blocks,
        kv_cache_config,
        scheduler_factory,
    ) = _resolve_paged_engine_layout(config, requests)
    return EngineCore(
        model_config=model_config,
        device=device,
        num_blocks=num_blocks,
        max_blocks_per_req=largest_request_blocks,
        max_running_requests=max_running_requests,
        paged_cache_config=kv_cache_config,
        scheduler_config=config.scheduler_config,
        batching_method=config.batching_method,
        pad_token_id=pad_token_id,
        attention_backend=config.attention_backend,
        cudagraph_mode=config.cudagraph_mode,
        scheduler_factory=scheduler_factory,
        profiler_config=profiler_config,
        speculative_config=config.speculative_config,
        resource_pool=resource_pool,
    )


def create_paged_engine_core_from_models(
    config: EngineConfig,
    model: torch.nn.Module,
    requests: Sequence[Request],
    *,
    pad_token_id: int = 0,
    profiler_config: ProfilerConfig | None = None,
    draft_model: torch.nn.Module | None = None,
) -> EngineCore:
    """Test-only / legacy-bridge：绑定内存中已加载模型，按工作负载构造可常驻复用的
    EngineCore。"""
    if not requests:
        raise ValueError("requests 不能为空")
    if (config.speculative_config is None) != (draft_model is None):
        raise ValueError(
            "config.speculative_config 与 draft_model 必须同时提供或同时省略"
        )
    (
        max_running_requests,
        num_blocks,
        largest_request_blocks,
        kv_cache_config,
        scheduler_factory,
    ) = _resolve_paged_engine_layout(config, requests)
    return EngineCore.from_models(
        model=model,
        num_blocks=num_blocks,
        max_blocks_per_req=largest_request_blocks,
        max_running_requests=max_running_requests,
        paged_cache_config=kv_cache_config,
        scheduler_config=config.scheduler_config,
        batching_method=config.batching_method,
        pad_token_id=pad_token_id,
        attention_backend=config.attention_backend,
        cudagraph_mode=config.cudagraph_mode,
        scheduler_factory=scheduler_factory,
        profiler_config=profiler_config,
        draft_model=draft_model,
        speculative_config=config.speculative_config,
    )


@torch.inference_mode()
def run_scheduler(
    config: EngineConfig,
    model: torch.nn.Module,
    requests: Sequence[Request],
    eos_token_id: int | None = None,
    *,
    pad_token_id: int = 0,
    stop_on_eos: bool = True,
    should_capture_first_token_logits: bool = False,
    profiler_config: ProfilerConfig | None = None,
    draft_model: torch.nn.Module | None = None,
) -> ScheduleResult:
    """校验批处理策略并按 EngineConfig 分派至主干 EngineCore 或 legacy Dense 调度循环。"""
    if not requests:
        raise ValueError("requests 不能为空")
    if (config.speculative_config is None) != (draft_model is None):
        raise ValueError(
            "config.speculative_config 与 draft_model 必须同时提供或同时省略"
        )
    kv_cache_config = config.kv_cache_config
    if isinstance(kv_cache_config, NoCacheConfig):
        raise ValueError(
            "scheduler 不支持无 KV Cache，请改用 DenseCacheConfig 或 PagedCacheConfig"
        )
    if isinstance(kv_cache_config, PagedCacheConfig):
        with create_paged_engine_core_from_models(
            config,
            model,
            requests,
            pad_token_id=pad_token_id,
            profiler_config=profiler_config,
            draft_model=draft_model,
        ) as engine:
            return engine.run(
                requests,
                eos_token_id=eos_token_id,
                stop_on_eos=stop_on_eos,
                should_capture_first_token_logits=should_capture_first_token_logits,
            )

    raw_mrr = config.scheduler_config.max_running_requests
    max_running_requests = raw_mrr if raw_mrr is not None else len(requests)
    batching_method = config.batching_method
    # 按实际生效的并发上限校验配置：max_running_requests=None 时已推导为请求总数
    validate_engine_config(config.with_max_running_requests(max_running_requests))

    effective_max_running_requests = (
        1
        if (batching_method is BatchingMethod.NONE and max_running_requests >= 1)
        else max_running_requests
    )
    return run_dense_scheduler(
        model=model,
        requests=requests,
        max_running_requests=effective_max_running_requests,
        scheduler_config=config.scheduler_config,
        batching_method=batching_method,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        attention_backend=config.attention_backend,
        stop_on_eos=stop_on_eos,
        should_capture_first_token_logits=should_capture_first_token_logits,
        profiler_config=profiler_config,
    )
