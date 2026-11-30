"""调度执行后端薄路由入口（归属 ② engine 协调层）。

作为 engine 层内唯一允许按 EngineConfig 分派至 engine.legacy 的薄路由模块，
将 PagedCacheConfig 路由至主干 PagedScheduleBackend、将 DenseCacheConfig 路由至 legacy DenseScheduleBackend，
统一交由纯主干 run_schedule_loop 执行。
"""

from collections.abc import Sequence

import torch

from mini_infra.core import (
    BatchingMethod,
    NoCacheConfig,
    PagedCacheConfig,
    Request,
)
from mini_infra.engine.config import EngineConfig, validate_engine_config
from mini_infra.engine.legacy import DenseScheduleBackend
from mini_infra.engine.paged_schedule_backend import PagedScheduleBackend
from mini_infra.engine.results import ScheduleResult
from mini_infra.engine.schedule_backend import ScheduleBackend
from mini_infra.engine.scheduler_loop import run_schedule_loop

__all__ = ["run_scheduler"]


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
) -> ScheduleResult:
    """校验批处理策略并按 EngineConfig 分派后端执行统一的队列调度循环。"""
    if not requests:
        raise ValueError("requests 不能为空")
    raw_mrr = config.scheduler_config.max_running_requests
    max_running_requests = raw_mrr if raw_mrr is not None else len(requests)

    batching_method = config.batching_method
    kv_cache_config = config.kv_cache_config
    if isinstance(kv_cache_config, NoCacheConfig):
        raise ValueError(
            "scheduler 不支持无 KV Cache，请改用 DenseCacheConfig 或 PagedCacheConfig"
        )
    # 按实际生效的并发上限校验配置：max_running_requests=None 时已推导为请求总数
    validate_engine_config(config.with_max_running_requests(max_running_requests))

    backend: ScheduleBackend
    if isinstance(kv_cache_config, PagedCacheConfig):
        if batching_method not in (
            BatchingMethod.CONTINUOUS,
            BatchingMethod.FIXED,
        ):
            raise ValueError(
                f"Paged KV Cache 仅支持 {BatchingMethod.CONTINUOUS.value} 或 {BatchingMethod.FIXED.value}，"
                f"实际为 {batching_method.value}"
            )
        backend = PagedScheduleBackend(
            model=model,
            requests=requests,
            max_running_requests=max_running_requests,
            paged_cache_config=kv_cache_config,
            batching_method=batching_method,
            pad_token_id=pad_token_id,
            attention_backend=config.attention_backend,
        )
        effective_max_running_requests = max_running_requests
    else:
        effective_max_running_requests = (
            1
            if (batching_method is BatchingMethod.NONE and max_running_requests >= 1)
            else max_running_requests
        )
        backend = DenseScheduleBackend(
            model=model,
            max_running_requests=effective_max_running_requests,
            batching_method=batching_method,
            pad_token_id=pad_token_id,
            attention_backend=config.attention_backend,
        )

    return run_schedule_loop(
        backend=backend,
        requests=requests,
        max_running_requests=effective_max_running_requests,
        scheduler_config=config.scheduler_config,
        eos_token_id=eos_token_id,
        stop_on_eos=stop_on_eos,
        should_capture_first_token_logits=should_capture_first_token_logits,
    )
