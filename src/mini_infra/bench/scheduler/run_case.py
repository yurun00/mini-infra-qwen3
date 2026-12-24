"""单用例 Scheduler 基准测试执行内核（run_case）：一次调用只执行正好一个 Case。

提供 BenchmarkCase 的原子单次执行与多次评测汇总纯函数接口，供 CLI 或上层评测套件调用。
"""

import gc
from collections.abc import Callable, Sequence

import torch

from mini_infra.bench.cases import BenchmarkCase
from mini_infra.bench.scheduler.results import (
    SchedulerCaseResult,
)
from mini_infra.core import PagedCacheConfig
from mini_infra.core.request import Request
from mini_infra.engine import (
    ScheduleResult,
    create_engine_core,
    run_scheduler,
)
from mini_infra.model import ModelConfig, Qwen3Config, resolve_model_directory
from mini_infra.worker import WorkerResourcePool


def _resolve_vocab_size(model_config: ModelConfig, vocab_size: int | None) -> int:
    if vocab_size is not None:
        return vocab_size
    model_dir = resolve_model_directory(model_config.model, model_config.revision)
    return Qwen3Config.from_model_directory(model_dir).vocab_size


def run_dense_case_once(
    model_config: ModelConfig,
    device: torch.device,
    case: BenchmarkCase,
    requests: Sequence[Request] | None = None,
    *,
    vocab_size: int | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> ScheduleResult:
    """执行单一 legacy Dense BenchmarkCase 的单次调度运行（供 run_case / run_suite 内部
    复用）。"""
    reqs = (
        requests
        if requests is not None
        else case.profile.to_payload(_resolve_vocab_size(model_config, vocab_size))
    )
    res = run_scheduler(
        config=case.engine_config,
        model_config=model_config,
        device=device,
        requests=reqs,
        eos_token_id=-1,
        stop_on_eos=False,
        resource_pool=resource_pool,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_case(
    model_config: ModelConfig,
    device: torch.device,
    case: BenchmarkCase,
    warmup: int = 1,
    repeats: int = 3,
    on_step_progress: Callable[[str, int, int], None] | None = None,
    requests: Sequence[Request] | None = None,
    *,
    vocab_size: int | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> SchedulerCaseResult:
    """连续执行单个 Case（warmup + repeats），汇总并返回 SchedulerCaseResult。

    主干 Paged 用例经 ModelConfig 构造单个常驻 EngineCore 完成全部 warmup 与 repeats
    （KV 池与 CUDA Graph 仅初始化一次，每轮入口复位统计与 prefix cache）；legacy Dense
    用例保持逐轮执行。
    """
    reqs = (
        requests
        if requests is not None
        else case.profile.to_payload(_resolve_vocab_size(model_config, vocab_size))
    )
    runs: list[ScheduleResult] = []
    if isinstance(case.kv_cache_config, PagedCacheConfig):
        with create_engine_core(
            case.engine_config,
            model_config,
            device,
            reqs,
            resource_pool=resource_pool,
        ) as engine:
            for i in range(1, warmup + 1):
                if on_step_progress is not None:
                    on_step_progress("warmup", i, warmup)
                engine.run(
                    reqs,
                    eos_token_id=-1,
                    stop_on_eos=False,
                    should_reset_prefix_cache=True,
                )
            for i in range(1, repeats + 1):
                if on_step_progress is not None:
                    on_step_progress("measure", i, repeats)
                runs.append(
                    engine.run(
                        reqs,
                        eos_token_id=-1,
                        stop_on_eos=False,
                        should_reset_prefix_cache=True,
                    )
                )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        for i in range(1, warmup + 1):
            if on_step_progress is not None:
                on_step_progress("warmup", i, warmup)
            run_dense_case_once(
                model_config,
                device,
                case,
                requests=reqs,
                resource_pool=resource_pool,
            )
        for i in range(1, repeats + 1):
            if on_step_progress is not None:
                on_step_progress("measure", i, repeats)
            runs.append(
                run_dense_case_once(
                    model_config,
                    device,
                    case,
                    requests=reqs,
                    resource_pool=resource_pool,
                )
            )
    return SchedulerCaseResult.from_runs(
        case.key, runs, workload=case.profile, warmup=warmup
    )


__all__ = [
    "run_case",
    "run_dense_case_once",
]
