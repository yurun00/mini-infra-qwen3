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
    EngineCore,
    ScheduleResult,
    create_engine_core,
    create_engine_core_from_models,
    run_scheduler,
)
from mini_infra.model import ModelConfig
from mini_infra.worker import WorkerResourcePool


def create_resident_engine(
    case: BenchmarkCase,
    model: torch.nn.Module,
    device: torch.device,
    requests: Sequence[Request],
    *,
    model_config: ModelConfig | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> EngineCore:
    """按 BenchmarkCase 构造可常驻复用的 EngineCore。

    传入 model_config 时走纯配置路径并经可选 WorkerResourcePool 复用只读权重与 CUDA
    graph pool；未传 model_config 时退回内存模型桥接（供 CPU tiny_model 单元测试）。
    """
    if model_config is not None:
        return create_engine_core(
            case.engine_config,
            model_config,
            device,
            requests,
            resource_pool=resource_pool,
        )
    return create_engine_core_from_models(case.engine_config, model, requests)


def run_case_once(
    model: torch.nn.Module,
    device: torch.device,
    case: BenchmarkCase,
    requests: Sequence[Request] | None = None,
) -> ScheduleResult:
    """执行单一 BenchmarkCase 的单次调度运行（原子操作）。"""
    reqs = requests or case.profile.to_payload(model.config.vocab_size)
    res = run_scheduler(
        config=case.engine_config,
        model=model,
        requests=reqs,
        eos_token_id=-1,
        stop_on_eos=False,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_case(
    model: torch.nn.Module,
    device: torch.device,
    case: BenchmarkCase,
    warmup: int = 1,
    repeats: int = 3,
    on_step_progress: Callable[[str, int, int], None] | None = None,
    requests: Sequence[Request] | None = None,
    *,
    model_config: ModelConfig | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> SchedulerCaseResult:
    """连续执行单个 Case（warmup + repeats），汇总并返回 SchedulerCaseResult。

    Paged 用例复用单个常驻 EngineCore 完成全部 warmup 与 repeats（KV 池与 CUDA Graph
    仅初始化一次，每轮入口复位统计与 prefix cache）；legacy Dense 用例保持逐轮执行。
    """
    reqs = requests or case.profile.to_payload(model.config.vocab_size)
    runs: list[ScheduleResult] = []
    if isinstance(case.kv_cache_config, PagedCacheConfig):
        with create_resident_engine(
            case,
            model,
            device,
            reqs,
            model_config=model_config,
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
            run_case_once(model, device, case, requests=reqs)
        for i in range(1, repeats + 1):
            if on_step_progress is not None:
                on_step_progress("measure", i, repeats)
            runs.append(run_case_once(model, device, case, requests=reqs))
    return SchedulerCaseResult.from_runs(
        case.key, runs, workload=case.profile, warmup=warmup
    )


__all__ = [
    "create_resident_engine",
    "run_case",
    "run_case_once",
]
