"""单用例 Scheduler 基准测试执行内核（run_case）：一次调用只执行正好一个 Case。

提供 BenchmarkCase 的原子单次执行与多次评测汇总纯函数接口，供 CLI 或上层评测套件调用。
"""

import gc
from collections.abc import Callable, Sequence

import torch

from mini_infra.bench.cases import BenchmarkCase
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.scheduler.results import (
    SchedulerCaseResult,
)
from mini_infra.bench.slo import SloTarget
from mini_infra.config import PagedCacheConfig
from mini_infra.core.request import Request
from mini_infra.engine import (
    Qwen3Tokenizer,
    ScheduleResult,
    create_engine_core,
    run_scheduler,
)
from mini_infra.model import ModelConfig


def run_dense_case_once(
    model_config: ModelConfig,
    device: torch.device,
    case: BenchmarkCase,
    requests: Sequence[Request] | None = None,
    *,
    tokenizer: Qwen3Tokenizer | None = None,
) -> ScheduleResult:
    """执行单一 legacy Dense BenchmarkCase 的单次调度运行（供 run_case / run_suite 内部
    复用）。"""
    reqs = (
        requests
        if requests is not None
        else case.workload_profile.to_payload(
            model_config.vocab_size, tokenizer=tokenizer
        )
    )
    res = run_scheduler(
        config=case.engine_config,
        model_config=model_config,
        device=device,
        requests=reqs,
        eos_token_id=-1,
        stop_on_eos=False,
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
    cost: ModelCostProfile | None = None,
    peaks: HardwarePeakSpecs | None = None,
    slo: SloTarget | None = None,
    tokenizer: Qwen3Tokenizer | None = None,
) -> SchedulerCaseResult:
    """连续执行单个 Case（warmup + repeats），汇总并返回 SchedulerCaseResult。

    主干 Paged 用例经 ModelConfig 构造单个常驻 EngineCore 完成全部 warmup 与 repeats
    （KV 池与 CUDA Graph 仅初始化一次，每轮入口复位统计与 prefix cache）；legacy Dense
    用例保持逐轮执行。
    """
    reqs = (
        requests
        if requests is not None
        else case.workload_profile.to_payload(
            model_config.vocab_size, tokenizer=tokenizer
        )
    )
    runs: list[ScheduleResult] = []
    if isinstance(case.kv_cache_config, PagedCacheConfig):
        with create_engine_core(
            case.engine_config,
            model_config,
            device,
            reqs,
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
                )
            )
    return SchedulerCaseResult.from_runs(
        case.key,
        case.workload_profile,
        runs,
        warmup=warmup,
        cost=cost,
        peaks=peaks,
        slo=slo,
    )


__all__ = [
    "run_case",
    "run_dense_case_once",
]
