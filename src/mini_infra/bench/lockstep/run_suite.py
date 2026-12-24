"""套件基准测试（run_suite）：执行整套 Batch BenchmarkSuite 的纯调度内核。

驱动 Suite 中的所有用例顺序执行，捕获 OOM 并收集结果。
"""

from collections.abc import Callable

import torch

from mini_infra.bench.cases import BenchmarkCase, ProfilingMode
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.lockstep.results import LockstepCaseResult
from mini_infra.bench.lockstep.run_case import run_case
from mini_infra.bench.suite import BenchmarkSuite
from mini_infra.model import ModelConfig
from mini_infra.profiling import ProfilerConfig
from mini_infra.worker import WorkerResourcePool


def run_suite(
    model_config: ModelConfig,
    device: torch.device,
    suite: BenchmarkSuite,
    warmup: int | None = None,
    repeats: int | None = None,
    cost: ModelCostProfile | None = None,
    peaks: HardwarePeakSpecs | None = None,
    profiling_mode: ProfilingMode | None = None,
    profiler_config: ProfilerConfig | None = None,
    on_case_progress: Callable[[int, int, BenchmarkCase], None] | None = None,
    on_case_result: Callable[[LockstepCaseResult], None] | None = None,
    *,
    vocab_size: int | None = None,
    resource_pool: WorkerResourcePool | None = None,
) -> list[LockstepCaseResult]:
    """按序执行 Suite 中的所有用例，返回评测结果列表。"""
    cases = suite.cases
    warmup_val = warmup if warmup is not None else suite.warmup
    repeats_val = repeats if repeats is not None else suite.repeats

    case_results: list[LockstepCaseResult] = []
    for case_number, case in enumerate(cases, 1):
        if on_case_progress is not None:
            on_case_progress(case_number, len(cases), case)

        try:
            case_result = run_case(
                model_config=model_config,
                device=device,
                case=case,
                warmup=warmup_val,
                repeats=repeats_val,
                cost=cost,
                peaks=peaks,
                profiling_mode=profiling_mode,
                profiler_config=profiler_config,
                vocab_size=vocab_size,
                resource_pool=resource_pool,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue

        case_results.append(case_result)
        if on_case_result is not None:
            on_case_result(case_result)

    return case_results


__all__ = [
    "run_suite",
]
