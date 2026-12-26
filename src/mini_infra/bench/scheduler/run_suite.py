"""套件基准测试（run_suite）：执行整套 Scheduler 评测套件的纯执行调度内核。

根据 BenchmarkSuite 与配置生成执行计划（支持按特征 interleave）：
- 同 interleave_group_idx 内的 Paged 用例各自维持常驻 EngineCore（经可选
  WorkerResourcePool 复用只读权重与 CUDA graph pool），交错 warmup / repeats 零 KV 池
  重建、零 CUDA Graph 重录；
- 跨 interleave_group_idx 切换及退出时确定性关闭上一组全部常驻 EngineCore 并回收私有
  KV 池与 CUDA Graph 显存；legacy Dense 用例复用同一只读模型权重经 run_dense_case_once
  执行。
"""

import gc
from collections.abc import Callable, Sequence

import torch

from mini_infra.bench.cases import CaseDimension, CaseKey
from mini_infra.bench.efficiency import HardwarePeakSpecs, ModelCostProfile
from mini_infra.bench.scheduler.plan import (
    PlannedRun,
    RunPhase,
    build_scheduler_run_plan,
)
from mini_infra.bench.scheduler.results import (
    SchedulerCaseResult,
)
from mini_infra.bench.scheduler.run_case import run_dense_case_once
from mini_infra.bench.suite import BenchmarkSuite
from mini_infra.config import PagedCacheConfig
from mini_infra.core import Request
from mini_infra.engine import (
    EngineCore,
    Qwen3Tokenizer,
    ScheduleResult,
    create_engine_core,
)
from mini_infra.model import ModelConfig


def _close_resident_engines(
    resident_engines: dict[CaseKey, EngineCore],
    device: torch.device,
) -> None:
    """确定性关闭当前交替分组的全部常驻 EngineCore 并释放其私有 KV 池与 CUDA Graph
    显存。"""
    if not resident_engines:
        return
    for engine in resident_engines.values():
        engine.close()
    resident_engines.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_suite(
    model_config: ModelConfig,
    device: torch.device,
    suite: BenchmarkSuite,
    warmup: int | None = None,
    repeats: int | None = None,
    interleave: Sequence[CaseDimension] | None = None,
    on_step_progress: Callable[[int, int, PlannedRun], None] | None = None,
    *,
    cost: ModelCostProfile | None = None,
    peaks: HardwarePeakSpecs | None = None,
    tokenizer: Qwen3Tokenizer | None = None,
) -> list[SchedulerCaseResult]:
    """运行一个 Scheduler 评测套件：根据计划驱动执行，返回有序的
    list[SchedulerCaseResult]。"""
    warmup_val = warmup if warmup is not None else suite.warmup
    repeats_val = repeats if repeats is not None else suite.repeats
    interleave_dims = tuple(interleave) if interleave is not None else suite.interleave

    cases = suite.cases

    # 局部材质化同一 workload 的 requests，保证 suite 内同 workload 严格使用同一份输入
    requests_by_workload: dict[str, tuple[Request, ...]] = {}
    for case in cases:
        if case.workload_id not in requests_by_workload:
            requests_by_workload[case.workload_id] = case.workload_profile.to_payload(
                model_config.vocab_size, tokenizer=tokenizer
            )

    # 生成执行计划
    plan = build_scheduler_run_plan(
        cases,
        warmup=warmup_val,
        repeats=repeats_val,
        interleave=interleave_dims,
    )

    # 驱动执行计划：同 interleave_group_idx 内复用各 Paged 用例的常驻 EngineCore，跨组
    # 及时释放显存
    runs_by_case_key: dict[CaseKey, list[ScheduleResult]] = {
        case.key: [] for case in cases
    }
    resident_engines: dict[CaseKey, EngineCore] = {}
    active_interleave_group_idx: int | None = None
    total_steps = len(plan)
    try:
        for step_number, planned_run in enumerate(plan, 1):
            # build_scheduler_run_plan 保证 interleave_group_idx 严格连续分段
            # （切组后不会回到上一组），因此组号变化时可安全关闭并回收上一组常驻引擎。
            if (
                active_interleave_group_idx is not None
                and planned_run.interleave_group_idx != active_interleave_group_idx
            ):
                _close_resident_engines(resident_engines, device)
            active_interleave_group_idx = planned_run.interleave_group_idx

            if on_step_progress is not None:
                on_step_progress(step_number, total_steps, planned_run)

            case = planned_run.case
            reqs = requests_by_workload[case.workload_id]
            if isinstance(case.kv_cache_config, PagedCacheConfig):
                if case.key not in resident_engines:
                    resident_engines[case.key] = create_engine_core(
                        case.engine_config,
                        model_config,
                        device,
                        reqs,
                    )
                res = resident_engines[case.key].run(
                    reqs,
                    eos_token_id=-1,
                    stop_on_eos=False,
                    should_reset_prefix_cache=True,
                )
            else:
                res = run_dense_case_once(
                    model_config,
                    device,
                    case,
                    requests=reqs,
                )

            if planned_run.phase == RunPhase.MEASURE:
                runs_by_case_key[case.key].append(res)
    finally:
        _close_resident_engines(resident_engines, device)

    results: list[SchedulerCaseResult] = []
    for case in cases:
        res = SchedulerCaseResult.from_runs(
            case.key,
            case.workload_profile,
            runs_by_case_key[case.key],
            warmup=warmup_val,
            cost=cost,
            peaks=peaks,
            slo=suite.slo,
        )
        results.append(res)
    return results


__all__ = [
    "run_suite",
]
