"""核心批处理调度循环（Core Scheduler Loop）。

只承载后端无关的三级队列迭代主循环（run_schedule_loop）：接收已实例化的 ScheduleBackend，
驱动「外部到达 → IterationScheduler 决策 → 后端前向执行 → 状态与缓存回收」闭环，对 legacy 后端零依赖。
按 EngineConfig 分派具体后端的薄路由入口见 engine/dispatch.py（run_scheduler）。
"""

import time
from collections.abc import Sequence

import torch

from mini_infra.core import (
    IterationScheduler,
    Request,
    SchedulePhase,
    SchedulerConfig,
    prepare_schedule,
)
from mini_infra.device import peak_memory_mb, synchronize
from mini_infra.engine.metrics import ScheduleEvent, summarize_schedule
from mini_infra.engine.results import ScheduleResult
from mini_infra.engine.schedule_backend import ScheduleBackend

__all__ = ["run_schedule_loop"]


@torch.inference_mode()
def run_schedule_loop(
    backend: ScheduleBackend,
    requests: Sequence[Request],
    max_running_requests: int,
    scheduler_config: SchedulerConfig,
    eos_token_id: int | None,
    stop_on_eos: bool = True,
    should_capture_first_token_logits: bool = False,
) -> ScheduleResult:
    """采用三级队列（ArrivalQueue -> IterationScheduler[WaitingQueue -> RunningQueue]）驱动统一的调度主循环。"""
    device = backend.device
    states, arrival_queue, clock_ms = prepare_schedule(requests, max_running_requests)
    scheduler = IterationScheduler(
        scheduler_config.with_max_running_requests(max_running_requests),
        backend.batching_method,
        backend.kv_cache_manager,
    )
    events: list[ScheduleEvent] = []
    first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
        {} if should_capture_first_token_logits else None
    )
    wall_start = time.perf_counter()
    pending_scheduler_ms = 0.0

    while arrival_queue or scheduler.has_unfinished_requests:
        # 1. 外部到达：把当前时刻已到达的请求从 arrival_queue 移入 scheduler 等待队列
        sched_start = time.perf_counter()
        scheduler.add_requests(arrival_queue.pop_arrived(clock_ms))

        # 2. 迭代调度决策与资源分配：batching / batch slot / 逻辑 KV 块 / 策略约束全部由 IterationScheduler 统一完成
        output = scheduler.schedule(clock_ms)
        if output is None:
            # 既无运行中请求、也无等待中请求：时钟直接跳到下一个到达时间（逻辑时间线，不真实 sleep）
            clock_ms = arrival_queue.next_arrival_ms()
            pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0
            continue
        pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0

        # 3. 后端执行本步前向（Prefill 或 Decode）
        num_active_requests = len(scheduler.running_queue)
        if output.phase is SchedulePhase.PREFILL:
            step_output = backend.execute_prefill(
                output.prefill_chunks,
                should_capture_first_token_logits=should_capture_first_token_logits,
            )
            admitted_request_ids = tuple(
                c.state.request.request_idx for c in output.prefill_chunks if c.is_first
            )
            if first_token_logits_by_request_idx is not None:
                assert step_output.first_token_logits is not None
                completed_prefill_ids = (
                    c.state.request.request_idx
                    for c in output.prefill_chunks
                    if c.is_last
                )
                for request_idx, req_logits in zip(
                    completed_prefill_ids, step_output.first_token_logits
                ):
                    first_token_logits_by_request_idx[request_idx] = req_logits
        else:
            step_output = backend.execute_decode(output.scheduled_requests)
            admitted_request_ids = ()

        # 4. 推进逻辑时钟并写回本步产出（Token 追加、EOS/预算判定、逻辑块与 batch slot 释放）
        step_ms = step_output.model_ms + step_output.cache_ms
        clock_ms += step_ms
        update_start = time.perf_counter()
        finished = scheduler.update_from_output(
            output, step_output.next_tokens, clock_ms, eos_token_id, stop_on_eos
        )
        scheduler_ms = (
            pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
        )
        pending_scheduler_ms = 0.0
        backend.retire(finished, is_idle=not scheduler.running_queue)

        events.append(
            ScheduleEvent(
                phase=output.phase,
                admitted_request_ids=admitted_request_ids,
                finished_request_ids=tuple(s.request.request_idx for s in finished),
                physical_batch_size=step_output.physical_batch_size,
                num_active_requests=num_active_requests,
                num_generated_tokens=len(step_output.next_tokens),
                num_scheduled_tokens=output.num_scheduled_tokens,
                step_ms=step_ms,
                model_ms=step_output.model_ms,
                cache_management_ms=step_output.cache_ms,
                scheduler_ms=scheduler_ms,
                live_kv_cache_bytes=step_output.live_kv_cache_bytes,
                kv_cache_pool_bytes=step_output.kv_cache_pool_bytes,
                cache_realign_moved_bytes=step_output.cache_realign_moved_bytes,
                accessed_kv_cache_tokens=step_output.accessed_kv_cache_tokens,
                is_oversize_prefill=output.is_oversize_prefill,
            )
        )

    synchronize(device)
    e2e_wall_ms = (time.perf_counter() - wall_start) * 1000.0
    first_token_logits = (
        tuple(
            first_token_logits_by_request_idx[state.request.request_idx]
            for state in states
        )
        if first_token_logits_by_request_idx is not None
        else None
    )

    return summarize_schedule(
        backend.batching_method,
        states,
        events,
        max_running_requests,
        *peak_memory_mb(device),
        baseline_mb=backend.baseline_mb,
        e2e_wall_ms=e2e_wall_ms,
        is_cuda=device.type == "cuda",
        kv_cache_config=backend.kv_cache_config,
        paged_cache_profile=backend.collect_paged_cache_profile(),
        first_token_logits=first_token_logits,
    )
