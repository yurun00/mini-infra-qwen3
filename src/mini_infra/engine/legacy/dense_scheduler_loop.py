"""历史对照：稠密 batch slot KV Cache 调度主循环（基于 DenseSlotCache 与 SlotRunner）。

归属 ② engine/legacy 历史对照子包，与现代主干 EngineCore 完全解耦，用于保留
Dense vs Paged、Fixed vs Continuous 等受控基线的完整可运行性与可对照性。
"""

import time
from collections.abc import Sequence
from dataclasses import replace

import torch

from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    EngineConfig,
)
from mini_infra.core import (
    Request,
    SchedulePhase,
    prepare_schedule,
)
from mini_infra.core.legacy import NULL_KV_CACHE_MANAGER, PhaseExclusiveIterationScheduler
from mini_infra.device import (
    allocated_memory_mb,
    peak_memory_mb,
    reset_peak_memory,
    synchronize,
)
from mini_infra.engine.metrics import ScheduleEvent, summarize_schedule
from mini_infra.engine.results import ScheduleResult
from mini_infra.profiling import (
    MemorySnapshotTracker,
    ProfilerConfig,
    create_profiler,
)
from mini_infra.worker.legacy import DenseSlotCache, SlotRunner

__all__ = ["run_dense_scheduler"]


@torch.inference_mode()
def run_dense_scheduler(
    engine_config: EngineConfig,
    model: torch.nn.Module,
    requests: Sequence[Request],
    max_running_requests: int,
    eos_token_id: int | None = None,
    *,
    pad_token_id: int = 0,
    stop_on_eos: bool = True,
    should_capture_first_token_logits: bool = False,
    profiler_config: ProfilerConfig | None = None,
) -> ScheduleResult:
    """驱动基于 DenseSlotCache + SlotRunner 的历史对照调度主循环。"""
    assert isinstance(engine_config.kv_cache_config, DenseCacheConfig)
    batching_method = engine_config.batching_method
    scheduler_config = engine_config.scheduler_config
    device = next(model.parameters()).device
    synchronize(device)
    baseline_mb = allocated_memory_mb(device)
    reset_peak_memory(device)
    snapshot_tracker = MemorySnapshotTracker(device=device)
    snapshot_tracker.start()

    try:
        is_continuous = batching_method is BatchingMethod.CONTINUOUS
        runner = SlotRunner(model, pad_token_id, engine_config.attention_backend)
        profiler = create_profiler(profiler_config, device=device, model=runner.model)
        dense_slot_cache = DenseSlotCache(max_running_requests, device)
        snapshot_tracker.record_stage("01_dense_init")

        states, arrival_queue, clock_ms = prepare_schedule(requests, max_running_requests)
        scheduler = PhaseExclusiveIterationScheduler(
            replace(scheduler_config, max_running_requests=max_running_requests),
            batching_method,
            NULL_KV_CACHE_MANAGER,
        )
        events: list[ScheduleEvent] = []
        first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
            {} if should_capture_first_token_logits else None
        )
        pending_scheduler_ms = 0.0

        with profiler:
            wall_start = time.perf_counter()
            while arrival_queue or scheduler.has_unfinished_requests:
                sched_start = time.perf_counter()
                scheduler.add_requests(arrival_queue.pop_arrived(clock_ms))

                output = scheduler.schedule(clock_ms)
                if output is None:
                    clock_ms = arrival_queue.next_arrival_ms()
                    pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0
                    continue
                pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0

                num_active_requests = len(scheduler.running_queue)
                with profiler.range(f"phase:{output.phase.value}"):
                    if output.phase is SchedulePhase.PREFILL:
                        items = output.scheduled_items
                        scheduled_requests = [item.state for item in items]
                        prefill_out = runner.run_prefill_step(
                            [s.request.token_ids for s in scheduled_requests],
                            should_capture_logits=should_capture_first_token_logits,
                        )
                        snapshot_tracker.record_stage("02_dense_prefill_forward_done")
                        batch_slot_indices = [
                            s.batch_slot_idx for s in scheduled_requests
                        ]
                        cache_lengths = [item.end for item in items]
                        if is_continuous:
                            synchronize(device)
                            cache_start = time.perf_counter()
                            moved_bytes = dense_slot_cache.absorb_prefill(
                                batch_slot_indices,
                                cache_lengths,
                                prefill_out.present_key_values,
                            )
                            synchronize(device)
                            cache_ms = (time.perf_counter() - cache_start) * 1000.0
                        else:
                            dense_slot_cache.adopt_prefill(
                                batch_slot_indices,
                                cache_lengths,
                                prefill_out.present_key_values,
                            )
                            cache_ms = 0.0
                            moved_bytes = 0
                        snapshot_tracker.record_stage("03_dense_prefill_absorbed")
                        next_tokens = prefill_out.next_tokens
                        if first_token_logits_by_request_idx is not None:
                            assert prefill_out.last_logits is not None
                            completed_prefill_ids = (
                                item.state.request.request_idx
                                for item in items
                                if item.should_sample
                            )
                            for request_idx, req_logits in zip(
                                completed_prefill_ids, prefill_out.last_logits.unbind(0)
                            ):
                                first_token_logits_by_request_idx[request_idx] = (
                                    req_logits
                                )
                        model_ms = prefill_out.model_ms
                        host_submit_ms = prefill_out.host_submit_ms
                        del prefill_out
                        snapshot_tracker.record_stage("04_dense_prefill_cleaned")
                        physical_batch_size = len(scheduled_requests)
                        live_kv_cache_bytes = dense_slot_cache.total_bytes
                        kv_cache_pool_bytes = dense_slot_cache.total_bytes
                        accessed_kv_cache_tokens = 0
                    else:
                        scheduled_requests = [
                            item.state for item in output.scheduled_items
                        ]
                        batch_slot_indices = [
                            s.batch_slot_idx for s in scheduled_requests
                        ]
                        last_tokens = [s.all_token_ids[-1] for s in scheduled_requests]
                        positions = [s.cache_length for s in scheduled_requests]
                        synchronize(device)
                        prepare_start = time.perf_counter()
                        input_ids, position_ids, attention_mask = (
                            runner.prepare_decode_inputs(
                                dense_slot_cache,
                                running_batch_slot_indices=batch_slot_indices,
                                last_tokens=last_tokens,
                                positions=positions,
                            )
                        )
                        synchronize(device)
                        prepare_ms = (time.perf_counter() - prepare_start) * 1000.0
                        decode_out = runner.run_decode_step(
                            input_ids, attention_mask, position_ids, dense_slot_cache
                        )
                        snapshot_tracker.record_stage("05_dense_decode_step", dump=False)
                        cache_ms = prepare_ms if is_continuous else 0.0
                        model_ms = decode_out.model_ms
                        host_submit_ms = decode_out.host_submit_ms
                        next_tokens = [
                            decode_out.batch_slot_tokens[s.batch_slot_idx]
                            for s in scheduled_requests
                        ]
                        physical_batch_size = dense_slot_cache.capacity
                        live_kv_cache_bytes = dense_slot_cache.total_bytes
                        kv_cache_pool_bytes = dense_slot_cache.total_bytes
                        moved_bytes = 0
                        accessed_kv_cache_tokens = dense_slot_cache.capacity * (
                            dense_slot_cache.length - 1
                        )

                profiler.step()

                step_ms = model_ms + cache_ms
                clock_ms += step_ms
                update_start = time.perf_counter()
                finished = scheduler.commit_step(
                    output,
                    tuple((token_id,) for token_id in next_tokens),
                    clock_ms,
                    eos_token_id,
                    stop_on_eos,
                )
                scheduler_ms = (
                    pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
                )
                pending_scheduler_ms = 0.0
                for state in finished:
                    assert state.batch_slot_idx is not None
                    dense_slot_cache.release(state.batch_slot_idx)
                if not scheduler.running_queue:
                    dense_slot_cache.reset()

                events.append(
                    ScheduleEvent(
                        phase=output.phase,
                        admitted_request_ids=output.admitted_request_ids,
                        finished_request_ids=tuple(
                            s.request.request_idx for s in finished
                        ),
                        physical_batch_size=physical_batch_size,
                        num_scheduled_requests=len(output.scheduled_items),
                        num_active_requests=num_active_requests,
                        num_generated_tokens=len(next_tokens),
                        num_scheduled_tokens=output.num_scheduled_tokens,
                        step_ms=step_ms,
                        model_ms=model_ms,
                        cache_management_ms=cache_ms,
                        scheduler_ms=scheduler_ms,
                        live_kv_cache_bytes=live_kv_cache_bytes,
                        kv_cache_pool_bytes=kv_cache_pool_bytes,
                        cache_realign_moved_bytes=moved_bytes,
                        accessed_kv_cache_tokens=accessed_kv_cache_tokens,
                        is_oversize_prefill=output.is_oversize_prefill,
                        num_prefill_chunks=output.num_prefill_chunks,
                        num_prefill_tokens=output.num_prefill_tokens,
                        host_submit_ms=host_submit_ms,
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
            batching_method,
            states,
            events,
            max_running_requests,
            *peak_memory_mb(device),
            baseline_mb=baseline_mb,
            e2e_wall_ms=e2e_wall_ms,
            is_cuda=device.type == "cuda",
            kv_cache_config=engine_config.kv_cache_config,
            paged_cache_profile=None,
            op_breakdown=profiler.get_latency_breakdown(),
            first_token_logits=first_token_logits,
        )
    finally:
        snapshot_tracker.stop()
