"""现代主干推理引擎核心（EngineCore，归属 ② engine 协调层）。

对标 vLLM V1 EngineCore：直接编排 Control Plane（KVCacheManager + IterationScheduler）与
Data Plane（PagedRunner），驱动「外部到达 → 迭代调度 → 统一单步前向 → 状态回写与块回收」主循环，
并管理显存基线、分阶段快照与性能指标聚合。

本模块仅向 PagedRunner 下发 num_blocks 并持有其返回的纯元数据 PagedBlockPoolSpec，
严禁接触 PagedBlockCache 或任何物理 KV 张量。
"""

import time
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.core import (
    BatchingMethod,
    IterationScheduler,
    KVCacheManager,
    PagedCacheConfig,
    Request,
    SchedulePhase,
    SchedulerConfig,
    SchedulerOutput,
    prepare_schedule,
)
from mini_infra.device import (
    allocated_memory_mb,
    peak_memory_mb,
    reset_peak_memory,
    synchronize,
)
from mini_infra.engine.metrics import (
    PagedCacheProfile,
    ScheduleEvent,
    summarize_schedule,
)
from mini_infra.engine.results import ScheduleResult
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.profiling import MemorySnapshotTracker
from mini_infra.worker import PagedRunner

__all__ = ["EngineCore"]


class _StepExecution(NamedTuple):
    """EngineCore 单步执行的内部度量与产出契约。"""

    next_tokens: list[int]
    model_ms: float
    cache_ms: float
    physical_batch_size: int
    live_kv_cache_bytes: int
    kv_cache_pool_bytes: int
    accessed_kv_cache_tokens: int
    first_token_logits: list[torch.Tensor] | None = None


class EngineCore:
    """Paged KV Cache 主干引擎核心：串联 IterationScheduler 与 PagedRunner 的统一编排器。"""

    def __init__(
        self,
        model: torch.nn.Module,
        num_blocks: int,
        max_running_requests: int,
        paged_cache_config: PagedCacheConfig,
        scheduler_config: SchedulerConfig,
        batching_method: BatchingMethod = BatchingMethod.CONTINUOUS,
        *,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
    ) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.max_running_requests = max_running_requests
        self.batching_method = batching_method
        self.paged_cache_config = paged_cache_config

        synchronize(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)
        reset_peak_memory(self.device)
        self.snapshot_tracker = MemorySnapshotTracker()
        self.snapshot_tracker.start()

        self.kv_cache_manager = KVCacheManager(
            paged_cache_config.block_size,
            num_blocks,
            is_prefix_caching_enabled=paged_cache_config.is_prefix_caching_enabled,
        )
        self.scheduler = IterationScheduler(
            scheduler_config.with_max_running_requests(max_running_requests),
            batching_method,
            self.kv_cache_manager,
        )
        self.runner = PagedRunner(
            model,
            paged_cache_config.block_size,
            pad_token_id,
            attention_backend,
        )
        self.snapshot_tracker.record_stage("00_paged_before_pool_init")
        self.pool_spec = self.runner.initialize_kv_cache(num_blocks)
        self.snapshot_tracker.record_stage("01_paged_pool_allocated")

    def _execute_step(
        self,
        output: SchedulerOutput,
        *,
        should_capture_first_token_logits: bool = False,
    ) -> _StepExecution:
        """消费单步 SchedulerOutput，经 PagedRunner 组装输入并执行前向。"""
        if output.phase is SchedulePhase.PREFILL:
            chunks = output.prefill_chunks
            block_tables = [
                self.kv_cache_manager.block_table(c.state.request.request_idx)
                for c in chunks
            ]
            synchronize(self.device)
            prepare_start = time.perf_counter()
            step_inputs = self.runner.prepare_prefill_inputs(
                [c.state.request.token_ids[c.start : c.end] for c in chunks],
                [c.start for c in chunks],
                block_tables,
                should_sample=[c.is_last for c in chunks],
            )
            synchronize(self.device)
            cache_ms = (time.perf_counter() - prepare_start) * 1000.0

            step_out = self.runner.run_step(
                step_inputs,
                should_capture_logits=should_capture_first_token_logits,
            )
            self.snapshot_tracker.record_stage("02_paged_prefill_step")
            first_token_logits = (
                list(step_out.captured_logits)
                if step_out.captured_logits is not None
                else None
            )
            return _StepExecution(
                next_tokens=step_out.next_tokens,
                model_ms=step_out.model_ms,
                cache_ms=cache_ms,
                physical_batch_size=len(chunks),
                live_kv_cache_bytes=self.kv_cache_manager.num_used_blocks
                * self.pool_spec.bytes_per_block,
                kv_cache_pool_bytes=self.pool_spec.total_bytes,
                accessed_kv_cache_tokens=sum(c.start for c in chunks),
                first_token_logits=first_token_logits,
            )

        # Decode 阶段：为当前活跃请求组装单步增量输入并执行前向
        scheduled_requests = output.scheduled_requests
        synchronize(self.device)
        prepare_start = time.perf_counter()
        step_inputs = self.runner.prepare_decode_inputs(
            [
                self.kv_cache_manager.block_table(s.request.request_idx)
                for s in scheduled_requests
            ],
            last_tokens=[s.generated[-1] for s in scheduled_requests],
            positions=[s.cache_length for s in scheduled_requests],
        )
        synchronize(self.device)
        cache_ms = (time.perf_counter() - prepare_start) * 1000.0
        step_out = self.runner.run_step(step_inputs)
        self.snapshot_tracker.record_stage("03_paged_decode_step", dump=False)
        return _StepExecution(
            next_tokens=step_out.next_tokens,
            model_ms=step_out.model_ms,
            cache_ms=cache_ms,
            physical_batch_size=len(scheduled_requests),
            live_kv_cache_bytes=self.kv_cache_manager.num_used_blocks
            * self.pool_spec.bytes_per_block,
            kv_cache_pool_bytes=self.pool_spec.total_bytes,
            accessed_kv_cache_tokens=sum(s.cache_length + 1 for s in scheduled_requests),
        )

    def _assert_idle_blocks_released(self) -> None:
        """RunningQueue 排空时的块引用守恒断言（无活跃请求时不得残留未释放块）。"""
        assert self.kv_cache_manager.num_used_blocks == 0, (
            "RunningQueue 已排空，但仍有未释放引用的 physical block: "
            f"num_used_blocks={self.kv_cache_manager.num_used_blocks}"
        )

    def _collect_paged_cache_profile(self) -> PagedCacheProfile:
        stats = self.kv_cache_manager.stats
        return PagedCacheProfile(
            block_size=self.pool_spec.block_size,
            bytes_per_block=self.pool_spec.bytes_per_block,
            num_blocks=self.pool_spec.num_blocks,
            peak_used_blocks=stats.peak_used_blocks,
            block_cold_allocation_count=stats.block_cold_allocation_count,
            block_reuse_count=stats.block_reuse_count,
            block_release_count=stats.block_release_count,
            prefix_cache_block_eviction_count=stats.prefix_cache_block_eviction_count,
            prefix_cache_prompt_tokens=stats.prefix_cache_prompt_tokens,
            prefix_cache_hit_tokens=stats.prefix_cache_hit_tokens,
        )

    @torch.inference_mode()
    def run(
        self,
        requests: Sequence[Request],
        eos_token_id: int | None = None,
        *,
        stop_on_eos: bool = True,
        should_capture_first_token_logits: bool = False,
    ) -> ScheduleResult:
        """驱动三级队列（ArrivalQueue -> WaitingQueue -> RunningQueue）迭代调度主循环。"""
        states, arrival_queue, clock_ms = prepare_schedule(
            requests, self.max_running_requests
        )
        events: list[ScheduleEvent] = []
        first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
            {} if should_capture_first_token_logits else None
        )
        wall_start = time.perf_counter()
        pending_scheduler_ms = 0.0

        while arrival_queue or self.scheduler.has_unfinished_requests:
            # 1. 外部到达：把当前时刻已到达的请求移入等待队列
            sched_start = time.perf_counter()
            self.scheduler.add_requests(arrival_queue.pop_arrived(clock_ms))

            # 2. 迭代调度决策与逻辑块分配
            output = self.scheduler.schedule(clock_ms)
            if output is None:
                clock_ms = arrival_queue.next_arrival_ms()
                pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0
                continue
            pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0

            # 3. 执行单步前向
            num_active_requests = len(self.scheduler.running_queue)
            step_exec = self._execute_step(
                output,
                should_capture_first_token_logits=should_capture_first_token_logits,
            )
            if output.phase is SchedulePhase.PREFILL:
                admitted_request_ids = tuple(
                    c.state.request.request_idx
                    for c in output.prefill_chunks
                    if c.is_first
                )
                if first_token_logits_by_request_idx is not None:
                    assert step_exec.first_token_logits is not None
                    completed_prefill_ids = (
                        c.state.request.request_idx
                        for c in output.prefill_chunks
                        if c.is_last
                    )
                    for request_idx, req_logits in zip(
                        completed_prefill_ids, step_exec.first_token_logits
                    ):
                        first_token_logits_by_request_idx[request_idx] = req_logits
            else:
                admitted_request_ids = ()

            # 4. 推进逻辑时钟并写回本步产出（Token 追加、EOS/预算判定、逻辑块与 batch slot 释放）
            step_ms = step_exec.model_ms + step_exec.cache_ms
            clock_ms += step_ms
            update_start = time.perf_counter()
            finished = self.scheduler.update_from_output(
                output, step_exec.next_tokens, clock_ms, eos_token_id, stop_on_eos
            )
            scheduler_ms = (
                pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
            )
            pending_scheduler_ms = 0.0
            if not self.scheduler.running_queue:
                self._assert_idle_blocks_released()

            events.append(
                ScheduleEvent(
                    phase=output.phase,
                    admitted_request_ids=admitted_request_ids,
                    finished_request_ids=tuple(s.request.request_idx for s in finished),
                    physical_batch_size=step_exec.physical_batch_size,
                    num_active_requests=num_active_requests,
                    num_generated_tokens=len(step_exec.next_tokens),
                    num_scheduled_tokens=output.num_scheduled_tokens,
                    step_ms=step_ms,
                    model_ms=step_exec.model_ms,
                    cache_management_ms=step_exec.cache_ms,
                    scheduler_ms=scheduler_ms,
                    live_kv_cache_bytes=step_exec.live_kv_cache_bytes,
                    kv_cache_pool_bytes=step_exec.kv_cache_pool_bytes,
                    cache_realign_moved_bytes=0,
                    accessed_kv_cache_tokens=step_exec.accessed_kv_cache_tokens,
                    is_oversize_prefill=output.is_oversize_prefill,
                )
            )

        synchronize(self.device)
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
            self.batching_method,
            states,
            events,
            self.max_running_requests,
            *peak_memory_mb(self.device),
            baseline_mb=self.baseline_mb,
            e2e_wall_ms=e2e_wall_ms,
            is_cuda=self.device.type == "cuda",
            kv_cache_config=self.paged_cache_config,
            paged_cache_profile=self._collect_paged_cache_profile(),
            first_token_logits=first_token_logits,
        )

    def __del__(self) -> None:
        if hasattr(self, "snapshot_tracker"):
            self.snapshot_tracker.stop()
