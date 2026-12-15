"""现代主干推理引擎核心（EngineCore，归属 ② engine 协调层）。

直接编排 Control Plane（KVCacheManager + IterationScheduler）与
Data Plane（PagedRunner），驱动「外部到达 → 迭代调度 → 统一单步前向 → 状态回写与块回收」主循环，
并管理显存基线、分阶段快照与性能指标聚合。

本模块仅向 PagedRunner 下发 num_blocks 并持有其返回的纯元数据 PagedBlockPoolSpec，
严禁接触 PagedBlockCache 或任何物理 KV 张量。
"""

import time
from collections.abc import Sequence
from types import TracebackType
from typing import NamedTuple

import torch

from mini_infra.core import (
    BatchingMethod,
    ChunkedPrefillConfig,
    IterationScheduler,
    KVCacheManager,
    PagedCacheConfig,
    RaggedBatchConfig,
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
    CUDAGraphCaptureProfile,
    PagedCacheProfile,
    ScheduleEvent,
    summarize_schedule,
)
from mini_infra.engine.results import ScheduleResult
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.profiling import (
    BaseProfiler,
    MemorySnapshotTracker,
    ProfilerConfig,
    create_profiler,
)
from mini_infra.worker import PagedRunner, SeqInput

__all__ = ["EngineCore"]


class _StepExecution(NamedTuple):
    """EngineCore 单步执行的内部度量与产出契约。"""

    next_tokens: list[int]
    model_ms: float
    cache_ms: float
    host_submit_ms: float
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
        max_blocks_per_req: int,
        max_running_requests: int,
        paged_cache_config: PagedCacheConfig,
        scheduler_config: SchedulerConfig,
        batching_method: BatchingMethod = BatchingMethod.CONTINUOUS,
        *,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        is_cudagraph_enabled: bool = False,
        profiler_config: ProfilerConfig | None = None,
    ) -> None:
        """num_blocks: physical block pool 大小（含 null block）；
        max_blocks_per_req: 单请求生命周期内最多持有的 logical block 数（<= num_blocks - 1），决定 InputBatch
        block table 列宽，亦即 padded decode CUDA Graph 的静态 block table 宽度；
        is_cudagraph_enabled: 是否在初始化末尾录制整步 Decode CUDA Graph（录制耗时不计入 run() 的墙钟）；
        profiler_config: 可选步级 Profiler 配置（None 时注入 NULL_PROFILER，运行期零开销；
        录制阶段保持未启动，仅在 run() 调度步期间按 delay_steps / max_steps 窗口采样）。
        """
        self.model = model
        self.device = next(model.parameters()).device
        self.max_running_requests = max_running_requests
        self.batching_method = batching_method
        self.paged_cache_config = paged_cache_config

        synchronize(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)
        reset_peak_memory(self.device)
        self.snapshot_tracker = MemorySnapshotTracker(device=self.device)
        self.snapshot_tracker.start()
        # TODO(online-serving): 在线 Serving 常驻引擎下暴露 start_profile() / stop_profile() 透传给 self.profiler，
        # 支持运行期按需动态启停剖析而无需重启引擎。
        self.profiler: BaseProfiler = create_profiler(
            profiler_config, device=self.device, model=model
        )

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
            is_cudagraph_enabled=is_cudagraph_enabled,
        )
        policy = scheduler_config.batching_policy
        # 硬预算策略下单步 Token 数不超过 token_budget；否则（整批 Prefill）上界为物理池总容量。
        max_step_tokens = (
            policy.token_budget
            if isinstance(policy, (ChunkedPrefillConfig, RaggedBatchConfig))
            else (num_blocks - 1) * paged_cache_config.block_size
        )
        self.runner.initialize_input_batch(
            max_blocks_per_req,
            max_num_reqs=max_running_requests,
            max_num_tokens=max_step_tokens,
        )
        self.snapshot_tracker.record_stage("00_paged_before_pool_init")
        self.pool_spec = self.runner.initialize_kv_cache(num_blocks)
        self.snapshot_tracker.record_stage("01_paged_pool_allocated")
        self.cudagraph_capture_profile: CUDAGraphCaptureProfile | None = None
        if is_cudagraph_enabled:
            self.cudagraph_capture_profile = self.runner.capture_model()
            self.snapshot_tracker.record_stage("01b_paged_cudagraph_captured")

    def _execute_step(
        self,
        output: SchedulerOutput,
        *,
        should_capture_first_token_logits: bool = False,
    ) -> _StepExecution:
        """消费单步 SchedulerOutput 的增量 diff（退场槽位 + 新增块），经 PagedRunner 有状态 InputBatch 执行。

        支持纯 PREFILL、纯 DECODE 与 ragged-batch 的 P+D 混批（MIXED）：Decode 请求排列在前、
        Prefill chunk 排列在后，与 SchedulerOutput.scheduled_requests 及 commit_step 次序严格一致。
        """
        decode_requests = output.decode_requests
        prefill_chunks = output.prefill_chunks
        seq_inputs: list[SeqInput] = []
        for s in decode_requests:
            assert s.batch_slot_idx is not None
            seq_inputs.append(
                SeqInput(
                    batch_slot_idx=s.batch_slot_idx,
                    token_ids=(s.all_token_ids[-1],),
                    start_pos=s.cache_length,
                    should_sample=True,
                )
            )
        for c in prefill_chunks:
            assert c.state.batch_slot_idx is not None
            seq_inputs.append(
                SeqInput(
                    batch_slot_idx=c.state.batch_slot_idx,
                    token_ids=c.state.request.token_ids[c.start : c.end],
                    start_pos=c.start,
                    should_sample=c.is_last,
                )
            )
        accessed_kv_cache_tokens = sum(s.cache_length + 1 for s in decode_requests) + sum(
            c.start for c in prefill_chunks
        )
        has_completed_prefill = any(c.is_last for c in prefill_chunks)
        should_capture = should_capture_first_token_logits and has_completed_prefill

        step_out = self.runner.execute_model(
            seq_inputs,
            new_blocks_by_slot=output.new_blocks_by_slot,
            retired_batch_slots=output.retired_batch_slots,
            should_capture_logits=should_capture,
        )
        if output.phase is SchedulePhase.DECODE:
            self.snapshot_tracker.record_stage("03_paged_decode_step", dump=False)
        elif output.phase is SchedulePhase.MIXED:
            self.snapshot_tracker.record_stage("02_paged_mixed_step", dump=False)
        else:
            self.snapshot_tracker.record_stage("02_paged_prefill_step")
        # captured_logits 与 seq_inputs 中 should_sample=True 的项一一对应：前 len(decode_requests) 项为 Decode，
        # 其后各行依次对应 is_last=True 的 prefill chunk 的首 Token logits。
        first_token_logits = (
            list(step_out.captured_logits[len(decode_requests) :])
            if step_out.captured_logits is not None
            else None
        )
        return _StepExecution(
            next_tokens=step_out.next_tokens,
            model_ms=step_out.model_ms,
            cache_ms=step_out.prepare_ms,
            host_submit_ms=step_out.host_submit_ms,
            physical_batch_size=len(seq_inputs),
            live_kv_cache_bytes=self.kv_cache_manager.num_used_blocks
            * self.pool_spec.bytes_per_block,
            kv_cache_pool_bytes=self.pool_spec.total_bytes,
            accessed_kv_cache_tokens=accessed_kv_cache_tokens,
            first_token_logits=first_token_logits,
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
        self.runner.clear_batch()
        events: list[ScheduleEvent] = []
        first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
            {} if should_capture_first_token_logits else None
        )
        wall_start = time.perf_counter()
        pending_scheduler_ms = 0.0

        with self.profiler:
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

                # 3. 执行单步前向并在步尾推进 Profiler 状态机
                num_active_requests = len(self.scheduler.running_queue)
                step_exec = self._execute_step(
                    output,
                    should_capture_first_token_logits=should_capture_first_token_logits,
                )
                self.profiler.step()
                admitted_request_ids = tuple(
                    c.state.request.request_idx
                    for c in output.prefill_chunks
                    if c.is_first
                )
                if (
                    first_token_logits_by_request_idx is not None
                    and step_exec.first_token_logits is not None
                ):
                    completed_prefill_ids = (
                        c.state.request.request_idx
                        for c in output.prefill_chunks
                        if c.is_last
                    )
                    for request_idx, req_logits in zip(
                        completed_prefill_ids, step_exec.first_token_logits
                    ):
                        first_token_logits_by_request_idx[request_idx] = req_logits

                # 4. 推进逻辑时钟并写回本步产出（Token 追加、EOS/预算判定、逻辑块与 batch slot 释放）
                step_ms = step_exec.model_ms + step_exec.cache_ms
                clock_ms += step_ms
                update_start = time.perf_counter()
                finished = self.scheduler.commit_step(
                    output, step_exec.next_tokens, clock_ms, eos_token_id, stop_on_eos
                )
                scheduler_ms = (
                    pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
                )
                pending_scheduler_ms = 0.0
                if not self.scheduler.running_queue:
                    retired_slots = self.scheduler.flush_retired_slots()
                    if retired_slots:
                        self.runner.retire_slots(retired_slots)
                    self._assert_idle_blocks_released()

                events.append(
                    ScheduleEvent(
                        phase=output.phase,
                        admitted_request_ids=admitted_request_ids,
                        finished_request_ids=tuple(
                            s.request.request_idx for s in finished
                        ),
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
                        num_prefill_chunks=len(output.prefill_chunks),
                        num_prefill_tokens=output.num_prefill_tokens,
                        host_submit_ms=step_exec.host_submit_ms,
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
            cudagraph_capture_profile=self.cudagraph_capture_profile,
            op_breakdown=self.profiler.get_latency_breakdown(),
            first_token_logits=first_token_logits,
        )

    def _close(self) -> None:
        """确定性释放引擎持有的诊断追踪资源（Profiler 与显存快照记录器），幂等可重入。"""
        self.profiler.stop()
        self.snapshot_tracker.stop()

    def __enter__(self) -> "EngineCore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._close()

    def __del__(self) -> None:
        if hasattr(self, "snapshot_tracker"):
            self._close()
