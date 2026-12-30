"""现代主干推理引擎核心（EngineCore，归属 ② engine 协调层）。

直接编排 Control Plane（KVCacheManager + IterationScheduler）与 Data Plane
（Worker），驱动「外部到达 → 迭代调度 → 统一单步前向 → 状态回写与块回收」主循环，
并管理显存基线、分阶段快照与性能指标聚合。

本模块仅向 Worker 下发 num_blocks 并持有其返回的纯元数据 KVCachePoolSpecs，
严禁接触 PagedBlockCache 或任何物理 KV 张量。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from types import TracebackType
from typing import NamedTuple

import torch

from mini_infra.config import (
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
)
from mini_infra.core import (
    BaseIterationScheduler,
    IterationScheduler,
    KVCacheManager,
    LogitsCaptureMode,
    OffloadingConnectorScheduler,
    Request,
    SchedulePhase,
    SchedulerOutput,
    num_blocks_for_tokens,
    prepare_schedule,
)
from mini_infra.device import (
    allocated_memory_mb,
    peak_memory_mb,
    reset_peak_memory,
    synchronize,
)
from mini_infra.engine.metrics import (
    CudaGraphCaptureProfile,
    OffloadingMetrics,
    PagedCacheProfile,
    RequestVerifyEvent,
    ScheduleEvent,
    build_offloading_metrics,
    build_speculative_metrics,
    summarize_schedule,
)
from mini_infra.engine.results import ScheduleResult
from mini_infra.kv_transfer import KVConnectorOutput
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import (
    MemorySnapshotTracker,
    ProfilerConfig,
)
from mini_infra.worker import (
    BlockTableUpdate,
    SeqInput,
    Worker,
)

__all__ = ["EngineCore", "EngineLayout"]

_NULL_CONTEXT: AbstractContextManager[None] = nullcontext()


@dataclass(frozen=True)
class EngineLayout:
    """运行期按工作负载推导的物理与并发容量布局（与静态 EngineConfig 解耦）。

    num_blocks:           physical block pool 大小（含 block 0 null block，>= 2）。
    max_blocks_per_req:   单请求生命周期内最多持有的 logical block 数
                          （1 <= max_blocks_per_req <= num_blocks - 1），决定
                          InputBatch block table 列宽及 padded decode CUDA Graph 宽度。
    max_running_requests: 运行期实际生效的最大并发请求数（>= 1）。

    TODO: 当前为离线批量评测按 requests 推导容量的过渡结构；后续演进至 Online Serving
    （max_running_requests 静态必选、引入 max_model_len 推导 max_blocks_per_req、
    num_blocks 改为 EngineCore 加载权重后经 Worker 显存探测获取）后移除本类。
    """

    num_blocks: int
    max_blocks_per_req: int
    max_running_requests: int

    def __post_init__(self) -> None:
        if self.num_blocks < 2:
            raise ValueError(
                "num_blocks 至少为 2（block 0 为 null block，至少还需 1 个可分配块）"
            )
        if self.max_blocks_per_req < 1:
            raise ValueError("max_blocks_per_req 必须大于 0")
        if self.max_blocks_per_req > self.num_blocks - 1:
            raise ValueError(
                f"max_blocks_per_req={self.max_blocks_per_req} 不能超过可用物理块数 "
                f"num_blocks - 1={self.num_blocks - 1}"
            )
        if self.max_running_requests < 1:
            raise ValueError(
                f"max_running_requests 必须大于 0，实际为 {self.max_running_requests}"
            )


class _StepExecution(NamedTuple):
    """EngineCore 单步 Target 执行的内部度量与产出契约。"""

    seq_inputs: list[SeqInput]
    block_table_update: BlockTableUpdate
    sampled_token_ids: tuple[tuple[int, ...], ...]
    model_ms: float
    cache_ms: float
    host_submit_ms: float
    physical_batch_size: int
    live_kv_cache_bytes: int
    kv_cache_pool_bytes: int
    accessed_kv_cache_tokens: int
    executed_cudagraph_mode: CudaGraphMode
    cudagraph_actual_tokens: int = 0
    cudagraph_bucket_tokens: int = 0
    decode_num_splits: int = 0
    first_token_logits: list[tuple[int, torch.Tensor]] | None = None
    step_logits: list[tuple[int, torch.Tensor]] | None = None
    kv_connector_output: KVConnectorOutput | None = None


class EngineCore:
    """现代主干引擎核心：串联 IterationScheduler 与 Worker 的统一编排器。"""

    def __init__(
        self,
        engine_config: EngineConfig,
        model_config: ModelConfig,
        device: torch.device | str,
        layout: EngineLayout,
        *,
        pad_token_id: int = 0,
        scheduler_cls: type[BaseIterationScheduler] | None = None,
        profiler_config: ProfilerConfig | None = None,
    ) -> None:
        """纯配置驱动构造 EngineCore：将 Target/Draft 模型加载与生命周期完全下沉至
        Worker（Worker 构造即经 WorkerResourcePool 加载权重）。

        engine_config:   静态引擎运行配置（构造即合法，kv_cache_config 须为
                         PagedCacheConfig）；
        model_config:    目标模型描述（ID/路径、revision、dtype）；
        device:          运行设备；
        layout:          运行期推导的物理与并发容量布局（num_blocks /
                         max_blocks_per_req / max_running_requests）；
        scheduler_cls:   可选调度器实现类（None 时默认构造主干 IterationScheduler，
                         供薄路由按配置注入 legacy 或自定义调度器，保持主干对 legacy
                         零反向依赖）；
        profiler_config: 可选步级 Profiler 配置（None 时注入 NULL_PROFILER，运行期零开
                         销；录制阶段保持未启动，仅在 run() 调度步期间按 delay_steps /
                         max_steps 窗口采样）。
        """
        assert isinstance(engine_config.kv_cache_config, PagedCacheConfig)
        if engine_config.speculative_config is not None and scheduler_cls is not None:
            raise ValueError(
                "speculative decoding 仅支持主干 IterationScheduler，"
                "不可注入自定义 scheduler_cls"
            )
        if engine_config.kv_offloading_config is not None and scheduler_cls is not None:
            raise ValueError(
                "kv offloading 仅支持主干 IterationScheduler，"
                "不可注入自定义 scheduler_cls"
            )
        worker = Worker(
            engine_config,
            model_config,
            device,
            pad_token_id=pad_token_id,
            profiler_config=profiler_config,
        )
        self._init_runtime(
            worker=worker,
            engine_config=engine_config,
            layout=layout,
            scheduler_cls=scheduler_cls,
        )

    def _init_runtime(
        self,
        *,
        worker: Worker,
        engine_config: EngineConfig,
        layout: EngineLayout,
        scheduler_cls: type[BaseIterationScheduler] | None,
    ) -> None:
        kv_cache_config = engine_config.kv_cache_config
        assert isinstance(kv_cache_config, PagedCacheConfig)

        self._is_closed = False
        self.worker = worker
        self.device = worker.device
        self.engine_config = engine_config
        self.layout = layout
        self._paged_cache_config = kv_cache_config

        synchronize(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)
        reset_peak_memory(self.device)
        self.snapshot_tracker = MemorySnapshotTracker(device=self.device)
        self.snapshot_tracker.start()

        resolved_scheduler_cls = (
            scheduler_cls if scheduler_cls is not None else IterationScheduler
        )
        self.scheduler: BaseIterationScheduler = resolved_scheduler_cls(
            engine_config,
            layout.max_running_requests,
            layout.num_blocks,
        )
        max_step_tokens = self.scheduler.max_step_tokens(
            layout.num_blocks, kv_cache_config.block_size
        )
        self.worker.initialize_input_batch(
            layout.max_blocks_per_req,
            max_num_reqs=layout.max_running_requests,
            max_num_tokens=max_step_tokens,
        )
        self.snapshot_tracker.record_stage("00_paged_before_pool_init")
        self.pool_specs = self.worker.initialize_kv_cache(layout.num_blocks)
        self.snapshot_tracker.record_stage("01_paged_pool_allocated")
        if self.pool_specs.cpu_offload is not None:
            self.snapshot_tracker.record_stage("01a_cpu_offload_pool_allocated")
        self.cudagraph_capture_profile: CudaGraphCaptureProfile | None = None
        if self.worker.cudagraph_mode is not CudaGraphMode.NONE:
            self.cudagraph_capture_profile = self.worker.capture_model()
            self.snapshot_tracker.record_stage("01b_paged_cudagraph_captured")

    def _execute_step(
        self,
        output: SchedulerOutput,
        *,
        logits_capture: LogitsCaptureMode = "none",
    ) -> _StepExecution:
        """消费单步 SchedulerOutput 的统一 scheduled_items、增量 diff 与可选
        kv_connector_metadata，经 Worker 单趟执行。

        支持纯 PREFILL、纯 DECODE、抢占重算、ragged-batch 混批（MIXED）及 0-token 纯
        KV 传输等待步；前导 Decode 项在前、Prefill / Chunk / 重算项在后，与
        SchedulerOutput.scheduled_items 及 commit_step 次序严格一致。
        """
        block_table_update = BlockTableUpdate(
            new_blocks_by_batch_slot=output.new_blocks_by_batch_slot,
            retired_batch_slots=output.retired_batch_slots,
            truncated_blocks_by_batch_slot=output.truncated_blocks_by_batch_slot,
        )
        if not output.scheduled_items:
            step_out = self.worker.execute_model(
                (),
                block_table_update=block_table_update,
                kv_connector_metadata=output.kv_connector_metadata,
            )
            return _StepExecution(
                seq_inputs=[],
                block_table_update=block_table_update,
                sampled_token_ids=(),
                model_ms=0.0,
                cache_ms=0.0,
                host_submit_ms=0.0,
                physical_batch_size=0,
                live_kv_cache_bytes=self._kv_cache_manager().num_used_blocks
                * self.pool_specs.total_bytes_per_block,
                kv_cache_pool_bytes=self.pool_specs.total_bytes,
                accessed_kv_cache_tokens=0,
                executed_cudagraph_mode=CudaGraphMode.NONE,
                kv_connector_output=step_out.kv_connector_output,
            )

        seq_inputs: list[SeqInput] = []
        draft_tokens_by_batch_slot: dict[int, tuple[int, ...]] = {}
        accessed_kv_cache_tokens = 0
        has_first_token_completion = False
        has_sampled_item = False
        for item in output.scheduled_items:
            state = item.state
            assert state.batch_slot_idx is not None
            if item.scheduled_spec_token_ids:
                token_ids: Sequence[int] = (
                    state.all_token_ids[item.start],
                    *item.scheduled_spec_token_ids,
                )
                if self.worker.has_drafter:
                    draft_tokens_by_batch_slot[state.batch_slot_idx] = (
                        item.scheduled_spec_token_ids
                    )
            else:
                token_ids = state.all_token_ids[item.start : item.end]
            seq_inputs.append(
                SeqInput(
                    batch_slot_idx=state.batch_slot_idx,
                    token_ids=token_ids,
                    start_pos=item.start,
                    num_sampled_tokens=item.num_sampled_tokens,
                )
            )
            accessed_kv_cache_tokens += item.start
            if item.num_sampled_tokens > 0:
                has_sampled_item = True
            if item.should_sample and state.first_token_ms is None:
                has_first_token_completion = True
        should_capture = (logits_capture == "all-steps" and has_sampled_item) or (
            logits_capture == "first-token" and has_first_token_completion
        )

        step_out = self.worker.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            draft_tokens_by_batch_slot=(
                draft_tokens_by_batch_slot if self.worker.has_drafter else None
            ),
            should_capture_logits=should_capture,
            kv_connector_metadata=output.kv_connector_metadata,
        )
        if output.phase is SchedulePhase.DECODE:
            stage_name = "03_paged_decode_step"
        elif output.phase is SchedulePhase.MIXED:
            stage_name = "02_paged_mixed_step"
        else:
            stage_name = "02_paged_prefill_step"
        self.snapshot_tracker.record_stage(stage_name, dump=False)
        # captured_logits 按 logits_indices 展平排列（Verify 项占 1 + k 行，Prefill
        # 尾块占 1 行）：按 num_sampled_tokens 累加偏移定位首 Token 与全步 Logits，
        # 重算完成不覆写首 Token Logits。
        first_token_logits: list[tuple[int, torch.Tensor]] | None = None
        step_logits: list[tuple[int, torch.Tensor]] | None = None
        if step_out.captured_logits is not None:
            first_token_logits = []
            step_logits = [] if logits_capture == "all-steps" else None
            logits_row_idx = 0
            for item in output.scheduled_items:
                num_sampled = item.num_sampled_tokens
                if num_sampled == 0:
                    continue
                if item.state.first_token_ms is None:
                    assert num_sampled == 1
                    first_token_logits.append(
                        (
                            item.state.request.request_idx,
                            step_out.captured_logits[logits_row_idx],
                        )
                    )
                if step_logits is not None:
                    step_logits.append(
                        (
                            item.state.request.request_idx,
                            step_out.captured_logits[
                                logits_row_idx : logits_row_idx + num_sampled
                            ],
                        )
                    )
                logits_row_idx += num_sampled
        if self.worker.has_drafter:
            assert step_out.sampled_token_ids is not None
            sampled_token_ids = step_out.sampled_token_ids
        else:
            sampled_token_ids = tuple((token_id,) for token_id in step_out.next_tokens)
        is_cudagraph_step = step_out.executed_cudagraph_mode is not CudaGraphMode.NONE
        cudagraph_actual_tokens = (
            sum(len(seq.token_ids) for seq in seq_inputs) if is_cudagraph_step else 0
        )
        return _StepExecution(
            seq_inputs=seq_inputs,
            block_table_update=block_table_update,
            sampled_token_ids=sampled_token_ids,
            model_ms=step_out.model_ms,
            cache_ms=step_out.prepare_ms,
            host_submit_ms=step_out.host_submit_ms,
            physical_batch_size=len(seq_inputs),
            live_kv_cache_bytes=self._kv_cache_manager().num_used_blocks
            * self.pool_specs.total_bytes_per_block,
            kv_cache_pool_bytes=self.pool_specs.total_bytes,
            accessed_kv_cache_tokens=accessed_kv_cache_tokens,
            first_token_logits=first_token_logits,
            step_logits=step_logits,
            executed_cudagraph_mode=step_out.executed_cudagraph_mode,
            cudagraph_actual_tokens=cudagraph_actual_tokens,
            cudagraph_bucket_tokens=step_out.cudagraph_bucket_tokens,
            decode_num_splits=step_out.decode_num_splits,
            kv_connector_output=step_out.kv_connector_output,
        )

    def _kv_cache_manager(self) -> KVCacheManager:
        """返回调度器独占持有的 Paged KVCacheManager（仅供指标采集与空闲守恒断言）。"""
        assert isinstance(self.scheduler.kv_cache_manager, KVCacheManager)
        return self.scheduler.kv_cache_manager

    def _assert_idle_blocks_released(self) -> None:
        """RunningQueue 排空时的块引用守恒断言（无活跃请求时不得残留未释放块）。"""
        num_used_blocks = self._kv_cache_manager().num_used_blocks
        assert num_used_blocks == 0, (
            "RunningQueue 已排空，但仍有未释放引用的 physical block: "
            f"num_used_blocks={num_used_blocks}"
        )

    def _collect_paged_cache_profile(self) -> PagedCacheProfile:
        stats = self._kv_cache_manager().stats
        return PagedCacheProfile(
            block_size=self.pool_specs.target.block_size,
            bytes_per_block=self.pool_specs.target.bytes_per_block,
            num_blocks=self.pool_specs.target.num_blocks,
            peak_used_blocks=stats.peak_used_blocks,
            block_cold_allocation_count=stats.block_cold_allocation_count,
            block_reuse_count=stats.block_reuse_count,
            block_release_count=stats.block_release_count,
            prefix_cache_block_eviction_count=stats.prefix_cache_block_eviction_count,
            prefix_cache_prompt_tokens=stats.prefix_cache_prompt_tokens,
            initial_prefix_cache_hit_tokens=stats.initial_prefix_cache_hit_tokens,
            mean_block_utilization=stats.mean_block_utilization,
        )

    def _collect_offloading_metrics(
        self,
        *,
        total_prompt_tokens: int,
        store_transfer_ms: float,
        load_transfer_ms: float,
        transfer_wait_ms: float,
        num_overlapped_steps: int,
    ) -> OffloadingMetrics[float] | None:
        if self.engine_config.kv_offloading_config is None:
            return None
        connector = self.scheduler.kv_connector
        assert isinstance(connector, OffloadingConnectorScheduler)
        cpu_pool_spec = self.pool_specs.cpu_offload
        transfer_backend = self.pool_specs.offload_transfer_backend
        assert cpu_pool_spec is not None and transfer_backend is not None
        conn_stats = connector.stats
        mgr_stats = connector.offloading_manager.stats
        return build_offloading_metrics(
            num_cpu_blocks=cpu_pool_spec.num_blocks,
            cpu_pool_bytes=self.pool_specs.cpu_offload_total_bytes,
            bytes_per_block=cpu_pool_spec.bytes_per_block,
            is_cpu_pinned=self.pool_specs.is_cpu_pinned,
            transfer_backend=transfer_backend,
            peak_used_cpu_blocks=mgr_stats.peak_used_cpu_blocks,
            total_prompt_tokens=total_prompt_tokens,
            initial_offload_hit_tokens=conn_stats.initial_offload_hit_tokens,
            num_stored_blocks=mgr_stats.num_stored_blocks,
            num_loaded_blocks=mgr_stats.num_loaded_blocks,
            num_sync_load_jobs=conn_stats.num_sync_load_jobs,
            num_async_load_jobs=conn_stats.num_async_load_jobs,
            num_async_store_jobs=conn_stats.num_async_store_jobs,
            num_evicted_cpu_blocks=mgr_stats.num_evicted_cpu_blocks,
            num_skipped_store_blocks=mgr_stats.num_skipped_store_blocks,
            store_transfer_ms=store_transfer_ms,
            load_transfer_ms=load_transfer_ms,
            transfer_wait_ms=transfer_wait_ms,
            num_overlapped_steps=num_overlapped_steps,
        )

    @torch.inference_mode()
    def run(
        self,
        requests: Sequence[Request],
        eos_token_id: int | None = None,
        *,
        stop_on_eos: bool = True,
        logits_capture: LogitsCaptureMode = "none",
        should_reset_prefix_cache: bool = False,
        should_profile: bool = True,
    ) -> ScheduleResult:
        """驱动三级队列（ArrivalQueue -> WaitingQueue -> RunningQueue）迭代调度主循环。

        支持常驻多轮重入：每轮入口校验空闲态与请求容量上限、复位每轮统计与峰值显存；
        传 should_reset_prefix_cache=True 时清空 prefix cache 以隔离重复测量；
        传 should_profile=False 时本轮绕过内置 Profiler（用于常驻引擎的 warmup 轮次）。
        """
        if self._is_closed:
            raise RuntimeError("EngineCore 已关闭，无法继续执行 run()")
        if not requests:
            raise ValueError("requests 不能为空")
        if (
            self.scheduler.has_unfinished_requests
            or self._kv_cache_manager().num_used_blocks != 0
        ):
            raise RuntimeError(
                "EngineCore 仍存在未完成请求或未释放物理块，无法开启新一轮 run()"
            )
        block_size = self._paged_cache_config.block_size
        largest_request_blocks = max(
            num_blocks_for_tokens(req.prompt_len + req.max_new_tokens - 1, block_size)
            for req in requests
        )
        if largest_request_blocks > self.layout.max_blocks_per_req:
            raise ValueError(
                f"单请求所需物理块数 ({largest_request_blocks}) 超过常驻 EngineCore "
                f"上限 max_blocks_per_req={self.layout.max_blocks_per_req}"
            )

        states, arrival_queue, clock_ms = prepare_schedule(
            requests, self.layout.max_running_requests
        )
        if should_reset_prefix_cache:
            self.scheduler.reset_prefix_cache()
        self.scheduler.reset_run_state()
        self.worker.clear_batch()
        synchronize(self.device)
        reset_peak_memory(self.device)
        events: list[ScheduleEvent] = []
        first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
            {} if logits_capture != "none" else None
        )
        all_step_logits_by_request_idx: dict[int, list[torch.Tensor]] | None = (
            {state.request.request_idx: [] for state in states}
            if logits_capture == "all-steps"
            else None
        )
        pending_scheduler_ms = 0.0
        request_verify_events: list[RequestVerifyEvent] = []
        num_draft_forward_steps = 0
        num_target_verify_steps = 0
        total_draft_model_ms = 0.0
        total_draft_prepare_ms = 0.0
        total_load_transfer_ms = 0.0
        total_store_transfer_ms = 0.0
        total_transfer_wait_ms = 0.0
        num_overlapped_steps = 0

        if should_profile:
            self.worker.start_profile()
        try:
            wall_start = time.perf_counter()
            while arrival_queue or self.scheduler.has_unfinished_requests:
                # 1. 外部到达：把当前时刻已到达的请求移入等待队列
                sched_start = time.perf_counter()
                self.scheduler.add_requests(arrival_queue.pop_arrived(clock_ms))
                had_inflight_transfers_before_step = (
                    self.scheduler.kv_connector is not None
                    and self.scheduler.kv_connector.has_pending_transfers
                )

                # 2. 迭代调度决策与逻辑块分配
                output = self.scheduler.schedule(clock_ms)
                if output is None:
                    clock_ms = arrival_queue.next_arrival_ms()
                    pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0
                    continue
                pending_scheduler_ms += (time.perf_counter() - sched_start) * 1000.0

                # 0-token 纯 KV 传输等待步：推进阻塞等待并消化完成事件，不写入
                # ScheduleEvent（零污染 Decode/Eager 步数与 MFU/MBU）
                if not output.scheduled_items:
                    step_exec = self._execute_step(output)
                    kv_out = step_exec.kv_connector_output
                    if kv_out is not None:
                        total_load_transfer_ms += kv_out.load_transfer_ms
                        total_store_transfer_ms += kv_out.store_transfer_ms
                        total_transfer_wait_ms += kv_out.wait_ms
                        clock_ms += kv_out.wait_ms
                    update_start = time.perf_counter()
                    self.scheduler.commit_step(
                        output,
                        (),
                        clock_ms,
                        eos_token_id,
                        stop_on_eos,
                        kv_connector_output=kv_out,
                    )
                    pending_scheduler_ms += (time.perf_counter() - update_start) * 1000.0
                    if not self.scheduler.running_queue:
                        retired_batch_slots = self.scheduler.flush_retired_batch_slots()
                        if retired_batch_slots:
                            self.worker.retire_batch_slots(retired_batch_slots)
                        if not self.scheduler.has_unfinished_requests:
                            self._assert_idle_blocks_released()
                    continue

                has_async_load_in_step = output.kv_connector_metadata is not None and any(
                    job.is_async for job in output.kv_connector_metadata.load_jobs
                )
                if had_inflight_transfers_before_step or has_async_load_in_step:
                    num_overlapped_steps += 1

                # 3. 执行单步 Target 前向（活跃 CUDA/NVTX 剖析窗口内打步级 phase:* 标签）
                num_active_requests = len(self.scheduler.running_queue)
                with (
                    self.worker.profile_range(f"phase:{output.phase.value}")
                    if should_profile
                    else _NULL_CONTEXT
                ):
                    step_exec = self._execute_step(
                        output,
                        logits_capture=logits_capture,
                    )
                kv_out = step_exec.kv_connector_output
                if kv_out is not None:
                    total_load_transfer_ms += kv_out.load_transfer_ms
                    total_store_transfer_ms += kv_out.store_transfer_ms
                    total_transfer_wait_ms += kv_out.wait_ms
                if (
                    first_token_logits_by_request_idx is not None
                    and step_exec.first_token_logits is not None
                ):
                    for request_idx, req_logits in step_exec.first_token_logits:
                        first_token_logits_by_request_idx[request_idx] = req_logits

                # 4. 启用 Speculative Decoding 时在 Worker 侧连续完成 Draft 提议，
                #    随后统一推进本步逻辑时钟（Target + Draft 总耗时）
                draft_model_ms = 0.0
                draft_prepare_ms = 0.0
                draft_token_ids: tuple[tuple[int, ...], ...] | None = None
                sampled_items = [
                    item for item in output.scheduled_items if item.should_sample
                ]
                sampled_output_lens_before_commit = [
                    item.state.num_output_tokens for item in sampled_items
                ]

                if self.worker.has_drafter:
                    if any(item.scheduled_spec_token_ids for item in sampled_items):
                        num_target_verify_steps += 1
                    max_draft_tokens_by_sampled_seq = [
                        max(
                            0,
                            item.state.request.max_new_tokens
                            - (item.state.num_output_tokens + len(tokens))
                            - 1,
                        )
                        for item, tokens in zip(
                            sampled_items, step_exec.sampled_token_ids
                        )
                    ]
                    with (
                        self.worker.profile_range("phase:draft")
                        if should_profile
                        else _NULL_CONTEXT
                    ):
                        proposal = self.worker.propose_draft_tokens(
                            step_exec.seq_inputs,
                            step_exec.sampled_token_ids,
                            max_draft_tokens_by_sampled_seq=(
                                max_draft_tokens_by_sampled_seq
                            ),
                            block_table_update=step_exec.block_table_update,
                            eos_token_id=eos_token_id if stop_on_eos else None,
                            should_populate_prefix_cache=(
                                self._paged_cache_config.is_prefix_caching_enabled
                            ),
                        )
                    draft_model_ms = proposal.draft_model_ms
                    draft_prepare_ms = proposal.draft_prepare_ms
                    total_draft_model_ms += draft_model_ms
                    total_draft_prepare_ms += draft_prepare_ms
                    num_draft_forward_steps += proposal.num_forward_steps
                    draft_token_ids = proposal.draft_tokens_by_sampled_seq
                if should_profile:
                    self.worker.step_profile()

                # 5. 统一推进逻辑时钟并写回本步产出（Token 追加、EOS/预算判定、
                #    草稿回填与块回收）
                total_model_ms = step_exec.model_ms + draft_model_ms
                total_cache_ms = step_exec.cache_ms + draft_prepare_ms
                total_step_ms = total_model_ms + total_cache_ms
                clock_ms += total_step_ms
                update_start = time.perf_counter()
                finished = self.scheduler.commit_step(
                    output,
                    step_exec.sampled_token_ids,
                    clock_ms,
                    eos_token_id,
                    stop_on_eos,
                    draft_token_ids=draft_token_ids,
                    kv_connector_output=kv_out,
                )
                scheduler_ms = (
                    pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
                )
                pending_scheduler_ms = 0.0

                step_idx = len(events)
                num_generated_tokens = 0
                step_logits_iter = (
                    iter(step_exec.step_logits)
                    if step_exec.step_logits is not None
                    else None
                )
                for item, output_len_before_commit, sampled_tokens in zip(
                    sampled_items,
                    sampled_output_lens_before_commit,
                    step_exec.sampled_token_ids,
                ):
                    emitted = tuple(
                        item.state.output_token_ids[output_len_before_commit:]
                    )
                    num_generated_tokens += len(emitted)
                    if (
                        all_step_logits_by_request_idx is not None
                        and step_logits_iter is not None
                    ):
                        logits_request_idx, item_logits = next(step_logits_iter)
                        assert logits_request_idx == item.state.request.request_idx
                        all_step_logits_by_request_idx[logits_request_idx].append(
                            item_logits[: len(emitted)]
                        )
                    if self.worker.has_drafter and item.scheduled_spec_token_ids:
                        num_accepted = min(len(sampled_tokens) - 1, len(emitted))
                        request_verify_events.append(
                            RequestVerifyEvent(
                                step_idx=step_idx,
                                request_idx=item.state.request.request_idx,
                                draft_token_ids=item.scheduled_spec_token_ids,
                                emitted_token_ids=emitted,
                                num_accepted_tokens=num_accepted,
                            )
                        )

                if not self.scheduler.running_queue:
                    retired_batch_slots = self.scheduler.flush_retired_batch_slots()
                    if retired_batch_slots:
                        self.worker.retire_batch_slots(retired_batch_slots)
                    if not self.scheduler.has_unfinished_requests:
                        self._assert_idle_blocks_released()

                events.append(
                    ScheduleEvent(
                        phase=output.phase,
                        admitted_request_ids=output.admitted_request_ids,
                        finished_request_ids=tuple(
                            s.request.request_idx for s in finished
                        ),
                        physical_batch_size=step_exec.physical_batch_size,
                        num_scheduled_requests=len(output.scheduled_items),
                        num_active_requests=num_active_requests,
                        num_generated_tokens=num_generated_tokens,
                        num_scheduled_tokens=output.num_scheduled_tokens,
                        step_ms=total_step_ms,
                        model_ms=total_model_ms,
                        cache_management_ms=total_cache_ms,
                        scheduler_ms=scheduler_ms,
                        live_kv_cache_bytes=step_exec.live_kv_cache_bytes,
                        kv_cache_pool_bytes=step_exec.kv_cache_pool_bytes,
                        cache_realign_moved_bytes=0,
                        accessed_kv_cache_tokens=step_exec.accessed_kv_cache_tokens,
                        is_oversize_prefill=output.is_oversize_prefill,
                        num_prefill_chunks=output.num_prefill_chunks,
                        num_prefill_tokens=output.num_prefill_tokens,
                        host_submit_ms=step_exec.host_submit_ms,
                        preempted_request_ids=output.preempted_request_ids,
                        num_recomputed_tokens=output.num_recomputed_tokens,
                        cudagraph_mode=step_exec.executed_cudagraph_mode,
                        cudagraph_actual_tokens=step_exec.cudagraph_actual_tokens,
                        cudagraph_bucket_tokens=step_exec.cudagraph_bucket_tokens,
                        decode_num_splits=step_exec.decode_num_splits,
                        draft_model_ms=draft_model_ms,
                    )
                )

            drain_out = self.worker.drain_kv_transfers()
            if drain_out is not None:
                total_load_transfer_ms += drain_out.load_transfer_ms
                total_store_transfer_ms += drain_out.store_transfer_ms
                total_transfer_wait_ms += drain_out.wait_ms
                if drain_out.has_finished_jobs:
                    self.scheduler.apply_kv_transfer_completions(drain_out)
            retired_batch_slots = self.scheduler.flush_retired_batch_slots()
            if retired_batch_slots:
                self.worker.retire_batch_slots(retired_batch_slots)
            self._assert_idle_blocks_released()
            synchronize(self.device)
            e2e_wall_ms = (time.perf_counter() - wall_start) * 1000.0
        finally:
            if should_profile:
                self.worker.stop_profile()

        first_token_logits = (
            tuple(
                first_token_logits_by_request_idx[state.request.request_idx]
                for state in states
            )
            if first_token_logits_by_request_idx is not None
            else None
        )
        all_step_logits = (
            tuple(
                torch.cat(
                    all_step_logits_by_request_idx[state.request.request_idx], dim=0
                )
                for state in states
            )
            if all_step_logits_by_request_idx is not None
            else None
        )
        speculative_config = self.engine_config.speculative_config
        speculative_metrics = (
            build_speculative_metrics(
                num_speculative_tokens=speculative_config.num_speculative_tokens,
                request_verify_events=request_verify_events,
                num_draft_forward_steps=num_draft_forward_steps,
                num_target_verify_steps=num_target_verify_steps,
                draft_model_ms=total_draft_model_ms,
                draft_prepare_ms=total_draft_prepare_ms,
                draft_kv_cache_pool_bytes=self.pool_specs.draft_total_bytes,
            )
            if speculative_config is not None
            else None
        )
        offloading_metrics = self._collect_offloading_metrics(
            total_prompt_tokens=sum(state.request.prompt_len for state in states),
            store_transfer_ms=total_store_transfer_ms,
            load_transfer_ms=total_load_transfer_ms,
            transfer_wait_ms=total_transfer_wait_ms,
            num_overlapped_steps=num_overlapped_steps,
        )

        return summarize_schedule(
            self.engine_config.batching_method,
            states,
            events,
            self.layout.max_running_requests,
            *peak_memory_mb(self.device),
            baseline_mb=self.baseline_mb,
            e2e_wall_ms=e2e_wall_ms,
            is_cuda=self.device.type == "cuda",
            kv_cache_config=self._paged_cache_config,
            paged_cache_profile=self._collect_paged_cache_profile(),
            cudagraph_capture_profile=self.cudagraph_capture_profile,
            op_breakdown=(
                self.worker.get_latency_breakdown() if should_profile else None
            ),
            first_token_logits=first_token_logits,
            all_step_logits=all_step_logits,
            speculative_metrics=speculative_metrics,
            offloading_metrics=offloading_metrics,
        )

    def close(self) -> None:
        """确定性释放引擎持有的运行期与诊断资源（显存快照与 Worker），幂等。"""
        if self._is_closed:
            return
        self._is_closed = True
        if hasattr(self, "snapshot_tracker"):
            self.snapshot_tracker.stop()
        if hasattr(self, "worker"):
            self.worker.close()

    def __enter__(self) -> EngineCore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_is_closed"):
            self.close()
