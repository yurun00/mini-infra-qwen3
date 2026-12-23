"""现代主干推理引擎核心（EngineCore，归属 ② engine 协调层）。

直接编排 Control Plane（KVCacheManager + IterationScheduler）与
Data Plane（PagedRunner），驱动「外部到达 → 迭代调度 → 统一单步前向 → 状态回写与块回收」主
循环，
并管理显存基线、分阶段快照与性能指标聚合。

本模块仅向 PagedRunner 下发 num_blocks 并持有其返回的纯元数据 PagedBlockPoolSpec，
严禁接触 PagedBlockCache 或任何物理 KV 张量。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from types import TracebackType
from typing import NamedTuple

import torch

from mini_infra.core import (
    BaseIterationScheduler,
    BatchingMethod,
    IterationScheduler,
    KVCacheManager,
    PagedCacheConfig,
    Request,
    SchedulePhase,
    SchedulerConfig,
    SchedulerOutput,
    SpeculativeConfig,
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
    PagedCacheProfile,
    RequestVerifyEvent,
    ScheduleEvent,
    build_speculative_metrics,
    summarize_schedule,
)
from mini_infra.engine.results import ScheduleResult
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import (
    MemorySnapshotTracker,
    ProfilerConfig,
)
from mini_infra.worker import (
    BlockTableUpdate,
    CudaGraphMode,
    PagedRunner,
    SeqInput,
    WorkerResourcePool,
)

__all__ = ["EngineCore"]

_NULL_CONTEXT: AbstractContextManager[None] = nullcontext()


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
    first_token_logits: list[tuple[int, torch.Tensor]] | None = None


class EngineCore:
    """Paged KV Cache 主干引擎核心：串联 IterationScheduler 与 PagedRunner 的统一编
    排器。"""

    def __init__(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
        num_blocks: int,
        max_blocks_per_req: int,
        max_running_requests: int,
        paged_cache_config: PagedCacheConfig,
        scheduler_config: SchedulerConfig,
        batching_method: BatchingMethod = BatchingMethod.CONTINUOUS,
        *,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
        scheduler_factory: Callable[[KVCacheManager], BaseIterationScheduler]
        | None = None,
        profiler_config: ProfilerConfig | None = None,
        speculative_config: SpeculativeConfig | None = None,
        resource_pool: WorkerResourcePool | None = None,
    ) -> None:
        """纯配置驱动构造 EngineCore：将 Target/Draft 模型加载与生命周期完全下沉至
        Worker（PagedRunner 构造即经 WorkerResourcePool 加载权重）。

        model_config: 目标模型描述（ID/路径、revision、dtype）；
        device: 运行设备；
        num_blocks: physical block pool 大小（含 null block）；
        max_blocks_per_req: 单请求生命周期内最多持有的 logical block 数
        （<= num_blocks - 1），决定 InputBatch block table 列宽，亦即 padded decode
        CUDA Graph 的静态 block table 宽度；
        cudagraph_mode: CUDA Graph 录制与重放模式（none / full-decode / piecewise /
        full-and-piecewise；非 none 时在初始化末尾录制，录制耗时不计入 run() 的墙钟）；
        scheduler_factory: 可选调度器工厂（接收本引擎创建的 KVCacheManager 返回
        BaseIterationScheduler；None 时默认构造主干 IterationScheduler，供薄路由按配置
        注入 legacy 或自定义调度器而不耦合子类构造签名）；
        profiler_config: 可选步级 Profiler 配置（None 时注入 NULL_PROFILER，运行期零开销；
        录制阶段保持未启动，仅在 run() 调度步期间按 delay_steps / max_steps 窗口采样）；
        speculative_config: 可选 Speculative Decoding 配置（启用时须指定
        speculative_config.model，由 Worker 按配置自行加载 Draft 权重）。
        """
        if speculative_config is not None and scheduler_factory is not None:
            raise ValueError(
                "speculative decoding 仅支持主干 IterationScheduler，"
                "不可注入自定义 scheduler_factory"
            )
        draft_model_config: ModelConfig | None = None
        if speculative_config is not None:
            if speculative_config.model is None:
                raise ValueError(
                    "纯配置 EngineCore 启用 speculative_config 时必须指定 "
                    "speculative_config.model"
                )
            draft_model_config = ModelConfig(
                speculative_config.model,
                revision=speculative_config.revision,
                dtype=model_config.dtype,
            )
        runner = PagedRunner(
            model_config,
            device,
            paged_cache_config.block_size,
            pad_token_id,
            attention_backend,
            cudagraph_mode=cudagraph_mode,
            speculative_method=(
                speculative_config.method if speculative_config is not None else None
            ),
            num_speculative_tokens=(
                speculative_config.num_speculative_tokens
                if speculative_config is not None
                else None
            ),
            draft_model_config=draft_model_config,
            profiler_config=profiler_config,
            resource_pool=resource_pool,
        )
        self._init_runtime(
            runner=runner,
            num_blocks=num_blocks,
            max_blocks_per_req=max_blocks_per_req,
            max_running_requests=max_running_requests,
            paged_cache_config=paged_cache_config,
            scheduler_config=scheduler_config,
            batching_method=batching_method,
            scheduler_factory=scheduler_factory,
            speculative_config=speculative_config,
        )

    @classmethod
    def from_models(
        cls,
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
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
        scheduler_factory: Callable[[KVCacheManager], BaseIterationScheduler]
        | None = None,
        profiler_config: ProfilerConfig | None = None,
        draft_model: torch.nn.Module | None = None,
        speculative_config: SpeculativeConfig | None = None,
    ) -> EngineCore:
        """Test-only / legacy-bridge：直接绑定内存中已加载的 Target（与可选 Draft）
        模型。"""
        if (draft_model is None) != (speculative_config is None):
            raise ValueError("draft_model 与 speculative_config 必须同时提供或同时省略")
        if speculative_config is not None and scheduler_factory is not None:
            raise ValueError(
                "speculative decoding 仅支持主干 IterationScheduler，"
                "不可注入自定义 scheduler_factory"
            )
        runner = PagedRunner.from_models(
            model,
            paged_cache_config.block_size,
            pad_token_id,
            attention_backend,
            cudagraph_mode=cudagraph_mode,
            draft_model=draft_model,
            num_speculative_tokens=(
                speculative_config.num_speculative_tokens
                if speculative_config is not None
                else None
            ),
            profiler_config=profiler_config,
        )
        obj = cls.__new__(cls)
        obj._init_runtime(
            runner=runner,
            num_blocks=num_blocks,
            max_blocks_per_req=max_blocks_per_req,
            max_running_requests=max_running_requests,
            paged_cache_config=paged_cache_config,
            scheduler_config=scheduler_config,
            batching_method=batching_method,
            scheduler_factory=scheduler_factory,
            speculative_config=speculative_config,
        )
        return obj

    def _init_runtime(
        self,
        *,
        runner: PagedRunner,
        num_blocks: int,
        max_blocks_per_req: int,
        max_running_requests: int,
        paged_cache_config: PagedCacheConfig,
        scheduler_config: SchedulerConfig,
        batching_method: BatchingMethod,
        scheduler_factory: Callable[[KVCacheManager], BaseIterationScheduler] | None,
        speculative_config: SpeculativeConfig | None,
    ) -> None:
        self._is_closed = False
        self.runner = runner
        self.device = runner.device
        self.num_blocks = num_blocks
        self.max_blocks_per_req = max_blocks_per_req
        self.max_running_requests = max_running_requests
        self.batching_method = batching_method
        self.paged_cache_config = paged_cache_config
        self.speculative_config = speculative_config

        synchronize(self.device)
        self.baseline_mb = allocated_memory_mb(self.device)
        reset_peak_memory(self.device)
        self.snapshot_tracker = MemorySnapshotTracker(device=self.device)
        self.snapshot_tracker.start()

        self.kv_cache_manager = KVCacheManager(
            paged_cache_config.block_size,
            num_blocks,
            is_prefix_caching_enabled=paged_cache_config.is_prefix_caching_enabled,
        )
        num_speculative_tokens = (
            speculative_config.num_speculative_tokens
            if speculative_config is not None
            else 0
        )
        self.scheduler: BaseIterationScheduler = (
            scheduler_factory(self.kv_cache_manager)
            if scheduler_factory is not None
            else IterationScheduler(
                scheduler_config.with_max_running_requests(max_running_requests),
                batching_method,
                self.kv_cache_manager,
                num_speculative_tokens=num_speculative_tokens,
            )
        )
        max_step_tokens = self.scheduler.max_step_tokens(
            num_blocks, paged_cache_config.block_size
        )
        self.runner.initialize_input_batch(
            max_blocks_per_req,
            max_num_reqs=max_running_requests,
            max_num_tokens=max_step_tokens,
        )
        self.snapshot_tracker.record_stage("00_paged_before_pool_init")
        self.pool_specs = self.runner.initialize_kv_cache(num_blocks)
        self.snapshot_tracker.record_stage("01_paged_pool_allocated")
        self.cudagraph_capture_profile: CudaGraphCaptureProfile | None = None
        if self.runner.cudagraph_mode is not CudaGraphMode.NONE:
            self.cudagraph_capture_profile = self.runner.capture_model()
            self.snapshot_tracker.record_stage("01b_paged_cudagraph_captured")

    def _execute_step(
        self,
        output: SchedulerOutput,
        *,
        should_capture_first_token_logits: bool = False,
    ) -> _StepExecution:
        """消费单步 SchedulerOutput 的统一 scheduled_items 与增量 diff，经 PagedRunner 有
        状态 InputBatch 执行。

        支持纯 PREFILL、纯 DECODE、抢占重算与 ragged-batch 的 P+D 混批（MIXED）：前导
        Decode 项在前、
        Prefill / Chunk / 重算项在后，与 SchedulerOutput.scheduled_items 及 commit_step 次
        序严格一致。
        """
        seq_inputs: list[SeqInput] = []
        draft_tokens_by_batch_slot: dict[int, tuple[int, ...]] = {}
        accessed_kv_cache_tokens = 0
        has_first_token_completion = False
        for item in output.scheduled_items:
            state = item.state
            assert state.batch_slot_idx is not None
            if item.scheduled_spec_token_ids:
                token_ids: Sequence[int] = (
                    state.all_token_ids[item.start],
                    *item.scheduled_spec_token_ids,
                )
                if self.runner.has_drafter:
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
            if item.should_sample and state.first_token_ms is None:
                has_first_token_completion = True
        should_capture = should_capture_first_token_logits and has_first_token_completion

        block_table_update = BlockTableUpdate(
            new_blocks_by_batch_slot=output.new_blocks_by_batch_slot,
            retired_batch_slots=output.retired_batch_slots,
            truncated_blocks_by_batch_slot=output.truncated_blocks_by_batch_slot,
        )
        step_out = self.runner.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            draft_tokens_by_batch_slot=(
                draft_tokens_by_batch_slot if self.runner.has_drafter else None
            ),
            should_capture_logits=should_capture,
        )
        if output.phase is SchedulePhase.DECODE:
            stage_name = "03_paged_decode_step"
        elif output.phase is SchedulePhase.MIXED:
            stage_name = "02_paged_mixed_step"
        else:
            stage_name = "02_paged_prefill_step"
        self.snapshot_tracker.record_stage(stage_name, dump=False)
        # captured_logits 按 logits_indices 展平排列（Verify 项占 1 + k 行，Prefill
        # 尾块占 1 行）：按 num_sampled_tokens 累加偏移定位首次 Prefill 完成的首 Token
        # Logits，重算完成不覆写。
        first_token_logits: list[tuple[int, torch.Tensor]] | None = None
        if step_out.captured_logits is not None:
            first_token_logits = []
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
                logits_row_idx += num_sampled
        if self.runner.has_drafter:
            assert step_out.sampled_token_ids is not None
            sampled_token_ids = step_out.sampled_token_ids
        else:
            sampled_token_ids = tuple((token_id,) for token_id in step_out.next_tokens)
        return _StepExecution(
            seq_inputs=seq_inputs,
            block_table_update=block_table_update,
            sampled_token_ids=sampled_token_ids,
            model_ms=step_out.model_ms,
            cache_ms=step_out.prepare_ms,
            host_submit_ms=step_out.host_submit_ms,
            physical_batch_size=len(seq_inputs),
            live_kv_cache_bytes=self.kv_cache_manager.num_used_blocks
            * self.pool_specs.total_bytes_per_block,
            kv_cache_pool_bytes=self.pool_specs.total_bytes,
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
            block_size=self.pool_specs.target.block_size,
            bytes_per_block=self.pool_specs.target.bytes_per_block,
            num_blocks=self.pool_specs.target.num_blocks,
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
            or self.kv_cache_manager.num_used_blocks != 0
        ):
            raise RuntimeError(
                "EngineCore 仍存在未完成请求或未释放物理块，无法开启新一轮 run()"
            )
        block_size = self.paged_cache_config.block_size
        largest_request_blocks = max(
            num_blocks_for_tokens(req.prompt_len + req.max_new_tokens - 1, block_size)
            for req in requests
        )
        if largest_request_blocks > self.max_blocks_per_req:
            raise ValueError(
                f"单请求所需物理块数 ({largest_request_blocks}) 超过常驻 EngineCore "
                f"上限 max_blocks_per_req={self.max_blocks_per_req}"
            )

        states, arrival_queue, clock_ms = prepare_schedule(
            requests, self.max_running_requests
        )
        self.scheduler.reset()
        self.kv_cache_manager.reset_stats()
        if should_reset_prefix_cache:
            self.kv_cache_manager.reset_prefix_cache()
        self.runner.clear_batch()
        synchronize(self.device)
        reset_peak_memory(self.device)
        events: list[ScheduleEvent] = []
        first_token_logits_by_request_idx: dict[int, torch.Tensor] | None = (
            {} if should_capture_first_token_logits else None
        )
        pending_scheduler_ms = 0.0
        request_verify_events: list[RequestVerifyEvent] = []
        num_draft_forward_steps = 0
        num_target_verify_steps = 0
        total_draft_model_ms = 0.0
        total_draft_prepare_ms = 0.0

        if should_profile:
            self.runner.start_profile()
        try:
            wall_start = time.perf_counter()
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

                # 3. 执行单步 Target 前向（活跃 CUDA/NVTX 剖析窗口内打步级 phase:* 标签）
                num_active_requests = len(self.scheduler.running_queue)
                with (
                    self.runner.profile_range(f"phase:{output.phase.value}")
                    if should_profile
                    else _NULL_CONTEXT
                ):
                    step_exec = self._execute_step(
                        output,
                        should_capture_first_token_logits=should_capture_first_token_logits,
                    )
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

                if self.runner.has_drafter:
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
                        self.runner.profile_range("phase:draft")
                        if should_profile
                        else _NULL_CONTEXT
                    ):
                        proposal = self.runner.propose_draft_tokens(
                            step_exec.seq_inputs,
                            step_exec.sampled_token_ids,
                            max_draft_tokens_by_sampled_seq=(
                                max_draft_tokens_by_sampled_seq
                            ),
                            block_table_update=step_exec.block_table_update,
                            eos_token_id=eos_token_id if stop_on_eos else None,
                            should_populate_prefix_cache=(
                                self.paged_cache_config.is_prefix_caching_enabled
                            ),
                        )
                    draft_model_ms = proposal.draft_model_ms
                    draft_prepare_ms = proposal.draft_prepare_ms
                    total_draft_model_ms += draft_model_ms
                    total_draft_prepare_ms += draft_prepare_ms
                    num_draft_forward_steps += proposal.num_forward_steps
                    draft_token_ids = proposal.draft_tokens_by_sampled_seq
                if should_profile:
                    self.runner.step_profile()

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
                )
                scheduler_ms = (
                    pending_scheduler_ms + (time.perf_counter() - update_start) * 1000.0
                )
                pending_scheduler_ms = 0.0

                step_idx = len(events)
                num_generated_tokens = 0
                for item, output_len_before_commit, sampled_tokens in zip(
                    sampled_items,
                    sampled_output_lens_before_commit,
                    step_exec.sampled_token_ids,
                ):
                    emitted = tuple(
                        item.state.output_token_ids[output_len_before_commit:]
                    )
                    num_generated_tokens += len(emitted)
                    if self.runner.has_drafter and item.scheduled_spec_token_ids:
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
                        self.runner.retire_batch_slots(retired_batch_slots)
                    self._assert_idle_blocks_released()

                events.append(
                    ScheduleEvent(
                        phase=output.phase,
                        admitted_request_ids=output.admitted_request_ids,
                        finished_request_ids=tuple(
                            s.request.request_idx for s in finished
                        ),
                        physical_batch_size=step_exec.physical_batch_size,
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
                    )
                )

            synchronize(self.device)
            e2e_wall_ms = (time.perf_counter() - wall_start) * 1000.0
        finally:
            if should_profile:
                self.runner.stop_profile()

        first_token_logits = (
            tuple(
                first_token_logits_by_request_idx[state.request.request_idx]
                for state in states
            )
            if first_token_logits_by_request_idx is not None
            else None
        )
        speculative_metrics = (
            build_speculative_metrics(
                num_speculative_tokens=self.speculative_config.num_speculative_tokens,
                request_verify_events=request_verify_events,
                num_draft_forward_steps=num_draft_forward_steps,
                num_target_verify_steps=num_target_verify_steps,
                draft_model_ms=total_draft_model_ms,
                draft_prepare_ms=total_draft_prepare_ms,
                draft_kv_cache_pool_bytes=self.pool_specs.draft_total_bytes,
            )
            if self.speculative_config is not None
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
            op_breakdown=(
                self.runner.get_latency_breakdown() if should_profile else None
            ),
            first_token_logits=first_token_logits,
            speculative_metrics=speculative_metrics,
        )

    def close(self) -> None:
        """确定性释放引擎持有的运行期与诊断资源（显存快照与 Worker Runner），幂等。"""
        if self._is_closed:
            return
        self._is_closed = True
        if hasattr(self, "snapshot_tracker"):
            self.snapshot_tracker.stop()
        if hasattr(self, "runner"):
            self.runner.close()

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
