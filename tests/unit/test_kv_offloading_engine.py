"""Phase 3 端到端 CPU 单元测试：EngineCore 单趟主循环、sync_load/async_load 重叠、
delay free blocks 防虚假抢占、recompute 后 L2 恢复、全步 Logits Parity 与旁路指标聚合。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import pytest
import torch

from mini_infra.bench.cases import CaseKey, SyntheticPrompts, WorkloadProfile
from mini_infra.bench.efficiency import (
    EfficiencyMetrics,
    HardwarePeakSpecs,
    ModelCostProfile,
)
from mini_infra.bench.result import (
    OffloadingMetricsRecord,
    SchedulerCaseRecord,
)
from mini_infra.bench.scheduler.results import SchedulerCaseResult
from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    EngineConfig,
    KVOffloadingConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    Request,
    make_requests,
)
from mini_infra.core.legacy import PhaseExclusiveIterationScheduler
from mini_infra.engine import (
    EngineCore,
    EngineLayout,
    OffloadingMetrics,
    ScheduleResult,
    create_engine_core,
    run_scheduler,
)
from mini_infra.kv_transfer import (
    KVConnectorMetadata,
    KVConnectorOutput,
)
from mini_infra.model import ModelConfig
from mini_infra.profiling import MemorySnapshotTracker
from mini_infra.verification.numerics import (
    FLOAT32_LOGITS_ATOL,
    first_token_logit_errors,
    logits_abs_error,
)
from mini_infra.worker import KVConnectorWorker


@dataclass
class _HeldJob:
    job_id: int
    num_blocks: int
    remaining_polls: int
    transfer_ms: float
    submit_ms: float


class _StepDelayedKVConnectorWorker(KVConnectorWorker):
    """测试专用 KVConnectorWorker 装饰器：透传真实张量拷贝，按步数确定性延迟异步完成回报。

    - `sync_load`（`is_async=False`）恒当步直接放行；
    - `async_load` / `store` 可分别配置扣留轮数；当步新吸收的作业从下一步才开始倒数，
      遇到 0-token 空步（`should_wait_if_idle=True`）时立即推进最早在途作业并回报
      `synthetic_wait_ms`。
    """

    def __init__(
        self,
        inner: KVConnectorWorker,
        *,
        async_load_delay_polls: int = 0,
        store_delay_polls: int = 0,
        synthetic_wait_ms: float = 1.25,
    ) -> None:
        self._inner = inner
        self._async_load_delay_polls = async_load_delay_polls
        self._store_delay_polls = store_delay_polls
        self._synthetic_wait_ms = synthetic_wait_ms
        self._load_meta: dict[int, tuple[int, bool]] = {}
        self._store_blocks: dict[int, int] = {}
        self._held_loads: deque[_HeldJob] = deque()
        self._held_stores: deque[_HeldJob] = deque()
        self.num_idle_waits = 0

    @property
    def transfer_backend(self) -> str:
        return self._inner.transfer_backend

    def bind_connector_metadata(self, metadata: KVConnectorMetadata) -> None:
        for load_job in metadata.load_jobs:
            self._load_meta[load_job.job_id] = (
                len(load_job.gpu_block_ids),
                load_job.is_async,
            )
        for store_job in metadata.store_jobs:
            self._store_blocks[store_job.job_id] = len(store_job.gpu_block_ids)
        self._inner.bind_connector_metadata(metadata)

    def clear_connector_metadata(self) -> None:
        self._inner.clear_connector_metadata()

    def start_load_kv(self, *, should_defer_async: bool = False) -> None:
        self._inner.start_load_kv(should_defer_async=should_defer_async)

    def flush_deferred_async_loads(self) -> None:
        self._inner.flush_deferred_async_loads()

    def start_save_kv(self) -> None:
        self._inner.start_save_kv()

    def _drain_matured(
        self, queue: deque[_HeldJob]
    ) -> tuple[list[int], float, float, int]:
        job_ids: list[int] = []
        transfer_ms = 0.0
        submit_ms = 0.0
        num_blocks = 0
        while queue and queue[0].remaining_polls <= 0:
            head = queue.popleft()
            job_ids.append(head.job_id)
            transfer_ms += head.transfer_ms
            submit_ms += head.submit_ms
            num_blocks += head.num_blocks
        return job_ids, transfer_ms, submit_ms, num_blocks

    def get_finished(self, *, should_wait_if_idle: bool = False) -> KVConnectorOutput:
        # 先让前序步骤扣留的作业推进 1 步倒计时
        for item in self._held_loads:
            item.remaining_polls -= 1
        for item in self._held_stores:
            item.remaining_polls -= 1

        inner_out = self._inner.get_finished(should_wait_if_idle=False)

        finished_loads: list[int] = []
        load_ms = 0.0
        load_submit_ms = 0.0
        loaded_blocks = 0
        finished_stores: list[int] = []
        store_ms = 0.0
        store_submit_ms = 0.0
        stored_blocks = 0

        # 回收前序到期的异步作业（FIFO）
        matured_loads, m_load_ms, m_load_submit_ms, m_loaded = self._drain_matured(
            self._held_loads
        )
        finished_loads.extend(matured_loads)
        load_ms += m_load_ms
        load_submit_ms += m_load_submit_ms
        loaded_blocks += m_loaded

        matured_stores, m_store_ms, m_store_submit_ms, m_stored = self._drain_matured(
            self._held_stores
        )
        finished_stores.extend(matured_stores)
        store_ms += m_store_ms
        store_submit_ms += m_store_submit_ms
        stored_blocks += m_stored

        # 吸收本步内层完成回报：sync_load 立即回报，异步按配置扣留
        num_inner_loads = len(inner_out.finished_load_job_ids)
        per_load_ms = (
            inner_out.load_transfer_ms / num_inner_loads if num_inner_loads else 0.0
        )
        per_load_submit_ms = (
            inner_out.load_submit_ms / num_inner_loads if num_inner_loads else 0.0
        )
        for job_id in inner_out.finished_load_job_ids:
            num_blocks, is_async = self._load_meta.pop(job_id)
            if not is_async or self._async_load_delay_polls == 0:
                finished_loads.append(job_id)
                load_ms += per_load_ms
                load_submit_ms += per_load_submit_ms
                loaded_blocks += num_blocks
            else:
                self._held_loads.append(
                    _HeldJob(
                        job_id=job_id,
                        num_blocks=num_blocks,
                        remaining_polls=self._async_load_delay_polls,
                        transfer_ms=per_load_ms,
                        submit_ms=per_load_submit_ms,
                    )
                )

        num_inner_stores = len(inner_out.finished_store_job_ids)
        per_store_ms = (
            inner_out.store_transfer_ms / num_inner_stores if num_inner_stores else 0.0
        )
        per_store_submit_ms = (
            inner_out.store_submit_ms / num_inner_stores if num_inner_stores else 0.0
        )
        for job_id in inner_out.finished_store_job_ids:
            num_blocks = self._store_blocks.pop(job_id)
            if self._store_delay_polls == 0:
                finished_stores.append(job_id)
                store_ms += per_store_ms
                store_submit_ms += per_store_submit_ms
                stored_blocks += num_blocks
            else:
                self._held_stores.append(
                    _HeldJob(
                        job_id=job_id,
                        num_blocks=num_blocks,
                        remaining_polls=self._store_delay_polls,
                        transfer_ms=per_store_ms,
                        submit_ms=per_store_submit_ms,
                    )
                )

        wait_ms = inner_out.wait_ms
        if (
            should_wait_if_idle
            and not finished_loads
            and not finished_stores
            and (self._held_loads or self._held_stores)
        ):
            self.num_idle_waits += 1
            wait_ms += self._synthetic_wait_ms
            pick_load = bool(self._held_loads) and (
                not self._held_stores
                or self._held_loads[0].job_id <= self._held_stores[0].job_id
            )
            if pick_load:
                head = self._held_loads.popleft()
                finished_loads.append(head.job_id)
                load_ms += head.transfer_ms
                load_submit_ms += head.submit_ms
                loaded_blocks += head.num_blocks
            else:
                head = self._held_stores.popleft()
                finished_stores.append(head.job_id)
                store_ms += head.transfer_ms
                store_submit_ms += head.submit_ms
                stored_blocks += head.num_blocks

        return KVConnectorOutput(
            finished_load_job_ids=tuple(finished_loads),
            finished_store_job_ids=tuple(finished_stores),
            load_transfer_ms=load_ms,
            store_transfer_ms=store_ms,
            loaded_blocks=loaded_blocks,
            stored_blocks=stored_blocks,
            wait_ms=wait_ms,
            load_submit_ms=load_submit_ms,
            store_submit_ms=store_submit_ms,
        )

    def wait_for_all_transfers(self) -> KVConnectorOutput:
        inner_out = self._inner.wait_for_all_transfers()
        finished_loads = list(inner_out.finished_load_job_ids)
        load_ms = inner_out.load_transfer_ms
        load_submit_ms = inner_out.load_submit_ms
        loaded_blocks = inner_out.loaded_blocks
        for job_id in inner_out.finished_load_job_ids:
            self._load_meta.pop(job_id, None)
        while self._held_loads:
            head = self._held_loads.popleft()
            finished_loads.append(head.job_id)
            load_ms += head.transfer_ms
            load_submit_ms += head.submit_ms
            loaded_blocks += head.num_blocks

        finished_stores = list(inner_out.finished_store_job_ids)
        store_ms = inner_out.store_transfer_ms
        store_submit_ms = inner_out.store_submit_ms
        stored_blocks = inner_out.stored_blocks
        for job_id in inner_out.finished_store_job_ids:
            self._store_blocks.pop(job_id, None)
        while self._held_stores:
            head = self._held_stores.popleft()
            finished_stores.append(head.job_id)
            store_ms += head.transfer_ms
            store_submit_ms += head.submit_ms
            stored_blocks += head.num_blocks

        return KVConnectorOutput(
            finished_load_job_ids=tuple(finished_loads),
            finished_store_job_ids=tuple(finished_stores),
            load_transfer_ms=load_ms,
            store_transfer_ms=store_ms,
            loaded_blocks=loaded_blocks,
            stored_blocks=stored_blocks,
            wait_ms=inner_out.wait_ms,
            load_submit_ms=load_submit_ms,
            store_submit_ms=store_submit_ms,
        )

    def close(self) -> None:
        self._held_loads.clear()
        self._held_stores.clear()
        self._inner.close()


def _assert_all_step_logits_parity(
    reference: ScheduleResult,
    candidate: ScheduleResult,
    *,
    atol: float = FLOAT32_LOGITS_ATOL,
) -> None:
    """断言两次调度的逐请求 Token、首 Token Logits 与全步 Logits 均严格等价。"""
    assert [s.token_ids for s in candidate.sequences] == [
        s.token_ids for s in reference.sequences
    ]
    first_errs = first_token_logit_errors(reference, candidate)
    assert max(first_errs.values()) <= atol

    assert reference.all_step_logits is not None
    assert candidate.all_step_logits is not None
    assert len(reference.all_step_logits) == len(candidate.all_step_logits)
    for seq, ref_all, cand_all, cand_first in zip(
        candidate.sequences,
        reference.all_step_logits,
        candidate.all_step_logits,
        candidate.first_token_logits or (),
    ):
        assert cand_all.device.type == "cpu"
        assert cand_all.dtype is torch.float32
        assert cand_all.shape[0] == seq.output_len
        assert torch.equal(cand_all[0], cand_first)
        max_err, _ = logits_abs_error(ref_all, cand_all)
        assert max_err <= atol


def _make_offload_engine_config(
    *,
    block_size: int = 4,
    num_blocks: int | None = None,
    max_running_requests: int = 2,
    token_budget: int = 32,
    num_cpu_blocks: int | None = 16,
    sync_load_max_blocks: int = 0,
) -> EngineConfig:
    return EngineConfig(
        kv_cache_config=PagedCacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            is_prefix_caching_enabled=True,
        ),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(
            max_running_requests=max_running_requests,
            batching_policy=RaggedBatchConfig(token_budget),
        ),
        kv_offloading_config=(
            KVOffloadingConfig(
                num_cpu_blocks=num_cpu_blocks,
                sync_load_max_blocks=sync_load_max_blocks,
            )
            if num_cpu_blocks is not None
            else None
        ),
    )


def test_engine_offloading_sync_load_fast_path_all_step_logits_parity(
    diverse_model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空闲 GPU 下 L1 淘汰 -> L2 命中走 sync_load 1 步快路径：全步 Logits 与大池基线严格
    等价，指标完整且不污染计算事件。"""
    shared_prefix = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # 3 个整块（block_size=4）
    # 21 tokens + max_new=3 -> 23 KV tokens -> 6 块，足以把 6 个可分配 GPU 块全部洗空
    evictor_prompt = list(range(20, 41))
    requests = make_requests(
        [
            [*shared_prefix, 18, 19],
            evictor_prompt,
            [*shared_prefix, 22, 24],
        ],
        max_new_tokens=[3, 3, 4],
        arrival_times_ms=[0.0, 5000.0, 10000.0],
    )

    baseline_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=32,
        max_running_requests=1,
        token_budget=32,
        num_cpu_blocks=None,
    )
    # 6 个可分配物理块（含 block 0 共 7 块）：请求 1（6 块）会把请求 0 的 3 个 GPU L1
    # 满块全部挤出，确保请求 2 仅命中 CPU L2。
    offload_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=7,
        max_running_requests=1,
        token_budget=32,
        num_cpu_blocks=16,
        sync_load_max_blocks=0,
    )

    baseline = run_scheduler(
        baseline_cfg,
        diverse_model_config,
        "cpu",
        requests,
        stop_on_eos=False,
        logits_capture="all-steps",
    )
    assert baseline.offloading_metrics is None

    recorded_stages: list[str] = []
    orig_record_stage = MemorySnapshotTracker.record_stage

    def _capture_stage(self, stage_name: str, dump: bool = True) -> None:
        recorded_stages.append(stage_name)
        orig_record_stage(self, stage_name, dump=dump)

    monkeypatch.setattr(MemorySnapshotTracker, "record_stage", _capture_stage)

    with create_engine_core(offload_cfg, diverse_model_config, "cpu", requests) as engine:
        result = engine.run(
            requests,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        assert engine._kv_cache_manager().num_used_blocks == 0

    assert "01a_cpu_offload_pool_allocated" in recorded_stages

    _assert_all_step_logits_parity(baseline, result)
    assert result.sequences[2].initial_prefix_cache_hit_tokens == 0
    assert result.sequences[2].initial_external_cache_hit_tokens == 12

    total_prompt_tokens = sum(s.prompt_len for s in result.sequences)
    assert result.schedule_metrics.num_computed_prompt_tokens == (
        total_prompt_tokens - 12
    )

    om = result.offloading_metrics
    assert om is not None
    assert om.num_cpu_blocks == 16
    assert om.is_cpu_pinned is False
    assert om.transfer_backend == "torch_copy"
    assert om.cpu_pool_bytes > 0
    assert om.initial_offload_hit_tokens == 12
    assert om.offload_hit_rate == pytest.approx(12 / total_prompt_tokens)
    assert om.num_sync_load_jobs == 1
    assert om.num_async_load_jobs == 0
    assert om.num_loaded_blocks == 3
    assert om.num_stored_blocks >= 7
    assert om.load_bytes == 3 * (om.cpu_pool_bytes // om.num_cpu_blocks)
    assert om.store_bytes == om.num_stored_blocks * (
        om.cpu_pool_bytes // om.num_cpu_blocks
    )
    assert om.load_submit_ms == pytest.approx(om.load_transfer_ms)
    assert om.store_submit_ms == pytest.approx(om.store_transfer_ms)
    # sync_load 属于前台暴露等待，仅异步后台 store 计入 non_exposed_transfer_ms
    assert om.transfer_wait_ms == pytest.approx(om.load_transfer_ms)
    assert om.non_exposed_transfer_ms == pytest.approx(om.store_transfer_ms)
    assert 0.0 <= om.hidden_transfer_ratio <= 1.0
    assert om.num_overlapped_steps == 0
    assert all(e.num_scheduled_tokens > 0 for e in result.events)
    # sync_load 不进入 WAITING_FOR_REMOTE_KVS，全请求 initial_remote_kv_wait_ms 恒为 0
    assert all(rm.initial_remote_kv_wait_ms == 0.0 for rm in result.request_metrics)
    assert result.schedule_metrics.initial_remote_kv_wait_ms_p95 == 0.0


def test_engine_offloading_async_load_overlap_and_zero_token_step_purity(
    diverse_model_config: ModelConfig,
) -> None:
    """并发在途请求下 L2 命中走 async_load（WAITING_FOR_REMOTE_KVS）与 Decode 重叠，
    且 0-token 等待步不污染 ScheduleEvent 计算统计。"""
    shared_prefix = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]  # 3 整块
    evictor_prompt = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 26, 27, 28, 29]
    warmup_reqs = make_requests(
        [
            [*shared_prefix, 1, 3],
            evictor_prompt,
        ],
        max_new_tokens=[2, 2],
        arrival_times_ms=[0.0, 5000.0],
    )
    # Round 2：Req 0 先入场持续 Decode；Req 1 随后受审（running_queue 非空），
    # 且 Req 1 命中 CPU L2 的 3 个整块（> sync_load_max_blocks=0）-> 走 async_load！
    overlap_reqs = make_requests(
        [
            [27, 28, 29, 30, 31],
            [*shared_prefix, 5, 7],
        ],
        max_new_tokens=[5, 4],
        arrival_times_ms=[0.0, 0.0],
    )

    baseline_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=32,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=None,
    )
    baseline = run_scheduler(
        baseline_cfg,
        diverse_model_config,
        "cpu",
        overlap_reqs,
        stop_on_eos=False,
        logits_capture="all-steps",
    )

    # GPU 可分配块 = 7（含 null 共 8 块）：
    # Round 1 中 warmup_reqs[0] (4 块) 被 warmup_reqs[1] (5 块) 挤出至少 2 块，
    # 令 L1 清空后全部 3 块仅存于 CPU L2。
    offload_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=10,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=16,
        sync_load_max_blocks=0,
    )
    with create_engine_core(
        offload_cfg, diverse_model_config, "cpu", [*warmup_reqs, *overlap_reqs]
    ) as engine:
        engine.run(warmup_reqs, stop_on_eos=False)
        # 清空 GPU L1 prefix cache 以精确模拟 L1 已被其他租户彻底挤出、仅留 CPU L2 热缓存
        engine._kv_cache_manager().reset_prefix_cache()

        assert engine.worker.kv_connector is not None
        delayed = _StepDelayedKVConnectorWorker(
            engine.worker.kv_connector,
            async_load_delay_polls=3,
            store_delay_polls=3,
            synthetic_wait_ms=2.5,
        )
        engine.worker.kv_connector = delayed

        result = engine.run(
            overlap_reqs,
            stop_on_eos=False,
            logits_capture="all-steps",
            should_reset_prefix_cache=False,
        )
        assert engine._kv_cache_manager().num_used_blocks == 0

    _assert_all_step_logits_parity(baseline, result)
    assert result.sequences[1].initial_prefix_cache_hit_tokens == 0
    assert result.sequences[1].initial_external_cache_hit_tokens == 12

    om = result.offloading_metrics
    assert om is not None
    assert om.num_async_load_jobs == 1
    assert om.num_sync_load_jobs == 0
    assert om.initial_offload_hit_tokens == 12
    assert om.num_overlapped_steps >= 1
    # 严守 0-token 纯传输等待步不写入 ScheduleEvent
    assert all(e.num_scheduled_tokens > 0 for e in result.events)
    assert all(e.num_scheduled_requests > 0 for e in result.events)
    assert delayed.num_idle_waits >= 1
    assert om.transfer_wait_ms == pytest.approx(delayed.num_idle_waits * 2.5)
    assert om.load_submit_ms > 0.0
    assert om.store_submit_ms > 0.0
    assert om.non_exposed_transfer_ms == pytest.approx(
        max(0.0, om.load_transfer_ms + om.store_transfer_ms - om.transfer_wait_ms)
    )
    # Req 0 未走 WAITING_FOR_REMOTE_KVS；Req 1 异步加载停留时长独立拆出，TTFT 严格三分守恒
    rm0, rm1 = result.request_metrics
    assert rm0.initial_remote_kv_wait_ms == 0.0
    assert rm1.initial_remote_kv_wait_ms > 0.0
    assert rm1.queue_ms >= 0.0
    assert rm1.queue_ms < rm1.admitted_ms - rm1.arrival_ms
    for rm in (rm0, rm1):
        assert rm.ttft_ms == pytest.approx(
            rm.queue_ms + rm.initial_remote_kv_wait_ms + rm.prefill_ms
        )
    assert result.schedule_metrics.initial_remote_kv_wait_ms_p95 == pytest.approx(
        rm1.initial_remote_kv_wait_ms
    )
    assert 0.0 <= om.hidden_transfer_ratio <= 1.0


def test_engine_delay_free_blocks_prevents_false_preemption_and_idle_assert(
    diverse_model_config: ModelConfig,
) -> None:
    """已完成请求存在在途 D2H store 时，delay free blocks + has_pending_block_frees
    阻止虚假抢占与 OOM，同时不误触发 _assert_idle_blocks_released()。"""
    # 两条并发请求，每条至多需要 3 块（prompt 8 + output 3 -> 10 tokens -> 3 块），
    # GPU 池设为 6 块（5 个可分配块）：
    # - Req 0 (prompt 8, max_new=1 -> 2 块) 首步写满 2 块并触发异步 D2H，随即结束进入
    #   delay free blocks（2 块暂未释放，剩余 3 块）；
    # - Req 1 (prompt 8, max_new=6 -> 13 tokens -> 4 块) 首步拿 3 块，跨第 4 块时 GPU
    #   无空闲块且存在 pending_block_frees -> 走 0-token 等待步释放 Req 0 块，零抢占！
    requests = make_requests(
        [
            [2, 3, 4, 5, 6, 7, 8, 9],
            [10, 11, 12, 13, 14, 15, 16, 17],
        ],
        max_new_tokens=[1, 6],
        arrival_times_ms=[0.0, 0.0],
    )
    baseline_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=16,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=None,
    )
    baseline = run_scheduler(
        baseline_cfg,
        diverse_model_config,
        "cpu",
        requests,
        stop_on_eos=False,
        logits_capture="all-steps",
    )

    tight_offload_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=6,  # 5 个可分配块（Req 0 占 2 块 + Req 1 需 4 块 > 5）
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=16,
    )
    with create_engine_core(
        tight_offload_cfg, diverse_model_config, "cpu", requests
    ) as engine:
        assert engine.worker.kv_connector is not None
        delayed = _StepDelayedKVConnectorWorker(
            engine.worker.kv_connector,
            store_delay_polls=5,  # 扣留 Req 0 的 D2H 直到 Req 1 缺块触发 0-token 等待步
            synthetic_wait_ms=1.5,
        )
        engine.worker.kv_connector = delayed

        result = engine.run(
            requests,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        assert engine._kv_cache_manager().num_used_blocks == 0

    _assert_all_step_logits_parity(baseline, result)
    assert result.schedule_metrics.num_preemptions == 0
    assert delayed.num_idle_waits >= 1
    assert result.offloading_metrics is not None
    assert result.offloading_metrics.transfer_wait_ms > 0.0
    assert 0.0 <= result.offloading_metrics.hidden_transfer_ratio <= 1.0
    assert all(e.num_scheduled_tokens > 0 for e in result.events)


def test_engine_preemption_recompute_recovers_from_cpu_l2_and_resident_reset(
    diverse_model_config: ModelConfig,
) -> None:
    """受限 GPU 池触发真实 recompute 抢占后经 CPU L2 恢复前缀，并验证常驻 EngineCore 跨轮
    L2 热命中与 should_reset_prefix_cache=True 清零。"""
    # 每条请求 prompt 9 tokens（2 满块 + 1 尾 Token），max_new_tokens=6 -> 峰值 14 tokens
    # (4 块)；GPU 池 6 个可分配块（num_blocks=7）允许两条同入（各占 3 块 = 6 块），
    # 随后第 1 条跨入第 4 块时必然抢占第 2 条，且第 1 条继续消耗完第 4 块（+ 干扰淘汰）后
    # 第 2 条恢复重算可命中 CPU L2 并与大池基线严格等价。
    requests = make_requests(
        [
            [2, 3, 4, 5, 6, 7, 8, 9, 10],
            [12, 13, 14, 15, 16, 17, 18, 19, 20],
        ],
        max_new_tokens=[6, 6],
        arrival_times_ms=[0.0, 0.0],
    )
    baseline_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=20,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=None,
    )
    baseline = run_scheduler(
        baseline_cfg,
        diverse_model_config,
        "cpu",
        requests,
        stop_on_eos=False,
        logits_capture="all-steps",
    )

    # num_blocks=7（6 个可分配块）：两条同入各占 3 块；Req 0 至第 13 Token 跨第 4 块
    # -> 触发真实 recompute 抢占 Req 1（Req 1 前 2 满块已在 CPU L2 落盘）
    tight_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=7,
        max_running_requests=2,
        token_budget=32,
        num_cpu_blocks=16,
    )
    with create_engine_core(tight_cfg, diverse_model_config, "cpu", requests) as engine:
        run1 = engine.run(
            requests,
            stop_on_eos=False,
            logits_capture="all-steps",
        )
        assert run1.schedule_metrics.num_preemptions >= 1
        assert run1.offloading_metrics is not None
        assert run1.offloading_metrics.num_stored_blocks >= 4
        _assert_all_step_logits_parity(baseline, run1)

        # 常驻跨轮热缓存：清空 GPU L1 但保留 CPU L2，再跑相同前缀请求 -> 直接命中 CPU L2
        engine._kv_cache_manager().reset_prefix_cache()
        run2 = engine.run(
            [Request(0, (2, 3, 4, 5, 6, 7, 8, 9, 10), 3)],
            stop_on_eos=False,
            should_reset_prefix_cache=False,
        )
        assert run2.sequences[0].initial_prefix_cache_hit_tokens == 0
        assert run2.sequences[0].initial_external_cache_hit_tokens == 8
        assert run2.offloading_metrics is not None
        assert run2.offloading_metrics.initial_offload_hit_tokens == 8
        assert run2.offloading_metrics.num_loaded_blocks == 2
        assert run2.offloading_metrics.peak_used_cpu_blocks > 0

        # should_reset_prefix_cache=True 同步清空 GPU L1 与 CPU L2 -> 冷启动零命中
        run3 = engine.run(
            [Request(0, (2, 3, 4, 5, 6, 7, 8, 9, 10), 3)],
            stop_on_eos=False,
            should_reset_prefix_cache=True,
        )
        assert run3.sequences[0].initial_prefix_cache_hit_tokens == 0
        assert run3.sequences[0].initial_external_cache_hit_tokens == 0
        assert run3.offloading_metrics is not None
        assert run3.offloading_metrics.initial_offload_hit_tokens == 0
        assert run3.offloading_metrics.num_loaded_blocks == 0
        assert engine._kv_cache_manager().num_used_blocks == 0


def test_engine_core_rejects_custom_scheduler_and_dense_all_step_logits(
    diverse_model_config: ModelConfig,
) -> None:
    """kv_offloading_config 禁止注入自定义 scheduler_cls；Dense 拒绝全步 Logits。"""
    offload_cfg = _make_offload_engine_config(
        block_size=4, num_blocks=8, max_running_requests=1, num_cpu_blocks=4
    )
    with pytest.raises(ValueError, match="仅支持主干 IterationScheduler"):
        EngineCore(
            offload_cfg,
            diverse_model_config,
            "cpu",
            EngineLayout(num_blocks=8, max_blocks_per_req=4, max_running_requests=1),
            scheduler_cls=PhaseExclusiveIterationScheduler,
        )

    dense_cfg = EngineConfig(
        DenseCacheConfig(),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=1),
    )
    with pytest.raises(ValueError, match="all-steps"):
        run_scheduler(
            dense_cfg,
            diverse_model_config,
            "cpu",
            make_requests([[2, 3, 4, 5]], 2),
            stop_on_eos=False,
            logits_capture="all-steps",
        )


def test_scheduler_case_result_aggregates_offloading_metrics_and_efficiency(
    diverse_model,
    diverse_model_config: ModelConfig,
) -> None:
    """SchedulerCaseResult.from_runs 聚合多轮 OffloadingMetrics 并通过 Schema 校验，且
    Prefill MFU 同步扣除 L2 命中 Token。"""
    shared_prefix = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    requests = make_requests(
        [
            [*shared_prefix, 18, 19],
            list(range(20, 41)),
            [*shared_prefix, 22, 24],
        ],
        max_new_tokens=[2, 2, 2],
        arrival_times_ms=[0.0, 5000.0, 10000.0],
    )
    offload_cfg = _make_offload_engine_config(
        block_size=4,
        num_blocks=7,
        max_running_requests=1,
        token_budget=32,
        num_cpu_blocks=16,
    )
    runs: list[ScheduleResult] = []
    with create_engine_core(offload_cfg, diverse_model_config, "cpu", requests) as engine:
        for _ in range(2):
            runs.append(
                engine.run(
                    requests,
                    stop_on_eos=False,
                    should_reset_prefix_cache=True,
                )
            )
    assert all(isinstance(r.offloading_metrics, OffloadingMetrics) for r in runs)

    case_key = CaseKey(
        workload_id="offload_l2",
        caching_method="paged-kv-cache",
        batching_method=BatchingMethod.CONTINUOUS,
        max_running_requests=1,
        block_size=4,
        num_blocks=7,
        prefix_caching=True,
        batching_policy="ragged-batch",
        token_budget=32,
    )
    profile = WorkloadProfile(
        workload_id="offload_l2",
        prompt_source=SyntheticPrompts(tuple(r.prompt_len for r in requests)),
        output_budgets=tuple(r.max_new_tokens for r in requests),
        arrival_ms=tuple(r.arrival_ms for r in requests),
    )
    cost = ModelCostProfile.from_model(diverse_model)
    peaks = HardwarePeakSpecs(bandwidth_gbs=300.0, tflops=121.0)
    case_res = SchedulerCaseResult.from_runs(
        case_key, profile, runs, cost=cost, peaks=peaks
    )
    assert case_res.offloading_metrics is not None
    assert case_res.offloading_metrics.initial_offload_hit_tokens.median == pytest.approx(
        12.0
    )
    assert case_res.offloading_metrics.num_loaded_blocks.median == pytest.approx(3.0)
    assert "l2_hit" in case_res.format_summary()

    rec_dict = case_res.to_record_dict()
    assert "offloading_metrics" in rec_dict
    validated_case = SchedulerCaseRecord.model_validate(rec_dict)
    assert isinstance(validated_case.offloading_metrics, OffloadingMetricsRecord)
    assert validated_case.offloading_metrics.num_cpu_blocks == 16
    assert validated_case.offloading_metrics.transfer_backend == "torch_copy"
    assert (
        validated_case.offloading_metrics.initial_offload_hit_tokens.median
        == pytest.approx(12.0)
    )
    assert validated_case.offloading_metrics.load_submit_ms is not None
    assert validated_case.offloading_metrics.store_submit_ms is not None
    assert validated_case.offloading_metrics.non_exposed_transfer_ms is not None
    assert validated_case.offloading_metrics.hidden_transfer_ratio is not None
    assert 0.0 <= validated_case.offloading_metrics.hidden_transfer_ratio.median <= 1.0

    # 校验 EfficiencyMetrics.compute_for_schedule 扣除了 L2 命中 Token 的 Prefill FLOPs
    eff_with_l2 = EfficiencyMetrics.compute_for_schedule(cost, peaks, [runs[0]])
    zero_l2_run = ScheduleResult(
        sequences=[
            s.__class__(
                request_idx=s.request_idx,
                token_ids=s.token_ids,
                prompt_len=s.prompt_len,
                output_len=s.output_len,
                finish_reason=s.finish_reason,
                completion_step=s.completion_step,
                initial_prefix_cache_hit_tokens=s.initial_prefix_cache_hit_tokens,
                initial_external_cache_hit_tokens=0,
            )
            for s in runs[0].sequences
        ],
        metrics=runs[0].metrics,
        memory=runs[0].memory,
        trace=runs[0].trace,
        batch_size=runs[0].batch_size,
        schedule_metrics=runs[0].schedule_metrics,
        events=runs[0].events,
        request_metrics=runs[0].request_metrics,
    )
    eff_without_l2 = EfficiencyMetrics.compute_for_schedule(cost, peaks, [zero_l2_run])
    assert eff_with_l2.prefill_mfu is not None
    assert eff_without_l2.prefill_mfu is not None
    assert eff_with_l2.prefill_mfu < eff_without_l2.prefill_mfu
