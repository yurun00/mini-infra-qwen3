"""单设备 Worker 协同编排层（归属 ④ worker data plane）。

核心职责与边界：
- 承接 `EngineCore → Worker → ModelRunner` 纵向分层：持有并协调单设备
  `WorkerResourcePool`、步级 `Profiler`、Target 单模型 Runner（`model_runner`）及可选
  `DraftModelProposer`（`drafter`）；
- 统一管理 Target 与 Draft 的 `InputBatch` 预分配、双 physical block pool 分配
  （返回 `KVCachePoolSpecs`）、CUDA Graph 录制、槽位清理与确定性 `close()`；
- 严格无环单向依赖：`worker.py → model_runner.py`、`worker.py → draft_proposer.py →
  model_runner.py`，彻底消除 Runner 自嵌套与延迟导入。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch

from mini_infra.block_table import BlockTableUpdate
from mini_infra.config import (
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
)
from mini_infra.device import resolve_device
from mini_infra.kv_transfer import KVConnectorMetadata, KVConnectorOutput
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import (
    NULL_PROFILER,
    BaseProfiler,
    OpLatencyBreakdown,
    ProfilerConfig,
    create_profiler,
)
from mini_infra.worker.cuda_graph import CudaGraphCaptureProfile
from mini_infra.worker.draft_proposer import (
    DraftModelProposer,
    DraftProposalOutput,
)
from mini_infra.worker.input_batch import SeqInput
from mini_infra.worker.kv_connector import (
    KVConnectorWorker,
    OffloadingConnectorWorker,
    TransferBackendKind,
)
from mini_infra.worker.model_runner import ModelRunner, ModelRunnerOutput
from mini_infra.worker.paged_block_cache import PagedBlockPoolSpec
from mini_infra.worker.resource_pool import (
    WorkerResourcePool,
    bind_resource_pool,
    get_active_resource_pool,
)


@dataclass(frozen=True)
class KVCachePoolSpecs:
    """Worker 持有的 Target（及可选 Draft）GPU physical block pool 与可选 Host
    cpu offload pool 纯元数据规格。

    注意：`total_bytes` 与 `total_bytes_per_block` 严格仅计 GPU physical block pool，
    不混入 Host `cpu_offload` 字节数，避免污染 GPU 显存统计。
    """

    target: PagedBlockPoolSpec
    draft: PagedBlockPoolSpec | None = None
    cpu_offload: PagedBlockPoolSpec | None = None
    is_cpu_pinned: bool = False
    offload_transfer_backend: TransferBackendKind | None = None

    @property
    def total_bytes_per_block(self) -> int:
        return self.target.bytes_per_block + (
            self.draft.bytes_per_block if self.draft is not None else 0
        )

    @property
    def total_bytes(self) -> int:
        return self.target.total_bytes + (
            self.draft.total_bytes if self.draft is not None else 0
        )

    @property
    def draft_total_bytes(self) -> int:
        return self.draft.total_bytes if self.draft is not None else 0

    @property
    def cpu_offload_total_bytes(self) -> int:
        return self.cpu_offload.total_bytes if self.cpu_offload is not None else 0


class Worker:
    """单设备推理 Worker：统管资源池、Profiler、Target Runner 与可选 Draft Proposer。"""

    def __init__(
        self,
        engine_config: EngineConfig,
        model_config: ModelConfig,
        device: torch.device | str,
        *,
        pad_token_id: int = 0,
        profiler_config: ProfilerConfig | None = None,
    ) -> None:
        kv_cache_config = engine_config.kv_cache_config
        assert isinstance(kv_cache_config, PagedCacheConfig)
        speculative_config = engine_config.speculative_config
        draft_model_config: ModelConfig | None = None
        if speculative_config is not None:
            if speculative_config.model is None:
                raise ValueError(
                    "启用 speculative_config 时必须指定 speculative_config.model"
                )
            draft_model_config = ModelConfig.from_pretrained(
                speculative_config.model,
                revision=speculative_config.revision,
                dtype=model_config.dtype,
            )

        self.engine_config = engine_config
        self.device = resolve_device(device)
        active_pool = get_active_resource_pool()
        self._is_resource_pool_owned = active_pool is None
        self._resource_pool: WorkerResourcePool = (
            active_pool if active_pool is not None else WorkerResourcePool()
        )
        model_runner: ModelRunner | None = None
        drafter: DraftModelProposer | None = None
        profiler: BaseProfiler = NULL_PROFILER

        try:
            with bind_resource_pool(self._resource_pool):
                model_runner = ModelRunner(
                    model_config,
                    self.device,
                    kv_cache_config.block_size,
                    pad_token_id,
                    engine_config.attention_backend,
                    cudagraph_mode=engine_config.cudagraph_mode,
                )
                profiler = create_profiler(
                    profiler_config,
                    device=self.device,
                    model=model_runner.model,
                )
                if draft_model_config is not None:
                    drafter = DraftModelProposer(
                        engine_config,
                        draft_model_config,
                        self.device,
                        pad_token_id=pad_token_id,
                        target_model=model_runner.model,
                    )
        except Exception:
            profiler.stop()
            if drafter is not None:
                drafter.close()
            if model_runner is not None:
                model_runner.close()
            if self._is_resource_pool_owned:
                self._resource_pool.close()
            raise

        # 内部协同组件（外部直接访问仅限 Test-only 状态检查，生产业务经 Worker 方法调用）
        self.model_runner: ModelRunner = model_runner
        self.drafter: DraftModelProposer | None = drafter
        self.profiler: BaseProfiler = profiler
        self.kv_connector: KVConnectorWorker | None = None

    @property
    def cudagraph_mode(self) -> CudaGraphMode:
        """返回当前 Worker 生效的 CUDA Graph 模式。"""
        return self.model_runner.cudagraph_mode

    @property
    def has_drafter(self) -> bool:
        """当前 Worker 是否配置了内部 drafter。"""
        return self.drafter is not None

    @property
    def has_kv_connector(self) -> bool:
        """当前 Worker 是否已初始化数据面 KV Connector。"""
        return self.kv_connector is not None

    def start_profile(self) -> None:
        """启动本 Worker 持有的 Profiler 采集状态机（幂等）。"""
        self.profiler.start()

    def stop_profile(self) -> None:
        """停止本 Worker 持有的 Profiler 采集状态机（幂等）。"""
        self.profiler.stop()

    def step_profile(self) -> None:
        """推进单步剖析窗口计数（WAITING 延迟倒数 / ACTIVE 步数上限）。"""
        self.profiler.step()

    def profile_range(self, name: str) -> AbstractContextManager[None]:
        """在活跃剖析窗口内标注语义区间（如 phase:prefill / phase:decode /
        phase:draft）。"""
        return self.profiler.range(name)

    def get_latency_breakdown(self) -> OpLatencyBreakdown | None:
        """解析最近一轮剖析采集的算子分类与模块耗时归因。"""
        return self.profiler.get_latency_breakdown()

    def initialize_input_batch(
        self,
        max_blocks_per_req: int,
        *,
        max_num_reqs: int = 64,
        max_num_tokens: int,
    ) -> None:
        """同步预分配 Target（及可选 Draft）的持久化 InputBatch。"""
        self.model_runner.initialize_input_batch(
            max_blocks_per_req,
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens,
        )
        if self.drafter is not None:
            resolved_max_tokens = max(max_num_reqs, max_num_tokens)
            self.drafter.initialize_input_batch(
                max_blocks_per_req,
                max_num_reqs=max_num_reqs,
                max_num_tokens=resolved_max_tokens,
            )

    def initialize_kv_cache(self, num_blocks: int) -> KVCachePoolSpecs:
        """按上层下发的物理块数分配 Target（及可选 Draft）physical block pool 与可选
        cpu offload pool，返回纯元数据规格。"""
        target_spec = self.model_runner.initialize_kv_cache(num_blocks)
        draft_spec = (
            self.drafter.initialize_kv_cache(num_blocks)
            if self.drafter is not None
            else None
        )
        cpu_offload_spec: PagedBlockPoolSpec | None = None
        is_cpu_pinned = False
        offload_transfer_backend: TransferBackendKind | None = None
        offloading_cfg = self.engine_config.kv_offloading_config
        if offloading_cfg is not None:
            offloading_worker = OffloadingConnectorWorker(
                self.model_runner._require_block_cache(),
                num_cpu_blocks=offloading_cfg.num_cpu_blocks,
            )
            self.kv_connector = offloading_worker
            cpu_offload_spec = offloading_worker.cpu_pool_spec
            is_cpu_pinned = offloading_worker.is_cpu_pinned
            offload_transfer_backend = offloading_worker.transfer_backend

        return KVCachePoolSpecs(
            target=target_spec,
            draft=draft_spec,
            cpu_offload=cpu_offload_spec,
            is_cpu_pinned=is_cpu_pinned,
            offload_transfer_backend=offload_transfer_backend,
        )

    @torch.inference_mode()
    def capture_model(self) -> CudaGraphCaptureProfile:
        """按 cudagraph_mode 录制 Target（及可选 Draft）的骨干 CUDA Graph。"""
        profile = self.model_runner.capture_model()
        if self.drafter is not None:
            self.drafter.capture_model()
        return profile

    def execute_model(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        block_table_update: BlockTableUpdate | None = None,
        draft_tokens_by_batch_slot: Mapping[int, Sequence[int]] | None = None,
        should_capture_logits: bool = False,
        kv_connector_metadata: KVConnectorMetadata | None = None,
    ) -> ModelRunnerOutput:
        """执行单步 Target 模型前向与采样（及可选设备端 Speculative Verify 与单趟
        KV Connector 传输闭环）。"""
        if self.kv_connector is None:
            return self.model_runner.execute_model(
                seq_inputs,
                block_table_update=block_table_update,
                draft_tokens_by_batch_slot=draft_tokens_by_batch_slot,
                should_capture_logits=should_capture_logits,
            )

        has_kv_connector_metadata = (
            kv_connector_metadata is not None and not kv_connector_metadata.is_empty
        )
        if has_kv_connector_metadata:
            assert kv_connector_metadata is not None
            self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        try:
            if has_kv_connector_metadata:
                self.kv_connector.start_load_kv(should_defer_async=bool(seq_inputs))
            if seq_inputs:
                runner_out = self.model_runner.execute_model(
                    seq_inputs,
                    block_table_update=block_table_update,
                    draft_tokens_by_batch_slot=draft_tokens_by_batch_slot,
                    should_capture_logits=should_capture_logits,
                    on_async_work=(
                        self.kv_connector.flush_deferred_async_loads
                        if has_kv_connector_metadata
                        else None
                    ),
                )
            else:
                # 0-token 纯传输等待步仍可能随一次性 flush 的增量 diff 携带上步退场/抢占的
                # retired_batch_slots（或截断 diff）；须即时应用，避免复用 batch slot 时
                # 残留旧 block table。
                if block_table_update is not None and not block_table_update.is_empty:
                    self.model_runner.apply_block_table_updates(block_table_update)
                runner_out = ModelRunnerOutput(
                    next_tokens=[],
                    model_ms=0.0,
                    prepare_ms=0.0,
                )
            if has_kv_connector_metadata:
                self.kv_connector.start_save_kv()
        finally:
            if has_kv_connector_metadata:
                self.kv_connector.clear_connector_metadata()

        # TODO(kv-offloading): 0-token 步同步等待最早在途传输在慢介质（NVMe / RDMA）
        # 或在线 Serving 下会造成队头阻塞（期间新到达请求无法在空闲 GPU 上与 DMA 重叠）；
        # 后续改为 get_finished() 恒非阻塞，由 EngineCore 事件循环按新请求到达与传输完成
        # 双事件唤醒（离线时钟下按 next_arrival_ms 做有界等待）。
        kv_connector_output = self.kv_connector.get_finished(
            should_wait_if_idle=(not seq_inputs)
        )
        return runner_out._replace(kv_connector_output=kv_connector_output)

    def drain_kv_transfers(self) -> KVConnectorOutput | None:
        """排空全部在途 KV 传输并返回最终完成事件（未启用 KV Connector 时返回 None）。"""
        if self.kv_connector is None:
            return None
        return self.kv_connector.wait_for_all_transfers()

    def propose_draft_tokens(
        self,
        seq_inputs: Sequence[SeqInput],
        sampled_token_ids_by_sampled_seq: Sequence[Sequence[int]],
        *,
        max_draft_tokens_by_sampled_seq: Sequence[int],
        block_table_update: BlockTableUpdate | None = None,
        eos_token_id: int | None = None,
        should_populate_prefix_cache: bool = False,
    ) -> DraftProposalOutput:
        """调用内部 drafter 在 Target 验证后连续完成新一轮候选 Token 提议。"""
        if self.drafter is None:
            raise RuntimeError("当前 Worker 未配置 drafter，无法执行草稿提议")
        return self.drafter.propose(
            seq_inputs,
            sampled_token_ids_by_sampled_seq,
            max_draft_tokens_by_sampled_seq=max_draft_tokens_by_sampled_seq,
            block_table_update=block_table_update,
            eos_token_id=eos_token_id,
            should_populate_prefix_cache=should_populate_prefix_cache,
        )

    def retire_batch_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """清理已完成请求的常驻 batch_slot_idx 状态（同步清理内部 drafter）。"""
        self.model_runner.retire_batch_slots(retired_batch_slots)
        if self.drafter is not None:
            self.drafter.retire_batch_slots(retired_batch_slots)

    def clear_batch(self) -> None:
        """清空活跃槽位映射（同步清空内部 drafter，不释放静态缓冲）。"""
        self.model_runner.clear_batch()
        if self.drafter is not None:
            self.drafter.clear_batch()

    def close(self) -> None:
        """确定性释放 Profiler、KV Connector、Target Runner、内部 drafter 与自有资源池
        句柄（幂等）。"""
        self.profiler.stop()
        self.profiler = NULL_PROFILER
        # 须先排空并关闭 KV Connector，再释放 GPU physical block pool，防 DMA 悬空访问
        if self.kv_connector is not None:
            self.kv_connector.close()
            self.kv_connector = None
        if self.drafter is not None:
            self.drafter.close()
        self.model_runner.close()
        if self._is_resource_pool_owned:
            self._resource_pool.close()


__all__ = [
    "KVCachePoolSpecs",
    "Worker",
]
