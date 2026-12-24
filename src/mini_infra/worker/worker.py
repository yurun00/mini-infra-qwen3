"""单设备 Worker 协同编排层（归属 ④ worker data plane）。

核心职责与边界：
- 对齐 vLLM V1 的 `EngineCore → Worker → ModelRunner` 纵向分层：持有并协调单设备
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
from typing import Literal

import torch

from mini_infra.device import resolve_device
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.model.config import ModelConfig
from mini_infra.profiling import (
    NULL_PROFILER,
    BaseProfiler,
    OpLatencyBreakdown,
    ProfilerConfig,
    create_profiler,
)
from mini_infra.worker.cuda_graph import CudaGraphCaptureProfile
from mini_infra.worker.cudagraph_dispatcher import CudaGraphMode
from mini_infra.worker.draft_proposer import (
    DraftModelProposer,
    DraftProposalOutput,
)
from mini_infra.worker.input_batch import BlockTableUpdate, InputBatch, SeqInput
from mini_infra.worker.model_runner import ModelRunner, ModelRunnerOutput
from mini_infra.worker.paged_block_cache import PagedBlockPoolSpec
from mini_infra.worker.resource_pool import (
    WorkerResourcePool,
    bind_resource_pool,
    get_active_resource_pool,
)


@dataclass(frozen=True)
class KVCachePoolSpecs:
    """Worker 持有的 Target（及可选 Draft）physical block pool 纯元数据规格。"""

    target: PagedBlockPoolSpec
    draft: PagedBlockPoolSpec | None = None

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


class Worker:
    """单设备推理 Worker：统管资源池、Profiler、Target Runner 与可选 Draft Proposer。"""

    def __init__(
        self,
        model_config: ModelConfig,
        device: torch.device | str,
        block_size: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
        *,
        cudagraph_mode: CudaGraphMode | str = CudaGraphMode.NONE,
        speculative_method: Literal["draft-model"] | None = None,
        num_speculative_tokens: int | None = None,
        draft_model_config: ModelConfig | None = None,
        profiler_config: ProfilerConfig | None = None,
    ) -> None:
        is_speculative = self._validate_speculative_args(
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
            draft_model_config=draft_model_config,
        )
        self.device = resolve_device(device)
        self.block_size = block_size
        active_pool = get_active_resource_pool()
        self._is_resource_pool_owned = active_pool is None
        self._resource_pool: WorkerResourcePool = (
            active_pool if active_pool is not None else WorkerResourcePool()
        )
        self._model_runner: ModelRunner | None = None
        self.drafter: DraftModelProposer | None = None
        self.profiler: BaseProfiler = NULL_PROFILER

        try:
            with bind_resource_pool(self._resource_pool):
                self._model_runner = ModelRunner(
                    model_config,
                    self.device,
                    block_size,
                    pad_token_id,
                    attention_backend,
                    cudagraph_mode=cudagraph_mode,
                )
                self.profiler = create_profiler(
                    profiler_config,
                    device=self.device,
                    model=self._model_runner.model,
                )
                if is_speculative:
                    assert num_speculative_tokens is not None
                    assert draft_model_config is not None
                    self.drafter = DraftModelProposer(
                        draft_model_config,
                        self.device,
                        block_size,
                        num_speculative_tokens,
                        pad_token_id,
                        attention_backend,
                        cudagraph_mode=cudagraph_mode,
                        target_model=self._model_runner.model,
                    )
        except Exception:
            self.close()
            raise

    @staticmethod
    def _validate_speculative_args(
        *,
        speculative_method: Literal["draft-model"] | None,
        num_speculative_tokens: int | None,
        draft_model_config: ModelConfig | None,
    ) -> bool:
        """在读盘加载权重前校验 speculative 参数组合，返回是否启用 drafter。"""
        if (
            speculative_method is None
            and num_speculative_tokens is None
            and draft_model_config is None
        ):
            return False
        if speculative_method != "draft-model":
            raise ValueError(f"不支持的 speculative method: {speculative_method!r}")
        if num_speculative_tokens is None or draft_model_config is None:
            raise ValueError(
                "speculative_method='draft-model' 必须同时提供 "
                "num_speculative_tokens 与 draft_model_config"
            )
        return True

    @property
    def model_runner(self) -> ModelRunner:
        """返回 Target 单模型 Runner。"""
        if self._model_runner is None:
            raise RuntimeError("Worker 尚未完成初始化，无法访问 model_runner")
        return self._model_runner

    @property
    def model(self) -> torch.nn.Module:
        """返回已加载的 Target 模型（close() 后访问报错）。"""
        return self.model_runner.model

    @property
    def dtype(self) -> torch.dtype:
        """返回已加载 Target 模型的权重精度（close() 后访问报错）。"""
        return self.model_runner.dtype

    @property
    def cudagraph_mode(self) -> CudaGraphMode:
        """返回当前 Worker 生效的 CUDA Graph 模式。"""
        return self.model_runner.cudagraph_mode

    @property
    def input_batch(self) -> InputBatch:
        """返回 Target Runner 持有的持久化 InputBatch。"""
        return self.model_runner.input_batch

    @property
    def has_drafter(self) -> bool:
        """当前 Worker 是否配置了内部 drafter。"""
        return self.drafter is not None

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
        """按上层下发的物理块数分配 Target（及可选 Draft）physical block pool，返回纯元
        数据规格。"""
        target_spec = self.model_runner.initialize_kv_cache(num_blocks)
        draft_spec = (
            self.drafter.initialize_kv_cache(num_blocks)
            if self.drafter is not None
            else None
        )
        return KVCachePoolSpecs(target=target_spec, draft=draft_spec)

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
    ) -> ModelRunnerOutput:
        """执行单步 Target 模型前向与采样（及可选设备端 Speculative Verify）。"""
        return self.model_runner.execute_model(
            seq_inputs,
            block_table_update=block_table_update,
            draft_tokens_by_batch_slot=draft_tokens_by_batch_slot,
            should_capture_logits=should_capture_logits,
        )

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
        """确定性释放 Profiler、Target Runner、内部 drafter 与自有资源池句柄（幂等）。"""
        self.profiler.stop()
        self.profiler = NULL_PROFILER
        if self.drafter is not None:
            self.drafter.close()
        if self._model_runner is not None:
            self._model_runner.close()
        if self._is_resource_pool_owned:
            self._resource_pool.close()


__all__ = [
    "KVCachePoolSpecs",
    "Worker",
]
