"""生成性能度量、显存画像与批调度明细结构体及聚合函数。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Generic, TypeVar

import torch

from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    DenseCacheConfig,
    KVCacheConfig,
)
from mini_infra.core.block_manager import KVCacheStats
from mini_infra.core.kv_connector import KVConnectorStats, OffloadingManagerStats
from mini_infra.core.request import RequestState
from mini_infra.core.scheduler import SchedulePhase
from mini_infra.core.types import (
    RequestMetrics,
    SequenceOutput,
)
from mini_infra.profiling import OpLatencyBreakdown
from mini_infra.utils import percentile
from mini_infra.worker.cuda_graph import (
    CudaGraphCaptureProfile,
    PiecewiseCaptureProfile,
)
from mini_infra.worker.kv_connector import TransferBackendKind
from mini_infra.worker.paged_block_cache import PagedBlockPoolSpec
from mini_infra.worker.worker import KVCachePoolSpecs

_MetricT = TypeVar("_MetricT")


@dataclass(frozen=True)
class GenerationTrace:
    """生成时序逐步追踪轨迹（Offline 与 Engine 共享）。"""

    step_latencies_ms: list[float]
    num_active_tokens_per_step: list[int]
    logits_trace: list[torch.Tensor] | None = None

    def __post_init__(self) -> None:
        if self.logits_trace is not None:
            for idx, t in enumerate(self.logits_trace):
                if not isinstance(t, torch.Tensor):
                    raise TypeError(
                        f"logits_trace 元素必须为 torch.Tensor，但在索引 {idx} 处检测到 {type(t).__name__}"
                    )
                if t.device.type != "cpu":
                    raise ValueError(
                        f"logits_trace 元素必须驻留在 CPU 设备上，但在索引 {idx} 处检测到 device='{t.device}'"
                    )


@dataclass(frozen=True)
class PagedCacheProfile:
    """Paged KV Cache 专属 physical block pool 画像（含 prefix caching 统计）。

    prefix_cache_block_eviction_count：空闲 cached block 被重新分配而淘汰 block hash 的次
    数；
    prefix_cache_queried_tokens / initial_prefix_cache_hit_tokens：参与 prefix cache
    匹配的首次入场 Prompt Token 总数与命中 Token 数（未启用 prefix caching 时恒为 0）。
    """

    block_size: int = 0
    bytes_per_block: int = 0
    num_blocks: int = 0
    peak_used_blocks: int = 0
    block_cold_allocation_count: int = 0
    block_reuse_count: int = 0
    block_release_count: int = 0
    prefix_cache_block_eviction_count: int = 0
    prefix_cache_queried_tokens: int = 0
    initial_prefix_cache_hit_tokens: int = 0
    mean_block_utilization: float = 0.0

    @classmethod
    def from_stats(
        cls,
        pool_spec: PagedBlockPoolSpec,
        kv_stats: KVCacheStats,
    ) -> PagedCacheProfile:
        """从 physical block pool 规格与 KVCacheStats 组装运行期画像。"""
        return cls(
            block_size=pool_spec.block_size,
            bytes_per_block=pool_spec.bytes_per_block,
            num_blocks=pool_spec.num_blocks,
            peak_used_blocks=kv_stats.peak_used_blocks,
            block_cold_allocation_count=kv_stats.block_cold_allocation_count,
            block_reuse_count=kv_stats.block_reuse_count,
            block_release_count=kv_stats.block_release_count,
            prefix_cache_block_eviction_count=kv_stats.prefix_cache_block_eviction_count,
            prefix_cache_queried_tokens=kv_stats.prefix_cache_queried_tokens,
            initial_prefix_cache_hit_tokens=kv_stats.initial_prefix_cache_hit_tokens,
            mean_block_utilization=kv_stats.mean_block_utilization,
        )

    @property
    def prefix_cache_hit_rate(self) -> float:
        """prefix cache Token 命中率（命中 Token 数 / 查询 Prompt Token 数）。"""
        return (
            self.initial_prefix_cache_hit_tokens / self.prefix_cache_queried_tokens
            if self.prefix_cache_queried_tokens
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "bytes_per_block": self.bytes_per_block,
            "num_blocks": self.num_blocks,
            "peak_used_blocks": self.peak_used_blocks,
            "block_cold_allocation_count": self.block_cold_allocation_count,
            "block_reuse_count": self.block_reuse_count,
            "block_release_count": self.block_release_count,
            "prefix_cache_block_eviction_count": self.prefix_cache_block_eviction_count,
            "prefix_cache_queried_tokens": self.prefix_cache_queried_tokens,
            "initial_prefix_cache_hit_tokens": self.initial_prefix_cache_hit_tokens,
            "mean_block_utilization": self.mean_block_utilization,
        }


@dataclass(frozen=True)
class KVCacheProfile:
    """KV Cache 画像：活跃/池容量、扩容搬移、带宽访问，及 Paged 专属 physical block pool
    明细。"""

    peak_live_kv_cache_mb: float = 0.0
    peak_kv_cache_pool_mb: float = 0.0
    cache_realign_moved_bytes: int = 0
    accessed_kv_cache_tokens: int = 0
    paged_cache: PagedCacheProfile | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "peak_live_kv_cache_mb": self.peak_live_kv_cache_mb,
            "peak_kv_cache_pool_mb": self.peak_kv_cache_pool_mb,
            "cache_realign_moved_bytes": self.cache_realign_moved_bytes,
            "accessed_kv_cache_tokens": self.accessed_kv_cache_tokens,
        }
        if self.paged_cache is not None:
            data["paged_cache"] = self.paged_cache.to_dict()
        return data


@dataclass(frozen=True)
class MemoryProfile:
    """显存监控强类型结构体（统一单位 MB，Offline、Serving 与 Benchmark 共享）。"""

    baseline_mb: float = 0.0
    prefill_mb: float | None = 0.0
    peak_allocated_mb: float = 0.0
    peak_reserved_mb: float = 0.0
    weights_mb: float | None = None
    kv_cache: KVCacheProfile = field(default_factory=KVCacheProfile)

    @property
    def dynamic_peak_mb(self) -> float:
        return max(0.0, self.peak_allocated_mb - self.baseline_mb)

    @property
    def fragmentation_mb(self) -> float:
        return max(0.0, self.peak_reserved_mb - self.peak_allocated_mb)

    def to_dict(self) -> dict[str, Any]:
        """导出为标准评测记录字典结构。"""
        return {
            "weights_mb": self.weights_mb,
            "baseline_allocated_mb": self.baseline_mb,
            "prefill_allocated_mb": self.prefill_mb,
            "peak_allocated_mb": self.peak_allocated_mb,
            "dynamic_peak_mb": self.dynamic_peak_mb,
            "peak_reserved_mb": self.peak_reserved_mb,
            "fragmentation_mb": self.fragmentation_mb,
            "kv_cache": self.kv_cache.to_dict(),
        }


def build_memory_profile(
    baseline_allocated_bytes: int,
    memory_after_prefill_bytes: int,
    peak_allocated_bytes: int,
    peak_reserved_bytes: int,
    cache_bytes: int,
    weights_mb: float | None = None,
) -> MemoryProfile:
    """将监控字节数转换为以 MB 为单位的 MemoryProfile。"""
    mib = 1024**2
    return MemoryProfile(
        baseline_mb=baseline_allocated_bytes / mib,
        prefill_mb=memory_after_prefill_bytes / mib,
        peak_allocated_mb=peak_allocated_bytes / mib,
        peak_reserved_mb=peak_reserved_bytes / mib,
        kv_cache=KVCacheProfile(peak_live_kv_cache_mb=cache_bytes / mib),
        weights_mb=weights_mb,
    )


def summarize_repeated_paged_cache_profiles(
    paged: Sequence[PagedCacheProfile],
) -> PagedCacheProfile | None:
    """汇总同一 Case 多轮重复运行的 Paged physical block pool 画像：固定配置保持一致，峰值
    取 max，计数取 sum。"""
    if not paged:
        return None
    first = paged[0]
    assert all(
        (p.block_size, p.bytes_per_block, p.num_blocks)
        == (first.block_size, first.bytes_per_block, first.num_blocks)
        for p in paged
    ), (
        "All paged cache profiles must share identical physical pool configuration "
        "(block_size, bytes_per_block, num_blocks)"
    )
    return PagedCacheProfile(
        block_size=first.block_size,
        bytes_per_block=first.bytes_per_block,
        num_blocks=first.num_blocks,
        peak_used_blocks=max((p.peak_used_blocks for p in paged), default=0),
        block_cold_allocation_count=sum(p.block_cold_allocation_count for p in paged),
        block_reuse_count=sum(p.block_reuse_count for p in paged),
        block_release_count=sum(p.block_release_count for p in paged),
        prefix_cache_block_eviction_count=sum(
            p.prefix_cache_block_eviction_count for p in paged
        ),
        prefix_cache_queried_tokens=sum(p.prefix_cache_queried_tokens for p in paged),
        initial_prefix_cache_hit_tokens=sum(
            p.initial_prefix_cache_hit_tokens for p in paged
        ),
        mean_block_utilization=sum(p.mean_block_utilization for p in paged) / len(paged),
    )


def summarize_repeated_kv_cache_profiles(
    profiles: Sequence[KVCacheProfile],
) -> KVCacheProfile:
    """汇总同一 Case 多轮重复运行的 KV Cache 画像：容量峰值取 max，累计搬移/访问取 sum，
    Paged 明细用 summarize_repeated_paged_cache_profiles。
    """
    return KVCacheProfile(
        peak_live_kv_cache_mb=max(
            (p.peak_live_kv_cache_mb for p in profiles), default=0.0
        ),
        peak_kv_cache_pool_mb=max(
            (p.peak_kv_cache_pool_mb for p in profiles), default=0.0
        ),
        cache_realign_moved_bytes=sum(p.cache_realign_moved_bytes for p in profiles),
        accessed_kv_cache_tokens=sum(p.accessed_kv_cache_tokens for p in profiles),
        paged_cache=summarize_repeated_paged_cache_profiles(
            [p.paged_cache for p in profiles if p.paged_cache is not None]
        ),
    )


def summarize_repeated_cudagraph_capture_profiles(
    profiles: Sequence[CudaGraphCaptureProfile],
) -> CudaGraphCaptureProfile | None:
    """汇总同一 Case 多轮重复运行的 CUDA Graph 录制画像：固定配置保持一致，耗时取均值，显
    存增量取 max。"""
    if not profiles:
        return None
    first = profiles[0]
    first_static = (
        first.cudagraph_mode,
        first.captured_batch_sizes,
        first.static_buffer_bytes,
        first.piecewise,
    )
    assert all(
        (
            p.cudagraph_mode,
            p.captured_batch_sizes,
            p.static_buffer_bytes,
            p.piecewise,
        )
        == first_static
        for p in profiles
    ), (
        "All CUDA Graph capture profiles must share identical static configuration "
        "(cudagraph_mode, captured_batch_sizes, static_buffer_bytes, piecewise)"
    )
    return CudaGraphCaptureProfile(
        cudagraph_mode=first.cudagraph_mode,
        captured_batch_sizes=first.captured_batch_sizes,
        capture_ms=sum(p.capture_ms for p in profiles) / len(profiles),
        capture_allocated_bytes=max(p.capture_allocated_bytes for p in profiles),
        capture_reserved_bytes=max(p.capture_reserved_bytes for p in profiles),
        static_buffer_bytes=first.static_buffer_bytes,
        piecewise=first.piecewise,
    )


@dataclass(frozen=True)
class BatchScheduleInfo(Generic[_MetricT]):
    """批处理打包（Padding 效率）与 slot_utilization 明细（支持标量 float 或统计分布
    DistributionStats）。"""

    padding_efficiency: _MetricT
    slot_utilization: _MetricT
    running_capacity_utilization: _MetricT | None = None

    def to_dict(self) -> dict[str, Any]:
        """导出为批处理打包特征字典结构。"""
        data: dict[str, Any] = {
            "padding_efficiency": (
                self.padding_efficiency.to_dict()
                if hasattr(self.padding_efficiency, "to_dict")
                else self.padding_efficiency
            ),
            "slot_utilization": (
                self.slot_utilization.to_dict()
                if hasattr(self.slot_utilization, "to_dict")
                else self.slot_utilization
            ),
        }
        if self.running_capacity_utilization is not None:
            data["running_capacity_utilization"] = (
                self.running_capacity_utilization.to_dict()
                if hasattr(self.running_capacity_utilization, "to_dict")
                else self.running_capacity_utilization
            )
        return data


@dataclass(frozen=True)
class ExecutionMetrics(Generic[_MetricT]):
    """跨引擎（Lockstep 与 Scheduler）共享的端到端执行耗时、吞吐率与 GPU 利用率指标。"""

    e2e_wall_ms: _MetricT
    e2e_model_ms: _MetricT
    throughput_tok_s: _MetricT
    throughput_req_s: _MetricT
    effective_prompt_tok_s: _MetricT
    padded_prompt_tok_s: _MetricT
    total_throughput_tok_s: _MetricT
    gpu_time_ratio: _MetricT | None = None


def compute_execution_metrics(
    *,
    e2e_wall_ms: float,
    e2e_model_ms: float,
    busy_ms: float | None = None,
    num_output_tokens: int,
    num_requests: int,
    num_prompt_tokens: int,
    num_padded_prompt_tokens: int,
    prefill_ms: float,
    is_cuda: bool = False,
) -> ExecutionMetrics[float]:
    """计算跨引擎共享的吞吐率、耗时与 GPU 利用率标量指标。

    busy_ms 缺省时取 e2e_model_ms（Lockstep 路径）；Scheduler 路径传入含 Cache 搬移耗时的
    busy_ms。
    """
    denom_ms = e2e_model_ms if busy_ms is None else busy_ms
    throughput_tok_s = num_output_tokens * 1000.0 / denom_ms if denom_ms > 0 else 0.0
    total_throughput_tok_s = (
        (num_prompt_tokens + num_output_tokens) * 1000.0 / denom_ms
        if denom_ms > 0
        else 0.0
    )
    throughput_req_s = num_requests * 1000.0 / denom_ms if denom_ms > 0 else 0.0
    effective_prompt_tok_s = (
        num_prompt_tokens * 1000.0 / prefill_ms if prefill_ms > 0 else 0.0
    )
    padded_prompt_tok_s = (
        num_padded_prompt_tokens * 1000.0 / prefill_ms if prefill_ms > 0 else 0.0
    )
    gpu_time_ratio = (
        (min(1.0, e2e_model_ms / e2e_wall_ms) if e2e_wall_ms > 0 else 0.0)
        if is_cuda
        else None
    )
    return ExecutionMetrics(
        e2e_wall_ms=e2e_wall_ms,
        e2e_model_ms=e2e_model_ms,
        throughput_tok_s=throughput_tok_s,
        throughput_req_s=throughput_req_s,
        effective_prompt_tok_s=effective_prompt_tok_s,
        padded_prompt_tok_s=padded_prompt_tok_s,
        total_throughput_tok_s=total_throughput_tok_s,
        gpu_time_ratio=gpu_time_ratio,
    )


def _serialize_metric(val: Any) -> Any:
    return val.to_dict() if hasattr(val, "to_dict") else val


@dataclass(frozen=True)
class RequestVerifyEvent:
    """单条请求在一次 Speculative Verify 步中的提出—验证—接受明细（请求级事件）。"""

    step_idx: int
    request_idx: int
    draft_token_ids: tuple[int, ...]
    emitted_token_ids: tuple[int, ...]
    num_accepted_tokens: int

    @property
    def num_proposed_tokens(self) -> int:
        """本次验证送入 Target 校验的草稿 Token 数（k >= 1）。"""
        return len(self.draft_token_ids)

    @property
    def is_all_accepted(self) -> bool:
        """本次验证全部草稿 Token 是否均被 Target 接受。"""
        return self.num_accepted_tokens == len(self.draft_token_ids)


@dataclass(frozen=True)
class SpeculativeMetrics(Generic[_MetricT]):
    """Greedy Speculative Decoding 聚合统计（支持标量 float 或统计分布
    DistributionStats；未启用时为 None）。"""

    num_speculative_tokens: int
    num_request_verify_events: _MetricT
    num_proposed_tokens: _MetricT
    num_accepted_tokens: _MetricT
    acceptance_rate: _MetricT
    all_accepted_rate: _MetricT
    mean_accepted_tokens_per_round: _MetricT
    mean_acceptance_length: _MetricT
    num_accepted_tokens_per_pos: tuple[_MetricT, ...]
    num_proposed_tokens_per_pos: tuple[_MetricT, ...]
    acceptance_rate_per_pos: tuple[_MetricT, ...]
    num_draft_forward_steps: _MetricT
    num_target_verify_steps: _MetricT
    draft_model_ms: _MetricT
    draft_prepare_ms: _MetricT
    draft_kv_cache_pool_bytes: int
    request_verify_events: tuple[RequestVerifyEvent, ...] = ()

    def to_dict(self, *, should_include_events: bool = False) -> dict[str, Any]:
        """导出为标准评测记录字典结构。"""
        data: dict[str, Any] = {
            "num_speculative_tokens": self.num_speculative_tokens,
            "num_request_verify_events": _serialize_metric(
                self.num_request_verify_events
            ),
            "num_proposed_tokens": _serialize_metric(self.num_proposed_tokens),
            "num_accepted_tokens": _serialize_metric(self.num_accepted_tokens),
            "acceptance_rate": _serialize_metric(self.acceptance_rate),
            "all_accepted_rate": _serialize_metric(self.all_accepted_rate),
            "mean_accepted_tokens_per_round": _serialize_metric(
                self.mean_accepted_tokens_per_round
            ),
            "mean_acceptance_length": _serialize_metric(self.mean_acceptance_length),
            "num_accepted_tokens_per_pos": [
                _serialize_metric(v) for v in self.num_accepted_tokens_per_pos
            ],
            "num_proposed_tokens_per_pos": [
                _serialize_metric(v) for v in self.num_proposed_tokens_per_pos
            ],
            "acceptance_rate_per_pos": [
                _serialize_metric(v) for v in self.acceptance_rate_per_pos
            ],
            "num_draft_forward_steps": _serialize_metric(self.num_draft_forward_steps),
            "num_target_verify_steps": _serialize_metric(self.num_target_verify_steps),
            "draft_model_ms": _serialize_metric(self.draft_model_ms),
            "draft_prepare_ms": _serialize_metric(self.draft_prepare_ms),
            "draft_kv_cache_pool_bytes": self.draft_kv_cache_pool_bytes,
        }
        if should_include_events:
            data["request_verify_events"] = [
                {
                    "step_idx": ev.step_idx,
                    "request_idx": ev.request_idx,
                    "draft_token_ids": list(ev.draft_token_ids),
                    "emitted_token_ids": list(ev.emitted_token_ids),
                    "num_accepted_tokens": ev.num_accepted_tokens,
                    "is_all_accepted": ev.is_all_accepted,
                }
                for ev in self.request_verify_events
            ]
        return data

    @classmethod
    def from_verify_events(
        cls,
        *,
        num_speculative_tokens: int,
        request_verify_events: Sequence[RequestVerifyEvent],
        num_draft_forward_steps: int,
        num_target_verify_steps: int,
        draft_model_ms: float,
        draft_prepare_ms: float,
        draft_kv_cache_pool_bytes: int,
    ) -> SpeculativeMetrics[float]:
        """将全过程请求级验证事件明细与 Draft 耗时/显存统计聚合为
        SpeculativeMetrics。"""
        event_tuple = tuple(request_verify_events)
        accepted_per_pos = [0] * num_speculative_tokens
        proposed_per_pos = [0] * num_speculative_tokens
        num_proposed_tokens = 0
        num_accepted_tokens = 0
        for event in event_tuple:
            k = event.num_proposed_tokens
            accepted = event.num_accepted_tokens
            num_proposed_tokens += k
            num_accepted_tokens += accepted
            for pos in range(k):
                proposed_per_pos[pos] += 1
            for pos in range(accepted):
                accepted_per_pos[pos] += 1
        num_events = len(event_tuple)
        acceptance_rate = (
            num_accepted_tokens / num_proposed_tokens if num_proposed_tokens else 0.0
        )
        num_all_accepted_events = sum(1 for event in event_tuple if event.is_all_accepted)
        all_accepted_rate = num_all_accepted_events / num_events if num_events else 0.0
        mean_accepted_per_round = num_accepted_tokens / num_events if num_events else 0.0
        mean_acceptance_length = 1.0 + mean_accepted_per_round if num_events else 0.0
        acc_rate_per_pos = tuple(
            acc / prop if prop else 0.0
            for acc, prop in zip(accepted_per_pos, proposed_per_pos)
        )
        return SpeculativeMetrics(
            num_speculative_tokens=num_speculative_tokens,
            num_request_verify_events=num_events,
            num_proposed_tokens=num_proposed_tokens,
            num_accepted_tokens=num_accepted_tokens,
            acceptance_rate=acceptance_rate,
            all_accepted_rate=all_accepted_rate,
            mean_accepted_tokens_per_round=mean_accepted_per_round,
            mean_acceptance_length=mean_acceptance_length,
            num_accepted_tokens_per_pos=tuple(accepted_per_pos),
            num_proposed_tokens_per_pos=tuple(proposed_per_pos),
            acceptance_rate_per_pos=acc_rate_per_pos,
            num_draft_forward_steps=num_draft_forward_steps,
            num_target_verify_steps=num_target_verify_steps,
            draft_model_ms=draft_model_ms,
            draft_prepare_ms=draft_prepare_ms,
            draft_kv_cache_pool_bytes=draft_kv_cache_pool_bytes,
            request_verify_events=event_tuple,
        )


@dataclass(frozen=True)
class OffloadingMetrics(Generic[_MetricT]):
    """KV Cache Offloading 旁路聚合统计（支持标量 float 或统计分布 DistributionStats；
    未启用时为 None，严禁污染 ScheduleEvent.model_ms）。"""

    num_cpu_blocks: int
    cpu_pool_bytes: int
    is_cpu_pinned: bool
    transfer_backend: TransferBackendKind
    peak_used_cpu_blocks: _MetricT
    initial_offload_hit_tokens: _MetricT
    offload_hit_rate: _MetricT
    num_stored_blocks: _MetricT
    num_loaded_blocks: _MetricT
    num_sync_load_jobs: _MetricT
    num_async_load_jobs: _MetricT
    num_async_store_jobs: _MetricT
    num_evicted_cpu_blocks: _MetricT
    num_skipped_store_blocks: _MetricT
    store_bytes: _MetricT
    load_bytes: _MetricT
    store_transfer_ms: _MetricT
    load_transfer_ms: _MetricT
    store_submit_ms: _MetricT
    load_submit_ms: _MetricT
    store_gb_per_s: _MetricT
    load_gb_per_s: _MetricT
    transfer_wait_ms: _MetricT
    non_exposed_transfer_ms: _MetricT
    hidden_transfer_ratio: _MetricT
    num_overlapped_steps: _MetricT

    def to_dict(self) -> dict[str, Any]:
        """导出为标准评测记录字典结构。"""
        return {
            "num_cpu_blocks": self.num_cpu_blocks,
            "cpu_pool_bytes": self.cpu_pool_bytes,
            "is_cpu_pinned": self.is_cpu_pinned,
            "transfer_backend": self.transfer_backend,
            "peak_used_cpu_blocks": _serialize_metric(self.peak_used_cpu_blocks),
            "initial_offload_hit_tokens": _serialize_metric(
                self.initial_offload_hit_tokens
            ),
            "offload_hit_rate": _serialize_metric(self.offload_hit_rate),
            "num_stored_blocks": _serialize_metric(self.num_stored_blocks),
            "num_loaded_blocks": _serialize_metric(self.num_loaded_blocks),
            "num_sync_load_jobs": _serialize_metric(self.num_sync_load_jobs),
            "num_async_load_jobs": _serialize_metric(self.num_async_load_jobs),
            "num_async_store_jobs": _serialize_metric(self.num_async_store_jobs),
            "num_evicted_cpu_blocks": _serialize_metric(self.num_evicted_cpu_blocks),
            "num_skipped_store_blocks": _serialize_metric(self.num_skipped_store_blocks),
            "store_bytes": _serialize_metric(self.store_bytes),
            "load_bytes": _serialize_metric(self.load_bytes),
            "store_transfer_ms": _serialize_metric(self.store_transfer_ms),
            "load_transfer_ms": _serialize_metric(self.load_transfer_ms),
            "store_submit_ms": _serialize_metric(self.store_submit_ms),
            "load_submit_ms": _serialize_metric(self.load_submit_ms),
            "store_gb_per_s": _serialize_metric(self.store_gb_per_s),
            "load_gb_per_s": _serialize_metric(self.load_gb_per_s),
            "transfer_wait_ms": _serialize_metric(self.transfer_wait_ms),
            "non_exposed_transfer_ms": _serialize_metric(self.non_exposed_transfer_ms),
            "hidden_transfer_ratio": _serialize_metric(self.hidden_transfer_ratio),
            "num_overlapped_steps": _serialize_metric(self.num_overlapped_steps),
        }

    @classmethod
    def from_stats(
        cls,
        pool_specs: KVCachePoolSpecs,
        conn_stats: KVConnectorStats,
        mgr_stats: OffloadingManagerStats,
        *,
        total_prompt_tokens: int,
        store_transfer_ms: float,
        load_transfer_ms: float,
        store_submit_ms: float,
        load_submit_ms: float,
        transfer_wait_ms: float,
        num_overlapped_steps: int,
    ) -> OffloadingMetrics[float]:
        """将池规格、控制面 L2 命中/淘汰统计与数据面 DMA 耗时汇总为
        OffloadingMetrics。"""
        cpu_pool_spec = pool_specs.cpu_offload
        transfer_backend = pool_specs.offload_transfer_backend
        assert cpu_pool_spec is not None and transfer_backend is not None
        offload_hit_rate = (
            conn_stats.initial_offload_hit_tokens / total_prompt_tokens
            if total_prompt_tokens
            else 0.0
        )
        store_bytes = mgr_stats.num_stored_blocks * cpu_pool_spec.bytes_per_block
        load_bytes = mgr_stats.num_loaded_blocks * cpu_pool_spec.bytes_per_block
        # 带宽口径与 HardwarePeakSpecs.bandwidth_gbs 对齐（SI GB/s = bytes / (ms * 1e6)）
        store_gb_per_s = (
            store_bytes / (store_transfer_ms * 1e6) if store_transfer_ms > 0.0 else 0.0
        )
        load_gb_per_s = (
            load_bytes / (load_transfer_ms * 1e6) if load_transfer_ms > 0.0 else 0.0
        )
        total_transfer_ms = store_transfer_ms + load_transfer_ms
        non_exposed_transfer_ms = max(0.0, total_transfer_ms - transfer_wait_ms)
        hidden_transfer_ratio = (
            non_exposed_transfer_ms / total_transfer_ms
            if total_transfer_ms > 0.0
            else 0.0
        )
        return OffloadingMetrics(
            num_cpu_blocks=cpu_pool_spec.num_blocks,
            cpu_pool_bytes=pool_specs.cpu_offload_total_bytes,
            is_cpu_pinned=pool_specs.is_cpu_pinned,
            transfer_backend=transfer_backend,
            peak_used_cpu_blocks=mgr_stats.peak_used_cpu_blocks,
            initial_offload_hit_tokens=conn_stats.initial_offload_hit_tokens,
            offload_hit_rate=offload_hit_rate,
            num_stored_blocks=mgr_stats.num_stored_blocks,
            num_loaded_blocks=mgr_stats.num_loaded_blocks,
            num_sync_load_jobs=conn_stats.num_sync_load_jobs,
            num_async_load_jobs=conn_stats.num_async_load_jobs,
            num_async_store_jobs=conn_stats.num_async_store_jobs,
            num_evicted_cpu_blocks=mgr_stats.num_evicted_cpu_blocks,
            num_skipped_store_blocks=mgr_stats.num_skipped_store_blocks,
            store_bytes=store_bytes,
            load_bytes=load_bytes,
            store_transfer_ms=store_transfer_ms,
            load_transfer_ms=load_transfer_ms,
            store_submit_ms=store_submit_ms,
            load_submit_ms=load_submit_ms,
            store_gb_per_s=store_gb_per_s,
            load_gb_per_s=load_gb_per_s,
            transfer_wait_ms=transfer_wait_ms,
            non_exposed_transfer_ms=non_exposed_transfer_ms,
            hidden_transfer_ratio=hidden_transfer_ratio,
            num_overlapped_steps=num_overlapped_steps,
        )


@dataclass(frozen=True)
class ScheduleEvent:
    """一次模型调用（Prefill 或 Decode）及其搬移开销的调度事件记录。"""

    phase: SchedulePhase
    admitted_request_ids: tuple[int, ...]  # 本事件入场的 request_idx
    finished_request_ids: tuple[int, ...]  # 本事件结束的 request_idx
    physical_batch_size: int  # 模型实际执行的物理批行数（含 Dense 空闲/已结束 batch slot；PREFILL/PAGED 为本步执行行数）
    num_scheduled_requests: int  # 本步实际参与前向计算的活跃请求数（len(scheduled_items)，恒满足 <= physical_batch_size）
    num_active_requests: int  # 事件期间仍在占用 batch slot 的请求数
    num_generated_tokens: int  # 本事件产出的有效 Token 数
    num_scheduled_tokens: int  # 本事件计费 Token 数（透传 SchedulerOutput：PREFILL 为 padded prompt token 数）
    step_ms: float
    model_ms: float
    cache_management_ms: float
    scheduler_ms: float
    live_kv_cache_bytes: int
    kv_cache_pool_bytes: int = 0
    cache_realign_moved_bytes: int = 0
    accessed_kv_cache_tokens: int = 0
    is_oversize_prefill: bool = (
        False  # 透传 SchedulerOutput：token-budget 下队头单独超预算放行的 PREFILL
    )
    num_prefill_chunks: int = 0  # 本事件内的 prefill chunk 数（纯 DECODE 为 0）
    num_prefill_tokens: int = (
        0  # 本事件计入 Prefill 的 Token 数（MIXED 下扣除 Decode 的 1 Token/请求）
    )
    host_submit_ms: float = (
        0.0  # 模型前向 + 采样的 Host 侧提交耗时（CUDA 下不含末尾 synchronize 等待时间）
    )
    preempted_request_ids: tuple[
        int, ...
    ] = ()  # 本步因 physical block 耗尽被驱逐（recompute）的 request_idx
    num_recomputed_tokens: int = (
        0  # 本步因抢占恢复而重算的真实 Token 数（不含 prefix cache 命中跳过部分）
    )
    cudagraph_mode: CudaGraphMode = (
        CudaGraphMode.NONE
    )  # 本步 Target 实际命中的 CUDA Graph 路径（NONE / FULL_DECODE / PIECEWISE）
    cudagraph_actual_tokens: int = (
        0  # 本步命中 CUDA Graph 时实际送入模型的真实 Token 数（NONE 时为 0）
    )
    cudagraph_bucket_tokens: int = (
        0  # 本步命中 CUDA Graph 时的图桶尺寸（Token 数，NONE 时为 0）
    )
    decode_num_splits: int = (
        0  # FlashAttention Paged Decode 通路使用的 Split-KV 分片数（0 表示未进入该通路）
    )
    draft_model_ms: float = 0.0  # 本步 Draft 模型前向耗时（ms，包含在 model_ms 内；Target 耗时为 model_ms - draft_model_ms）

    def __post_init__(self) -> None:
        if self.cudagraph_bucket_tokens < 0 or self.cudagraph_actual_tokens < 0:
            raise ValueError("CUDA Graph Token 计数不可为负")
        if self.cudagraph_bucket_tokens == 0 and self.cudagraph_actual_tokens != 0:
            raise ValueError(
                "cudagraph_bucket_tokens == 0 时 cudagraph_actual_tokens 必须为 0"
            )
        if self.cudagraph_bucket_tokens > 0 and not (
            0 < self.cudagraph_actual_tokens <= self.cudagraph_bucket_tokens
        ):
            raise ValueError(
                "CUDA Graph 重放步须满足 0 < cudagraph_actual_tokens <= "
                f"cudagraph_bucket_tokens，实际为 {self.cudagraph_actual_tokens} / "
                f"{self.cudagraph_bucket_tokens}"
            )
        if self.decode_num_splits < 0:
            raise ValueError(
                f"decode_num_splits 不可为负，实际为 {self.decode_num_splits}"
            )


@dataclass(frozen=True)
class RequestAggregatedMetrics(Generic[_MetricT]):
    """请求级聚合指标：仅由一组请求的 RequestMetrics 与 SequenceOutput 决定（支持标量或
    DistributionStats）。"""

    request_count: int
    queue_ms_p50: _MetricT
    queue_ms_p95: _MetricT
    queue_ms_p99: _MetricT
    initial_remote_kv_wait_ms_p50: _MetricT
    initial_remote_kv_wait_ms_p95: _MetricT
    initial_remote_kv_wait_ms_p99: _MetricT
    prefill_ms_p50: _MetricT
    prefill_ms_p95: _MetricT
    prefill_ms_p99: _MetricT
    ttft_ms_p50: _MetricT
    ttft_ms_p95: _MetricT
    ttft_ms_p99: _MetricT
    end_to_end_ms_p50: _MetricT
    end_to_end_ms_p95: _MetricT
    end_to_end_ms_p99: _MetricT
    decode_tpot_ms_p50: _MetricT
    decode_tpot_ms_p95: _MetricT
    decode_tpot_ms_p99: _MetricT
    itl_ms_p50: _MetricT
    itl_ms_p95: _MetricT
    itl_ms_p99: _MetricT
    itl_ms_max: _MetricT
    num_computed_prompt_tokens: (
        _MetricT  # 实际送入前向的 Prompt Token 数（扣除 L1 与 L2 外部缓存首次命中）
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_count": self.request_count,
            "queue_ms_p50": _serialize_metric(self.queue_ms_p50),
            "queue_ms_p95": _serialize_metric(self.queue_ms_p95),
            "queue_ms_p99": _serialize_metric(self.queue_ms_p99),
            "initial_remote_kv_wait_ms_p50": _serialize_metric(
                self.initial_remote_kv_wait_ms_p50
            ),
            "initial_remote_kv_wait_ms_p95": _serialize_metric(
                self.initial_remote_kv_wait_ms_p95
            ),
            "initial_remote_kv_wait_ms_p99": _serialize_metric(
                self.initial_remote_kv_wait_ms_p99
            ),
            "prefill_ms_p50": _serialize_metric(self.prefill_ms_p50),
            "prefill_ms_p95": _serialize_metric(self.prefill_ms_p95),
            "prefill_ms_p99": _serialize_metric(self.prefill_ms_p99),
            "ttft_ms_p50": _serialize_metric(self.ttft_ms_p50),
            "ttft_ms_p95": _serialize_metric(self.ttft_ms_p95),
            "ttft_ms_p99": _serialize_metric(self.ttft_ms_p99),
            "end_to_end_ms_p50": _serialize_metric(self.end_to_end_ms_p50),
            "end_to_end_ms_p95": _serialize_metric(self.end_to_end_ms_p95),
            "end_to_end_ms_p99": _serialize_metric(self.end_to_end_ms_p99),
            "decode_tpot_ms_p50": _serialize_metric(self.decode_tpot_ms_p50),
            "decode_tpot_ms_p95": _serialize_metric(self.decode_tpot_ms_p95),
            "decode_tpot_ms_p99": _serialize_metric(self.decode_tpot_ms_p99),
            "itl_ms_p50": _serialize_metric(self.itl_ms_p50),
            "itl_ms_p95": _serialize_metric(self.itl_ms_p95),
            "itl_ms_p99": _serialize_metric(self.itl_ms_p99),
            "itl_ms_max": _serialize_metric(self.itl_ms_max),
            "num_computed_prompt_tokens": _serialize_metric(
                self.num_computed_prompt_tokens
            ),
        }


def compute_request_aggregated_metrics(
    requests: Sequence[RequestMetrics],
    sequences: Sequence[SequenceOutput],
) -> RequestAggregatedMetrics[float]:
    """计算一组请求的延迟分位数与实际计算 Prompt Token 数（全量与具名请求组共用）。"""
    itls = [itl for r in requests for itl in r.inter_token_latencies_ms]
    # 仅对产出 >1 个 Token 的请求定义 TPOT，
    # 跳过单 Token 请求（无 Decode 阶段）避免 0.0 ms 污染分位数。
    decode_tpots = [r.decode_tpot_ms for r in requests if r.num_output_tokens > 1]
    num_computed_prompt_tokens = sum(
        s.prompt_len
        - s.initial_prefix_cache_hit_tokens
        - s.initial_external_cache_hit_tokens
        for s in sequences
    )
    queue_vals = [r.queue_ms for r in requests]
    initial_remote_kv_wait_vals = [r.initial_remote_kv_wait_ms for r in requests]
    prefill_vals = [r.prefill_ms for r in requests]
    ttft_vals = [r.ttft_ms for r in requests]
    e2e_vals = [r.end_to_end_ms for r in requests]
    return RequestAggregatedMetrics(
        request_count=len(requests),
        queue_ms_p50=percentile(queue_vals, 50),
        queue_ms_p95=percentile(queue_vals, 95),
        queue_ms_p99=percentile(queue_vals, 99),
        initial_remote_kv_wait_ms_p50=percentile(initial_remote_kv_wait_vals, 50),
        initial_remote_kv_wait_ms_p95=percentile(initial_remote_kv_wait_vals, 95),
        initial_remote_kv_wait_ms_p99=percentile(initial_remote_kv_wait_vals, 99),
        prefill_ms_p50=percentile(prefill_vals, 50),
        prefill_ms_p95=percentile(prefill_vals, 95),
        prefill_ms_p99=percentile(prefill_vals, 99),
        ttft_ms_p50=percentile(ttft_vals, 50),
        ttft_ms_p95=percentile(ttft_vals, 95),
        ttft_ms_p99=percentile(ttft_vals, 99),
        end_to_end_ms_p50=percentile(e2e_vals, 50),
        end_to_end_ms_p95=percentile(e2e_vals, 95),
        end_to_end_ms_p99=percentile(e2e_vals, 99),
        decode_tpot_ms_p50=percentile(decode_tpots, 50),
        decode_tpot_ms_p95=percentile(decode_tpots, 95),
        decode_tpot_ms_p99=percentile(decode_tpots, 99),
        itl_ms_p50=percentile(itls, 50),
        itl_ms_p95=percentile(itls, 95),
        itl_ms_p99=percentile(itls, 99),
        itl_ms_max=max(itls, default=0.0),
        num_computed_prompt_tokens=num_computed_prompt_tokens,
    )


@dataclass(frozen=True)
class ScheduleMetrics(RequestAggregatedMetrics[_MetricT]):
    """一次或多次调度运行的调度器专属聚合指标：继承请求级聚合指标并扩展步进/引擎级指标。"""

    max_running_requests: int
    makespan_ms: _MetricT
    busy_ms: _MetricT
    cache_management_ms: _MetricT
    cache_management_fraction: _MetricT
    scheduler_ms: _MetricT
    num_prefill_steps: _MetricT
    num_decode_steps: _MetricT
    num_mixed_steps: (
        _MetricT  # ragged-batch 下同一步同时包含 Decode 与 Prefill chunk 的混批步数
    )
    max_consecutive_prefill_steps: _MetricT  # 最长连续纯 PREFILL 事件数：衡量 Prefill burst 对在途 Decode 的阻塞（MIXED 不阻塞 Decode）
    num_oversize_prefill_steps: _MetricT
    num_prefill_chunks: (
        _MetricT  # 含 Prefill 的步内各请求的 Prompt 区间总数；非 chunked 策略下等于请求数
    )
    max_prefill_step_tokens: _MetricT  # 含 Prefill 的单步最大计费 token 数（chunked-prefill / ragged-batch 下 <= token_budget）
    mean_prefill_step_tokens: _MetricT  # 含 Prefill 步（PREFILL / MIXED）的平均单步计费 token 数；无含 Prefill 步时为 0.0
    max_prefill_step_ms: _MetricT  # 含 Prefill 的单步最长耗时：在途 Decode 延迟波动的上界
    mean_decode_step_ms: _MetricT  # 纯 Decode 步（SchedulePhase.DECODE）的平均单步耗时；无纯 Decode 步时为 0.0
    mean_mixed_step_ms: (
        _MetricT  # P+D 混批步（SchedulePhase.MIXED）的平均单步耗时；无混批步时为 0.0
    )
    host_submit_ms: _MetricT  # 全部调度步累计的 Host 侧前向/采样提交耗时（CUDA 下不含同步等待 GPU 完成）
    mean_decode_host_submit_ms: (
        _MetricT  # 纯 Decode 步的平均单步 Host 提交耗时；无纯 Decode 步时为 0.0
    )
    mean_mixed_host_submit_ms: (
        _MetricT  # P+D 混批步的平均单步 Host 提交耗时；无混批步时为 0.0
    )
    num_preemptions: _MetricT  # 全过程因 physical block 耗尽触发 recompute 抢占的总次数
    num_recomputed_tokens: (
        _MetricT  # 全过程因抢占恢复而重算的真实 Token 总数（不含 prefix cache 命中）
    )
    num_full_cudagraph_steps: _MetricT  # Target 走 Full Decode CUDA Graph 的步数
    num_piecewise_cudagraph_steps: _MetricT  # Target 走 Piecewise CUDA Graph 的步数
    num_eager_steps: _MetricT  # Target 走 Eager 路径的步数
    num_split_kv_decode_steps: (
        _MetricT  # FlashAttention Decode 触发 Split-KV（num_splits > 1）的步数
    )
    cudagraph_padding_efficiency: _MetricT | None = (
        None  # CUDA Graph 重放步分桶有效率：sum(actual) / sum(padded)；无图重放步时为 None
    )
    mean_decode_num_splits: _MetricT | None = (
        None  # FlashAttention Decode 通路平均 Split-KV 分片数；未进入该通路时为 None
    )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            **super().to_dict(),
            "max_running_requests": self.max_running_requests,
            "makespan_ms": _serialize_metric(self.makespan_ms),
            "busy_ms": _serialize_metric(self.busy_ms),
            "cache_management_ms": _serialize_metric(self.cache_management_ms),
            "cache_management_fraction": _serialize_metric(
                self.cache_management_fraction
            ),
            "scheduler_ms": _serialize_metric(self.scheduler_ms),
            "num_prefill_steps": _serialize_metric(self.num_prefill_steps),
            "num_decode_steps": _serialize_metric(self.num_decode_steps),
            "num_mixed_steps": _serialize_metric(self.num_mixed_steps),
            "max_consecutive_prefill_steps": _serialize_metric(
                self.max_consecutive_prefill_steps
            ),
            "num_oversize_prefill_steps": _serialize_metric(
                self.num_oversize_prefill_steps
            ),
            "num_prefill_chunks": _serialize_metric(self.num_prefill_chunks),
            "max_prefill_step_tokens": _serialize_metric(self.max_prefill_step_tokens),
            "mean_prefill_step_tokens": _serialize_metric(self.mean_prefill_step_tokens),
            "max_prefill_step_ms": _serialize_metric(self.max_prefill_step_ms),
            "mean_decode_step_ms": _serialize_metric(self.mean_decode_step_ms),
            "mean_mixed_step_ms": _serialize_metric(self.mean_mixed_step_ms),
            "host_submit_ms": _serialize_metric(self.host_submit_ms),
            "mean_decode_host_submit_ms": _serialize_metric(
                self.mean_decode_host_submit_ms
            ),
            "mean_mixed_host_submit_ms": _serialize_metric(
                self.mean_mixed_host_submit_ms
            ),
            "num_preemptions": _serialize_metric(self.num_preemptions),
            "num_recomputed_tokens": _serialize_metric(self.num_recomputed_tokens),
            "num_full_cudagraph_steps": _serialize_metric(self.num_full_cudagraph_steps),
            "num_piecewise_cudagraph_steps": _serialize_metric(
                self.num_piecewise_cudagraph_steps
            ),
            "num_eager_steps": _serialize_metric(self.num_eager_steps),
            "num_split_kv_decode_steps": _serialize_metric(
                self.num_split_kv_decode_steps
            ),
        }
        if self.cudagraph_padding_efficiency is not None:
            data["cudagraph_padding_efficiency"] = _serialize_metric(
                self.cudagraph_padding_efficiency
            )
        if self.mean_decode_num_splits is not None:
            data["mean_decode_num_splits"] = _serialize_metric(
                self.mean_decode_num_splits
            )
        return data


def _max_consecutive_prefill_steps(events: Sequence[ScheduleEvent]) -> int:
    longest = streak = 0
    for event in events:
        streak = streak + 1 if event.phase is SchedulePhase.PREFILL else 0
        longest = max(longest, streak)
    return longest


def estimate_capture_break_even_decode_steps(
    capture_ms: float,
    baseline_decode_step_ms: float,
    cudagraph_decode_step_ms: float,
) -> float | None:
    """估算摊平 CUDA Graph 录制耗时所需的 Decode 步数：capture_ms / 每步节省时间。

    仅当单步 Decode 存在正向加速（baseline_decode_step_ms > cudagraph_decode_step_ms）时返
    回浮点步数；
    无加速或退化时返回 None。
    """
    saved_per_step_ms = baseline_decode_step_ms - cudagraph_decode_step_ms
    if saved_per_step_ms <= 0.0:
        return None
    return capture_ms / saved_per_step_ms


def compute_host_submit_reduction(
    baseline_host_submit_ms: float,
    optimized_host_submit_ms: float,
) -> float | None:
    """计算相对基线的 Host 提交耗时下降比例：(baseline - optimized) / baseline。

    baseline_host_submit_ms <= 0 时返回 None；正值表示下降（如 0.99 表示下降 99%），负值表
    示回退。
    """
    if baseline_host_submit_ms <= 0.0:
        return None
    return (baseline_host_submit_ms - optimized_host_submit_ms) / baseline_host_submit_ms


def summarize_schedule(
    batching_method: BatchingMethod,
    states: Sequence[RequestState],
    events: Sequence[ScheduleEvent],
    max_running_requests: int,
    peak_allocated_mb: float,
    peak_reserved_mb: float,
    baseline_mb: float = 0.0,
    e2e_wall_ms: float | None = None,
    is_cuda: bool = False,
    kv_cache_config: KVCacheConfig | None = None,
    paged_cache_profile: PagedCacheProfile | None = None,
    cudagraph_capture_profile: CudaGraphCaptureProfile | None = None,
    op_breakdown: OpLatencyBreakdown | None = None,
    first_token_logits: tuple[torch.Tensor, ...] | None = None,
    all_step_logits: tuple[torch.Tensor, ...] | None = None,
    speculative_metrics: SpeculativeMetrics[float] | None = None,
    offloading_metrics: OffloadingMetrics[float] | None = None,
) -> Any:
    """把运行结束后的请求状态与事件流汇总为 ScheduleResult（固定批次与 Continuous
    共用）。"""
    from mini_infra.engine.results import ScheduleResult

    resolved_kv_config = (
        kv_cache_config if kv_cache_config is not None else DenseCacheConfig()
    )

    requests = [state.to_request_metrics() for state in states]
    completion_step_by_request_idx = {
        request_idx: step_idx + 1
        for step_idx, e in enumerate(events)
        for request_idx in e.finished_request_ids
    }
    sequences = [
        state.to_sequence_output(
            completion_step=completion_step_by_request_idx.get(
                state.request.request_idx, len(events)
            )
        )
        for state in states
    ]

    makespan_ms = max(r.completion_ms for r in requests) - min(
        r.arrival_ms for r in requests
    )
    transfer_wait_ms = (
        offloading_metrics.transfer_wait_ms if offloading_metrics is not None else 0.0
    )
    busy_ms = sum(e.step_ms for e in events) + transfer_wait_ms
    model_ms = sum(e.model_ms for e in events)
    cache_ms = sum(e.cache_management_ms for e in events)
    scheduler_ms = sum(e.scheduler_ms for e in events)
    host_submit_ms = sum(e.host_submit_ms for e in events)
    pure_prefill_events = [e for e in events if e.phase is SchedulePhase.PREFILL]
    decode_events = [e for e in events if e.phase is SchedulePhase.DECODE]
    mixed_events = [e for e in events if e.phase is SchedulePhase.MIXED]
    prefill_bearing_events = [
        e for e in events if e.phase in (SchedulePhase.PREFILL, SchedulePhase.MIXED)
    ]
    total_prefill_step_ms = sum(e.step_ms for e in prefill_bearing_events)
    e2e_wall_ms = e2e_wall_ms if e2e_wall_ms is not None else busy_ms
    num_output_tokens = sum(r.num_output_tokens for r in requests)
    total_executed_slots = sum(e.physical_batch_size for e in events)
    total_scheduled_requests = sum(e.num_scheduled_requests for e in events)
    capacity_area = sum(e.num_active_requests * e.step_ms for e in events)
    mib = 1024**2

    slot_util = (
        total_scheduled_requests / total_executed_slots if total_executed_slots else 0.0
    )
    running_capacity_util = (
        capacity_area / (max_running_requests * busy_ms) if busy_ms else 0.0
    )
    peak_live_kv_cache_mb = max((e.live_kv_cache_bytes for e in events), default=0) / mib
    peak_kv_cache_pool_mb = max((e.kv_cache_pool_bytes for e in events), default=0) / mib
    cache_realign_moved_bytes = sum(e.cache_realign_moved_bytes for e in events)
    accessed_kv_cache_tokens = sum(e.accessed_kv_cache_tokens for e in events)

    req_agg_metrics = compute_request_aggregated_metrics(requests, sequences)
    num_prompt_tokens = sum(state.request.prompt_len for state in states)
    # 实际送入前向的有效 Prompt Token 数：prefix cache 命中部分不参与 Prefill 计算（未启用
    # 时等于 num_prompt_tokens）
    num_computed_prompt_tokens = int(req_agg_metrics.num_computed_prompt_tokens)
    num_padded_prompt_tokens = sum(
        e.num_prefill_tokens if e.num_prefill_tokens > 0 else e.num_scheduled_tokens
        for e in prefill_bearing_events
    )
    if num_padded_prompt_tokens == 0:
        num_padded_prompt_tokens = num_computed_prompt_tokens
    padding_efficiency = (
        num_computed_prompt_tokens / num_padded_prompt_tokens
        if num_padded_prompt_tokens
        else 0.0
    )

    exec_metrics = compute_execution_metrics(
        e2e_wall_ms=e2e_wall_ms,
        e2e_model_ms=model_ms,
        busy_ms=busy_ms,
        num_output_tokens=num_output_tokens,
        num_requests=len(requests),
        is_cuda=is_cuda,
        num_prompt_tokens=num_prompt_tokens,
        num_padded_prompt_tokens=num_padded_prompt_tokens,
        prefill_ms=total_prefill_step_ms,
    )
    memory = MemoryProfile(
        baseline_mb=baseline_mb,
        prefill_mb=None,
        peak_allocated_mb=peak_allocated_mb,
        peak_reserved_mb=peak_reserved_mb,
        kv_cache=KVCacheProfile(
            peak_live_kv_cache_mb=peak_live_kv_cache_mb,
            peak_kv_cache_pool_mb=peak_kv_cache_pool_mb,
            cache_realign_moved_bytes=cache_realign_moved_bytes,
            accessed_kv_cache_tokens=accessed_kv_cache_tokens,
            paged_cache=paged_cache_profile,
        ),
    )
    batch_info: BatchScheduleInfo[float] = BatchScheduleInfo(
        padding_efficiency=padding_efficiency,
        slot_utilization=slot_util,
        running_capacity_utilization=running_capacity_util,
    )
    cg_bucket_total = sum(e.cudagraph_bucket_tokens for e in events)
    cg_actual_total = sum(e.cudagraph_actual_tokens for e in events)
    cudagraph_padding_efficiency = (
        cg_actual_total / cg_bucket_total if cg_bucket_total > 0 else None
    )
    flash_decode_events = [e for e in events if e.decode_num_splits > 0]
    num_split_kv_decode_steps = sum(
        1 for e in flash_decode_events if e.decode_num_splits > 1
    )
    mean_decode_num_splits = (
        sum(e.decode_num_splits for e in flash_decode_events) / len(flash_decode_events)
        if flash_decode_events
        else None
    )

    req_agg_kwargs = {
        f.name: getattr(req_agg_metrics, f.name) for f in fields(RequestAggregatedMetrics)
    }
    schedule_metrics: ScheduleMetrics[float] = ScheduleMetrics(
        **req_agg_kwargs,
        max_running_requests=max_running_requests,
        makespan_ms=makespan_ms,
        busy_ms=busy_ms,
        cache_management_ms=cache_ms,
        cache_management_fraction=cache_ms / busy_ms if busy_ms else 0.0,
        scheduler_ms=scheduler_ms,
        num_prefill_steps=len(pure_prefill_events),
        num_decode_steps=len(decode_events),
        num_mixed_steps=len(mixed_events),
        max_consecutive_prefill_steps=_max_consecutive_prefill_steps(events),
        num_oversize_prefill_steps=sum(1 for e in events if e.is_oversize_prefill),
        num_prefill_chunks=sum(
            e.num_prefill_chunks if e.num_prefill_chunks > 0 else e.physical_batch_size
            for e in prefill_bearing_events
        ),
        max_prefill_step_tokens=max(
            (e.num_scheduled_tokens for e in prefill_bearing_events), default=0
        ),
        mean_prefill_step_tokens=(
            sum(e.num_scheduled_tokens for e in prefill_bearing_events)
            / len(prefill_bearing_events)
            if prefill_bearing_events
            else 0.0
        ),
        max_prefill_step_ms=max((e.step_ms for e in prefill_bearing_events), default=0.0),
        mean_decode_step_ms=(
            sum(e.step_ms for e in decode_events) / len(decode_events)
            if decode_events
            else 0.0
        ),
        mean_mixed_step_ms=(
            sum(e.step_ms for e in mixed_events) / len(mixed_events)
            if mixed_events
            else 0.0
        ),
        host_submit_ms=host_submit_ms,
        mean_decode_host_submit_ms=(
            sum(e.host_submit_ms for e in decode_events) / len(decode_events)
            if decode_events
            else 0.0
        ),
        mean_mixed_host_submit_ms=(
            sum(e.host_submit_ms for e in mixed_events) / len(mixed_events)
            if mixed_events
            else 0.0
        ),
        num_preemptions=sum(len(e.preempted_request_ids) for e in events),
        num_recomputed_tokens=sum(e.num_recomputed_tokens for e in events),
        num_full_cudagraph_steps=sum(
            1 for e in events if e.cudagraph_mode is CudaGraphMode.FULL_DECODE
        ),
        num_piecewise_cudagraph_steps=sum(
            1 for e in events if e.cudagraph_mode is CudaGraphMode.PIECEWISE
        ),
        num_eager_steps=sum(1 for e in events if e.cudagraph_mode is CudaGraphMode.NONE),
        num_split_kv_decode_steps=num_split_kv_decode_steps,
        cudagraph_padding_efficiency=cudagraph_padding_efficiency,
        mean_decode_num_splits=mean_decode_num_splits,
    )
    trace = GenerationTrace(
        step_latencies_ms=[event.step_ms for event in events],
        num_active_tokens_per_step=[event.num_generated_tokens for event in events],
        logits_trace=None,
    )
    return ScheduleResult(
        sequences=sequences,
        metrics=exec_metrics,
        memory=memory,
        trace=trace,
        batch_size=len(requests),
        op_breakdown=op_breakdown,
        batch_info=batch_info,
        schedule_metrics=schedule_metrics,
        events=list(events),
        request_metrics=requests,
        batching_method=batching_method,
        kv_cache_config=resolved_kv_config,
        cudagraph_capture_profile=cudagraph_capture_profile,
        first_token_logits=first_token_logits,
        all_step_logits=all_step_logits,
        speculative_metrics=speculative_metrics,
        offloading_metrics=offloading_metrics,
    )


__all__ = [
    "BatchScheduleInfo",
    "CudaGraphCaptureProfile",
    "ExecutionMetrics",
    "GenerationTrace",
    "KVCacheProfile",
    "MemoryProfile",
    "OffloadingMetrics",
    "PagedCacheProfile",
    "PiecewiseCaptureProfile",
    "RequestAggregatedMetrics",
    "RequestVerifyEvent",
    "ScheduleEvent",
    "ScheduleMetrics",
    "SpeculativeMetrics",
    "build_memory_profile",
    "compute_execution_metrics",
    "compute_host_submit_reduction",
    "compute_request_aggregated_metrics",
    "estimate_capture_break_even_decode_steps",
    "summarize_repeated_cudagraph_capture_profiles",
    "summarize_repeated_kv_cache_profiles",
    "summarize_repeated_paged_cache_profiles",
    "summarize_schedule",
]
