"""生成结果基类容器、调度结果与输出对齐。"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from mini_infra.config import (
    BatchingMethod,
    DenseCacheConfig,
    KVCacheConfig,
)
from mini_infra.core.types import (
    RequestMetrics,
    SequenceOutput,
)
from mini_infra.engine.metrics import (
    BatchScheduleInfo,
    CudaGraphCaptureProfile,
    ExecutionMetrics,
    GenerationTrace,
    MemoryProfile,
    OffloadingMetrics,
    ScheduleEvent,
    ScheduleMetrics,
    SpeculativeMetrics,
)
from mini_infra.profiling import OpLatencyBreakdown


def pad_output_tokens(
    sequences: Sequence[SequenceOutput],
    request_idx: int | Sequence[int] | None = None,
    pad_token_id: int = 0,
) -> torch.Tensor:
    """从 SequenceOutput 列表动态计算并返回对齐输出张量（GenerationResult 与
    ScheduleResult 共用）。

    Args:
        sequences: 请求序列输出列表。
        request_idx: 单个请求 index (int)、请求 index 序列 (list/tuple) 或 None。
            - 若传入单个 int：返回该请求的 1D 输出张量 [output_len]；若未找到引发
              IndexError。
            - 若传入 Sequence[int]：按指定顺序返回选定请求的 2D 对齐张量
              [len(request_idx), max_output_len]。
            - 若为 None（默认）：返回整个批次的 2D 对齐张量 [B, max_output_len]。
        pad_token_id: 填充 token ID，默认为 0。仅在 2D 对齐时生效。
    """
    if isinstance(request_idx, int):
        for seq in sequences:
            if seq.request_idx == request_idx:
                return torch.tensor(seq.token_ids, dtype=torch.long)
        raise IndexError(f"Request index {request_idx} not found in sequences")

    if request_idx is not None:
        seq_map = {seq.request_idx: seq for seq in sequences}
        selected_seqs: Sequence[SequenceOutput] = []
        for target_idx in request_idx:
            if target_idx not in seq_map:
                raise IndexError(f"Request index {target_idx} not found in sequences")
            selected_seqs.append(seq_map[target_idx])
    else:
        selected_seqs = sequences

    if not selected_seqs:
        return torch.empty((0, 0), dtype=torch.long)

    max_output_len = max((seq.output_len for seq in selected_seqs), default=0)
    tensor = torch.full(
        (len(selected_seqs), max_output_len), pad_token_id, dtype=torch.long
    )
    for row_idx, seq in enumerate(selected_seqs):
        if seq.token_ids:
            tensor[row_idx, : seq.output_len] = torch.tensor(
                seq.token_ids, dtype=torch.long
            )
    return tensor


@dataclass(frozen=True)
class GenerationResult:
    """所有文本生成模式的公共结果基类契约（仅承载跨引擎共享字段与 ExecutionMetrics）。

    first_token_logits: 按 sequences 次序排列的逐请求首 Token Logits（[vocab_size],
    float32, cpu），仅在 logits_capture 为 "first-token" / "all-steps" 时非空。
    """

    sequences: list[SequenceOutput]
    metrics: ExecutionMetrics[float]
    memory: MemoryProfile
    trace: GenerationTrace
    batch_size: int
    op_breakdown: OpLatencyBreakdown | None = None
    batch_info: BatchScheduleInfo[float] | None = None
    first_token_logits: tuple[torch.Tensor, ...] | None = None

    def __post_init__(self) -> None:
        if self.first_token_logits is not None:
            for request_idx, t in enumerate(self.first_token_logits):
                if t.device.type != "cpu":
                    raise ValueError(
                        "first_token_logits 元素必须驻留在 CPU 设备上，"
                        f"但在索引 {request_idx} 处检测到 device='{t.device}'"
                    )

    def padded_output_tokens(
        self,
        request_idx: int | Sequence[int] | None = None,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        """从 sequences 动态计算并返回对齐输出张量。"""
        return pad_output_tokens(
            self.sequences, request_idx=request_idx, pad_token_id=pad_token_id
        )


@dataclass(frozen=True)
class ScheduleResult(GenerationResult):
    """批调度运行的顶层不可变结果容器（继承公共 GenerationResult 并扩展非空调度专属字
    段）。"""

    schedule_metrics: ScheduleMetrics[float] = field(kw_only=True)
    events: list[ScheduleEvent] = field(kw_only=True)
    request_metrics: list[RequestMetrics] = field(kw_only=True)
    batching_method: BatchingMethod = BatchingMethod.CONTINUOUS
    kv_cache_config: KVCacheConfig = DenseCacheConfig()
    cudagraph_capture_profile: CudaGraphCaptureProfile | None = None
    speculative_metrics: SpeculativeMetrics[float] | None = None
    offloading_metrics: OffloadingMetrics[float] | None = None
    all_step_logits: tuple[torch.Tensor, ...] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.all_step_logits is not None:
            for request_idx, t in enumerate(self.all_step_logits):
                if t.device.type != "cpu":
                    raise ValueError(
                        "all_step_logits 元素必须驻留在 CPU 设备上，"
                        f"但在索引 {request_idx} 处检测到 device='{t.device}'"
                    )


__all__ = [
    "GenerationResult",
    "ScheduleResult",
    "pad_output_tokens",
]
