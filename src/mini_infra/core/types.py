"""control plane 基础数据结构体（LogitsCaptureMode、SequenceOutput、RequestMetrics）。

注意：此模块处于纯 CPU control plane，严禁 import torch 或引入任何 GPU 张量操作。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

LogitsCaptureMode = Literal["none", "first-token", "all-steps"]


@dataclass(frozen=True)
class SequenceOutput:
    """单个请求的生成序列输出（Offline 与 Serving 共享）。"""

    request_idx: int
    token_ids: list[int]
    prompt_len: int
    output_len: int
    finish_reason: (
        str  # 结束原因: "stop"（命中 EOS）或 "max_tokens"（达到 Token 预算上限）
    )
    completion_step: int | None = None
    initial_prefix_cache_hit_tokens: int = (
        0  # GPU L1 prefix cache 命中、跳过 Prefill 计算的 Prompt Token 数
    )
    initial_external_cache_hit_tokens: int = (
        0  # 外部 L2 缓存命中、跳过 Prefill 计算的 Prompt Token 数
    )


@dataclass(frozen=True)
class RequestMetrics:
    """单个请求在逻辑时间线上的关键时间戳与延迟指标（单位 ms）。

    TTFT 严格三分拆解（各项恒非负）：
        ttft_ms == queue_ms + initial_remote_kv_wait_ms + prefill_ms
    - queue_ms:                  首次入场前在 WaitingQueue 纯排队等待耗时；
    - initial_remote_kv_wait_ms: 首次入场前在 WAITING_FOR_REMOTE_KVS 等待异步 L2 KV
                                 加载的逻辑停留时长（不含抢占恢复，未触发时为 0.0）；
    - prefill_ms:                首次入场 RunningQueue 后至产出首 Token 的 Prefill
                                 耗时。
    """

    request_idx: int
    arrival_ms: float
    admitted_ms: float
    first_token_ms: float
    completion_ms: float
    num_output_tokens: int
    token_times_ms: tuple[float, ...]
    initial_remote_kv_wait_ms: float = 0.0

    @property
    def queue_ms(self) -> float:
        """首次入场前在 WaitingQueue 纯排队等待耗时（剥离
        initial_remote_kv_wait_ms）。"""
        return max(
            0.0, self.admitted_ms - self.arrival_ms - self.initial_remote_kv_wait_ms
        )

    @property
    def prefill_ms(self) -> float:
        """从入场调度到产出首 Token 的 Prefill 阶段耗时（剥离 queue_ms 与
        initial_remote_kv_wait_ms，满足 ttft_ms == queue_ms +
        initial_remote_kv_wait_ms + prefill_ms）。"""
        return self.first_token_ms - self.admitted_ms

    @property
    def ttft_ms(self) -> float:
        return self.first_token_ms - self.arrival_ms

    @property
    def end_to_end_ms(self) -> float:
        return self.completion_ms - self.arrival_ms

    @property
    def decode_tpot_ms(self) -> float:
        """单请求平均 Decode TPOT：`(completion_ms - first_token_ms) / (output - 1)`。

        Speculative Decoding 单步产出多个 Token 时，itl_ms_p50 会因批内零间隔坍塌；
        decode_tpot_ms 衡量首 Token 后的真实平均 Decode 延迟（单 Token 为 0.0）。
        """
        if self.num_output_tokens <= 1:
            return 0.0
        return (self.completion_ms - self.first_token_ms) / (self.num_output_tokens - 1)

    @property
    def inter_token_latencies_ms(self) -> list[float]:
        return [
            right - left
            for left, right in zip(self.token_times_ms, self.token_times_ms[1:])
        ]


def collapse_uniform(values: Sequence[Any]) -> Any:
    """若序列所有元素相等则折叠为标量，否则返回元组（用于评测结果序列化与紧凑展示）。"""
    if not values:
        return ()
    first = values[0]
    if all(v == first for v in values):
        return first
    return tuple(values)


__all__ = [
    "LogitsCaptureMode",
    "RequestMetrics",
    "SequenceOutput",
    "collapse_uniform",
]
