"""请求与可变运行态：调度队列中的请求生命周期状态模型。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mini_infra.core.types import RequestMetrics, SequenceOutput


def _require(value: float | None, name: str, request_idx: int) -> float:
    if value is None:
        raise RuntimeError(f"请求 {request_idx} 未完成调度，缺少 {name}")
    return value


class RequestStatus(str, Enum):
    """请求生命周期状态（WAITING / WAITING_FOR_REMOTE_KVS / PREEMPTED / RUNNING /
    FINISHED）。"""

    WAITING = "waiting"
    WAITING_FOR_REMOTE_KVS = "waiting_for_remote_kvs"
    PREEMPTED = "preempted"
    RUNNING = "running"
    FINISHED = "finished"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Request:
    """单个请求的不可变输入载荷（逻辑时间线上的到达时间，不涉及真实 sleep）。"""

    request_idx: int
    token_ids: tuple[int, ...]
    max_new_tokens: int
    arrival_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.request_idx < 0:
            raise ValueError("request_idx 不能为负数")
        if not self.token_ids:
            raise ValueError("Prompt Token 不能为空")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens 必须大于 0")
        if self.arrival_ms < 0:
            raise ValueError("arrival_ms 不能小于 0")

    @property
    def prompt_len(self) -> int:
        return len(self.token_ids)


@dataclass
class RequestState:
    """请求在调度过程中的可变运行态（batch slot、统一逻辑 Token 序列与关键时间戳）。"""

    request: Request
    status: RequestStatus = RequestStatus.WAITING
    all_token_ids: list[int] = field(
        init=False
    )  # 统一逻辑 Token 序列（Prompt [:prompt_len] + 已确认生成 Token [prompt_len:]，抢占时不清空）
    batch_slot_idx: int | None = None
    cache_length: int = (
        0  # 已调度写入 KV Cache 的 Token 数：Prefill / 重算按区间推进，Decode 逐步 +1
    )
    max_computed_tokens: int = (
        0  # 历史已写入 KV Cache 的最高水位（抢占时不归零，用于精确界定重算重叠区间）
    )
    initial_prefix_cache_hit_tokens: int = (
        0  # 首次入场时 GPU L1 prefix cache 命中、跳过 Prefill 计算的 Prompt Token 数
    )
    initial_external_cache_hit_tokens: int = (
        0  # 首次入场时 L2 外部缓存命中、跳过 Prefill 计算的 Prompt Token 数
    )
    pending_external_load_tokens: int = (
        0  # WAITING_FOR_REMOTE_KVS 在途异步 H2D 加载的满块 Token 数
    )
    num_preemptions: int = 0
    num_recomputed_tokens: int = 0
    spec_token_ids: list[int] = field(
        default_factory=list
    )  # 上一步 Draft 提出的待校验候选 Token（未验证，不写入 all_token_ids）
    admitted_ms: float | None = None
    initial_remote_kv_wait_ms: float = (
        0.0  # 首次入场前在 WAITING_FOR_REMOTE_KVS 累计停留的逻辑时长（ms，不含抢占恢复）
    )
    initial_remote_kv_wait_start_ms: float | None = (
        None  # 首次入场前进入 WAITING_FOR_REMOTE_KVS 时的逻辑时钟（离开时结算清零）
    )
    first_token_ms: float | None = None
    completion_ms: float | None = None
    token_times_ms: list[float] = field(default_factory=list)
    finish_reason: str = "max_tokens"  # "stop"（命中 EOS）或 "max_tokens"（达到预算上限）

    def __post_init__(self) -> None:
        self.all_token_ids = list(self.request.token_ids)

    @property
    def num_tokens(self) -> int:
        """当前逻辑序列总长度（Prompt + 已生成 Token）。"""
        return len(self.all_token_ids)

    @property
    def num_output_tokens(self) -> int:
        """当前已生成的输出 Token 数。"""
        return len(self.all_token_ids) - self.request.prompt_len

    @property
    def output_token_ids(self) -> list[int]:
        """当前已生成的输出 Token 副本（Prompt 之后的后缀）。"""
        return self.all_token_ids[self.request.prompt_len :]

    @property
    def is_prefilling(self) -> bool:
        """已入场但仍处于 Prefill / 抢占重算阶段（Prompt 未写满，或重算剩余未缓存 Token >
        1）。"""
        return self.status is RequestStatus.RUNNING and (
            self.cache_length < self.request.prompt_len
            or self.cache_length < self.num_tokens - 1
        )

    def mark_preempted(self) -> None:
        """将请求标记为被抢占（recompute）：释放槽位与 KV 进度并置为 PREEMPTED，保留已生成
        Token 与历史时间戳。"""
        assert self.initial_remote_kv_wait_start_ms is None
        self.status = RequestStatus.PREEMPTED
        self.batch_slot_idx = None
        self.cache_length = 0
        self.pending_external_load_tokens = 0
        self.spec_token_ids.clear()
        self.num_preemptions += 1

    def append_token(
        self,
        token_id: int,
        timestamp_ms: float,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
    ) -> bool:
        """追加一个生成的 Token 并记录时间戳；若触发结束条件（EOS 或预算耗尽）则记录完成元
        数据并返回 True。"""
        self.all_token_ids.append(token_id)
        self.token_times_ms.append(timestamp_ms)
        if self.first_token_ms is None:
            self.first_token_ms = timestamp_ms

        reached_eos = (
            stop_on_eos and eos_token_id is not None and token_id == eos_token_id
        )
        if reached_eos or self.num_output_tokens >= self.request.max_new_tokens:
            self.completion_ms = timestamp_ms
            self.finish_reason = "stop" if reached_eos else "max_tokens"
            return True
        return False

    def append_tokens(
        self,
        token_ids: Sequence[int],
        timestamp_ms: float,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
    ) -> tuple[int, bool]:
        """批量追加单步验证通过的 Token（1..k+1 个），命中 EOS 或达到 max_new_tokens
        时截断。

        返回 (num_emitted, is_finished)：实际写入的 Token 数与是否结束。
        """
        if not token_ids:
            raise ValueError("token_ids 不能为空")
        num_emitted = 0
        is_finished = False
        for token_id in token_ids:
            is_finished = self.append_token(
                token_id, timestamp_ms, eos_token_id, stop_on_eos
            )
            num_emitted += 1
            if is_finished:
                break
        return num_emitted, is_finished

    def to_sequence_output(self, completion_step: int | None = None) -> SequenceOutput:
        """导出为不可变的单请求序列输出 SequenceOutput。"""
        return SequenceOutput(
            request_idx=self.request.request_idx,
            token_ids=self.output_token_ids,
            prompt_len=self.request.prompt_len,
            output_len=self.num_output_tokens,
            finish_reason=self.finish_reason,
            completion_step=completion_step,
            initial_prefix_cache_hit_tokens=self.initial_prefix_cache_hit_tokens,
            initial_external_cache_hit_tokens=self.initial_external_cache_hit_tokens,
        )

    def to_request_metrics(self) -> RequestMetrics:
        """导出为不可变的单请求时间线指标 RequestMetrics。"""
        assert self.initial_remote_kv_wait_start_ms is None
        request_idx = self.request.request_idx
        return RequestMetrics(
            request_idx=request_idx,
            arrival_ms=self.request.arrival_ms,
            admitted_ms=_require(self.admitted_ms, "admitted_ms", request_idx),
            first_token_ms=_require(self.first_token_ms, "first_token_ms", request_idx),
            completion_ms=_require(self.completion_ms, "completion_ms", request_idx),
            num_output_tokens=self.num_output_tokens,
            token_times_ms=tuple(self.token_times_ms),
            initial_remote_kv_wait_ms=self.initial_remote_kv_wait_ms,
        )


def make_requests(
    token_sequences: Sequence[Any],
    max_new_tokens: int | Sequence[int],
    arrival_times_ms: Sequence[float] | None = None,
) -> list[Request]:
    """把 Prompt 序列、输出预算与到达时间组装成 Request 列表（request_idx 按提交顺序编
    号）。"""
    sequences = [tuple(int(t) for t in seq) for seq in token_sequences]
    budgets = (
        [max_new_tokens] * len(sequences)
        if isinstance(max_new_tokens, int)
        else list(max_new_tokens)
    )
    arrivals = (
        [0.0] * len(sequences) if arrival_times_ms is None else list(arrival_times_ms)
    )
    if len(budgets) != len(sequences) or len(arrivals) != len(sequences):
        raise ValueError("Prompt、输出预算和到达时间的数量必须一致")
    return [
        Request(index, sequence, int(budget), float(arrival))
        for index, (sequence, budget, arrival) in enumerate(
            zip(sequences, budgets, arrivals)
        )
    ]


def validate_requests(requests: Sequence[Request]) -> None:
    """校验请求列表非空且 request_idx 唯一（单个请求的合法性已由 Request 自身保证）。"""
    if not requests:
        raise ValueError("requests 不能为空")
    if len({req.request_idx for req in requests}) != len(requests):
        raise ValueError("request_idx 必须唯一")
