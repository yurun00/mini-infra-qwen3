"""批处理与迭代调度运行配置定义（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Literal

# ============================================================================
# SchedulerConfig 与正交调度维度演进路线（防概念冲突契约）
#
# 单步迭代调度（IterationScheduler.schedule）由四个彼此正交的决策维度组合而成，
# 严禁将不同维度的策略拍平塞入同一个 Enum（避免笛卡尔积爆炸与概念混用）：
#
#   1. 队列排序策略 `queue_policy` (QueuePolicyKind) — [TODO: 待演进]
#      - 回答问题：WaitingQueue 按什么次序接纳请求？RunningQueue 满载时按什么逆序选
#        Victim？
#      - 规划取值："fcfs"（默认，按 arrival_ms 稳定排序）| "priority"（按业务优先级）|
#        "srtf"（最短剩余时间优先）。
#
#   2. 单步组批与阶段准入策略 `batching_policy` (BatchingPolicyKind) — [当前已实现]
#      - 回答问题：本轮 Step 如何划定 Prefill / Decode 阶段与单步 Token 预算？
#      - 注意区分：与宏观批处理机制 `BatchingMethod`（none / fixed-batching /
#        continuous-batching）正交；
#        `BatchingMethod` 决定跨步生命周期（是否有 wave barrier），`BatchingPolicyKind`
#        决定单步组批规则。
#      - 当前取值："prefill-first"（有可入场请求即整批 Prefill）| "token-budget"（受单步
#        padded prompt token 软预算约束并启用 decode protection）| "chunked-prefill"（长
#        Prompt 按 token budget 硬预算切成 chunk，跨多步推进 Prefill，并沿用 decode
#        protection；仍为 P/D 相位互斥，仅支持 paged-kv-cache）| "ragged-batch"（统一
#        Token-Budget 范式：解除 P/D 相位互斥，先保障全部在途 Decode，剩余真实 Token 预
#        算按 FCFS 贪心切分并混批 Prefill chunk，零 Padding 计费，仅支持
#        paged-kv-cache）。
#
#   3. 抢占/驱逐模式 `preemption_mode` (PreemptionMode) — [TODO: 待演进]
#      - 回答问题：Decode 步追加新 Token 导致 free_block_queue 耗尽时，被选中的 Victim 请
#        求如何处置？
#      - 规划取值："recompute"（释放物理 KV blocks 并退回 WaitingQueue 重算 Prefill）
#        | "swap"（通过 PCIe 将物理 KV blocks 换出至 CPU Host Swap Pool，恢复时换回）。
#
#   4. 准入容量水印 `watermark` (float) — [TODO: 待演进]
#      - 回答问题：Prefill 准入时预留多少比例空闲 physical blocks 作安全垫，防止接纳后立刻
#        在 Decode 步触发抢占抖动？
# ============================================================================

BatchingPolicyKind = Literal[
    "prefill-first", "token-budget", "chunked-prefill", "ragged-batch"
]
BATCHING_POLICY_KINDS: tuple[BatchingPolicyKind, ...] = (
    "prefill-first",
    "token-budget",
    "chunked-prefill",
    "ragged-batch",
)


def parse_batching_policy_kind(value: str | None) -> BatchingPolicyKind:
    """将字符串解析为合法的 BatchingPolicyKind（None 视为默认的 prefill-first）。"""
    if value is None or value == "prefill-first":
        return "prefill-first"
    if value == "token-budget":
        return "token-budget"
    if value == "chunked-prefill":
        return "chunked-prefill"
    if value == "ragged-batch":
        return "ragged-batch"
    raise ValueError(
        f"未知 batching policy: {value}，可选策略: {list(BATCHING_POLICY_KINDS)}"
    )


@dataclass(frozen=True)
class PrefillFirstConfig:
    """prefill-first 组批策略（默认）：WaitingQueue 有可入场请求即整批 Prefill，否则
    Decode。"""

    kind: ClassVar[BatchingPolicyKind] = "prefill-first"

    def __str__(self) -> str:
        return self.kind


@dataclass(frozen=True)
class TokenBudgetConfig:
    """token-budget 组批策略：以 padded prompt token 数限制单次 Batched Prefill 规模，并启
    用 decode protection。

    token_budget: 单次 Prefill 允许的 padded prompt token 上限（软预算：队头请求单独超预算
    时仍放行）。
    """

    kind: ClassVar[BatchingPolicyKind] = "token-budget"
    token_budget: int

    def __post_init__(self) -> None:
        if self.token_budget < 1:
            raise ValueError("token_budget 必须大于 0")

    def __str__(self) -> str:
        return f"{self.kind}(token_budget={self.token_budget})"


@dataclass(frozen=True)
class ChunkedPrefillConfig:
    """chunked-prefill 组批策略：单步 Prefill 以 token budget 为硬预算，长 Prompt 切成
    chunk 跨多步推进。

    token_budget: 单次 Prefill 的 padded chunk token 上限（硬预算，恒满足
    num_scheduled_tokens <= token_budget，不存在 oversize prefill）；须不小于
    max_running_requests，使每个占用 batch slot 的请求至少推进 1 个 Token。
    """

    kind: ClassVar[BatchingPolicyKind] = "chunked-prefill"
    token_budget: int

    def __post_init__(self) -> None:
        if self.token_budget < 1:
            raise ValueError("token_budget 必须大于 0")

    def __str__(self) -> str:
        return f"{self.kind}(token_budget={self.token_budget})"


@dataclass(frozen=True)
class RaggedBatchConfig:
    """ragged-batch 组批策略（统一 Token-Budget 范式）：单步以真实 Token 总数为硬预算混批
    P+D。

    token_budget: 单步允许的真实 Token 总数上限（sum(num_tokens) <= token_budget，无
    Padding 计费与 oversize prefill）；须不小于 max_running_requests，保证每步先容纳全部
    在途 Decode（零 Decode 停顿），剩余预算按 FCFS 贪心切分并混批在途与新入场 Prefill
    chunk。
    """

    kind: ClassVar[BatchingPolicyKind] = "ragged-batch"
    token_budget: int

    def __post_init__(self) -> None:
        if self.token_budget < 1:
            raise ValueError("token_budget 必须大于 0")

    def __str__(self) -> str:
        return f"{self.kind}(token_budget={self.token_budget})"


BatchingPolicy = (
    PrefillFirstConfig | TokenBudgetConfig | ChunkedPrefillConfig | RaggedBatchConfig
)
# 携带 token_budget 的组批策略（token-budget 为软预算；chunked-prefill / ragged-batch 为硬
# 预算）
BudgetedBatchingPolicy = TokenBudgetConfig | ChunkedPrefillConfig | RaggedBatchConfig


def batching_policy_from_str(
    kind: str | None, *, token_budget: int | None = None
) -> BatchingPolicy:
    """根据 batching policy 标识与可选预算构造对应的 BatchingPolicy 实例（prefill-first 忽
    略 token_budget）。"""
    parsed = parse_batching_policy_kind(kind)
    if parsed == "prefill-first":
        return PrefillFirstConfig()
    if token_budget is None:
        raise ValueError(f"{parsed} 组批策略必须指定 token_budget")
    if parsed == "chunked-prefill":
        return ChunkedPrefillConfig(token_budget)
    if parsed == "ragged-batch":
        return RaggedBatchConfig(token_budget)
    return TokenBudgetConfig(token_budget)


@dataclass(frozen=True)
class SchedulerConfig:
    """迭代级调度器配置。

    - max_running_requests: 调度队列最大并发请求数（None 表示不限，按工作负载请求总数推
      导）。
    - batching_policy: 单步组批与阶段准入策略（PrefillFirstConfig / TokenBudgetConfig /
      ChunkedPrefillConfig / RaggedBatchConfig）。
    - TODO: 后续聚合 queue_policy（priority / srtf）、
      preemption_mode（recompute / swap）与 watermark。
    """

    max_running_requests: int | None = None
    batching_policy: BatchingPolicy = PrefillFirstConfig()

    def __post_init__(self) -> None:
        if self.max_running_requests is not None and self.max_running_requests < 1:
            raise ValueError(
                f"max_running_requests 必须大于 0，实际为 {self.max_running_requests}"
            )
        if not isinstance(
            self.batching_policy,
            (
                PrefillFirstConfig,
                TokenBudgetConfig,
                ChunkedPrefillConfig,
                RaggedBatchConfig,
            ),
        ):
            raise TypeError(
                "batching_policy 必须为合法 BatchingPolicy，"
                f"实际为 {type(self.batching_policy).__name__}"
            )
        if (
            self.max_running_requests is not None
            and isinstance(self.batching_policy, BudgetedBatchingPolicy)
            and self.batching_policy.token_budget < self.max_running_requests
        ):
            raise ValueError(
                f"token_budget={self.batching_policy.token_budget} 不能小于 "
                f"max_running_requests={self.max_running_requests}，"
                "否则一次完整 Decode 即超预算"
            )

    def __str__(self) -> str:
        if self.max_running_requests is None:
            return str(self.batching_policy)
        return f"mrr={self.max_running_requests}+{self.batching_policy}"


def scheduler_config_from_str(
    kind: str | None = None,
    *,
    max_running_requests: int | None = None,
    token_budget: int | None = None,
) -> SchedulerConfig:
    """根据并发上限、batching policy 标识与可选预算构造 SchedulerConfig（prefill-first 忽
    略 token_budget）。"""
    return SchedulerConfig(
        max_running_requests=max_running_requests,
        batching_policy=batching_policy_from_str(kind, token_budget=token_budget),
    )


class BatchingMethod(str, Enum):
    """互斥的批处理策略。"""

    NONE = "none"
    FIXED = "fixed-batching"
    CONTINUOUS = "continuous-batching"

    @classmethod
    def from_str(cls, value: "str | BatchingMethod | None") -> "BatchingMethod":
        if value is None:
            return cls.NONE
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as err:
            raise ValueError(
                f"未知批处理策略: {value}，可选策略: {[m.value for m in cls]}"
            ) from err

    def __str__(self) -> str:
        return self.value


__all__ = [
    "BATCHING_POLICY_KINDS",
    "BatchingMethod",
    "BatchingPolicy",
    "BatchingPolicyKind",
    "BudgetedBatchingPolicy",
    "ChunkedPrefillConfig",
    "PrefillFirstConfig",
    "RaggedBatchConfig",
    "SchedulerConfig",
    "TokenBudgetConfig",
    "batching_policy_from_str",
    "parse_batching_policy_kind",
    "scheduler_config_from_str",
]
