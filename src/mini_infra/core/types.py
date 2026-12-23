"""control plane 基础数据结构体（BatchingMethod、KVCacheConfig、SchedulerConfig、
SequenceOutput、RequestMetrics）。

注意：此模块处于纯 CPU control plane，严禁 import torch 或引入任何 GPU 张量操作。
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, ClassVar, Literal

KVCacheKind = Literal["none", "dense-kv-cache", "paged-kv-cache"]
LogitsCaptureMode = Literal["none", "first-token", "all-steps"]
SpeculativeMethod = Literal["draft-model"]
SPECULATIVE_METHODS: tuple[SpeculativeMethod, ...] = ("draft-model",)
KV_CACHE_KINDS: tuple[KVCacheKind, ...] = (
    "none",
    "dense-kv-cache",
    "paged-kv-cache",
)


@dataclass(frozen=True)
class SpeculativeConfig:
    """Speculative Decoding 配置（纯 CPU control plane 声明，与模型权重解耦）。

    num_speculative_tokens: 每轮 Draft 最多提出的候选 Token 数（γ >= 1）。
    method:                 候选生成方式（当前支持 "draft-model"）。
    model:                  可选 Draft Model ID 或本地路径（None 表示外部注入模型）。
    revision:               可选 Draft Model revision 描述符（仅 model 非空时允许指定）。
    """

    num_speculative_tokens: int
    method: SpeculativeMethod = "draft-model"
    model: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        if self.num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens 必须大于 0")
        if self.method not in SPECULATIVE_METHODS:
            raise ValueError(
                f"未知 speculative method: {self.method}，"
                f"可选: {list(SPECULATIVE_METHODS)}"
            )
        if self.model is not None and not self.model.strip():
            raise ValueError("speculative model 不能为空字符串")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("speculative revision 不能为空字符串")
        if self.revision is not None and self.model is None:
            raise ValueError("指定 speculative revision 时必须同时提供 model")

    def __str__(self) -> str:
        parts = [self.method]
        if self.model is not None:
            parts.append(f"model={self.model}")
        parts.append(f"k={self.num_speculative_tokens}")
        return f"speculative({','.join(parts)})"


def parse_kv_cache_kind(value: str | None) -> KVCacheKind:
    """将字符串解析为合法的 KVCacheKind。"""
    if value is None or value == "none":
        return "none"
    if value == "dense-kv-cache":
        return "dense-kv-cache"
    if value == "paged-kv-cache":
        return "paged-kv-cache"
    raise ValueError(f"未知 KV Cache 策略: {value}，可选策略: {list(KV_CACHE_KINDS)}")


@dataclass(frozen=True)
class NoCacheConfig:
    """不启用 KV Cache 的运行时配置。"""

    kind: ClassVar[KVCacheKind] = "none"
    is_prefix_caching_enabled: ClassVar[bool] = False

    def __str__(self) -> str:
        return "no-cache"


@dataclass(frozen=True)
class DenseCacheConfig:
    """Dense KV Cache（预分配连续 batch slot）的运行时配置。"""

    kind: ClassVar[KVCacheKind] = "dense-kv-cache"
    is_prefix_caching_enabled: ClassVar[bool] = False

    def __str__(self) -> str:
        return self.kind


@dataclass(frozen=True)
class PagedCacheConfig:
    """Paged KV Cache 配置。

    block_size: 每块容纳的 Token 数；num_blocks: physical block pool 大小（含 null
    block），None 时按负载自动推导。
    is_prefix_caching_enabled: 是否启用 prefix caching：写满的 physical block 按 block
    hash 登记为 cached block，
    新请求复用最长公共前缀的 K/V 并跳过这段 Prompt 的 Prefill 计算；cached block 只占用空
    闲块（惰性淘汰），
    不额外扩大 physical block pool。
    """

    kind: ClassVar[KVCacheKind] = "paged-kv-cache"
    block_size: int = 16
    num_blocks: int | None = None
    is_prefix_caching_enabled: bool = False

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError("block_size 必须大于 0")
        if self.num_blocks is not None and self.num_blocks < 2:
            raise ValueError(
                "num_blocks 至少为 2（block 0 为 null block，至少还需 1 个可分配块）"
            )

    def __str__(self) -> str:
        params = [f"block_size={self.block_size}"]
        if self.num_blocks is not None:
            params.append(f"num_blocks={self.num_blocks}")
        # 未启用 prefix caching 时不输出，保证历史 Record 的 engine_config 标识不变
        if self.is_prefix_caching_enabled:
            params.append("prefix_caching")
        return f"{self.kind}({','.join(params)})"


KVCacheConfig = NoCacheConfig | DenseCacheConfig | PagedCacheConfig


def kv_cache_config_from_str(
    kind: str | None,
    *,
    block_size: int | None = None,
    num_blocks: int | None = None,
    is_prefix_caching_enabled: bool = False,
) -> KVCacheConfig:
    """根据字符串标识与可选块参数构造对应的 KVCacheConfig 实例（prefix caching 仅支持
    paged-kv-cache）。"""
    parsed = parse_kv_cache_kind(kind)
    if is_prefix_caching_enabled and parsed != PagedCacheConfig.kind:
        raise ValueError(
            f"prefix caching 仅支持 {PagedCacheConfig.kind}（cached block 为共享 physical block），实际为 {parsed}"
        )
    if parsed == "none":
        return NoCacheConfig()
    if parsed == "dense-kv-cache":
        return DenseCacheConfig()
    return PagedCacheConfig(
        block_size=block_size if block_size is not None else PagedCacheConfig.block_size,
        num_blocks=num_blocks,
        is_prefix_caching_enabled=is_prefix_caching_enabled,
    )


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
#        `BatchingMethod` 决定跨步生命周期（是否有 wave barrier），`BatchingPolicyKind` 决
#        定单步组批规则。
#      - 当前取值："prefill-first"（有可入场请求即整批 Prefill）| "token-budget"（受单步
#        padded prompt token
#        软预算约束并启用 decode protection）| "chunked-prefill"（长 Prompt 按 token
#        budget 硬预算切成 chunk，
#        跨多步推进 Prefill，并沿用 decode protection；仍为 P/D 相位互斥，仅支持
#        paged-kv-cache）
#        | "ragged-batch"（统一 Token-Budget 范式：解除 P/D 相位互斥，先保障全部在途
#        Decode，
#        剩余真实 Token 预算按 FCFS 贪心切分并混批 Prefill chunk，零 Padding 计费，仅支持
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
    num_scheduled_tokens <= token_budget，
    不存在 oversize prefill）；须不小于 max_running_requests，使每个占用 batch slot 的请求
    至少推进 1 个 Token。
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
    Padding 计费与
    oversize prefill）；须不小于 max_running_requests，保证每步先容纳全部在途 Decode（零
    Decode 停顿），
    剩余预算按 FCFS 贪心切分并混批在途与新入场 Prefill chunk。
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

    def with_max_running_requests(
        self, max_running_requests: int | None
    ) -> "SchedulerConfig":
        """返回指定 max_running_requests 修改后的新 SchedulerConfig 实例。"""
        return replace(self, max_running_requests=max_running_requests)

    def with_batching_policy(self, batching_policy: BatchingPolicy) -> "SchedulerConfig":
        """返回指定 batching_policy 修改后的新 SchedulerConfig 实例。"""
        return replace(self, batching_policy=batching_policy)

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
    prefix_cache_hit_tokens: int = (
        0  # prefix cache 命中、跳过 Prefill 计算的 Prompt Token 数
    )


@dataclass(frozen=True)
class RequestMetrics:
    """单个请求在逻辑时间线上的关键时间戳与延迟指标（单位 ms）。"""

    request_idx: int
    arrival_ms: float
    admitted_ms: float
    first_token_ms: float
    completion_ms: float
    num_output_tokens: int
    token_times_ms: tuple[float, ...]

    @property
    def queue_ms(self) -> float:
        return self.admitted_ms - self.arrival_ms

    @property
    def prefill_ms(self) -> float:
        """从入场调度到产出首 Token 的 Prefill 阶段耗时（剥离 queue_ms，满足 ttft_ms ==
        queue_ms + prefill_ms）。"""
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
    "BATCHING_POLICY_KINDS",
    "KV_CACHE_KINDS",
    "BatchingMethod",
    "BatchingPolicy",
    "BatchingPolicyKind",
    "BudgetedBatchingPolicy",
    "ChunkedPrefillConfig",
    "DenseCacheConfig",
    "KVCacheConfig",
    "KVCacheKind",
    "LogitsCaptureMode",
    "NoCacheConfig",
    "PagedCacheConfig",
    "PrefillFirstConfig",
    "RaggedBatchConfig",
    "RequestMetrics",
    "SPECULATIVE_METHODS",
    "SchedulerConfig",
    "SequenceOutput",
    "SpeculativeConfig",
    "SpeculativeMethod",
    "TokenBudgetConfig",
    "batching_policy_from_str",
    "collapse_uniform",
    "kv_cache_config_from_str",
    "parse_batching_policy_kind",
    "parse_kv_cache_kind",
    "scheduler_config_from_str",
]
