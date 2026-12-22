"""引擎集中式运行配置（EngineConfig）定义。"""

from dataclasses import dataclass, replace

from mini_infra.core.types import (
    BatchingMethod,
    BatchingPolicy,
    BudgetedBatchingPolicy,
    ChunkedPrefillConfig,
    KVCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from mini_infra.model.attention import AttentionBackendKind
from mini_infra.worker.cudagraph_dispatcher import CudaGraphMode


@dataclass(frozen=True)
class EngineConfig:
    """引擎集中式运行配置：聚合 KV Cache 配置、批处理策略、调度器配置、attention backend
    与 CUDA Graph 模式。

    - kv_cache_config: 互斥的 KV Cache 配置（NoCacheConfig / DenseCacheConfig /
      PagedCacheConfig）。
    - batching_method: 互斥的宏观批处理策略（BatchingMethod.NONE / FIXED / CONTINUOUS）。
    - scheduler_config: 迭代级调度器配置（承载 max_running_requests 与 batching_policy；
      TODO 后续可扩展聚合 queue_policy 与 preemption_mode）。
    - attention_backend: attention 核心计算后端（eager / flash）；
      与 KV Cache、批处理、调度维度正交，由 worker 层 Runner 解析为 attn_backend 实例。
    - cudagraph_mode: CUDA Graph 录制与重放模式（none / full-decode / piecewise /
      full-and-piecewise）；非 none 仅支持 paged-kv-cache 且需 CUDA。
    - speculative_config: 可选 Greedy Speculative Decoding 配置（None 表示关闭）；
      启用时仅支持 paged-kv-cache + continuous-batching + ragged-batch。
    """

    kv_cache_config: KVCacheConfig = NoCacheConfig()
    batching_method: BatchingMethod = BatchingMethod.NONE
    scheduler_config: SchedulerConfig = SchedulerConfig()
    attention_backend: AttentionBackendKind = "eager"
    cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    speculative_config: SpeculativeConfig | None = None

    def with_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> "EngineConfig":
        """返回指定 kv_cache_config 修改后的新 EngineConfig 实例。"""
        return replace(self, kv_cache_config=kv_cache_config)

    def with_batching_method(self, batching_method: BatchingMethod) -> "EngineConfig":
        """返回指定 batching_method 策略修改后的新 EngineConfig 实例。"""
        return replace(self, batching_method=batching_method)

    def with_scheduler_config(self, scheduler_config: SchedulerConfig) -> "EngineConfig":
        """返回指定 scheduler_config 修改后的新 EngineConfig 实例。"""
        return replace(self, scheduler_config=scheduler_config)

    def with_max_running_requests(
        self, max_running_requests: int | None
    ) -> "EngineConfig":
        """返回指定 max_running_requests 修改后的新 EngineConfig 实例。"""
        return replace(
            self,
            scheduler_config=self.scheduler_config.with_max_running_requests(
                max_running_requests
            ),
        )

    def with_batching_policy(self, batching_policy: BatchingPolicy) -> "EngineConfig":
        """返回指定 batching_policy 修改后的新 EngineConfig 实例。"""
        return replace(
            self,
            scheduler_config=self.scheduler_config.with_batching_policy(batching_policy),
        )

    def with_attention_backend(
        self, attention_backend: AttentionBackendKind
    ) -> "EngineConfig":
        """返回指定 attention_backend 修改后的新 EngineConfig 实例。"""
        return replace(self, attention_backend=attention_backend)

    def with_cudagraph_mode(self, cudagraph_mode: CudaGraphMode) -> "EngineConfig":
        """返回指定 cudagraph_mode 修改后的新 EngineConfig 实例。"""
        return replace(self, cudagraph_mode=cudagraph_mode)

    def with_speculative_config(
        self, speculative_config: SpeculativeConfig | None
    ) -> "EngineConfig":
        """返回指定 speculative_config 修改后的新 EngineConfig 实例。"""
        return replace(self, speculative_config=speculative_config)

    @property
    def has_kv_cache(self) -> bool:
        """是否使用任一 KV Cache 实现（Dense 或 Paged）。"""
        return not isinstance(self.kv_cache_config, NoCacheConfig)

    @property
    def is_batch(self) -> bool:
        return self.batching_method != BatchingMethod.NONE

    def __str__(self) -> str:
        parts = [str(self.kv_cache_config)]
        if self.batching_method != BatchingMethod.NONE:
            parts.append(self.batching_method.value)
        if self.scheduler_config.max_running_requests is not None:
            parts.append(f"mrr={self.scheduler_config.max_running_requests}")
        # 默认 prefill-first 不输出，保证历史 Record 的 engine_config 标识不变
        if not isinstance(self.scheduler_config.batching_policy, PrefillFirstConfig):
            parts.append(str(self.scheduler_config.batching_policy))
        # 默认 eager 不输出，保证历史 Record 的 engine_config 标识不变
        if self.attention_backend != "eager":
            parts.append(f"{self.attention_backend}-attention")
        # 默认关闭不输出，保证历史 Record 的 engine_config 标识不变
        if self.cudagraph_mode != CudaGraphMode.NONE:
            parts.append(f"cuda-graph({self.cudagraph_mode})")
        # 默认关闭不输出，保证历史 Record 的 engine_config 标识不变
        if self.speculative_config is not None:
            parts.append(str(self.speculative_config))
        return "+".join(parts)


def _validate_scheduler_config(
    scheduler_config: SchedulerConfig,
    batching_method: BatchingMethod,
) -> None:
    """校验 SchedulerConfig 与批处理策略的组合；max_running_requests 为 None（未推导）时跳
    过预算下限校验。

    token-budget / chunked-prefill 仅对 continuous-batching 有意义（fixed 的 wave barrier
    与 none 串行都不存在
    跨步入场决策）；且 token_budget 不得小于并发上限，否则一次完整 Decode 即超预算，
    chunked-prefill
    下还会使部分在途请求无法推进 1 个 Token。
    """
    policy = scheduler_config.batching_policy
    if not isinstance(policy, BudgetedBatchingPolicy):
        return
    if batching_method is not BatchingMethod.CONTINUOUS:
        raise ValueError(
            f"{policy.kind} 组批策略仅支持 continuous-batching，实际为 {batching_method.value}"
        )
    mrr = scheduler_config.max_running_requests
    if mrr is not None and policy.token_budget < mrr:
        raise ValueError(
            f"token_budget={policy.token_budget} 不能小于 max_running_requests={mrr}，否则一次完整 Decode 即超预算"
        )


def validate_engine_config(config: EngineConfig) -> None:
    """校验 EngineConfig 的 (kv_cache_config, batching_method, scheduler_config) 是否落在
    合法组合内，非法即抛错。

    只编码与具体驱动无关的硬约束；run_scheduler / run_lockstep 再各自校验自身边界。
    """
    if isinstance(
        config.kv_cache_config, PagedCacheConfig
    ) and config.batching_method in (BatchingMethod.NONE):
        raise ValueError("paged-kv-cache 仅支持 continuous-batching 或 fixed-batching")
    if config.batching_method is BatchingMethod.CONTINUOUS and isinstance(
        config.kv_cache_config, NoCacheConfig
    ):
        raise ValueError(
            "continuous-batching 依赖 KV Cache，请将 kv_cache_config 设为 DenseCacheConfig 或 PagedCacheConfig"
        )
    if isinstance(
        config.scheduler_config.batching_policy,
        (ChunkedPrefillConfig, RaggedBatchConfig),
    ) and not isinstance(config.kv_cache_config, PagedCacheConfig):
        policy_kind = config.scheduler_config.batching_policy.kind
        raise ValueError(
            f"{policy_kind} 组批策略仅支持 paged-kv-cache（chunk 的历史 K/V 取自 physical block pool）"
        )
    if config.cudagraph_mode != CudaGraphMode.NONE and not isinstance(
        config.kv_cache_config, PagedCacheConfig
    ):
        raise ValueError(
            "cuda-graph 仅支持 paged-kv-cache（依赖 InputBatch 固定基址静态输入缓冲）"
        )
    if config.speculative_config is not None:
        if not isinstance(config.kv_cache_config, PagedCacheConfig):
            raise ValueError("speculative decoding 仅支持 paged-kv-cache")
        if config.batching_method is not BatchingMethod.CONTINUOUS:
            raise ValueError(
                "speculative decoding 仅支持 continuous-batching，"
                f"实际为 {config.batching_method.value}"
            )
        if not isinstance(config.scheduler_config.batching_policy, RaggedBatchConfig):
            policy_kind = config.scheduler_config.batching_policy.kind
            raise ValueError(
                f"speculative decoding 仅支持 ragged-batch 组批策略，实际为 {policy_kind}"
            )
    _validate_scheduler_config(config.scheduler_config, config.batching_method)


__all__ = [
    "BatchingMethod",
    "EngineConfig",
    "validate_engine_config",
]
