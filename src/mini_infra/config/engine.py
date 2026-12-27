"""引擎集中式运行配置（EngineConfig）定义（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from dataclasses import dataclass

from mini_infra.config.execution import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackendKind,
    CudaGraphMode,
)
from mini_infra.config.kv_cache import (
    DenseCacheConfig,
    KVCacheConfig,
    NoCacheConfig,
    PagedCacheConfig,
)
from mini_infra.config.offloading import KVOffloadingConfig
from mini_infra.config.scheduler import (
    BatchingMethod,
    BudgetedBatchingPolicy,
    ChunkedPrefillConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.config.speculative import SpeculativeConfig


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
    - kv_offloading_config: 可选 L2 Host CPU KV Cache Offloading 配置（None 表示关闭）；
      启用时仅支持开启 prefix caching 的 paged-kv-cache + continuous-batching +
      ragged-batch，且暂不支持与 speculative_config 同时启用。
    """

    kv_cache_config: KVCacheConfig = NoCacheConfig()
    batching_method: BatchingMethod = BatchingMethod.NONE
    scheduler_config: SchedulerConfig = SchedulerConfig()
    attention_backend: AttentionBackendKind = "eager"
    cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE
    speculative_config: SpeculativeConfig | None = None
    kv_offloading_config: KVOffloadingConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.kv_cache_config, (NoCacheConfig, DenseCacheConfig, PagedCacheConfig)
        ):
            raise TypeError(
                "kv_cache_config 必须为 NoCacheConfig / DenseCacheConfig / "
                f"PagedCacheConfig，实际为 {type(self.kv_cache_config).__name__}"
            )
        if not isinstance(self.batching_method, BatchingMethod):
            raise TypeError(
                "batching_method 必须为 BatchingMethod，"
                f"实际为 {type(self.batching_method).__name__}"
            )
        if not isinstance(self.scheduler_config, SchedulerConfig):
            raise TypeError(
                "scheduler_config 必须为 SchedulerConfig，"
                f"实际为 {type(self.scheduler_config).__name__}"
            )
        if self.attention_backend not in ATTENTION_BACKEND_KINDS:
            raise ValueError(
                f"未知 attention backend: {self.attention_backend!r}，"
                f"可选: {list(ATTENTION_BACKEND_KINDS)}"
            )
        if not isinstance(self.cudagraph_mode, CudaGraphMode):
            raise TypeError(
                "cudagraph_mode 必须为 CudaGraphMode，"
                f"实际为 {type(self.cudagraph_mode).__name__}"
            )
        if self.speculative_config is not None and not isinstance(
            self.speculative_config, SpeculativeConfig
        ):
            raise TypeError(
                "speculative_config 必须为 SpeculativeConfig 或 None，"
                f"实际为 {type(self.speculative_config).__name__}"
            )
        if self.kv_offloading_config is not None and not isinstance(
            self.kv_offloading_config, KVOffloadingConfig
        ):
            raise TypeError(
                "kv_offloading_config 必须为 KVOffloadingConfig 或 None，"
                f"实际为 {type(self.kv_offloading_config).__name__}"
            )

        if (
            isinstance(self.kv_cache_config, PagedCacheConfig)
            and self.batching_method is BatchingMethod.NONE
        ):
            raise ValueError(
                "paged-kv-cache 仅支持 continuous-batching 或 fixed-batching"
            )
        if self.batching_method is BatchingMethod.CONTINUOUS and isinstance(
            self.kv_cache_config, NoCacheConfig
        ):
            raise ValueError(
                "continuous-batching 依赖 KV Cache，请将 kv_cache_config 设为 "
                "DenseCacheConfig 或 PagedCacheConfig"
            )
        if isinstance(
            self.scheduler_config.batching_policy,
            (ChunkedPrefillConfig, RaggedBatchConfig),
        ) and not isinstance(self.kv_cache_config, PagedCacheConfig):
            policy_kind = self.scheduler_config.batching_policy.kind
            raise ValueError(
                f"{policy_kind} 组批策略仅支持 paged-kv-cache（chunk 的历史 K/V 取自 "
                "physical block pool）"
            )
        if self.cudagraph_mode is not CudaGraphMode.NONE and not isinstance(
            self.kv_cache_config, PagedCacheConfig
        ):
            raise ValueError(
                "cuda-graph 仅支持 paged-kv-cache（依赖 InputBatch 固定基址静态输入缓冲）"
            )
        if self.speculative_config is not None:
            if not isinstance(self.kv_cache_config, PagedCacheConfig):
                raise ValueError("speculative decoding 仅支持 paged-kv-cache")
            if self.batching_method is not BatchingMethod.CONTINUOUS:
                raise ValueError(
                    "speculative decoding 仅支持 continuous-batching，"
                    f"实际为 {self.batching_method.value}"
                )
            if not isinstance(self.scheduler_config.batching_policy, RaggedBatchConfig):
                policy_kind = self.scheduler_config.batching_policy.kind
                raise ValueError(
                    f"speculative decoding 仅支持 ragged-batch 组批策略，实际为 {policy_kind}"
                )
        if self.kv_offloading_config is not None:
            if not isinstance(self.kv_cache_config, PagedCacheConfig):
                raise ValueError("kv offloading 仅支持 paged-kv-cache")
            if not self.kv_cache_config.is_prefix_caching_enabled:
                raise ValueError(
                    "kv offloading 依赖 prefix caching，请启用 is_prefix_caching_enabled"
                )
            if self.batching_method is not BatchingMethod.CONTINUOUS:
                raise ValueError(
                    "kv offloading 仅支持 continuous-batching，"
                    f"实际为 {self.batching_method.value}"
                )
            if not isinstance(self.scheduler_config.batching_policy, RaggedBatchConfig):
                policy_kind = self.scheduler_config.batching_policy.kind
                raise ValueError(
                    f"kv offloading 仅支持 ragged-batch 组批策略，实际为 {policy_kind}"
                )
            if self.speculative_config is not None:
                raise ValueError("kv offloading 暂不支持与 speculative decoding 同时启用")
        policy = self.scheduler_config.batching_policy
        if (
            isinstance(policy, BudgetedBatchingPolicy)
            and self.batching_method is not BatchingMethod.CONTINUOUS
        ):
            raise ValueError(
                f"{policy.kind} 组批策略仅支持 continuous-batching，"
                f"实际为 {self.batching_method.value}"
            )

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
        # 默认关闭不输出，保证历史 Record 的 engine_config 标识不变
        if self.kv_offloading_config is not None:
            parts.append(str(self.kv_offloading_config))
        return "+".join(parts)


__all__ = ["EngineConfig"]
