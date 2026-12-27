"""KV Cache Offloading 运行配置定义（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from dataclasses import dataclass
from typing import Literal

EvictionPolicyKind = Literal["lru"]
EVICTION_POLICIES: tuple[EvictionPolicyKind, ...] = ("lru",)


@dataclass(frozen=True)
class KVOffloadingConfig:
    """L2 Host CPU KV Cache Offloading 配置（纯 CPU 声明，与内存池解耦）。

    num_cpu_blocks:       cpu offload pool 容量（CPU 物理块数，>= 1）。
    sync_load_max_blocks: 触发 sync_load 快路径的最大命中块数阈值（>= 0；命中块数
                          <= 该值或无并发在途请求时走当步同步加载，否则走异步重叠加载）。
    eviction_policy:      cpu offload pool 淘汰策略（当前支持 "lru"）。
    """

    num_cpu_blocks: int
    sync_load_max_blocks: int = 0
    eviction_policy: EvictionPolicyKind = "lru"

    def __post_init__(self) -> None:
        if isinstance(self.num_cpu_blocks, bool) or not isinstance(
            self.num_cpu_blocks, int
        ):
            raise TypeError(
                f"num_cpu_blocks 必须为 int，实际为 {type(self.num_cpu_blocks).__name__}"
            )
        if self.num_cpu_blocks < 1:
            raise ValueError("num_cpu_blocks 必须大于 0")
        if isinstance(self.sync_load_max_blocks, bool) or not isinstance(
            self.sync_load_max_blocks, int
        ):
            raise TypeError(
                "sync_load_max_blocks 必须为 int，"
                f"实际为 {type(self.sync_load_max_blocks).__name__}"
            )
        if self.sync_load_max_blocks < 0:
            raise ValueError("sync_load_max_blocks 不能小于 0")
        if self.eviction_policy not in EVICTION_POLICIES:
            raise ValueError(
                f"未知 eviction_policy: {self.eviction_policy!r}，"
                f"可选: {list(EVICTION_POLICIES)}"
            )

    def __str__(self) -> str:
        params = [f"cpu_blocks={self.num_cpu_blocks}"]
        if self.sync_load_max_blocks > 0:
            params.append(f"sync_load_max_blocks={self.sync_load_max_blocks}")
        return f"kv-offload({','.join(params)})"


__all__ = [
    "EVICTION_POLICIES",
    "EvictionPolicyKind",
    "KVOffloadingConfig",
]
