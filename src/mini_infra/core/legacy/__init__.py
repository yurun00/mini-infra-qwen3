"""③ core 层历史对照子包（纯 CPU control plane，零 torch 依赖）：承载仅服务于 legacy 基线
路径的控制面组件。"""

from mini_infra.core.legacy.null_block_manager import (
    NULL_KV_CACHE_MANAGER,
    NullKVCacheManager,
)

__all__ = [
    "NULL_KV_CACHE_MANAGER",
    "NullKVCacheManager",
]
