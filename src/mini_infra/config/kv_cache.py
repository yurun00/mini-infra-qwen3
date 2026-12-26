"""KV Cache 运行配置定义与解析（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from dataclasses import dataclass
from typing import ClassVar, Literal

KVCacheKind = Literal["none", "dense-kv-cache", "paged-kv-cache"]
KV_CACHE_KINDS: tuple[KVCacheKind, ...] = (
    "none",
    "dense-kv-cache",
    "paged-kv-cache",
)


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
    hash 登记为 cached block，新请求复用最长公共前缀的 K/V 并跳过这段 Prompt 的 Prefill
    计算；cached block 只占用空闲块（惰性淘汰），不额外扩大 physical block pool。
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


__all__ = [
    "KV_CACHE_KINDS",
    "DenseCacheConfig",
    "KVCacheConfig",
    "KVCacheKind",
    "NoCacheConfig",
    "PagedCacheConfig",
    "kv_cache_config_from_str",
    "parse_kv_cache_kind",
]
