"""Paged KV Cache physical block pool：持有逐层 K/V 物理张量，只认 physical_block_id /
slot 物理索引。

注意：本模块处于纯 GPU data plane，严禁 import RequestState、KVCacheManager 等 control
plane 对象；
物理池生命周期由 ModelRunner.initialize_kv_cache 分配与持有，纯元数据规格
PagedBlockPoolSpec 不含任何张量，
可安全传递至 Engine 层用于显存计量；请求到物理块的映射（block table）由
core/block_manager.py 维护并经
ModelRunner 在 Host 侧组装为张量后下发，Prefill / Chunked Prefill / Decode 的新 K/V 均在模
型层按
slot_mapping 就地写入本池。
"""

from dataclasses import dataclass

import torch

from mini_infra.model.attention import PagedKVPool


@dataclass(frozen=True)
class PagedBlockPoolSpec:
    """physical block pool 的纯元数据规格（不含张量，供 Engine 侧独立计量显存）。"""

    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    element_size: int

    @property
    def bytes_per_block(self) -> int:
        """单个物理块跨全部层的 K+V 字节数。"""
        return (
            2
            * self.num_layers
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self.element_size
        )

    @property
    def total_bytes(self) -> int:
        """整个 physical block pool（含 null block）占用的显存字节数。"""
        return self.num_blocks * self.bytes_per_block


class PagedBlockCache:
    """逐层 physical block pool：每层 (key_pool, value_pool) 为 [num_blocks, block_size,
    num_kv_heads, head_dim]。

    - block 0 为 null block（永不分配），整池以 0 初始化：释放的块不清零（读取经
      context_lens 屏蔽），
      但所有位置恒为有限值，避免 0 概率 × 未初始化 NaN 污染 Attention 输出。
    - slot = physical_block_id * block_size + offset，即 [num_blocks * block_size, ...] 展
      平视图的行号。
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.spec = PagedBlockPoolSpec(
            num_layers=num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            element_size=dtype.itemsize,
        )
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        self.kv_pools: tuple[PagedKVPool, ...] = tuple(
            (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.zeros(shape, dtype=dtype, device=device),
            )
            for _ in range(num_layers)
        )

    @property
    def bytes_per_block(self) -> int:
        """单个物理块跨全部层的 K+V 字节数。"""
        return self.spec.bytes_per_block

    @property
    def total_bytes(self) -> int:
        """整个 physical block pool（含 null block）占用的显存字节数。"""
        return self.spec.total_bytes


__all__ = ["PagedBlockCache", "PagedBlockPoolSpec"]
