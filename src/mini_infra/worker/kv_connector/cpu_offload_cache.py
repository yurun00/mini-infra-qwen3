"""Host 侧 L2 CPU Offload Pool（归属 ④ worker data plane，与 GPU physical block pool
同构 LBNHC）。

- 只认整数 cpu_block_id（0 .. num_cpu_blocks - 1，无 null block，与 LRUOffloadingManager
  一一对应）与裸张量，严禁感知 request_idx 或任何 control plane 对象；
- 与 GPU PagedBlockCache 保持 100% 同构的 LBNHC 逐层布局
  [num_cpu_blocks, block_size, num_kv_heads, head_dim]，确保双向批量 DMA 零转置拷贝。
"""

from __future__ import annotations

import torch

from mini_infra.model.attention import PagedKVPool
from mini_infra.worker.paged_block_cache import PagedBlockPoolSpec


class CpuPinnedBlockCache:
    """与 GPU PagedBlockCache 100% 同构的 Host 侧逐层 cpu offload pool（LBNHC）。

    张量契约：
        key_pool / value_pool: [num_cpu_blocks, block_size, num_kv_heads, head_dim],
                               dtype, device="cpu", contiguous,
                               pinned (is_pinned=True 时为页锁定主机内存)

    TODO(numa-affinity): 当前仅以 `pin_memory=True` 按 Linux first-touch 分配页锁定
    主机内存；多路多卡服务器部署时可按 GPU 所属 PCIe Root Complex NUMA 节点绑定内存
    策略（`mbind` / `set_mempolicy`），避免跨 NUMA 流量导致 PCIe 有效带宽腰斩。
    """

    def __init__(
        self,
        num_layers: int,
        num_cpu_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        is_pinned: bool = False,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers 必须大于 0，实际为 {num_layers}")
        if num_cpu_blocks < 1:
            raise ValueError(f"num_cpu_blocks 必须大于 0，实际为 {num_cpu_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size 必须大于 0，实际为 {block_size}")
        if num_kv_heads < 1:
            raise ValueError(f"num_kv_heads 必须大于 0，实际为 {num_kv_heads}")
        if head_dim < 1:
            raise ValueError(f"head_dim 必须大于 0，实际为 {head_dim}")

        self.is_pinned = is_pinned
        self.dtype = dtype
        self.spec = PagedBlockPoolSpec(
            num_layers=num_layers,
            num_blocks=num_cpu_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            element_size=dtype.itemsize,
        )
        shape = (num_cpu_blocks, block_size, num_kv_heads, head_dim)
        self.kv_pools: tuple[PagedKVPool, ...] = tuple(
            (
                torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=is_pinned),
                torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=is_pinned),
            )
            for _ in range(num_layers)
        )

    @property
    def bytes_per_block(self) -> int:
        """单个 CPU 物理块跨全部层的 K+V 字节数。"""
        return self.spec.bytes_per_block

    @property
    def total_bytes(self) -> int:
        """整个 cpu offload pool 占用的主机内存字节数。"""
        return self.spec.total_bytes


__all__ = ["CpuPinnedBlockCache"]
