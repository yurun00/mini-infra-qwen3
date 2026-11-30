"""Paged KV Cache physical block pool：持有逐层 K/V 物理张量，只认 physical_block_id / slot 物理索引。

注意：本模块处于纯 GPU data plane，严禁 import RequestState、KVCacheManager 等 control plane 对象；
请求到物理块的映射（block table）由 core/block_manager.py 维护，并由 PagedRunner 在 Host 侧组装为张量后下发。
"""

import math
from collections.abc import Sequence

import torch

from mini_infra.model import PastKeyValue


class PagedBlockCache:
    """逐层 physical block pool：每层 (key_pool, value_pool) 为 [num_blocks, block_size, num_kv_heads, head_dim]。

    - block 0 为 null block（永不分配），整池以 0 初始化：释放的块不清零（读取经 context_lens 屏蔽），
      但所有位置恒为有限值，避免 0 概率 × 未初始化 NaN 污染 Attention 输出。
    - slot = physical_block_id * block_size + offset，即 [num_blocks * block_size, ...] 展平视图的行号。
    - chunked prefill：每个 chunk 前向后经 write_prefill 追加写入后续 slot，下一个 chunk 经 gather_blocks 读回历史。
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
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        self.kv_pools: list[tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.zeros(shape, dtype=dtype, device=device),
            )
            for _ in range(num_layers)
        ]

    @property
    def bytes_per_block(self) -> int:
        """单个物理块跨全部层的 K+V 字节数。"""
        key_pool, _ = self.kv_pools[0]
        return (
            2
            * len(self.kv_pools)
            * math.prod(key_pool.shape[1:])
            * key_pool.element_size()
        )

    @property
    def total_bytes(self) -> int:
        """整个 physical block pool（含 null block）占用的显存字节数。"""
        return self.num_blocks * self.bytes_per_block

    def gather_blocks(
        self, block_ids: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """按 block table 取块，逐层拼出历史 K/V 视图（chunked prefill 的前序 chunk 历史）。

        block_ids: [batch, num_gathered_blocks], long；右侧以 null block 补齐，补齐位由调用方经 attention_mask 屏蔽

        Returns:
            逐层 (key, value)，各 [batch, num_kv_heads, num_gathered_blocks * block_size, head_dim]，
            model dtype，非连续视图（gather 产出 [batch, blocks * block_size, num_kv_heads, head_dim]
            经 transpose(1, 2)，直接喂模型 torch.cat / matmul）。
        """
        batch_size, num_gathered_blocks = block_ids.shape
        history_shape = (
            batch_size,
            num_gathered_blocks * self.block_size,
            self.num_kv_heads,
            self.head_dim,
        )
        return tuple(
            (
                key_pool[block_ids].view(history_shape).transpose(1, 2),
                value_pool[block_ids].view(history_shape).transpose(1, 2),
            )
            for key_pool, value_pool in self.kv_pools
        )

    def write_prefill(
        self,
        present_key_values: Sequence[PastKeyValue],
        token_rows: torch.Tensor,
        token_positions: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """把左 Padding Prefill（整段 Prompt 或 chunk）产生的有效 Token K/V 一次性散写入 slot（每层一次 index_copy_）。

        present_key_values: 逐层 (key, value)，各 [batch, num_kv_heads, padded_len, head_dim]
        token_rows:         [num_tokens] long，每个有效 Token 所在的 row
        token_positions:    [num_tokens] long，每个有效 Token 在 padded_len 维的位置
        slot_mapping:       [num_tokens] long，对应的目标 slot（互不重复）
        """
        for (key_pool, value_pool), (key, value) in zip(
            self.kv_pools, present_key_values
        ):
            # 高级索引夹着切片：结果为 [num_tokens, num_kv_heads, head_dim]（contiguous）。
            key_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                0, slot_mapping, key[token_rows, :, token_positions, :]
            )
            value_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                0, slot_mapping, value[token_rows, :, token_positions, :]
            )


__all__ = ["PagedBlockCache"]
