"""历史对照：Dense Eager attention backend（显式物化 Score 与 Probability 矩阵的纯 PyTorch
baseline）。"""

from dataclasses import dataclass

import torch

from mini_infra.model.attention.eager import eager_gqa_attention
from mini_infra.model.legacy.attention.backend import (
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseAttentionMetadataBuilder,
    RawDenseAttentionMetadata,
)


def _build_attn_bias(
    attention_mask: torch.Tensor, past_len: int, dtype: torch.dtype
) -> torch.Tensor:
    """把可见性掩码与历史长度物化为加性注意力偏置（可见位 0.0，屏蔽位 dtype 最小值）。

    Returns:
        attn_bias: [batch_size, 1, query_len, kv_len], dtype, contiguous（对齐 num_heads
        广播维）
    """
    device = attention_mask.device
    batch_size, kv_len = attention_mask.shape
    query_len = kv_len - past_len
    # query_positions: [query_len], key_positions: [kv_len]
    # -> causal_mask: [1, kv_len] <= [query_len, 1] -> [query_len, kv_len], bool,
    # contiguous
    query_positions = torch.arange(past_len, kv_len, device=device)
    key_positions = torch.arange(kv_len, device=device)
    causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    # causal_mask.view: [1, 1, query_len, kv_len] & attention_mask.view: [batch_size, 1,
    # 1, kv_len]
    # -> allowed_mask: [batch_size, 1, query_len, kv_len], bool, contiguous
    allowed_mask = causal_mask.view(1, 1, query_len, kv_len) & attention_mask.view(
        batch_size, 1, 1, kv_len
    )
    attn_bias = torch.zeros(allowed_mask.shape, dtype=dtype, device=device)
    attn_bias.masked_fill_(~allowed_mask, torch.finfo(dtype).min)
    return attn_bias


@dataclass(frozen=True)
class DenseEagerAttentionMetadata(DenseAttentionMetadata):
    """DenseEagerAttentionBackend 单次前向跨层共享的专属 metadata（由 builder 一次性物
    化）。

    attn_bias: [batch_size, 1, query_len, kv_len], model_dtype, contiguous；
               可见位置为 0，不可见位置为 finfo(dtype).min
    """

    attn_bias: torch.Tensor


class DenseEagerAttentionMetadataBuilder(
    DenseAttentionMetadataBuilder[DenseEagerAttentionMetadata]
):
    """预计算因果 + 左 Padding 加性 attn_bias（供全部层共享，零层内懒物化）。"""

    def build(
        self, raw_attn_metadata: RawDenseAttentionMetadata
    ) -> DenseEagerAttentionMetadata:
        attention_mask = raw_attn_metadata.attention_mask.to(dtype=torch.bool)
        batch_size, kv_len = attention_mask.shape
        return DenseEagerAttentionMetadata(
            batch_size=batch_size,
            kv_len=kv_len,
            attn_bias=_build_attn_bias(
                attention_mask, raw_attn_metadata.past_len, self.dtype
            ),
        )


class DenseEagerAttentionBackend(DenseAttentionBackend[DenseEagerAttentionMetadata]):
    """Dense / No-Cache 路径的显式 QK^T -> 加性 attn_bias -> float32 softmax -> PV。"""

    kind = "eager"

    @classmethod
    def get_builder_cls(cls) -> type[DenseEagerAttentionMetadataBuilder]:
        return DenseEagerAttentionMetadataBuilder

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: DenseEagerAttentionMetadata,
        scaling: float,
    ) -> torch.Tensor:
        """对完整历史 K/V 做 GQA Attention，返回 o_proj 前的隐藏表示。

        query:         [batch_size, num_heads, query_len, head_dim],  model_dtype, 末维连
                       续
        key / value:   [batch_size, num_kv_heads, kv_len, head_dim],  model_dtype,
                       contiguous / non-contiguous
        attn_metadata: DenseEagerAttentionMetadata（builder 预计算的加性 attn_bias）
        Returns:       [batch_size, query_len, num_heads * head_dim], model_dtype,
                       contiguous
        """
        return eager_gqa_attention(query, key, value, attn_metadata.attn_bias, scaling)


# 无状态单例：Dense / No-Cache 路径的默认 attention backend。
DENSE_EAGER_ATTENTION_BACKEND = DenseEagerAttentionBackend()

__all__ = [
    "DENSE_EAGER_ATTENTION_BACKEND",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionMetadata",
    "DenseEagerAttentionMetadataBuilder",
]
