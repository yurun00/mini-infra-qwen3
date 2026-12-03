"""Dense Eager attention backend：显式物化 Score 与 Probability 矩阵的纯 PyTorch baseline。

数值路径与引入 attention backend 抽象前的 Qwen3Attention._attend 逐算子一致（加性 attn_bias、float32 Softmax），
保证既有 Baseline 的可运行性与可对比性；同时向 PagedEagerAttentionBackend 暴露无状态纯张量算子
dense_eager_gqa_attention 以复用核心数学公式。
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_infra.model.attention.backend import (
    AttentionContext,
    DenseAttentionBackend,
)


def _repeat_key_value(hidden_states: torch.Tensor, repeat_count: int) -> torch.Tensor:
    """把较少的 KV 头按 GQA 分组复制到与 Query 头数相同。

    hidden_states: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, contiguous / non-contiguous
    Returns:       [batch_size, num_heads, kv_len, head_dim],    model_dtype,
                   repeat_count == 1 时保持原视图，否则 contiguous
    """
    if repeat_count == 1:
        return hidden_states
    return hidden_states.repeat_interleave(repeat_count, dim=1)


def _build_attn_bias(
    attention_mask: torch.Tensor, past_len: int, dtype: torch.dtype
) -> torch.Tensor:
    """把可见性掩码与历史长度物化为加性注意力偏置（可见位 0.0，屏蔽位 dtype 最小值）。

    Returns:
        attn_bias: [batch_size, 1, query_len, kv_len], dtype, contiguous（对齐 num_heads 广播维）
    """
    device = attention_mask.device
    batch_size, kv_len = attention_mask.shape
    query_len = kv_len - past_len
    # query_positions: [query_len], key_positions: [kv_len]
    # -> causal_mask: [1, kv_len] <= [query_len, 1] -> [query_len, kv_len], bool, contiguous
    query_positions = torch.arange(past_len, kv_len, device=device)
    key_positions = torch.arange(kv_len, device=device)
    causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    # causal_mask.view: [1, 1, query_len, kv_len] & attention_mask.view: [batch_size, 1, 1, kv_len]
    # -> allowed_mask: [batch_size, 1, query_len, kv_len], bool, contiguous
    allowed_mask = causal_mask.view(1, 1, query_len, kv_len) & attention_mask.view(
        batch_size, 1, 1, kv_len
    )
    attn_bias = torch.zeros(allowed_mask.shape, dtype=dtype, device=device)
    attn_bias.masked_fill_(~allowed_mask, torch.finfo(dtype).min)
    return attn_bias


def dense_eager_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """显式执行 GQA QK^T -> 加性 attn_bias -> float32 Softmax -> PV 的无状态纯张量计算。

    query:       [batch_size, num_heads, query_len, head_dim], model_dtype, 末维连续
    key / value: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, 末维连续（contiguous / non-contiguous）
    attn_bias:   [batch_size, 1, query_len, kv_len],           model_dtype, contiguous
    Returns:     [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
    """
    batch_size, num_heads, query_len, _ = query.shape

    # 只在真正计算 Attention 前按 GQA 组展开为 [batch_size, num_heads, kv_len, head_dim]，避免 Cache 存冗余副本。
    num_key_value_groups = num_heads // key.shape[1]
    attention_key = _repeat_key_value(key, num_key_value_groups)
    attention_value = _repeat_key_value(value, num_key_value_groups)

    # transpose(2, 3): [batch_size, num_heads, head_dim, kv_len]（non-contiguous 视图，直接由 matmul 消费）
    # -> attention_scores: [batch_size, num_heads, query_len, kv_len], model_dtype, contiguous
    attention_scores = torch.matmul(query, attention_key.transpose(2, 3)) * scaling
    attention_scores = attention_scores + attn_bias

    # Softmax 显式升维 float32 归一化后再转回 model_dtype，防止低精度指数溢出。
    attention_probs = F.softmax(attention_scores, dim=-1, dtype=torch.float32)
    attention_probs = attention_probs.to(query.dtype)
    # matmul -> [batch_size, num_heads, query_len, head_dim], model_dtype, contiguous
    attention_output = torch.matmul(attention_probs, attention_value)

    # transpose(1, 2): [batch_size, query_len, num_heads, head_dim]（non-contiguous）
    # -> contiguous() -> view: [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
    attention_output = attention_output.transpose(1, 2).contiguous()
    return attention_output.view(batch_size, query_len, -1)


@dataclass
class DenseEagerAttentionContext(AttentionContext):
    """DenseEagerAttentionBackend 单次前向跨层共享的上下文（首层按 query.dtype 懒物化 attn_bias，后续层复用）。"""

    attention_mask: torch.Tensor
    past_len: int
    _attn_bias: torch.Tensor | None = None

    def get_attn_bias(self, dtype: torch.dtype) -> torch.Tensor:
        """返回 [batch_size, 1, query_len, kv_len] 加性 attn_bias（首次调用物化，后续层直接命中缓存）。"""
        if self._attn_bias is None:
            # 全部 Decoder Layer 共用同一张 [B, 1, Q, K] 加性 attn_bias，首层按 query.dtype 构造一次供各层复用，
            # 既避免在后续层重复分配，又让基类 prepare_context 无需为 eager 单独传入 dtype。
            self._attn_bias = _build_attn_bias(self.attention_mask, self.past_len, dtype)
        return self._attn_bias


class DenseEagerAttentionBackend(DenseAttentionBackend[DenseEagerAttentionContext]):
    """Dense / No-Cache 路径的显式 QK^T -> 加性 attn_bias -> float32 softmax -> PV。"""

    kind = "eager"

    def prepare_context(
        self,
        attention_mask: torch.Tensor,
        past_len: int,
    ) -> DenseEagerAttentionContext:
        return DenseEagerAttentionContext(
            attention_mask=attention_mask,
            past_len=past_len,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_context: DenseEagerAttentionContext,
        scaling: float,
    ) -> torch.Tensor:
        """对完整历史 K/V 做 GQA Attention，返回 o_proj 前的隐藏表示。

        query:        [batch_size, num_heads, query_len, head_dim],  model_dtype, 末维连续
        key / value:  [batch_size, num_kv_heads, kv_len, head_dim],  model_dtype, contiguous / non-contiguous
        attn_context: DenseEagerAttentionContext（首层懒物化并缓存加性 attn_bias）
        Returns:      [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
        """
        attn_bias = attn_context.get_attn_bias(query.dtype)
        return dense_eager_gqa_attention(query, key, value, attn_bias, scaling)


# 无状态单例：Dense / No-Cache 路径的默认 attention backend。
DENSE_EAGER_ATTENTION_BACKEND = DenseEagerAttentionBackend()

__all__ = [
    "DENSE_EAGER_ATTENTION_BACKEND",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionContext",
    "dense_eager_gqa_attention",
]
