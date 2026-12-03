"""Attention backend 抽象（对标 vLLM AttentionBackend / AttentionImpl）。

Attention 核心计算（QK^T -> mask -> softmax -> PV）与 Q/K/V 投影、RoPE 解耦为按 KV 存储形态分离的
两条单泛型无状态协议，二者在 prepare_context（每次前向只做一次）与 forward（逐层调用）上严格对称：
- DenseAttentionBackend：消费 4D 矩形 Q/K/V 与 (attention_mask, past_len)（覆盖 No-Cache 与 Dense KV Cache）；
- PagedAttentionBackend：消费 3D 紧凑 varlen Query、逐层 physical block pool 与分页寻址参数
  （统一覆盖 Paged Full Prefill、Chunked Prefill 与 Decode）。

backend 不依赖模型入口的 DenseAttentionMetadata / PagedAttentionMetadata：模型入口按需解包最小寻址/掩码参数传入 prepare_context。

每条协议均提供两类计算实现：
- eager：预计算加性 attn_bias，显式物化 Score / Probability 矩阵的纯 PyTorch baseline；
- flash：持有掩码 / 物理寻址元数据，在 Triton Kernel 内分块 Online Softmax，不物化完整 Score 矩阵。
"""

import abc
from typing import ClassVar, Generic, Literal, TypeVar

import torch

AttentionBackendKind = Literal["eager", "flash"]
ATTENTION_BACKEND_KINDS: tuple[AttentionBackendKind, ...] = ("eager", "flash")

# 单层历史键值或 physical block pool：(key, value)
# - Dense / No-Cache: [batch_size, num_kv_heads, kv_len, head_dim]
# - Paged pool:       [num_blocks, block_size, num_kv_heads, head_dim]
PastKeyValue = tuple[torch.Tensor, torch.Tensor]


def parse_attention_backend_kind(value: str) -> AttentionBackendKind:
    """将字符串解析为合法的 AttentionBackendKind。"""
    if value == "eager":
        return "eager"
    if value == "flash":
        return "flash"
    raise ValueError(
        f"未知 attention backend: {value}，可选: {list(ATTENTION_BACKEND_KINDS)}"
    )


class AttentionContext:
    """单次前向由 attention backend.prepare_context 预计算、供全部层共享的后端专属上下文基类。"""


ContextT = TypeVar("ContextT", bound=AttentionContext)


class DenseAttentionBackend(abc.ABC, Generic[ContextT]):
    """Dense / No-Cache 无状态 attention backend 基类：prepare_context 每步一次，forward 每层一次。"""

    kind: ClassVar[AttentionBackendKind]

    @abc.abstractmethod
    def prepare_context(
        self,
        attention_mask: torch.Tensor,
        past_len: int,
    ) -> ContextT:
        """基于可见性掩码与历史长度构建 Dense / No-Cache 单次前向跨层复用的专属上下文。

        attention_mask: [batch_size, past_len + query_len], bool, contiguous / 切片视图；False 为 padding 位
        past_len:       历史 K/V 序列长度（Query 第 0 行的全局位置偏移；Prefill / No-Cache 为 0）
        """

    @abc.abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_context: ContextT,
        scaling: float,
    ) -> torch.Tensor:
        """执行稠密 GQA Attention 核心计算，返回 o_proj 前的隐藏表示。

        query:       [batch_size, num_heads, query_len, head_dim], model_dtype, 末维连续
        key / value: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, 末维连续（可为 transpose 视图）
        Returns:     [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
        """


class PagedAttentionBackend(abc.ABC, Generic[ContextT]):
    """Paged 无状态 attention backend 基类：prepare_context 每步一次，forward 每层一次。"""

    kind: ClassVar[AttentionBackendKind]

    @abc.abstractmethod
    def prepare_context(
        self,
        query_start_loc: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        max_query_len: int,
    ) -> ContextT:
        """基于分页寻址参数构建 Paged 路径单次前向跨层复用的专属上下文。

        query_start_loc: [num_seqs + 1],         long, contiguous；各请求在扁平 Token 流中的前缀和
        block_tables:    [num_seqs, max_blocks], long, contiguous；logical block -> physical block 映射
        context_lens:    [num_seqs],             long, contiguous；含本步新 Token 在内的有效上下文长度
        max_query_len:   单请求最大 Query 长度（纯 Decode 恒为 1）
        """

    @abc.abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        kv_pool: PastKeyValue,
        attn_context: ContextT,
        scaling: float,
    ) -> torch.Tensor:
        """直接基于 physical block pool 执行 Paged GQA Attention（统一覆盖 Prefill / Chunk / Decode）。

        query:   [num_tokens, num_heads, head_dim], model_dtype, contiguous
        kv_pool: (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads, head_dim]，
                 model_dtype, contiguous（调用前本步新 K/V 已按 slot_mapping 就地写入）
        Returns: [1, num_tokens, num_heads * head_dim], model_dtype, contiguous
        """


AttentionBackend = DenseAttentionBackend | PagedAttentionBackend


__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "AttentionBackend",
    "AttentionBackendKind",
    "AttentionContext",
    "ContextT",
    "DenseAttentionBackend",
    "PagedAttentionBackend",
    "PastKeyValue",
    "parse_attention_backend_kind",
]
