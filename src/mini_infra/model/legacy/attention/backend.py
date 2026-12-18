"""历史对照：Dense / No-Cache attention backend 协议（归属 ⑤ model/legacy）。

与现代主干 AttentionBackend 同构（RawDenseAttentionMetadata ->
DenseAttentionMetadataBuilder.build() ->
backend 专属 DenseAttentionMetadata），消费 4D 矩形 Q/K/V，仅服务于 Dense / Lockstep 基线
路径。
"""

import abc
from dataclasses import dataclass
from typing import ClassVar, Generic, NamedTuple, TypeVar

import torch

from mini_infra.model.attention.backend import AttentionBackendKind

# Dense / No-Cache 单层历史键值：(key, value)，各 [batch_size, num_kv_heads, kv_len,
# head_dim]
PastKeyValue = tuple[torch.Tensor, torch.Tensor]


class RawDenseAttentionMetadata(NamedTuple):
    """Dense / No-Cache 路径的 backend 无关可见性描述（DenseAttentionMetadataBuilder 的输
    入）。

    attention_mask: [batch_size, past_len + query_len], bool, contiguous / 切片视图；
                    False 为 padding 位，Query 行 q 可见 Key 位 k 当且仅当
                    attention_mask[b, k] 且 k <= past_len + q
    past_len:       历史 K/V 序列长度（Query 第 0 行的全局位置偏移；Prefill / No-Cache 为
                    0）
    """

    attention_mask: torch.Tensor
    past_len: int = 0


@dataclass(frozen=True)
class DenseAttentionMetadata:
    """Dense backend 专属 attention metadata 基类（模型入口入参，由
    DenseAttentionMetadataBuilder 构建）。

    batch_size: 本步批大小（供模型入口校验与 input_ids 一致）
    kv_len:     历史 + 本步总序列长度 past_len + query_len（供模型入口校验掩码长度契约）
    """

    batch_size: int
    kv_len: int


DenseMetadataT = TypeVar("DenseMetadataT", bound=DenseAttentionMetadata)


class DenseAttentionMetadataBuilder(abc.ABC, Generic[DenseMetadataT]):
    """按 backend 需要将 RawDenseAttentionMetadata 组装为专属 DenseAttentionMetadata（每步
    一次）。

    dtype: 模型计算 dtype（如 eager 加性 attn_bias 的 dtype）
    """

    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype

    @abc.abstractmethod
    def build(self, raw_attn_metadata: RawDenseAttentionMetadata) -> DenseMetadataT:
        """基于可见性掩码与历史长度构建跨层共享的专属 metadata。"""


class DenseAttentionBackend(abc.ABC, Generic[DenseMetadataT]):
    """Dense / No-Cache 无状态 attention backend 基类：专属 metadata 由配对 builder 每步构
    建一次，forward 每层一次。"""

    kind: ClassVar[AttentionBackendKind]

    @classmethod
    @abc.abstractmethod
    def get_builder_cls(cls) -> type[DenseAttentionMetadataBuilder[DenseMetadataT]]:
        """返回与本 backend 配对的 DenseAttentionMetadataBuilder 子类。"""

    @abc.abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: DenseMetadataT,
        scaling: float,
    ) -> torch.Tensor:
        """执行稠密 GQA Attention 核心计算，返回 o_proj 前的隐藏表示。

        query:       [batch_size, num_heads, query_len, head_dim], model_dtype, 末维连续
        key / value: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, 末维连续
        （可为 transpose 视图）
        Returns:     [batch_size, query_len, num_heads * head_dim], model_dtype,
                     contiguous
        """


__all__ = [
    "DenseAttentionBackend",
    "DenseAttentionMetadata",
    "DenseAttentionMetadataBuilder",
    "DenseMetadataT",
    "PastKeyValue",
    "RawDenseAttentionMetadata",
]
