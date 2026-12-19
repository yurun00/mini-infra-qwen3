"""现代主干 Attention backend 抽象（AttentionBackend / AttentionMetadata /
AttentionMetadataBuilder）。

Attention 核心计算（KV 写池 + QK^T -> mask -> softmax -> PV）与 Q/K/V 投影、RoPE 解耦为单
泛型无状态协议
（RawAttentionMetadata -> AttentionMetadataBuilder.build() -> backend 专属
AttentionMetadata），
消费一维扁平 varlen Q/K/V 与逐层 physical block pool，统一覆盖 Full Prefill、
Chunked Prefill、Decode 与 ragged-batch P+D 混批：
- eager：在 builder.build() 中预计算加性 attn_bias，显式物化 Score / Probability 矩阵的纯
  PyTorch 参考实现；
- flash：持有扁平分页寻址元数据，在 Triton Kernel 内分块 Online Softmax / Split-KV 归约，
  零中间 Score 物化。
"""

import abc
from dataclasses import dataclass
from typing import ClassVar, Generic, Literal, NamedTuple, TypeVar

import torch

AttentionBackendKind = Literal["eager", "flash"]
ATTENTION_BACKEND_KINDS: tuple[AttentionBackendKind, ...] = ("eager", "flash")

# Paged 单层 physical block pool：(key_pool, value_pool)，各 [num_blocks, block_size,
# num_kv_heads, head_dim]
PagedKVPool = tuple[torch.Tensor, torch.Tensor]


def parse_attention_backend_kind(value: str) -> AttentionBackendKind:
    """将字符串解析为合法的 AttentionBackendKind。"""
    if value == "eager":
        return "eager"
    if value == "flash":
        return "flash"
    raise ValueError(
        f"未知 attention backend: {value}，可选: {list(ATTENTION_BACKEND_KINDS)}"
    )


class RawAttentionMetadata(NamedTuple):
    """PagedRunner 单次 H2D 组装的 backend 无关扁平分页寻址描述（AttentionMetadataBuilder
    的输入）。

    全部有效输入 Token 展平为一维 [num_tokens] 紧凑序列（无 Padding Token）：
    slot_mapping:    [num_tokens],           long, contiguous；每个输入 Token K/V 写入的
                                             physical slot = physical_block_id *
                                             block_size + offset
    query_start_loc: [num_seqs + 1],         long, contiguous；各请求在 num_tokens 中的前
    缀和
                                             [0, q_0, q_0 + q_1, ..., num_tokens]
    block_tables:    [num_seqs, max_blocks], long, 末维连续（stride(-1) == 1，静态 2D
                     buffer 切片视图）；
                                             各请求 logical block -> physical block 映射
                                             （右侧以 null block 0 补齐）
    context_lens:    [num_seqs],             long, contiguous；各请求含本步新 Token 在内的
                     有效上下文长度
    max_query_len:   int；当前步单请求最大 Query 长度 max(q_i)（纯 Decode 恒为 1，零
                     Host-Device 同步）
    num_decode_seqs: int；前导单 Token（q_i == 1）序列数（0 <= num_decode_seqs <=
    num_seqs；纯 Decode 为
                     num_seqs，纯 Prefill 为 0，混批下供 attention backend 将前半段分流至
                     Decode 快路径）
    """

    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    max_query_len: int
    num_decode_seqs: int


def write_kv_to_paged_pool(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_pool: PagedKVPool,
    slot_mapping: torch.Tensor,
) -> None:
    """将本步新 Token 的 K/V 就地散写入本层 physical block pool（全程 contiguous，零隐式拷
    贝）。

    key / value:  [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
    kv_pool:      (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads,
                  head_dim]，
                  model_dtype，contiguous，就地更新
    slot_mapping: [num_tokens], long, contiguous
    """
    num_tokens = key.shape[0]
    if tuple(slot_mapping.shape) != (num_tokens,):
        raise ValueError(
            "slot_mapping 应为 %s，实际为 %s" % ((num_tokens,), tuple(slot_mapping.shape))
        )
    key_pool, value_pool = kv_pool
    pool_shape = (-1, key.shape[1], key.shape[2])
    # view -> [num_blocks * block_size, num_kv_heads, head_dim], model_dtype, contiguous
    key_pool.view(pool_shape).index_copy_(0, slot_mapping, key)
    value_pool.view(pool_shape).index_copy_(0, slot_mapping, value)


def validate_attention_out(
    out: torch.Tensor,
    query: torch.Tensor,
) -> None:
    """校验 AttentionBackend.forward 的外部输出缓冲 out 契约（纯 Python 元数据检查，零
    Host-Device 同步）。

    out:   [num_tokens, num_heads * head_dim], 与 query 同 dtype / device, contiguous
    query: [num_tokens, num_heads, head_dim],  model_dtype, contiguous
    """
    expected_shape = (query.shape[0], query.shape[1] * query.shape[2])
    if tuple(out.shape) != expected_shape:
        raise ValueError("out 应为 %s，实际为 %s" % (expected_shape, tuple(out.shape)))
    if out.device != query.device:
        raise ValueError(
            "out 设备（%s）必须与 query（%s）一致" % (out.device, query.device)
        )
    if out.dtype != query.dtype:
        raise ValueError(
            "out dtype（%s）必须与 query（%s）一致" % (out.dtype, query.dtype)
        )
    if not out.is_contiguous():
        raise ValueError("out 必须内存连续（contiguous）")


@dataclass(frozen=True)
class AttentionMetadata:
    """现代主干 backend 专属 attention metadata 基类（模型入口透传，由
    AttentionMetadataBuilder 构建）。

    slot_mapping: [num_tokens], long, contiguous；由配对 AttentionBackend.forward 消费，
                  将本步新 K/V 就地写入 physical block pool（模型层不直接读取任何 metadata
                  字段）。
    """

    slot_mapping: torch.Tensor


AttentionMetadataT = TypeVar("AttentionMetadataT", bound=AttentionMetadata)


class AttentionMetadataBuilder(abc.ABC, Generic[AttentionMetadataT]):
    """按 backend 需要将 RawAttentionMetadata 组装为专属 AttentionMetadata（每步一次）。

    由 PagedRunner 构造时按引擎静态配置实例化一次：
    block_size: 每个 physical block 容纳的 Token 数
    dtype:      模型计算 dtype（如 eager 加性 attn_bias 的 dtype）
    """

    def __init__(self, block_size: int, dtype: torch.dtype) -> None:
        self.block_size = block_size
        self.dtype = dtype

    @abc.abstractmethod
    def build(self, raw_attn_metadata: RawAttentionMetadata) -> AttentionMetadataT:
        """基于本步 backend 无关寻址描述构建跨层共享的专属 metadata（零 Host-Device 同
        步）。"""


class AttentionBackend(abc.ABC, Generic[AttentionMetadataT]):
    """现代主干无状态 attention backend 基类：消费扁平变长 Q/K/V 与 physical block
    pool。"""

    kind: ClassVar[AttentionBackendKind]

    @classmethod
    @abc.abstractmethod
    def get_builder_cls(cls) -> type[AttentionMetadataBuilder[AttentionMetadataT]]:
        """返回与本 backend 配对的 AttentionMetadataBuilder 子类。"""

    @abc.abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: AttentionMetadataT,
        scaling: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """按 slot_mapping 就地写池并基于 physical block pool 执行扁平变长 GQA Attention
        （覆盖 Prefill / Chunk / Decode / 混批）。

        query:       [num_tokens, num_heads, head_dim],    model_dtype, contiguous
        key / value: [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        kv_pool:     (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads,
                     head_dim]，
                     model_dtype, contiguous（本方法内就地写入本步新 K/V）
        out:         可选外部预分配输出缓冲 [num_tokens, num_heads * head_dim]，与 query
                     同 device / dtype、contiguous；提供时原地写入并返回 out 本身。
        Returns:     [num_tokens, num_heads * head_dim],   model_dtype, contiguous
        """


__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "AttentionBackend",
    "AttentionBackendKind",
    "AttentionMetadata",
    "AttentionMetadataBuilder",
    "AttentionMetadataT",
    "PagedKVPool",
    "RawAttentionMetadata",
    "parse_attention_backend_kind",
    "validate_attention_out",
    "write_kv_to_paged_pool",
]
