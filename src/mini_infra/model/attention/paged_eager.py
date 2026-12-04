"""Paged Eager attention backend：纯 PyTorch 向量化按 block_tables 取块的 Paged 参考实现。

覆盖 Full Prefill、Chunked Prefill 与 Decode，全程零 Host-Device 同步，保障无 GPU / 无 Triton 环境下的
纯 CPU 门禁与 float32 Parity Golden Reference。
"""

from dataclasses import dataclass

import torch

from mini_infra.model.attention.backend import (
    PagedAttentionBackend,
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
    PagedKVPool,
    RawPagedAttentionMetadata,
)
from mini_infra.model.attention.dense_eager import dense_eager_gqa_attention


@dataclass(frozen=True)
class PagedEagerAttentionMetadata(PagedAttentionMetadata):
    """PagedEagerAttentionBackend 单次前向跨层共享的专属 metadata（由 builder 在前向前一次性物化）。

    slot_mapping:       [num_tokens],                                          long, contiguous
    block_tables:       [num_seqs, max_blocks],                                long, contiguous
    max_query_len:      int；纯 Decode 恒为 1
    attn_bias:          [num_seqs, 1, max_query_len, max_blocks * block_size], model_dtype, contiguous；
                        可见位置为 0，不可见位置为 finfo(dtype).min
    padded_row_indices: [num_tokens], long, contiguous；扁平 Token -> 补齐 [num_seqs * max_query_len] 行号
                        （纯 Decode 时为 None）
    """

    block_tables: torch.Tensor
    max_query_len: int
    attn_bias: torch.Tensor
    padded_row_indices: torch.Tensor | None


class PagedEagerAttentionMetadataBuilder(
    PagedAttentionMetadataBuilder[PagedEagerAttentionMetadata]
):
    """预计算加性 attn_bias 与变长行映射（纯张量算子，零 Host-Device 同步）。"""

    def build(
        self, raw_attn_metadata: RawPagedAttentionMetadata
    ) -> PagedEagerAttentionMetadata:
        query_start_loc = raw_attn_metadata.query_start_loc
        block_tables = raw_attn_metadata.block_tables
        context_lens = raw_attn_metadata.context_lens
        max_query_len = raw_attn_metadata.max_query_len
        num_tokens = raw_attn_metadata.slot_mapping.shape[0]
        dtype = self.dtype

        device = block_tables.device
        num_seqs, max_blocks = block_tables.shape
        max_history_len = max_blocks * self.block_size
        key_positions = torch.arange(max_history_len, device=device)

        if max_query_len == 1:
            # 纯 Decode 快速路径：每个请求恰 1 个 Token，可见 0 .. context_lens[b] - 1。
            allowed_mask = (key_positions.unsqueeze(0) < context_lens.unsqueeze(1)).view(
                num_seqs, 1, 1, max_history_len
            )
            attn_bias = torch.zeros(allowed_mask.shape, dtype=dtype, device=device)
            attn_bias.masked_fill_(~allowed_mask, torch.finfo(dtype).min)
            return PagedEagerAttentionMetadata(
                slot_mapping=raw_attn_metadata.slot_mapping,
                block_tables=block_tables,
                max_query_len=max_query_len,
                attn_bias=attn_bias,
                padded_row_indices=None,
            )

        # 通用变长路径（Prefill / Chunked Prefill / 混批）：纯张量算子映射，零 Host-Device 同步。
        q_starts = query_start_loc[:-1]
        q_ends = query_start_loc[1:]
        q_lens = q_ends - q_starts

        token_indices = torch.arange(num_tokens, device=device)
        # seq_indices: [num_tokens], long, contiguous；记录扁平 Token 流中每个 Token 所属的请求索引。
        seq_indices = torch.searchsorted(q_ends, token_indices, right=True)
        local_q_offsets = token_indices - q_starts[seq_indices]
        padded_row_indices = seq_indices * max_query_len + local_q_offsets

        # 请求 b 的第 q 个局部 Query 处于序列位置 (context_lens[b] - q_lens[b]) + q，
        # 可见逻辑 Key 位置 k 满足 0 <= k <= query_seq_pos 且 k < context_lens[b]（保证补齐行也至少有 k=0 可见，防 NaN）。
        local_q = torch.arange(max_query_len, device=device).unsqueeze(0)
        # query_seq_pos: [num_seqs, max_query_len], long, contiguous
        query_seq_pos = (context_lens - q_lens).unsqueeze(1) + local_q
        key_grid = key_positions.view(1, 1, max_history_len)
        # allowed_mask: [num_seqs, 1, max_query_len, max_history_len], bool, contiguous
        allowed_mask = (
            (key_grid <= query_seq_pos.unsqueeze(2))
            & (key_grid < context_lens.view(num_seqs, 1, 1))
        ).unsqueeze(1)
        attn_bias = torch.zeros(allowed_mask.shape, dtype=dtype, device=device)
        attn_bias.masked_fill_(~allowed_mask, torch.finfo(dtype).min)
        return PagedEagerAttentionMetadata(
            slot_mapping=raw_attn_metadata.slot_mapping,
            block_tables=block_tables,
            max_query_len=max_query_len,
            attn_bias=attn_bias,
            padded_row_indices=padded_row_indices,
        )


class PagedEagerAttentionBackend(PagedAttentionBackend[PagedEagerAttentionMetadata]):
    """按 block_tables 向量化 gather 历史块并委托 dense_eager_gqa_attention 执行精确注意力。"""

    kind = "eager"

    @classmethod
    def get_builder_cls(cls) -> type[PagedEagerAttentionMetadataBuilder]:
        return PagedEagerAttentionMetadataBuilder

    def forward(
        self,
        query: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: PagedEagerAttentionMetadata,
        scaling: float,
    ) -> torch.Tensor:
        """按 block_tables 取块还原各请求历史 K/V 并执行 GQA Attention，返回 o_proj 前的隐藏表示。

        query:         [num_tokens, num_heads, head_dim], model_dtype, contiguous
        kv_pool:       (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads, head_dim]，
                       model_dtype, contiguous（本步新 K/V 已就地写入）
        attn_metadata: PagedEagerAttentionMetadata（builder 预计算的 attn_bias 与变长行映射）
        Returns:       [1, num_tokens, num_heads * head_dim], model_dtype, contiguous
        """
        num_tokens, num_heads, head_dim = query.shape
        key_pool, value_pool = kv_pool
        block_size = key_pool.shape[1]
        attn_bias = attn_metadata.attn_bias
        padded_row_indices = attn_metadata.padded_row_indices
        num_seqs = attn_metadata.block_tables.shape[0]
        max_history_len = attn_metadata.block_tables.shape[1] * block_size
        history_shape = (
            num_seqs,
            max_history_len,
            key_pool.shape[2],
            key_pool.shape[3],
        )
        # key_pool[block_tables]: [num_seqs, max_blocks, block_size, num_kv_heads, head_dim], contiguous
        # -> view -> transpose(1, 2): [num_seqs, num_kv_heads, max_history_len, head_dim], non-contiguous
        history_key = (
            key_pool[attn_metadata.block_tables].view(history_shape).transpose(1, 2)
        )
        history_value = (
            value_pool[attn_metadata.block_tables].view(history_shape).transpose(1, 2)
        )

        if attn_metadata.max_query_len == 1:
            # query.unsqueeze(2): [num_seqs, num_heads, 1, head_dim], contiguous
            out = dense_eager_gqa_attention(
                query.unsqueeze(2),
                history_key,
                history_value,
                attn_bias,
                scaling,
            )
            return out.view(1, num_tokens, num_heads * head_dim)

        assert padded_row_indices is not None
        max_query_len = attn_metadata.max_query_len
        padded_query = query.new_zeros((num_seqs * max_query_len, num_heads, head_dim))
        padded_query.index_copy_(0, padded_row_indices, query)
        # view -> transpose(1, 2): [num_seqs, num_heads, max_query_len, head_dim], non-contiguous
        query_4d = padded_query.view(
            num_seqs, max_query_len, num_heads, head_dim
        ).transpose(1, 2)
        padded_out = dense_eager_gqa_attention(
            query_4d,
            history_key,
            history_value,
            attn_bias,
            scaling,
        )
        valid_out = padded_out.view(num_seqs * max_query_len, -1).index_select(
            0, padded_row_indices
        )
        return valid_out.unsqueeze(0)


# 无状态单例：get_paged_attn_backend("eager") 的返回值。
PAGED_EAGER_ATTENTION_BACKEND = PagedEagerAttentionBackend()

__all__ = [
    "PAGED_EAGER_ATTENTION_BACKEND",
    "PagedEagerAttentionBackend",
    "PagedEagerAttentionMetadata",
    "PagedEagerAttentionMetadataBuilder",
]
