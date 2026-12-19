"""Eager attention backend：消费扁平变长 Query 与 physical block pool 的纯 PyTorch 参考实
现。

覆盖 Full Prefill、Chunked Prefill、Decode 与 P+D 混批：按 num_decode_seqs 将前导单 Token
Decode 序列与后缀变长 Prefill 序列分流计算，避免混批下为 Decode 物化矩形 max_query_len
Score 矩阵，
全程零 Host-Device 同步，保障无 GPU / 无 Triton 环境下的纯 CPU 门禁与 float32 Parity
Golden Reference。
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_infra.model.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    AttentionMetadataBuilder,
    PagedKVPool,
    RawAttentionMetadata,
    validate_attention_out,
    write_kv_to_paged_pool,
)


def _repeat_key_value(kv_states: torch.Tensor, repeat_count: int) -> torch.Tensor:
    """把较少的 KV 头按 GQA 分组复制到与 Query 头数相同。

    kv_states: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, contiguous /
    non-contiguous
    Returns:   [batch_size, num_heads, kv_len, head_dim],    model_dtype,
               repeat_count == 1 时保持原视图，否则 contiguous
    """
    if repeat_count == 1:
        return kv_states
    return kv_states.repeat_interleave(repeat_count, dim=1)


def eager_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """显式执行 GQA QK^T -> 加性 attn_bias -> float32 Softmax -> PV 的无状态纯张量计算。

    query:       [batch_size, num_heads, query_len, head_dim], model_dtype, 末维连续
    key / value: [batch_size, num_kv_heads, kv_len, head_dim], model_dtype, 末维连续
    （contiguous / non-contiguous）
    attn_bias:   [batch_size, 1, query_len, kv_len],           model_dtype, contiguous
    Returns:     [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
    """
    batch_size, num_heads, query_len, _ = query.shape

    # 只在真正计算 Attention 前按 GQA 组展开为 [batch_size, num_heads, kv_len, head_dim]，
    # 避免 Cache 存冗余副本。
    num_kv_groups = num_heads // key.shape[1]
    attention_key = _repeat_key_value(key, num_kv_groups)
    attention_value = _repeat_key_value(value, num_kv_groups)

    # transpose(2, 3): [batch_size, num_heads, head_dim, kv_len]（non-contiguous 视图，直
    # 接由 matmul 消费）
    # -> attention_scores: [batch_size, num_heads, query_len, kv_len], model_dtype,
    # contiguous
    attention_scores = torch.matmul(query, attention_key.transpose(2, 3)) * scaling
    attention_scores = attention_scores + attn_bias

    # Softmax 显式升维 float32 归一化后再转回 model_dtype，防止低精度指数溢出。
    attention_probs = F.softmax(attention_scores, dim=-1, dtype=torch.float32)
    attention_probs = attention_probs.to(query.dtype)
    # matmul -> [batch_size, num_heads, query_len, head_dim], model_dtype, contiguous
    attention_output = torch.matmul(attention_probs, attention_value)

    # transpose(1, 2): [batch_size, query_len, num_heads, head_dim]（non-contiguous）
    # -> contiguous() -> view: [batch_size, query_len, num_heads * head_dim], model_dtype,
    # contiguous
    attention_output = attention_output.transpose(1, 2).contiguous()
    return attention_output.view(batch_size, query_len, -1)


@dataclass(frozen=True)
class EagerAttentionMetadata(AttentionMetadata):
    """EagerAttentionBackend 单次前向跨层共享的专属 metadata（由 builder 在前向前一次性物
    化）。

    按前导单 Token 序列数 num_decode_seqs 拆分为可选的 Decode 前缀与 Varlen 后缀：
    slot_mapping:               [num_tokens],
                                long, contiguous
    block_tables:               [num_seqs, max_blocks],
                                long, contiguous
    num_decode_seqs:            int；前导单 Token 序列数（0 <= num_decode_seqs <=
                                num_seqs）
    max_prefill_query_len:      int；后缀变长区最大 Query 长度（纯 Decode 时为 0）
    decode_attn_bias:           [num_decode_seqs, 1, 1, max_blocks * block_size] 或 None,
                                model_dtype, contiguous
    prefill_attn_bias:          [num_prefill_seqs, 1, max_prefill_query_len, max_blocks *
                                block_size] 或 None,
                                model_dtype, contiguous
    prefill_padded_row_indices: [num_prefill_tokens] 或 None,
    long, contiguous；
                                后缀扁平 Token -> 补齐 [num_prefill_seqs *
                                max_prefill_query_len] 行号
    """

    block_tables: torch.Tensor
    num_decode_seqs: int
    max_prefill_query_len: int
    decode_attn_bias: torch.Tensor | None
    prefill_attn_bias: torch.Tensor | None
    prefill_padded_row_indices: torch.Tensor | None


class EagerAttentionMetadataBuilder(AttentionMetadataBuilder[EagerAttentionMetadata]):
    """按 Decode 前缀与 Varlen 后缀分别预计算加性 attn_bias 与行映射（零 Host-Device 同
    步）。"""

    def build(self, raw_attn_metadata: RawAttentionMetadata) -> EagerAttentionMetadata:
        query_start_loc = raw_attn_metadata.query_start_loc
        block_tables = raw_attn_metadata.block_tables
        context_lens = raw_attn_metadata.context_lens
        num_decode_seqs = raw_attn_metadata.num_decode_seqs
        dtype = self.dtype

        device = block_tables.device
        num_seqs, max_blocks = block_tables.shape
        num_prefill_seqs = num_seqs - num_decode_seqs
        max_history_len = max_blocks * self.block_size
        key_positions = torch.arange(max_history_len, device=device)

        decode_attn_bias: torch.Tensor | None = None
        if num_decode_seqs > 0:
            # Decode 前缀快路径：每个序列恰 1 个 Token，可见 0 .. context_lens[b] - 1。
            decode_context_lens = context_lens[:num_decode_seqs]
            decode_allowed = (
                key_positions.unsqueeze(0) < decode_context_lens.unsqueeze(1)
            ).view(num_decode_seqs, 1, 1, max_history_len)
            decode_attn_bias = torch.zeros(
                decode_allowed.shape, dtype=dtype, device=device
            )
            decode_attn_bias.masked_fill_(~decode_allowed, torch.finfo(dtype).min)

        max_prefill_query_len = 0
        prefill_attn_bias: torch.Tensor | None = None
        prefill_padded_row_indices: torch.Tensor | None = None
        if num_prefill_seqs > 0:
            max_prefill_query_len = raw_attn_metadata.max_query_len
            num_prefill_tokens = raw_attn_metadata.slot_mapping.shape[0] - num_decode_seqs
            # 扣除前导单 Token 偏移（num_decode_seqs 为 Python int，零 Host-Device 同
            # 步），还原后缀局部前缀和。
            q_starts = query_start_loc[num_decode_seqs:-1] - num_decode_seqs
            q_ends = query_start_loc[num_decode_seqs + 1 :] - num_decode_seqs
            q_lens = q_ends - q_starts

            token_indices = torch.arange(num_prefill_tokens, device=device)
            # seq_indices: [num_prefill_tokens], long, contiguous；后缀内局部序列索引。
            seq_indices = torch.searchsorted(q_ends, token_indices, right=True)
            local_q_offsets = token_indices - q_starts[seq_indices]
            prefill_padded_row_indices = (
                seq_indices * max_prefill_query_len + local_q_offsets
            )

            # 后缀序列 b 的第 q 个局部 Query 处于序列位置 (prefill_context_lens[b] -
            # q_lens[b]) + q，
            # 可见逻辑 Key 位置 k 满足 0 <= k <= query_seq_pos 且 k <
            # prefill_context_lens[b]。
            prefill_context_lens = context_lens[num_decode_seqs:]
            local_q = torch.arange(max_prefill_query_len, device=device).unsqueeze(0)
            # query_seq_pos: [num_prefill_seqs, max_prefill_query_len], long, contiguous
            query_seq_pos = (prefill_context_lens - q_lens).unsqueeze(1) + local_q
            key_grid = key_positions.view(1, 1, max_history_len)
            # prefill_allowed: [num_prefill_seqs, 1, max_prefill_query_len,
            # max_history_len], bool, contiguous
            prefill_allowed = (
                (key_grid <= query_seq_pos.unsqueeze(2))
                & (key_grid < prefill_context_lens.view(num_prefill_seqs, 1, 1))
            ).unsqueeze(1)
            prefill_attn_bias = torch.zeros(
                prefill_allowed.shape, dtype=dtype, device=device
            )
            prefill_attn_bias.masked_fill_(~prefill_allowed, torch.finfo(dtype).min)

        return EagerAttentionMetadata(
            slot_mapping=raw_attn_metadata.slot_mapping,
            block_tables=block_tables,
            num_decode_seqs=num_decode_seqs,
            max_prefill_query_len=max_prefill_query_len,
            decode_attn_bias=decode_attn_bias,
            prefill_attn_bias=prefill_attn_bias,
            prefill_padded_row_indices=prefill_padded_row_indices,
        )


class EagerAttentionBackend(AttentionBackend[EagerAttentionMetadata]):
    """按 block_tables 向量化 gather 历史块，并分流 Decode 前缀与 Varlen 后缀执行精确注意
    力。"""

    kind = "eager"

    @classmethod
    def get_builder_cls(cls) -> type[EagerAttentionMetadataBuilder]:
        return EagerAttentionMetadataBuilder

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: EagerAttentionMetadata,
        scaling: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """按 slot_mapping 就地写池、按 block_tables 还原历史 K/V 并分流执行 GQA
        Attention。

        query:         [num_tokens, num_heads, head_dim],    model_dtype, contiguous
        key / value:   [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        kv_pool:       (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads,
                       head_dim]，
                       model_dtype, contiguous（就地写入本步新 K/V）
        attn_metadata: EagerAttentionMetadata（builder 预计算的分流 attn_bias 与变长行映
        射）
        out:           可选预分配输出缓冲 [num_tokens, num_heads * head_dim]，同 device /
                       dtype、contiguous；提供时原地写入并返回 out。
        Returns:       [num_tokens, num_heads * head_dim],   model_dtype, contiguous
        """
        if out is not None:
            validate_attention_out(out, query)
        write_kv_to_paged_pool(key, value, kv_pool, attn_metadata.slot_mapping)
        _, num_heads, head_dim = query.shape
        out_dim = num_heads * head_dim
        key_pool, value_pool = kv_pool
        block_size = key_pool.shape[1]
        num_seqs = attn_metadata.block_tables.shape[0]
        num_decode_seqs = attn_metadata.num_decode_seqs
        num_prefill_seqs = num_seqs - num_decode_seqs
        max_history_len = attn_metadata.block_tables.shape[1] * block_size
        history_shape = (
            num_seqs,
            max_history_len,
            key_pool.shape[2],
            key_pool.shape[3],
        )
        # key_pool[block_tables]: [num_seqs, max_blocks, block_size, num_kv_heads,
        # head_dim], contiguous
        # -> view -> transpose(1, 2): [num_seqs, num_kv_heads, max_history_len, head_dim],
        # non-contiguous
        history_key = (
            key_pool[attn_metadata.block_tables].view(history_shape).transpose(1, 2)
        )
        history_value = (
            value_pool[attn_metadata.block_tables].view(history_shape).transpose(1, 2)
        )

        decode_out: torch.Tensor | None = None
        if num_decode_seqs > 0:
            assert attn_metadata.decode_attn_bias is not None
            # query[:num_decode_seqs].unsqueeze(2): [num_decode_seqs, num_heads, 1,
            # head_dim], contiguous
            decode_out = eager_gqa_attention(
                query[:num_decode_seqs].unsqueeze(2),
                history_key[:num_decode_seqs],
                history_value[:num_decode_seqs],
                attn_metadata.decode_attn_bias,
                scaling,
            ).view(num_decode_seqs, out_dim)
            if num_prefill_seqs == 0:
                if out is not None:
                    out.copy_(decode_out)
                    return out
                return decode_out

        assert attn_metadata.prefill_attn_bias is not None
        assert attn_metadata.prefill_padded_row_indices is not None
        max_prefill_q = attn_metadata.max_prefill_query_len
        padded_query = query.new_zeros(
            (num_prefill_seqs * max_prefill_q, num_heads, head_dim)
        )
        padded_query.index_copy_(
            0, attn_metadata.prefill_padded_row_indices, query[num_decode_seqs:]
        )
        # view -> transpose(1, 2): [num_prefill_seqs, num_heads, max_prefill_q, head_dim],
        # non-contiguous
        query_4d = padded_query.view(
            num_prefill_seqs, max_prefill_q, num_heads, head_dim
        ).transpose(1, 2)
        padded_out = eager_gqa_attention(
            query_4d,
            history_key[num_decode_seqs:],
            history_value[num_decode_seqs:],
            attn_metadata.prefill_attn_bias,
            scaling,
        )
        # prefill_out: [num_prefill_tokens, out_dim], model_dtype, contiguous
        prefill_out = padded_out.view(
            num_prefill_seqs * max_prefill_q, out_dim
        ).index_select(0, attn_metadata.prefill_padded_row_indices)
        if decode_out is None:
            if out is not None:
                out.copy_(prefill_out)
                return out
            return prefill_out
        if out is not None:
            out[:num_decode_seqs].copy_(decode_out)
            out[num_decode_seqs:].copy_(prefill_out)
            return out
        # cat(dim=0): [num_tokens, out_dim], model_dtype, contiguous
        return torch.cat((decode_out, prefill_out), dim=0)


# 无状态单例：get_attn_backend("eager") 的返回值。
EAGER_ATTENTION_BACKEND = EagerAttentionBackend()

__all__ = [
    "EAGER_ATTENTION_BACKEND",
    "EagerAttentionBackend",
    "EagerAttentionMetadata",
    "EagerAttentionMetadataBuilder",
    "eager_gqa_attention",
]
