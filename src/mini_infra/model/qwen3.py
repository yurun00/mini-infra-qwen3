"""现代主干 Qwen3-0.6B 模型计算图（Pure Tensor-In, Tensor-Out）。

面向 Paged Varlen / Ragged Batch 与静态图捕获（CUDA Graph）的唯一生产模型主干：
- 全程采用紧凑无 Padding 扁平张量契约：input_ids / position_ids 为 [num_tokens]，
  层间隐藏状态为 [num_tokens, hidden_size]，零动态分支、零包装对象分配、零元组拆装箱；
- 权重结构严格保持 Hugging Face safetensors 标准命名层级，供 load_model 原地加载；
- 历史 Dense / No-Cache 对照路径已隔离至 mini_infra.model.legacy（零拷贝复用本模块权重）。
"""

from collections.abc import Sequence

import torch
from torch import nn

from mini_infra.model.attention import (
    AttentionBackend,
    AttentionMetadataT,
    PagedKVPool,
)
from mini_infra.model.config import Qwen3Config
from mini_infra.model.layers import (
    Qwen3MLP,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_emb,
)


class Qwen3Attention(nn.Module):
    """现代主干 Grouped Query Attention：层内按 slot_mapping 就地写池并委托 AttentionBackend 计算。"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = config.head_dim**-0.5

        query_size = config.num_attention_heads * config.head_dim
        key_value_size = config.num_key_value_heads * config.head_dim

        self.q_proj = nn.Linear(config.hidden_size, query_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, key_value_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, key_value_size, bias=False)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=False)

        # Qwen3 在每个 attention head 内单独对 Query 与 Key 做 RMSNorm。
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

    def _project_qkv(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """线性投影并完成 head 内 QK-Norm。

        hidden_states: [num_tokens, hidden_size], model_dtype, contiguous

        Returns:
            query: [num_tokens, num_heads, head_dim],    model_dtype, contiguous
            key:   [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous（未按 GQA 组展开）
            value: [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        """
        num_tokens = hidden_states.shape[0]
        # q_proj -> view: [num_tokens, num_heads, head_dim], contiguous -> q_norm: contiguous
        query = self.q_norm(
            self.q_proj(hidden_states).view(
                num_tokens, self.num_attention_heads, self.head_dim
            )
        )
        # k_proj -> view: [num_tokens, num_kv_heads, head_dim], contiguous -> k_norm: contiguous
        key = self.k_norm(
            self.k_proj(hidden_states).view(
                num_tokens, self.num_key_value_heads, self.head_dim
            )
        )
        # v_proj -> view: [num_tokens, num_kv_heads, head_dim], contiguous
        value = self.v_proj(hidden_states).view(
            num_tokens, self.num_key_value_heads, self.head_dim
        )
        return query, key, value

    def _write_kv_pool(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_pool: PagedKVPool,
        slot_mapping: torch.Tensor,
    ) -> None:
        """将本步新 Token 的 K/V 就地散写入本层 physical block pool（全程 contiguous，零隐式拷贝）。

        key / value:  [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        kv_pool:      (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads, head_dim]，
                      model_dtype，contiguous，就地更新
        slot_mapping: [num_tokens], long, contiguous
        """
        key_pool, value_pool = kv_pool
        pool_shape = (-1, self.num_key_value_heads, self.head_dim)
        # view -> [num_blocks * block_size, num_kv_heads, head_dim], model_dtype, contiguous
        key_pool.view(pool_shape).index_copy_(0, slot_mapping, key)
        value_pool.view(pool_shape).index_copy_(0, slot_mapping, value)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: AttentionMetadataT,
        attn_backend: AttentionBackend[AttentionMetadataT],
    ) -> torch.Tensor:
        """执行单层扁平变长自注意力（Full Prefill / Chunked Prefill / Decode / P+D 混批通用）。

        hidden_states: [num_tokens, hidden_size], model_dtype, contiguous
        cosine / sine: [num_tokens, head_dim],    model_dtype, contiguous
        kv_pool:       本层 (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads, head_dim]
        attn_metadata: backend 专属 AttentionMetadata（含 slot_mapping）
        attn_backend:  与 attn_metadata 配对的无状态 AttentionBackend

        Returns:
            attention_output: [num_tokens, hidden_size], model_dtype, contiguous
        """
        query, key, value = self._project_qkv(hidden_states)
        query, key = apply_rotary_emb(query, key, cosine, sine)
        self._write_kv_pool(key, value, kv_pool, attn_metadata.slot_mapping)
        # attn_backend.forward -> [num_tokens, num_heads * head_dim], model_dtype, contiguous
        attention_output = attn_backend.forward(
            query, kv_pool, attn_metadata, self.scaling
        )
        return self.o_proj(attention_output)


class Qwen3DecoderLayer(nn.Module):
    """单个 Qwen3 Decoder Layer（Pre-Norm + Self-Attention + Pre-Norm + SwiGLU MLP）。"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        kv_pool: PagedKVPool,
        attn_metadata: AttentionMetadataT,
        attn_backend: AttentionBackend[AttentionMetadataT],
    ) -> torch.Tensor:
        """执行单层扁平 Decoder 前向。

        hidden_states: [num_tokens, hidden_size], model_dtype, contiguous
        cosine / sine: [num_tokens, head_dim],    model_dtype, contiguous
        Returns:       [num_tokens, hidden_size], model_dtype, contiguous
        """
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            cosine,
            sine,
            kv_pool,
            attn_metadata,
            attn_backend,
        )
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states


class Qwen3Model(nn.Module):
    """由 Embedding、多个 Decoder Layer 和最终 RMSNorm 组成的现代主干网络。"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(config, layer_idx=layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)

    def _validate_inputs(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadataT,
        attn_backend: AttentionBackend[AttentionMetadataT],
        kv_pools: Sequence[PagedKVPool],
    ) -> None:
        """校验扁平一维 Token 契约（纯 Python 元数据检查，零 Host-Device 同步）。"""
        if not isinstance(attn_backend, AttentionBackend):
            raise TypeError("Qwen3Model 需要配合 AttentionBackend 使用")
        if input_ids.ndim != 1 or input_ids.shape[0] < 1:
            raise ValueError("input_ids 必须是形状为 [num_tokens] 的一维非空 Tensor")
        num_tokens = input_ids.shape[0]
        if tuple(position_ids.shape) != (num_tokens,):
            raise ValueError(
                "position_ids 应为 %s，实际为 %s"
                % ((num_tokens,), tuple(position_ids.shape))
            )
        if tuple(attn_metadata.slot_mapping.shape) != (num_tokens,):
            raise ValueError(
                "slot_mapping 应为 %s，实际为 %s"
                % ((num_tokens,), tuple(attn_metadata.slot_mapping.shape))
            )
        if len(kv_pools) != len(self.layers):
            raise ValueError("kv_pools 层数与模型层数不一致")

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadataT,
        attn_backend: AttentionBackend[AttentionMetadataT],
        kv_pools: Sequence[PagedKVPool],
    ) -> torch.Tensor:
        """执行扁平变长主干网络前向（层内按 slot_mapping 就地写入 kv_pools），返回归一化隐藏状态。

        input_ids:     [num_tokens], long, contiguous / 切片视图
        position_ids:  [num_tokens], long, contiguous / 切片视图
        attn_metadata: backend 专属 AttentionMetadata（由 AttentionMetadataBuilder 构建）
        attn_backend:  与 attn_metadata 配对的 AttentionBackend
        kv_pools:      逐层 (key_pool, value_pool)，
                       各 [num_blocks, block_size, num_kv_heads, head_dim]，model_dtype, contiguous

        Returns:
            hidden_states: [num_tokens, hidden_size], model_dtype, contiguous
        """
        self._validate_inputs(
            input_ids, position_ids, attn_metadata, attn_backend, kv_pools
        )
        # embed_tokens: [num_tokens] -> [num_tokens, hidden_size], model_dtype, contiguous
        hidden_states = self.embed_tokens(input_ids)
        # rotary_emb: [num_tokens] -> 各 [num_tokens, head_dim], model_dtype, contiguous
        cosine, sine = self.rotary_emb(position_ids, hidden_states.dtype)

        for decoder_layer, kv_pool in zip(self.layers, kv_pools):
            hidden_states = decoder_layer(
                hidden_states, cosine, sine, kv_pool, attn_metadata, attn_backend
            )
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 现代主干网络加上把隐藏状态映射为词表 Logits 的输出层。"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.tie_weights()

    def tie_weights(self) -> None:
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadataT,
        attn_backend: AttentionBackend[AttentionMetadataT],
        kv_pools: Sequence[PagedKVPool],
        logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行因果语言模型前向（层内就地写池），返回目标位词表 Logits。

        input_ids:      [num_tokens], long, contiguous / 切片视图
        position_ids:   [num_tokens], long, contiguous / 切片视图
        attn_metadata:  backend 专属 AttentionMetadata（由 AttentionMetadataBuilder 构建）
        attn_backend:   与 attn_metadata 配对的 AttentionBackend
        kv_pools:       逐层 (key_pool, value_pool)，
                        各 [num_blocks, block_size, num_kv_heads, head_dim]，model_dtype, contiguous
        logits_indices: 可选 [num_sampled], long, contiguous；提供时仅对展平 Token 流中指定位置计算 lm_head
                        （空张量时跳过 lm_head GEMM 返回 [0, vocab_size]）；为 None 时对全部位置计算。

        Returns:
            logits: 提供 logits_indices 时 [num_sampled, vocab_size]；
                    logits_indices 为 None 时 [num_tokens, vocab_size]，model_dtype, contiguous
        """
        hidden_states = self.model(
            input_ids,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
            attn_backend=attn_backend,
            kv_pools=kv_pools,
        )
        if logits_indices is not None:
            # index_select: [num_tokens, hidden_size] -> [num_sampled, hidden_size], model_dtype, contiguous
            hidden_states = hidden_states.index_select(0, logits_indices)
        return self.lm_head(hidden_states)


__all__ = [
    "Qwen3Attention",
    "Qwen3DecoderLayer",
    "Qwen3ForCausalLM",
    "Qwen3Model",
]
