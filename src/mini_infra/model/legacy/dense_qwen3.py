"""历史对照：零拷贝共享 Qwen3ForCausalLM 权重的稠密（Dense / No-Cache）前向执行图（归属 ⑤
model/legacy）。

仅服务于 Lockstep / DenseSlotCache 历史基线对照与数值验证：
- 通过直接引用主干 Qwen3ForCausalLM 的 Embedding / RMSNorm / Linear / Qwen3MLP 子模块实
  例，
  实现 100% 零额外显存开销的单份权重共享，同时保留完整 nn.Module 层级供 PyTorch Profiler
  探针追踪；
- 消费矩形 [batch_size, query_len] 输入与只读 past_key_values，返回 (logits,
  present_key_values)。
"""

from collections.abc import Sequence

import torch
from torch import nn

from mini_infra.model.layers import rotate_half
from mini_infra.model.legacy.attention.backend import (
    DenseAttentionBackend,
    DenseMetadataT,
    PastKeyValue,
)
from mini_infra.model.qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3Model,
)


def _apply_dense_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在 4D [batch_size, num_*_heads, query_len, head_dim] 布局上施加 RoPE。

    query:         [batch_size, num_heads, query_len, head_dim],    model_dtype,
                   non-contiguous（transpose 视图）
    key:           [batch_size, num_kv_heads, query_len, head_dim], model_dtype,
                   non-contiguous（transpose 视图）
    cosine / sine: [batch_size, query_len, head_dim],               model_dtype,
    contiguous

    Returns:
        (rotated_query, rotated_key): 形状分别同 query / key，model_dtype，contiguous
    """
    # unsqueeze(1): [batch_size, 1, query_len, head_dim]，逐元素乘加落地为 contiguous 张
    # 量。
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    rotated_query = query * cosine + rotate_half(query) * sine
    rotated_key = key * cosine + rotate_half(key) * sine
    return rotated_query, rotated_key


class DenseQwen3Attention(nn.Module):
    """零拷贝引用 Qwen3Attention 投影与归一化子模块的稠密自注意力层。"""

    def __init__(self, backbone_attn: Qwen3Attention):
        super().__init__()
        self.layer_idx = backbone_attn.layer_idx
        self.num_attention_heads = backbone_attn.num_attention_heads
        self.num_key_value_heads = backbone_attn.num_key_value_heads
        self.head_dim = backbone_attn.head_dim
        self.scaling = backbone_attn.scaling

        self.q_proj = backbone_attn.q_proj
        self.k_proj = backbone_attn.k_proj
        self.v_proj = backbone_attn.v_proj
        self.o_proj = backbone_attn.o_proj
        self.q_norm = backbone_attn.q_norm
        self.k_norm = backbone_attn.k_norm

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        attn_metadata: DenseMetadataT,
        attn_backend: DenseAttentionBackend[DenseMetadataT],
        past_key_value: PastKeyValue | None,
    ) -> tuple[torch.Tensor, PastKeyValue]:
        """执行 4D [B, H, Q, D] 稠密注意力并拼接返回更新后的 (key, value)。

        hidden_states:  [batch_size, query_len, hidden_size], model_dtype, contiguous
        cosine / sine:  [batch_size, query_len, head_dim],    model_dtype, contiguous
        past_key_value: 可选 (past_key, past_value)，各 [batch_size, num_kv_heads,
        past_len, head_dim]

        Returns:
            attention_output:  [batch_size, query_len, hidden_size], model_dtype,
                               contiguous
            present_key_value: (key, value)，各 [batch_size, num_kv_heads, past_len +
            query_len, head_dim]
        """
        batch_size, query_len, _ = hidden_states.shape
        # q_proj / k_proj / v_proj -> view: [batch_size, query_len, num_*_heads,
        # head_dim], contiguous
        query = self.q_norm(
            self.q_proj(hidden_states).view(
                batch_size, query_len, self.num_attention_heads, self.head_dim
            )
        )
        key = self.k_norm(
            self.k_proj(hidden_states).view(
                batch_size, query_len, self.num_key_value_heads, self.head_dim
            )
        )
        value = self.v_proj(hidden_states).view(
            batch_size, query_len, self.num_key_value_heads, self.head_dim
        )

        # transpose(1, 2): [batch_size, *, query_len, head_dim], non-contiguous；
        # _apply_dense_rotary_emb 逐元素计算后 query 与 key 均为 contiguous。
        query, key = _apply_dense_rotary_emb(
            query.transpose(1, 2), key.transpose(1, 2), cosine, sine
        )
        # transpose(1, 2): [batch_size, num_kv_heads, query_len, head_dim], non-contiguous
        value = value.transpose(1, 2)
        if past_key_value is not None:
            past_key, past_value = past_key_value
            # cat(dim=2): [batch_size, num_kv_heads, past_len + query_len, head_dim],
            # model_dtype, contiguous
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        present_key_value = (key, value)
        # attn_backend.forward -> [batch_size, query_len, num_heads * head_dim],
        # model_dtype, contiguous
        attention_output = attn_backend.forward(
            query, key, value, attn_metadata, self.scaling
        )
        return self.o_proj(attention_output), present_key_value


class DenseQwen3DecoderLayer(nn.Module):
    """零拷贝引用 Qwen3DecoderLayer 子模块的稠密 Decoder Layer。"""

    def __init__(self, backbone_layer: Qwen3DecoderLayer):
        super().__init__()
        self.self_attn = DenseQwen3Attention(backbone_layer.self_attn)
        self.mlp = backbone_layer.mlp
        self.input_layernorm = backbone_layer.input_layernorm
        self.post_attention_layernorm = backbone_layer.post_attention_layernorm

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        attn_metadata: DenseMetadataT,
        attn_backend: DenseAttentionBackend[DenseMetadataT],
        past_key_value: PastKeyValue | None,
    ) -> tuple[torch.Tensor, PastKeyValue]:
        """执行单层稠密 Decoder 前向。

        hidden_states: [batch_size, query_len, hidden_size], model_dtype, contiguous
        Returns:
            hidden_states:     [batch_size, query_len, hidden_size], model_dtype,
                               contiguous
            present_key_value: 当前层更新后的 PastKeyValue
        """
        attention_output, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            cosine,
            sine,
            attn_metadata,
            attn_backend,
            past_key_value,
        )
        hidden_states = hidden_states + attention_output
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, present_key_value


class DenseQwen3Model(nn.Module):
    """零拷贝共享 Qwen3Model 权重的稠密主干网络。"""

    def __init__(self, backbone_model: Qwen3Model):
        super().__init__()
        self.config = backbone_model.config
        self.embed_tokens = backbone_model.embed_tokens
        self.layers = nn.ModuleList(
            [DenseQwen3DecoderLayer(layer) for layer in backbone_model.layers]
        )
        self.norm = backbone_model.norm
        self.rotary_emb = backbone_model.rotary_emb

    def _validate_past_key_values(
        self, past_key_values: Sequence[PastKeyValue] | None, batch_size: int
    ) -> int:
        """校验 Dense 历史键值的层数、Batch 维、KV 头数、head_dim 及各层长度一致，返回
        past_len。"""
        if past_key_values is None:
            return 0
        if len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values 层数与模型层数不一致")
        past_len = past_key_values[0][0].shape[2]
        expected = (
            batch_size,
            self.config.num_key_value_heads,
            past_len,
            self.config.head_dim,
        )
        for layer_idx, (key, value) in enumerate(past_key_values):
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError(
                    "第 %d 层 KV Cache 形状错误: key=%s, value=%s, expected=%s"
                    % (
                        layer_idx,
                        tuple(key.shape),
                        tuple(value.shape),
                        expected,
                    )
                )
        return past_len

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attn_metadata: DenseMetadataT,
        attn_backend: DenseAttentionBackend[DenseMetadataT],
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[PastKeyValue] | None = None,
    ) -> tuple[torch.Tensor, list[PastKeyValue]]:
        """执行 Dense / No-Cache 主干前向，返回最终归一化隐藏状态与逐层
        present_key_values。

        input_ids:       [batch_size, query_len], long, contiguous / 切片视图
        attn_metadata:   backend 专属 DenseAttentionMetadata（由模型外
                         DenseAttentionMetadataBuilder 构建）
        attn_backend:    与 attn_metadata 配对的 DenseAttentionBackend
        position_ids:    [batch_size, query_len], long, contiguous / 切片视图（None 时自动
                         推导）
        past_key_values: 可选逐层历史 (key, value)，各 [batch_size, num_kv_heads,
        past_len, head_dim]

        Returns:
            hidden_states:      [batch_size, query_len, hidden_size], model_dtype,
                                contiguous
            present_key_values: 长度为 num_hidden_layers 的 PastKeyValue 列表
        """
        if not isinstance(attn_backend, DenseAttentionBackend):
            raise TypeError("Dense / No-Cache 路径需要配合 DenseAttentionBackend 使用")
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids 必须是形状为 [batch, sequence] 的非空 Tensor")
        device = input_ids.device
        batch_size, query_len = input_ids.shape

        normalized_past_kvs = past_key_values or None
        past_len = self._validate_past_key_values(normalized_past_kvs, batch_size)
        kv_len = past_len + query_len
        if (attn_metadata.batch_size, attn_metadata.kv_len) != (batch_size, kv_len):
            raise ValueError(
                "attn_metadata 形状 (batch_size, kv_len) 应为 %s，实际为 %s"
                % (
                    (batch_size, kv_len),
                    (attn_metadata.batch_size, attn_metadata.kv_len),
                )
            )

        if position_ids is None:
            position_ids = torch.arange(past_len, kv_len, device=device)
            # unsqueeze(0).expand: [1, query_len] -> [batch_size, query_len], long,
            # non-contiguous 广播视图
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        if tuple(position_ids.shape) != (batch_size, query_len):
            raise ValueError(
                "position_ids 应为 %s，实际为 %s"
                % ((batch_size, query_len), tuple(position_ids.shape))
            )
        position_ids = position_ids.to(device=device, dtype=torch.long)

        hidden_states = self.embed_tokens(input_ids)
        cosine, sine = self.rotary_emb(position_ids, hidden_states.dtype)

        present_key_values: list[PastKeyValue] = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_past_kv = (
                None if normalized_past_kvs is None else normalized_past_kvs[layer_idx]
            )
            hidden_states, present_key_value = decoder_layer(
                hidden_states,
                cosine,
                sine,
                attn_metadata,
                attn_backend,
                layer_past_kv,
            )
            present_key_values.append(present_key_value)

        return self.norm(hidden_states), present_key_values


class DenseQwen3ForCausalLM(nn.Module):
    """零拷贝共享 Qwen3ForCausalLM 权重的稠密因果语言模型包装器。"""

    def __init__(self, backbone: Qwen3ForCausalLM):
        super().__init__()
        self.config = backbone.config
        self.model = DenseQwen3Model(backbone.model)
        self.lm_head = backbone.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attn_metadata: DenseMetadataT,
        attn_backend: DenseAttentionBackend[DenseMetadataT],
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[PastKeyValue] | None = None,
    ) -> tuple[torch.Tensor, list[PastKeyValue]]:
        """执行 Dense / No-Cache 因果语言模型前向，返回词表 Logits 与逐层
        present_key_values。

        input_ids:       [batch_size, query_len], long, contiguous / 切片视图
        Returns:
            logits:             [batch_size, query_len, vocab_size], model_dtype,
                                contiguous
            present_key_values: 长度为 num_hidden_layers 的 PastKeyValue 列表
        """
        hidden_states, present_key_values = self.model(
            input_ids,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
            attn_backend=attn_backend,
            past_key_values=past_key_values,
        )
        return self.lm_head(hidden_states), present_key_values


def ensure_dense_model(model: nn.Module) -> nn.Module:
    """若传入标准主干 Qwen3ForCausalLM，则零拷贝包装为 DenseQwen3ForCausalLM；测试替身原样
    透传。"""
    if isinstance(model, Qwen3ForCausalLM):
        return DenseQwen3ForCausalLM(model).eval()
    return model


__all__ = [
    "DenseQwen3Attention",
    "DenseQwen3DecoderLayer",
    "DenseQwen3ForCausalLM",
    "DenseQwen3Model",
    "ensure_dense_model",
]
