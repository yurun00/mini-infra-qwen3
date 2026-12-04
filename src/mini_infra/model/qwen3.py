"""使用基础 PyTorch 实现的 Qwen3-0.6B，历史键值与 physical block pool 以纯张量形式进出。

模型层与显存管理层彻底解耦：只接受/返回 torch.Tensor，不认识任何 Cache 容器对象。
两条前向路径因张量契约与更新语义截然不同，拆分为独立入口，内部共享同一套 Decoder Layer 栈：
- forward（Dense / No-Cache baseline）：消费矩形 [batch_size, query_len] 输入、Runner 侧
  DenseAttentionMetadataBuilder 构建的 backend 专属 DenseAttentionMetadata、配对 DenseAttentionBackend
  与只读历史 past_key_values（[batch_size, num_kv_heads, past_len, head_dim]），返回 (logits, present_key_values)。
- forward_paged（Paged 主干，覆盖 Full Prefill / Chunked Prefill / Decode）：消费紧凑展平 [1, num_tokens]
  输入、必填 position_ids、Runner 侧 PagedAttentionMetadataBuilder 构建的 backend 专属 PagedAttentionMetadata、
  配对 PagedAttentionBackend 与常驻物理块池 kv_pools（PagedKVPool，[num_blocks, block_size, num_kv_heads, head_dim]），
  层内按 slot_mapping 就地写入新 K/V，仅对 logits_indices 指定位计算 lm_head 并直接返回 logits。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic

import torch
import torch.nn.functional as F
from torch import nn

from mini_infra.model.attention import (
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseMetadataT,
    PagedAttentionBackend,
    PagedAttentionMetadata,
    PagedKVPool,
    PagedMetadataT,
    PastKeyValue,
)
from mini_infra.model.config import Qwen3Config


@dataclass(frozen=True)
class _DenseStepPlan(Generic[DenseMetadataT]):
    """Dense / No-Cache 单次前向在模型入口一次性绑定、供全部层共享的执行计划。"""

    backend: DenseAttentionBackend[DenseMetadataT]
    attn_metadata: DenseMetadataT
    past_key_values: Sequence[PastKeyValue] | None


@dataclass(frozen=True)
class _PagedStepPlan(Generic[PagedMetadataT]):
    """Paged 单次前向在模型入口一次性绑定、供全部层共享的执行计划。"""

    backend: PagedAttentionBackend[PagedMetadataT]
    attn_metadata: PagedMetadataT
    kv_pools: Sequence[PagedKVPool]


_AttentionStepPlan = _DenseStepPlan | _PagedStepPlan


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm)。

    与标准 LayerNorm 相比，RMSNorm 去除了均值中心化（re-centering）操作，
    只除以均方根并乘以可学习的缩放参数 weight，从而节省约 7% 的归一化计算开销。
    """

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """对最后一维执行均方根归一化（内部升维 float32 计算方差，再转回输入精度）。

        hidden_states: [..., hidden_dim], model_dtype, contiguous
        Returns:       [..., hidden_dim], model_dtype, contiguous
        """
        # 平方和求均值使用 float32，防止 bfloat16 / float16 精度不足。
        input_dtype = hidden_states.dtype
        float_states = hidden_states.float()
        variance = float_states.pow(2).mean(dim=-1, keepdim=True)
        normalized = float_states * torch.rsqrt(variance + self.eps)
        return self.weight * normalized.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """旋转位置编码 (Rotary Position Embedding, RoPE)。

    通过将词向量拆分为二维子空间并施加复数旋转，将绝对位置信息以相对位置
    距离的形式编码进 Attention 的 Query 与 Key 中。
    """

    def __init__(self, head_dim: int, rope_theta: float):
        super().__init__()
        # 每两个维度共享一个旋转频率。inv_freq 不参与训练，所以注册为 buffer。
        dimensions = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (rope_theta ** (dimensions / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, output_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算指定位置索引的正弦与余弦编码（内部以 float32 计算角度后转回 output_dtype）。

        position_ids: [batch_size, query_len], long, contiguous / expand 或切片视图
        output_dtype: 目标输出精度（model_dtype）

        Returns:
            (cosine, sine): 各 [batch_size, query_len, head_dim], output_dtype, contiguous
        """
        # unsqueeze(-1): [batch_size, query_len, 1] * [head_dim // 2]
        #   -> [batch_size, query_len, head_dim // 2], float32, contiguous
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        # cat: [batch_size, query_len, head_dim], float32, contiguous
        embedding = torch.cat((freqs, freqs), dim=-1)
        return embedding.cos().to(output_dtype), embedding.sin().to(output_dtype)


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    """把末维向量的前后两半交换，并对原来的后半部分取负。

    hidden_states: [..., head_dim], model_dtype, contiguous / non-contiguous
    Returns:       [..., head_dim], model_dtype, contiguous
    """
    half = hidden_states.shape[-1] // 2
    # 末维切片产出 [..., head_dim // 2] 非连续视图，经 torch.cat 重排为 contiguous。
    first_half = hidden_states[..., :half]
    second_half = hidden_states[..., half:]
    return torch.cat((-second_half, first_half), dim=-1)


def _apply_rotary_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    *,
    unsqueeze_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把 RoPE 同时应用到 Query 和 Key。

    query:         Dense 下为 [batch_size, num_heads, query_len, head_dim]（transpose 视图），
                   Paged 下为 [1, num_tokens, num_heads, head_dim]（contiguous），model_dtype
    key:           Dense 下为 [batch_size, num_kv_heads, query_len, head_dim]（transpose 视图），
                   Paged 下为 [1, num_tokens, num_kv_heads, head_dim]（contiguous），model_dtype
    cosine / sine: [batch_size, query_len, head_dim], model_dtype, contiguous
    unsqueeze_dim: head 广播维位置（Dense 为 1，Paged 为 2）

    Returns:
        (rotated_query, rotated_key): 形状分别同 query / key，model_dtype，contiguous
    """
    # unsqueeze(unsqueeze_dim) 在 head 维插入长度为 1 的广播维（Dense 为 dim=1，Paged 为 dim=2）。
    cosine = cosine.unsqueeze(unsqueeze_dim)
    sine = sine.unsqueeze(unsqueeze_dim)
    # 逐元素乘加结果落地为新分配的 contiguous 张量。
    rotated_query = query * cosine + _rotate_half(query) * sine
    rotated_key = key * cosine + _rotate_half(key) * sine
    return rotated_query, rotated_key


class Qwen3Attention(nn.Module):
    """支持复用历史 K/V 的 Grouped Query Attention（核心计算委托绑定后的 attention backend）。"""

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

        # Qwen3 会在每个 attention head 内单独归一化 Query 和 Key。
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)

    def _project_qkv_unrotated(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """投影并完成 head 内 QK-Norm（暂不 transpose、暂不施加 RoPE，供 Paged 与 Dense 按各自布局消费）。

        hidden_states: [batch_size, query_len, hidden_size], model_dtype, contiguous

        Returns:
            query: [batch_size, query_len, num_heads, head_dim],    model_dtype, contiguous
            key:   [batch_size, query_len, num_kv_heads, head_dim], model_dtype, contiguous（未按 GQA 组展开）
            value: [batch_size, query_len, num_kv_heads, head_dim], model_dtype, contiguous
        """
        batch_size, query_len, _ = hidden_states.shape
        # q_proj -> view: [batch_size, query_len, num_heads, head_dim], contiguous -> q_norm: contiguous
        query = self.q_norm(
            self.q_proj(hidden_states).view(
                batch_size, query_len, self.num_attention_heads, self.head_dim
            )
        )
        # k_proj -> view: [batch_size, query_len, num_kv_heads, head_dim], contiguous -> k_norm: contiguous
        key = self.k_norm(
            self.k_proj(hidden_states).view(
                batch_size, query_len, self.num_key_value_heads, self.head_dim
            )
        )
        # v_proj -> view: [batch_size, query_len, num_kv_heads, head_dim], contiguous
        value = self.v_proj(hidden_states).view(
            batch_size, query_len, self.num_key_value_heads, self.head_dim
        )
        return query, key, value

    def _write_paged_kv_pool(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_pool: PagedKVPool,
        slot_mapping: torch.Tensor,
    ) -> None:
        """将本步新 Token 的 K/V 就地写入本层 physical block pool（全程 contiguous，零隐式拷贝）。

        key / value:  [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
        kv_pool:      (key_pool, value_pool)，各 [num_blocks, block_size, num_kv_heads, head_dim]，
                      model_dtype，contiguous，就地更新
        slot_mapping: [num_tokens], long, contiguous
        """
        key_pool, value_pool = kv_pool
        pool_shape = (-1, self.num_key_value_heads, self.head_dim)
        # view -> [num_blocks * block_size, num_kv_heads, head_dim], model_dtype, contiguous，
        # 按 slot_mapping 将每个新 Token 的 K/V 就地散写入 physical block pool。
        key_pool.view(pool_shape).index_copy_(0, slot_mapping, key)
        value_pool.view(pool_shape).index_copy_(0, slot_mapping, value)

    def _forward_paged(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        plan: _PagedStepPlan[PagedMetadataT],
    ) -> tuple[torch.Tensor, None]:
        """Paged 统一路径（Full Prefill / Chunked Prefill / Decode）：3D 紧凑布局就地写池并直接消费 kv_pool。"""
        # 直接在 [1, num_tokens, num_*_heads, head_dim] 连续布局上施加 RoPE；
        # squeeze(0) -> [num_tokens, num_*_heads, head_dim], contiguous，零拷贝写池与计算。
        query, key = _apply_rotary_embedding(query, key, cosine, sine, unsqueeze_dim=2)
        kv_pool = plan.kv_pools[self.layer_idx]
        self._write_paged_kv_pool(
            key.squeeze(0), value.squeeze(0), kv_pool, plan.attn_metadata.slot_mapping
        )
        # plan.backend.forward -> [1, num_tokens, num_heads * head_dim], model_dtype, contiguous
        attention_output = plan.backend.forward(
            query.squeeze(0), kv_pool, plan.attn_metadata, self.scaling
        )
        return self.o_proj(attention_output), None

    def _forward_dense(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        plan: _DenseStepPlan[DenseMetadataT],
    ) -> tuple[torch.Tensor, PastKeyValue]:
        """Dense / No-Cache 路径：4D [B, H, Q, D] 布局拼接历史 K/V 并执行稠密注意力。"""
        # transpose(1, 2): [batch_size, *, query_len, head_dim], non-contiguous；
        # _apply_rotary_embedding 逐元素计算后，query 与 key 均为 contiguous。
        query, key = _apply_rotary_embedding(
            query.transpose(1, 2), key.transpose(1, 2), cosine, sine, unsqueeze_dim=1
        )
        # transpose(1, 2): [batch_size, num_kv_heads, query_len, head_dim], non-contiguous
        value = value.transpose(1, 2)
        if plan.past_key_values is not None:
            past_key, past_value = plan.past_key_values[self.layer_idx]
            # cat(dim=2): [batch_size, num_kv_heads, past_len + query_len, head_dim], model_dtype, contiguous
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        present_key_value = (key, value)
        # plan.backend.forward -> [batch_size, query_len, num_heads * head_dim], model_dtype, contiguous
        attention_output = plan.backend.forward(
            query, key, value, plan.attn_metadata, self.scaling
        )
        return self.o_proj(attention_output), present_key_value

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        attn_plan: _AttentionStepPlan,
    ) -> tuple[torch.Tensor, PastKeyValue | None]:
        """执行单层自注意力（按入口绑定的 attn_plan 分派 Paged 或 Dense 路径）。

        hidden_states: [batch_size, query_len, hidden_size]（Paged 下为 [1, num_tokens, hidden_size]），
                       model_dtype, contiguous
        cosine / sine: [batch_size, query_len, head_dim], model_dtype, contiguous
        attn_plan:     Qwen3Model 入口一次性绑定的 _PagedStepPlan 或 _DenseStepPlan

        Returns:
            attention_output:  [batch_size, query_len, hidden_size], model_dtype, contiguous
            present_key_value: Dense / No-Cache 下为 (key, value)（各 [batch_size, num_kv_heads, kv_len, head_dim]）；
                               Paged 路径就地写入 kv_pool，返回 None
        """
        query, key, value = self._project_qkv_unrotated(hidden_states)
        if isinstance(attn_plan, _PagedStepPlan):
            return self._forward_paged(query, key, value, cosine, sine, attn_plan)
        return self._forward_dense(query, key, value, cosine, sine, attn_plan)


class Qwen3MLP(nn.Module):
    """Qwen3 的 SwiGLU 前馈网络。"""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """执行 SwiGLU 前馈映射：down_proj(silu(gate_proj(x)) * up_proj(x))。

        hidden_states: [batch_size, query_len, hidden_size], model_dtype, contiguous
        Returns:       [batch_size, query_len, hidden_size], model_dtype, contiguous
        """
        gate = F.silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        return self.down_proj(gate * up)


class Qwen3DecoderLayer(nn.Module):
    """一个完整的 Qwen3 Decoder Layer（Pre-Norm + Self-Attention + Pre-Norm + SwiGLU MLP）。"""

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
        attn_plan: _AttentionStepPlan,
    ) -> tuple[torch.Tensor, PastKeyValue | None]:
        """执行单层 Decoder 前向。

        hidden_states: [batch_size, query_len, hidden_size], model_dtype, contiguous
        cosine / sine: [batch_size, query_len, head_dim],    model_dtype, contiguous
        attn_plan:     单次前向全部层共享的 _PagedStepPlan 或 _DenseStepPlan

        Returns:
            hidden_states:     [batch_size, query_len, hidden_size], model_dtype, contiguous
            present_key_value: Dense 下为当前层更新后的 PastKeyValue；Paged 下为 None
        """
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        attention_output, present_key_value = self.self_attn(
            normalized, cosine, sine, attn_plan
        )
        hidden_states = residual + attention_output

        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(normalized)
        return hidden_states, present_key_value


class Qwen3Model(nn.Module):
    """由 Embedding、多个 Decoder Layer 和最终 Norm 组成的主干网络。"""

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

    def _validate_past_key_values(
        self, past_key_values: Sequence[PastKeyValue] | None, batch_size: int
    ) -> int:
        """校验 Dense 历史键值的层数、Batch 维、KV 头数、head_dim 以及各层长度一致。返回历史长度 past_len。

        past_key_values: 逐层 (key, value) 元组序列（None 时 past_len = 0），
                         各 [batch_size, num_key_value_heads, past_len, head_dim], model_dtype, contiguous
        """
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

    def _build_dense_step_plan(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        attn_metadata: DenseAttentionMetadata,
        past_key_values: Sequence[PastKeyValue] | None,
        attn_backend: DenseAttentionBackend,
    ) -> tuple[torch.Tensor, _DenseStepPlan]:
        """校验 Dense / No-Cache 输入，构造位置索引并一次性绑定 _DenseStepPlan。

        input_ids:       [batch_size, query_len], long, contiguous
        position_ids:    [batch_size, query_len], long, contiguous
                         （None 时默认 past_len .. past_len + query_len - 1）
        attn_metadata:   backend 专属 DenseAttentionMetadata（由模型外 DenseAttentionMetadataBuilder 构建）
        past_key_values: 逐层历史 (key, value)（各 [batch_size, num_kv_heads, past_len, head_dim]）
                         或 None / 空序列（无历史，past_len = 0）
        attn_backend:    与 attn_metadata 配对的 DenseAttentionBackend

        Returns:
            position_ids: [batch_size, query_len], long, contiguous / expand 视图
            plan:         _DenseStepPlan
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
            # unsqueeze(0).expand: [1, query_len] -> [batch_size, query_len], long, non-contiguous 广播视图
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        if tuple(position_ids.shape) != (batch_size, query_len):
            raise ValueError(
                "position_ids 应为 %s，实际为 %s"
                % ((batch_size, query_len), tuple(position_ids.shape))
            )
        position_ids = position_ids.to(device=device, dtype=torch.long)

        plan = _DenseStepPlan(
            backend=attn_backend,
            attn_metadata=attn_metadata,
            past_key_values=normalized_past_kvs,
        )
        return position_ids, plan

    def _build_paged_step_plan(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: PagedAttentionMetadata,
        kv_pools: Sequence[PagedKVPool],
        attn_backend: PagedAttentionBackend,
    ) -> _PagedStepPlan:
        """校验 Paged 扁平 Token 形状契约并一次性绑定 _PagedStepPlan（零 Host-Device 同步）。"""
        if not isinstance(attn_backend, PagedAttentionBackend):
            raise TypeError("Paged 路径需要配合 PagedAttentionBackend 使用")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError(
                "Paged 路径的 input_ids 必须是形状为 [1, num_tokens] 的非空 Tensor"
            )
        num_tokens = input_ids.shape[1]
        if tuple(position_ids.shape) != (1, num_tokens):
            raise ValueError(
                "Paged 路径的 position_ids 应为 %s，实际为 %s"
                % ((1, num_tokens), tuple(position_ids.shape))
            )
        if tuple(attn_metadata.slot_mapping.shape) != (num_tokens,):
            raise ValueError(
                "slot_mapping 应为 %s，实际为 %s"
                % ((num_tokens,), tuple(attn_metadata.slot_mapping.shape))
            )
        if len(kv_pools) != len(self.layers):
            raise ValueError("kv_pools 层数与模型层数不一致")
        return _PagedStepPlan(
            backend=attn_backend,
            attn_metadata=attn_metadata,
            kv_pools=kv_pools,
        )

    def _forward_layers(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_plan: _AttentionStepPlan,
    ) -> tuple[torch.Tensor, list[PastKeyValue]]:
        """共享主干：Embedding -> RoPE -> 逐层 Decoder Layer -> 最终 RMSNorm（全部经 __call__ 保留 profiler hook）。"""
        hidden_states = self.embed_tokens(input_ids)
        cosine, sine = self.rotary_emb(position_ids, hidden_states.dtype)

        present_key_values: list[PastKeyValue] = []
        for decoder_layer in self.layers:
            hidden_states, present_key_value = decoder_layer(
                hidden_states, cosine, sine, attn_plan
            )
            if present_key_value is not None:
                present_key_values.append(present_key_value)

        return self.norm(hidden_states), present_key_values

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attn_metadata: DenseAttentionMetadata,
        attn_backend: DenseAttentionBackend,
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[PastKeyValue] | None = None,
    ) -> tuple[torch.Tensor, list[PastKeyValue]]:
        """执行 Dense / No-Cache 主干网络前向，返回最终归一化隐藏状态与逐层键值状态。

        input_ids:       [batch_size, query_len], long, contiguous / 切片视图
        attn_metadata:   backend 专属 DenseAttentionMetadata（由模型外 DenseAttentionMetadataBuilder 构建）
        attn_backend:    与 attn_metadata 配对的 DenseAttentionBackend
        position_ids:    [batch_size, query_len], long, contiguous / 切片视图（None 时自动推导）
        past_key_values: 可选逐层历史 (key, value)，各 [batch_size, num_kv_heads, past_len, head_dim]

        Returns:
            hidden_states:      [batch_size, query_len, hidden_size], model_dtype, contiguous
            present_key_values: 长度为 num_hidden_layers 的 PastKeyValue 列表
        """
        position_ids, attn_plan = self._build_dense_step_plan(
            input_ids,
            position_ids,
            attn_metadata,
            past_key_values,
            attn_backend,
        )
        return self._forward_layers(input_ids, position_ids, attn_plan)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: PagedAttentionMetadata,
        attn_backend: PagedAttentionBackend,
        kv_pools: Sequence[PagedKVPool],
    ) -> torch.Tensor:
        """执行 Paged 主干网络前向（层内按 slot_mapping 就地写入 kv_pools），返回归一化隐藏状态。

        input_ids:     [1, num_tokens], long, contiguous / 切片视图
        position_ids:  [1, num_tokens], long, contiguous / 切片视图
        attn_metadata: backend 专属 PagedAttentionMetadata（由 PagedAttentionMetadataBuilder 构建）
        attn_backend:  与 attn_metadata 配对的 PagedAttentionBackend
        kv_pools:      逐层 (key_pool, value_pool)，
                       各 [num_blocks, block_size, num_kv_heads, head_dim]，model_dtype, contiguous

        Returns:
            hidden_states: [1, num_tokens, hidden_size], model_dtype, contiguous
        """
        attn_plan = self._build_paged_step_plan(
            input_ids,
            position_ids,
            attn_metadata,
            kv_pools,
            attn_backend,
        )
        hidden_states, _ = self._forward_layers(input_ids, position_ids, attn_plan)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 主干网络加上把隐藏状态映射为词表 Logits 的输出层。"""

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
        *,
        attn_metadata: DenseAttentionMetadata,
        attn_backend: DenseAttentionBackend,
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[PastKeyValue] | None = None,
    ) -> tuple[torch.Tensor, list[PastKeyValue]]:
        """执行 Dense / No-Cache 因果语言模型前向，返回词表 Logits 与逐层 present_key_values。

        input_ids:       [batch_size, query_len], long, contiguous / 切片视图
        attn_metadata:   backend 专属 DenseAttentionMetadata（由模型外 DenseAttentionMetadataBuilder 构建）
        attn_backend:    与 attn_metadata 配对的 DenseAttentionBackend
        position_ids:    [batch_size, query_len], long, contiguous / 切片视图
        past_key_values: 可选逐层历史 (key, value)，各 [batch_size, num_kv_heads, past_len, head_dim]

        Returns:
            logits:             [batch_size, query_len, vocab_size], model_dtype, contiguous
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

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: PagedAttentionMetadata,
        attn_backend: PagedAttentionBackend,
        kv_pools: Sequence[PagedKVPool],
        logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行 Paged 因果语言模型前向（层内就地写池），返回目标位词表 Logits。

        input_ids:      [1, num_tokens], long, contiguous / 切片视图
        position_ids:   [1, num_tokens], long, contiguous / 切片视图
        attn_metadata:  backend 专属 PagedAttentionMetadata（由 PagedAttentionMetadataBuilder 构建）
        attn_backend:   与 attn_metadata 配对的 PagedAttentionBackend
        kv_pools:       逐层 (key_pool, value_pool)，
                        各 [num_blocks, block_size, num_kv_heads, head_dim]，model_dtype, contiguous
        logits_indices: 可选 [num_sampled], long, contiguous；提供时仅对展平 Token 流中指定位置计算 lm_head
                        （空张量时跳过 lm_head GEMM 返回 [0, vocab_size]）；为 None 时对全部位置计算。

        Returns:
            logits: 提供 logits_indices 时 [num_sampled, vocab_size]；
                    logits_indices 为 None 时 [1, num_tokens, vocab_size]，model_dtype, contiguous
        """
        hidden_states = self.model.forward_paged(
            input_ids,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
            attn_backend=attn_backend,
            kv_pools=kv_pools,
        )
        if logits_indices is not None:
            # view -> [num_tokens, hidden_size], contiguous；
            # index_select -> [num_sampled, hidden_size], model_dtype, contiguous。
            sampled_hidden = hidden_states.view(-1, hidden_states.shape[-1]).index_select(
                0, logits_indices
            )
            return self.lm_head(sampled_hidden)
        return self.lm_head(hidden_states)


__all__ = [
    "PastKeyValue",
    "Qwen3Attention",
    "Qwen3DecoderLayer",
    "Qwen3ForCausalLM",
    "Qwen3MLP",
    "Qwen3Model",
    "RMSNorm",
    "RotaryEmbedding",
]
