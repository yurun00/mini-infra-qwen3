"""Qwen3 通用无状态 / 参数算子层（RMSNorm、RoPE、SwiGLU MLP）。

本模块算子仅对末维（hidden_size / head_dim）及位置维做逐元素或线性变换，
对前导维形态完全无感——既服务现代主干的一维紧凑 Token 流（[num_tokens, ...]），
也供 model/legacy 稠密基线的矩形批次张量（[batch_size, query_len, ...]）直接复用。
"""

import torch
import torch.nn.functional as F
from torch import nn

from mini_infra.model.config import Qwen3Config


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm)。

    去除均值中心化（re-centering），仅除以均方根并乘以可学习的缩放参数 weight。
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
        input_dtype = hidden_states.dtype
        float_states = hidden_states.float()
        variance = float_states.pow(2).mean(dim=-1, keepdim=True)
        normalized = float_states * torch.rsqrt(variance + self.eps)
        return self.weight * normalized.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """旋转位置编码 (Rotary Position Embedding, RoPE)。

    将词向量拆分为二维子空间并施加复数旋转，把绝对位置编码为 Query 与 Key 间的相对位置距
    离。
    """

    def __init__(self, head_dim: int, rope_theta: float):
        super().__init__()
        # 每两个维度共享一个旋转频率；inv_freq 不参与训练，注册为非持久化 buffer（保持
        # float32）。
        dimensions = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (rope_theta ** (dimensions / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, output_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算指定位置索引的余弦与正弦编码（内部以 float32 计算角度后转回
        output_dtype）。

        position_ids: [...,], long, contiguous / expand 或切片视图（主干为 [num_tokens]，
        legacy 为 [B, Q]）
        output_dtype: 目标输出精度（model_dtype）

        Returns:
            (cosine, sine): 各 [..., head_dim], output_dtype, contiguous
        """
        # unsqueeze(-1): [..., 1] * [head_dim // 2] -> [..., head_dim // 2], float32,
        # contiguous
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        # cat: [..., head_dim], float32, contiguous
        embedding = torch.cat((freqs, freqs), dim=-1)
        return embedding.cos().to(output_dtype), embedding.sin().to(output_dtype)


def rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    """把末维向量的前后两半交换，并对原来的后半部分取负。

    hidden_states: [..., head_dim], model_dtype, contiguous / non-contiguous
    Returns:       [..., head_dim], model_dtype, contiguous
    """
    half = hidden_states.shape[-1] // 2
    # 末维切片产出 [..., head_dim // 2] 非连续视图，经 torch.cat 重排为 contiguous。
    first_half = hidden_states[..., :half]
    second_half = hidden_states[..., half:]
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在扁平变长布局上将 RoPE 同时施加到 Query 与 Key。

    query:         [num_tokens, num_heads, head_dim],    model_dtype, contiguous
    key:           [num_tokens, num_kv_heads, head_dim], model_dtype, contiguous
    cosine / sine: [num_tokens, head_dim],               model_dtype, contiguous

    Returns:
        (rotated_query, rotated_key): 形状分别同 query / key，model_dtype，contiguous
    """
    # unsqueeze(1): [num_tokens, 1, head_dim]，沿 head 维广播，逐元素乘加落地为 contiguous
    # 张量。
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    rotated_query = query * cosine + rotate_half(query) * sine
    rotated_key = key * cosine + rotate_half(key) * sine
    return rotated_query, rotated_key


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

        hidden_states: [..., hidden_size], model_dtype, contiguous
        Returns:       [..., hidden_size], model_dtype, contiguous
        """
        gate = F.silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        return self.down_proj(gate * up)


__all__ = [
    "Qwen3MLP",
    "RMSNorm",
    "RotaryEmbedding",
    "apply_rotary_emb",
    "rotate_half",
]
