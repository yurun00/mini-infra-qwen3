"""基础模型执行器（BaseModelRunner）：持有底层模型与硬件配置。

只认裸张量与底层硬件配置（device / pad_token_id），对请求队列、生命周期与高阶批处理场景完全无感知。
单步执行由各专职 Runner 在调用点显式组合：`with StepTimer(...)` 圈定计时区间，区间内直接调模型前向，
再用 `greedy_sample(logits)` 采样。
"""

import abc
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

import torch

from mini_infra.model.attention import (
    AttentionBackend,
    AttentionBackendKind,
    DenseAttentionBackend,
)

BackendT = TypeVar("BackendT", bound=AttentionBackend | DenseAttentionBackend)


def _left_pad_sequences(
    token_sequences: Sequence[Any], pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """把一组非空的一维 Token 序列左 Padding 为矩形 Tensor（内部物理张量辅助函数）。

    Returns:
        input_ids:      [B, L], long, contiguous
        attention_mask: [B, L], bool, contiguous
        position_ids:   [B, L], long, contiguous
        prompt_lengths: [B],    long, contiguous
    """
    if not token_sequences:
        raise ValueError("token_sequences 不能为空")
    prompt_lengths = []
    normalized = []
    for sequence in token_sequences:
        tensor = torch.as_tensor(sequence, dtype=torch.long, device=device)
        if tensor.ndim != 1 or tensor.numel() < 1:
            raise ValueError("每个 Prompt 必须是一维非空 Token 序列")
        normalized.append(tensor)
        prompt_lengths.append(tensor.numel())

    padded_prompt_length = max(prompt_lengths)
    batch_size = len(normalized)
    input_ids = torch.full(
        (batch_size, padded_prompt_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (batch_size, padded_prompt_length), dtype=torch.bool, device=device
    )
    for row_idx, sequence in enumerate(normalized):
        prompt_length = sequence.numel()
        input_ids[row_idx, padded_prompt_length - prompt_length :] = sequence
        attention_mask[row_idx, padded_prompt_length - prompt_length :] = True

    # 真实 Token 的逻辑位置从 0 开始；Padding 位置记为 0（会被 mask 掉）。
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.clamp_(min=0)
    return (
        input_ids,
        attention_mask,
        position_ids,
        torch.tensor(prompt_lengths, dtype=torch.long, device=device),
    )


class BaseModelRunner(abc.ABC, Generic[BackendT]):
    """基础模型执行器：持有底层模型、硬件配置与 attention backend，不承载请求批次状态。

    构造时统一接收 attention_backend，经子类覆写的 _resolve_attn_backend 按各自 KV 存储形态
    静态解析为具体的 AttentionBackend（主干）或 DenseAttentionBackend（Dense 基线）实例。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
    ):
        self.model = model
        param = next(model.parameters())
        self.device = param.device
        self.dtype = param.dtype
        self.pad_token_id = pad_token_id
        self.attn_backend: BackendT = self._resolve_attn_backend(attention_backend)

    @abc.abstractmethod
    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> BackendT:
        """按子类的 KV 存储形态将 AttentionBackendKind 解析为具体 attention backend 实例。"""


__all__ = [
    "BaseModelRunner",
]
