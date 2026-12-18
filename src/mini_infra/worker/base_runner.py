"""基础模型执行器（BaseModelRunner）：持有底层模型与硬件配置。

只认裸张量与底层硬件配置（device / dtype / pad_token_id），对请求队列、生命周期与高阶批处
理场景完全无感知。
单步执行由各专职 Runner 在调用点显式组合：`with StepTimer(...)` 圈定计时区间，区间内直接调
模型前向，
再用 `greedy_sample(logits)` 采样。
"""

import abc
from typing import Generic, TypeVar

import torch

from mini_infra.model.attention import AttentionBackendKind

BackendT = TypeVar("BackendT")


class BaseModelRunner(abc.ABC, Generic[BackendT]):
    """基础模型执行器：持有底层模型、硬件配置与无状态 attention backend，不承载请求批次状
    态。

    构造时统一接收 attention_backend，经子类覆写的 _resolve_attn_backend 静态解析为具体实
    例。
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
        """按子类的 KV 存储形态将 AttentionBackendKind 解析为具体 attention backend
        实例。"""


__all__ = [
    "BaseModelRunner",
]
