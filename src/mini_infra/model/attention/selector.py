"""Attention backend 选择器（对标 vLLM attention/selector.py，按 Dense / Paged 存储形态分离）。

flash backend 依赖 Triton：dense_flash 与 paged_flash 模块仅在 kind == "flash" 时延迟导入，
使 CPU-only 环境（未安装 Triton）仍可加载模型与 eager 路径。
"""

from mini_infra.model.attention.backend import (
    AttentionBackendKind,
    DenseAttentionBackend,
    PagedAttentionBackend,
)
from mini_infra.model.attention.dense_eager import DENSE_EAGER_ATTENTION_BACKEND
from mini_infra.model.attention.paged_eager import PAGED_EAGER_ATTENTION_BACKEND


def get_dense_attn_backend(kind: AttentionBackendKind) -> DenseAttentionBackend:
    """按 AttentionBackendKind 返回 Dense / No-Cache 无状态 attention backend 实例。"""
    if kind == "eager":
        return DENSE_EAGER_ATTENTION_BACKEND
    from mini_infra.model.attention.dense_flash import DenseFlashAttentionBackend

    return DenseFlashAttentionBackend()


def get_paged_attn_backend(kind: AttentionBackendKind) -> PagedAttentionBackend:
    """按 AttentionBackendKind 返回 Paged 无状态 attention backend 实例。"""
    if kind == "eager":
        return PAGED_EAGER_ATTENTION_BACKEND
    from mini_infra.model.attention.paged_flash import PagedFlashAttentionBackend

    return PagedFlashAttentionBackend()


__all__ = [
    "get_dense_attn_backend",
    "get_paged_attn_backend",
]
