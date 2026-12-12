"""历史对照：Dense / No-Cache Attention backend 选择器。"""

from mini_infra.model.attention.backend import AttentionBackendKind
from mini_infra.model.legacy.attention.backend import DenseAttentionBackend
from mini_infra.model.legacy.attention.dense_eager import DENSE_EAGER_ATTENTION_BACKEND


def get_dense_attn_backend(kind: AttentionBackendKind) -> DenseAttentionBackend:
    """按 AttentionBackendKind 返回 Dense / No-Cache 无状态 attention backend 实例。"""
    if kind == "eager":
        return DENSE_EAGER_ATTENTION_BACKEND
    from mini_infra.model.legacy.attention.dense_flash import DenseFlashAttentionBackend

    return DenseFlashAttentionBackend()


__all__ = [
    "get_dense_attn_backend",
]
