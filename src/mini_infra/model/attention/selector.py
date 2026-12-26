"""现代主干 Attention backend 选择器。

flash backend 依赖 Triton：flash 模块仅在 kind == "flash" 时延迟导入，
使 CPU-only 环境（未安装 Triton）仍可加载模型与 eager 路径。
"""

from mini_infra.config import AttentionBackendKind
from mini_infra.model.attention.backend import AttentionBackend
from mini_infra.model.attention.eager import EAGER_ATTENTION_BACKEND


def get_attn_backend(kind: AttentionBackendKind) -> AttentionBackend:
    """按 AttentionBackendKind 返回现代主干无状态 attention backend 实例。"""
    if kind == "eager":
        return EAGER_ATTENTION_BACKEND
    from mini_infra.model.attention.flash import FlashAttentionBackend

    return FlashAttentionBackend()


__all__ = [
    "get_attn_backend",
]
