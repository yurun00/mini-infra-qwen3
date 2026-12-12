"""现代主干 Attention backend 公共导出入口。"""

from mini_infra.model.attention.backend import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackend,
    AttentionBackendKind,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataT,
    PagedKVPool,
    RawAttentionMetadata,
    parse_attention_backend_kind,
)
from mini_infra.model.attention.eager import (
    EAGER_ATTENTION_BACKEND,
    EagerAttentionBackend,
    EagerAttentionMetadata,
    EagerAttentionMetadataBuilder,
    eager_gqa_attention,
)
from mini_infra.model.attention.selector import get_attn_backend

__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "EAGER_ATTENTION_BACKEND",
    "AttentionBackend",
    "AttentionBackendKind",
    "AttentionMetadata",
    "AttentionMetadataBuilder",
    "AttentionMetadataT",
    "EagerAttentionBackend",
    "EagerAttentionMetadata",
    "EagerAttentionMetadataBuilder",
    "PagedKVPool",
    "RawAttentionMetadata",
    "eager_gqa_attention",
    "get_attn_backend",
    "parse_attention_backend_kind",
]
