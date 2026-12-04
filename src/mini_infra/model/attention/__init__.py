"""Attention backend 公共导出入口（现代主干 + Dense 历史基线）。"""

from mini_infra.model.attention.backend import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackend,
    AttentionBackendKind,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataT,
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseAttentionMetadataBuilder,
    DenseMetadataT,
    PagedKVPool,
    PastKeyValue,
    RawAttentionMetadata,
    RawDenseAttentionMetadata,
    parse_attention_backend_kind,
)
from mini_infra.model.attention.dense_eager import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseEagerAttentionBackend,
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
)
from mini_infra.model.attention.eager import (
    EAGER_ATTENTION_BACKEND,
    EagerAttentionBackend,
    EagerAttentionMetadata,
    EagerAttentionMetadataBuilder,
)
from mini_infra.model.attention.selector import (
    get_attn_backend,
    get_dense_attn_backend,
)

__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "DENSE_EAGER_ATTENTION_BACKEND",
    "EAGER_ATTENTION_BACKEND",
    "AttentionBackend",
    "AttentionBackendKind",
    "AttentionMetadata",
    "AttentionMetadataBuilder",
    "AttentionMetadataT",
    "DenseAttentionBackend",
    "DenseAttentionMetadata",
    "DenseAttentionMetadataBuilder",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionMetadata",
    "DenseEagerAttentionMetadataBuilder",
    "DenseMetadataT",
    "EagerAttentionBackend",
    "EagerAttentionMetadata",
    "EagerAttentionMetadataBuilder",
    "PagedKVPool",
    "PastKeyValue",
    "RawAttentionMetadata",
    "RawDenseAttentionMetadata",
    "get_attn_backend",
    "get_dense_attn_backend",
    "parse_attention_backend_kind",
]
