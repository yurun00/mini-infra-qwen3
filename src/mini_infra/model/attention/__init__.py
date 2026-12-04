"""Attention backend 公共导出入口（按 Dense / Paged 存储形态分离）。"""

from mini_infra.model.attention.backend import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackend,
    AttentionBackendKind,
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseAttentionMetadataBuilder,
    DenseMetadataT,
    PagedAttentionBackend,
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
    PagedKVPool,
    PagedMetadataT,
    PastKeyValue,
    RawDenseAttentionMetadata,
    RawPagedAttentionMetadata,
    parse_attention_backend_kind,
)
from mini_infra.model.attention.dense_eager import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseEagerAttentionBackend,
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
)
from mini_infra.model.attention.paged_eager import (
    PAGED_EAGER_ATTENTION_BACKEND,
    PagedEagerAttentionBackend,
    PagedEagerAttentionMetadata,
    PagedEagerAttentionMetadataBuilder,
)
from mini_infra.model.attention.selector import (
    get_dense_attn_backend,
    get_paged_attn_backend,
)

__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "DENSE_EAGER_ATTENTION_BACKEND",
    "PAGED_EAGER_ATTENTION_BACKEND",
    "AttentionBackend",
    "AttentionBackendKind",
    "DenseAttentionBackend",
    "DenseAttentionMetadata",
    "DenseAttentionMetadataBuilder",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionMetadata",
    "DenseEagerAttentionMetadataBuilder",
    "DenseMetadataT",
    "PagedAttentionBackend",
    "PagedAttentionMetadata",
    "PagedAttentionMetadataBuilder",
    "PagedEagerAttentionBackend",
    "PagedEagerAttentionMetadata",
    "PagedEagerAttentionMetadataBuilder",
    "PagedKVPool",
    "PagedMetadataT",
    "PastKeyValue",
    "RawDenseAttentionMetadata",
    "RawPagedAttentionMetadata",
    "get_dense_attn_backend",
    "get_paged_attn_backend",
    "parse_attention_backend_kind",
]
