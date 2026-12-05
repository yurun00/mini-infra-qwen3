"""历史对照：Dense / No-Cache Attention backend 导出入口。"""

from mini_infra.model.legacy.attention.backend import (
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseAttentionMetadataBuilder,
    DenseMetadataT,
    PastKeyValue,
    RawDenseAttentionMetadata,
)
from mini_infra.model.legacy.attention.dense_eager import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseEagerAttentionBackend,
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
)
from mini_infra.model.legacy.attention.selector import get_dense_attn_backend

__all__ = [
    "DENSE_EAGER_ATTENTION_BACKEND",
    "DenseAttentionBackend",
    "DenseAttentionMetadata",
    "DenseAttentionMetadataBuilder",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionMetadata",
    "DenseEagerAttentionMetadataBuilder",
    "DenseMetadataT",
    "PastKeyValue",
    "RawDenseAttentionMetadata",
    "get_dense_attn_backend",
]
