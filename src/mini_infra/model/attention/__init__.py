"""Attention backend 公共导出入口（按 Dense / Paged 存储形态分离）。"""

from mini_infra.model.attention.backend import (
    ATTENTION_BACKEND_KINDS,
    AttentionBackend,
    AttentionBackendKind,
    AttentionContext,
    ContextT,
    DenseAttentionBackend,
    PagedAttentionBackend,
    PastKeyValue,
    parse_attention_backend_kind,
)
from mini_infra.model.attention.dense_eager import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseEagerAttentionBackend,
    DenseEagerAttentionContext,
)
from mini_infra.model.attention.paged_eager import (
    PAGED_EAGER_ATTENTION_BACKEND,
    PagedEagerAttentionBackend,
    PagedEagerAttentionContext,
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
    "AttentionContext",
    "ContextT",
    "DenseAttentionBackend",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionContext",
    "PagedAttentionBackend",
    "PagedEagerAttentionBackend",
    "PagedEagerAttentionContext",
    "PastKeyValue",
    "get_dense_attn_backend",
    "get_paged_attn_backend",
    "parse_attention_backend_kind",
]
