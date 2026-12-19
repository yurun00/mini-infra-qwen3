"""⑤ model 层历史对照子包：承载仅服务于 Dense / Lockstep 基线路径的注意力协议、算子与零拷
贝模型包装器。"""

from mini_infra.model.legacy.attention import (
    DENSE_EAGER_ATTENTION_BACKEND,
    DenseAttentionBackend,
    DenseAttentionMetadata,
    DenseAttentionMetadataBuilder,
    DenseEagerAttentionBackend,
    DenseEagerAttentionMetadata,
    DenseEagerAttentionMetadataBuilder,
    DenseMetadataT,
    PastKeyValue,
    RawDenseAttentionMetadata,
    get_dense_attn_backend,
)
from mini_infra.model.legacy.dense_qwen3 import (
    DenseQwen3Attention,
    DenseQwen3DecoderLayer,
    DenseQwen3ForCausalLM,
    DenseQwen3Model,
    ensure_dense_model,
)

__all__ = [
    "DENSE_EAGER_ATTENTION_BACKEND",
    "DenseAttentionBackend",
    "DenseAttentionMetadata",
    "DenseAttentionMetadataBuilder",
    "DenseEagerAttentionBackend",
    "DenseEagerAttentionMetadata",
    "DenseEagerAttentionMetadataBuilder",
    "DenseMetadataT",
    "DenseQwen3Attention",
    "DenseQwen3DecoderLayer",
    "DenseQwen3ForCausalLM",
    "DenseQwen3Model",
    "PastKeyValue",
    "RawDenseAttentionMetadata",
    "ensure_dense_model",
    "get_dense_attn_backend",
]
