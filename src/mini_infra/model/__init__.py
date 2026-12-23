"""Qwen3 模型纯张量算子架构（现代主干公开导出）。"""

from mini_infra.model.attention import (
    ATTENTION_BACKEND_KINDS,
    EAGER_ATTENTION_BACKEND,
    AttentionBackend,
    AttentionBackendKind,
    AttentionMetadata,
    AttentionMetadataBuilder,
    PagedKVPool,
    RawAttentionMetadata,
    get_attn_backend,
    parse_attention_backend_kind,
)
from mini_infra.model.config import (
    DEFAULT_DRAFT_MODEL_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    DEFAULT_TARGET_MODEL_ID,
    MODEL_REVISIONS,
    ModelConfig,
    Qwen3Config,
    model_dtype_from_config,
)
from mini_infra.model.layers import (
    Qwen3MLP,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_emb,
    rotate_half,
)
from mini_infra.model.loader import (
    load_model,
    resolve_model_directory,
)
from mini_infra.model.qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3Model,
)

__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "DEFAULT_DRAFT_MODEL_ID",
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_TARGET_MODEL_ID",
    "EAGER_ATTENTION_BACKEND",
    "MODEL_REVISIONS",
    "ModelConfig",
    "AttentionBackend",
    "AttentionBackendKind",
    "AttentionMetadata",
    "AttentionMetadataBuilder",
    "PagedKVPool",
    "Qwen3Attention",
    "Qwen3Config",
    "Qwen3DecoderLayer",
    "Qwen3ForCausalLM",
    "Qwen3MLP",
    "Qwen3Model",
    "RMSNorm",
    "RawAttentionMetadata",
    "RotaryEmbedding",
    "apply_rotary_emb",
    "get_attn_backend",
    "load_model",
    "model_dtype_from_config",
    "parse_attention_backend_kind",
    "resolve_model_directory",
    "rotate_half",
]
