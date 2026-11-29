"""测试与质量验证体系。

包含：
- numerics：无副作用的 Logits 数值误差与精度感知等价判据原语
- smoke：基于随机小尺寸配置模型的 CPU 快速冒烟自检（mini-infra verify smoke）
- parity/：端到端精度与数值等价性验证工具包（Cache、Batch 隔离与 Transformers 对齐）
"""

from mini_infra.verification.numerics import (
    FLOAT32_LOGITS_ATOL,
    LOW_PRECISION_FIRST_TOKEN_LOGITS_ATOL,
    are_tensors_finite,
    first_token_logit_errors,
    is_model_parity_passed,
    logits_abs_error,
    resolve_logits_atol,
)

__all__ = [
    "FLOAT32_LOGITS_ATOL",
    "LOW_PRECISION_FIRST_TOKEN_LOGITS_ATOL",
    "are_tensors_finite",
    "first_token_logit_errors",
    "is_model_parity_passed",
    "logits_abs_error",
    "resolve_logits_atol",
]
