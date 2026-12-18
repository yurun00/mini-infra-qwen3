"""模型 Module 级 Scope 追踪钩子（record_function）。"""

from collections.abc import Mapping
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle

# 默认 module 级 scope：类名 -> 类别。最外层的 scope 吸收子模块（如 attention 内的 q/k
# norm 与投影）。
MODULE_SCOPES: dict[str, str] = {
    "Qwen3Attention": "attention_block",
    "DenseQwen3Attention": "attention_block",
    "Qwen3MLP": "mlp_block",
    "RMSNorm": "norm",
    "RotaryEmbedding": "rope",
    "Embedding": "embedding",
}

_DEFAULT_MODULE_NAME_SCOPES: dict[str, str] = {"lm_head": "lm_head"}


def install_scope_hooks(
    model: torch.nn.Module,
    *,
    scope_by_class_name: Mapping[str, str] | None = None,
    scope_by_module_name: Mapping[str, str] | None = None,
) -> list[RemovableHandle]:
    """给关键模块挂 record_function 范围，使 profiler 能把耗时归到
    attention/mlp/norm/lm_head 等模块。

    支持通过 scope_by_class_name / scope_by_module_name 覆盖默认映射，避免底层 profiling
    写死单一模型结构。
    """
    from torch.profiler import record_function

    class_scopes = MODULE_SCOPES if scope_by_class_name is None else scope_by_class_name
    name_scopes = (
        _DEFAULT_MODULE_NAME_SCOPES
        if scope_by_module_name is None
        else scope_by_module_name
    )

    handles: list[RemovableHandle] = []
    stack: list[Any] = []

    def pre(label: str):
        def hook(_module: torch.nn.Module, _inputs: Any) -> None:
            if stack:  # 已在某个 scope 内，不重复计数
                stack.append(None)
                return
            ctx = record_function(f"mi_scope::{label}")
            ctx.__enter__()
            stack.append(ctx)

        return hook

    def post(_module: torch.nn.Module, _inputs: Any, _output: Any) -> None:
        ctx = stack.pop()
        if ctx is not None:
            ctx.__exit__(None, None, None)

    for name, module in model.named_modules():
        label = class_scopes.get(type(module).__name__) or name_scopes.get(name)
        if label:
            handles.append(module.register_forward_pre_hook(pre(label)))
            handles.append(module.register_forward_hook(post))
    return handles


__all__ = [
    "MODULE_SCOPES",
    "install_scope_hooks",
]
