"""Speculative Decoding 运行配置定义（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from dataclasses import dataclass
from typing import Literal

SpeculativeMethod = Literal["draft-model"]
SPECULATIVE_METHODS: tuple[SpeculativeMethod, ...] = ("draft-model",)


@dataclass(frozen=True)
class SpeculativeConfig:
    """Speculative Decoding 配置（纯 CPU 声明，与模型权重解耦）。

    num_speculative_tokens: 每轮 Draft 最多提出的候选 Token 数（γ >= 1）。
    model:                  Draft Model ID 或本地路径（非空字符串，必填）。
    method:                 候选生成方式（当前支持 "draft-model"）。
    revision:               可选 Draft Model revision 描述符。
    """

    num_speculative_tokens: int
    model: str
    method: SpeculativeMethod = "draft-model"
    revision: str | None = None

    def __post_init__(self) -> None:
        if self.num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens 必须大于 0")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("speculative model 不能为空字符串")
        if self.method not in SPECULATIVE_METHODS:
            raise ValueError(
                f"未知 speculative method: {self.method}，"
                f"可选: {list(SPECULATIVE_METHODS)}"
            )
        if self.revision is not None and not self.revision.strip():
            raise ValueError("speculative revision 不能为空字符串")

    def __str__(self) -> str:
        return (
            f"speculative({self.method},model={self.model},"
            f"k={self.num_speculative_tokens})"
        )


__all__ = [
    "SPECULATIVE_METHODS",
    "SpeculativeConfig",
    "SpeculativeMethod",
]
