"""执行后端与 CUDA Graph 纯配置枚举定义（栈下纯 CPU 共享配置层，零 torch 依赖）。"""

from __future__ import annotations

from enum import Enum
from typing import Literal

AttentionBackendKind = Literal["eager", "flash"]
ATTENTION_BACKEND_KINDS: tuple[AttentionBackendKind, ...] = ("eager", "flash")


def parse_attention_backend_kind(value: str) -> AttentionBackendKind:
    """将字符串解析为合法的 AttentionBackendKind。"""
    if value == "eager":
        return "eager"
    if value == "flash":
        return "flash"
    raise ValueError(
        f"未知 attention backend: {value}，可选: {list(ATTENTION_BACKEND_KINDS)}"
    )


class CudaGraphMode(str, Enum):
    """CUDA Graph 模式（兼具引擎配置与单步实际执行 / 录制路径两种语义）。

    - NONE：关闭图捕获（单步走紧凑 eager）；
    - FULL_DECODE：纯单 Token 步按 cudagraph batch size 补齐整图重放；
    - PIECEWISE：按 cudagraph token size 分段录制 L+1 段非 Attention 图，层间紧凑
      Attention；
    - FULL_AND_PIECEWISE：仅作引擎配置——纯单 Token 步优先走 FULL_DECODE，其余步走
      PIECEWISE。
    """

    NONE = "none"
    FULL_DECODE = "full-decode"
    PIECEWISE = "piecewise"
    FULL_AND_PIECEWISE = "full-and-piecewise"

    @property
    def has_full(self) -> bool:
        """该模式是否启用 Full Decode 整步 CUDA Graph。"""
        return self in (CudaGraphMode.FULL_DECODE, CudaGraphMode.FULL_AND_PIECEWISE)

    @property
    def has_piecewise(self) -> bool:
        """该模式是否启用 Piecewise 分段 CUDA Graph。"""
        return self in (CudaGraphMode.PIECEWISE, CudaGraphMode.FULL_AND_PIECEWISE)

    @classmethod
    def from_str(cls, value: str | CudaGraphMode | None) -> CudaGraphMode:
        """将字符串或 None 解析为合法的 CudaGraphMode（None 视为 NONE）。"""
        if value is None:
            return cls.NONE
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as err:
            raise ValueError(
                f"未知 cudagraph mode: {value}，可选: {[m.value for m in cls]}"
            ) from err

    def __str__(self) -> str:
        return self.value


__all__ = [
    "ATTENTION_BACKEND_KINDS",
    "AttentionBackendKind",
    "CudaGraphMode",
    "parse_attention_backend_kind",
]
