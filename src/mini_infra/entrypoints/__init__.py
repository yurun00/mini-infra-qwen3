"""用户级推理入口域（Entrypoints）：提供离线文本生成与统一高层 API。"""

from mini_infra.entrypoints.offline import generate
from mini_infra.entrypoints.types import (
    GenerationOptions,
    LogitsCaptureMode,
    PromptInput,
)

__all__ = [
    "GenerationOptions",
    "LogitsCaptureMode",
    "PromptInput",
    "generate",
]
