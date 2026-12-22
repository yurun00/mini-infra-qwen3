"""用户级推理入口专用数据结构（GenerationOptions 与 PromptInput）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mini_infra.core.types import LogitsCaptureMode
from mini_infra.inputs import PromptInput
from mini_infra.profiling import ProfilerConfig

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class GenerationOptions:
    """文本生成可选控制项容器。"""

    eos_token_id: int | None = None
    stop_on_eos: bool = True
    pad_token_id: int = 0
    logits_capture: LogitsCaptureMode = "none"
    profiler_config: ProfilerConfig | None = None
    tokenizer: Any | None = None
    draft_model: torch.nn.Module | None = None


__all__ = [
    "GenerationOptions",
    "LogitsCaptureMode",
    "PromptInput",
]
