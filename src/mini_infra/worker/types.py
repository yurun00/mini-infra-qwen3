"""供迭代调度（ScheduleBackend）按步驱动的 data plane 共享输出契约。"""

from typing import NamedTuple

import torch

from mini_infra.model import PastKeyValue


class PrefillOutput(NamedTuple):
    """Prefill 单步产出：各请求首个 Token ID 列表、逐层 present_key_values、模型耗时（ms）与可选末位 Logits。

    present_key_values: 逐层 (key, value) 均为 [B, H_kv, L, D], model_dtype, contiguous
    last_logits:        [B, vocab_size], float32, cpu, contiguous（should_capture_logits=False 时为 None）
    """

    next_tokens: list[int]
    present_key_values: tuple[PastKeyValue, ...]
    model_ms: float
    last_logits: torch.Tensor | None = None


__all__ = [
    "PrefillOutput",
]
