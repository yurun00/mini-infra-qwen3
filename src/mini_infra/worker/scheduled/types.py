"""供迭代调度（ScheduleBackend）按步驱动的 data plane 共享输出契约。"""

from typing import NamedTuple

import torch

from mini_infra.worker.kv_cache import KVCache


class PrefillOutput(NamedTuple):
    """Prefill 单步产出：各请求首个 Token ID 列表、Prefill Cache 容器、模型耗时（ms）与可选末位 Logits。

    last_logits: [B, vocab_size], float32, cpu, contiguous（should_capture_logits=False 时为 None）
    """

    next_tokens: list[int]
    prefill_cache: KVCache
    model_ms: float
    last_logits: torch.Tensor | None = None


__all__ = [
    "PrefillOutput",
]
