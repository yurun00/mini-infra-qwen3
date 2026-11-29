"""迭代调度（scheduler / ScheduleBackend）专职 data plane 子包。

承载按步无状态执行（Prefill / Decode 分离）的两套物理路径，与自治齐步的 lockstep_runner 对照：
- Dense batch slot 路径：SlotRunner + DenseSlotCache（由 DenseScheduleBackend 按步驱动）
- Paged block table 路径：PagedRunner + PagedBlockCache（由 PagedScheduleBackend 按步驱动）

本子包严格归属 ④ worker 层（纯 GPU data plane）：只认物理索引与裸张量，不感知 RequestState 或排队策略。
"""

from mini_infra.worker.scheduled.dense_slot_cache import DenseSlotCache
from mini_infra.worker.scheduled.paged_block_cache import PagedBlockCache
from mini_infra.worker.scheduled.paged_runner import PagedDecodeOutput, PagedRunner
from mini_infra.worker.scheduled.slot_runner import SlotDecodeOutput, SlotRunner
from mini_infra.worker.scheduled.types import PrefillOutput

__all__ = [
    "DenseSlotCache",
    "PagedBlockCache",
    "PagedDecodeOutput",
    "PagedRunner",
    "PrefillOutput",
    "SlotDecodeOutput",
    "SlotRunner",
]
