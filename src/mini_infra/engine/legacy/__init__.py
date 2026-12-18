"""② engine 层历史对照子包（协调层）：承载 Lockstep 齐步主循环、Dense batch slot 调度循环
与串行归约结果。"""

from mini_infra.engine.legacy.dense_scheduler_loop import run_dense_scheduler
from mini_infra.engine.legacy.lockstep_loop import LockstepState, run_lockstep
from mini_infra.engine.legacy.results import (
    LockstepMetrics,
    LockstepResult,
    MergeFunc,
    SerialMergeOptions,
    compute_lockstep_metrics,
    merge_serial_generation_results,
)

__all__ = [
    "LockstepMetrics",
    "LockstepResult",
    "LockstepState",
    "MergeFunc",
    "SerialMergeOptions",
    "compute_lockstep_metrics",
    "merge_serial_generation_results",
    "run_dense_scheduler",
    "run_lockstep",
]
