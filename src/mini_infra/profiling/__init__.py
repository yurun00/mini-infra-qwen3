"""性能剖析域：声明式配置、统一 Profiler 生命周期抽象、Module Scope 钩子、算子分析与显存快
照。"""

from mini_infra.profiling.analyzer import (
    KERNEL_CATEGORIES,
    kernel_category,
    merge_op_latency_breakdowns,
    parse_launch_profile,
    parse_op_latency_breakdown,
)
from mini_infra.profiling.config import (
    PROFILER_BACKENDS,
    ProfilerBackend,
    ProfilerConfig,
)
from mini_infra.profiling.hooks import (
    MODULE_SCOPES,
    install_scope_hooks,
)
from mini_infra.profiling.profiler import (
    NULL_PROFILER,
    BaseProfiler,
    CudaProfiler,
    NullProfiler,
    TorchProfiler,
    create_profiler,
    profile_scope,
)
from mini_infra.profiling.snapshot import MemorySnapshotTracker
from mini_infra.profiling.types import (
    CpuEvent,
    CudaRuntimeEvent,
    KernelInfo,
    LaunchProfile,
    OpLatencyBreakdown,
)

__all__ = [
    "KERNEL_CATEGORIES",
    "MODULE_SCOPES",
    "NULL_PROFILER",
    "PROFILER_BACKENDS",
    "BaseProfiler",
    "CpuEvent",
    "CudaProfiler",
    "CudaRuntimeEvent",
    "KernelInfo",
    "LaunchProfile",
    "MemorySnapshotTracker",
    "NullProfiler",
    "OpLatencyBreakdown",
    "ProfilerBackend",
    "ProfilerConfig",
    "TorchProfiler",
    "create_profiler",
    "install_scope_hooks",
    "kernel_category",
    "merge_op_latency_breakdowns",
    "parse_launch_profile",
    "parse_op_latency_breakdown",
    "profile_scope",
]
