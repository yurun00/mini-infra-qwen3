"""性能剖析领域数据类型定义。"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TensorBoardOptions:
    """TensorBoard 性能分析日志导出配置选项。

    参数:
        log_dir: 日志输出目录（如 "./log/profiler_trace"，默认 "./log"）
        record_shapes: 是否记录每个算子的输入 Tensor Shape（默认 True）
        profile_memory: 是否记录 GPU 显存分配与释放轨迹曲线（默认 True）
        with_stack: 是否记录 Python 代码调用栈回溯（默认 True）
    """

    log_dir: str | Path = "./log"
    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = True


@dataclass(frozen=True)
class KernelInfo:
    name: str
    category: str
    cuda_ms: float
    share: float
    calls: int


@dataclass(frozen=True)
class OpLatencyBreakdown:
    total_ms: float
    top_kernels: list[KernelInfo]
    time_share_by_kernel_category: dict[str, float]
    time_share_by_module: dict[str, float]
    all_kernels: list[KernelInfo] = field(default_factory=list)


@dataclass(frozen=True)
class CudaRuntimeEvent:
    """Host 侧 CUDA Runtime / Driver 提交与拷贝事件统计（如 cudaLaunchKernel / cuLaunchKernel / cudaGraphLaunch / cudaMemcpyAsync）。"""

    name: str
    calls: int
    self_cpu_ms: float
    self_device_ms: float = 0.0

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "name": self.name,
            "calls": self.calls,
            "self_cpu_ms": self.self_cpu_ms,
            "self_device_ms": self.self_device_ms,
        }


@dataclass(frozen=True)
class CpuEvent:
    """Host 侧 CPU 事件统计（按 self_cpu_ms 降序排列的 Top 事件）。"""

    name: str
    calls: int
    self_cpu_ms: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "name": self.name,
            "calls": self.calls,
            "self_cpu_ms": self.self_cpu_ms,
        }


@dataclass(frozen=True)
class LaunchProfile:
    """单步或局部区间的 Host CUDA Runtime 提交事件剖析汇总。

    cuda_runtime_events:           Host 侧 CUDA Runtime / Driver 提交与拷贝事件（launch / graph / memcpy）
    top_cpu_events:                排除 mi_scope:: 后的 Top CPU 耗时事件
    raw_cuda_activity_event_count: Profiler 底层记录到的 CUDA Device Activity 事件总数
    kernel_launch_calls:           Host 侧普通 Kernel 提交次数（cudaLaunchKernel* / cuLaunchKernel* 等，不含 Graph 重放）
    graph_launch_calls:            Host 侧 CUDA Graph 重放提交次数（cudaGraphLaunch / cuGraphLaunch）
    memcpy_calls:                  Host 侧 CUDA 内存拷贝提交次数（cudaMemcpy* / cuMemcpy*）
    """

    cuda_runtime_events: tuple[CudaRuntimeEvent, ...]
    top_cpu_events: tuple[CpuEvent, ...]
    raw_cuda_activity_event_count: int
    kernel_launch_calls: int
    graph_launch_calls: int
    memcpy_calls: int

    def to_dict(self) -> dict[str, object]:
        return {
            "kernel_launch_calls": self.kernel_launch_calls,
            "graph_launch_calls": self.graph_launch_calls,
            "memcpy_calls": self.memcpy_calls,
            "raw_cuda_activity_event_count": self.raw_cuda_activity_event_count,
            "cuda_runtime_events": [e.to_dict() for e in self.cuda_runtime_events],
            "top_cpu_events": [e.to_dict() for e in self.top_cpu_events],
        }
