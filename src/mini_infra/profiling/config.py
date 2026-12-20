"""性能剖析声明式配置（ProfilerConfig）。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ProfilerBackend = Literal["torch", "cuda"]
PROFILER_BACKENDS: tuple[ProfilerBackend, ...] = ("torch", "cuda")


@dataclass(frozen=True)
class ProfilerConfig:
    """统一的 Profiler 采集配置（声明式，支持 PyTorch Kineto 与 CUDA/NVTX 后端）。

    trace_dir:                   可选 Trace 导出目录（仅 backend="torch"；None 时仅内存
                                 剖析、不落盘 *.pt.trace.json）
    delay_steps:                 步级模式下跳过的前置步数（默认 0，立即启动）
    max_steps:                   步级模式下最多采集步数（None 表示不限，直到 stop()）
    record_shapes:               是否记录每个算子的输入张量形状（backend="torch"）
    profile_memory:              是否记录 GPU 显存分配与释放轨迹（backend="torch"）
    with_stack:                  是否记录 Python 调用栈回溯（backend="torch"）
    should_install_scope_hooks:  是否挂 module 级 record_function 钩子（backend="torch"；
                                 统计 Host launch 时建议置 False）
    report_top_kernels:          汇总展示截断条数（非 Kineto 采集参数，仅控制
                                 OpLatencyBreakdown.top_kernels 长度；None 表示保留全部）
    backend:                     剖析后端："torch"（PyTorch Kineto）或 "cuda"（Nsight
                                 Systems 的 cudaProfilerStart/Stop + NVTX range）
    should_toggle_cuda_profiler: backend="cuda" 时是否在进入/退出 ACTIVE 态时调用
                                 cudaProfilerStart/Stop（默认 True；置 False 时仅发射 NVTX
                                 range，不干预外部 Profiler 启停，如 MINI_INFRA_NVTX=1）

    TODO(tensor-parallel): 后续引入 rank_idx，使多卡 TP 下各 rank 的 Trace 落盘目录与文件
    名自动隔离。
    """

    trace_dir: str | Path | None = None
    delay_steps: int = 0
    max_steps: int | None = None
    record_shapes: bool = False
    profile_memory: bool = False
    with_stack: bool = False
    should_install_scope_hooks: bool = True
    report_top_kernels: int | None = 10
    backend: ProfilerBackend = "torch"
    should_toggle_cuda_profiler: bool = True

    def __post_init__(self) -> None:
        if self.backend not in PROFILER_BACKENDS:
            raise ValueError(
                f"未知 profiler backend: {self.backend}，可选: {list(PROFILER_BACKENDS)}"
            )
        if self.delay_steps < 0:
            raise ValueError(f"delay_steps 不能为负数，实际为 {self.delay_steps}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps 必须大于 0，实际为 {self.max_steps}")
        if self.report_top_kernels is not None and self.report_top_kernels < 1:
            raise ValueError(
                f"report_top_kernels 必须大于 0，实际为 {self.report_top_kernels}"
            )

    @classmethod
    def for_trace(
        cls,
        trace_dir: str | Path = "./log",
        *,
        delay_steps: int = 0,
        max_steps: int | None = None,
        record_shapes: bool = True,
        profile_memory: bool = True,
        with_stack: bool = True,
        should_install_scope_hooks: bool = True,
        report_top_kernels: int | None = 10,
    ) -> "ProfilerConfig":
        """面向 Perfetto / TensorBoard Trace 导出的快捷构造（默认开启形状、显存与调用栈采
        集）。"""
        return cls(
            trace_dir=trace_dir,
            delay_steps=delay_steps,
            max_steps=max_steps,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            should_install_scope_hooks=should_install_scope_hooks,
            report_top_kernels=report_top_kernels,
            backend="torch",
        )

    @classmethod
    def for_cuda(
        cls,
        *,
        delay_steps: int = 0,
        max_steps: int | None = None,
        should_toggle_cuda_profiler: bool = True,
    ) -> "ProfilerConfig":
        """面向 Nsight Systems（cudaProfilerStart/Stop + NVTX range）的快捷构造。"""
        return cls(
            delay_steps=delay_steps,
            max_steps=max_steps,
            backend="cuda",
            should_toggle_cuda_profiler=should_toggle_cuda_profiler,
        )


__all__ = [
    "PROFILER_BACKENDS",
    "ProfilerBackend",
    "ProfilerConfig",
]
