"""性能剖析声明式配置（ProfilerConfig）。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProfilerConfig:
    """统一的 PyTorch Profiler 采集配置（声明式，与引擎与脚本解耦）。

    trace_dir:                  可选 Trace 导出目录（为 None 时仅内存剖析、不落盘
                                *.pt.trace.json）
    delay_steps:                步级模式下跳过的前置步数（默认 0，立即启动）
    max_steps:                  步级模式下最多采集的步数（None 表示不限，直到显式 stop()）
    record_shapes:              是否记录每个算子的输入张量形状
    profile_memory:             是否记录 GPU 显存分配与释放轨迹
    with_stack:                 是否记录 Python 调用栈回溯
    should_install_scope_hooks: 是否挂载 module 级 record_function 钩子（统计 Host launch
    时建议置 False）
    report_top_kernels:         汇总展示截断条数（非 Kineto 采集参数，仅控制
                                OpLatencyBreakdown.top_kernels 长度；None 表示保留全部）

    TODO(nsys-profiler): 后续扩展 backend ("torch" | "cuda")，支持对接 Nsight Systems
    （cudaProfilerStart/Stop + NVTX）。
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

    def __post_init__(self) -> None:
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
        )


__all__ = ["ProfilerConfig"]
