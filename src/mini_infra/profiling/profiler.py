"""统一 Profiler 生命周期抽象与 PyTorch Profiler 后端（参考 vLLM WorkerProfiler 设计）。

用法示例
========

1. 基础算子与模块耗时归因（上下文模式，不写磁盘）：

    from mini_infra.profiling import profile_scope

    with profile_scope(model, device=device) as profiler:
        output = model(...)

    # 退出 with 块（Profiler 完成事件汇总）后再解析指标
    breakdown = profiler.get_latency_breakdown(top=10)

2. 导出 Perfetto / TensorBoard Trace（*.pt.trace.json）：

    from mini_infra.profiling import ProfilerConfig, profile_scope

    cfg = ProfilerConfig.for_trace("./tmp/tb_trace")
    with profile_scope(model, device=device, config=cfg) as profiler:
        output = model(...)

3. 步级延迟/窗口采样（跳过前 delay_steps 步，仅采集 max_steps 步）：

    from mini_infra.profiling import ProfilerConfig, create_profiler

    profiler = create_profiler(
        ProfilerConfig(delay_steps=2, max_steps=3), device=device, model=model
    )
    try:
        for _ in range(10):
            profiler.step()
            run_one_step()
    finally:
        profiler.stop()
    breakdown = profiler.get_latency_breakdown()

4. Host 侧 CUDA Runtime Launch 提交事件统计（关闭 Scope Hooks，避免扰动 CPU 排行）：

    from mini_infra.profiling import profile_scope

    with profile_scope(device=device) as profiler:
        runner.execute_model(...)
        synchronize(device)
    launch = profiler.get_launch_profile(top_cpu=20)
"""

import abc
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle

from mini_infra.profiling.analyzer import (
    parse_launch_profile,
    parse_op_latency_breakdown,
)
from mini_infra.profiling.config import ProfilerConfig
from mini_infra.profiling.hooks import install_scope_hooks
from mini_infra.profiling.types import LaunchProfile, OpLatencyBreakdown


class BaseProfiler(abc.ABC):
    """Profiler 后端抽象基类：统一管理 start / stop / step 生命周期与延迟窗口状态机。

    两种驱动模式：
    - 区间模式：`with profiler:` 进入即 start()，退出即 stop()；
    - 步级窗口模式：每步执行前调用 `profiler.step()`，循环结束在 `finally:` 中调用 `profiler.stop()`，
      按 `delay_steps` 延迟启动并在累计 `max_steps` 步后自动停止。
    """

    def __init__(self, *, delay_steps: int = 0, max_steps: int | None = None) -> None:
        self._delay_steps = delay_steps
        self._max_steps = max_steps
        self._is_active = False
        self._is_finished = False
        self._seen_steps = 0
        self._profiled_steps = 0

    @property
    def is_active(self) -> bool:
        """当前是否正处于 Profiler 采集窗口内。"""
        return self._is_active

    def start(self) -> None:
        """幂等启动采集。"""
        if self._is_active:
            return
        self._start()
        self._is_active = True
        self._is_finished = False
        self._profiled_steps = 0

    def stop(self) -> None:
        """幂等停止采集（无论内部是否异常，均保证状态置为非活跃）。"""
        if not self._is_active:
            return
        try:
            self._stop()
        finally:
            self._is_active = False
            self._is_finished = True

    def step(self) -> None:
        """步级状态机推进（在每步执行前调用）：按 delay_steps 延迟启动，按 max_steps 自动停止。"""
        if self._is_finished:
            return
        if self._is_active:
            self._profiled_steps += 1
            self._seen_steps += 1
            if self._max_steps is not None and self._profiled_steps >= self._max_steps:
                self.stop()
            return
        if self._seen_steps >= self._delay_steps:
            self.start()
        self._seen_steps += 1

    @abc.abstractmethod
    def _start(self) -> None:
        """子类实现具体后端的启动原语。"""

    @abc.abstractmethod
    def _stop(self) -> None:
        """子类实现具体后端的停止与清理原语。"""

    def get_latency_breakdown(self, top: int | None = None) -> OpLatencyBreakdown | None:
        """解析算子分类与模块耗时归因（未采集或后端不支持时返回 None；top 为 None 时遵循配置 report_top_kernels）。"""
        return None

    def get_launch_profile(self, top_cpu: int = 20) -> LaunchProfile | None:
        """解析 Host 侧 CUDA Runtime 提交事件与 Top CPU 事件（未采集或后端不支持时返回 None）。"""
        return None

    def __enter__(self) -> "BaseProfiler":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.stop()


class NullProfiler(BaseProfiler):
    """空对象 Profiler：全部操作为无状态 no-op，用于未开启剖析时的零开销占位。"""

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def step(self) -> None:
        pass

    def _start(self) -> None:
        pass

    def _stop(self) -> None:
        pass


# 无状态单例：未配置 ProfilerConfig 时由 create_profiler 返回。
NULL_PROFILER = NullProfiler()


class TorchProfiler(BaseProfiler):
    """PyTorch Kineto Profiler 后端实现，支持可选 module scope hooks 与 Trace 落盘。"""

    def __init__(
        self,
        config: ProfilerConfig,
        *,
        device: torch.device | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(delay_steps=config.delay_steps, max_steps=config.max_steps)
        self.config = config
        self.device = device
        self._model = model
        self._handles: list[RemovableHandle] = []
        # _active_prof 仅持有采集中的 profiler（已 __enter__ 未 __exit__）；stop() 成功结算后才转存为 prof 供外部读取，
        # 避免采集未结束时误读未汇总的事件表，并保证异常退出时不会暴露半成品。
        self._active_prof: Any = None
        self.prof: Any = None

    def _start(self) -> None:
        from torch.profiler import (
            ProfilerActivity,
            profile,
            tensorboard_trace_handler,
        )

        is_cuda = (self.device is not None and self.device.type == "cuda") or (
            self.device is None and torch.cuda.is_available()
        )
        activities = [ProfilerActivity.CPU]
        if is_cuda:
            activities.append(ProfilerActivity.CUDA)

        on_trace_ready = None
        if self.config.trace_dir is not None:
            trace_dir = Path(self.config.trace_dir)
            trace_dir.mkdir(parents=True, exist_ok=True)
            on_trace_ready = tensorboard_trace_handler(str(trace_dir))

        handles = (
            install_scope_hooks(self._model)
            if self._model is not None and self.config.should_install_scope_hooks
            else []
        )
        prof = profile(
            activities=activities,
            on_trace_ready=on_trace_ready,
            record_shapes=self.config.record_shapes,
            profile_memory=self.config.profile_memory,
            with_stack=self.config.with_stack,
        )
        try:
            prof.__enter__()
        except BaseException:
            for handle in handles:
                handle.remove()
            raise
        self._handles = handles
        self._active_prof = prof

    def _stop(self) -> None:
        handles = self._handles
        prof = self._active_prof
        self._handles = []
        self._active_prof = None
        try:
            if prof is not None:
                prof.__exit__(None, None, None)
                self.prof = prof
        finally:
            for handle in handles:
                handle.remove()

    def get_latency_breakdown(self, top: int | None = None) -> OpLatencyBreakdown | None:
        if self.prof is None:
            return None
        resolved_top = self.config.report_top_kernels if top is None else top
        return parse_op_latency_breakdown(self.prof, top=resolved_top)

    def get_launch_profile(self, top_cpu: int = 20) -> LaunchProfile | None:
        if self.prof is None:
            return None
        return parse_launch_profile(self.prof, top_cpu=top_cpu)


def create_profiler(
    config: ProfilerConfig | None,
    *,
    device: torch.device | None = None,
    model: torch.nn.Module | None = None,
) -> BaseProfiler:
    """按 ProfilerConfig 构造对应 Profiler 实例；config 为 None 时返回无状态单例 NULL_PROFILER。"""
    if config is None:
        return NULL_PROFILER
    return TorchProfiler(config, device=device, model=model)


@contextmanager
def profile_scope(
    model: torch.nn.Module | None = None,
    device: torch.device | None = None,
    config: ProfilerConfig | None = None,
) -> Generator[TorchProfiler, None, None]:
    """区间上下文语法糖：基于 TorchProfiler 在进入时 start()、退出时 stop() 并暴露解析方法。

    参数:
        model:  可选，需要挂载 module scope hooks 的模型；传 None 时不挂钩子
        device: 计算设备
        config: 可选 ProfilerConfig；为 None 时使用默认内存剖析配置
    """
    profiler = TorchProfiler(config or ProfilerConfig(), device=device, model=model)
    with profiler:
        yield profiler


__all__ = [
    "BaseProfiler",
    "NULL_PROFILER",
    "NullProfiler",
    "TorchProfiler",
    "create_profiler",
    "profile_scope",
]
