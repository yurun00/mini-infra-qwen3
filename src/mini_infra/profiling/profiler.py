"""统一 Profiler 生命周期抽象、PyTorch Kineto 后端与 CUDA/NVTX 后端。

用法示例
========

1. 基础算子与模块耗时归因（上下文模式，不写磁盘）：

    from mini_infra.profiling import profile_scope

    with profile_scope(model, device=device) as profiler:
        output = model(...)

    # 退出 with 块（Profiler 完成事件汇总）后再解析指标
    breakdown = profiler.get_latency_breakdown(top=10)

2. 步级延迟/窗口采样（跳过前 delay_steps 步，仅采集 max_steps 步）：

    # 推荐：直接传给 EngineCore / run_scheduler / generate，由引擎主循环内部驱动
    from mini_infra.profiling import ProfilerConfig

    cfg = ProfilerConfig(delay_steps=2, max_steps=3)

    # 或在自定义循环中显式武装（with profiler 负责 start/stop，每步结束后调 step()）：
    from mini_infra.profiling import create_profiler

    profiler = create_profiler(cfg, device=device, model=model)
    with profiler:
        for _ in range(10):
            run_one_step()
            profiler.step()
    breakdown = profiler.get_latency_breakdown()

3. Host 侧 CUDA Runtime Launch 提交事件统计（关闭 Scope Hooks，避免扰动 CPU 排行）：

    from mini_infra.profiling import profile_scope

    with profile_scope(device=device) as profiler:
        runner.execute_model(...)
        synchronize(device)
    launch = profiler.get_launch_profile(top_cpu=20)

4. 导出 Perfetto / TensorBoard Trace（*.pt.trace.json）：

    from mini_infra.profiling import ProfilerConfig, profile_scope

    cfg = ProfilerConfig.for_trace("./tmp/tb_trace")
    with profile_scope(model, device=device, config=cfg) as profiler:
        output = model(...)

5. Nsight Systems（cudaProfilerStart/Stop + 步级 NVTX range）：

    # 方式 A：显式控制 cudaProfilerApi 窗口（配合 nsys --capture-range=cudaProfilerApi）
    cfg = ProfilerConfig.for_cuda(delay_steps=0, max_steps=None)

    # 方式 B：环境变量零侵入开启步级 NVTX（不触发 cudaProfilerStart/Stop）：
    #   MINI_INFRA_NVTX=1 nsys profile --trace=cuda,nvtx,osrt mini-infra bench ...
"""

import abc
import os
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle
from typing_extensions import override

from mini_infra.profiling.analyzer import (
    parse_launch_profile,
    parse_op_latency_breakdown,
)
from mini_infra.profiling.config import ProfilerConfig
from mini_infra.profiling.hooks import install_scope_hooks
from mini_infra.profiling.types import LaunchProfile, OpLatencyBreakdown

_NVTX_ENV_VAR = "MINI_INFRA_NVTX"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_NULL_CONTEXT: AbstractContextManager[None] = nullcontext()


def _is_nvtx_env_enabled() -> bool:
    """判断环境变量 MINI_INFRA_NVTX 是否激活零侵入 NVTX 打点。"""
    return os.environ.get(_NVTX_ENV_VAR, "").strip().lower() in _TRUTHY_ENV_VALUES


@contextmanager
def _nvtx_range(name: str) -> Generator[None, None, None]:
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


class _ProfilerState(Enum):
    """BaseProfiler 内部三态生命周期状态。"""

    IDLE = "idle"
    WAITING = "waiting"
    ACTIVE = "active"


class BaseProfiler(abc.ABC):
    """Profiler 后端抽象基类：定义三态显式生命周期状态机。

    三态流转（IDLE -> WAITING -> ACTIVE -> IDLE）：
    - IDLE（空闲）：初始态与 stop() 后状态，is_active=False，step() 为 no-op；
    - WAITING（等待延迟）：显式 start() 且 delay_steps > 0 时进入，is_active=False；
      每步结束后调用 step() 倒数 delay_steps，归零时触发后端 _start() 进入 ACTIVE；
    - ACTIVE（采集中）：delay_steps == 0 时 start() 立即进入，或 WAITING 倒数归零进入，
      is_active=True；
      每步结束后调用 step() 倒数 max_steps，归零时自动 stop() 回到 IDLE。

    上下文协议 `with profiler:` 等价于显式 `start()` + 退出时兜底 `stop()`：
    - 区间模式（delay_steps=0, max_steps=None）：`with profiler:` 内直接执行，无需调
      step()；
    - 步级窗口模式：`with profiler:` 包裹循环，每步执行完毕后调用 `profiler.step()`（与
      PyTorch 惯例一致）。
    """

    def __init__(self, *, delay_steps: int = 0, max_steps: int | None = None) -> None:
        self._delay_steps = delay_steps
        self._max_steps = max_steps
        self._state = _ProfilerState.IDLE
        self._delay_remaining = 0
        self._active_steps_remaining: int | None = None

    @property
    def is_active(self) -> bool:
        """当前是否正处于 Profiler 实际采集窗口内（ACTIVE 态）。"""
        return self._state is _ProfilerState.ACTIVE

    def _activate(self) -> None:
        """触发后端 _start() 并切换至 ACTIVE；失败时回退至 IDLE。"""
        try:
            self._start()
        except BaseException:
            self._state = _ProfilerState.IDLE
            raise
        self._state = _ProfilerState.ACTIVE

    def start(self) -> None:
        """显式启动状态机（幂等）：delay_steps == 0 立即进入 ACTIVE，否则进入 WAITING 等待
        step() 倒数。"""
        if self._state is not _ProfilerState.IDLE:
            return
        self._delay_remaining = self._delay_steps
        self._active_steps_remaining = self._max_steps
        if self._delay_remaining == 0:
            self._activate()
        else:
            self._state = _ProfilerState.WAITING

    def stop(self) -> None:
        """幂等停止并重置回 IDLE 态（无论处于 WAITING 或 ACTIVE，均安全清理）。"""
        if self._state is _ProfilerState.IDLE:
            return
        try:
            if self._state is _ProfilerState.ACTIVE:
                self._stop()
        finally:
            self._state = _ProfilerState.IDLE
            self._delay_remaining = 0
            self._active_steps_remaining = None

    def step(self) -> None:
        """在每步执行完毕后调用：推进 WAITING 延迟倒数或 ACTIVE 步数上限（IDLE 态下为
        no-op）。"""
        if self._state is _ProfilerState.IDLE:
            return
        if self._state is _ProfilerState.WAITING:
            self._delay_remaining -= 1
            if self._delay_remaining <= 0:
                self._activate()
            return
        if self._active_steps_remaining is not None:
            self._active_steps_remaining -= 1
            if self._active_steps_remaining <= 0:
                self.stop()

    @abc.abstractmethod
    def _start(self) -> None:
        """子类实现具体后端的启动原语。"""

    @abc.abstractmethod
    def _stop(self) -> None:
        """子类实现具体后端的停止与清理原语。"""

    def range(self, name: str) -> AbstractContextManager[None]:
        """在活跃采集窗口内标注轻量语义区间（如步级 phase:prefill / phase:mixed /
        phase:decode）；默认返回零分配空上下文。"""
        return _NULL_CONTEXT

    def get_latency_breakdown(self, top: int | None = None) -> OpLatencyBreakdown | None:
        """解析算子分类与模块耗时归因（未采集或后端不支持时返回 None；top 为 None 时遵循配
        置 report_top_kernels）。"""
        return None

    def get_launch_profile(self, top_cpu: int = 20) -> LaunchProfile | None:
        """解析 Host 侧 CUDA Runtime 提交事件与 Top CPU 事件（未采集或后端不支持时返回
        None）。"""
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

    @override
    def start(self) -> None:
        pass

    @override
    def stop(self) -> None:
        pass

    @override
    def step(self) -> None:
        pass

    @override
    def _start(self) -> None:
        pass

    @override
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
        if config.backend != "torch":
            raise ValueError(
                f"TorchProfiler 仅支持 backend='torch'，实际为 {config.backend!r}"
            )
        super().__init__(delay_steps=config.delay_steps, max_steps=config.max_steps)
        self.config = config
        self.device = device
        self._model = model
        self._handles: list[RemovableHandle] = []
        # _active_prof 仅持有采集中的 profiler（已 __enter__ 未 __exit__）；stop() 成功结
        # 算后才转存为 prof 供外部读取，
        # 避免采集未结束时误读未汇总的事件表，并保证异常退出时不会暴露半成品。
        self._active_prof: Any = None
        self.prof: Any = None

    @override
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
            # TODO(tensor-parallel): 引入 rank_idx 后按 rank_{rank_idx} 隔离子目录或文件前
            # 缀，避免多卡覆盖。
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

    @override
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

    @override
    def get_latency_breakdown(self, top: int | None = None) -> OpLatencyBreakdown | None:
        if self.prof is None:
            return None
        resolved_top = self.config.report_top_kernels if top is None else top
        return parse_op_latency_breakdown(self.prof, top=resolved_top)

    @override
    def get_launch_profile(self, top_cpu: int = 20) -> LaunchProfile | None:
        if self.prof is None:
            return None
        return parse_launch_profile(self.prof, top_cpu=top_cpu)


class CudaProfiler(BaseProfiler):
    """面向 Nsight Systems 的零 Host 扰动 CUDA Profiler 后端（cudaProfilerStart/Stop +
    NVTX range）。

    - 复用 BaseProfiler 三态窗口状态机（delay_steps / max_steps）；
    - config.should_toggle_cuda_profiler=True 时在进入/退出 ACTIVE 态同步设备并调用
      cudaProfilerStart/Stop（配合 `nsys profile --capture-range=cudaProfilerApi`）；
    - config.should_toggle_cuda_profiler=False（如 MINI_INFRA_NVTX=1 零侵入激活）时仅发射
      NVTX range，不干预外部 Profiler 启停；
    - 非 CUDA 目标设备下所有底层 CUDA / NVTX 调用均为安全 no-op。
    """

    def __init__(
        self,
        config: ProfilerConfig,
        *,
        device: torch.device | None = None,
    ) -> None:
        if config.backend != "cuda":
            raise ValueError(
                f"CudaProfiler 仅支持 backend='cuda'，实际为 {config.backend!r}"
            )
        super().__init__(delay_steps=config.delay_steps, max_steps=config.max_steps)
        self.config = config
        self.device = device
        self._is_cuda = (
            device.type == "cuda" if device is not None else torch.cuda.is_available()
        )

    def _synchronize_cuda(self) -> None:
        if self.device is not None:
            torch.cuda.synchronize(self.device)
        else:
            torch.cuda.synchronize()

    @override
    def _start(self) -> None:
        if self._is_cuda and self.config.should_toggle_cuda_profiler:
            self._synchronize_cuda()
            torch.cuda.cudart().cudaProfilerStart()

    @override
    def _stop(self) -> None:
        if self._is_cuda and self.config.should_toggle_cuda_profiler:
            self._synchronize_cuda()
            torch.cuda.cudart().cudaProfilerStop()

    @override
    def range(self, name: str) -> AbstractContextManager[None]:
        if not self.is_active or not self._is_cuda:
            return _NULL_CONTEXT
        return _nvtx_range(name)


def create_profiler(
    config: ProfilerConfig | None,
    *,
    device: torch.device | None = None,
    model: torch.nn.Module | None = None,
) -> BaseProfiler:
    """按 ProfilerConfig 构造对应 Profiler 实例。

    - config 为 None 且未设置 MINI_INFRA_NVTX=1：返回无状态单例 NULL_PROFILER；
    - config 为 None 且设置了 MINI_INFRA_NVTX=1：返回仅发射 NVTX range 的 CudaProfiler
      （should_toggle_cuda_profiler=False）；
    - config.backend == "cuda"：返回 CudaProfiler；
    - config.backend == "torch"：返回 TorchProfiler。
    """
    if config is None:
        if _is_nvtx_env_enabled():
            return CudaProfiler(
                ProfilerConfig.for_cuda(should_toggle_cuda_profiler=False),
                device=device,
            )
        return NULL_PROFILER
    if config.backend == "cuda":
        return CudaProfiler(config, device=device)
    return TorchProfiler(config, device=device, model=model)


@contextmanager
def profile_scope(
    model: torch.nn.Module | None = None,
    device: torch.device | None = None,
    config: ProfilerConfig | None = None,
) -> Generator[TorchProfiler, None, None]:
    """区间上下文语法糖：基于 TorchProfiler 在进入时 start()、退出时 stop() 并暴露解析方
    法。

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
    "CudaProfiler",
    "NULL_PROFILER",
    "NullProfiler",
    "TorchProfiler",
    "create_profiler",
    "profile_scope",
]
