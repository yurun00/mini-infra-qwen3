"""通用硬件设备同步、单步计时与显存统计工具。"""

import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import TracebackType
from typing import NamedTuple

import torch

__all__ = [
    "PendingStepLatencies",
    "StagedStepTimer",
    "StepTimer",
    "StepTimings",
    "allocated_memory_mb",
    "peak_memory_mb",
    "reset_peak_memory",
    "resolve_device",
    "synchronize",
]


def resolve_device(device: torch.device | str) -> torch.device:
    """规范化设备标识：CUDA 可用时将无索引的 cuda 解析为具体设备索引（如 cuda:0），
    确保与张量 .device 等值可比。"""
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def synchronize(device: torch.device) -> None:
    """CUDA 设备上等待所有已提交 kernel 完成；其他设备为空操作。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class StepTimer:
    """单步即时计时器：用于独立测量调度主循环各步（Prefill / Decode）的模型前向耗时。

    with 块退出后立即结算两个正交指标：
    - elapsed_ms:     设备执行耗时（CUDA 下为 start_event -> end_event；CPU 下为墙钟耗时）
    - host_submit_ms: Host 侧提交耗时（退出时在末尾 synchronize 之前结算；CPU 下等于
      elapsed_ms）

    CUDA 计时时序：
        进入: synchronize -> start_event.record() -> 记录 CPU 起点
        退出: 结算 host_submit_ms -> end_event.record() -> synchronize -> 结算 elapsed_ms

    host_submit_ms 解读边界：
    - 准确：稳态且未顶满 CUDA 异步命令队列（如 CUDA Graph replay、overhead-bound
      Decode）；
    - 含额外阻塞：冷启动（Triton JIT / 首次 cudaMalloc）、开启 Profiler /
      CUDA_LAUNCH_BLOCKING，
      或 GPU-bound 长步提交数超过驱动异步队列深度触发反压。
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.elapsed_ms: float = 0.0
        self.host_submit_ms: float = 0.0
        self._start_event: torch.cuda.Event | None = None
        self._end_event: torch.cuda.Event | None = None
        self._host_t0: float = 0.0

    def __enter__(self) -> "StepTimer":
        if self.device.type == "cuda":
            synchronize(self.device)
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self._host_t0 = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        host_elapsed_ms = (time.perf_counter() - self._host_t0) * 1000.0
        self.host_submit_ms = host_elapsed_ms
        if self.device.type == "cuda":
            assert self._end_event is not None and self._start_event is not None
            self._end_event.record()
            synchronize(self.device)
            self.elapsed_ms = self._start_event.elapsed_time(self._end_event)
        else:
            self.elapsed_ms = host_elapsed_ms


class StepTimings(NamedTuple):
    """单步双阶段正交耗时结算结果（单位 ms）。"""

    prepare_ms: float
    model_ms: float
    host_submit_ms: float


class StagedStepTimer:
    """可复用的单步双阶段计时器：以两组 CUDA Event 正交拆解 prepare_ms 与 model_ms，每步仅
    步尾同步 1 次。

    CUDA 计时时序（4 个 Event 在构造期预分配并跨步复用，零 cudaEventCreate /
    cudaEventDestroy 抖动）：
        start_prepare(): prepare_start_event.record()
        start_model():   prepare_end_event.record() -> [on_before_model()] ->
                         model_start_event.record() + 记录 CPU 发射起点（不阻塞 CPU）
        finish():        结算 host_submit_ms -> model_end_event.record() ->
                         [on_before_sync()] -> model_end_event.synchronize()（仅同步当前
                         计算流，不阻塞后台 KV 异步传输流）
                         -> prepare_ms = elapsed(prepare_start, prepare_end)
                         -> model_ms   = elapsed(model_start, model_end)
    非 CUDA 下退化为两段 perf_counter 墙钟耗时，host_submit_ms == model_ms。
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._is_cuda = device.type == "cuda"
        self._prepare_start_event: torch.cuda.Event | None = None
        self._prepare_end_event: torch.cuda.Event | None = None
        self._model_start_event: torch.cuda.Event | None = None
        self._model_end_event: torch.cuda.Event | None = None
        if self._is_cuda:
            self._prepare_start_event = torch.cuda.Event(enable_timing=True)
            self._prepare_end_event = torch.cuda.Event(enable_timing=True)
            self._model_start_event = torch.cuda.Event(enable_timing=True)
            self._model_end_event = torch.cuda.Event(enable_timing=True)
        self._prepare_start_s: float = 0.0
        self._prepare_ms: float = 0.0
        self._host_submit_start_s: float = 0.0

    def start_prepare(self) -> None:
        """标记单步输入准备（prepare）阶段起点（零 Host-Device 同步）。"""
        if self._is_cuda:
            assert self._prepare_start_event is not None
            self._prepare_start_event.record()
        else:
            self._prepare_start_s = time.perf_counter()

    def start_model(self, *, on_before_model: Callable[[], None] | None = None) -> None:
        """标记 prepare 结束与模型前向（model）起点，不阻塞 CPU 发射流水线。

        on_before_model（可选）：在 prepare 结束打点之后、model 起点打点之前于 Host 侧
        执行（供 Eager 步在 prepare_step 与 forward 之间提交后台异步任务，且不污染
        prepare_ms / model_ms / host_submit_ms）。
        """
        if self._is_cuda:
            assert (
                self._prepare_end_event is not None
                and self._model_start_event is not None
            )
            self._prepare_end_event.record()
            if on_before_model is not None:
                on_before_model()
            self._model_start_event.record()
        else:
            self._prepare_ms = (time.perf_counter() - self._prepare_start_s) * 1000.0
            if on_before_model is not None:
                on_before_model()
        self._host_submit_start_s = time.perf_counter()

    def finish(self, *, on_before_sync: Callable[[], None] | None = None) -> StepTimings:
        """结算 host_submit_ms 后在步尾同步当前计算流 1 次并读取正交的 prepare_ms 与
        model_ms。

        on_before_sync（可选）：在 `model_end_event.record()` 之后、`synchronize()`
        之前于 Host 侧执行（供 KV Offloading 异步加载与当前步 GPU 前向并行发射，且不污染
        host_submit_ms / model_ms）。
        """
        host_submit_ms = (time.perf_counter() - self._host_submit_start_s) * 1000.0
        if self._is_cuda:
            assert (
                self._prepare_start_event is not None
                and self._prepare_end_event is not None
                and self._model_start_event is not None
                and self._model_end_event is not None
            )
            self._model_end_event.record()
            if on_before_sync is not None:
                on_before_sync()
            self._model_end_event.synchronize()
            return StepTimings(
                prepare_ms=self._prepare_start_event.elapsed_time(
                    self._prepare_end_event
                ),
                model_ms=self._model_start_event.elapsed_time(self._model_end_event),
                host_submit_ms=host_submit_ms,
            )
        if on_before_sync is not None:
            on_before_sync()
        return StepTimings(
            prepare_ms=self._prepare_ms,
            model_ms=host_submit_ms,
            host_submit_ms=host_submit_ms,
        )


class PendingStepLatencies:
    """跨步延迟异步收集器：在循环中通过 measure_step() 连续打点，循环结束后调用 settle()
    一次性结算。

    用于齐步自回归（Lockstep）等追求纯吞吐的执行循环。
    CUDA 下记录 Event 对并在 settle() 一次性同步结算，避免在每步 Decode 中间同步破坏
    kernel 发射流水线；
    非 CUDA 下内部记录 CPU 墙钟。对外彻底屏蔽硬件差异，严禁底层 Event 跨层泄漏。
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._is_cuda = device.type == "cuda"
        self._cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_times_ms: list[float] = []

    @contextmanager
    def measure_step(self) -> Generator[None, None, None]:
        """单步打点上下文管理器。CUDA 下记录 Event，CPU 下记录墙钟，绝不当场同步。"""
        if self._is_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._cuda_events.append((start, end))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._cpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

    def settle(self) -> list[float]:
        """循环结束后调用：等待硬件排空，批量转换为每步耗时（ms）。"""
        if self._is_cuda:
            if not self._cuda_events:
                return []
            synchronize(self.device)
            latencies = [start.elapsed_time(end) for start, end in self._cuda_events]
            self._cuda_events.clear()
            return latencies
        latencies = list(self._cpu_times_ms)
        self._cpu_times_ms.clear()
        return latencies


def reset_peak_memory(device: torch.device) -> None:
    """重置 CUDA 峰值显存统计；非 CUDA 设备为空操作。"""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def allocated_memory_mb(device: torch.device) -> float:
    """返回当前已分配显存（MB）；非 CUDA 设备返回 0.0。"""
    if device.type != "cuda":
        return 0.0
    return torch.cuda.memory_allocated(device) / 1024**2


def peak_memory_mb(device: torch.device) -> tuple[float, float]:
    """返回 (峰值已分配, 峰值已预留) 显存（MB）；非 CUDA 设备返回 (0.0, 0.0)。"""
    if device.type != "cuda":
        return 0.0, 0.0
    mib = 1024**2
    return torch.cuda.max_memory_allocated(device) / mib, torch.cuda.max_memory_reserved(
        device
    ) / mib
