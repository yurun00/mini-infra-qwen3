"""CPU <-> GPU / 纯 CPU KV 传输执行器（归属 ④ worker data plane）。

- `OffloadingHandler`：抽象基类，承载在途队列维护、FIFO 回收、0-token 空步等待、收尾
  排空与资源关闭的共享模板骨架；
- `CpuGpuOffloadingHandler`：CUDA 双流异步执行器，维护独立 `load_stream`（H2D）与
  `store_stream`（D2H）及强类型 `_CudaInflightTransfer`（仅持起止 CUDA Event）：
  - `sync_load`（`is_async=False`）：在 `load_stream` 提交批量 H2D 后向 compute stream
    插入纯 GPU 侧 `compute_stream.wait_event(end_event)`，零 CPU 同步；
  - `async_load`（`is_async=True`）：在 `load_stream` 非阻塞发射，与计算流硬件重叠；
  - `store`（D2H）：先等 compute stream 当前步 K/V 落盘完成，再非阻塞发射 D2H；
- `CpuOnlyOffloadingHandler`：纯 CPU 同步执行器，持不可变 `_CpuInflightTransfer`（同
  步拷贝耗时，提交即完成，零 CUDA Stream/Event 依赖）。
"""

from __future__ import annotations

import abc
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import torch

from mini_infra.kv_transfer import KVConnectorOutput, LoadJobSpec, StoreJobSpec
from mini_infra.worker.kv_connector.batch_copy import (
    BatchCopyBackend,
    TransferBackendKind,
)


@dataclass(frozen=True, slots=True)
class _InflightTransfer:
    """单笔在途 H2D / D2H 传输记录的公共不可变基类。"""

    job_id: int
    num_blocks: int
    is_async: bool
    submit_wall_ms: float


@dataclass(frozen=True, slots=True)
class _CudaInflightTransfer(_InflightTransfer):
    """CUDA 路径在途传输记录：由起止 CUDA Event 跟踪硬件耗时，sync_load 额外复用
    compute_stream 的 ready_event 精确计量含队头排队的计算流阻塞等待。"""

    start_event: torch.cuda.Event
    end_event: torch.cuda.Event
    sync_ready_event: torch.cuda.Event | None = None


@dataclass(frozen=True, slots=True)
class _CpuInflightTransfer(_InflightTransfer):
    """纯 CPU 路径在途传输记录：仅持同步拷贝实测耗时（提交即完成）。"""

    cpu_transfer_ms: float


_TransferT = TypeVar("_TransferT", bound=_InflightTransfer)


class OffloadingHandler(abc.ABC, Generic[_TransferT]):
    """数据面 KV 传输执行器抽象基类：共享在途队列、FIFO 回收、空步等待与排空骨架。"""

    def __init__(self, copy_backend: BatchCopyBackend) -> None:
        self._copy_backend = copy_backend
        self._inflight_loads: deque[_TransferT] = deque()
        self._inflight_stores: deque[_TransferT] = deque()
        self._is_closed = False

    @property
    def transfer_backend(self) -> TransferBackendKind:
        """当前实际使用的批量拷贝后端名称。"""
        return self._copy_backend.backend_name

    @property
    def has_inflight_transfers(self) -> bool:
        """是否存在尚未回报完成的在途 Load / Store 作业。"""
        return bool(self._inflight_loads or self._inflight_stores)

    def capture_compute_event(self) -> torch.cuda.Event | None:
        """捕获当前计算流状态事件（供延后发射的 async_load 仅等待步前状态、不等待当步前
        向）；非 CUDA 路径返回 None。"""
        return None

    @abc.abstractmethod
    def submit_load(
        self,
        job: LoadJobSpec,
        *,
        ready_event: torch.cuda.Event | None = None,
    ) -> None:
        """提交一笔 CPU -> GPU H2D 加载作业。"""

    @abc.abstractmethod
    def submit_store(self, job: StoreJobSpec) -> None:
        """提交一笔 GPU -> CPU D2H 卸载作业。"""

    @abc.abstractmethod
    def _is_transfer_ready(self, item: _TransferT) -> bool:
        """非阻塞判定队首在途作业是否已完成。"""

    @abc.abstractmethod
    def _transfer_elapsed_ms(self, item: _TransferT) -> float:
        """读取已完成作业的拷贝耗时（ms）。"""

    def _sync_wait_elapsed_ms(self, item: _TransferT) -> float:
        """读取已完成 sync 作业阻塞计算流的等待耗时（ms）；非 CUDA 默认复用拷贝耗时。"""
        return self._transfer_elapsed_ms(item)

    @abc.abstractmethod
    def _wait_for_transfer(self, target: _TransferT) -> None:
        """阻塞等待或快进至指定在途作业完成（供 0-token 空步防空转使用）。"""

    @abc.abstractmethod
    def _wait_for_all_inflight(self) -> float:
        """阻塞等待或快进至全部在途作业完成，返回实际等待耗时（ms）。"""

    def _before_poll(self) -> None:
        """每次 `poll_finished()` 开始前的设备专属前置钩子（默认无操作）。"""

    def _close_device_resources(self) -> None:
        """关闭阶段释放或排空设备专属资源的钩子（默认无操作）。"""

    def _drain_ready_queue(
        self, queue: deque[_TransferT]
    ) -> tuple[list[int], float, float, float, int]:
        """按 FIFO 次序回收队首已完成的传输作业，返回 `(job_ids, transfer_ms,
        submit_ms, sync_wait_ms, num_blocks)`。"""
        finished_job_ids: list[int] = []
        transfer_ms = 0.0
        submit_ms = 0.0
        sync_wait_ms = 0.0
        num_blocks = 0
        while queue and self._is_transfer_ready(queue[0]):
            head = queue.popleft()
            finished_job_ids.append(head.job_id)
            transfer_ms += self._transfer_elapsed_ms(head)
            submit_ms += head.submit_wall_ms
            if not head.is_async:
                sync_wait_ms += self._sync_wait_elapsed_ms(head)
            num_blocks += head.num_blocks
        return finished_job_ids, transfer_ms, submit_ms, sync_wait_ms, num_blocks

    def _select_earliest_inflight(self) -> _TransferT:
        """在非空在途队列队首中选取最早提交（job_id 最小）的一笔作业。"""
        if self._inflight_loads and self._inflight_stores:
            if self._inflight_loads[0].job_id <= self._inflight_stores[0].job_id:
                return self._inflight_loads[0]
            return self._inflight_stores[0]
        if self._inflight_loads:
            return self._inflight_loads[0]
        return self._inflight_stores[0]

    def poll_finished(self, *, should_wait_if_idle: bool = False) -> KVConnectorOutput:
        """非阻塞回收已完成作业；0-token 步且无新完成时按需等待最早在途作业。"""
        self._before_poll()
        (
            finished_loads,
            load_ms,
            load_submit_ms,
            sync_load_wait_ms,
            loaded_blocks,
        ) = self._drain_ready_queue(self._inflight_loads)
        (
            finished_stores,
            store_ms,
            store_submit_ms,
            _,
            stored_blocks,
        ) = self._drain_ready_queue(self._inflight_stores)

        wait_ms = sync_load_wait_ms
        if (
            should_wait_if_idle
            and not finished_loads
            and not finished_stores
            and self.has_inflight_transfers
        ):
            wait_start_s = time.perf_counter()
            self._wait_for_transfer(self._select_earliest_inflight())
            wait_ms += (time.perf_counter() - wait_start_s) * 1000.0

            (
                extra_loads,
                extra_load_ms,
                extra_load_submit_ms,
                _,
                extra_loaded_blocks,
            ) = self._drain_ready_queue(self._inflight_loads)
            (
                extra_stores,
                extra_store_ms,
                extra_store_submit_ms,
                _,
                extra_stored_blocks,
            ) = self._drain_ready_queue(self._inflight_stores)
            finished_loads.extend(extra_loads)
            load_ms += extra_load_ms
            load_submit_ms += extra_load_submit_ms
            loaded_blocks += extra_loaded_blocks
            finished_stores.extend(extra_stores)
            store_ms += extra_store_ms
            store_submit_ms += extra_store_submit_ms
            stored_blocks += extra_stored_blocks

        return KVConnectorOutput(
            finished_load_job_ids=tuple(finished_loads),
            finished_store_job_ids=tuple(finished_stores),
            load_transfer_ms=load_ms,
            store_transfer_ms=store_ms,
            loaded_blocks=loaded_blocks,
            stored_blocks=stored_blocks,
            wait_ms=wait_ms,
            load_submit_ms=load_submit_ms,
            store_submit_ms=store_submit_ms,
        )

    def wait_for_all(self) -> KVConnectorOutput:
        """同步等待全部在途异步 Load / Store 作业完成并排空队列。"""
        if not self.has_inflight_transfers:
            return KVConnectorOutput()
        assert all(item.is_async for item in self._inflight_loads), (
            "wait_for_all() 仅允许在当步 sync_load 已由 poll_finished() 回收后调用"
        )

        wait_ms = self._wait_for_all_inflight()
        (
            finished_loads,
            load_ms,
            load_submit_ms,
            _,
            loaded_blocks,
        ) = self._drain_ready_queue(self._inflight_loads)
        (
            finished_stores,
            store_ms,
            store_submit_ms,
            _,
            stored_blocks,
        ) = self._drain_ready_queue(self._inflight_stores)
        return KVConnectorOutput(
            finished_load_job_ids=tuple(finished_loads),
            finished_store_job_ids=tuple(finished_stores),
            load_transfer_ms=load_ms,
            store_transfer_ms=store_ms,
            loaded_blocks=loaded_blocks,
            stored_blocks=stored_blocks,
            wait_ms=wait_ms,
            load_submit_ms=load_submit_ms,
            store_submit_ms=store_submit_ms,
        )

    def close(self) -> None:
        """排空设备传输并释放句柄（幂等，防止页锁定主机内存与 GPU 块在 DMA 途中释放）。"""
        if self._is_closed:
            return
        self._is_closed = True
        self._close_device_resources()
        self._inflight_loads.clear()
        self._inflight_stores.clear()
        self._copy_backend.close()


class CpuGpuOffloadingHandler(OffloadingHandler[_CudaInflightTransfer]):
    """CUDA 专属双流异步 CPU <-> GPU KV 传输执行器（独立 `load_stream` /
    `store_stream`）。"""

    def __init__(
        self,
        copy_backend: BatchCopyBackend,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise ValueError(f"CpuGpuOffloadingHandler 仅支持 CUDA 设备，实际为 {device}")
        super().__init__(copy_backend)
        self._device = device
        self._load_stream = torch.cuda.Stream(device=device)
        self._store_stream = torch.cuda.Stream(device=device)

    def capture_compute_event(self) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=False)
        event.record(torch.cuda.current_stream(self._device))
        return event

    def _submit_on_stream(
        self,
        *,
        stream: torch.cuda.Stream,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        is_h2d: bool,
        job_id: int,
        is_async: bool,
        ready_event: torch.cuda.Event | None = None,
    ) -> _CudaInflightTransfer:
        submit_start_s = time.perf_counter()
        compute_stream = torch.cuda.current_stream(self._device)
        # 确保前序 compute stream 对相关 GPU 块的读写已结束（H2D 防块复用写后读竞态，
        # D2H 确保当步 K/V 落盘完成）；延后发射的 async_load 复用步前捕获的 ready_event，
        # 避免 load_stream 等待当步正在执行的前向；sync_load 复用本事件作为停顿计时起点
        if ready_event is None:
            ready_event = torch.cuda.Event(enable_timing=not is_async)
            ready_event.record(compute_stream)
        else:
            assert is_async, "sync_load 必须使用带计时的现场 ready_event"
        stream.wait_event(ready_event)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(stream)
        self._copy_backend.copy_blocks(
            src_block_ids,
            dst_block_ids,
            is_h2d=is_h2d,
            stream=stream,
        )
        end_event.record(stream)
        if not is_async:
            # sync_load 快路径：纯 GPU 侧事件保序，零 CPU 同步
            compute_stream.wait_event(end_event)
        submit_wall_ms = (time.perf_counter() - submit_start_s) * 1000.0
        return _CudaInflightTransfer(
            job_id=job_id,
            num_blocks=len(src_block_ids),
            is_async=is_async,
            submit_wall_ms=submit_wall_ms,
            start_event=start_event,
            end_event=end_event,
            sync_ready_event=None if is_async else ready_event,
        )

    def submit_load(
        self,
        job: LoadJobSpec,
        *,
        ready_event: torch.cuda.Event | None = None,
    ) -> None:
        self._inflight_loads.append(
            self._submit_on_stream(
                stream=self._load_stream,
                src_block_ids=job.cpu_block_ids,
                dst_block_ids=job.gpu_block_ids,
                is_h2d=True,
                job_id=job.job_id,
                is_async=job.is_async,
                ready_event=ready_event,
            )
        )

    def submit_store(self, job: StoreJobSpec) -> None:
        self._inflight_stores.append(
            self._submit_on_stream(
                stream=self._store_stream,
                src_block_ids=job.gpu_block_ids,
                dst_block_ids=job.cpu_block_ids,
                is_h2d=False,
                job_id=job.job_id,
                is_async=True,
            )
        )

    def _is_transfer_ready(self, item: _CudaInflightTransfer) -> bool:
        return item.end_event.query()

    def _transfer_elapsed_ms(self, item: _CudaInflightTransfer) -> float:
        return item.start_event.elapsed_time(item.end_event)

    def _sync_wait_elapsed_ms(self, item: _CudaInflightTransfer) -> float:
        assert item.sync_ready_event is not None
        return item.sync_ready_event.elapsed_time(item.end_event)

    def _before_poll(self) -> None:
        # 当步提交的 sync_load 已由 compute_stream.wait_event 保证先于前向完成，此处对末笔
        # sync_load 显式确认事件状态（耗时近乎 0），消除 CUDA 驱动事件可见性竞态。
        last_sync_load: _CudaInflightTransfer | None = None
        for item in self._inflight_loads:
            if not item.is_async:
                last_sync_load = item
        if last_sync_load is not None:
            last_sync_load.end_event.synchronize()

    def _wait_for_transfer(self, target: _CudaInflightTransfer) -> None:
        target.end_event.synchronize()

    def _wait_for_all_inflight(self) -> float:
        wait_start_s = time.perf_counter()
        if self._inflight_loads:
            self._inflight_loads[-1].end_event.synchronize()
        if self._inflight_stores:
            self._inflight_stores[-1].end_event.synchronize()
        return (time.perf_counter() - wait_start_s) * 1000.0

    def _close_device_resources(self) -> None:
        self._load_stream.synchronize()
        self._store_stream.synchronize()


class CpuOnlyOffloadingHandler(OffloadingHandler[_CpuInflightTransfer]):
    """纯 CPU 同步 KV 传输执行器（提交即完成，支撑 CPU 单测与 smoke）。"""

    def _copy_sync(
        self,
        *,
        src_block_ids: Sequence[int],
        dst_block_ids: Sequence[int],
        is_h2d: bool,
        job_id: int,
        is_async: bool,
    ) -> _CpuInflightTransfer:
        t0 = time.perf_counter()
        self._copy_backend.copy_blocks(
            src_block_ids,
            dst_block_ids,
            is_h2d=is_h2d,
            stream=None,
        )
        cpu_transfer_ms = (time.perf_counter() - t0) * 1000.0
        return _CpuInflightTransfer(
            job_id=job_id,
            num_blocks=len(src_block_ids),
            is_async=is_async,
            submit_wall_ms=cpu_transfer_ms,
            cpu_transfer_ms=cpu_transfer_ms,
        )

    def submit_load(
        self,
        job: LoadJobSpec,
        *,
        ready_event: torch.cuda.Event | None = None,
    ) -> None:
        del ready_event
        self._inflight_loads.append(
            self._copy_sync(
                src_block_ids=job.cpu_block_ids,
                dst_block_ids=job.gpu_block_ids,
                is_h2d=True,
                job_id=job.job_id,
                is_async=job.is_async,
            )
        )

    def submit_store(self, job: StoreJobSpec) -> None:
        self._inflight_stores.append(
            self._copy_sync(
                src_block_ids=job.gpu_block_ids,
                dst_block_ids=job.cpu_block_ids,
                is_h2d=False,
                job_id=job.job_id,
                is_async=True,
            )
        )

    def _is_transfer_ready(self, item: _CpuInflightTransfer) -> bool:
        return True

    def _transfer_elapsed_ms(self, item: _CpuInflightTransfer) -> float:
        return item.cpu_transfer_ms

    def _wait_for_transfer(self, target: _CpuInflightTransfer) -> None:
        return

    def _wait_for_all_inflight(self) -> float:
        return 0.0


def create_offloading_handler(
    copy_backend: BatchCopyBackend,
    device: torch.device,
) -> OffloadingHandler[Any]:
    """按运行设备构造对应的 KV 传输执行器（CUDA -> 双流异步，CPU -> 同步实现）。"""
    if device.type == "cuda":
        return CpuGpuOffloadingHandler(copy_backend, device=device)
    return CpuOnlyOffloadingHandler(copy_backend)


__all__ = [
    "CpuGpuOffloadingHandler",
    "CpuOnlyOffloadingHandler",
    "OffloadingHandler",
    "create_offloading_handler",
]
