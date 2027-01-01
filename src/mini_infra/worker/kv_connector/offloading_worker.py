"""基于 Host cpu offload pool 的数据面 KV Connector 实现（归属 ④ worker data plane）。"""

from __future__ import annotations

from typing import Any

import torch

from mini_infra.kv_transfer import KVConnectorMetadata, KVConnectorOutput, LoadJobSpec
from mini_infra.worker.kv_connector.base import KVConnectorWorker
from mini_infra.worker.kv_connector.batch_copy import (
    TransferBackendKind,
    create_batch_copy_backend,
)
from mini_infra.worker.kv_connector.cpu_gpu_handler import (
    OffloadingHandler,
    create_offloading_handler,
)
from mini_infra.worker.kv_connector.cpu_offload_cache import CpuPinnedBlockCache
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec


class OffloadingConnectorWorker(KVConnectorWorker):
    """封装 CpuPinnedBlockCache 与 OffloadingHandler 的数据面连接器实现。

    - 构造时根据 GPU physical block pool 的几何与设备信息自动分配同构 LBNHC 的
      CpuPinnedBlockCache（CUDA 下启用 pin_memory=True），并按环境自动选择批量拷贝后端；
    - `start_load_kv()` 优先提交全部 `sync_load` 作业、再提交 `async_load` 作业，消除
      `load_stream` 上异步大块加载对当步 `sync_load` 的队头阻塞。
    """

    def __init__(
        self,
        gpu_cache: PagedBlockCache,
        num_cpu_blocks: int,
        *,
        preferred_backend: TransferBackendKind | None = None,
    ) -> None:
        gpu_spec = gpu_cache.spec
        gpu_sample = gpu_cache.kv_pools[0][0]
        device = gpu_sample.device
        dtype = gpu_sample.dtype
        is_pinned = device.type == "cuda"

        cpu_cache = CpuPinnedBlockCache(
            num_layers=gpu_spec.num_layers,
            num_cpu_blocks=num_cpu_blocks,
            block_size=gpu_spec.block_size,
            num_kv_heads=gpu_spec.num_kv_heads,
            head_dim=gpu_spec.head_dim,
            dtype=dtype,
            is_pinned=is_pinned,
        )
        copy_backend = create_batch_copy_backend(
            gpu_cache,
            cpu_cache,
            preferred_backend=preferred_backend,
        )
        handler = create_offloading_handler(copy_backend, device=device)

        self._cpu_pool_spec: PagedBlockPoolSpec = cpu_cache.spec
        self._is_cpu_pinned: bool = cpu_cache.is_pinned
        self._transfer_backend: TransferBackendKind = handler.transfer_backend
        self._cpu_cache: CpuPinnedBlockCache | None = cpu_cache
        self._handler: OffloadingHandler[Any] | None = handler
        self._bound_metadata: KVConnectorMetadata | None = None
        self._deferred_async_loads: tuple[LoadJobSpec, ...] = ()
        self._deferred_ready_event: torch.cuda.Event | None = None
        self._is_closed = False

    @property
    def cpu_pool_spec(self) -> PagedBlockPoolSpec:
        """cpu offload pool 的纯元数据规格（不含张量）。"""
        return self._cpu_pool_spec

    @property
    def is_cpu_pinned(self) -> bool:
        """cpu offload pool 是否采用页锁定主机内存（pin_memory）。"""
        return self._is_cpu_pinned

    @property
    def transfer_backend(self) -> TransferBackendKind:
        """当前实际启用的批量拷贝后端名称。"""
        return self._transfer_backend

    def _require_handler(self) -> OffloadingHandler[Any]:
        if self._handler is None:
            raise RuntimeError("OffloadingConnectorWorker 已关闭")
        return self._handler

    def bind_connector_metadata(self, metadata: KVConnectorMetadata) -> None:
        if self._is_closed:
            raise RuntimeError("OffloadingConnectorWorker 已关闭")
        if self._bound_metadata is not None:
            raise RuntimeError("上一步 KVConnectorMetadata 尚未清理，禁止重复绑定")
        self._bound_metadata = metadata

    def clear_connector_metadata(self) -> None:
        self._bound_metadata = None
        self._deferred_async_loads = ()
        self._deferred_ready_event = None

    def start_load_kv(self, *, should_defer_async: bool = False) -> None:
        handler = self._require_handler()
        if self._bound_metadata is None:
            raise RuntimeError("调用 start_load_kv() 前必须先绑定 KVConnectorMetadata")
        load_jobs = self._bound_metadata.load_jobs
        if not load_jobs:
            return
        # 先发射 sync_load，再处理 async_load，避免 load_stream 队头阻塞拖慢当步前向。
        for job in load_jobs:
            if not job.is_async:
                handler.submit_load(job)
        async_jobs = tuple(job for job in load_jobs if job.is_async)
        if not async_jobs:
            return
        if should_defer_async:
            self._deferred_ready_event = handler.capture_compute_event()
            self._deferred_async_loads = async_jobs
            return
        for job in async_jobs:
            handler.submit_load(job)

    def flush_deferred_async_loads(self) -> None:
        if not self._deferred_async_loads:
            return
        handler = self._require_handler()
        async_jobs = self._deferred_async_loads
        ready_event = self._deferred_ready_event
        self._deferred_async_loads = ()
        self._deferred_ready_event = None
        for job in async_jobs:
            handler.submit_load(job, ready_event=ready_event)

    def start_save_kv(self) -> None:
        handler = self._require_handler()
        if self._bound_metadata is None:
            raise RuntimeError("调用 start_save_kv() 前必须先绑定 KVConnectorMetadata")
        for job in self._bound_metadata.store_jobs:
            handler.submit_store(job)

    def get_finished(self, *, should_wait_if_idle: bool = False) -> KVConnectorOutput:
        return self._require_handler().poll_finished(
            should_wait_if_idle=should_wait_if_idle
        )

    def wait_for_all_transfers(self) -> KVConnectorOutput:
        return self._require_handler().wait_for_all()

    def close(self) -> None:
        if self._is_closed:
            return
        self._is_closed = True
        self._bound_metadata = None
        self._deferred_async_loads = ()
        self._deferred_ready_event = None
        if self._handler is not None:
            self._handler.close()
            self._handler = None
        self._cpu_cache = None


__all__ = ["OffloadingConnectorWorker"]
