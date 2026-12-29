"""基于 CPU Offload Pool 的控制面 KV Connector 实现（归属 ③ core control plane，纯 Python
零 torch）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mini_infra.core.block_manager import BlockHash
from mini_infra.core.kv_connector.base import (
    KVConnectorMetadata,
    KVConnectorOutput,
    KVConnectorScheduler,
    KVConnectorStats,
    LoadJobSpec,
    StoreJobSpec,
    TransferCompletions,
)
from mini_infra.core.kv_connector.offloading_manager import OffloadingManager
from mini_infra.core.request import RequestState

if TYPE_CHECKING:
    from mini_infra.core.scheduler import ScheduledRequest


@dataclass(frozen=True)
class _InflightLoadJob:
    request_idx: int
    cpu_block_ids: tuple[int, ...]
    is_async: bool


@dataclass(frozen=True)
class _InflightStoreJob:
    request_idx: int
    gpu_block_ids: tuple[int, ...]
    cpu_block_ids: tuple[int, ...]
    block_hashes: tuple[BlockHash, ...]


class OffloadingConnectorScheduler(KVConnectorScheduler):
    """面向有界 CPU L2 Prefix Cache 的控制面传输调度器。

    - 查询 L2 连续前缀命中并依据 `has_running_requests` 与 `sync_load_max_blocks` 决策
      `sync_load` 快路径或 `async_load` 重叠路径；
    - 在 `schedule()` 末尾一次性汇总本步全部 Load 作业与本步新写满整块的 Store 作业，
      并对在途 Store 的源 GPU 物理块施加 pin 保护；
    - 通过 `on_request_finished()` 与 `has_pending_block_frees` 实现 `delay free blocks`，
      在完成请求的在途 D2H 结束前保住源 GPU 块且阻止虚假抢占。
    """

    def __init__(
        self,
        offloading_manager: OffloadingManager,
        block_size: int,
        sync_load_max_blocks: int = 0,
    ) -> None:
        if block_size < 1:
            raise ValueError("block_size 必须大于 0")
        if sync_load_max_blocks < 0:
            raise ValueError("sync_load_max_blocks 不能小于 0")
        self.offloading_manager = offloading_manager
        self.block_size = block_size
        self.sync_load_max_blocks = sync_load_max_blocks
        # 单调递增的传输作业 ID 分配器（唯一标识每笔 Load / Store 作业）
        self._next_job_id = 1
        # 本步已登记、待 build_connector_meta() 一次性打包下发的 Load 作业
        self._staged_load_jobs: list[LoadJobSpec] = []
        # 在途 H2D Load 作业台账（job_id -> 收尾元数据），待完成回报销账
        self._inflight_loads: dict[int, _InflightLoadJob] = {}
        # 在途 D2H Store 作业台账（job_id -> 收尾元数据），待完成回报销账
        self._inflight_stores: dict[int, _InflightStoreJob] = {}
        # 各请求在途 Store job_id 集合（request_idx -> {job_id}），用于延迟释块判定；
        # 单请求跨步可并发叠加多笔 D2H Store（不同于单请求至多 1 笔的在途 Load）
        self._inflight_store_job_ids_by_request_idx: dict[int, set[int]] = {}
        # 已结束但仍有在途 D2H、暂缓释放 GPU 块的 request_idx 集合
        self._delayed_free_request_ids: set[int] = set()
        # 本轮已计入 L2 命中统计的 request_idx（防重入重复累加）
        self._counted_offload_hit_request_ids: set[int] = set()
        self._stats = KVConnectorStats()

    @property
    def has_pending_transfers(self) -> bool:
        return bool(
            self._staged_load_jobs or self._inflight_loads or self._inflight_stores
        )

    @property
    def has_pending_block_frees(self) -> bool:
        return bool(self._delayed_free_request_ids)

    @property
    def stats(self) -> KVConnectorStats:
        return self._stats

    def get_num_new_matched_tokens(
        self,
        state: RequestState,
        num_gpu_computed_tokens: int,
        block_hashes: Sequence[BlockHash],
        *,
        has_running_requests: bool,
    ) -> tuple[int, bool]:
        gpu_hit_blocks = num_gpu_computed_tokens // self.block_size
        candidate_hashes = block_hashes[gpu_hit_blocks:]
        if not candidate_hashes:
            return 0, False
        matched_blocks = self.offloading_manager.lookup(candidate_hashes)
        if matched_blocks == 0:
            return 0, False
        should_load_async = (
            has_running_requests and matched_blocks > self.sync_load_max_blocks
        )
        return matched_blocks * self.block_size, should_load_async

    def record_prompt_lookup(
        self, request_idx: int, prompt_len: int, external_hit_tokens: int
    ) -> None:
        if request_idx in self._counted_offload_hit_request_ids:
            return
        self._counted_offload_hit_request_ids.add(request_idx)
        self._stats.offload_prompt_tokens += prompt_len
        self._stats.initial_offload_hit_tokens += external_hit_tokens

    def update_state_after_alloc(
        self,
        state: RequestState,
        dst_gpu_block_ids: Sequence[int],
        load_block_hashes: Sequence[BlockHash],
        *,
        is_async: bool,
    ) -> None:
        cpu_block_ids = self.offloading_manager.prepare_load(load_block_hashes)
        gpu_block_ids = tuple(dst_gpu_block_ids)
        assert len(cpu_block_ids) == len(gpu_block_ids)
        job_id = self._alloc_job_id()
        self._staged_load_jobs.append(
            LoadJobSpec(
                job_id=job_id,
                cpu_block_ids=cpu_block_ids,
                gpu_block_ids=gpu_block_ids,
                is_async=is_async,
            )
        )
        self._inflight_loads[job_id] = _InflightLoadJob(
            request_idx=state.request.request_idx,
            cpu_block_ids=cpu_block_ids,
            is_async=is_async,
        )
        if is_async:
            self._stats.num_async_load_jobs += 1
        else:
            self._stats.num_sync_load_jobs += 1

    def build_connector_meta(
        self,
        scheduled_items: Sequence[ScheduledRequest],
        block_table_fn: Callable[[int], Sequence[int]],
        block_hashes_fn: Callable[[RequestState, int], Sequence[BlockHash]],
        pin_gpu_blocks_fn: Callable[[Sequence[int]], None],
    ) -> KVConnectorMetadata | None:
        load_jobs = tuple(self._staged_load_jobs)
        self._staged_load_jobs.clear()

        store_jobs: list[StoreJobSpec] = []
        for item in scheduled_items:
            prev_full_blocks = item.start // self.block_size
            new_full_blocks = item.end // self.block_size
            if new_full_blocks <= prev_full_blocks:
                continue
            state = item.state
            request_idx = state.request.request_idx
            all_hashes = block_hashes_fn(state, new_full_blocks)
            block_table = block_table_fn(request_idx)
            candidate_hashes: list[BlockHash] = []
            gpu_block_id_by_hash: dict[BlockHash, int] = {}
            for block_idx in range(prev_full_blocks, new_full_blocks):
                block_hash = all_hashes[block_idx]
                candidate_hashes.append(block_hash)
                gpu_block_id_by_hash.setdefault(block_hash, block_table[block_idx])
            prepared = self.offloading_manager.prepare_store(candidate_hashes)
            if not prepared:
                continue
            stored_hashes = tuple(block_hash for block_hash, _ in prepared)
            cpu_block_ids = tuple(cpu_block_id for _, cpu_block_id in prepared)
            gpu_block_ids = tuple(
                gpu_block_id_by_hash[block_hash] for block_hash in stored_hashes
            )
            pin_gpu_blocks_fn(gpu_block_ids)
            job_id = self._alloc_job_id()
            store_jobs.append(
                StoreJobSpec(
                    job_id=job_id,
                    gpu_block_ids=gpu_block_ids,
                    cpu_block_ids=cpu_block_ids,
                )
            )
            self._inflight_stores[job_id] = _InflightStoreJob(
                request_idx=request_idx,
                gpu_block_ids=gpu_block_ids,
                cpu_block_ids=cpu_block_ids,
                block_hashes=stored_hashes,
            )
            self._inflight_store_job_ids_by_request_idx.setdefault(
                request_idx, set()
            ).add(job_id)
            self._stats.num_async_store_jobs += 1

        if not load_jobs and not store_jobs:
            return None
        return KVConnectorMetadata(
            load_jobs=load_jobs,
            store_jobs=tuple(store_jobs),
        )

    def on_transfers_finished(
        self, connector_output: KVConnectorOutput
    ) -> TransferCompletions:
        completed_async_load_request_ids: list[int] = []
        for job_id in connector_output.finished_load_job_ids:
            load_job = self._inflight_loads.pop(job_id)
            self.offloading_manager.complete_load(load_job.cpu_block_ids)
            if load_job.is_async:
                completed_async_load_request_ids.append(load_job.request_idx)

        unpinned_gpu_block_ids: list[int] = []
        released_delayed_request_ids: list[int] = []
        for job_id in connector_output.finished_store_job_ids:
            store_job = self._inflight_stores.pop(job_id)
            self.offloading_manager.complete_store(
                store_job.block_hashes, store_job.cpu_block_ids
            )
            unpinned_gpu_block_ids.extend(store_job.gpu_block_ids)
            req_store_jobs = self._inflight_store_job_ids_by_request_idx[
                store_job.request_idx
            ]
            req_store_jobs.remove(job_id)
            if not req_store_jobs:
                del self._inflight_store_job_ids_by_request_idx[store_job.request_idx]
                if store_job.request_idx in self._delayed_free_request_ids:
                    self._delayed_free_request_ids.remove(store_job.request_idx)
                    released_delayed_request_ids.append(store_job.request_idx)

        return TransferCompletions(
            completed_async_load_request_ids=tuple(completed_async_load_request_ids),
            unpinned_gpu_block_ids=tuple(unpinned_gpu_block_ids),
            released_delayed_request_ids=tuple(released_delayed_request_ids),
        )

    def on_request_finished(self, request_idx: int) -> bool:
        if request_idx in self._inflight_store_job_ids_by_request_idx:
            self._delayed_free_request_ids.add(request_idx)
            return True
        return False

    def reset_stats(self) -> None:
        if self.has_pending_transfers:
            raise RuntimeError("KVConnectorScheduler 仍有在途传输，不可复位统计")
        self._counted_offload_hit_request_ids.clear()
        self._stats.reset()
        self.offloading_manager.reset_stats()

    def reset_prefix_cache(self) -> None:
        if self.has_pending_transfers:
            raise RuntimeError("KVConnectorScheduler 仍有在途传输，不可清空缓存")
        self.offloading_manager.reset_prefix_cache()

    def _alloc_job_id(self) -> int:
        job_id = self._next_job_id
        self._next_job_id += 1
        return job_id


__all__ = ["OffloadingConnectorScheduler"]
