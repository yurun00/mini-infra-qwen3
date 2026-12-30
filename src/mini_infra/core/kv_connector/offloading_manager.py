"""CPU L2 Prefix Cache 元数据与 LRU 淘汰管理器（归属 ③ core control plane，纯 Python 零
torch）。

CPU 块状态机（块号 `0 .. num_cpu_blocks - 1`）：
- `FREE`    ：未绑定 block hash，位于空闲队列 `_free_block_ids`，可直接分配；
- `STORING` ：正在执行 GPU -> CPU D2H 卸载，pin 保护（`ref_cnt == 1`），不可命中也不可
              淘汰；
- `READY`   ：已完成卸载且可被后续请求按 `BlockHash` 命中（`ref_cnt == 0`），位于可淘汰
              LRU 队列 `_evictable_lru_block_ids`；
- `LOADING` ：正在执行 CPU -> GPU H2D 加载（`ref_cnt >= 1`），移出可淘汰队列防止加载中
              被淘汰，同时允许其他并发请求共享命中并叠加 `ref_cnt`。
"""

from __future__ import annotations

import abc
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from mini_infra.core.block_manager import BlockHash


class _CpuBlockStatus(Enum):
    FREE = "free"
    STORING = "storing"
    READY = "ready"
    LOADING = "loading"


@dataclass
class _CpuBlockMeta:
    block_id: int
    status: _CpuBlockStatus = _CpuBlockStatus.FREE
    ref_cnt: int = 0
    block_hash: BlockHash | None = None


@dataclass
class OffloadingManagerStats:
    """OffloadingManager 运行期统计（纯控制面计数）。"""

    peak_used_cpu_blocks: int = 0
    num_stored_blocks: int = 0
    num_loaded_blocks: int = 0
    num_evicted_cpu_blocks: int = 0
    num_skipped_store_blocks: int = 0

    def reset(self, current_used_cpu_blocks: int = 0) -> None:
        """原地清零每轮统计计数（保留当前热缓存已占用的初始峰值水位）。"""
        self.peak_used_cpu_blocks = current_used_cpu_blocks
        self.num_stored_blocks = 0
        self.num_loaded_blocks = 0
        self.num_evicted_cpu_blocks = 0
        self.num_skipped_store_blocks = 0


class OffloadingManager(abc.ABC):
    """L2 CPU Prefix Cache 元数据与淘汰管理器抽象契约。

    TODO(tiered-offloading): 当前仅有单层 CPU DRAM 的 `LRUOffloadingManager` 实现；
    后续扩展 Host-Centric 多级存储（本地 NVMe / 对象存储 / 远端缓存）时，可新增
    `TieringOffloadingManager` 组合包装 CPU Primary Tier 与异步 Secondary Tier，
    保持 `cpu offload pool` 作为唯一 GPU 直连网关。
    """

    __slots__ = ()

    @property
    @abc.abstractmethod
    def num_cpu_blocks(self) -> int:
        """cpu offload pool 总块数容量。"""

    @property
    @abc.abstractmethod
    def num_used_blocks(self) -> int:
        """当前已绑定块数（含 STORING / READY / LOADING）。"""

    @property
    @abc.abstractmethod
    def num_ready_blocks(self) -> int:
        """当前已完成卸载、可供命中的块数（含 READY 与 LOADING）。"""

    @property
    @abc.abstractmethod
    def num_pinned_blocks(self) -> int:
        """当前处于在途传输 pin 保护中的块数（STORING 与 LOADING）。"""

    @property
    @abc.abstractmethod
    def stats(self) -> OffloadingManagerStats:
        """返回运行期统计对象。"""

    @abc.abstractmethod
    def lookup(self, block_hashes: Sequence[BlockHash]) -> int:
        """无副作用查询 block_hashes 中从头连续命中的整块数（仅命中 READY/LOADING）。"""

    @abc.abstractmethod
    def prepare_load(self, block_hashes: Sequence[BlockHash]) -> tuple[int, ...]:
        """为即将发起 H2D 的命中块加 pin（ref_cnt + 1，移出可淘汰集合），返回 CPU 块号
        元组。"""

    @abc.abstractmethod
    def complete_load(self, cpu_block_ids: Sequence[int]) -> None:
        """H2D 加载完成后解除 pin（ref_cnt 归零时回到 READY 态并刷新 LRU 尾位）。"""

    @abc.abstractmethod
    def prepare_store(
        self, block_hashes: Sequence[BlockHash]
    ) -> tuple[tuple[BlockHash, int], ...]:
        """为待卸载的满块分配 CPU 目标块并置为 STORING，返回实际需要发起 D2H 的
        `(block_hash, cpu_block_id)` 列表。

        - CPU 已有该块（READY / LOADING）：跳过重复卸载，若处于 READY 态则刷新其 LRU
          顺序；
        - 该块正在卸载途中（STORING，含同批重复块）：跳过重复卸载；
        - CPU 无空闲块且所有块均在传输中被 pin、无法淘汰：不报错，放弃卸载该块并计入
          skipped。
        """

    @abc.abstractmethod
    def complete_store(
        self, block_hashes: Sequence[BlockHash], cpu_block_ids: Sequence[int]
    ) -> None:
        """D2H 卸载完成后将 CPU 块由 STORING 转入 READY 并登记为可命中。"""

    @abc.abstractmethod
    def reset_stats(self) -> None:
        """空闲态复位每轮统计（保留热缓存内容）。"""

    @abc.abstractmethod
    def reset_prefix_cache(self) -> None:
        """空闲态清空全部 L2 缓存索引与块绑定（不复位统计）。"""


class LRUOffloadingManager(OffloadingManager):
    """基于有界 LRU 的 L2 CPU Prefix Cache 元数据管理器。

    TODO(cache-policy): 当前固定为 LRU 淘汰与 1:1 块粒度；后续可抽离可插拔
    `CachePolicy`（ARC / S3-FIFO，抗扫描污染），并支持 `block_size_factor > 1`
    以降低元数据与提交频次，并在 CPU / 下游存储（或连续 GPU 块）侧放大单笔 I/O 粒度。
    """

    def __init__(self, num_cpu_blocks: int) -> None:
        if isinstance(num_cpu_blocks, bool) or not isinstance(num_cpu_blocks, int):
            raise TypeError(
                f"num_cpu_blocks 必须为 int，实际为 {type(num_cpu_blocks).__name__}"
            )
        if num_cpu_blocks < 1:
            raise ValueError("num_cpu_blocks 必须大于 0")
        self._num_cpu_blocks = num_cpu_blocks
        self._blocks = [_CpuBlockMeta(block_id) for block_id in range(num_cpu_blocks)]
        self._free_block_ids: deque[int] = deque(range(num_cpu_blocks))
        self._evictable_lru_block_ids: OrderedDict[int, None] = OrderedDict()
        self._ready_block_id_by_hash: dict[BlockHash, int] = {}
        self._storing_block_id_by_hash: dict[BlockHash, int] = {}
        self._num_loading_blocks = 0
        self._stats = OffloadingManagerStats()

    @property
    def num_cpu_blocks(self) -> int:
        return self._num_cpu_blocks

    @property
    def num_used_blocks(self) -> int:
        return self._num_cpu_blocks - len(self._free_block_ids)

    @property
    def num_ready_blocks(self) -> int:
        return len(self._ready_block_id_by_hash)

    @property
    def num_pinned_blocks(self) -> int:
        return len(self._storing_block_id_by_hash) + self._num_loading_blocks

    @property
    def stats(self) -> OffloadingManagerStats:
        return self._stats

    def lookup(self, block_hashes: Sequence[BlockHash]) -> int:
        matched = 0
        for block_hash in block_hashes:
            if block_hash not in self._ready_block_id_by_hash:
                break
            matched += 1
        return matched

    def prepare_load(self, block_hashes: Sequence[BlockHash]) -> tuple[int, ...]:
        cpu_block_ids: list[int] = []
        for block_hash in block_hashes:
            block_id = self._ready_block_id_by_hash[block_hash]
            meta = self._blocks[block_id]
            if meta.ref_cnt == 0:
                del self._evictable_lru_block_ids[block_id]
                meta.status = _CpuBlockStatus.LOADING
                self._num_loading_blocks += 1
            meta.ref_cnt += 1
            cpu_block_ids.append(block_id)
        return tuple(cpu_block_ids)

    def complete_load(self, cpu_block_ids: Sequence[int]) -> None:
        for block_id in cpu_block_ids:
            meta = self._blocks[block_id]
            assert meta.status is _CpuBlockStatus.LOADING and meta.ref_cnt >= 1
            meta.ref_cnt -= 1
            if meta.ref_cnt == 0:
                meta.status = _CpuBlockStatus.READY
                self._num_loading_blocks -= 1
                self._evictable_lru_block_ids[block_id] = None
        self._stats.num_loaded_blocks += len(cpu_block_ids)

    def prepare_store(
        self, block_hashes: Sequence[BlockHash]
    ) -> tuple[tuple[BlockHash, int], ...]:
        prepared: list[tuple[BlockHash, int]] = []
        for block_hash in block_hashes:
            existing_ready_id = self._ready_block_id_by_hash.get(block_hash)
            if existing_ready_id is not None:
                if existing_ready_id in self._evictable_lru_block_ids:
                    self._evictable_lru_block_ids.move_to_end(existing_ready_id)
                continue
            if block_hash in self._storing_block_id_by_hash:
                continue

            if self._free_block_ids:
                block_id = self._free_block_ids.popleft()
            elif self._evictable_lru_block_ids:
                block_id, _ = self._evictable_lru_block_ids.popitem(last=False)
                evicted_meta = self._blocks[block_id]
                assert (
                    evicted_meta.status is _CpuBlockStatus.READY
                    and evicted_meta.ref_cnt == 0
                    and evicted_meta.block_hash is not None
                )
                del self._ready_block_id_by_hash[evicted_meta.block_hash]
                evicted_meta.block_hash = None
                self._stats.num_evicted_cpu_blocks += 1
            else:
                self._stats.num_skipped_store_blocks += 1
                continue

            meta = self._blocks[block_id]
            meta.status = _CpuBlockStatus.STORING
            meta.ref_cnt = 1
            meta.block_hash = block_hash
            self._storing_block_id_by_hash[block_hash] = block_id
            self._stats.peak_used_cpu_blocks = max(
                self._stats.peak_used_cpu_blocks, self.num_used_blocks
            )
            prepared.append((block_hash, block_id))
        return tuple(prepared)

    def complete_store(
        self, block_hashes: Sequence[BlockHash], cpu_block_ids: Sequence[int]
    ) -> None:
        assert len(block_hashes) == len(cpu_block_ids)
        for block_hash, block_id in zip(block_hashes, cpu_block_ids):
            meta = self._blocks[block_id]
            assert (
                meta.status is _CpuBlockStatus.STORING
                and meta.ref_cnt == 1
                and meta.block_hash == block_hash
            )
            del self._storing_block_id_by_hash[block_hash]
            meta.status = _CpuBlockStatus.READY
            meta.ref_cnt = 0
            self._ready_block_id_by_hash[block_hash] = block_id
            self._evictable_lru_block_ids[block_id] = None
        self._stats.num_stored_blocks += len(cpu_block_ids)

    def reset_stats(self) -> None:
        if self.num_pinned_blocks != 0:
            raise RuntimeError(
                "存在在途传输 pin 保护块时不可复位统计："
                f"num_pinned_blocks={self.num_pinned_blocks}"
            )
        self._stats.reset(current_used_cpu_blocks=self.num_used_blocks)

    def reset_prefix_cache(self) -> None:
        if self.num_pinned_blocks != 0:
            raise RuntimeError(
                "存在在途传输 pin 保护块时不可清空 L2 缓存："
                f"num_pinned_blocks={self.num_pinned_blocks}"
            )
        self._ready_block_id_by_hash.clear()
        self._evictable_lru_block_ids.clear()
        self._free_block_ids = deque(range(self._num_cpu_blocks))
        for meta in self._blocks:
            meta.status = _CpuBlockStatus.FREE
            meta.ref_cnt = 0
            meta.block_hash = None


__all__ = [
    "LRUOffloadingManager",
    "OffloadingManager",
    "OffloadingManagerStats",
]
