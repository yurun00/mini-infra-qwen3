"""Paged KV Cache 的逻辑块管理（Logical Block Allocator）与 prefix caching。

- control plane 只维护「请求 -> 物理 Block ID 列表（block table）」、physical block 引用计
  数与 free block queue；
  物理显存（K/V 张量）由 worker/paged_block_cache.py 持有，二者仅通过整数
  physical_block_id 对接。
- prefix caching：K/V 已写入 physical block pool 的满块以 block hash（父块哈希 + 本块
  Token ID 的链式哈希）
  登记为 cached block；新请求入场时沿 block hash 链匹配最长前缀命中（computed blocks），引
  用计数 +1 共享物理块，
  跳过这段 Prompt 的 Prefill 计算。
- 惰性淘汰（lazy eviction）：引用计数归零的块（含 cached block）回到 free block queue 尾部
  且保留 block hash，
  仍可被后续请求命中；只有从队首被重新分配时才真正淘汰其 block hash，free block queue 次序
  即 LRU 次序。

注意：本模块处于纯 CPU control plane，严禁 import torch 或持有任何 GPU 张量。
"""

import abc
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from typing_extensions import override

from mini_infra.config import PagedCacheConfig
from mini_infra.core.request import Request, RequestState

# block 0 为 null block，永不分配，仅用于 block table 右侧补齐，保证补齐位寻址合法。
NULL_BLOCK_ID = 0
# 首个逻辑块的父块哈希（block hash 链的根）
_ROOT_PARENT_HASH_VALUE = 0


def num_blocks_for_tokens(num_tokens: int, block_size: int) -> int:
    """容纳 num_tokens 个 Token 所需的物理块数（向上取整）。"""
    return (num_tokens + block_size - 1) // block_size


def clamped_lookahead_tokens(
    state: RequestState,
    num_target_tokens: int,
    num_lookahead_tokens: int,
) -> int:
    """按单请求 Draft 最大 KV 写入上界（prompt_len + max_new_tokens - 2）夹紧 lookahead。

    num_target_tokens：叠加 lookahead 前 Target 已覆盖（或即将写满）的 KV Token 总数。
    Target 最多写入 prompt_len + max_new_tokens - 1 个位置，但最后一个输入位置仅用于
    Target 产出末位 Token、Draft 永不对其发起提议（remaining_output_tokens == 1 时不提
    议），故 Draft lookahead 写入上界严格为 prompt_len + max_new_tokens - 2。
    """
    if num_lookahead_tokens <= 0:
        return 0
    max_draft_kv_tokens = state.request.prompt_len + state.request.max_new_tokens - 2
    return min(num_lookahead_tokens, max(0, max_draft_kv_tokens - num_target_tokens))


def infer_num_blocks_in_pool(
    requests: Sequence[Request], max_running_requests: int, block_size: int
) -> int:
    """保证任意 max_running_requests 个请求并发都不会耗尽的 physical block pool 大小（含
    null block）。

    请求生命周期内 KV Cache 最多持有 prompt_len + max_new_tokens - 1 个 Token：
    最后一个生成的 Token 不会再被前向消费，其 K/V 永远不会写入。取最长的
    max_running_requests 个请求求和即为上界。
    prefix caching 下共享块只会降低实际占用，cached block 又可随时淘汰，该上界依然成立。
    """
    peak_tokens = sorted(
        (req.prompt_len + req.max_new_tokens - 1 for req in requests),
        reverse=True,
    )
    return 1 + sum(
        num_blocks_for_tokens(tokens, block_size)
        for tokens in peak_tokens[:max_running_requests]
    )


class BlockHash(NamedTuple):
    """满块的 block hash：作为 cached block 索引的字典键。

    hash_value 由父块 hash_value 与本块 Token ID 链式求得，覆盖从 Prompt 开头到本块的整段
    前缀；
    token_ids 参与字典等值比较，使「末块 Token 不同但 hash_value 碰撞」不会误命中。
    """

    hash_value: int
    token_ids: tuple[int, ...]


class ComputedBlocks(NamedTuple):
    """新请求入场时 prefix cache 命中的已缓存块结果。

    block_ids:  命中的 physical_block_id 元组（未命中或未启用时为空元组）
    num_tokens: 命中的 Prompt Token 数（恒为 len(block_ids) * block_size）
    """

    block_ids: tuple[int, ...]
    num_tokens: int


EMPTY_COMPUTED_BLOCKS = ComputedBlocks((), 0)


def hash_block_tokens(
    parent_block_hash: BlockHash | None, token_ids: Sequence[int]
) -> BlockHash:
    """计算一个满块的 block hash；parent_block_hash 为 None 表示首个逻辑块。"""
    block_token_ids = tuple(token_ids)
    parent_hash_value = (
        _ROOT_PARENT_HASH_VALUE
        if parent_block_hash is None
        else parent_block_hash.hash_value
    )
    return BlockHash(hash((parent_hash_value, block_token_ids)), block_token_ids)


@dataclass
class KVCacheBlock:
    """physical block 的 control plane 元数据。

    ref_cnt：引用该块的请求数（prefix caching 下可 > 1）；block_hash：已登记为 cached
    block 时的 block hash。
    """

    block_id: int
    ref_cnt: int = 0
    block_hash: BlockHash | None = None


@dataclass
class KVCacheStats:
    """Paged KV Cache 运行期纯统计指标（与分配/缓存控制态解耦，供画像采集使用）。"""

    peak_used_blocks: int = 0
    block_cold_allocation_count: int = 0
    block_reuse_count: int = 0
    block_release_count: int = 0
    prefix_cache_block_eviction_count: int = 0
    prefix_cache_queried_tokens: int = 0
    initial_prefix_cache_hit_tokens: int = 0
    block_utilization_sum: float = 0.0
    block_utilization_samples: int = 0
    _ever_allocated_block_ids: set[int] = field(
        default_factory=set, repr=False, compare=False
    )

    @property
    def mean_block_utilization(self) -> float:
        """已分配 physical block 的平均内部槽位利用率（无采样时为 0.0）。"""
        if self.block_utilization_samples == 0:
            return 0.0
        return self.block_utilization_sum / self.block_utilization_samples

    def reset(self) -> None:
        """原地清零全部运行期统计计数（保持多方共享的 KVCacheStats 引用不变）。"""
        self.peak_used_blocks = 0
        self.block_cold_allocation_count = 0
        self.block_reuse_count = 0
        self.block_release_count = 0
        self.prefix_cache_block_eviction_count = 0
        self.prefix_cache_queried_tokens = 0
        self.initial_prefix_cache_hit_tokens = 0
        self.block_utilization_sum = 0.0
        self.block_utilization_samples = 0
        self._ever_allocated_block_ids.clear()


class FreeKVCacheBlockQueue:
    """物理块 ID 的空闲队列（FIFO：先释放的先复用；prefix caching 下队首即 LRU 淘汰候
    选）。

    以 OrderedDict 维护次序，支持 O(1) 的队首取出、队尾追加与按 ID 中途摘除（空闲 cached
    block 被重新命中）。
    """

    def __init__(self, num_blocks: int, stats: KVCacheStats):
        if num_blocks < 2:
            raise ValueError(
                "num_blocks 至少为 2（block 0 为 null block，至少还需 1 个可分配块）"
            )
        self.num_blocks = num_blocks
        self._free_block_ids: OrderedDict[int, None] = OrderedDict.fromkeys(
            range(NULL_BLOCK_ID + 1, num_blocks)
        )
        self.stats = stats

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_block_ids)

    @property
    def num_used_blocks(self) -> int:
        """已分配块数（不含 null block）。"""
        return self.num_blocks - 1 - len(self._free_block_ids)

    def allocate(self, num_blocks: int) -> list[int]:
        """从队首取出 num_blocks 个空闲块；调用方须先确认容量充足。"""
        if num_blocks > len(self._free_block_ids):
            raise RuntimeError(
                f"空闲块不足：需要 {num_blocks}，剩余 {len(self._free_block_ids)}"
            )
        allocated_block_ids: list[int] = []
        for _ in range(num_blocks):
            block_id, _ = self._free_block_ids.popitem(last=False)
            if block_id in self.stats._ever_allocated_block_ids:
                self.stats.block_reuse_count += 1
            else:
                self.stats._ever_allocated_block_ids.add(block_id)
                self.stats.block_cold_allocation_count += 1
            allocated_block_ids.append(block_id)
        self.stats.peak_used_blocks = max(
            self.stats.peak_used_blocks, self.num_used_blocks
        )
        return allocated_block_ids

    def free(self, block_ids: Sequence[int]) -> None:
        """按给定次序追加到队尾。"""
        self._free_block_ids.update(dict.fromkeys(block_ids))
        self.stats.block_release_count += len(block_ids)

    def remove(self, block_id: int) -> None:
        """从队列中途摘除一个空闲块（空闲 cached block 被 prefix cache 命中而重新引
        用）。"""
        del self._free_block_ids[block_id]
        self.stats.peak_used_blocks = max(
            self.stats.peak_used_blocks, self.num_used_blocks
        )


class BlockPool:
    """physical block 元数据池：引用计数、free block queue 与 cached block 索引。

    可分配 physical block（1..num_blocks-1，block 0 为永不分配的 null block）的状态转换：

    Free/Uncached  ──allocate()─▶ Active/Uncached  ──cache()─▶ Active/Cached ◀─┐
    (ref=0,hash=∅) ◀───free()──── (ref=1,hash=∅)               (ref≥1,hash≠∅)  │touch()/
                                        ▲                         │   ▲        │free(>1)
                                allocate() 淘汰             free()│   │touch() └─┘
                                (清 hash, ref=1)          (ref→0) │   │(移出队)
                                        │                         ▼   │
                                        └──────────────────── Free/Cached
                                                              (ref=0,hash≠∅)

    不变量：
    - block 在 free block queue 中 <=> ref_cnt == 0（Active 块绝不会被淘汰）；
    - block.block_hash is not None <=> _cached_block_id_by_hash[block.block_hash] ==
      block.block_id；
    - Active/Uncached 为请求私有块，恒有 ref_cnt == 1（未写满、未启用 prefix caching 或重
      复 hash）。
    """

    def __init__(self, num_blocks: int):
        self.stats = KVCacheStats()
        self.free_block_queue = FreeKVCacheBlockQueue(num_blocks, stats=self.stats)
        self.blocks = [KVCacheBlock(block_id) for block_id in range(num_blocks)]
        self._cached_block_id_by_hash: dict[BlockHash, int] = {}

    @property
    def num_cached_blocks(self) -> int:
        """当前登记在 prefix cache 中的 cached block 数（含引用计数为 0、可被淘汰的
        块）。"""
        return len(self._cached_block_id_by_hash)

    def get_cached_block(self, block_hash: BlockHash) -> int | None:
        """按 block hash 查找 cached block 的 physical_block_id；未命中返回 None。"""
        return self._cached_block_id_by_hash.get(block_hash)

    def allocate(self, num_blocks: int) -> list[int]:
        """从 free block queue 队首取出 num_blocks 个块（引用计数置 1）；取到仍带 block
        hash 的块即淘汰其登记。"""
        block_ids = self.free_block_queue.allocate(num_blocks)
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block.block_hash is not None:
                # 惰性淘汰：Free/Cached 仅在被重新分配时清除 block hash，直接转为
                # Active/Uncached
                del self._cached_block_id_by_hash[block.block_hash]
                block.block_hash = None
                self.stats.prefix_cache_block_eviction_count += 1
            block.ref_cnt = 1
        return block_ids

    def touch(self, block_ids: Sequence[int]) -> None:
        """引用 prefix cache 命中的 cached block：引用计数 +1，原本空闲的块移出 free block
        queue（不再可被淘汰）。"""
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block.ref_cnt == 0:
                # 维护不变量：ref_cnt > 0 的块不在 free block queue 中，防止被淘汰
                self.free_block_queue.remove(block_id)
            block.ref_cnt += 1

    def free(self, block_ids: Iterable[int]) -> None:
        """引用计数 -1；归零的块按给定次序追加到 free block queue 尾部（保留 block hash，
        惰性淘汰）。"""
        freed_block_ids = []
        for block_id in block_ids:
            block = self.blocks[block_id]
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                # 归零后保留 block_hash，按调用方给定次序入队尾（Free/Cached 可继续命中或
                # 惰性淘汰）
                freed_block_ids.append(block_id)
        self.free_block_queue.free(freed_block_ids)

    def cache(self, block_id: int, block_hash: BlockHash) -> None:
        """把 K/V 已写满的 physical block 登记为 cached block。

        同一步内多个请求各自算出相同内容的块时，保留先登记者；后者不登记，作为私有块随请求释放。
        """
        if block_hash in self._cached_block_id_by_hash:
            return
        self.blocks[block_id].block_hash = block_hash
        self._cached_block_id_by_hash[block_hash] = block_id

    def reset_prefix_cache(self) -> None:
        """清空全部空闲 cached block 的 block hash 与哈希索引（不重分配任何块对象）。"""
        if self.free_block_queue.num_used_blocks != 0:
            raise RuntimeError(
                "存在活跃引用块时不可清空 prefix cache："
                f"num_used_blocks={self.free_block_queue.num_used_blocks}"
            )
        for block_id in self._cached_block_id_by_hash.values():
            self.blocks[block_id].block_hash = None
        self._cached_block_id_by_hash.clear()


class BaseKVCacheManager(abc.ABC):
    """IterationScheduler 依赖的逻辑块管理抽象契约（Paged 实际管理与 Dense 空对象共
    享）。"""

    __slots__ = ()

    @abc.abstractmethod
    def num_admissible(
        self,
        candidate_states: Sequence[RequestState],
        reserved_states: Sequence[RequestState],
        *,
        num_lookahead_tokens: int = 0,
    ) -> int:
        """按 FCFS 次序返回 states 中逻辑块容量可接纳的最长前缀长度。

        reserved_states 为已持有部分 block table、须预留剩余尾块的请求（含在途
        chunked prefill / 重算与 WAITING_FOR_REMOTE_KVS）；num_lookahead_tokens 为
        Speculative Decoding 模式下为 Draft 额外预留的 lookahead Token 上限。
        """
        ...

    @abc.abstractmethod
    def get_computed_blocks(self, state: RequestState) -> ComputedBlocks:
        """只读查找请求入场（含抢占重算）可复用的最长已缓存前缀块与 Token 数（无副作
        用，不改引用计数）。"""
        ...

    @abc.abstractmethod
    def record_prefix_cache_lookup(
        self, request_idx: int, prompt_len: int, hit_tokens: int
    ) -> None:
        """记录首次入场请求的 Prompt 与 L1 prefix cache 命中 Token 数（单请求至多计一
        次）。"""
        ...

    @abc.abstractmethod
    def allocate_slots(
        self,
        request_idx: int,
        num_new_tokens: int,
        *,
        local_computed_blocks: ComputedBlocks | None = None,
        num_external_computed_tokens: int = 0,
        num_lookahead_tokens: int = 0,
        should_delay_cache_blocks: bool = False,
    ) -> tuple[int, ...] | None:
        """为请求分配或追加缓存位（按需覆盖 num_lookahead_tokens 草稿预留位）。

        - local_computed_blocks 非 None（首次/重算入场，与已有 block table 互斥）：
          原子引用新命中 L1 块并追加外部已计算与新计算 Token 的缓存位；
        - local_computed_blocks 为 None（在途续配 / 异步加载恢复）：在已有 block table 后
          追加新计算 Token 缓存位。
        返回本次新分配的块号元组（未跨块为 ()）；容量不足返回 None（零副作用）。
        """
        ...

    @abc.abstractmethod
    def rollback_slots(
        self,
        request_idx: int,
        new_num_tokens: int,
        *,
        num_lookahead_tokens: int = 0,
    ) -> int | None:
        """将请求的已分配缓存长度回滚至 new_num_tokens，并按 new_num_tokens +
        num_lookahead_tokens 保留物理块、释放尾部多余块；块数减少时返回回滚后的物理块
        数，否则返回 None。"""
        ...

    @abc.abstractmethod
    def cache_blocks(self, state: RequestState) -> None:
        """本步 K/V 落盘后登记请求新写满的 cached block。"""
        ...

    @abc.abstractmethod
    def record_block_utilization(self) -> None:
        """在每步回收已完成请求前，采样一次当前已分配 physical block 的内部槽位利用率。"""
        ...

    @abc.abstractmethod
    def free(self, request_idx: int) -> None:
        """释放请求持有的全部逻辑块资源。"""
        ...


class KVCacheManager(BaseKVCacheManager):
    """请求级 block table 管理：按 Token 数按需追加物理块，请求结束时整体释放引用。

    启用 prefix caching 时，额外负责只读前缀命中查询（get_computed_blocks）、入场原子
    引用与分配（allocate_slots）及 K/V 落盘后的满块登记（cache_blocks）。
    """

    def __init__(
        self,
        block_size: int,
        num_blocks: int,
        is_prefix_caching_enabled: bool = False,
    ):
        if block_size < 1:
            raise ValueError("block_size 必须大于 0")
        # 每个物理块容纳的 Token 数（如 16），决定逻辑块划分粒度与 slot 偏移计算
        self.block_size = block_size
        self.is_prefix_caching_enabled = is_prefix_caching_enabled
        # physical block 元数据池：引用计数、free block queue 与 cached block 索引
        self.block_pool = BlockPool(num_blocks)
        # 请求级 block table 映射（request_idx -> 物理块号列表），列表下标即为逻辑块号
        # （logical_block_idx）
        self._block_tables: dict[int, list[int]] = {}
        # 请求已分配缓存的有效 Token 总数（request_idx -> total_tokens），用于判断追加
        # Token 时是否跨越块边界
        self._num_allocated_tokens_by_request_idx: dict[int, int] = {}
        # 请求满块的 block hash 缓存（request_idx -> 逐逻辑块 block hash），按需增量计算
        self._block_hashes_by_request_idx: dict[int, list[BlockHash]] = {}
        # 请求 block table 前缀中已登记（或命中）为 cached block 的块数，cache_blocks 只处
        # 理其后新写满的块
        self._num_cached_blocks_by_request_idx: dict[int, int] = {}
        # 处于 WAITING_FOR_REMOTE_KVS 延迟登记态的外部满块 Token 数：H2D 尚未完成前不推
        # 进 _num_allocated_tokens_by_request_idx，也不登记为 GPU cached block
        self._pending_external_tokens_by_request_idx: dict[int, int] = {}
        # 本轮已记入 prefix cache Prompt 统计的 request_idx（保证极端小池重入不重复计数）
        self._counted_prefix_hit_request_ids: set[int] = set()

        # 运行期纯统计指标（与上方控制态解耦，与 BlockPool / FreeKVCacheBlockQueue 共享同
        # 一实例）
        self.stats = self.block_pool.stats

    @property
    def num_free_blocks(self) -> int:
        """free block queue 中的块数（含可被淘汰的空闲 cached block）。"""
        return self.block_pool.free_block_queue.num_free_blocks

    @property
    def num_used_blocks(self) -> int:
        """被至少一个请求引用的块数（不含 null block 与空闲 cached block）。"""
        return self.block_pool.free_block_queue.num_used_blocks

    def reset_stats(self) -> None:
        """空闲态下清零每轮运行统计（供常驻 EngineCore 隔离多轮 run() 指标）。"""
        if self.num_used_blocks != 0:
            raise RuntimeError(
                f"存在活跃引用块时不可复位统计：num_used_blocks={self.num_used_blocks}"
            )
        self._counted_prefix_hit_request_ids.clear()
        self.stats.reset()

    def reset_prefix_cache(self) -> None:
        """空闲态下清空全部 prefix cache 登记，复现冷启动状态（零物理显存重分配）。"""
        if self.num_used_blocks != 0:
            raise RuntimeError(
                "存在活跃引用块时不可清空 prefix cache："
                f"num_used_blocks={self.num_used_blocks}"
            )
        self.block_pool.reset_prefix_cache()
        self._block_hashes_by_request_idx.clear()
        self._pending_external_tokens_by_request_idx.clear()
        self._counted_prefix_hit_request_ids.clear()

    def block_table(self, request_idx: int) -> list[int]:
        """返回请求当前的 block table（逻辑块号 -> physical_block_id，调用方只读）。"""
        return self._block_tables[request_idx]

    def block_hashes(
        self, state: RequestState, num_full_blocks: int
    ) -> tuple[BlockHash, ...]:
        """返回请求前 num_full_blocks 个满块的只读 block hash 快照（增量复用缓存）。"""
        if num_full_blocks <= 0:
            return ()
        return tuple(
            self._block_hashes(
                state.request.request_idx, state.all_token_ids, num_full_blocks
            )
        )

    def pin_blocks(self, block_ids: Sequence[int]) -> None:
        """增加物理块引用计数以保护在途异步 D2H 源块不被抢占或并发回收覆写。"""
        if not block_ids:
            return
        self.block_pool.touch(block_ids)

    def unpin_blocks(self, block_ids: Sequence[int]) -> None:
        """解除在途异步 D2H 源块的引用计数保护（逆序归还至 free block queue）。"""
        if not block_ids:
            return
        self.block_pool.free(reversed(block_ids))

    def _get_computed_blocks(self, state: RequestState) -> list[int]:
        """prefix cache 对请求逻辑序列（all_token_ids）的最长前缀命中（只读，不改引用计
        数）。

        最多命中 (state.num_tokens - 1) // block_size 个整块：至少保留末位 1 个 Token 参与
        前向以产出下一个 Token。
        """
        if not self.is_prefix_caching_enabled:
            return []
        max_num_blocks = (state.num_tokens - 1) // self.block_size
        computed_block_ids: list[int] = []
        for block_hash in self._block_hashes(
            state.request.request_idx, state.all_token_ids, max_num_blocks
        ):
            block_id = self.block_pool.get_cached_block(block_hash)
            if block_id is None:
                break
            computed_block_ids.append(block_id)
        return computed_block_ids

    def get_computed_blocks(self, state: RequestState) -> ComputedBlocks:
        """只读查找请求入场（含抢占重算）可复用的最长已缓存前缀块与 Token 数（恒为
        block_size 的整数倍，不改引用计数）。"""
        computed_block_ids = self._get_computed_blocks(state)
        return ComputedBlocks(
            tuple(computed_block_ids),
            len(computed_block_ids) * self.block_size,
        )

    def record_prefix_cache_lookup(
        self, request_idx: int, prompt_len: int, hit_tokens: int
    ) -> None:
        """记录首次入场请求的 Prompt 与 L1 prefix cache 命中 Token 数（单请求至多计一
        次；未启用 prefix caching 时无操作）。"""
        if (
            not self.is_prefix_caching_enabled
            or request_idx in self._counted_prefix_hit_request_ids
        ):
            return
        self._counted_prefix_hit_request_ids.add(request_idx)
        self.stats.prefix_cache_queried_tokens += prompt_len
        self.stats.initial_prefix_cache_hit_tokens += hit_tokens

    def num_admissible(
        self,
        candidate_states: Sequence[RequestState],
        reserved_states: Sequence[RequestState],
        *,
        num_lookahead_tokens: int = 0,
    ) -> int:
        """按 FCFS 次序，扣除已持部分块请求的预留尾块后，空闲块最多容纳前多少个请求。

        reserved_states：已持有部分 block table、尚有未写满区间的请求（含在途
        chunked prefill / 重算与 WAITING_FOR_REMOTE_KVS），先行预留其尚需追加的块数，
        保证后续尾块分配不会被新入场请求抢占而卡死。
        num_lookahead_tokens：Speculative Decoding 模式下为 Draft 额外预留的 lookahead
        Token 上限（受单请求 Draft KV 上界 prompt_len + max_new_tokens - 2 夹紧）。
        prefix cache 命中的块无需新分配；但其中引用计数为 0 的空闲 cached block 被引用后会
        离开 free block queue，
        同样消耗空闲额度（同批多个请求命中同一块只计一次）。
        """
        if num_lookahead_tokens < 0:
            raise ValueError("num_lookahead_tokens 不能为负数")
        num_reserved_blocks = sum(
            max(
                0,
                num_blocks_for_tokens(
                    s.num_tokens
                    + clamped_lookahead_tokens(s, s.num_tokens, num_lookahead_tokens),
                    self.block_size,
                )
                - len(self._block_tables[s.request.request_idx]),
            )
            for s in reserved_states
        )
        budget = self.num_free_blocks - num_reserved_blocks
        touched_block_ids: set[int] = set()
        admissible = 0
        for state in candidate_states:
            lookahead = clamped_lookahead_tokens(
                state, state.num_tokens, num_lookahead_tokens
            )
            # 仅当等待请求已完成异步 L2 加载（由 WAITING_FOR_REMOTE_KVS 回到队首）时
            # cache_length > 0：前缀已在 block table 持有，直接扣除已有块核算后缀缺口
            if state.cache_length > 0:
                need = max(
                    0,
                    num_blocks_for_tokens(state.num_tokens + lookahead, self.block_size)
                    - len(self._block_tables[state.request.request_idx]),
                )
                if need > budget:
                    break
                budget -= need
                admissible += 1
                continue
            computed_block_ids = self._get_computed_blocks(state)
            num_evictable_computed_blocks = sum(
                1
                for block_id in computed_block_ids
                if self.block_pool.blocks[block_id].ref_cnt == 0
                and block_id not in touched_block_ids
            )
            need = (
                num_blocks_for_tokens(state.num_tokens + lookahead, self.block_size)
                - len(computed_block_ids)
                + num_evictable_computed_blocks
            )
            if need > budget:
                break
            budget -= need
            touched_block_ids.update(computed_block_ids)
            admissible += 1
        return admissible

    def allocate_slots(
        self,
        request_idx: int,
        num_new_tokens: int,
        *,
        local_computed_blocks: ComputedBlocks | None = None,
        num_external_computed_tokens: int = 0,
        num_lookahead_tokens: int = 0,
        should_delay_cache_blocks: bool = False,
    ) -> tuple[int, ...] | None:
        """原子分配或追加缓存位，按需覆盖 num_lookahead_tokens 草稿预留位。

        - local_computed_blocks 非 None（首次/重算入场，要求 request_idx 尚未建立 block
          table）：先校验空闲 cached block 激活额度 + 新增冷块数，通过后先 touch 再
          allocate，防止同次分配淘汰刚命中的空闲 cached block；
        - local_computed_blocks 为 None（在途续配 / 异步加载恢复）：在已有 block table 后
          按增量追加新块；
        - should_delay_cache_blocks=False（常规与 sync_load 路径）：即时将
          _num_allocated_tokens_by_request_idx 推进至
          base_tokens + num_external_computed_tokens + num_new_tokens；
        - should_delay_cache_blocks=True（async_load 路径，仅预留外部整块目标位）：
          分配所需 GPU 目标块，但暂不推进 _num_allocated_tokens_by_request_idx、不登记
          GPU cached block（防他请求误命中未写完的块），待 H2D 完成后由 cache_blocks
          统一提交并登记。
        返回本次新追加的块号元组（未跨块或已被前序 lookahead 覆盖时为 ()）；块不足时零
        副作用返回 None。
        """
        if num_new_tokens < 0:
            raise ValueError("num_new_tokens 不能为负数")
        if num_external_computed_tokens < 0:
            raise ValueError("num_external_computed_tokens 不能为负数")
        if num_external_computed_tokens % self.block_size != 0:
            raise ValueError("num_external_computed_tokens 必须为 block_size 的整数倍")
        if num_lookahead_tokens < 0:
            raise ValueError("num_lookahead_tokens 不能为负数")
        if should_delay_cache_blocks and (
            num_new_tokens != 0
            or num_lookahead_tokens != 0
            or num_external_computed_tokens == 0
        ):
            raise ValueError(
                "should_delay_cache_blocks=True 仅用于纯外部满块预留"
                "（num_external_computed_tokens > 0 且 num_new_tokens == 0）"
            )
        if local_computed_blocks is not None:
            assert request_idx not in self._block_tables, (
                "local_computed_blocks 仅允许用于尚未建立 block table 的首次/重算入场"
            )
            computed_block_ids = local_computed_blocks.block_ids
            num_existing_blocks = len(computed_block_ids)
            base_tokens = local_computed_blocks.num_tokens
        else:
            computed_block_ids = ()
            num_existing_blocks = len(self._block_tables.get(request_idx, ()))
            base_tokens = self._num_allocated_tokens_by_request_idx.get(request_idx, 0)
        total_tokens = base_tokens + num_external_computed_tokens + num_new_tokens
        required_blocks = num_blocks_for_tokens(
            total_tokens + num_lookahead_tokens, self.block_size
        )
        extra_blocks = max(0, required_blocks - num_existing_blocks)
        num_evictable_computed_blocks = sum(
            1
            for block_id in computed_block_ids
            if self.block_pool.blocks[block_id].ref_cnt == 0
        )
        if extra_blocks > self.num_free_blocks - num_evictable_computed_blocks:
            return None
        if computed_block_ids:
            self.block_pool.touch(computed_block_ids)
            self._num_cached_blocks_by_request_idx[request_idx] = len(computed_block_ids)
        new_block_ids = tuple(self.block_pool.allocate(extra_blocks))
        if local_computed_blocks is not None:
            self._block_tables[request_idx] = [*computed_block_ids, *new_block_ids]
        else:
            self._block_tables.setdefault(request_idx, []).extend(new_block_ids)
        if should_delay_cache_blocks:
            self._num_allocated_tokens_by_request_idx[request_idx] = base_tokens
            self._pending_external_tokens_by_request_idx[request_idx] = (
                num_external_computed_tokens
            )
        else:
            self._num_allocated_tokens_by_request_idx[request_idx] = total_tokens
        return new_block_ids

    def rollback_slots(
        self,
        request_idx: int,
        new_num_tokens: int,
        *,
        num_lookahead_tokens: int = 0,
    ) -> int | None:
        """将请求的已分配缓存长度回滚至 new_num_tokens，并按 new_num_tokens +
        num_lookahead_tokens 保留共享块、释放尾部多余物理块。

        用于 Speculative Decoding 拒绝未通过校验的候选 Token 或回收未用满的 lookahead
        块：禁止回滚到已登记为 cached block 的前缀之内；num_lookahead_tokens 保住本步
        Draft 刚写入的新候选槽位。返回回滚后的物理块数（未跨块回退返回 None）。
        """
        if num_lookahead_tokens < 0:
            raise ValueError("num_lookahead_tokens 不能为负数")
        old_num_tokens = self._num_allocated_tokens_by_request_idx[request_idx]
        if not 0 <= new_num_tokens <= old_num_tokens:
            raise ValueError(
                f"rollback_slots 目标长度 {new_num_tokens} 必须落在 [0, {old_num_tokens}] 内"
            )
        num_cached_blocks = self._num_cached_blocks_by_request_idx.get(request_idx, 0)
        if new_num_tokens < num_cached_blocks * self.block_size:
            raise AssertionError(
                f"禁止回滚已登记为 cached block 的前缀：new_num_tokens={new_num_tokens}, "
                f"cached_tokens={num_cached_blocks * self.block_size}"
            )
        self._num_allocated_tokens_by_request_idx[request_idx] = new_num_tokens
        block_table = self._block_tables[request_idx]
        new_num_blocks = num_blocks_for_tokens(
            new_num_tokens + num_lookahead_tokens, self.block_size
        )
        if new_num_blocks >= len(block_table):
            return None
        excess_blocks = block_table[new_num_blocks:]
        del block_table[new_num_blocks:]
        self.block_pool.free(reversed(excess_blocks))
        return new_num_blocks

    def cache_blocks(self, state: RequestState) -> None:
        """本步 K/V 落盘或异步外部 H2D 完成后，提交延迟外部长度并把前 state.cache_length
        个 Token 中新写满的块登记为 cached block。

        直接切片 state.all_token_ids 增量哈希 [num_cached_blocks, cache_length //
        block_size)，无需整序列拼接，且跨块跳步推进时也能完整登记全部满块。
        必须在本步前向与 K/V 落盘完成后调用；未启用 prefix caching 时无操作。
        """
        request_idx = state.request.request_idx
        pending_external_tokens = self._pending_external_tokens_by_request_idx.pop(
            request_idx, 0
        )
        if pending_external_tokens > 0:
            self._num_allocated_tokens_by_request_idx[request_idx] = (
                self._num_allocated_tokens_by_request_idx.get(request_idx, 0)
                + pending_external_tokens
            )
        if not self.is_prefix_caching_enabled:
            return
        num_full_blocks = state.cache_length // self.block_size
        num_cached_blocks = self._num_cached_blocks_by_request_idx.get(request_idx, 0)
        if num_full_blocks <= num_cached_blocks:
            return
        block_hashes = self._block_hashes(
            request_idx, state.all_token_ids, num_full_blocks
        )
        block_table = self._block_tables[request_idx]
        for block_idx in range(num_cached_blocks, num_full_blocks):
            self.block_pool.cache(block_table[block_idx], block_hashes[block_idx])
        self._num_cached_blocks_by_request_idx[request_idx] = num_full_blocks

    @override
    def record_block_utilization(self) -> None:
        """采样当前已就绪活跃 physical block 的内部槽位利用率（恒落在 [0.0, 1.0]）。

        prefix caching 共享的 cached block 必为满块（0 空槽），所有未满尾块与未写入
        lookahead 块均由单一请求独占（ref_cnt == 1），故各请求未用槽位之和即全部已就绪
        活跃 physical block 的精确内部碎片槽位数；对于 WAITING_FOR_REMOTE_KVS 请求，
        仅切去末尾尚未完成 H2D 的目标块，保留其已在 GPU 命中的前半段 physical block。
        """
        active_block_ids: set[int] = set()
        wasted_slots = 0
        for request_idx, block_table in self._block_tables.items():
            pending_external_tokens = self._pending_external_tokens_by_request_idx.get(
                request_idx, 0
            )
            if pending_external_tokens > 0:
                num_ready_blocks = (
                    len(block_table) - pending_external_tokens // self.block_size
                )
                if num_ready_blocks == 0:
                    continue
                ready_blocks = block_table[:num_ready_blocks]
            else:
                ready_blocks = block_table
                num_ready_blocks = len(block_table)
            active_block_ids.update(ready_blocks)
            wasted_slots += (
                num_ready_blocks * self.block_size
                - self._num_allocated_tokens_by_request_idx[request_idx]
            )
        if not active_block_ids:
            return
        total_slots = len(active_block_ids) * self.block_size
        occupied_slots = total_slots - wasted_slots
        self.stats.block_utilization_sum += occupied_slots / total_slots
        self.stats.block_utilization_samples += 1

    def free(self, request_idx: int) -> None:
        """释放请求对其全部物理块的引用（cached block 保留 block hash 留待后续命中）。

        逆序释放：尾部块（被共享的概率最低）先进入 free block queue，从而先被淘汰。
        """
        block_table = self._block_tables.pop(request_idx)
        del self._num_allocated_tokens_by_request_idx[request_idx]
        self._num_cached_blocks_by_request_idx.pop(request_idx, None)
        self._pending_external_tokens_by_request_idx.pop(request_idx, None)
        self._block_hashes_by_request_idx.pop(request_idx, None)
        self.block_pool.free(reversed(block_table))

    def _block_hashes(
        self, request_idx: int, token_ids: Sequence[int], num_full_blocks: int
    ) -> list[BlockHash]:
        """请求前 num_full_blocks 个满块的 block hash（增量计算并缓存，已算部分不重复哈
        希）。"""
        block_hashes = self._block_hashes_by_request_idx.setdefault(request_idx, [])
        for block_idx in range(len(block_hashes), num_full_blocks):
            start = block_idx * self.block_size
            parent_block_hash = block_hashes[-1] if block_hashes else None
            block_hashes.append(
                hash_block_tokens(
                    parent_block_hash,
                    token_ids[start : start + self.block_size],
                )
            )
        return block_hashes[:num_full_blocks]


__all__ = [
    "BaseKVCacheManager",
    "BlockHash",
    "BlockPool",
    "ComputedBlocks",
    "EMPTY_COMPUTED_BLOCKS",
    "FreeKVCacheBlockQueue",
    "KVCacheBlock",
    "KVCacheManager",
    "KVCacheStats",
    "NULL_BLOCK_ID",
    "PagedCacheConfig",
    "clamped_lookahead_tokens",
    "hash_block_tokens",
    "infer_num_blocks_in_pool",
    "num_blocks_for_tokens",
]
