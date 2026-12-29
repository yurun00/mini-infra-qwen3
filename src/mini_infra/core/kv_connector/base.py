"""控制面 KV Connector 抽象契约与统计定义（归属 ③ core control plane，纯 Python 零
torch）。"""

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from mini_infra.core.block_manager import BlockHash
from mini_infra.core.request import RequestState
from mini_infra.kv_transfer import (
    KVConnectorMetadata,
    KVConnectorOutput,
    LoadJobSpec,
    StoreJobSpec,
)

if TYPE_CHECKING:
    from mini_infra.core.scheduler import ScheduledRequest


class TransferCompletions(NamedTuple):
    """控制面消化一轮 KVConnectorOutput 后产出的结构化完成通知。

    completed_async_load_request_ids: 异步 H2D 加载已完成、可登记 cached block 并回归
                                      WaitingQueue 队首的 request_idx 元组（保序）。
    unpinned_gpu_block_ids:           D2H 卸载已完成、须解除 GPU BlockPool pin 引用的
                                      physical_block_id 元组。
    released_delayed_request_ids:     全部在途 D2H 卸载均已完成、可执行延迟 free 的已完成
                                      请求 request_idx 元组。
    """

    completed_async_load_request_ids: tuple[int, ...] = ()
    unpinned_gpu_block_ids: tuple[int, ...] = ()
    released_delayed_request_ids: tuple[int, ...] = ()


@dataclass
class KVConnectorStats:
    """KVConnectorScheduler 运行期控制面统计。

    TODO(pd-disaggregation): 接入 PD 分离等非 CPU Offloading 后端时，将
    `offload_prompt_tokens` / `initial_offload_hit_tokens` 泛化为后端无关的外部传输
    统计字段（同步更新 bench/result/schema.py 与 plotting）。
    """

    offload_prompt_tokens: int = 0
    initial_offload_hit_tokens: int = 0
    num_sync_load_jobs: int = 0
    num_async_load_jobs: int = 0
    num_async_store_jobs: int = 0

    def reset(self) -> None:
        """原地清零本轮控制面统计计数。"""
        self.offload_prompt_tokens = 0
        self.initial_offload_hit_tokens = 0
        self.num_sync_load_jobs = 0
        self.num_async_load_jobs = 0
        self.num_async_store_jobs = 0


class KVConnectorScheduler(abc.ABC):
    """控制面 KV 异步传输调度器抽象契约（纯 Python 零 torch）。

    TODO(pd-disaggregation): 当前仅有 CPU Offloading 一个实现，独立保留本契约文件以承接
    后续 PD 分离连接器；接入 PD 分离时需按需泛化传输元数据结构与远端握手接口。
    """

    __slots__ = ()

    @property
    @abc.abstractmethod
    def has_pending_transfers(self) -> bool:
        """是否存在尚未发射、仍在途或待远端拉取的传输作业。

        契约不变量：`has_pending_block_frees` 为 True 时本属性恒为 True。
        """

    @property
    @abc.abstractmethod
    def has_pending_block_frees(self) -> bool:
        """是否存在因未完传输而延迟释放 GPU 块的已完成请求（缺块防虚假抢占守门）。"""

    @property
    @abc.abstractmethod
    def stats(self) -> KVConnectorStats:
        """返回控制面连接器统计对象。"""

    @abc.abstractmethod
    def get_num_new_matched_tokens(
        self,
        state: RequestState,
        num_gpu_computed_tokens: int,
        block_hashes: Sequence[BlockHash],
        *,
        has_running_requests: bool,
    ) -> tuple[int, bool]:
        """无副作用查询 L2 外部缓存的新增连续前缀命中。

        返回 `(num_external_tokens, should_load_async)`：
        - `num_external_tokens` 为紧接 GPU L1 命中之后在 L2 命中的整块 Token 数；
        - `should_load_async` 为 True 表示走 WAITING_FOR_REMOTE_KVS 异步重叠路径，
          False 表示走当步 sync_load 快路径（未命中时恒为 False）。
        """

    @abc.abstractmethod
    def record_prompt_lookup(
        self, request_idx: int, prompt_len: int, external_hit_tokens: int
    ) -> None:
        """记录首次入场请求的 Prompt 与 L2 外部命中 Token 数（单请求至多计一次）。"""

    @abc.abstractmethod
    def update_state_after_alloc(
        self,
        state: RequestState,
        dst_gpu_block_ids: Sequence[int],
        load_block_hashes: Sequence[BlockHash],
        *,
        is_async: bool,
    ) -> None:
        """在目标 GPU 物理块分配完成后 pin 住对应 L2 块并登记待发射 LoadJobSpec。

        `dst_gpu_block_ids` 与 `load_block_hashes` 须等长且按逻辑块顺序一一对应：
        `load_block_hashes[i]` 对应的 L2 源块将 H2D 拷贝至 `dst_gpu_block_ids[i]`。
        """

    @abc.abstractmethod
    def build_connector_meta(
        self,
        scheduled_items: Sequence[ScheduledRequest],
        block_table_fn: Callable[[int], Sequence[int]],
        block_hashes_fn: Callable[[RequestState, int], Sequence[BlockHash]],
        pin_gpu_blocks_fn: Callable[[Sequence[int]], None],
    ) -> KVConnectorMetadata | None:
        """在 schedule() 末尾一次性打包本步全部 Load 与 Store 作业；无作业返回 None。

        Args:
            scheduled_items: 本步调度项，按 [item.start, item.end) 识别新写满的整块。
            block_table_fn: `(request_idx) -> block table`，查询源 GPU 物理块号。
            block_hashes_fn: `(state, num_full_blocks) -> BlockHash 序列`，取满块哈希。
            pin_gpu_blocks_fn: `(gpu_block_ids) -> None`，pin 住源 GPU 块防在途覆写。
        """

    @abc.abstractmethod
    def on_transfers_finished(
        self, connector_output: KVConnectorOutput
    ) -> TransferCompletions:
        """消化数据面回报的完成作业，解除 CPU/GPU pin 保护并产出完成通知。"""

    @abc.abstractmethod
    def on_request_finished(self, request_idx: int) -> bool:
        """请求完成时返回是否须延迟释放其 GPU 物理块（True 表示仍有在途 Store 作业）。"""

    @abc.abstractmethod
    def reset_stats(self) -> None:
        """空闲态复位每轮统计与去重计数（保留已热 L2 缓存内容）。"""

    @abc.abstractmethod
    def reset_prefix_cache(self) -> None:
        """空闲态清空 L2 prefix cache 全部索引与块绑定（不复位统计）。"""


__all__ = [
    "KVConnectorMetadata",
    "KVConnectorOutput",
    "KVConnectorScheduler",
    "KVConnectorStats",
    "LoadJobSpec",
    "StoreJobSpec",
    "TransferCompletions",
]
