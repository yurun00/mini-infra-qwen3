"""Dense 调度基线专用的无逻辑块管理器空对象（归属 ③ core control plane，纯 Python 零 torch
依赖）。"""

from collections.abc import Sequence

from mini_infra.core.block_manager import (
    EMPTY_COMPUTED_BLOCKS,
    BaseKVCacheManager,
    ComputedBlocks,
)
from mini_infra.core.request import RequestState


class NullKVCacheManager(BaseKVCacheManager):
    """无逻辑块管理器的空对象实现（Dense 路径）：不施加块容量约束，分配恒返回空元组，登记
    与释放均为空操作。"""

    __slots__ = ()

    def num_admissible(
        self,
        states: Sequence[RequestState],
        reserved_states: Sequence[RequestState],
        *,
        num_lookahead_tokens: int = 0,
    ) -> int:
        return len(states)

    def get_computed_blocks(self, state: RequestState) -> ComputedBlocks:
        return EMPTY_COMPUTED_BLOCKS

    def record_prefix_cache_lookup(
        self, request_idx: int, prompt_len: int, hit_tokens: int
    ) -> None:
        return None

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
        return ()

    def rollback_slots(
        self,
        request_idx: int,
        new_num_tokens: int,
        *,
        num_lookahead_tokens: int = 0,
    ) -> int | None:
        return None

    def cache_blocks(self, state: RequestState) -> None:
        return None

    def record_block_utilization(self) -> None:
        return None

    def free(self, request_idx: int) -> None:
        return None


NULL_KV_CACHE_MANAGER = NullKVCacheManager()

__all__ = [
    "NULL_KV_CACHE_MANAGER",
    "NullKVCacheManager",
]
