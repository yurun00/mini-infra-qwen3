"""Dense 调度基线专用的无逻辑块管理器空对象（归属 ③ core control plane，纯 Python 零 torch 依赖）。"""

from collections.abc import Sequence

from mini_infra.core.block_manager import (
    EMPTY_COMPUTED_BLOCKS,
    BaseKVCacheManager,
    ComputedBlocks,
)
from mini_infra.core.request import Request, RequestState


class NullKVCacheManager(BaseKVCacheManager):
    """无逻辑块管理器的空对象实现（Dense 路径）：不施加块容量约束，分配恒返回空元组，登记与释放均为空操作。"""

    __slots__ = ()

    def num_admissible(
        self,
        requests: Sequence[Request],
        prefilling_states: Sequence[RequestState],
        decoding_states: Sequence[RequestState] = (),
    ) -> int:
        return len(requests)

    def num_computed_tokens(self, request: Request) -> int:
        return 0

    def allocate_computed_blocks(self, request: Request) -> ComputedBlocks:
        return EMPTY_COMPUTED_BLOCKS

    def allocate_slots(
        self, request_idx: int, num_new_tokens: int
    ) -> tuple[int, ...] | None:
        return ()

    def cache_blocks(self, state: RequestState) -> None:
        return None

    def free(self, request_idx: int) -> None:
        return None


NULL_KV_CACHE_MANAGER = NullKVCacheManager()

__all__ = [
    "NULL_KV_CACHE_MANAGER",
    "NullKVCacheManager",
]
