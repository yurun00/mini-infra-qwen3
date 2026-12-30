"""常驻 block table 增量变更控制面与数据面共享线协议（栈下纯 CPU 协议模块，零 torch）。

本模块仅承载跨 `core/`（control plane）与 `worker/`（data plane）单步下发的常驻
block table 增量 diff，只含整数物理索引（`batch_slot_idx` / `physical_block_id`），
不感知 `request_idx` 或业务请求状态，且严禁反向依赖五层运行时栈或 `torch`。
"""

from collections.abc import Sequence
from typing import NamedTuple


class BlockTableUpdate(NamedTuple):
    """单步常驻 block table 增量变更（严格按 retire -> truncate -> append 顺序生效）。

    new_blocks_by_batch_slot:       本步向指定 batch_slot_idx 尾部追加的新物理块 ID 序列
    retired_batch_slots:            已退场请求的 batch_slot_idx（清空 Host 块表，留待复用
                                    时惰性清零 GPU 残留列）
    truncated_blocks_by_batch_slot: Speculative Decoding 回滚后的尾部截断指令
                                    (batch_slot_idx, new_num_blocks)
    """

    new_blocks_by_batch_slot: Sequence[tuple[int, Sequence[int]]] = ()
    retired_batch_slots: Sequence[int] = ()
    truncated_blocks_by_batch_slot: Sequence[tuple[int, int]] = ()

    @property
    def is_empty(self) -> bool:
        """三类块表增量变更均为空时返回 True。"""
        return not (
            self.new_blocks_by_batch_slot
            or self.retired_batch_slots
            or self.truncated_blocks_by_batch_slot
        )


__all__ = ["BlockTableUpdate"]
