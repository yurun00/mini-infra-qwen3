"""Dense batch slot KV Cache：Continuous Batching 与固定批次的持久化批量 Cache。

注意：本模块处于纯 GPU data plane，只认整数 batch slot 索引与裸张量，严禁 import
RequestState 等 control plane 对象。
"""

from collections.abc import Sequence

import torch

from mini_infra.model.legacy import PastKeyValue


class DenseSlotCache:
    """持有 [capacity, kv_heads, length, head_dim] 形状的逐层历史键值张量与对应的 history
    mask（history_mask）。

    序列维采用“右对齐”布局：各 batch slot 真实历史位于序列维末尾，左侧为被 mask 的空位；
    Decode 时模型把新 Token 的 Key/Value 拼在序列维最右侧后整体返回，由 commit_decode_step
    写回容器。
    """

    def __init__(self, capacity: int, device: torch.device):
        if capacity < 1:
            raise ValueError("capacity 必须大于 0")
        self._initial_capacity = capacity
        self.capacity = capacity
        self.device = device
        self._kv_layers: list[PastKeyValue] | None = None
        self.history_mask: torch.Tensor | None = None

    @property
    def is_allocated(self) -> bool:
        """底层批量 KV 张量是否已分配。"""
        return self._kv_layers is not None

    @property
    def length(self) -> int:
        """当前底层批量 KV 张量的序列维长度（尚未分配时为 0）。"""
        return 0 if not self._kv_layers else self._kv_layers[0][0].shape[2]

    @property
    def total_bytes(self) -> int:
        if self._kv_layers is None:
            return 0
        return sum(
            (key.numel() + value.numel()) * key.element_size()
            for key, value in self._kv_layers
        )

    @property
    def past_key_values(self) -> tuple[PastKeyValue, ...]:
        """导出底层批量 Cache 的纯张量元组视图，供模型前向直接消费。"""
        if self._kv_layers is None:
            raise RuntimeError("Cache 尚未分配，无法导出 past_key_values")
        return tuple(self._kv_layers)

    def absorb_prefill(
        self,
        batch_slot_indices: Sequence[int],
        cache_lengths: Sequence[int],
        present_key_values: Sequence[PastKeyValue],
    ) -> int:
        """把一批新请求的 Prefill 键值写入指定 batch slot，必要时分配/左侧扩容（不 sync、
        不计时，计时由调用方负责）。

        present_key_values: 逐层 (key, value) 均为 [B_admit, H_kv, L_prefill, D],
        model_dtype, contiguous；
                            写入后本池 key/value 为 [capacity, H_kv, target_length, D],
                            model_dtype, contiguous，
                            history_mask 为 [capacity, target_length], bool, contiguous。

        Args:
            batch_slot_indices: 本次入场请求绑定的 batch slot 索引列表。
            cache_lengths: 各入场请求的 Prefill 缓存长度（Token 数）。
            present_key_values: 左 Padding Prefill 产生的逐层键值，各行真实 Token 位于序列
            维末尾 cache_length 个位置。

        Returns:
            本次因左侧扩容搬移的历史 KV 字节数（首次分配或无需扩容时为 0）。
        """
        prefill_length = present_key_values[0][0].shape[2]
        target_length = max(self.length, prefill_length)
        moved_bytes = 0
        if self._kv_layers is None:
            self._allocate(present_key_values, target_length)
        elif target_length > self.length:
            moved_bytes = self._grow_left(target_length - self.length)
        assert self._kv_layers is not None and self.history_mask is not None

        for row_idx, (batch_slot_idx, cache_length) in enumerate(
            zip(batch_slot_indices, cache_lengths)
        ):
            start_pos = target_length - cache_length
            self.history_mask[batch_slot_idx].zero_()
            self.history_mask[batch_slot_idx, start_pos:] = True
            for layer_idx, (prefill_key, prefill_value) in enumerate(present_key_values):
                key, value = self._kv_layers[layer_idx]
                key[batch_slot_idx].zero_()
                value[batch_slot_idx].zero_()
                key[batch_slot_idx, :, start_pos:, :] = prefill_key[
                    row_idx, :, -cache_length:, :
                ]
                value[batch_slot_idx, :, start_pos:, :] = prefill_value[
                    row_idx, :, -cache_length:, :
                ]
        return moved_bytes

    def adopt_prefill(
        self,
        batch_slot_indices: Sequence[int],
        cache_lengths: Sequence[int],
        present_key_values: Sequence[PastKeyValue],
    ) -> None:
        """零拷贝接管当前波次左 Padding Prefill 产生的键值（Fixed Batching 路径），搬移耗
        时恒为 0。

        与 absorb_prefill 的拷贝语义相对：不分配、不复制，直接引用传入张量，仅按波次大小重
        置 capacity
        并重建 history_mask（[capacity, L_prefill], bool, contiguous）。接管后调用方应释放
        其引用，由本类独占持有。
        """
        self.capacity = len(batch_slot_indices)
        self._kv_layers = list(present_key_values)
        target_length = present_key_values[0][0].shape[2]
        self.history_mask = torch.zeros(
            (self.capacity, target_length), dtype=torch.bool, device=self.device
        )
        for batch_slot_idx, cache_length in zip(batch_slot_indices, cache_lengths):
            self.history_mask[batch_slot_idx, target_length - cache_length :] = True

    def commit_decode_step(
        self,
        attention_mask: torch.Tensor,
        present_key_values: Sequence[PastKeyValue],
    ) -> None:
        """Decode 单步后，把模型返回的 present_key_values 写回批量 Cache，并将本步 Mask 记
        为新的 history mask。

        attention_mask:     [capacity, L_new], bool, contiguous
        present_key_values: 逐层 (key, value) 均为 [capacity, H_kv, L_new, D],
        model_dtype, contiguous
        """
        self._kv_layers = list(present_key_values)
        self.history_mask = attention_mask

    def release(self, batch_slot_idx: int) -> None:
        """释放已结束请求的 batch slot：只清 mask，K/V 数据留待下次入场时覆盖。"""
        if self.history_mask is not None:
            self.history_mask[batch_slot_idx].zero_()

    def reset(self) -> None:
        """没有任何运行中请求时丢弃整块 Cache，回收显存并恢复初始 batch slot 容量。"""
        self.capacity = self._initial_capacity
        self._kv_layers = None
        self.history_mask = None

    def _allocate(self, present_key_values: Sequence[PastKeyValue], length: int) -> None:
        self._kv_layers = [
            (
                torch.zeros(
                    (self.capacity, key.shape[1], length, key.shape[3]),
                    dtype=key.dtype,
                    device=self.device,
                ),
                torch.zeros(
                    (self.capacity, key.shape[1], length, key.shape[3]),
                    dtype=key.dtype,
                    device=self.device,
                ),
            )
            for key, _ in present_key_values
        ]
        self.history_mask = torch.zeros(
            (self.capacity, length), dtype=torch.bool, device=self.device
        )

    def _grow_left(self, padding_len: int) -> int:
        assert self._kv_layers is not None and self.history_mask is not None
        moved_bytes = self.total_bytes
        for layer_idx, (key, value) in enumerate(self._kv_layers):
            kv_zeros = torch.zeros(
                (self.capacity, key.shape[1], padding_len, key.shape[3]),
                dtype=key.dtype,
                device=self.device,
            )
            self._kv_layers[layer_idx] = (
                torch.cat((kv_zeros, key), dim=2),
                torch.cat((kv_zeros, value), dim=2),
            )
        mask_zeros = torch.zeros(
            (self.capacity, padding_len), dtype=torch.bool, device=self.device
        )
        self.history_mask = torch.cat((mask_zeros, self.history_mask), dim=1)
        return moved_bytes


__all__ = ["DenseSlotCache"]
