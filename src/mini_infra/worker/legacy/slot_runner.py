"""连续批处理 batch slot 调度专职执行器。

负责管理基于 DenseSlotCache 的 Prefill 与增量 Decode 模型前向计算与计时。
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.config import AttentionBackendKind
from mini_infra.device import StepTimer
from mini_infra.model.legacy import (
    DenseAttentionBackend,
    PastKeyValue,
    RawDenseAttentionMetadata,
    ensure_dense_model,
    get_dense_attn_backend,
)
from mini_infra.worker.legacy.base_runner import BaseModelRunner
from mini_infra.worker.legacy.dense_slot_cache import DenseSlotCache
from mini_infra.worker.legacy.padding import left_pad_sequences
from mini_infra.worker.sampler import greedy_sample


class PrefillOutput(NamedTuple):
    """Dense Prefill 单步产出：各请求首个 Token ID 列表、逐层 present_key_values、模型耗时
    （ms）、Host 提交耗时与可选末位 Logits。

    present_key_values: 逐层 (key, value) 均为 [B, H_kv, L, D], model_dtype, contiguous
    last_logits:        [B, vocab_size], float32, cpu, contiguous
                        （should_capture_logits=False 时为 None）
    """

    next_tokens: list[int]
    present_key_values: tuple[PastKeyValue, ...]
    model_ms: float
    host_submit_ms: float = 0.0
    last_logits: torch.Tensor | None = None


class SlotDecodeOutput(NamedTuple):
    """一步 batch slot Decode 的产出：按 batch slot 索引排列的下一个 Token ID 列表、模型耗
    时与 Host 提交耗时（ms）。"""

    batch_slot_tokens: list[int]
    model_ms: float
    host_submit_ms: float = 0.0


def _prepare_decode_inputs(
    slot_cache: DenseSlotCache,
    running_batch_slot_indices: Sequence[int],
    last_tokens: Sequence[int],
    positions: Sequence[int],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 capacity 行的单步 Decode 输入（纯组装，不 sync、不计时）。

    空闲/已结束 batch slot 填 Padding 并整行 mask；先在 Host 侧组装列表再一次性传输，避免
    逐 batch slot 的小 kernel。

    Returns:
        input_ids:      [capacity, 1],            long, contiguous
        position_ids:   [capacity, 1],            long, contiguous
        attention_mask: [capacity, past_len + 1], bool, contiguous
    """
    if slot_cache.history_mask is None:
        raise RuntimeError("Cache 尚未分配，无法构造 Decode 输入")
    token_ids = [pad_token_id] * slot_cache.capacity
    pos_list = [0] * slot_cache.capacity
    is_active = [False] * slot_cache.capacity
    for batch_slot_idx, token_id, pos in zip(
        running_batch_slot_indices, last_tokens, positions
    ):
        token_ids[batch_slot_idx] = token_id
        pos_list[batch_slot_idx] = pos
        is_active[batch_slot_idx] = True
    input_ids = torch.tensor(
        token_ids, dtype=torch.long, device=slot_cache.device
    ).unsqueeze(1)
    position_ids = torch.tensor(
        pos_list, dtype=torch.long, device=slot_cache.device
    ).unsqueeze(1)
    active_mask = torch.tensor(
        is_active, dtype=torch.bool, device=slot_cache.device
    ).unsqueeze(1)
    attention_mask = torch.cat((slot_cache.history_mask, active_mask), dim=1)
    return input_ids, position_ids, attention_mask


class SlotRunner(BaseModelRunner[DenseAttentionBackend]):
    """连续批处理 batch slot 调度场景专职执行器：无状态，驱动 DenseSlotCache 完成 Prefill
    与 Decode。

    attention_backend 在构造时解析为无状态 DenseAttentionBackend 实例并实例化配对
    builder，
    每次前向在计时区内先构建 backend 专属 DenseAttentionMetadata 再透传给模型。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
    ):
        super().__init__(ensure_dense_model(model), pad_token_id, attention_backend)
        self.attn_metadata_builder = self.attn_backend.get_builder_cls()(self.dtype)

    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> DenseAttentionBackend:
        return get_dense_attn_backend(kind)

    def run_prefill_step(
        self,
        prompt_sequences: Sequence[Sequence[int]],
        *,
        should_capture_logits: bool = False,
    ) -> PrefillOutput:
        """对一批新入场请求做左 Padding Prefill，返回各请求首个 Token 列表、逐层
        present_key_values 与模型耗时。

        present_key_values: 逐层 (key, value) 均为 [B, H_kv, L, D], model_dtype,
        contiguous
        last_logits:        [B, vocab_size], float32, cpu, contiguous（未启用采集时为
                            None）
        """
        input_ids, attention_mask, position_ids, _ = left_pad_sequences(
            prompt_sequences, self.pad_token_id, self.device
        )
        with StepTimer(self.device) as timer:
            attn_metadata = self.attn_metadata_builder.build(
                RawDenseAttentionMetadata(attention_mask=attention_mask, past_len=0)
            )
            logits, present_key_values = self.model(
                input_ids,
                position_ids=position_ids,
                attn_metadata=attn_metadata,
                attn_backend=self.attn_backend,
            )
            next_token, last_logits = greedy_sample(logits)
        captured_logits = (
            last_logits.to(device="cpu", dtype=torch.float32, copy=True)
            if should_capture_logits
            else None
        )
        return PrefillOutput(
            next_tokens=next_token.squeeze(-1).tolist(),
            present_key_values=tuple(present_key_values),
            model_ms=timer.elapsed_ms,
            host_submit_ms=timer.host_submit_ms,
            last_logits=captured_logits,
        )

    def prepare_decode_inputs(
        self,
        dense_slot_cache: DenseSlotCache,
        running_batch_slot_indices: Sequence[int],
        last_tokens: Sequence[int],
        positions: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造单步 Decode 输入（纯组装，不 sync、不计时，供 engine 在测量区间边界自行计
        时）。

        Returns:
            input_ids:      [capacity, 1],            long, contiguous
            position_ids:   [capacity, 1],            long, contiguous
            attention_mask: [capacity, past_len + 1], bool, contiguous
        """
        return _prepare_decode_inputs(
            slot_cache=dense_slot_cache,
            running_batch_slot_indices=running_batch_slot_indices,
            last_tokens=last_tokens,
            positions=positions,
            pad_token_id=self.pad_token_id,
        )

    def run_decode_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        dense_slot_cache: DenseSlotCache,
    ) -> SlotDecodeOutput:
        """执行一步 Decode 前向与采样，并把新 KV 与本步 attention_mask 写回 batch slot。

        input_ids:      [capacity, 1],            long, contiguous
        attention_mask: [capacity, past_len + 1], bool, contiguous
        position_ids:   [capacity, 1],            long, contiguous
        """
        with StepTimer(self.device) as timer:
            attn_metadata = self.attn_metadata_builder.build(
                RawDenseAttentionMetadata(
                    attention_mask=attention_mask,
                    past_len=dense_slot_cache.length,
                )
            )
            logits, present_key_values = self.model(
                input_ids,
                position_ids=position_ids,
                attn_metadata=attn_metadata,
                attn_backend=self.attn_backend,
                past_key_values=dense_slot_cache.past_key_values,
            )
            next_token, _ = greedy_sample(logits)
        dense_slot_cache.commit_decode_step(attention_mask, present_key_values)
        return SlotDecodeOutput(
            batch_slot_tokens=next_token.squeeze(-1).tolist(),
            model_ms=timer.elapsed_ms,
            host_submit_ms=timer.host_submit_ms,
        )


__all__ = [
    "PrefillOutput",
    "SlotDecodeOutput",
    "SlotRunner",
]
