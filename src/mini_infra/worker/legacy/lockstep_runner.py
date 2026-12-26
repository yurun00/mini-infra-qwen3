"""齐步（Lockstep）场景专职执行器与批次数据容器。

负责管理静态齐步批次（所有请求同时开始与推进）的 GPU 输入组装、单步推理与下一步输入迭代。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from mini_infra.config import AttentionBackendKind
from mini_infra.model.legacy import (
    DenseAttentionBackend,
    PastKeyValue,
    RawDenseAttentionMetadata,
    ensure_dense_model,
    get_dense_attn_backend,
)
from mini_infra.worker.legacy.base_runner import BaseModelRunner
from mini_infra.worker.legacy.padding import left_pad_sequences
from mini_infra.worker.sampler import greedy_sample


class LockstepOutput(NamedTuple):
    """齐步（Lockstep）单步推理产出：下一个 Token ID 列表与可选 Logits。"""

    next_tokens: list[int]
    last_logits: torch.Tensor | None = None


def _prepare_prefill_inputs(
    token_sequences: Sequence[Sequence[int]],
    has_uniform_prompt_len: bool,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """构建 Prefill 阶段直接喂给模型的初始输入张量（内部物理张量辅助函数）。

    Returns:
        input_ids:      [B, L], long, contiguous
        attention_mask: [B, L], bool, contiguous
        position_ids:   [B, L], long, contiguous / expand 视图
        prompt_lengths: [B],    long, contiguous
    """
    if has_uniform_prompt_len:
        input_ids_tensor = torch.as_tensor(
            token_sequences, dtype=torch.long, device=device
        )
        if input_ids_tensor.ndim == 1:
            input_ids_tensor = input_ids_tensor.unsqueeze(0)
        batch_size, padded_prompt_length = input_ids_tensor.shape
        attention_mask = torch.ones(
            (batch_size, padded_prompt_length), dtype=torch.bool, device=device
        )
        position_ids = (
            torch.arange(padded_prompt_length, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        prompt_lengths = torch.full(
            (batch_size,), padded_prompt_length, dtype=torch.long, device=device
        )
        return input_ids_tensor, attention_mask, position_ids, prompt_lengths

    return left_pad_sequences(token_sequences, pad_token_id, device)


@dataclass
class LockstepInputBatch:
    """管理一次齐步（Lockstep）生成期间 GPU 侧的输入张量与 KV Cache 容器。"""

    device: torch.device
    pad_token_id: int
    padded_prompt_length: int
    prompt_lengths: list[int]
    curr_input_ids: torch.Tensor
    curr_position_ids: torch.Tensor
    attention_mask: torch.Tensor
    full_input_ids: torch.Tensor | None = None
    full_position_ids: torch.Tensor | None = None
    past_key_values: tuple[PastKeyValue, ...] | None = None

    def get_model_inputs(
        self, use_cache: bool
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[PastKeyValue, ...] | None,
    ]:
        """获取当前前向所需的 (input_ids, attention_mask, position_ids, past_key_values)。

        Returns:
            model_input:    [B, query_len],            long, contiguous
            attention_mask: [B, past_len + query_len], bool, contiguous
            position_ids:   [B, query_len],            long, contiguous / expand 视图
            past_kvs:       逐层 [B, H_kv, past_len, D], model_dtype, contiguous（无 Cache
                            时为 None）
        """
        model_input = self.curr_input_ids if use_cache else self.full_input_ids
        position_ids = self.curr_position_ids if use_cache else self.full_position_ids
        past_kvs = self.past_key_values if use_cache else None
        assert model_input is not None and position_ids is not None
        return model_input, self.attention_mask, position_ids, past_kvs

    def update_kv_cache(self, present_key_values: Sequence[PastKeyValue]) -> None:
        """更新当前逐层历史键值张量。"""
        self.past_key_values = tuple(present_key_values)

    @property
    def cache_bytes(self) -> int:
        if self.past_key_values is None:
            return 0
        return sum(
            (key.numel() + value.numel()) * key.element_size()
            for key, value in self.past_key_values
        )


class LockstepRunner(BaseModelRunner[DenseAttentionBackend]):
    """齐步（Lockstep）场景专职执行器：无状态，驱动 LockstepInputBatch 完成单步推理与输入
    张量迭代。

    attention_backend 在构造时解析为无状态 DenseAttentionBackend 实例并实例化配对
    builder，
    每次前向先构建 backend 专属 DenseAttentionMetadata 再透传给模型。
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

    def init_input_batch(
        self,
        token_sequences: Sequence[Sequence[int]],
        has_uniform_prompt_len: bool,
        use_cache: bool,
    ) -> LockstepInputBatch:
        """构建并初始化一个齐步批次的 GPU 输入张量容器与 Cache 状态。"""
        input_ids_tensor, attention_mask, position_ids, prompt_lengths = (
            _prepare_prefill_inputs(
                token_sequences,
                has_uniform_prompt_len,
                self.pad_token_id,
                self.device,
            )
        )
        return LockstepInputBatch(
            device=self.device,
            pad_token_id=self.pad_token_id,
            padded_prompt_length=input_ids_tensor.shape[1],
            prompt_lengths=prompt_lengths.tolist(),
            curr_input_ids=input_ids_tensor,
            curr_position_ids=position_ids,
            attention_mask=attention_mask,
            full_input_ids=input_ids_tensor if not use_cache else None,
            full_position_ids=position_ids if not use_cache else None,
            past_key_values=None,
        )

    def step(
        self,
        batch: LockstepInputBatch,
        should_capture_logits: bool = False,
        use_cache: bool = True,
    ) -> LockstepOutput:
        """执行单步齐步前向推理：读取 batch 张量、执行前向、就地更新 batch.past_key_values
        并返回采样 Token。"""
        model_input, attention_mask, position_ids, past_kvs = batch.get_model_inputs(
            use_cache
        )
        past_len = 0 if past_kvs is None else past_kvs[0][0].shape[2]
        attn_metadata = self.attn_metadata_builder.build(
            RawDenseAttentionMetadata(attention_mask=attention_mask, past_len=past_len)
        )
        logits, present_key_values = self.model(
            model_input,
            position_ids=position_ids,
            attn_metadata=attn_metadata,
            attn_backend=self.attn_backend,
            past_key_values=past_kvs,
        )
        next_token, last_logits = greedy_sample(logits)
        if use_cache:
            batch.update_kv_cache(present_key_values)
        next_tokens = next_token.squeeze(-1).tolist()
        last_logits_out = last_logits if should_capture_logits else None
        return LockstepOutput(next_tokens=next_tokens, last_logits=last_logits_out)

    def prepare_next_inputs(
        self,
        batch: LockstepInputBatch,
        is_active: Sequence[bool],
        next_positions: Sequence[int],
        next_tokens: Sequence[int],
        use_cache: bool = True,
    ) -> None:
        """根据当前各 batch slot 活跃状态与生成结果，为齐步批次准备下一步的模型输入张量。

        更新后 batch.attention_mask 形状为 [B, S_prev + 1]（bool, contiguous）；
        use_cache=True 时 curr_input_ids / curr_position_ids 为 [B, 1]（long,
        contiguous），
        use_cache=False 时 full_input_ids / full_position_ids 为 [B, S_prev + 1]（long,
        contiguous）。
        """
        active_mask = torch.tensor(
            is_active, dtype=torch.bool, device=self.device
        ).unsqueeze(1)
        step_tokens = torch.tensor(
            next_tokens, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        pos_tensor = torch.tensor(
            next_positions, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        pad_tensor = torch.full_like(step_tokens, self.pad_token_id)
        zero_pos = torch.zeros_like(pos_tensor)

        masked_tokens = torch.where(active_mask, step_tokens, pad_tensor)
        masked_pos = torch.where(active_mask, pos_tensor, zero_pos)

        batch.attention_mask = torch.cat((batch.attention_mask, active_mask), dim=1)
        if use_cache:
            batch.curr_input_ids = masked_tokens
            batch.curr_position_ids = masked_pos
        else:
            assert (
                batch.full_input_ids is not None and batch.full_position_ids is not None
            )
            batch.full_input_ids = torch.cat((batch.full_input_ids, masked_tokens), dim=1)
            batch.full_position_ids = torch.cat(
                (batch.full_position_ids, masked_pos), dim=1
            )


__all__ = [
    "LockstepInputBatch",
    "LockstepOutput",
    "LockstepRunner",
]
