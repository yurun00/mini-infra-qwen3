"""Paged KV Cache 专职执行器：统一承载 Prefill、Chunked Prefill 与 Decode 的单次 H2D 组装及前向执行。

只认 physical_block_id 与裸张量（block table 由 control plane 以 Sequence[Sequence[int]] 下发），
不感知 request_id / 调度状态；新 K/V 在模型层按 slot_mapping 就地写入 physical block pool。
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.device import StepTimer
from mini_infra.model.attention import (
    AttentionBackendKind,
    PagedAttentionBackend,
    get_paged_attn_backend,
)
from mini_infra.model.qwen3 import PagedAttentionMetadata
from mini_infra.worker.base_runner import BaseModelRunner
from mini_infra.worker.paged_block_cache import PagedBlockCache
from mini_infra.worker.sampler import greedy_sample

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于 block table 右侧补齐。
_NULL_BLOCK_ID = 0


class PagedStepInputs(NamedTuple):
    """单步 Paged 前向已单次 H2D 上卡的打包输入（全部切片均为 contiguous 视图）。

    input_ids:      [1, num_tokens], long, contiguous
    position_ids:   [1, num_tokens], long, contiguous
    metadata:       PagedAttentionMetadata（kv_pools 由 run_step 在前向前组装）
    logits_indices: [num_sampled],   long, contiguous；需要计算 lm_head 并采样的 Token 位置索引
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    metadata: PagedAttentionMetadata
    logits_indices: torch.Tensor


class PagedStepOutput(NamedTuple):
    """单步 Paged 前向的产出（Prefill / Chunked Prefill / Decode 共用）。

    next_tokens:     按 logits_indices 次序采样的下一个 Token ID 列表（长度为 num_sampled）
    model_ms:        模型前向 + 就地写池 + 采样耗时（ms）
    captured_logits: [num_sampled, vocab_size], float32, cpu, contiguous（未启用采集时为 None）
    """

    next_tokens: list[int]
    model_ms: float
    captured_logits: torch.Tensor | None = None


class PagedRunner(BaseModelRunner[PagedAttentionBackend]):
    """Paged KV Cache 场景专职执行器：无状态，统一驱动 Prefill / Chunked Prefill / Decode。

    attention_backend 在构造时解析为无状态 PagedAttentionBackend 实例（对标 vLLM GPUModelRunner 持有
    attention backend），每次模型前向经 attn_backend= 透传给模型，模型本身不感知 backend 选择来源。
    """

    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> PagedAttentionBackend:
        return get_paged_attn_backend(kind)

    def prepare_prefill_inputs(
        self,
        chunk_token_ids: Sequence[Sequence[int]],
        start_positions: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        block_size: int,
        *,
        should_sample: Sequence[bool] | None = None,
    ) -> PagedStepInputs:
        """Host 侧批量组装一批 Prompt / chunk 的扁平输入并单次 H2D 上卡（不 sync、不计时）。

        chunk_token_ids[i]: 请求 i 本步送入前向的真实 Token 序列（无 Padding，长度 >= 1）
        start_positions[i]: 请求 i 本步首 Token 的逻辑位置（前序历史已写入 physical block pool）
        block_tables[i]:    请求 i 的 physical_block_id 列表（须已覆盖 start_positions[i] + len(chunk)）
        should_sample:      各请求是否需要采样末位 Token（None 时全部采样；Chunked Prefill 传 is_last 列表）
        """
        max_blocks = max(len(table) for table in block_tables)
        flat_input_ids: list[int] = []
        flat_positions: list[int] = []
        flat_slots: list[int] = []
        query_start_loc: list[int] = [0]
        context_lens: list[int] = []
        logits_indices: list[int] = []
        flat_block_tables: list[int] = []
        max_query_len = 0

        for seq_idx, (token_ids, start, table) in enumerate(
            zip(chunk_token_ids, start_positions, block_tables)
        ):
            chunk_len = len(token_ids)
            if chunk_len > max_query_len:
                max_query_len = chunk_len
            flat_input_ids.extend(token_ids)
            for token_offset in range(chunk_len):
                pos = start + token_offset
                flat_positions.append(pos)
                flat_slots.append(
                    table[pos // block_size] * block_size + pos % block_size
                )
            end_loc = query_start_loc[-1] + chunk_len
            query_start_loc.append(end_loc)
            context_lens.append(start + chunk_len)
            if should_sample is None or should_sample[seq_idx]:
                logits_indices.append(end_loc - 1)
            flat_block_tables.extend(table)
            if len(table) < max_blocks:
                flat_block_tables.extend([_NULL_BLOCK_ID] * (max_blocks - len(table)))

        return self._pack_step_inputs(
            flat_input_ids=flat_input_ids,
            flat_positions=flat_positions,
            flat_slots=flat_slots,
            query_start_loc=query_start_loc,
            context_lens=context_lens,
            logits_indices=logits_indices,
            flat_block_tables=flat_block_tables,
            num_seqs=len(chunk_token_ids),
            max_blocks=max_blocks,
            max_query_len=max_query_len,
        )

    def prepare_decode_inputs(
        self,
        block_tables: Sequence[Sequence[int]],
        last_tokens: Sequence[int],
        positions: Sequence[int],
        block_size: int,
    ) -> PagedStepInputs:
        """Host 侧批量组装单步 Decode 输入并单次 H2D 上卡（每个活跃请求恰 1 个 Token，全部采样）。"""
        num_seqs = len(block_tables)
        max_blocks = max(len(table) for table in block_tables)
        flat_slots = [
            table[pos // block_size] * block_size + pos % block_size
            for table, pos in zip(block_tables, positions)
        ]
        context_lens = [pos + 1 for pos in positions]
        flat_block_tables: list[int] = []
        for table in block_tables:
            flat_block_tables.extend(table)
            if len(table) < max_blocks:
                flat_block_tables.extend([_NULL_BLOCK_ID] * (max_blocks - len(table)))

        return self._pack_step_inputs(
            flat_input_ids=last_tokens,
            flat_positions=positions,
            flat_slots=flat_slots,
            query_start_loc=range(num_seqs + 1),
            context_lens=context_lens,
            logits_indices=range(num_seqs),
            flat_block_tables=flat_block_tables,
            num_seqs=num_seqs,
            max_blocks=max_blocks,
            max_query_len=1,
        )

    def _pack_step_inputs(
        self,
        *,
        flat_input_ids: Sequence[int],
        flat_positions: Sequence[int],
        flat_slots: Sequence[int],
        query_start_loc: Sequence[int],
        context_lens: Sequence[int],
        logits_indices: Sequence[int],
        flat_block_tables: Sequence[int],
        num_seqs: int,
        max_blocks: int,
        max_query_len: int,
    ) -> PagedStepInputs:
        """将全部整数元数据拍平为一维连续 long 张量单次 H2D 上卡，再零拷贝切出 contiguous 视图。"""
        num_tokens = len(flat_input_ids)
        num_sampled = len(logits_indices)
        packed = torch.tensor(
            [
                *flat_input_ids,
                *flat_positions,
                *flat_slots,
                *query_start_loc,
                *context_lens,
                *logits_indices,
                *flat_block_tables,
            ],
            dtype=torch.long,
            device=self.device,
        )
        offset = 0
        input_ids = packed[offset : (offset := offset + num_tokens)].view(1, num_tokens)
        position_ids = packed[offset : (offset := offset + num_tokens)].view(
            1, num_tokens
        )
        slot_mapping = packed[offset : (offset := offset + num_tokens)]
        query_start_tensor = packed[offset : (offset := offset + num_seqs + 1)]
        context_lens_tensor = packed[offset : (offset := offset + num_seqs)]
        logits_indices_tensor = packed[offset : (offset := offset + num_sampled)]
        block_tables_tensor = packed[offset:].view(num_seqs, max_blocks)

        metadata = PagedAttentionMetadata(
            slot_mapping=slot_mapping,
            query_start_loc=query_start_tensor,
            max_query_len=max_query_len,
            block_tables=block_tables_tensor,
            context_lens=context_lens_tensor,
        )
        return PagedStepInputs(
            input_ids=input_ids,
            position_ids=position_ids,
            metadata=metadata,
            logits_indices=logits_indices_tensor,
        )

    def run_step(
        self,
        inputs: PagedStepInputs,
        block_cache: PagedBlockCache,
        *,
        should_capture_logits: bool = False,
    ) -> PagedStepOutput:
        """执行单步 Paged 前向（模型层内就地写入 physical block pool）与按需采样。"""
        with StepTimer(self.device) as timer:
            attn_metadata = inputs.metadata._replace(kv_pools=tuple(block_cache.kv_pools))
            logits, _ = self.model(
                inputs.input_ids,
                position_ids=inputs.position_ids,
                attn_metadata=attn_metadata,
                attn_backend=self.attn_backend,
                logits_indices=inputs.logits_indices,
            )
            next_token, sampled_logits = greedy_sample(logits)
        captured_logits = (
            sampled_logits.to(device="cpu", dtype=torch.float32, copy=True)
            if should_capture_logits
            else None
        )
        return PagedStepOutput(
            next_tokens=next_token.squeeze(-1).tolist(),
            model_ms=timer.elapsed_ms,
            captured_logits=captured_logits,
        )


__all__ = [
    "PagedRunner",
    "PagedStepInputs",
    "PagedStepOutput",
]
