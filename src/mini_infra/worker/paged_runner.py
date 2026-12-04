"""Paged KV Cache 专职执行器：统一承载 Prefill、Chunked Prefill、Decode 及混批的单次 H2D 组装与前向执行。

只认 physical_block_id 与裸张量（block table 由 control plane 以 Sequence[int] 下发），
不感知 request_id / 调度状态；新 K/V 在模型层按 slot_mapping 就地写入 physical block pool。
Runner 只组装 backend 无关的 RawAttentionMetadata，backend 专属 metadata 交由
attn_backend.get_builder_cls() 给出的 AttentionMetadataBuilder 构建。
"""

import time
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.device import StepTimer, synchronize
from mini_infra.model.attention import (
    AttentionBackend,
    AttentionBackendKind,
    RawAttentionMetadata,
    get_attn_backend,
)
from mini_infra.worker.base_runner import BaseModelRunner
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.sampler import greedy_sample

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于 block table 右侧补齐。
_NULL_BLOCK_ID = 0


class PagedSeqInput(NamedTuple):
    """单步变长执行中单个序列的纯物理输入描述（Prefill / Chunked Prefill / Decode / 混批通用）。

    token_ids:     本步送入前向的真实 Token 序列（无 Padding，长度 >= 1；Decode 为单元素）
    start_pos:     首 Token 的逻辑位置（前序历史已写入 physical block pool；Decode 即 cache_length）
    block_table:   该序列的 physical_block_id 序列（须已覆盖 start_pos + len(token_ids)）
    should_sample: 是否在末位 Token 处计算 lm_head 并采样（中间 prefill chunk 为 False）
    """

    token_ids: Sequence[int]
    start_pos: int
    block_table: Sequence[int]
    should_sample: bool = True


class PagedStepInputs(NamedTuple):
    """单步 Paged 前向已单次 H2D 上卡的打包输入（全部切片均为 contiguous 视图）。

    input_ids:         [1, num_tokens], long, contiguous
    position_ids:      [1, num_tokens], long, contiguous
    raw_attn_metadata: RawAttentionMetadata（backend 专属 metadata 由前向时的 builder 构建）
    logits_indices:    [num_sampled],   long, contiguous；需要计算 lm_head 并采样的 Token 位置索引
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawAttentionMetadata
    logits_indices: torch.Tensor


class PagedStepOutput(NamedTuple):
    """单步 Paged 执行的产出（Prefill / Chunked Prefill / Decode / 混批共用）。

    next_tokens:     按 logits_indices 次序采样的下一个 Token ID 列表（长度为 num_sampled）
    model_ms:        模型前向 + 就地写池 + 采样耗时（ms）
    prepare_ms:      Host 侧变长元数据组装 + 单次 H2D 耗时（ms）
    captured_logits: [num_sampled, vocab_size], float32, cpu, contiguous（未启用采集时为 None）
    """

    next_tokens: list[int]
    model_ms: float
    prepare_ms: float
    captured_logits: torch.Tensor | None = None


class PagedRunner(BaseModelRunner[AttentionBackend]):
    """Paged KV Cache 场景专职执行器：持有 physical block pool 生命周期，统一驱动任意变长混批前向。

    - attention_backend 在构造时解析为无状态 AttentionBackend 实例，并按 block_size 与模型 dtype
      实例化配对的 attention metadata builder；
    - physical block pool（PagedBlockCache）由 initialize_kv_cache(num_blocks) 在 data plane 分配并私有持有，
      Engine 只下发块数等配置、不接触任何物理张量；
    - 单一入口 execute_model(seq_inputs) 统一承接 Prefill、Chunked Prefill、Decode 及 P+D 混批。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        block_size: int,
        pad_token_id: int = 0,
        attention_backend: AttentionBackendKind = "eager",
    ):
        super().__init__(model, pad_token_id, attention_backend)
        self.block_size = block_size
        self.attn_metadata_builder = self.attn_backend.get_builder_cls()(
            block_size, self.dtype
        )
        self._block_cache: PagedBlockCache | None = None

    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> AttentionBackend:
        return get_attn_backend(kind)

    def initialize_kv_cache(self, num_blocks: int) -> PagedBlockPoolSpec:
        """按上层下发的物理块数分配并持有 physical block pool，返回不含张量的纯元数据规格。

        物理张量生命周期归 Runner，Engine 仅持返回的 PagedBlockPoolSpec 做显存计量，
        运行期无需经 Runner 查询池属性。
        """
        config = self.model.config  # type: ignore[attr-defined]
        self._block_cache = PagedBlockCache(
            num_layers=config.num_hidden_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        return self._block_cache.spec

    def _require_block_cache(self) -> PagedBlockCache:
        """返回私有持有的 physical block pool（内部前向用；外部仅限 Test-only 验证落盘 K/V）。"""
        if self._block_cache is None:
            raise RuntimeError(
                "physical block pool 尚未初始化，请先调用 initialize_kv_cache(num_blocks)"
            )
        return self._block_cache

    def prepare_step_inputs(self, seq_inputs: Sequence[PagedSeqInput]) -> PagedStepInputs:
        """Host 侧批量组装单步变长输入并单次 H2D 上卡（不 sync、不计时）。

        统一承接 Prefill（q_len > 1）、Chunked Prefill、Decode（q_len == 1）及任意混批：
        统计前导单 Token 序列数 num_decode_seqs，供下游 attention backend 将前半段 Decode 与后半段
        Varlen Prefill 零拷贝分流至各自快路径。
        """
        block_size = self.block_size
        num_seqs = len(seq_inputs)
        max_blocks = max(len(seq.block_table) for seq in seq_inputs)
        flat_input_ids: list[int] = []
        flat_positions: list[int] = []
        flat_slots: list[int] = []
        query_start_loc: list[int] = [0]
        context_lens: list[int] = []
        logits_indices: list[int] = []
        flat_block_tables: list[int] = []
        max_query_len = 0
        num_decode_seqs = 0
        is_leading_decode = True

        for token_ids, start_pos, block_table, should_sample in seq_inputs:
            query_len = len(token_ids)
            if query_len > max_query_len:
                max_query_len = query_len
            if is_leading_decode and query_len == 1:
                num_decode_seqs += 1
            else:
                is_leading_decode = False
            if query_len == 1:
                flat_input_ids.append(token_ids[0])
                flat_positions.append(start_pos)
                flat_slots.append(
                    block_table[start_pos // block_size] * block_size
                    + start_pos % block_size
                )
            else:
                flat_input_ids.extend(token_ids)
                for token_offset in range(query_len):
                    pos = start_pos + token_offset
                    flat_positions.append(pos)
                    flat_slots.append(
                        block_table[pos // block_size] * block_size + pos % block_size
                    )
            end_loc = query_start_loc[-1] + query_len
            query_start_loc.append(end_loc)
            context_lens.append(start_pos + query_len)
            if should_sample:
                logits_indices.append(end_loc - 1)
            flat_block_tables.extend(block_table)
            if len(block_table) < max_blocks:
                flat_block_tables.extend(
                    [_NULL_BLOCK_ID] * (max_blocks - len(block_table))
                )

        return self._pack_step_inputs(
            flat_input_ids=flat_input_ids,
            flat_positions=flat_positions,
            flat_slots=flat_slots,
            query_start_loc=query_start_loc,
            context_lens=context_lens,
            logits_indices=logits_indices,
            flat_block_tables=flat_block_tables,
            num_seqs=num_seqs,
            max_blocks=max_blocks,
            max_query_len=max_query_len,
            num_decode_seqs=num_decode_seqs,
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
        num_decode_seqs: int,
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

        return PagedStepInputs(
            input_ids=input_ids,
            position_ids=position_ids,
            raw_attn_metadata=RawAttentionMetadata(
                slot_mapping=slot_mapping,
                query_start_loc=query_start_tensor,
                block_tables=block_tables_tensor,
                context_lens=context_lens_tensor,
                max_query_len=max_query_len,
                num_decode_seqs=num_decode_seqs,
            ),
            logits_indices=logits_indices_tensor,
        )

    def run_forward(self, inputs: PagedStepInputs) -> torch.Tensor:
        """构建 backend 专属 metadata 并执行单步 Paged 前向（层内就地写池），返回待采样位 Logits。

        Returns: [num_sampled, vocab_size], model_dtype, contiguous（按 logits_indices 次序）
        """
        return self.model.forward_paged(  # type: ignore[operator]
            inputs.input_ids,
            position_ids=inputs.position_ids,
            attn_metadata=self.attn_metadata_builder.build(inputs.raw_attn_metadata),
            attn_backend=self.attn_backend,
            kv_pools=self._require_block_cache().kv_pools,
            logits_indices=inputs.logits_indices,
        )

    def execute_model(
        self,
        seq_inputs: Sequence[PagedSeqInput],
        *,
        should_capture_logits: bool = False,
    ) -> PagedStepOutput:
        """统一单步执行入口：组装输入、前向写池与按需采样。

        同一 batch 内可任意混合 Prefill（q_len > 1）、Chunked Prefill 与 Decode（q_len == 1）；
        prepare_ms 覆盖 Host 侧变长组装 + 单次 H2D，model_ms 覆盖 backend metadata 构建、前向与采样。
        """
        synchronize(self.device)
        prepare_start = time.perf_counter()
        step_inputs = self.prepare_step_inputs(seq_inputs)
        synchronize(self.device)
        prepare_ms = (time.perf_counter() - prepare_start) * 1000.0

        with StepTimer(self.device) as timer:
            logits = self.run_forward(step_inputs)
            next_token, sampled_logits = greedy_sample(logits)
        captured_logits = (
            sampled_logits.to(device="cpu", dtype=torch.float32, copy=True)
            if should_capture_logits
            else None
        )
        return PagedStepOutput(
            next_tokens=next_token.squeeze(-1).tolist(),
            model_ms=timer.elapsed_ms,
            prepare_ms=prepare_ms,
            captured_logits=captured_logits,
        )


__all__ = [
    "PagedRunner",
    "PagedSeqInput",
    "PagedStepInputs",
    "PagedStepOutput",
]
