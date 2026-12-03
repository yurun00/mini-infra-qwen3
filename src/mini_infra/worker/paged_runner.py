"""Paged KV Cache 专职执行器：统一承载 Prefill、Chunked Prefill 与 Decode 的单次 H2D 组装及前向执行。

只认 physical_block_id 与裸张量（block table 由 control plane 以 Sequence[Sequence[int]] 下发），
不感知 request_id / 调度状态；新 K/V 在模型层按 slot_mapping 就地写入 physical block pool。
Runner 只组装 backend 无关的 RawPagedAttentionMetadata，backend 专属 metadata 交由
attn_backend.get_builder_cls() 给出的 PagedAttentionMetadataBuilder 构建（对标 vLLM V1 AttentionMetadataBuilder）。
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.device import StepTimer
from mini_infra.model.attention import (
    AttentionBackendKind,
    PagedAttentionBackend,
    RawPagedAttentionMetadata,
    get_paged_attn_backend,
)
from mini_infra.worker.base_runner import BaseModelRunner
from mini_infra.worker.paged_block_cache import PagedBlockCache, PagedBlockPoolSpec
from mini_infra.worker.sampler import greedy_sample

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于 block table 右侧补齐。
_NULL_BLOCK_ID = 0


class PagedStepInputs(NamedTuple):
    """单步 Paged 前向已单次 H2D 上卡的打包输入（全部切片均为 contiguous 视图）。

    input_ids:            [1, num_tokens], long, contiguous
    position_ids:         [1, num_tokens], long, contiguous
    raw_attn_metadata: RawPagedAttentionMetadata（backend 专属 metadata 由前向时的 builder 构建）
    logits_indices:       [num_sampled],   long, contiguous；需要计算 lm_head 并采样的 Token 位置索引
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawPagedAttentionMetadata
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
    """Paged KV Cache 场景专职执行器：持有 physical block pool 生命周期，统一驱动 Prefill / Chunked Prefill / Decode。

    - attention_backend 在构造时解析为无状态 PagedAttentionBackend 实例（对标 vLLM GPUModelRunner 持有
      attention backend），并按 block_size 与模型 dtype 实例化配对的 attention metadata builder；
    - physical block pool（PagedBlockCache）由 initialize_kv_cache(num_blocks) 在 data plane 分配并私有持有
      （对标 vLLM V1 GPUModelRunner.initialize_kv_cache），Engine 只下发块数等配置、不接触任何物理张量；
    - 每次前向先由 builder 构建专属 metadata，再经 attn_metadata= / attn_backend= / kv_pools= 透传给模型。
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

    def _resolve_attn_backend(self, kind: AttentionBackendKind) -> PagedAttentionBackend:
        return get_paged_attn_backend(kind)

    def initialize_kv_cache(self, num_blocks: int) -> PagedBlockPoolSpec:
        """按上层下发的物理块数分配并持有 physical block pool，返回不含张量的纯元数据规格。

        对标 vLLM V1 GPUModelRunner.initialize_kv_cache：物理张量生命周期归 Runner，
        Engine 仅持返回的 PagedBlockPoolSpec 做显存计量，运行期无需经 Runner 查询池属性。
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

    def prepare_prefill_inputs(
        self,
        chunk_token_ids: Sequence[Sequence[int]],
        start_positions: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        *,
        should_sample: Sequence[bool] | None = None,
    ) -> PagedStepInputs:
        """Host 侧批量组装一批 Prompt / chunk 的扁平输入并单次 H2D 上卡（不 sync、不计时）。

        chunk_token_ids[i]: 请求 i 本步送入前向的真实 Token 序列（无 Padding，长度 >= 1）
        start_positions[i]: 请求 i 本步首 Token 的逻辑位置（前序历史已写入 physical block pool）
        block_tables[i]:    请求 i 的 physical_block_id 列表（须已覆盖 start_positions[i] + len(chunk)）
        should_sample:      各请求是否需要采样末位 Token（None 时全部采样；Chunked Prefill 传 is_last 列表）
        """
        block_size = self.block_size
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
    ) -> PagedStepInputs:
        """Host 侧批量组装单步 Decode 输入并单次 H2D 上卡（每个活跃请求恰 1 个 Token，全部采样）。"""
        block_size = self.block_size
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

        return PagedStepInputs(
            input_ids=input_ids,
            position_ids=position_ids,
            raw_attn_metadata=RawPagedAttentionMetadata(
                slot_mapping=slot_mapping,
                query_start_loc=query_start_tensor,
                block_tables=block_tables_tensor,
                context_lens=context_lens_tensor,
                max_query_len=max_query_len,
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

    def run_step(
        self,
        inputs: PagedStepInputs,
        *,
        should_capture_logits: bool = False,
    ) -> PagedStepOutput:
        """执行单步 Paged 前向（模型层内就地写入 physical block pool）与按需采样。

        backend 专属 metadata 的构建计入 model_ms（与重构前 eager 首层懒物化 attn_bias 的计时口径一致）。
        """
        with StepTimer(self.device) as timer:
            logits = self.run_forward(inputs)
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
