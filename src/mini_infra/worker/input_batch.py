"""持久化有状态输入批次容器（InputBatch，归属 ④ worker data plane）。

通过有状态常驻缓冲彻底消除每步动态构造 GPU Tensor 与全量重传 block_tables：
1. 预分配成对的 CPU（CUDA 下为 pinned memory）与固定地址 GPU 静态 buffer（_CpuGpuBuffer）；
2. 按常驻并发位索引 batch_slot_idx 持久维护活跃请求的 block table，仅消费 Scheduler 下发的增量 diff
   （retired_batch_slots / new_blocks_by_slot），稳态 Decode 未跨块时 block_tables 零 H2D 拷贝；
3. 所有输入张量（input_ids / position_ids / slot_mapping / query_start_loc / context_lens /
   block_tables / logits_indices）恒定切片自固定基址的静态 GPU buffer（data_ptr() 恒定不变），
   直接满足后续 CUDA Graph 录制（capture）与重放（replay）的静态显存地址硬约束。

本模块严守 data plane 边界：只认整数物理索引（batch_slot_idx / physical_block_id / row_idx）与裸张量，
不感知 request_idx 或任何 control plane 请求对象。
"""

import ctypes
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.model.attention import RawAttentionMetadata

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于 block table 右侧补齐。
_NULL_BLOCK_ID = 0

# Token 级一维元数据单次合并 DMA 阈值（<= 4096 时整段 arena 间隙不超过 64 KB，单次 cudaMemcpyAsync 优于分片调用）。
_COALESCED_TOKEN_ARENA_THRESHOLD = 4096


class SeqInput(NamedTuple):
    """单步变长执行中单个序列的增量物理输入描述（Prefill / Chunked Prefill / Decode / 混批通用）。

    batch_slot_idx: 该活跃请求在 InputBatch 中独占的常驻并发位索引（0 <= batch_slot_idx < max_num_reqs）
    token_ids:      本步送入前向的真实新 Token 序列（无 Padding，长度 >= 1；Decode 为单元素）
    start_pos:      首 Token 的逻辑位置（前序历史已写入 physical block pool；Decode 即 cache_length）
    should_sample:  是否在末位 Token 处计算 lm_head 并采样（中间 prefill chunk 为 False）
    """

    batch_slot_idx: int
    token_ids: Sequence[int]
    start_pos: int
    should_sample: bool = True


class ModelInputs(NamedTuple):
    """单步 Paged 前向就绪的静态地址 GPU 张量切片视图（全部绑定自 InputBatch 预分配静态 buffer）。

    input_ids:         [num_tokens],   long, contiguous（静态 input_ids_gpu 前缀切片）
    position_ids:      [num_tokens],   long, contiguous（静态 positions_gpu 前缀切片）
    raw_attn_metadata: RawAttentionMetadata（全部张量字段均为静态 GPU buffer 前缀切片）
    logits_indices:    [num_sampled],  long, contiguous（静态 logits_indices_gpu 前缀切片）
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawAttentionMetadata
    logits_indices: torch.Tensor


class _CpuGpuBuffer:
    """成对预分配的 CPU（CUDA 下为 pinned memory）与固定地址 GPU 静态 long 张量缓冲。

    cpu: 驻留 Host 内存（device 为 CUDA 时启用页锁定 pin_memory=True 以支持真正异步的 DMA H2D）
    gpu: 驻留目标计算设备的常驻静态张量，生命周期内不扩容、不重分配，保证 gpu.data_ptr() 恒定不变
    """

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.is_pinned = device.type == "cuda"
        self.cpu = torch.zeros(
            shape, dtype=torch.long, device="cpu", pin_memory=self.is_pinned
        )
        self.gpu = torch.zeros(shape, dtype=torch.long, device=device)
        # 直接映射底层连续 int64 缓冲区（self.cpu 强引用保活），消除每次组装构造临时 CPU Tensor 的开销。
        self.host_view = (ctypes.c_int64 * self.cpu.numel()).from_address(
            self.cpu.data_ptr()
        )


class InputBatch:
    """PagedRunner 内部持有的持久化有状态输入批次容器（CPU pinned memory + GPU 静态 buffer）。

    不变量：
    1. 常驻槽位不变量：_slot_block_tables[batch_slot_idx] 与活跃请求在 KVCacheManager 中的逻辑块序列严格同步；
    2. 右补零不变量：对任意行 row_idx，_block_tables 的 cpu 与 gpu 缓冲在 [0, _row_num_blocks[row_idx]) 存放该行
       当前绑定请求的物理块号，且 [_row_num_blocks[row_idx], max_blocks_per_req) 恒为 0（_NULL_BLOCK_ID）；
    3. 静态基址不变量：所有 *_gpu 属性及 prepare_step 返回的切片视图的基址 data_ptr() 终生恒定不变。
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        max_blocks_per_req: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        """初始化持久化静态缓冲区与槽位追踪表。

        Args:
            max_num_reqs:       最大并发请求数上限（即 batch_slot_idx 的容量空间 [0, max_num_reqs)，
                                对应 max_running_requests），决定 context_lens / logits_indices /
                                query_start_loc（+1）及二维 block_tables 首维的预分配行数。
            max_num_tokens:     单步前向允许送入的最大展平有效 Token 总数（硬预算策略下为 token_budget，
                                否则为物理池总容量），决定 input_ids / positions / slot_mapping 的预分配长度。
            max_blocks_per_req: 单个请求最多可持有的 logical block 数量上限（当前取 num_blocks - 1；
                                TODO(online-serving): 接入在线 Serving 大物理池时，收紧为
                                min(num_blocks - 1, ceil(max_model_len / block_size))），
                                决定二维 block_tables 第二维（列宽与固定行 stride）的静态容量。
            block_size:         每个 physical block 容纳的 Token 数，用于将序列内位置 pos 映射为
                                physical slot = block_id * block_size + pos % block_size。
            device:             静态设备缓冲驻留的目标设备（CUDA 下自动启用 Host 端 pin_memory 与异步 H2D）。
        """
        if max_num_reqs < 1:
            raise ValueError("max_num_reqs 必须大于 0")
        if max_num_tokens < max_num_reqs:
            raise ValueError("max_num_tokens 不能小于 max_num_reqs")
        if max_blocks_per_req < 1:
            raise ValueError("max_blocks_per_req 必须大于 0")
        if block_size < 1:
            raise ValueError("block_size 必须大于 0")

        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.max_blocks_per_req = max_blocks_per_req
        self.block_size = block_size
        self.device = device
        self.is_non_blocking = device.type == "cuda"

        # 合并一维元数据静态 Arena：
        # [ query_start_loc (M+1) | context_lens (M) | logits_indices (M) | input_ids (T) | positions (T) | slot_mapping (T) ]
        # 既保证每个逻辑张量拥有恒定独立的静态 GPU 基址（供 CUDA Graph 绑定），又允许常规步单次合并 H2D DMA。
        self._qsl_offset = 0
        self._ctx_offset = max_num_reqs + 1
        self._logits_offset = 2 * max_num_reqs + 1
        self._input_offset = 3 * max_num_reqs + 1
        self._pos_offset = self._input_offset + max_num_tokens
        self._slot_offset = self._pos_offset + max_num_tokens
        arena_size = self._slot_offset + max_num_tokens

        self._meta_arena = _CpuGpuBuffer((arena_size,), device)
        self._block_tables = _CpuGpuBuffer((max_num_reqs, max_blocks_per_req), device)

        # 暴露固定基址的 GPU 静态张量视图（后续 CUDA Graph capture / replay 直接绑定这些静态缓冲）。
        gpu_arena = self._meta_arena.gpu
        self.query_start_loc_gpu = gpu_arena[self._qsl_offset : self._ctx_offset]
        self.context_lens_gpu = gpu_arena[self._ctx_offset : self._logits_offset]
        self.logits_indices_gpu = gpu_arena[self._logits_offset : self._input_offset]
        self.input_ids_gpu = gpu_arena[self._input_offset : self._pos_offset]
        self.positions_gpu = gpu_arena[self._pos_offset : self._slot_offset]
        self.slot_mapping_gpu = gpu_arena[self._slot_offset : arena_size]
        self.block_tables_gpu = self._block_tables.gpu

        # 常驻并发位状态（按 batch_slot_idx 索引）与二维 block_tables 行脏追踪状态（按 row_idx 索引）。
        self._slot_block_tables: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self._row_slot_idx: list[int] = [-1] * max_num_reqs
        self._row_num_blocks: list[int] = [0] * max_num_reqs
        self._zero_blocks: list[int] = [_NULL_BLOCK_ID] * max_blocks_per_req
        self.num_block_table_syncs: int = 0

    @property
    def is_pinned(self) -> bool:
        """底层 Host 缓冲区是否启用了页锁定内存（CUDA 设备下恒为 True）。"""
        return self._meta_arena.is_pinned and self._block_tables.is_pinned

    def _validate_slot_idx(self, batch_slot_idx: int) -> None:
        if batch_slot_idx < 0 or batch_slot_idx >= self.max_num_reqs:
            raise ValueError(
                f"batch_slot_idx={batch_slot_idx} 超出 InputBatch 容量 [0, {self.max_num_reqs})"
            )

    def retire_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """清理已退场请求的常驻 block table，并使持有该槽位的 GPU 行缓存失效。"""
        for batch_slot_idx in retired_batch_slots:
            self._validate_slot_idx(batch_slot_idx)
            self._slot_block_tables[batch_slot_idx].clear()
            for row_idx in range(self.max_num_reqs):
                if self._row_slot_idx[row_idx] == batch_slot_idx:
                    # 保留 _row_num_blocks[row_idx]，供后续较短请求复用该行时精确清零残留尾部列。
                    self._row_slot_idx[row_idx] = -1

    def _append_blocks(
        self, new_blocks_by_slot: Sequence[tuple[int, Sequence[int]]]
    ) -> None:
        """按增量 diff 向指定 batch_slot_idx 原地追加新分配的 physical_block_id。"""
        for batch_slot_idx, new_block_ids in new_blocks_by_slot:
            self._validate_slot_idx(batch_slot_idx)
            if not new_block_ids:
                continue
            slot_blocks = self._slot_block_tables[batch_slot_idx]
            if len(slot_blocks) + len(new_block_ids) > self.max_blocks_per_req:
                raise ValueError(
                    f"batch_slot_idx={batch_slot_idx} 块数 {len(slot_blocks) + len(new_block_ids)} "
                    f"超出 max_blocks_per_req={self.max_blocks_per_req}"
                )
            slot_blocks.extend(new_block_ids)

    def clear(self) -> None:
        """重置全部常驻并发位状态（不重新分配或清零底层 GPU 缓冲）。"""
        for slot_blocks in self._slot_block_tables:
            slot_blocks.clear()
        for row_idx in range(self.max_num_reqs):
            self._row_slot_idx[row_idx] = -1

    def _sync_block_tables(self, seq_inputs: Sequence[SeqInput]) -> int:
        """按本步序列次序增量更新二维 block_tables 缓冲并仅在存在脏行时触发 H2D 拷贝，返回本步 max_blocks。"""
        bt_view = self._block_tables.host_view
        stride = self.max_blocks_per_req
        max_blocks = 0
        dirty_row_start: int | None = None
        dirty_row_end = 0
        dirty_max_cols = 0

        for row_idx, seq in enumerate(seq_inputs):
            slot_idx = seq.batch_slot_idx
            slot_blocks = self._slot_block_tables[slot_idx]
            new_len = len(slot_blocks)
            if new_len > max_blocks:
                max_blocks = new_len

            row_base = row_idx * stride
            old_len = self._row_num_blocks[row_idx]
            if self._row_slot_idx[row_idx] == slot_idx:
                if new_len == old_len:
                    continue
                # 同一活跃请求留在原行且追加了新块：仅写入新增尾部列 [old_len, new_len)。
                bt_view[row_base + old_len : row_base + new_len] = slot_blocks[
                    old_len:new_len
                ]
                self._row_num_blocks[row_idx] = new_len
                changed_cols = new_len
            else:
                # 行切换到其他活跃请求（或原槽位退场后被新请求复用）：写入完整块表并清零多余历史列。
                if new_len > 0:
                    bt_view[row_base : row_base + new_len] = slot_blocks
                if new_len < old_len:
                    bt_view[row_base + new_len : row_base + old_len] = self._zero_blocks[
                        : old_len - new_len
                    ]
                self._row_slot_idx[row_idx] = slot_idx
                self._row_num_blocks[row_idx] = new_len
                changed_cols = new_len if new_len >= old_len else old_len

            if dirty_row_start is None:
                dirty_row_start = row_idx
            dirty_row_end = row_idx + 1
            if changed_cols > dirty_max_cols:
                dirty_max_cols = changed_cols

        if dirty_row_start is not None:
            if dirty_row_end - dirty_row_start == 1:
                # 单行脏更新（如单请求跨块或单请求新入场）：1D 连续前缀切片精确拷贝 dirty_max_cols 列。
                self._block_tables.gpu[dirty_row_start, :dirty_max_cols].copy_(
                    self._block_tables.cpu[dirty_row_start, :dirty_max_cols],
                    non_blocking=self.is_non_blocking,
                )
            else:
                # 多行脏更新：整行连续区间单次 DMA 异步拷贝，避免二维列切片退化为非连续多轮拷贝。
                self._block_tables.gpu[dirty_row_start:dirty_row_end].copy_(
                    self._block_tables.cpu[dirty_row_start:dirty_row_end],
                    non_blocking=self.is_non_blocking,
                )
            self.num_block_table_syncs += 1

        return max_blocks

    def prepare_step(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        new_blocks_by_slot: Sequence[tuple[int, Sequence[int]]] = (),
        retired_batch_slots: Sequence[int] = (),
    ) -> ModelInputs:
        """按本步 seq_inputs 组装静态 GPU 输入视图（零同步、零新张量分配）。

        - block_tables：跨步持久化，仅消费 block table 增量 diff（retired_batch_slots / new_blocks_by_slot）
          并按脏行同步，稳态未跨块时零 H2D 拷贝；
        - 其余 6 个步级一维向量（input_ids / positions / slot_mapping / query_start_loc / context_lens /
          logits_indices）：每步按本步完整值原地覆写 pinned CPU arena，再异步 H2D 至固定基址 GPU 缓冲。
        """
        if not seq_inputs:
            raise ValueError("seq_inputs 不能为空")
        num_seqs = len(seq_inputs)
        if num_seqs > self.max_num_reqs:
            raise ValueError(
                f"本步序列数 {num_seqs} 超出 InputBatch max_num_reqs={self.max_num_reqs}"
            )

        if retired_batch_slots:
            self.retire_slots(retired_batch_slots)
        if new_blocks_by_slot:
            self._append_blocks(new_blocks_by_slot)

        block_size = self.block_size
        flat_input_ids: list[int] = []
        flat_positions: list[int] = []
        flat_slots: list[int] = []
        query_start_loc: list[int] = [0]
        context_lens: list[int] = []
        logits_indices: list[int] = []
        max_query_len = 0
        num_decode_seqs = 0
        is_leading_decode = True

        for batch_slot_idx, token_ids, start_pos, should_sample in seq_inputs:
            self._validate_slot_idx(batch_slot_idx)
            query_len = len(token_ids)
            if query_len < 1 or start_pos < 0:
                raise ValueError("每个序列的 token_ids 必须非空且 start_pos >= 0")
            slot_blocks = self._slot_block_tables[batch_slot_idx]
            end_pos = start_pos + query_len
            if end_pos > len(slot_blocks) * block_size:
                raise RuntimeError(
                    f"batch_slot_idx={batch_slot_idx} 已登记块数 {len(slot_blocks)} "
                    f"不足以覆盖位置区间 [{start_pos}, {end_pos})"
                )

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
                    slot_blocks[start_pos // block_size] * block_size
                    + start_pos % block_size
                )
            else:
                flat_input_ids.extend(token_ids)
                for token_offset in range(query_len):
                    pos = start_pos + token_offset
                    flat_positions.append(pos)
                    flat_slots.append(
                        slot_blocks[pos // block_size] * block_size + pos % block_size
                    )

            query_start_loc.append(end_loc := query_start_loc[-1] + query_len)
            context_lens.append(end_pos)
            if should_sample:
                logits_indices.append(end_loc - 1)

        num_tokens = len(flat_input_ids)
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"本步总 Token 数 {num_tokens} 超出 InputBatch max_num_tokens={self.max_num_tokens}"
            )
        num_sampled = len(logits_indices)

        max_blocks = self._sync_block_tables(seq_inputs)

        # 直接通过 ctypes 视图写入页锁定 Host 缓冲区（零临时 Tensor 分配）。
        arena_view = self._meta_arena.host_view
        arena_view[self._qsl_offset : self._qsl_offset + num_seqs + 1] = query_start_loc
        arena_view[self._ctx_offset : self._ctx_offset + num_seqs] = context_lens
        if num_sampled > 0:
            arena_view[self._logits_offset : self._logits_offset + num_sampled] = (
                logits_indices
            )
        arena_view[self._input_offset : self._input_offset + num_tokens] = flat_input_ids
        arena_view[self._pos_offset : self._pos_offset + num_tokens] = flat_positions
        arena_view[self._slot_offset : self._slot_offset + num_tokens] = flat_slots

        # 常规容量下单次合并 DMA 异步上卡；超大池稀疏 Decode 下分段异步拷贝避免无效带宽消耗。
        cpu_arena = self._meta_arena.cpu
        gpu_arena = self._meta_arena.gpu
        if (
            self.max_num_tokens <= _COALESCED_TOKEN_ARENA_THRESHOLD
            or num_tokens * 4 >= self.max_num_tokens
        ):
            copy_end = self._slot_offset + num_tokens
            gpu_arena[:copy_end].copy_(
                cpu_arena[:copy_end], non_blocking=self.is_non_blocking
            )
        else:
            seq_end = self._logits_offset + num_sampled
            gpu_arena[:seq_end].copy_(
                cpu_arena[:seq_end], non_blocking=self.is_non_blocking
            )
            self.input_ids_gpu[:num_tokens].copy_(
                cpu_arena[self._input_offset : self._input_offset + num_tokens],
                non_blocking=self.is_non_blocking,
            )
            self.positions_gpu[:num_tokens].copy_(
                cpu_arena[self._pos_offset : self._pos_offset + num_tokens],
                non_blocking=self.is_non_blocking,
            )
            self.slot_mapping_gpu[:num_tokens].copy_(
                cpu_arena[self._slot_offset : self._slot_offset + num_tokens],
                non_blocking=self.is_non_blocking,
            )

        return ModelInputs(
            input_ids=self.input_ids_gpu[:num_tokens],
            position_ids=self.positions_gpu[:num_tokens],
            raw_attn_metadata=RawAttentionMetadata(
                slot_mapping=self.slot_mapping_gpu[:num_tokens],
                query_start_loc=self.query_start_loc_gpu[: num_seqs + 1],
                # [num_seqs, max_blocks]，stride=(max_blocks_per_req, 1)，末维连续且基址恒定为 block_tables_gpu.data_ptr()。
                block_tables=self.block_tables_gpu[:num_seqs, :max_blocks],
                context_lens=self.context_lens_gpu[:num_seqs],
                max_query_len=max_query_len,
                num_decode_seqs=num_decode_seqs,
            ),
            logits_indices=self.logits_indices_gpu[:num_sampled],
        )


__all__ = [
    "InputBatch",
    "SeqInput",
    "ModelInputs",
]
