"""持久化有状态输入批次容器（InputBatch，归属 ④ worker data plane）。

通过「常驻 batch slot 块表 + 按需 GPU gather」设计，彻底消除每步动态构造 GPU Tensor、
全量重传 block_tables 以及退场左移/行搬移状态机：
1. 预分配成对的 CPU（CUDA 下为 pinned memory）与固定地址 GPU 静态 buffer（_CpuGpuBuffer）；
2. 按常驻并发位 batch_slot_idx 永久定址维护 _slot_block_tables（请求自入场至退场槽位号终生不变，
   退场零行搬移、稳态 Decode 零 H2D）；仅在序列集合变动或跨块追加时，用随一维元数据合并上卡的
   batch_slots 在 GPU 显存内做一次极轻量的 index_select 汇聚至紧凑静态缓冲 block_tables_gpu；
3. 所有输入张量（input_ids / position_ids / slot_mapping / query_start_loc / context_lens /
   block_tables / logits_indices）恒定切片自固定基址的静态 GPU buffer（data_ptr() 恒定不变），
   直接满足后续 CUDA Graph 录制（capture）与重放（replay）的静态显存地址硬约束。

本模块严守 data plane 边界：只认整数物理索引（batch_slot_idx / physical_block_id）与裸张量，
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
    1. 常驻槽位定址不变量：_slot_block_tables 以 batch_slot_idx 为固定行号，活跃请求在位期间行号永不改变，
       仅在入场或跨块时增量写入并同步对应槽位；
    2. 右补零不变量：对任意 batch_slot_idx，_slot_block_tables 的 cpu 与 gpu 缓冲在有效块数右侧
       [len(blocks), max_blocks_per_req) 恒为 0（_NULL_BLOCK_ID）；
    3. 按需汇聚不变量：紧凑缓冲 block_tables_gpu[:num_seqs] 仅在本步序列槽位元组或槽位块表变动时经设备端
       torch.index_select(..., out=...) 原地刷新，稳态 Decode 零 H2D、零额外 Kernel；
    4. 静态基址不变量：所有 *_gpu 属性及 prepare_step 返回的切片视图的基址 data_ptr() 终生恒定不变。
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        max_blocks_per_req: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        """初始化持久化静态缓冲区与常驻槽位追踪表。

        Args:
            max_num_reqs:       最大并发请求数上限（即 batch_slot_idx 的容量空间 [0, max_num_reqs)，
                                对应 max_running_requests），决定序列级缓冲及二维块表首维的预分配行数。
            max_num_tokens:     单步前向允许送入的最大展平有效 Token 总数（硬预算策略下为 token_budget，
                                否则为物理池总容量），决定 input_ids / positions / slot_mapping 的预分配长度。
            max_blocks_per_req: 单个请求最多可持有的 logical block 数量上限（当前取 num_blocks - 1；
                                TODO(online-serving): 接入在线 Serving 大物理池时，收紧为
                                min(num_blocks - 1, ceil(max_model_len / block_size))），
                                决定二维块表第二维（列宽与固定行 stride）的静态容量。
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
        # [ batch_slots (M) | query_start_loc (M+1) | context_lens (M) | logits_indices (M)
        #   | input_ids (T) | positions (T) | slot_mapping (T) ]
        # 内部 gather 索引置首、6 个前向绑定视图连续置后；logits_indices 位于序列级末尾，即使 num_sampled == 0，
        # 前缀 [:_logits_offset] 亦完整覆盖 batch_slots / query_start_loc / context_lens。
        self._batch_slot_offset = 0
        self._qsl_offset = max_num_reqs
        self._ctx_offset = 2 * max_num_reqs + 1
        self._logits_offset = 3 * max_num_reqs + 1
        self._input_offset = 4 * max_num_reqs + 1
        self._pos_offset = self._input_offset + max_num_tokens
        self._slot_mapping_offset = self._pos_offset + max_num_tokens
        arena_size = self._slot_mapping_offset + max_num_tokens

        # 底层 Host/Device 成对缓冲与内部设备端 gather 索引视图。
        self._meta_arena = _CpuGpuBuffer((arena_size,), device)
        self._slot_block_tables = _CpuGpuBuffer(
            (max_num_reqs, max_blocks_per_req), device
        )

        gpu_arena = self._meta_arena.gpu
        self._batch_slots_gpu = gpu_arena[self._batch_slot_offset : self._qsl_offset]

        # 供模型前向与后续 CUDA Graph capture / replay 绑定的固定基址 GPU 静态缓冲。
        self.query_start_loc_gpu = gpu_arena[self._qsl_offset : self._ctx_offset]
        self.context_lens_gpu = gpu_arena[self._ctx_offset : self._logits_offset]
        self.logits_indices_gpu = gpu_arena[self._logits_offset : self._input_offset]
        self.input_ids_gpu = gpu_arena[self._input_offset : self._pos_offset]
        self.positions_gpu = gpu_arena[self._pos_offset : self._slot_mapping_offset]
        self.slot_mapping_gpu = gpu_arena[self._slot_mapping_offset : arena_size]
        self.block_tables_gpu = torch.zeros(
            (max_num_reqs, max_blocks_per_req), dtype=torch.long, device=device
        )

        # 常驻槽位状态与脏增量追踪表（全部以 batch_slot_idx 索引）：
        # - _blocks_by_slot: 每个活跃 batch_slot_idx 当前持有的完整 physical_block_id 列表（Host 真相）
        # - _synced_num_blocks_by_slot: 已同步到 _slot_block_tables 的块数水位线（退场时保留，供复用清零尾部）
        # - _should_rewrite_blocks_by_slot: 退场/清空后置 True，标记下次写入须从第 0 列全量覆写并清零残留列（而非尾部追加）
        # - _dirty_block_slots: 本步 block table 待同步至 _slot_block_tables.gpu 的脏槽位集合
        # - _gathered_batch_slots: 上次 index_select 写入 block_tables_gpu 的槽位序列快照（一致且无更新时跳过 gather）
        # - _zero_blocks: 预分配全 null block 切片模板，供槽位复用变短时清零尾部列
        self._blocks_by_slot: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self._synced_num_blocks_by_slot: list[int] = [0] * max_num_reqs
        self._should_rewrite_blocks_by_slot: list[bool] = [False] * max_num_reqs
        self._dirty_block_slots: set[int] = set()
        self._gathered_batch_slots: list[int] = []
        self._zero_blocks: list[int] = [_NULL_BLOCK_ID] * max_blocks_per_req

        # Test-only：常驻槽位表 H2D 同步步数、脏槽位写入数与设备端紧凑 gather 步数观测计数。
        self.num_block_table_syncs: int = 0
        self.num_block_table_slot_writes: int = 0
        self.num_block_table_gathers: int = 0

    @property
    def is_pinned(self) -> bool:
        """底层 Host 缓冲区是否启用了页锁定内存（CUDA 设备下恒为 True）。"""
        return self._meta_arena.is_pinned and self._slot_block_tables.is_pinned

    def _validate_batch_slot_idx(self, batch_slot_idx: int) -> None:
        if batch_slot_idx < 0 or batch_slot_idx >= self.max_num_reqs:
            raise ValueError(
                f"batch_slot_idx={batch_slot_idx} 超出 InputBatch 容量 [0, {self.max_num_reqs})"
            )

    def retire_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """释放已退场请求的常驻槽位块表（零行搬移、零 H2D；残留尾部列待槽位复用时惰性清零）。"""
        if not retired_batch_slots:
            return
        for batch_slot_idx in retired_batch_slots:
            self._validate_batch_slot_idx(batch_slot_idx)
            self._blocks_by_slot[batch_slot_idx].clear()
            # 保留 _synced_num_blocks_by_slot，供后续较短新请求复用该槽位时精确清零残留尾部列。
            self._should_rewrite_blocks_by_slot[batch_slot_idx] = True
            self._dirty_block_slots.discard(batch_slot_idx)
        self._gathered_batch_slots = []

    def _append_blocks(
        self, new_blocks_by_slot: Sequence[tuple[int, Sequence[int]]]
    ) -> None:
        """按增量 diff 向指定 batch_slot_idx 原地追加新分配的 physical_block_id 并登记脏槽位。"""
        for batch_slot_idx, new_block_ids in new_blocks_by_slot:
            self._validate_batch_slot_idx(batch_slot_idx)
            if not new_block_ids:
                continue
            slot_blocks = self._blocks_by_slot[batch_slot_idx]
            if len(slot_blocks) + len(new_block_ids) > self.max_blocks_per_req:
                raise ValueError(
                    f"batch_slot_idx={batch_slot_idx} 块数 {len(slot_blocks) + len(new_block_ids)} "
                    f"超出 max_blocks_per_req={self.max_blocks_per_req}"
                )
            slot_blocks.extend(new_block_ids)
            self._dirty_block_slots.add(batch_slot_idx)

    def clear(self) -> None:
        """重置全部常驻槽位状态（不重新分配或清零底层 GPU 缓冲）。"""
        for batch_slot_idx in range(self.max_num_reqs):
            self._blocks_by_slot[batch_slot_idx].clear()
            self._should_rewrite_blocks_by_slot[batch_slot_idx] = True
        self._dirty_block_slots.clear()
        self._gathered_batch_slots = []

    def _sync_slot_block_tables(self) -> bool:
        """仅将本步有块变动的脏 batch_slot_idx 增量同步至 _slot_block_tables.gpu，返回是否发生更新。"""
        if not self._dirty_block_slots:
            return False

        bt_view = self._slot_block_tables.host_view
        stride = self.max_blocks_per_req
        dirty_spans: list[tuple[int, int, int]] = []

        for batch_slot_idx in sorted(self._dirty_block_slots):
            slot_blocks = self._blocks_by_slot[batch_slot_idx]
            new_len = len(slot_blocks)
            old_len = self._synced_num_blocks_by_slot[batch_slot_idx]
            row_base = batch_slot_idx * stride

            if self._should_rewrite_blocks_by_slot[batch_slot_idx]:
                # 槽位退场后被新请求复用：写入完整新块表并精确清零残留历史尾部列。
                if new_len > 0:
                    bt_view[row_base : row_base + new_len] = slot_blocks
                if new_len < old_len:
                    bt_view[row_base + new_len : row_base + old_len] = self._zero_blocks[
                        : old_len - new_len
                    ]
                self._should_rewrite_blocks_by_slot[batch_slot_idx] = False
                self._synced_num_blocks_by_slot[batch_slot_idx] = new_len
                changed_end = new_len if new_len >= old_len else old_len
                dirty_spans.append((batch_slot_idx, 0, changed_end))
            else:
                # 同一活跃请求在原槽位追加新块：仅写入新增尾部列 [old_len, new_len)。
                bt_view[row_base + old_len : row_base + new_len] = slot_blocks[
                    old_len:new_len
                ]
                self._synced_num_blocks_by_slot[batch_slot_idx] = new_len
                dirty_spans.append((batch_slot_idx, old_len, new_len))

        self._dirty_block_slots.clear()

        num_dirty_slots = len(dirty_spans)
        first_batch_slot_idx = dirty_spans[0][0]
        end_batch_slot_idx = dirty_spans[-1][0] + 1
        if num_dirty_slots == 1:
            batch_slot_idx, col_start, col_end = dirty_spans[0]
            if col_end > col_start:
                self._slot_block_tables.gpu[batch_slot_idx, col_start:col_end].copy_(
                    self._slot_block_tables.cpu[batch_slot_idx, col_start:col_end],
                    non_blocking=self.is_non_blocking,
                )
        elif end_batch_slot_idx - first_batch_slot_idx <= num_dirty_slots * 2:
            # 包围区间内脏槽位占比 >= 50%（空隙不超过脏槽位数）：合并整段区间单次 DMA 异步拷贝。
            self._slot_block_tables.gpu[first_batch_slot_idx:end_batch_slot_idx].copy_(
                self._slot_block_tables.cpu[first_batch_slot_idx:end_batch_slot_idx],
                non_blocking=self.is_non_blocking,
            )
        else:
            # 稀疏离散脏槽位：逐槽位 1D 区间拷贝，免传中间未变动槽位。
            bt_cpu = self._slot_block_tables.cpu
            bt_gpu = self._slot_block_tables.gpu
            for batch_slot_idx, col_start, col_end in dirty_spans:
                if col_end > col_start:
                    bt_gpu[batch_slot_idx, col_start:col_end].copy_(
                        bt_cpu[batch_slot_idx, col_start:col_end],
                        non_blocking=self.is_non_blocking,
                    )

        self.num_block_table_syncs += 1
        self.num_block_table_slot_writes += num_dirty_slots
        return True

    def prepare_step(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        new_blocks_by_slot: Sequence[tuple[int, Sequence[int]]] = (),
        retired_batch_slots: Sequence[int] = (),
    ) -> ModelInputs:
        """按本步 seq_inputs 组装静态 GPU 输入视图（零同步、零新张量分配）。

        - _slot_block_tables：按 batch_slot_idx 永久定址，仅同步 new_blocks_by_slot 脏槽位（退场与稳态零 H2D）；
        - block_tables_gpu：仅当本步序列槽位元组或槽位块表变动时，经设备端 index_select 原地汇聚至静态缓冲；
        - 一维步级向量：原地覆写 pinned CPU arena 并单次合并异步 H2D 至固定基址 GPU 缓冲。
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
        seen_slots: list[bool] = [False] * self.max_num_reqs
        step_batch_slots: list[int] = []
        flat_input_ids: list[int] = []
        flat_positions: list[int] = []
        flat_slot_mapping: list[int] = []
        query_start_loc: list[int] = [0]
        context_lens: list[int] = []
        logits_indices: list[int] = []
        max_query_len = 0
        max_blocks = 0
        num_decode_seqs = 0
        is_leading_decode = True

        for batch_slot_idx, token_ids, start_pos, should_sample in seq_inputs:
            self._validate_batch_slot_idx(batch_slot_idx)
            if seen_slots[batch_slot_idx]:
                raise ValueError(f"同一单步中 batch_slot_idx={batch_slot_idx} 重复出现")
            seen_slots[batch_slot_idx] = True
            query_len = len(token_ids)
            if query_len < 1 or start_pos < 0:
                raise ValueError("每个序列的 token_ids 必须非空且 start_pos >= 0")
            slot_blocks = self._blocks_by_slot[batch_slot_idx]
            num_slot_blocks = len(slot_blocks)
            end_pos = start_pos + query_len
            if end_pos > num_slot_blocks * block_size:
                raise RuntimeError(
                    f"batch_slot_idx={batch_slot_idx} 已登记块数 {num_slot_blocks} "
                    f"不足以覆盖位置区间 [{start_pos}, {end_pos})"
                )

            step_batch_slots.append(batch_slot_idx)
            if num_slot_blocks > max_blocks:
                max_blocks = num_slot_blocks
            if query_len > max_query_len:
                max_query_len = query_len
            if is_leading_decode and query_len == 1:
                num_decode_seqs += 1
            else:
                is_leading_decode = False

            if query_len == 1:
                flat_input_ids.append(token_ids[0])
                flat_positions.append(start_pos)
                flat_slot_mapping.append(
                    slot_blocks[start_pos // block_size] * block_size
                    + start_pos % block_size
                )
            else:
                flat_input_ids.extend(token_ids)
                for token_offset in range(query_len):
                    pos = start_pos + token_offset
                    flat_positions.append(pos)
                    flat_slot_mapping.append(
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

        has_slot_update = self._sync_slot_block_tables()

        # 直接通过 ctypes 视图写入页锁定 Host 缓冲区（零临时 Tensor 分配）。
        arena_view = self._meta_arena.host_view
        arena_view[self._batch_slot_offset : self._batch_slot_offset + num_seqs] = (
            step_batch_slots
        )
        arena_view[self._qsl_offset : self._qsl_offset + num_seqs + 1] = query_start_loc
        arena_view[self._ctx_offset : self._ctx_offset + num_seqs] = context_lens
        if num_sampled > 0:
            arena_view[self._logits_offset : self._logits_offset + num_sampled] = (
                logits_indices
            )
        arena_view[self._input_offset : self._input_offset + num_tokens] = flat_input_ids
        arena_view[self._pos_offset : self._pos_offset + num_tokens] = flat_positions
        arena_view[self._slot_mapping_offset : self._slot_mapping_offset + num_tokens] = (
            flat_slot_mapping
        )

        # 常规容量下单次合并 DMA 异步上卡；超大池稀疏 Decode 下分段异步拷贝避免无效带宽消耗。
        cpu_arena = self._meta_arena.cpu
        gpu_arena = self._meta_arena.gpu
        if (
            self.max_num_tokens <= _COALESCED_TOKEN_ARENA_THRESHOLD
            or num_tokens * 4 >= self.max_num_tokens
        ):
            copy_end = self._slot_mapping_offset + num_tokens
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
                cpu_arena[
                    self._slot_mapping_offset : self._slot_mapping_offset + num_tokens
                ],
                non_blocking=self.is_non_blocking,
            )

        if has_slot_update or step_batch_slots != self._gathered_batch_slots:
            torch.index_select(
                self._slot_block_tables.gpu,
                0,
                self._batch_slots_gpu[:num_seqs],
                out=self.block_tables_gpu[:num_seqs],
            )
            self._gathered_batch_slots = step_batch_slots
            self.num_block_table_gathers += 1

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
