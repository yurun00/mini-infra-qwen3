"""持久化有状态输入批次容器（InputBatch，归属 ④ worker data plane）。

通过「常驻 batch slot 块表 + 按需 GPU gather」设计，彻底消除每步动态构造 GPU Tensor、
全量重传 block_tables 以及退场左移/行搬移状态机：
1. 预分配成对的 CPU（CUDA 下为 pinned memory）与固定地址 GPU 静态 buffer
   （_CpuGpuBuffer）；
2. 按常驻并发位 batch_slot_idx 永久定址维护 _block_tables_by_batch_slot（请求自入场至退场
   槽位号终生不变，
   退场零行搬移、稳态 Decode 零 H2D）；仅在序列集合变动或跨块追加时，用随一维元数据合并上
   卡的
   batch_slots 在 GPU 显存内做一次极轻量的 index_select 汇聚至紧凑静态缓冲
   block_tables_gpu；
3. 所有输入张量（input_ids / position_ids / slot_mapping / query_start_loc / context_lens
   /
   block_tables / logits_indices）恒定切片自固定基址的静态 GPU buffer（data_ptr() 恒定不
   变），
   直接满足 CUDA Graph 录制（capture）与重放（replay）的静态显存地址硬约束；
4. 不持有 CUDA Graph 分桶策略，仅消费上层 CudaGraphDispatcher 分派的
   (cudagraph_mode, padded_num_tokens)：FULL_DECODE 步在同一次 H2D 内补齐伪序列至
   padded_num_tokens 并以满宽 block table 产出与录制同形同基址的视图；PIECEWISE 步仅
   补零 input_ids / position_ids，raw_attn_metadata 保持真实紧凑；logits_indices 始终
   只保留真实待采样行（lm_head 在图外按需计算，与伪序列/补齐位彻底解耦）。

本模块严守 data plane 边界：只认整数物理索引（batch_slot_idx / physical_block_id）与裸张
量，
不感知 request_idx 或任何 control plane 请求对象。
"""

import ctypes
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.block_table import BlockTableUpdate
from mini_infra.config import CudaGraphMode
from mini_infra.model.attention import RawAttentionMetadata

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于
# block table 右侧补齐。
_NULL_BLOCK_ID = 0
# padded decode 伪序列的 K/V 写入地址：null block 首个 slot（任何真实请求的读取均经
# context_lens 屏蔽该块）。
_PAD_SLOT_ID = _NULL_BLOCK_ID

# 一维元数据 inline H2D 上限：单次合并 <= 16 KiB，超限时按 8 KiB 分段/分片拷贝（实测
# 16 KiB 分片累计 > 48 KiB，如 2048-token Prefill 的 88 B + 3x16 KiB + 8 B 或 4x16 KiB，
# 会溢出 pushbuffer 退回 Copy Engine，8 KiB 至 32x8 KiB=256 KiB 仍稳定走 inline copy），
# 以免撞上 H2D Copy Engine 被后台 KV Offloading `load_stream` 队头阻塞。
# 仅针对当前环境（NVIDIA L4 sm_89 / Driver 580.196.07 / CUDA 13.0，单次阈值 24 KiB）有效；
# CUDA 未公开查询该阈值的 API，换卡或驱动版本后未必成立。
_INLINE_H2D_COALESCE_MAX_BYTES = 16 * 1024
_INLINE_H2D_CHUNK_MAX_BYTES = 8 * 1024


class SeqInput(NamedTuple):
    """单步变长执行中单个序列的增量物理输入描述（Prefill / Chunked Prefill / Decode /
    Verify 通用）。

    batch_slot_idx:     该活跃请求在 InputBatch 中独占的常驻并发位索引（0 <=
                        batch_slot_idx < max_num_reqs）
    token_ids:          本步送入前向的真实新 Token 序列（无 Padding，长度 >= 1；Decode 为
                        单元素）
    start_pos:          首 Token 的逻辑位置（前序历史已写入 physical block pool；Decode 即
                        cache_length）
    num_sampled_tokens: 从本序列末位向前连续计算 lm_head 的位置数（0 <= num_sampled_tokens
    <= len(token_ids)）：
                        0 = 中间 prefill chunk 不采样；1 = 常规 Prefill 尾块 / Decode（默
                        认）；
                        k + 1 = Speculative Decoding 验证步取末尾全部待校验位置
    """

    batch_slot_idx: int
    token_ids: Sequence[int]
    start_pos: int
    num_sampled_tokens: int = 1


class ModelInputs(NamedTuple):
    """单步 Paged 前向就绪的静态地址 GPU 张量切片视图（全部绑定自 InputBatch 预分配静态
    buffer）。

    input_ids:          [num_padded_tokens], long, contiguous（静态 input_ids_gpu 前缀切
                        片）
    position_ids:       [num_padded_tokens], long, contiguous（静态 positions_gpu 前缀切
                        片）
    raw_attn_metadata:  RawAttentionMetadata（全部张量字段均为静态 GPU buffer 前缀切片；
                        PIECEWISE 下保持在真实 [:num_actual_tokens] 紧凑布局，FULL_DECODE
                        下补齐至 num_padded_seqs）
    logits_indices:     [num_sampled],       long, contiguous（静态 logits_indices_gpu
                        前缀切片，仅含真实待采样位）
    cudagraph_mode:     本步骨干执行模式：NONE（紧凑 eager）/ FULL_DECODE（单 Token
                        padded decode 整图）/ PIECEWISE（按 cudagraph token size 补齐
                        input_ids / position_ids，层间 Attention 仅算真实前缀）
    num_actual_tokens:  本步真实有效 Token 总数（不含右侧补齐位；FULL_DECODE 模式下等于
                        真实并发请求数 num_seqs）
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawAttentionMetadata
    logits_indices: torch.Tensor
    cudagraph_mode: CudaGraphMode
    num_actual_tokens: int


class FullCaptureInputs(NamedTuple):
    """Full Decode 整步 CUDA Graph 预热与录制输入（全部字段均为静态 GPU buffer 切片）。

    input_ids:         [num_seqs], long, contiguous（静态 input_ids_gpu 前缀切片）
    position_ids:      [num_seqs], long, contiguous（静态 positions_gpu 前缀切片）
    raw_attn_metadata: RawAttentionMetadata（全部张量字段补齐至 num_seqs 且
                       block_tables 满宽 [num_seqs, max_blocks_per_req]）
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawAttentionMetadata


class PiecewiseCaptureInputs(NamedTuple):
    """Piecewise 分段 CUDA Graph 预热与录制输入（仅含静态 Token 缓冲视图）。

    input_ids:    [num_tokens], long, contiguous（静态 input_ids_gpu 前缀切片）
    position_ids: [num_tokens], long, contiguous（静态 positions_gpu 前缀切片）
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor


class _CpuGpuBuffer:
    """成对预分配的 CPU（CUDA 下为 pinned memory）与固定地址 GPU 静态 long 张量缓冲。

    cpu: 驻留 Host 内存（device 为 CUDA 时启用页锁定 pin_memory=True 以支持真正异步的 DMA
    H2D）
    gpu: 驻留目标计算设备的常驻静态张量，生命周期内不扩容、不重分配，保证 gpu.data_ptr()
    恒定不变
    """

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.is_pinned = device.type == "cuda"
        self.cpu = torch.zeros(
            shape, dtype=torch.long, device="cpu", pin_memory=self.is_pinned
        )
        self.gpu = torch.zeros(shape, dtype=torch.long, device=device)
        # 直接映射底层连续 int64 缓冲区（self.cpu 强引用保活），消除每次组装构造临时 CPU
        # Tensor 的开销。
        self.host_view = (ctypes.c_int64 * self.cpu.numel()).from_address(
            self.cpu.data_ptr()
        )


class InputBatch:
    """ModelRunner 内部持有的持久化有状态输入批次容器（CPU pinned memory + GPU 静态
    buffer）。

    不变量：
    1. 常驻槽位定址不变量：_block_tables_by_batch_slot 以 batch_slot_idx 为固定行号，活跃
       请求在位期间行号永不改变，
       仅在入场或跨块时增量写入并同步对应槽位；
    2. 右补零不变量：对任意 batch_slot_idx，_block_tables_by_batch_slot 的 cpu 与 gpu 缓冲
       在有效块数右侧
       [len(blocks), max_blocks_per_req) 恒为 0（_NULL_BLOCK_ID）；
    3. 按需汇聚不变量：紧凑缓冲 block_tables_gpu[:num_seqs] 仅在本步序列槽位元组或槽位块表
       变动时经设备端
       torch.index_select(..., out=...) 原地刷新，稳态 Decode 零 H2D、零额外 Kernel；
    4. 静态基址不变量：所有 *_gpu 属性及 prepare_step 返回的切片视图的基址 data_ptr() 终生
       恒定不变；
    5. padded decode 不变量：cudagraph_mode is FULL_DECODE 步中伪序列 [num_seqs,
       padded_num_seqs) 的 Token 恒为 (input_id=0, position=0, slot=_PAD_SLOT_ID,
       context_len=1)：只写 null block、只读各自 block table 行首个 slot（有限值），与
       真实序列互不可见；
    6. piecewise padding 不变量：cudagraph_mode is PIECEWISE 步仅将
       [num_actual_tokens, padded_num_tokens) 的 input_ids / position_ids 补 0，
       raw_attn_metadata 保持真实紧凑布局，零 null block 写入、零 Padding Attention 计算。
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        max_blocks_per_req: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        """初始化持久化静态缓冲区与常驻槽位追踪表（不持有 CUDA Graph 分桶策略）。

        Args:
            max_num_reqs:       最大并发请求数上限（batch_slot_idx 容量空间 [0,
                                max_num_reqs)，对应 max_running_requests），决定序列级缓冲
                                及二维块表首维的预分配行数。
            max_num_tokens:     单步前向允许送入的最大展平有效 Token 总数（硬预算下为
                                token_budget，否则为物理池总容量），决定 input_ids /
                                positions / slot_mapping / logits_indices 预分配长度。
            max_blocks_per_req: 单请求最多持有的 logical block 数上限（Engine 按负载最长
                                请求下发），决定二维块表列宽与固定行 stride，即 padded
                                decode 满宽 block table 列数。
            block_size:         每个 physical block 容纳的 Token 数，用于将序列内位置 pos
                                映射为 physical slot = block_id * block_size + pos %
                                block_size。
            device:             静态设备缓冲驻留的目标设备（CUDA 下自动启用 Host 端
                                pin_memory 与异步 H2D）。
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
        # [ batch_slots (M) | query_start_loc (M+1) | context_lens (M)
        #   | input_ids (T) | positions (T) | slot_mapping (T) | logits_indices (T) ]
        # 序列级（3*M + 1）置首、Token 级（4*T）连续置后；logits_indices 扩容至 T 以支持单
        # 序列多位采样
        # （如 Speculative Decoding 验证步），且置于末尾使 num_sampled == 0 时合并 DMA 可
        # 直接截断跳过。
        self._batch_slot_offset = 0
        self._qsl_offset = max_num_reqs
        self._ctx_offset = 2 * max_num_reqs + 1
        self._input_offset = 3 * max_num_reqs + 1
        self._pos_offset = self._input_offset + max_num_tokens
        self._slot_mapping_offset = self._pos_offset + max_num_tokens
        self._logits_offset = self._slot_mapping_offset + max_num_tokens
        arena_size = self._logits_offset + max_num_tokens

        # 底层 Host/Device 成对缓冲与内部设备端 gather 索引视图。
        self._meta_arena = _CpuGpuBuffer((arena_size,), device)
        self._block_tables_by_batch_slot = _CpuGpuBuffer(
            (max_num_reqs, max_blocks_per_req), device
        )

        gpu_arena = self._meta_arena.gpu
        self._batch_slots_gpu = gpu_arena[self._batch_slot_offset : self._qsl_offset]

        # 供模型前向与后续 CUDA Graph capture / replay 绑定的固定基址 GPU 静态缓冲。
        self.query_start_loc_gpu = gpu_arena[self._qsl_offset : self._ctx_offset]
        self.context_lens_gpu = gpu_arena[self._ctx_offset : self._input_offset]
        self.input_ids_gpu = gpu_arena[self._input_offset : self._pos_offset]
        self.positions_gpu = gpu_arena[self._pos_offset : self._slot_mapping_offset]
        self.slot_mapping_gpu = gpu_arena[self._slot_mapping_offset : self._logits_offset]
        self.logits_indices_gpu = gpu_arena[self._logits_offset : arena_size]
        self.block_tables_gpu = torch.zeros(
            (max_num_reqs, max_blocks_per_req), dtype=torch.long, device=device
        )

        # 常驻槽位状态与脏增量追踪表（全部以 batch_slot_idx 索引）：
        # - _blocks_by_batch_slot: 每个活跃 batch_slot_idx 当前持有的完整
        #   physical_block_id 列表（Host 真相）
        # - _synced_num_blocks_by_batch_slot: 已同步到 _block_tables_by_batch_slot 的块数
        #   水位线（退场时保留，供复用清零尾部）
        # - _valid_prefix_len_by_batch_slot: GPU 侧仍与 Host 保持一致的公共前缀长度
        #   （retire/clear 置 0；truncate 缩至 min(valid_prefix, new_len)；仅同步
        #   [valid_prefix, max(old_len, new_len)) 尾部区间）
        # - _dirty_batch_slots: 本步 block table 待同步至 _block_tables_by_batch_slot.gpu
        #   的脏槽位集合
        # - _gathered_batch_slots: 上次 index_select 写入 block_tables_gpu 的槽位序列快照
        #   （一致且无更新时跳过 gather）
        # - _zero_blocks: 预分配全 null block 切片模板，供槽位复用变短时清零尾部列
        self._blocks_by_batch_slot: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self._synced_num_blocks_by_batch_slot: list[int] = [0] * max_num_reqs
        self._valid_prefix_len_by_batch_slot: list[int] = [0] * max_num_reqs
        self._dirty_batch_slots: set[int] = set()
        self._gathered_batch_slots: list[int] = []
        self._zero_blocks: list[int] = [_NULL_BLOCK_ID] * max_blocks_per_req

        # 预分配伪序列填充模板（零临时 list 构造；_pad_zeros 按需扩容以覆盖大桶
        # Piecewise）。
        self._pad_zeros: list[int] = [0] * max_num_reqs
        self._pad_ones: list[int] = [1] * max_num_reqs
        self._pad_slots: list[int] = [_PAD_SLOT_ID] * max_num_reqs
        self._pad_arange: list[int] = list(range(max_num_reqs + 1))

        # Test-only：常驻槽位表 H2D 同步步数、脏槽位写入数与设备端紧凑 gather 步数观测计
        # 数。
        self.num_block_table_syncs: int = 0
        self.num_block_table_batch_slot_writes: int = 0
        self.num_block_table_gathers: int = 0

    @property
    def is_pinned(self) -> bool:
        """底层 Host 缓冲区是否启用了页锁定内存（CUDA 设备下恒为 True）。"""
        return self._meta_arena.is_pinned and self._block_tables_by_batch_slot.is_pinned

    @property
    def static_buffer_bytes(self) -> int:
        """预分配在目标设备上的静态输入缓冲区总字节数（不含底层共享视图的重复计数）。"""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self._meta_arena.gpu,
                self._block_tables_by_batch_slot.gpu,
                self.block_tables_gpu,
            )
        )

    def _validate_batch_slot_idx(self, batch_slot_idx: int) -> None:
        if batch_slot_idx < 0 or batch_slot_idx >= self.max_num_reqs:
            raise ValueError(
                f"batch_slot_idx={batch_slot_idx} 超出 InputBatch 容量 [0, {self.max_num_reqs})"
            )

    def retire_batch_slots(self, retired_batch_slots: Sequence[int]) -> None:
        """释放已退场请求的常驻槽位块表（零行搬移、零 H2D；残留尾部列待槽位复用时惰性清
        零）。"""
        if not retired_batch_slots:
            return
        for batch_slot_idx in retired_batch_slots:
            self._validate_batch_slot_idx(batch_slot_idx)
            self._blocks_by_batch_slot[batch_slot_idx].clear()
            # 保留 _synced_num_blocks_by_batch_slot，供后续较短新请求复用该槽位时精确清零
            # 残留尾部列。
            self._valid_prefix_len_by_batch_slot[batch_slot_idx] = 0
            self._dirty_batch_slots.discard(batch_slot_idx)
        self._gathered_batch_slots = []

    def _truncate_blocks(
        self, truncated_blocks_by_batch_slot: Sequence[tuple[int, int]]
    ) -> None:
        """按 Speculative Decoding 回滚指令截断指定 batch_slot_idx 的尾部物理块。

        缩减 Host 侧 _blocks_by_batch_slot 并将 _valid_prefix_len_by_batch_slot 截短至
        min(valid_prefix, new_num_blocks)，使 _sync_block_tables 仅同步被截断/改动的尾部
        列并将残留右侧列清零为 _NULL_BLOCK_ID（兼容同一步内先 truncate 再 append）。
        """
        if not truncated_blocks_by_batch_slot:
            return
        for batch_slot_idx, new_num_blocks in truncated_blocks_by_batch_slot:
            self._validate_batch_slot_idx(batch_slot_idx)
            block_table = self._blocks_by_batch_slot[batch_slot_idx]
            if not 0 <= new_num_blocks <= len(block_table):
                raise ValueError(
                    f"batch_slot_idx={batch_slot_idx} 截断目标块数 {new_num_blocks} "
                    f"必须落在 [0, {len(block_table)}] 内"
                )
            if new_num_blocks == len(block_table):
                continue
            del block_table[new_num_blocks:]
            self._valid_prefix_len_by_batch_slot[batch_slot_idx] = min(
                self._valid_prefix_len_by_batch_slot[batch_slot_idx],
                new_num_blocks,
            )
            self._dirty_batch_slots.add(batch_slot_idx)

    def apply_block_table_updates(self, block_table_update: BlockTableUpdate) -> None:
        """按 retire -> truncate -> append 顺序更新 Host 侧常驻 slot block table。

        用于不触发前向步（如 Draft 跳过空步）时保持 block table 与调度器严格同源，
        实际 H2D 同步延迟至下一次 prepare_step。
        """
        if block_table_update.retired_batch_slots:
            self.retire_batch_slots(block_table_update.retired_batch_slots)
        if block_table_update.truncated_blocks_by_batch_slot:
            self._truncate_blocks(block_table_update.truncated_blocks_by_batch_slot)
        if block_table_update.new_blocks_by_batch_slot:
            self._append_blocks(block_table_update.new_blocks_by_batch_slot)

    def _append_blocks(
        self, new_blocks_by_batch_slot: Sequence[tuple[int, Sequence[int]]]
    ) -> None:
        """按增量 diff 向指定 batch_slot_idx 原地追加新分配的 physical_block_id 并登记脏槽
        位。"""
        for batch_slot_idx, new_block_ids in new_blocks_by_batch_slot:
            self._validate_batch_slot_idx(batch_slot_idx)
            if not new_block_ids:
                continue
            block_table = self._blocks_by_batch_slot[batch_slot_idx]
            if len(block_table) + len(new_block_ids) > self.max_blocks_per_req:
                raise ValueError(
                    f"batch_slot_idx={batch_slot_idx} 块数 {len(block_table) + len(new_block_ids)} "
                    f"超出 max_blocks_per_req={self.max_blocks_per_req}"
                )
            block_table.extend(new_block_ids)
            self._dirty_batch_slots.add(batch_slot_idx)

    def clear(self) -> None:
        """重置全部常驻槽位状态（不重新分配或清零底层 GPU 缓冲）。"""
        for batch_slot_idx in range(self.max_num_reqs):
            self._blocks_by_batch_slot[batch_slot_idx].clear()
            self._valid_prefix_len_by_batch_slot[batch_slot_idx] = 0
        self._dirty_batch_slots.clear()
        self._gathered_batch_slots = []

    def _sync_block_tables(self) -> bool:
        """仅将本步有块变动的脏 batch_slot_idx 增量同步至
        _block_tables_by_batch_slot.gpu，返回是否发生更新。"""
        if not self._dirty_batch_slots:
            return False

        bt_view = self._block_tables_by_batch_slot.host_view
        stride = self.max_blocks_per_req
        dirty_spans: list[tuple[int, int, int]] = []

        for batch_slot_idx in sorted(self._dirty_batch_slots):
            block_table = self._blocks_by_batch_slot[batch_slot_idx]
            new_len = len(block_table)
            old_len = self._synced_num_blocks_by_batch_slot[batch_slot_idx]
            dirty_start = self._valid_prefix_len_by_batch_slot[batch_slot_idx]
            dirty_end = max(new_len, old_len)
            if dirty_end == dirty_start:
                continue

            row_base = batch_slot_idx * stride
            if new_len > dirty_start:
                bt_view[row_base + dirty_start : row_base + new_len] = block_table[
                    dirty_start:new_len
                ]
            if new_len < old_len:
                bt_view[row_base + new_len : row_base + old_len] = self._zero_blocks[
                    : old_len - new_len
                ]
            self._synced_num_blocks_by_batch_slot[batch_slot_idx] = new_len
            self._valid_prefix_len_by_batch_slot[batch_slot_idx] = new_len
            dirty_spans.append((batch_slot_idx, dirty_start, dirty_end))

        self._dirty_batch_slots.clear()
        if not dirty_spans:
            return False

        num_dirty_batch_slots = len(dirty_spans)
        first_batch_slot_idx = dirty_spans[0][0]
        end_batch_slot_idx = dirty_spans[-1][0] + 1
        if num_dirty_batch_slots == 1:
            batch_slot_idx, col_start, col_end = dirty_spans[0]
            self._block_tables_by_batch_slot.gpu[batch_slot_idx, col_start:col_end].copy_(
                self._block_tables_by_batch_slot.cpu[batch_slot_idx, col_start:col_end],
                non_blocking=self.is_non_blocking,
            )
        elif end_batch_slot_idx - first_batch_slot_idx <= num_dirty_batch_slots * 2:
            # 包围区间内脏槽位占比 >= 50%（空隙不超过脏槽位数）：合并整段区间单次 DMA 异步
            # 拷贝。
            self._block_tables_by_batch_slot.gpu[
                first_batch_slot_idx:end_batch_slot_idx
            ].copy_(
                self._block_tables_by_batch_slot.cpu[
                    first_batch_slot_idx:end_batch_slot_idx
                ],
                non_blocking=self.is_non_blocking,
            )
        else:
            # 稀疏离散脏槽位：逐槽位 1D 区间拷贝，免传中间未变动槽位。
            bt_cpu = self._block_tables_by_batch_slot.cpu
            bt_gpu = self._block_tables_by_batch_slot.gpu
            for batch_slot_idx, col_start, col_end in dirty_spans:
                bt_gpu[batch_slot_idx, col_start:col_end].copy_(
                    bt_cpu[batch_slot_idx, col_start:col_end],
                    non_blocking=self.is_non_blocking,
                )

        self.num_block_table_syncs += 1
        self.num_block_table_batch_slot_writes += num_dirty_batch_slots
        return True

    def prepare_step(
        self,
        seq_inputs: Sequence[SeqInput],
        *,
        block_table_update: BlockTableUpdate | None = None,
        cudagraph_mode: CudaGraphMode = CudaGraphMode.NONE,
        padded_num_tokens: int | None = None,
    ) -> ModelInputs:
        """按本步 seq_inputs 与上层指定的 CUDA Graph 执行模式组装静态 GPU 输入视图（零同
        步、零新张量分配）。

        - _block_tables_by_batch_slot：按 batch_slot_idx 永久定址，按
          retire -> truncate -> append 仅同步脏槽位（退场与稳态零 H2D）；
        - block_tables_gpu：仅当序列槽位元组或 block table 变动时，经设备端
          index_select 原地汇聚；
        - 一维步级向量：原地覆写 pinned CPU arena 并单次合并异步 H2D 至固定基址 GPU 缓冲；
        - 按 cudagraph_mode 与 padded_num_tokens（由 CudaGraphDispatcher 决策）在同一次
          H2D 内完成 FULL_DECODE 伪序列补齐或 PIECEWISE Token 零补齐，或保持 NONE 紧凑。
        """
        if not seq_inputs:
            raise ValueError("seq_inputs 不能为空")
        num_seqs = len(seq_inputs)
        if num_seqs > self.max_num_reqs:
            raise ValueError(
                f"本步序列数 {num_seqs} 超出 InputBatch max_num_reqs={self.max_num_reqs}"
            )

        if block_table_update is not None and not block_table_update.is_empty:
            self.apply_block_table_updates(block_table_update)

        block_size = self.block_size
        seen_batch_slots: list[bool] = [False] * self.max_num_reqs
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

        for batch_slot_idx, token_ids, start_pos, num_sampled_tokens in seq_inputs:
            self._validate_batch_slot_idx(batch_slot_idx)
            if seen_batch_slots[batch_slot_idx]:
                raise ValueError(f"同一单步中 batch_slot_idx={batch_slot_idx} 重复出现")
            seen_batch_slots[batch_slot_idx] = True
            query_len = len(token_ids)
            if query_len < 1 or start_pos < 0:
                raise ValueError("每个序列的 token_ids 必须非空且 start_pos >= 0")
            if num_sampled_tokens < 0 or num_sampled_tokens > query_len:
                raise ValueError(
                    f"num_sampled_tokens={num_sampled_tokens} 必须落在 [0, {query_len}] 内"
                )
            block_table = self._blocks_by_batch_slot[batch_slot_idx]
            num_blocks = len(block_table)
            end_pos = start_pos + query_len
            if end_pos > num_blocks * block_size:
                raise RuntimeError(
                    f"batch_slot_idx={batch_slot_idx} 已登记块数 {num_blocks} "
                    f"不足以覆盖位置区间 [{start_pos}, {end_pos})"
                )

            step_batch_slots.append(batch_slot_idx)
            max_blocks = max(max_blocks, num_blocks)
            max_query_len = max(max_query_len, query_len)
            if is_leading_decode and query_len == 1:
                num_decode_seqs += 1
            else:
                is_leading_decode = False

            if query_len == 1:
                flat_input_ids.append(token_ids[0])
                flat_positions.append(start_pos)
                flat_slot_mapping.append(
                    block_table[start_pos // block_size] * block_size
                    + start_pos % block_size
                )
            else:
                flat_input_ids.extend(token_ids)
                for token_offset in range(query_len):
                    pos = start_pos + token_offset
                    flat_positions.append(pos)
                    flat_slot_mapping.append(
                        block_table[pos // block_size] * block_size + pos % block_size
                    )

            query_start_loc.append(end_loc := query_start_loc[-1] + query_len)
            context_lens.append(end_pos)
            if num_sampled_tokens == 1:
                logits_indices.append(end_loc - 1)
            elif num_sampled_tokens > 1:
                logits_indices.extend(range(end_loc - num_sampled_tokens, end_loc))

        num_actual_tokens = len(flat_input_ids)
        if num_actual_tokens > self.max_num_tokens:
            raise ValueError(
                f"本步总 Token 数 {num_actual_tokens} 超出 InputBatch max_num_tokens={self.max_num_tokens}"
            )
        num_sampled = len(logits_indices)

        has_block_table_update = self._sync_block_tables()

        # 直接通过 ctypes 视图写入页锁定 Host 缓冲区（零临时 Tensor 分配）。
        arena_view = self._meta_arena.host_view
        arena_view[self._batch_slot_offset : self._batch_slot_offset + num_seqs] = (
            step_batch_slots
        )
        arena_view[self._qsl_offset : self._qsl_offset + num_seqs + 1] = query_start_loc
        arena_view[self._ctx_offset : self._ctx_offset + num_seqs] = context_lens
        arena_view[self._input_offset : self._input_offset + num_actual_tokens] = (
            flat_input_ids
        )
        arena_view[self._pos_offset : self._pos_offset + num_actual_tokens] = (
            flat_positions
        )
        arena_view[
            self._slot_mapping_offset : self._slot_mapping_offset + num_actual_tokens
        ] = flat_slot_mapping
        if num_sampled > 0:
            arena_view[self._logits_offset : self._logits_offset + num_sampled] = (
                logits_indices
            )

        # 按上层 CudaGraphDispatcher 给出的执行模式与目标尺寸补齐 Host arena：
        # - FULL_DECODE：补齐伪序列至 num_padded_seqs（Attention 与骨干均取满宽
        #   静态视图）；
        # - PIECEWISE：仅补齐 input_ids / positions 至 num_padded_tokens，slot_mapping 与
        #   Attention 元数据保持真实紧凑；
        # - NONE：零 Padding 紧凑布局。
        step_mode = CudaGraphMode.from_str(cudagraph_mode)
        num_padded_seqs = num_seqs
        num_padded_tokens = num_actual_tokens
        num_slot_mapping_tokens = num_actual_tokens
        if step_mode is CudaGraphMode.FULL_DECODE:
            num_padded_seqs = num_seqs if padded_num_tokens is None else padded_num_tokens
            if max_query_len != 1:
                raise ValueError(
                    f"FULL_DECODE 要求 max_query_len == 1，实际为 {max_query_len}"
                )
            if not num_seqs <= num_padded_seqs <= self.max_num_reqs:
                raise ValueError(
                    f"FULL_DECODE 目标 padded_num_tokens={num_padded_seqs} "
                    f"必须落在 [{num_seqs}, {self.max_num_reqs}] 内"
                )
            if num_padded_seqs > num_seqs:
                self._pad_decode_inputs(num_seqs, num_padded_seqs)
            num_padded_tokens = num_padded_seqs
            num_slot_mapping_tokens = num_padded_seqs
        elif step_mode is CudaGraphMode.PIECEWISE:
            num_padded_tokens = (
                num_actual_tokens if padded_num_tokens is None else padded_num_tokens
            )
            if not num_actual_tokens <= num_padded_tokens <= self.max_num_tokens:
                raise ValueError(
                    f"PIECEWISE 目标 padded_num_tokens={num_padded_tokens} "
                    f"必须落在 [{num_actual_tokens}, {self.max_num_tokens}] 内"
                )
            if num_padded_tokens > num_actual_tokens:
                self._pad_token_inputs(num_actual_tokens, num_padded_tokens)
        elif step_mode is not CudaGraphMode.NONE:
            raise ValueError(
                f"单步执行模式仅支持 NONE / FULL_DECODE / PIECEWISE，实际为 {step_mode}"
            )

        self._copy_meta_arena_to_device(
            num_padded_seqs, num_padded_tokens, num_slot_mapping_tokens, num_sampled
        )

        if has_block_table_update or step_batch_slots != self._gathered_batch_slots:
            torch.index_select(
                self._block_tables_by_batch_slot.gpu,
                0,
                self._batch_slots_gpu[:num_seqs],
                out=self.block_tables_gpu[:num_seqs],
            )
            self._gathered_batch_slots = step_batch_slots
            self.num_block_table_gathers += 1

        if step_mode is CudaGraphMode.FULL_DECODE:
            return self._build_cudagraph_decode_inputs(
                num_padded_seqs, num_actual_tokens, num_sampled
            )
        return ModelInputs(
            input_ids=self.input_ids_gpu[:num_padded_tokens],
            position_ids=self.positions_gpu[:num_padded_tokens],
            raw_attn_metadata=RawAttentionMetadata(
                slot_mapping=self.slot_mapping_gpu[:num_actual_tokens],
                query_start_loc=self.query_start_loc_gpu[: num_seqs + 1],
                # [num_seqs, max_blocks]，stride=(max_blocks_per_req, 1)，末维连续且基址恒
                # 定为 block_tables_gpu.data_ptr()。
                block_tables=self.block_tables_gpu[:num_seqs, :max_blocks],
                context_lens=self.context_lens_gpu[:num_seqs],
                max_query_len=max_query_len,
                num_decode_seqs=num_decode_seqs,
            ),
            logits_indices=self.logits_indices_gpu[:num_sampled],
            cudagraph_mode=step_mode,
            num_actual_tokens=num_actual_tokens,
        )

    def prepare_dummy_full_decode(self, num_seqs: int) -> FullCaptureInputs:
        """构造 num_seqs 条伪序列的 Full Decode 录制输入（供预热与录制）。

        不触碰常驻槽位块表与 block_tables_gpu 内容，返回视图与 prepare_step 的 full 步同
        形、同 stride、同基址。
        """
        if not 1 <= num_seqs <= self.max_num_reqs:
            raise ValueError(f"num_seqs={num_seqs} 必须落在 [1, {self.max_num_reqs}] 内")
        self._pad_decode_inputs(0, num_seqs)
        self._copy_meta_arena_to_device(num_seqs, num_seqs, num_seqs, 0)
        return FullCaptureInputs(
            input_ids=self.input_ids_gpu[:num_seqs],
            position_ids=self.positions_gpu[:num_seqs],
            raw_attn_metadata=self._build_cudagraph_decode_raw_attn_metadata(num_seqs),
        )

    def prepare_dummy_piecewise(self, num_tokens: int) -> PiecewiseCaptureInputs:
        """构造 num_tokens 个伪 Token 的 Piecewise 录制输入（供预热与录制）。

        仅补零并 H2D input_ids / position_ids，不触碰常驻槽位块表与其余 Attention 元数据，
        与 prepare_step 的 piecewise 步同形同基址。
        """
        if not 1 <= num_tokens <= self.max_num_tokens:
            raise ValueError(
                f"num_tokens={num_tokens} 必须落在 [1, {self.max_num_tokens}] 内"
            )
        self._pad_token_inputs(0, num_tokens)
        cpu_arena = self._meta_arena.cpu
        self.input_ids_gpu[:num_tokens].copy_(
            cpu_arena[self._input_offset : self._input_offset + num_tokens],
            non_blocking=self.is_non_blocking,
        )
        self.positions_gpu[:num_tokens].copy_(
            cpu_arena[self._pos_offset : self._pos_offset + num_tokens],
            non_blocking=self.is_non_blocking,
        )
        return PiecewiseCaptureInputs(
            input_ids=self.input_ids_gpu[:num_tokens],
            position_ids=self.positions_gpu[:num_tokens],
        )

    def _zero_pad(self, num_pad: int) -> list[int]:
        if num_pad > len(self._pad_zeros):
            self._pad_zeros = [0] * num_pad
        return self._pad_zeros[:num_pad]

    def _pad_token_inputs(self, num_actual_tokens: int, num_padded_tokens: int) -> None:
        """向 Host arena 写入 [num_actual_tokens, num_padded_tokens) 的零填充 input_ids 与
        positions。"""
        arena_view = self._meta_arena.host_view
        zeros = self._zero_pad(num_padded_tokens - num_actual_tokens)
        arena_view[
            self._input_offset + num_actual_tokens : self._input_offset
            + num_padded_tokens
        ] = zeros
        arena_view[
            self._pos_offset + num_actual_tokens : self._pos_offset + num_padded_tokens
        ] = zeros

    def _pad_decode_inputs(self, num_seqs: int, num_padded_seqs: int) -> None:
        """向 Host arena 写入伪序列 [num_seqs, num_padded_seqs) 的 padded decode 骨干元数
        据（前缀须为 q_len == 1）。"""
        arena_view = self._meta_arena.host_view
        num_pad = num_padded_seqs - num_seqs
        arena_view[
            self._qsl_offset + num_seqs : self._qsl_offset + num_padded_seqs + 1
        ] = self._pad_arange[num_seqs : num_padded_seqs + 1]
        arena_view[self._ctx_offset + num_seqs : self._ctx_offset + num_padded_seqs] = (
            self._pad_ones[:num_pad]
        )
        self._pad_token_inputs(num_seqs, num_padded_seqs)
        arena_view[
            self._slot_mapping_offset + num_seqs : self._slot_mapping_offset
            + num_padded_seqs
        ] = self._pad_slots[:num_pad]

    def _copy_1d_inline_to_device(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        """按 <= _INLINE_H2D_CHUNK_MAX_BYTES（8 KiB）分片异步 H2D 一维切片，避免多段大块
        连续提交溢出命令缓冲而掉回 H2D Copy Engine 队列。"""
        num_elems = src.numel()
        max_chunk_elems = _INLINE_H2D_CHUNK_MAX_BYTES // src.element_size()
        if num_elems <= max_chunk_elems:
            dst.copy_(src, non_blocking=self.is_non_blocking)
            return
        for chunk_start in range(0, num_elems, max_chunk_elems):
            chunk_end = min(chunk_start + max_chunk_elems, num_elems)
            dst[chunk_start:chunk_end].copy_(
                src[chunk_start:chunk_end], non_blocking=self.is_non_blocking
            )

    def _copy_meta_arena_to_device(
        self,
        num_seqs: int,
        num_padded_tokens: int,
        num_slot_mapping_tokens: int,
        num_sampled: int,
    ) -> None:
        """将 Host arena 中本步有效前缀异步 H2D 至固定基址 GPU arena。

        单次合并拷贝字节数不超过 `_INLINE_H2D_COALESCE_MAX_BYTES`（16 KiB）时合并为单次
        inline copy（num_sampled == 0 时截断跳过末尾 logits_indices 区间）；超过时按有效
        前缀分段并按 `_INLINE_H2D_CHUNK_MAX_BYTES`（8 KiB）分片异步拷贝，既避免无效带宽
        消耗，又确保元数据 H2D 始终走命令缓冲 inline copy 而不与后台 KV Offloading
        `load_stream` 竞争 H2D Copy Engine。
        """
        # TODO(input-batch): 长期演进可逐步把 positions / slot_mapping 下沉到 GPU
        # kernel，或用 UVA 视图替代 cudaMemcpyAsync，从根源上消除元数据 H2D 拷贝。
        cpu_arena = self._meta_arena.cpu
        gpu_arena = self._meta_arena.gpu
        copy_end = (
            self._logits_offset + num_sampled
            if num_sampled > 0
            else self._slot_mapping_offset + num_slot_mapping_tokens
        )
        if copy_end * cpu_arena.element_size() <= _INLINE_H2D_COALESCE_MAX_BYTES:
            gpu_arena[:copy_end].copy_(
                cpu_arena[:copy_end], non_blocking=self.is_non_blocking
            )
        else:
            if num_seqs > 0:
                seq_end = self._ctx_offset + num_seqs
                self._copy_1d_inline_to_device(gpu_arena[:seq_end], cpu_arena[:seq_end])
            self._copy_1d_inline_to_device(
                self.input_ids_gpu[:num_padded_tokens],
                cpu_arena[self._input_offset : self._input_offset + num_padded_tokens],
            )
            self._copy_1d_inline_to_device(
                self.positions_gpu[:num_padded_tokens],
                cpu_arena[self._pos_offset : self._pos_offset + num_padded_tokens],
            )
            if num_slot_mapping_tokens > 0:
                self._copy_1d_inline_to_device(
                    self.slot_mapping_gpu[:num_slot_mapping_tokens],
                    cpu_arena[
                        self._slot_mapping_offset : self._slot_mapping_offset
                        + num_slot_mapping_tokens
                    ],
                )
            if num_sampled > 0:
                self._copy_1d_inline_to_device(
                    self.logits_indices_gpu[:num_sampled],
                    cpu_arena[self._logits_offset : self._logits_offset + num_sampled],
                )

    def _build_cudagraph_decode_raw_attn_metadata(
        self, padded_num_seqs: int
    ) -> RawAttentionMetadata:
        """构造 Full Decode padded decode 布局的静态 RawAttentionMetadata（录制与运行期
        共用，保证同形、同 stride、同基址）。"""
        return RawAttentionMetadata(
            slot_mapping=self.slot_mapping_gpu[:padded_num_seqs],
            query_start_loc=self.query_start_loc_gpu[: padded_num_seqs + 1],
            block_tables=self.block_tables_gpu[:padded_num_seqs],
            context_lens=self.context_lens_gpu[:padded_num_seqs],
            max_query_len=1,
            num_decode_seqs=padded_num_seqs,
        )

    def _build_cudagraph_decode_inputs(
        self,
        padded_num_seqs: int,
        num_actual_tokens: int,
        num_sampled: int,
    ) -> ModelInputs:
        """构造运行期 Full Decode CUDA Graph 步的静态输入视图。

        block_tables:   [padded_num_seqs, max_blocks_per_req], long, 满宽（与本步真实最大
                        块数无关）；伪序列行保留旧内容，但其 context_len == 1 仅读该行首
                        个 slot（池内恒为有限值）。
        logits_indices: [num_sampled], long, 仅含真实待采样位（图外
                        compute_logits 消费）。
        """
        return ModelInputs(
            input_ids=self.input_ids_gpu[:padded_num_seqs],
            position_ids=self.positions_gpu[:padded_num_seqs],
            raw_attn_metadata=self._build_cudagraph_decode_raw_attn_metadata(
                padded_num_seqs
            ),
            logits_indices=self.logits_indices_gpu[:num_sampled],
            cudagraph_mode=CudaGraphMode.FULL_DECODE,
            num_actual_tokens=num_actual_tokens,
        )


__all__ = [
    "BlockTableUpdate",
    "FullCaptureInputs",
    "InputBatch",
    "ModelInputs",
    "PiecewiseCaptureInputs",
    "SeqInput",
]
