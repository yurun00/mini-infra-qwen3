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
4. 启用 cudagraph batch size 时，单 Token 步（全部序列 q_len == 1）在同一次合并 H2D 内补齐
   至最近的
   cudagraph batch size（padded decode），并以满宽 block table 产出与录制时同形、同地址的
   骨干输入视图；
   logits_indices 仅保留真实待采样行（lm_head 在图外按需计算，与伪序列彻底解耦）。

本模块严守 data plane 边界：只认整数物理索引（batch_slot_idx / physical_block_id）与裸张
量，
不感知 request_idx 或任何 control plane 请求对象。
"""

import ctypes
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mini_infra.model.attention import RawAttentionMetadata

# 与 control plane FreeKVCacheBlockQueue 的约定：block 0 为 null block（永不分配），用于
# block table 右侧补齐。
_NULL_BLOCK_ID = 0
# padded decode 伪序列的 K/V 写入地址：null block 首个 slot（任何真实请求的读取均经
# context_lens 屏蔽该块）。
_PAD_SLOT_ID = _NULL_BLOCK_ID

# Token 级一维元数据单次合并 DMA 阈值（<= 4096 时整段 arena 间隙不超过 64 KB，单次
# cudaMemcpyAsync 优于分片调用）。
_COALESCED_TOKEN_ARENA_THRESHOLD = 4096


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

    input_ids:          [num_tokens],   long, contiguous（静态 input_ids_gpu 前缀切片）
    position_ids:       [num_tokens],   long, contiguous（静态 positions_gpu 前缀切片）
    raw_attn_metadata:  RawAttentionMetadata（全部张量字段均为静态 GPU buffer 前缀切片）
    logits_indices:     [num_sampled],  long, contiguous（静态 logits_indices_gpu 前缀切
                        片，仅含真实待采样位）
    is_cudagraph_batch: 是否为 padded decode 骨干布局：True 时 num_tokens ==
    num_seqs_padded == 某个
                        cudagraph batch size（右侧伪序列只写 null block），block_tables 为
                        满宽
                        [padded_num_seqs, max_blocks_per_req]，与 CUDA Graph 录制时同形同
                        地址；
                        logits_indices 仍仅含真实待采样行（图外 compute_logits 消费）
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    raw_attn_metadata: RawAttentionMetadata
    logits_indices: torch.Tensor
    is_cudagraph_batch: bool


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
    """PagedRunner 内部持有的持久化有状态输入批次容器（CPU pinned memory + GPU 静态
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
    5. padded decode 不变量：is_cudagraph_batch 步中伪序列 [num_seqs, padded_num_seqs) 的
       Token 恒为
       (input_id=0, position=0, slot=_PAD_SLOT_ID, context_len=1)：只写 null block、只读各
       自 block table 行
       首个 slot（有限值），与真实序列互不可见。
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        max_blocks_per_req: int,
        block_size: int,
        device: torch.device,
        cudagraph_batch_sizes: Sequence[int] = (),
    ) -> None:
        """初始化持久化静态缓冲区与常驻槽位追踪表。

        Args:
            max_num_reqs:       最大并发请求数上限（即 batch_slot_idx 的容量空间 [0,
                                max_num_reqs)，
                                对应 max_running_requests），决定序列级缓冲及二维块表首维
                                的预分配行数。
            max_num_tokens:     单步前向允许送入的最大展平有效 Token 总数（硬预算策略下为
                                token_budget，
                                否则为物理池总容量），决定 input_ids / positions /
                                slot_mapping /
                                logits_indices 的预分配长度。
            max_blocks_per_req: 单个请求最多可持有的 logical block 数量上限（由 Engine 按
            负载最长请求下发），
                                决定二维块表第二维（列宽与固定行 stride）的静态容量，亦即
                                padded decode
                                满宽 block table 的列数。
            block_size:         每个 physical block 容纳的 Token 数，用于将序列内位置 pos
                                映射为
                                physical slot = block_id * block_size + pos % block_size。
            device:             静态设备缓冲驻留的目标设备（CUDA 下自动启用 Host 端
                                pin_memory 与异步 H2D）。
            cudagraph_batch_sizes: 严格升序的 cudagraph batch size（各值落在 [1,
            max_num_reqs]）；为空时不做
                                padded decode（baseline eager 路径）。
        """
        if max_num_reqs < 1:
            raise ValueError("max_num_reqs 必须大于 0")
        if max_num_tokens < max_num_reqs:
            raise ValueError("max_num_tokens 不能小于 max_num_reqs")
        if max_blocks_per_req < 1:
            raise ValueError("max_blocks_per_req 必须大于 0")
        if block_size < 1:
            raise ValueError("block_size 必须大于 0")
        if any(not 1 <= size <= max_num_reqs for size in cudagraph_batch_sizes) or list(
            cudagraph_batch_sizes
        ) != sorted(set(cudagraph_batch_sizes)):
            raise ValueError(
                f"cudagraph_batch_sizes={tuple(cudagraph_batch_sizes)} 必须严格升序且落在 [1, {max_num_reqs}]"
            )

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
        # - _should_rewrite_blocks_by_batch_slot: 退场/清空后置 True，标记下次写入须从第 0
        #   列全量覆写并清零残留列（而非尾部追加）
        # - _dirty_batch_slots: 本步 block table 待同步至 _block_tables_by_batch_slot.gpu
        #   的脏槽位集合
        # - _gathered_batch_slots: 上次 index_select 写入 block_tables_gpu 的槽位序列快照
        #   （一致且无更新时跳过 gather）
        # - _zero_blocks: 预分配全 null block 切片模板，供槽位复用变短时清零尾部列
        self._blocks_by_batch_slot: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self._synced_num_blocks_by_batch_slot: list[int] = [0] * max_num_reqs
        self._should_rewrite_blocks_by_batch_slot: list[bool] = [False] * max_num_reqs
        self._dirty_batch_slots: set[int] = set()
        self._gathered_batch_slots: list[int] = []
        self._zero_blocks: list[int] = [_NULL_BLOCK_ID] * max_blocks_per_req

        # padded decode：cudagraph batch size 查表（num_seqs -> 不小于它的最小 cudagraph
        # batch size）
        # 与预分配伪序列填充模板（零临时 list 构造）。
        self.cudagraph_batch_sizes: tuple[int, ...] = tuple(cudagraph_batch_sizes)
        self._max_cudagraph_batch_size = (
            self.cudagraph_batch_sizes[-1] if self.cudagraph_batch_sizes else 0
        )
        self._cudagraph_batch_size_by_num_seqs: list[int] = [0] * (
            self._max_cudagraph_batch_size + 1
        )
        for num_seqs in range(1, self._max_cudagraph_batch_size + 1):
            self._cudagraph_batch_size_by_num_seqs[num_seqs] = next(
                size for size in self.cudagraph_batch_sizes if size >= num_seqs
            )
        self._pad_zeros: list[int] = [0] * self._max_cudagraph_batch_size
        self._pad_ones: list[int] = [1] * self._max_cudagraph_batch_size
        self._pad_slots: list[int] = [_PAD_SLOT_ID] * self._max_cudagraph_batch_size
        self._pad_arange: list[int] = list(range(self._max_cudagraph_batch_size + 1))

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
            self._should_rewrite_blocks_by_batch_slot[batch_slot_idx] = True
            self._dirty_batch_slots.discard(batch_slot_idx)
        self._gathered_batch_slots = []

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
            self._should_rewrite_blocks_by_batch_slot[batch_slot_idx] = True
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
            row_base = batch_slot_idx * stride

            if self._should_rewrite_blocks_by_batch_slot[batch_slot_idx]:
                # 槽位退场后被新请求复用：写入完整新块表并精确清零残留历史尾部列。
                if new_len > 0:
                    bt_view[row_base : row_base + new_len] = block_table
                if new_len < old_len:
                    bt_view[row_base + new_len : row_base + old_len] = self._zero_blocks[
                        : old_len - new_len
                    ]
                self._should_rewrite_blocks_by_batch_slot[batch_slot_idx] = False
                self._synced_num_blocks_by_batch_slot[batch_slot_idx] = new_len
                changed_end = new_len if new_len >= old_len else old_len
                dirty_spans.append((batch_slot_idx, 0, changed_end))
            else:
                # 同一活跃请求在原槽位追加新块：仅写入新增尾部列 [old_len, new_len)。
                bt_view[row_base + old_len : row_base + new_len] = block_table[
                    old_len:new_len
                ]
                self._synced_num_blocks_by_batch_slot[batch_slot_idx] = new_len
                dirty_spans.append((batch_slot_idx, old_len, new_len))

        self._dirty_batch_slots.clear()

        num_dirty_batch_slots = len(dirty_spans)
        first_batch_slot_idx = dirty_spans[0][0]
        end_batch_slot_idx = dirty_spans[-1][0] + 1
        if num_dirty_batch_slots == 1:
            batch_slot_idx, col_start, col_end = dirty_spans[0]
            if col_end > col_start:
                self._block_tables_by_batch_slot.gpu[
                    batch_slot_idx, col_start:col_end
                ].copy_(
                    self._block_tables_by_batch_slot.cpu[
                        batch_slot_idx, col_start:col_end
                    ],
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
                if col_end > col_start:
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
        new_blocks_by_batch_slot: Sequence[tuple[int, Sequence[int]]] = (),
        retired_batch_slots: Sequence[int] = (),
    ) -> ModelInputs:
        """按本步 seq_inputs 组装静态 GPU 输入视图（零同步、零新张量分配）。

        - _block_tables_by_batch_slot：按 batch_slot_idx 永久定址，仅同步
          new_blocks_by_batch_slot 脏槽位（退场与稳态零 H2D）；
        - block_tables_gpu：仅当本步序列槽位元组或槽位块表变动时，经设备端 index_select 原
          地汇聚至静态缓冲；
        - 一维步级向量：原地覆写 pinned CPU arena 并单次合并异步 H2D 至固定基址 GPU 缓冲；
        - uniform decode 且 num_seqs <= 最大 cudagraph batch size 时，同一次 H2D 内补齐伪
          序列并返回
          is_cudagraph_batch=True 的满宽布局（与 prepare_dummy_decode 同形同地址）。
        """
        if not seq_inputs:
            raise ValueError("seq_inputs 不能为空")
        num_seqs = len(seq_inputs)
        if num_seqs > self.max_num_reqs:
            raise ValueError(
                f"本步序列数 {num_seqs} 超出 InputBatch max_num_reqs={self.max_num_reqs}"
            )

        if retired_batch_slots:
            self.retire_batch_slots(retired_batch_slots)
        if new_blocks_by_batch_slot:
            self._append_blocks(new_blocks_by_batch_slot)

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
            if num_blocks > max_blocks:
                max_blocks = num_blocks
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

        num_tokens = len(flat_input_ids)
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"本步总 Token 数 {num_tokens} 超出 InputBatch max_num_tokens={self.max_num_tokens}"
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
        arena_view[self._input_offset : self._input_offset + num_tokens] = flat_input_ids
        arena_view[self._pos_offset : self._pos_offset + num_tokens] = flat_positions
        arena_view[self._slot_mapping_offset : self._slot_mapping_offset + num_tokens] = (
            flat_slot_mapping
        )
        if num_sampled > 0:
            arena_view[self._logits_offset : self._logits_offset + num_sampled] = (
                logits_indices
            )

        # 当前对纯单 Token 步（每序列 q_len == 1）启用整步骨干 cuda graph（lm_head 在图外
        # 按真实
        # logits_indices 计算，与 num_sampled 彻底解耦）；Prefill / MIXED 步保持 eager。
        # TODO(piecewise-cudagraph): 扩展支持 Prefill / MIXED 步（按 num_tokens 分桶补齐、
        # Attention 切出图外分段捕获，与 Full Decode 图共享 graph pool）。
        is_cudagraph_batch = (
            max_query_len == 1 and num_seqs <= self._max_cudagraph_batch_size
        )
        padded_num_seqs = num_seqs
        if is_cudagraph_batch:
            padded_num_seqs = self._cudagraph_batch_size_by_num_seqs[num_seqs]
            if padded_num_seqs > num_seqs:
                self._write_pad_decode(num_seqs, padded_num_seqs)
            num_tokens = padded_num_seqs

        self._copy_meta_arena_to_device(padded_num_seqs, num_tokens, num_sampled)

        if has_block_table_update or step_batch_slots != self._gathered_batch_slots:
            torch.index_select(
                self._block_tables_by_batch_slot.gpu,
                0,
                self._batch_slots_gpu[:num_seqs],
                out=self.block_tables_gpu[:num_seqs],
            )
            self._gathered_batch_slots = step_batch_slots
            self.num_block_table_gathers += 1

        if is_cudagraph_batch:
            return self._build_cudagraph_decode_inputs(padded_num_seqs, num_sampled)
        return ModelInputs(
            input_ids=self.input_ids_gpu[:num_tokens],
            position_ids=self.positions_gpu[:num_tokens],
            raw_attn_metadata=RawAttentionMetadata(
                slot_mapping=self.slot_mapping_gpu[:num_tokens],
                query_start_loc=self.query_start_loc_gpu[: num_seqs + 1],
                # [num_seqs, max_blocks]，stride=(max_blocks_per_req, 1)，末维连续且基址恒
                # 定为 block_tables_gpu.data_ptr()。
                block_tables=self.block_tables_gpu[:num_seqs, :max_blocks],
                context_lens=self.context_lens_gpu[:num_seqs],
                max_query_len=max_query_len,
                num_decode_seqs=num_decode_seqs,
            ),
            logits_indices=self.logits_indices_gpu[:num_sampled],
            is_cudagraph_batch=False,
        )

    def prepare_dummy_decode(self, num_seqs: int) -> ModelInputs:
        """构造 num_seqs 条伪序列的 padded decode 输入（供 CUDA Graph 预热与录制）。

        num_seqs 必须是某个 cudagraph batch size；不触碰常驻槽位块表与 block_tables_gpu 内
        容，
        返回视图与 prepare_step 的 is_cudagraph_batch 步同形、同 stride、同基址。
        """
        if num_seqs not in self.cudagraph_batch_sizes:
            raise ValueError(
                f"num_seqs={num_seqs} 不在 cudagraph_batch_sizes={self.cudagraph_batch_sizes} 中"
            )
        self._write_pad_decode(0, num_seqs)
        self._copy_meta_arena_to_device(num_seqs, num_seqs, 0)
        return self._build_cudagraph_decode_inputs(num_seqs, 0)

    def _write_pad_decode(self, num_seqs: int, padded_num_seqs: int) -> None:
        """向 Host arena 写入伪序列 [num_seqs, padded_num_seqs) 的 padded decode 骨干元数
        据（前缀须为 q_len == 1）。"""
        arena_view = self._meta_arena.host_view
        num_pad = padded_num_seqs - num_seqs
        zeros = self._pad_zeros[:num_pad]
        arena_view[
            self._qsl_offset + num_seqs : self._qsl_offset + padded_num_seqs + 1
        ] = self._pad_arange[num_seqs : padded_num_seqs + 1]
        arena_view[self._ctx_offset + num_seqs : self._ctx_offset + padded_num_seqs] = (
            self._pad_ones[:num_pad]
        )
        arena_view[
            self._input_offset + num_seqs : self._input_offset + padded_num_seqs
        ] = zeros
        arena_view[self._pos_offset + num_seqs : self._pos_offset + padded_num_seqs] = (
            zeros
        )
        arena_view[
            self._slot_mapping_offset + num_seqs : self._slot_mapping_offset
            + padded_num_seqs
        ] = self._pad_slots[:num_pad]

    def _copy_meta_arena_to_device(
        self, num_seqs: int, num_tokens: int, num_sampled: int
    ) -> None:
        """将 Host arena 中本步有效前缀异步 H2D 至固定基址 GPU arena。

        常规容量下单次合并 DMA（num_sampled == 0 时截断跳过末尾 logits_indices 区间）；
        超大池稀疏 Decode 下分段异步拷贝避免无效带宽消耗。
        """
        cpu_arena = self._meta_arena.cpu
        gpu_arena = self._meta_arena.gpu
        if (
            self.max_num_tokens <= _COALESCED_TOKEN_ARENA_THRESHOLD
            or num_tokens * 4 >= self.max_num_tokens
        ):
            copy_end = (
                self._logits_offset + num_sampled
                if num_sampled > 0
                else self._slot_mapping_offset + num_tokens
            )
            gpu_arena[:copy_end].copy_(
                cpu_arena[:copy_end], non_blocking=self.is_non_blocking
            )
        else:
            seq_end = self._ctx_offset + num_seqs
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
            if num_sampled > 0:
                self.logits_indices_gpu[:num_sampled].copy_(
                    cpu_arena[self._logits_offset : self._logits_offset + num_sampled],
                    non_blocking=self.is_non_blocking,
                )

    def _build_cudagraph_decode_inputs(
        self, padded_num_seqs: int, num_sampled: int
    ) -> ModelInputs:
        """构造 CUDA Graph Decode 步的静态输入视图（padded decode 唯一构造点，保证录制与重
        放同形、同 stride、同基址）。

        block_tables:   [padded_num_seqs, max_blocks_per_req], long, 满宽（与本步真实最大
                        块数无关）；
                        伪序列行保留旧内容，但其 context_len == 1 仅读该行首个 slot（池内
                        恒为有限值）。
        logits_indices: [num_sampled], long, 仅含真实待采样位（图外 compute_logits 消费；
        录制期为空切片）。
        """
        return ModelInputs(
            input_ids=self.input_ids_gpu[:padded_num_seqs],
            position_ids=self.positions_gpu[:padded_num_seqs],
            raw_attn_metadata=RawAttentionMetadata(
                slot_mapping=self.slot_mapping_gpu[:padded_num_seqs],
                query_start_loc=self.query_start_loc_gpu[: padded_num_seqs + 1],
                block_tables=self.block_tables_gpu[:padded_num_seqs],
                context_lens=self.context_lens_gpu[:padded_num_seqs],
                max_query_len=1,
                num_decode_seqs=padded_num_seqs,
            ),
            logits_indices=self.logits_indices_gpu[:num_sampled],
            is_cudagraph_batch=True,
        )


__all__ = [
    "InputBatch",
    "SeqInput",
    "ModelInputs",
]
