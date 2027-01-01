"""持久化 InputBatch（常驻槽位块表 + 按需 GPU gather）与 SchedulerOutput 增量 diff 专项单
元测试。"""

import pytest
import torch

from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
)
from mini_infra.core import (
    IterationScheduler,
    Request,
    prepare_schedule,
)
from mini_infra.worker import BlockTableUpdate, InputBatch, SeqInput

CPU = torch.device("cpu")


def test_input_batch_preserves_static_gpu_addresses_and_skips_redundant_block_table_h2d():
    """跨 Prefill -> 稳态 Decode -> 跨块 Decode -> 退场复用的全生命周期内：
    1. 全部 7 个输入张量切片的 data_ptr() 恒等于预分配静态缓冲基址（CUDA Graph 录制硬前
       提）；
    2. 未跨越物理块边界的稳态 Decode 步零 H2D 拷贝、零设备端 gather；
    3. 较短新请求复用旧 batch_slot_idx 时自动将残留右侧历史列清零为 null block (0)。
    """
    batch = InputBatch(
        max_num_reqs=4,
        max_num_tokens=32,
        max_blocks_per_req=6,
        block_size=4,
        device=CPU,
    )
    expected_ptrs = (
        batch.input_ids_gpu.data_ptr(),
        batch.positions_gpu.data_ptr(),
        batch.slot_mapping_gpu.data_ptr(),
        batch.query_start_loc_gpu.data_ptr(),
        batch.context_lens_gpu.data_ptr(),
        batch.block_tables_gpu.data_ptr(),
        batch.logits_indices_gpu.data_ptr(),
    )

    def assert_static_ptrs(step_in) -> None:
        meta = step_in.raw_attn_metadata
        actual_ptrs = (
            step_in.input_ids.data_ptr(),
            step_in.position_ids.data_ptr(),
            meta.slot_mapping.data_ptr(),
            meta.query_start_loc.data_ptr(),
            meta.context_lens.data_ptr(),
            meta.block_tables.data_ptr(),
            step_in.logits_indices.data_ptr(),
        )
        assert actual_ptrs == expected_ptrs
        assert meta.block_tables.stride() == (6, 1)

    # 步 0（Prefill）：slot 0 占 3 块 [2, 5, 8]（9 Token），slot 1 占 1 块 [3]（2 Token）
    step_0 = batch.prepare_step(
        [
            SeqInput(0, list(range(10, 19)), start_pos=0),
            SeqInput(1, [20, 21], start_pos=0),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [2, 5, 8]), (1, [3])]
        ),
    )
    assert_static_ptrs(step_0)
    assert batch.num_block_table_syncs == 1
    assert batch.num_block_table_gathers == 1
    assert step_0.raw_attn_metadata.block_tables.tolist() == [
        [2, 5, 8],
        [3, 0, 0],
    ]

    # 步 1（稳态 Decode）：slot 0 (pos=9) 与 slot 1 (pos=2) 均未跨块 -> 零 H2D 且零
    # gather！
    step_1 = batch.prepare_step(
        [
            SeqInput(0, [30], start_pos=9),
            SeqInput(1, [31], start_pos=2),
        ],
    )
    assert_static_ptrs(step_1)
    assert batch.num_block_table_syncs == 1
    assert batch.num_block_table_gathers == 1
    assert step_1.raw_attn_metadata.slot_mapping.tolist() == [
        8 * 4 + 1,
        3 * 4 + 2,
    ]
    assert step_1.raw_attn_metadata.context_lens.tolist() == [10, 3]

    # 步 2（slot 1 跨块 Decode）：先推进到 pos=3（仍零同步/零 gather），再到 pos=4 追加新
    # 块 [9]（单槽位脏同步）
    batch.prepare_step([SeqInput(0, [32], start_pos=10), SeqInput(1, [33], start_pos=3)])
    assert batch.num_block_table_syncs == 1
    assert batch.num_block_table_gathers == 1
    step_2 = batch.prepare_step(
        [SeqInput(0, [34], start_pos=11), SeqInput(1, [35], start_pos=4)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(1, [9])]),
    )
    assert_static_ptrs(step_2)
    assert batch.num_block_table_syncs == 2
    assert batch.num_block_table_gathers == 2
    assert step_2.raw_attn_metadata.block_tables.tolist() == [
        [2, 5, 8],
        [3, 9, 0],
    ]

    # 步 3（slot 0 退场，新短请求复用 slot 0 占 1 块 [12]）：原 slot 0 残留的 [5, 8] 必须
    # 被清零为 [0, 0]
    step_3 = batch.prepare_step(
        [
            SeqInput(0, [40, 41], start_pos=0),
            SeqInput(1, [36], start_pos=5),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [12])],
            retired_batch_slots=[0],
        ),
    )
    assert_static_ptrs(step_3)
    assert batch.num_block_table_syncs == 3
    assert batch.num_block_table_gathers == 3
    assert step_3.raw_attn_metadata.block_tables.tolist() == [
        [12, 0],
        [3, 9],
    ]
    assert batch.block_tables_gpu[0].tolist() == [12, 0, 0, 0, 0, 0]


def test_input_batch_head_retire_and_phase_switch_incur_zero_block_table_h2d():
    """验证常驻槽位表 + GPU gather（方案 C）核心收益：
    1. 队首或任意中间请求退场时，在途请求常驻槽位不变 -> 0 次块表 H2D 拷贝（仅设备端 1 次
       index_select）；
    2. P/D 相位交替策略下（子集 PREFILL 切回全量 DECODE），在途槽位块表无需重新 H2D 上卡；
    3. 稀疏非相邻槽位跨块追加时（含乱序 new_blocks_by_batch_slot）精确走稀疏 1D H2D 切片。
    """
    batch = InputBatch(
        max_num_reqs=8,
        max_num_tokens=64,
        max_blocks_per_req=4,
        block_size=4,
        device=CPU,
    )

    # 7 个并发请求入场（slot 0..6）
    batch.prepare_step(
        [SeqInput(slot_idx, [10 + slot_idx], start_pos=0) for slot_idx in range(7)],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(slot_idx, [slot_idx + 1]) for slot_idx in range(7)]
        ),
    )
    assert batch.num_block_table_syncs == 1
    assert batch.num_block_table_batch_slot_writes == 7
    assert batch.num_block_table_gathers == 1

    # 1) 队首 slot 0 退场：slot 1..6 左移组成紧凑 batch，但常驻槽位表零变动 -> 0 次 H2D 同
    #    步！
    step_after_head_retire = batch.prepare_step(
        [SeqInput(slot_idx, [20 + slot_idx], start_pos=1) for slot_idx in range(1, 7)],
        block_table_update=BlockTableUpdate(retired_batch_slots=[0]),
    )
    assert batch.num_block_table_syncs == 1  # 零块表 H2D！
    assert batch.num_block_table_batch_slot_writes == 7  # 零槽位重写！
    assert batch.num_block_table_gathers == 2  # 仅设备端 index_select 汇聚 1 次
    assert step_after_head_retire.raw_attn_metadata.block_tables.tolist() == [
        [2],
        [3],
        [4],
        [5],
        [6],
        [7],
    ]

    # 紧接着的稳态步：槽位元组 (1..6) 未变且未跨块 -> 0 H2D 且 0 gather！
    batch.prepare_step(
        [SeqInput(slot_idx, [30 + slot_idx], start_pos=2) for slot_idx in range(1, 7)]
    )
    assert batch.num_block_table_syncs == 1
    assert batch.num_block_table_gathers == 2

    # 2) P/D 相位交替：单独对新入场 slot 7 跑子集 PREFILL，随后下一步切回 slot 1..7 全量
    #    DECODE
    sub_prefill = batch.prepare_step(
        [SeqInput(7, [80, 81], start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(7, [8])]),
    )
    assert sub_prefill.raw_attn_metadata.block_tables.tolist() == [[8]]
    assert batch.num_block_table_syncs == 2
    assert batch.num_block_table_batch_slot_writes == 8

    # 切回全量 DECODE（slot 1..7）：全部块表已在常驻 GPU 槽位表中 -> 0 次 H2D！
    full_decode = batch.prepare_step(
        [
            *[
                SeqInput(slot_idx, [40 + slot_idx], start_pos=3)
                for slot_idx in range(1, 7)
            ],
            SeqInput(7, [82], start_pos=2),
        ]
    )
    assert batch.num_block_table_syncs == 2  # 未递增！
    assert full_decode.raw_attn_metadata.block_tables.tolist() == [
        [2],
        [3],
        [4],
        [5],
        [6],
        [7],
        [8],
    ]

    # 3) 乱序稀疏非相邻槽位跨块（slot 6 与 slot 1 跨块）：仅写 2 个脏槽位
    sparse_step = batch.prepare_step(
        [
            SeqInput(1, [51], start_pos=4),
            *[
                SeqInput(slot_idx, [50 + slot_idx], start_pos=3)
                for slot_idx in range(2, 6)
            ],
            SeqInput(6, [56], start_pos=4),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(6, [15]), (1, [14])]
        ),
    )
    assert batch.num_block_table_syncs == 3
    assert batch.num_block_table_batch_slot_writes == 8 + 2
    assert sparse_step.raw_attn_metadata.block_tables.tolist() == [
        [2, 14],
        [3, 0],
        [4, 0],
        [5, 0],
        [6, 0],
        [7, 15],
    ]


def test_input_batch_multi_logit_sampling_exceeds_max_num_reqs_and_guards():
    """验证单序列多位采样（num_sampled > max_num_reqs）、静态基址守恒与合法性边界守卫。"""
    batch = InputBatch(
        max_num_reqs=2,
        max_num_tokens=16,
        max_blocks_per_req=4,
        block_size=4,
        device=CPU,
    )
    verify_step = batch.prepare_step(
        [
            SeqInput(0, [10, 11, 12, 13, 14], start_pos=0, num_sampled_tokens=5),
            SeqInput(1, [20, 21, 22, 23], start_pos=0, num_sampled_tokens=3),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [1, 2]), (1, [3])]
        ),
    )
    # 5 + 3 = 8 > max_num_reqs (2)，按时间正序取各序列尾部连续位置且基址保持静态
    assert verify_step.logits_indices.tolist() == [0, 1, 2, 3, 4, 6, 7, 8]
    assert verify_step.logits_indices.data_ptr() == batch.logits_indices_gpu.data_ptr()

    with pytest.raises(ValueError, match="num_sampled_tokens"):
        batch.prepare_step([SeqInput(0, [15], start_pos=5, num_sampled_tokens=-1)])
    with pytest.raises(ValueError, match="num_sampled_tokens"):
        batch.prepare_step([SeqInput(0, [15, 16], start_pos=5, num_sampled_tokens=3)])


def test_input_batch_large_arena_segmented_copy_and_validation_guards():
    """覆盖超大 max_num_tokens 分段异步拷贝分支（num_sampled=0/1/多位）与越界保护。"""
    # max_num_tokens=4097 > 4096 触发稀疏小步分段拷贝路径
    batch = InputBatch(
        max_num_reqs=2,
        max_num_tokens=4097,
        max_blocks_per_req=4,
        block_size=4,
        device=CPU,
    )
    chunk_step = batch.prepare_step(
        [SeqInput(1, [7, 8], start_pos=0, num_sampled_tokens=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=[(1, [2])]),
    )
    assert chunk_step.input_ids.tolist() == [7, 8]
    assert chunk_step.position_ids.tolist() == [0, 1]
    assert chunk_step.raw_attn_metadata.slot_mapping.tolist() == [8, 9]
    assert chunk_step.raw_attn_metadata.block_tables.tolist() == [[2]]
    assert chunk_step.logits_indices.tolist() == []

    # 稀疏分段拷贝下覆盖单点采样（num_sampled=1）与多位采样（num_sampled=5 >
    # max_num_reqs）
    single_step = batch.prepare_step(
        [SeqInput(1, [9], start_pos=2, num_sampled_tokens=1)]
    )
    assert single_step.logits_indices.tolist() == [0]

    multi_step = batch.prepare_step(
        [
            SeqInput(0, [1, 2, 3], start_pos=0, num_sampled_tokens=3),
            SeqInput(1, [10, 11], start_pos=3, num_sampled_tokens=2),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [3]), (1, [4])]
        ),
    )
    assert multi_step.logits_indices.tolist() == [0, 1, 2, 3, 4]
    assert multi_step.raw_attn_metadata.context_lens.tolist() == [3, 5]

    # 未追加新块即访问越界位置必须立即抛出 RuntimeError
    with pytest.raises(RuntimeError, match="不足以覆盖位置区间"):
        batch.prepare_step([SeqInput(1, [9], start_pos=8)])

    with pytest.raises(ValueError, match="batch_slot_idx"):
        batch.prepare_step([SeqInput(5, [1], start_pos=0)])

    with pytest.raises(ValueError, match="重复出现"):
        batch.prepare_step([SeqInput(1, [1], start_pos=2), SeqInput(1, [2], start_pos=2)])

    with pytest.raises(ValueError, match="max_blocks_per_req"):
        batch.prepare_step(
            [SeqInput(1, [9], start_pos=2)],
            block_table_update=BlockTableUpdate(
                new_blocks_by_batch_slot=[(1, [5, 6, 7])]
            ),
        )


def test_scheduler_emits_sparse_incremental_block_and_retirement_diffs():
    """验证 IterationScheduler 仅按增量下发 new_blocks_by_batch_slot 与
    retired_batch_slots（含 prefix caching 命中块）。"""
    scheduler = IterationScheduler(
        EngineConfig(
            kv_cache_config=PagedCacheConfig(
                block_size=4, num_blocks=16, is_prefix_caching_enabled=True
            ),
            batching_method=BatchingMethod.CONTINUOUS,
            scheduler_config=SchedulerConfig(
                max_running_requests=2,
                batching_policy=RaggedBatchConfig(token_budget=16),
            ),
        ),
        2,
        num_blocks=16,
    )
    requests = [
        Request(0, (1, 2, 3, 4, 5), max_new_tokens=3, arrival_ms=0.0),  # 5 Token -> 2 块
        Request(
            1, (9, 8), max_new_tokens=1, arrival_ms=0.0
        ),  # 2 Token -> 1 块，1 步即完结
        Request(
            2, (1, 2, 3, 4, 7), max_new_tokens=1, arrival_ms=10.0
        ),  # 命中 Req 0 首块 + 新增 1 块
    ]
    _, arrival_queue, clock_ms = prepare_schedule(requests, max_running_requests=2)

    # 步 0：接纳 Req 0 (slot 0) 与 Req 1 (slot 1)，全量下发初始块；无退场槽位
    assert BlockTableUpdate().is_empty is True
    scheduler.add_requests(arrival_queue.pop_arrived(clock_ms))
    out_0 = scheduler.schedule(clock_ms)
    assert out_0 is not None
    assert out_0.block_table_update.is_empty is False
    assert out_0.block_table_update.retired_batch_slots == ()
    assert out_0.block_table_update.new_blocks_by_batch_slot == ((0, (1, 2)), (1, (3,)))
    assert isinstance(out_0.block_table_update.new_blocks_by_batch_slot, tuple)
    finished_0 = scheduler.commit_step(out_0, [(50,), (60,)], clock_ms=1.0)
    assert [s.request.request_idx for s in finished_0] == [1]

    # 步 1（t=1.0，Req 2 尚未到达）：仅 Req 0 做 Decode（pos=5 位于第 2 块内）->
    # new_blocks_by_batch_slot 为空，上报 slot 1 退场！
    out_1 = scheduler.schedule(clock_ms=1.0)
    assert out_1 is not None
    assert out_1.block_table_update.is_empty is False
    assert out_1.block_table_update.retired_batch_slots == (1,)
    assert out_1.block_table_update.new_blocks_by_batch_slot == ()
    scheduler.commit_step(out_1, [(51,)], clock_ms=2.0)

    # 步 2（t=10.0，Req 2 到达并复用 slot 1，命中块 1 + FIFO 取冷块 4）：Req 0 仍未跨块，
    # 仅下发 slot 1 的 (1, 4)！
    scheduler.add_requests(arrival_queue.pop_arrived(10.0))
    out_2 = scheduler.schedule(clock_ms=10.0)
    assert out_2 is not None
    assert out_2.block_table_update.retired_batch_slots == ()
    assert out_2.block_table_update.new_blocks_by_batch_slot == ((1, (1, 4)),)
    finished_2 = scheduler.commit_step(out_2, [(52,), (70,)], clock_ms=11.0)
    assert [s.request.request_idx for s in finished_2] == [0, 2]
    assert scheduler.flush_retired_batch_slots() == (0, 1)


def test_input_batch_truncate_blocks_and_apply_updates():
    """验证 InputBatch 块截断（单独截断、同一步先截断再追加、清零残留列、静态
    地址守恒）与 apply_block_table_updates 惰性同步。"""
    batch = InputBatch(
        max_num_reqs=3,
        max_num_tokens=32,
        max_blocks_per_req=5,
        block_size=4,
        device=CPU,
    )
    expected_bt_ptr = batch.block_tables_gpu.data_ptr()

    # 初始：slot 0 占 3 块 [2, 5, 8]，slot 1 占 2 块 [3, 6]
    step_0 = batch.prepare_step(
        [
            SeqInput(0, list(range(10, 19)), start_pos=0),
            SeqInput(1, [20, 21, 22, 23, 24], start_pos=0),
        ],
        block_table_update=BlockTableUpdate(
            new_blocks_by_batch_slot=[(0, [2, 5, 8]), (1, [3, 6])]
        ),
    )
    assert step_0.raw_attn_metadata.block_tables.tolist() == [[2, 5, 8], [3, 6, 0]]

    # 1. 单独截断 slot 0 至 1 块：右侧残留 [5, 8] 必须清零为 [0, 0]
    step_1 = batch.prepare_step(
        [SeqInput(0, [30], start_pos=3), SeqInput(1, [31], start_pos=5)],
        block_table_update=BlockTableUpdate(truncated_blocks_by_batch_slot=[(0, 1)]),
    )
    assert step_1.raw_attn_metadata.block_tables.data_ptr() == expected_bt_ptr
    assert step_1.raw_attn_metadata.block_tables.tolist() == [[2, 0], [3, 6]]
    assert batch.block_tables_gpu[0].tolist() == [2, 0, 0, 0, 0]

    # 2. 同一步内先 truncate 再 append（更短、更长两种形态）：
    # slot 1 从 [3, 6] 截断为 [3] 再追加 [9, 10] -> [3, 9, 10]（覆盖旧第 1 列 6！）
    # slot 0 截断至相同长度（no-op）后追加 [11] -> [2, 11]
    step_2 = batch.prepare_step(
        [SeqInput(0, [32], start_pos=4), SeqInput(1, [33], start_pos=8)],
        block_table_update=BlockTableUpdate(
            truncated_blocks_by_batch_slot=[(0, 1), (1, 1)],
            new_blocks_by_batch_slot=[(0, [11]), (1, [9, 10])],
        ),
    )
    assert step_2.raw_attn_metadata.block_tables.tolist() == [[2, 11, 0], [3, 9, 10]]

    # 再将 slot 1 从 [3, 9, 10] 截断为 [3] 再追加 [12]（短于原 3 块）：第 2 列 10 须清零
    step_3 = batch.prepare_step(
        [SeqInput(0, [34], start_pos=5), SeqInput(1, [35], start_pos=4)],
        block_table_update=BlockTableUpdate(
            truncated_blocks_by_batch_slot=[(1, 1)],
            new_blocks_by_batch_slot=[(1, [12])],
        ),
    )
    assert step_3.raw_attn_metadata.block_tables.tolist() == [[2, 11], [3, 12]]
    assert batch.block_tables_gpu[1].tolist() == [3, 12, 0, 0, 0]

    # 3. apply_block_table_updates 惰性应用（零 H2D），下次 prepare_step 一并同步
    syncs_before = batch.num_block_table_syncs
    batch.apply_block_table_updates(
        BlockTableUpdate(
            retired_batch_slots=[0],
            truncated_blocks_by_batch_slot=[(1, 1)],
            new_blocks_by_batch_slot=[(2, [7])],
        )
    )
    assert batch.num_block_table_syncs == syncs_before
    step_4 = batch.prepare_step(
        [SeqInput(1, [36], start_pos=3), SeqInput(2, [40, 41], start_pos=0)]
    )
    assert batch.num_block_table_syncs == syncs_before + 1
    assert step_4.raw_attn_metadata.block_tables.tolist() == [[3], [7]]
    assert batch.block_tables_gpu[0].tolist() == [3, 0, 0, 0, 0]

    # 4. 同步前先 append 再 truncate 回原已同步长度：无有效改动，跳过多余同步
    syncs_before_noop = batch.num_block_table_syncs
    batch.apply_block_table_updates(
        BlockTableUpdate(new_blocks_by_batch_slot=[(1, [13, 14])])
    )
    batch.apply_block_table_updates(
        BlockTableUpdate(truncated_blocks_by_batch_slot=[(1, 1)])
    )
    step_5 = batch.prepare_step(
        [SeqInput(1, [37], start_pos=3), SeqInput(2, [42], start_pos=2)]
    )
    assert batch.num_block_table_syncs == syncs_before_noop
    assert step_5.raw_attn_metadata.block_tables.tolist() == [[3], [7]]

    # 5. 越界截断必须报错
    with pytest.raises(ValueError, match="截断目标块数"):
        batch.apply_block_table_updates(
            BlockTableUpdate(truncated_blocks_by_batch_slot=[(1, 2)])
        )
    with pytest.raises(ValueError, match="截断目标块数"):
        batch.apply_block_table_updates(
            BlockTableUpdate(truncated_blocks_by_batch_slot=[(1, -1)])
        )


def test_input_batch_caps_meta_h2d_within_inline_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 `_copy_meta_arena_to_device` 合并拷贝严格不越过 16 KiB inline copy 上限，且
    分段回退路径按 8 KiB 分片，避免多段连续拷贝溢出命令缓冲掉回 H2D Copy Engine：
    - 小容量 arena（max_num_tokens=256，约 6.2 KiB）保持单次合并拷贝（<= 16 KiB）；
    - 中大容量 arena（max_num_tokens=1024 / 2048 / 4096）无论是稀疏 Decode 还是超长
      Prefill，均自动切为分段并按 <= 8 KiB 分片拷贝，且数据逐位一致。"""
    from mini_infra.worker.input_batch import (
        _INLINE_H2D_CHUNK_MAX_BYTES,
        _INLINE_H2D_COALESCE_MAX_BYTES,
    )

    recorded_bytes: list[int] = []
    orig_copy = torch.Tensor.copy_

    def tracking_copy(self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False):
        recorded_bytes.append(self.numel() * self.element_size())
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", tracking_copy)

    # 1. 小容量（256）：合并字节约 6.2 KiB <= 16 KiB -> 仅 1 次 copy_
    small_batch = InputBatch(
        max_num_reqs=2,
        max_num_tokens=256,
        max_blocks_per_req=4,
        block_size=16,
        device=CPU,
    )
    small_batch.prepare_step(
        [SeqInput(0, [11], start_pos=0)],
        block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=((0, (1,)),)),
    )
    recorded_bytes.clear()
    small_batch.prepare_step([SeqInput(0, [12], start_pos=1)])
    assert len(recorded_bytes) == 1
    assert recorded_bytes[0] <= _INLINE_H2D_COALESCE_MAX_BYTES

    # 2. 中大容量（1024 / 2048 / 4096）：Decode、常规 Prefill 与单字段超 16 KiB 的超长
    #    Prefill 均按 <= 16 KiB 分段/分片拷贝，且数据逐位一致
    for max_num_tokens, prefill_len in ((1024, 512), (2048, 2048), (4096, 4096)):
        large_batch = InputBatch(
            max_num_reqs=2,
            max_num_tokens=max_num_tokens,
            max_blocks_per_req=prefill_len // 16 + 2,
            block_size=16,
            device=CPU,
        )
        blocks = tuple(range(1, prefill_len // 16 + 2))
        large_batch.prepare_step(
            [SeqInput(0, list(range(prefill_len)), start_pos=0)],
            block_table_update=BlockTableUpdate(new_blocks_by_batch_slot=((0, blocks),)),
        )
        # 稳态 Decode（仅几十字节）
        recorded_bytes.clear()
        decode_in = large_batch.prepare_step([SeqInput(0, [77], start_pos=prefill_len)])
        assert len(recorded_bytes) > 1
        assert max(recorded_bytes) <= 256
        assert decode_in.input_ids.tolist() == [77]
        assert decode_in.position_ids.tolist() == [prefill_len]

        # 满容量 Prefill（含 2048 / 4096 tokens 需自动按 8 KiB 分片）
        recorded_bytes.clear()
        prefill_tokens = list(range(100, 100 + prefill_len))
        num_sampled = prefill_len if prefill_len > 2048 else 1
        prefill_in = large_batch.prepare_step(
            [SeqInput(0, prefill_tokens, start_pos=0, num_sampled_tokens=num_sampled)]
        )
        assert max(recorded_bytes) <= _INLINE_H2D_CHUNK_MAX_BYTES
        assert prefill_in.input_ids.tolist() == prefill_tokens
        assert prefill_in.position_ids.tolist() == list(range(prefill_len))
        expected_slots = [blocks[pos // 16] * 16 + pos % 16 for pos in range(prefill_len)]
        assert prefill_in.raw_attn_metadata.slot_mapping.tolist() == expected_slots
        expected_logits = (
            list(range(prefill_len)) if num_sampled > 1 else [prefill_len - 1]
        )
        assert prefill_in.logits_indices.tolist() == expected_logits
